"""The turn engine: everything about time and audio for one device, with no transport in it.

`TurnEngine` is the low-level layer under `DeviceSession` (assistant_server.session). It
holds which turn owns the microphone and which owns the speaker, the streamed audio going
to the recogniser, the end-of-speech boundary, resume ("the speaker went on") and barge-in,
the window after a reply, the commit, and the paced playback of speech. It decides; a
device adapter carries out (assistant_server.session.adapter.DeviceAdapter). An adapter
feeds it audio frames and device signals and implements the callbacks; the assistant's
turns (`assistant.begin(engine, turn_id)`) call it to commit, refresh and speak.

Use it directly only for a device with its own wire that must follow it frame by frame;
`DeviceSession` is this engine with a built-in adapter, for every other device.

Collaborators are passed in: the recogniser (`asr`: begin(turn, publish, complete) -> a
streaming turn with feed, count, condition, request_snapshot, finish; optionally
keep_speech(turn): a paused reply's voice may go on beside the next capture), the assistant, an
optional recording store (`begin(turn, connection)` -> a turn's recording: see "Recordings"
below), and optionally the end-of-speech and resume detector
(`endpoint`: a pair (Endpoint class, ResumeRules class)). Without one the engine builds
the package's SpeechEndpoint on the CPU models (`models`, by default those of the data
folder, shared by every engine): the learned end of speech when the device sends no
score, the fused rule with its score.

Echo: a device that cancels its own echo (`echo_cancellation`) is listened to over its
replies (barge-in by voice, the pause and judge). One that does not is not: while a reply
may be audible its microphone reaches nothing, only a new trigger interrupts the reply,
and the window after a reply opens once the reply has played (when the adapter reports it
drained; its audio stays silent until `output_latency_s` after the last frame, so the
reply's own tail opens nothing), closing by itself after its quiet time.

Recordings: a turn's recording is given the microphone audio of its capture (`write`), what
the microphone hears after it (`monitor_write`), and the recognisers' and the endpoint's
traces. A recording that also has `reply_write(speech, frame)` and `reply_mark(speech,
event)` keeps the reply: every frame exactly as sent to the device (after the level, FRAME
int16 samples at RATE), right after it was sent, and the moments the reply was held for a
barge-in ("held", "released") and how each piece of speech ended ("end": sent whole, "cut":
stopped part way). `speech` is the Speech being played (one per piece: interim speech, the
reply), so a recording can tell the pieces apart. The recording is that of the turn whose
reply it is, kept while the reply plays even if another turn has begun meanwhile.

Its parts: `capture` (capture.Capture) is what the latest turn's capture holds, `playback`
(playback.Playback) sends the reply, and `pause` (pause.ReplyPause) holds it at a barge-in.
Who owns what stays here: `session` is the turn whose capture is open, `asr_owner` the turn
the recogniser and the device's capture belong to, `reply_owner` the turn allowed to play,
`monitor_owner` the turn listening after its capture closed (for a resume, a barge-in or a
follow-up).

Locks, always taken in this order:
1. `packet_lock`: one device signal, or one verdict on a paused reply, at a time. All of a
   turn's start runs under it, `assistant.begin` and the recogniser's `begin` included.
2. the recogniser's own lock: its transcripts arrive under it (start_turn: publish).
3. the assistant turn's lock (turn.lock): its attempts, judging and confirmation.
4. `lock`: the owners, and what the playback and the pause note; every callback to the device
   is made under it (tell), so it must not block.
The endpoint decides on a thread of its own, outside `packet_lock`: endpoint_decision
therefore checks the owner again after every step that may have let a signal in.
"""

from __future__ import annotations

import math
import os
import threading
import time
from types import SimpleNamespace
import uuid

import numpy as np

from ..asr.limits import MAX_FRAMES
from .adapter import FRAME, RATE, Trigger
from .capture import Capture, Voice
from .pause import ReplyPause
from .playback import Playback


def audio_levels(frames):
    """Metadata only: PCM level measurements without retaining another recording."""
    if not frames:
        return dict(frames=0, peak=0, peak_dbfs=-150.0, rms_dbfs=-150.0, clipped_samples=0)
    pcm = np.concatenate(frames).astype(np.float64)
    peak = float(np.max(np.abs(pcm)))
    rms = float(np.sqrt(np.mean(pcm**2)))
    frame_rms = [float(np.sqrt(np.mean(frame.astype(np.float64) ** 2))) for frame in frames]
    db = lambda v: round(20 * math.log10(max(v, 0.001) / 32768), 1)
    return dict(
        frames=len(frames),
        peak=int(peak),
        peak_dbfs=db(peak),
        rms_dbfs=db(rms),
        max_frame_rms_dbfs=db(max(frame_rms)),
        frame_rms_p95_dbfs=db(float(np.percentile(frame_rms, 95))),
        clipped_samples=int(np.count_nonzero(np.abs(pcm) >= 32767)),
    )


class TurnEngine:
    """The turn state machine for one device connection (see the module docstring)."""

    # The device's state and actions for the assistant's turns: an object whose
    # dispatch(request) answers "skills.state" and carries out the device's own actions.
    # Whoever builds the engine sets it (DeviceSession does).
    gateway = None

    # (Endpoint class, ResumeRules class), when the engine decides end of speech itself.
    endpoint_types = None
    # The CPU models of the package's own endpoint (endpoint.models.EndpointModels, or any
    # object with `turn` and `turn_stream()`); None: those of the data folder.
    models = None
    # The voice bar in the window after a reply when demo_people() gives stand-in voices.
    DEMO_WINDOW_SPEAKER = None
    # Samples of audio before a speech onset a handed-over turn starts with (0.2 s): a
    # device may keep this much lead-in before the onset it is given (continue_turn).
    LEAD_IN = 3200
    # How long the device has to begin the turn it is asked for in continue_turn.
    HANDOFF_S = 3
    # A capture in which nothing was said for this long ends (a button pressed by mistake).
    NOTHING_SAID_S = 8

    def __init__(
        self,
        adapter,
        log=None,
        *,
        assistant=None,
        asr=None,
        endpoint=None,
        models=None,
        recordings=None,
        echo_cancellation=False,
        device_score_weight=0.0,
        can_pause_playback=False,
        turn_models=None,
        resume_settings=None,
        voice_profile=None,
        voice_people=None,
        speech_levels=None,
        data=None,
    ):
        """`adapter`: the DeviceAdapter callbacks. `endpoint`: (Endpoint class, ResumeRules
        class) instead of the package's own; `models`: the CPU models of the package's own
        (default: endpoint.models.shared(data)). `echo_cancellation`: the microphone is
        already echo-cancelled; `device_score_weight`: weight of the device's score (0: the
        engine decides alone); `can_pause_playback`: the device pauses and resumes its
        speaker (the barge-in pause, with echo cancellation). The tuned settings
        (`turn_models`, `resume_settings`, `voice_profile`, `voice_people`, `speech_levels`:
        objects with snapshot()) default to the package's own; without `voice_people` nobody
        is named (DeviceSession gives the people enrolled in the assistant's data folder)."""
        self._adapter = adapter
        self.config = SimpleNamespace(
            turn_models=turn_models,
            resume_settings=resume_settings,
            voice_profile=voice_profile,
            voice_people=voice_people,
            speech_levels=speech_levels,
            data=data,
        )
        self.endpoint_types = endpoint
        self.models = models
        self._init_state(log or (lambda event, **fields: None), assistant, asr, recordings)
        self.closes_window = True
        self.echo_cancellation = bool(echo_cancellation)
        self.device_weight = float(device_score_weight)
        # Pausing a reply for a judge listens over it: only with echo cancellation (ReplyPause.ready).
        self.can_pause_playback = bool(can_pause_playback)

    def _init_state(self, log, assistant, asr, recordings):
        self.log = log
        # Reentrant: a frame of a reply is checked against a pause and sent under it (Playback).
        self.lock = threading.RLock()
        # One device signal or audio frame at a time against a barge-in verdict acted on
        # from another thread (ReplyPause.settled).
        self.packet_lock = threading.RLock()
        # Who owns what: the turn whose capture is open, the turn the recogniser and the device's
        # capture belong to, the turn allowed to play, and the turn listening after its capture
        # closed. Written under `lock`, or by the thread that handles the device's signals.
        self.session = None
        self.asr_owner = None
        self.reply_owner = None
        self.monitor_owner = None
        self.capture = Capture()
        self.closed = threading.Event()
        self.recognisers = asr
        self.recording_store = recordings
        self.assistant = assistant
        self.playback = Playback(self)
        self.pause = ReplyPause(self)
        self.can_pause_playback = False
        # One physical stream of the microphone, across the turns handed over on it, and where on
        # it the device last heard speech begin and end (an adapter with a detector notes it).
        self.capture_continuity = None
        self.device_speech_begin = self.device_speech_end = None
        # The endpoint listening now: a callback or a timer of an earlier one is dropped.
        self.endpoint_epoch = 0
        # (owner, quiet ms): after this reply more speech needs no wake word.
        self.listen_window = None
        # Whether the microphone is echo-cancelled by the device. An adapter that does not
        # go through __init__ keeps listening over its replies.
        self.echo_cancellation = True
        # The device score's weight for the package's own endpoint; None: the endpoint's
        # own default.
        self.device_weight = None
        # Microphone samples fed through feed() since the session began, and where the
        # current capture stream began on that clock (for device_score positions).
        self.fed = 0
        self.stream_base = 0
        # Whether the wake word's own audio helps name its speaker (wake_audio; off with
        # ASSISTANT_SERVER_WAKE_AUDIO_NAMING=0).
        self.wake_naming = os.environ.get("ASSISTANT_SERVER_WAKE_AUDIO_NAMING", "1") != "0"

    @property
    def adapter(self):
        return self._adapter

    def tell(self, owner, scope, call, *args, **kwargs):
        """Call the device for `owner`, when that turn still owns the speaker (scope
        "audio") or the capture (scope "asr"); False when it does not. Raises OSError
        once the session is closed. A device whose transport checks ownership itself, under
        the same lock (`checks_owner = True`), is given `owner` and `scope` instead."""
        if getattr(self.adapter, "checks_owner", False):
            return call(*args, owner=owner, scope=scope, **kwargs)
        with self.lock:
            if self.closed.is_set():
                raise OSError("Connection closed")
            if owner is not None and owner != (self.asr_owner if scope == "asr" else self.reply_owner):
                return False
            return call(*args, **kwargs)

    def event(self, name, data=None, owner=None, scope="audio"):
        """What an assistant turn sends its device: its progress and its end."""
        data = dict(data or {})
        turn = data.get("session", owner)
        call = {"assistant.done": self.adapter.end_turn, "assistant.event": self.adapter.show_progress}[name]
        return self.tell(owner, scope, call, turn, data)

    # Plug-in points. A device adapter overrides what it supports.

    def endpoint_classes(self):
        """(Endpoint class, ResumeRules class): the injected pair, else the package's own."""
        if self.endpoint_types is None:
            from ..endpoint import SpeechEndpoint, ResumeRules

            return SpeechEndpoint, ResumeRules
        return self.endpoint_types

    def endpoint_options(self, Endpoint):
        """Extra arguments for a new endpoint. An injected endpoint gets none (it is built as
        its adapter wants). The package's own gets the shared CPU models, and either the
        device score (a ScoreStream at the device's weight) or, without one, a fresh
        streaming end-of-turn stream for the learned end of speech."""
        from ..endpoint import SpeechEndpoint

        if self.endpoint_types is not None or Endpoint is not SpeechEndpoint:
            return {}
        from ..endpoint.device import ScoreStream
        from ..endpoint.models import shared

        models = self.models or shared(getattr(self.config, "data", None))
        if self.config.turn_models is None:
            self.config.turn_models = models.turn
        weight = self.device_weight or 0.0
        if weight > 0:
            return {"device_weight": weight, "detector": ScoreStream()}
        return {"device_weight": 0.0, "turn_stream": models.turn_stream()}

    def people(self):
        """The people the speaker check knows ([{"id", "name"}]), named or not yet."""
        source = getattr(getattr(self, "config", None), "voice_people", None)
        return [{"id": p["id"], "name": p["name"]} for p in (source.snapshot() if source else [])]

    def demo_people(self):
        """Stand-in voices to check speakers against instead of the people (a demo), or None."""
        return None

    def assistant_voice(self):
        """The assistant's own voice as a speaker vector, or None."""
        return None

    def assistant_heard(self):
        """The assistant's voice as the device's microphones hear it, or None."""
        return None

    def interaction_update(self, state, owner=None):
        """An interactive activity's state changed (shown by a device with a screen)."""
        return False

    def speaker_shown(self, data):
        """Whether the voice a request was named as is shown on the device."""
        return True

    def claim_capture(self, turn, continuous, source):
        """True when another tool takes this capture (it is recorded and recognised only)."""
        return False

    def capture_claimed(self, turn):
        pass

    def capture_finished(self, turn, reason):
        """A capture ended (its audio is complete)."""

    def new_capture(self):
        """A new physical capture begins (not a handoff on the same stream)."""

    def captured(self, turn, frames, reason):
        """The frames of a capture that just ended, for a device's own use."""

    def barge_in_allowed(self):
        """Whether speech heard over a reply may interrupt it: only when the device cancels
        its own echo. (The window after a reply is not a barge-in: it opens once the reply
        has finished playing.)"""
        return self.echo_cancellation

    def voice_hint(self, similarity, needed):
        """The voice check's word on a sound, for a judge (None: no hint)."""
        return None

    def new_barge_judge(self):
        """A judge process for a barge-in: the assistant's (judges.barge.new_judge)."""
        from ..judges import barge

        return barge.new_judge(self.assistant)

    # What a device's adapter and the assistant's turns read of the capture.

    @property
    def recording(self):
        return self.capture.recording

    @property
    def turn_endpoint(self):
        return self.capture.endpoint

    @property
    def brain_turn(self):
        """The assistant's turn of the latest capture (it may have ended)."""
        return self.capture.brain

    @property
    def capture_source(self):
        return self.capture.source

    @property
    def recording_origin(self):
        """Where on the capture stream the recording begins."""
        return self.capture.origin

    @property
    def endpoint_offset(self):
        """Where on the capture stream the endpoint listening now begins."""
        return self.capture.offset

    def refresh_input(self, owner, revision):
        with self.lock:
            if self.closed.is_set() or owner != self.asr_owner:
                raise RuntimeError("Stale input owner")
            capture = self.capture
            turn = capture.asr_turn
            if self.session != owner or turn is None:
                return None
        with turn.condition:
            target = turn.count
        limit = capture.boundary
        if limit is not None:
            target = min(target, limit)
        turn.request_snapshot(revision, target, force=True, limit=limit)
        return target

    def interaction_store(self):
        return getattr(self.turn_assistant(), "interactions", None)

    def custom_skill_store(self):
        return getattr(self.turn_assistant(), "custom_skills", None)

    def turn_assistant(self):
        """The assistant whose stores the latest turn uses: its own, when `assistant.begin` gave
        the turn to another one (a replay kept apart from what was saved)."""
        return getattr(self.capture.brain, "assistant", None) or self.assistant

    def speaker(self):
        """Who the current request's voice was recognised as ({"id", "name"}), or None."""
        endpoint = self.capture.endpoint
        return endpoint.speaker() if endpoint else None

    def new_endpoint(self, owner, voice=Voice(), over="request"):
        """The capture's endpoint, made anew for a spell of listening: "request", or over the
        "reply", or in the "window" after it. `voice`: the one heard just before."""
        capture = self.capture
        Endpoint, ResumeRules = self.endpoint_classes()
        options = self.endpoint_options(Endpoint)

        self.endpoint_epoch += 1
        epoch = self.endpoint_epoch
        settings = getattr(self.config, "resume_settings", None)
        rules = settings.snapshot() if settings else ResumeRules()
        demo_people = self.demo_people()
        if demo_people is not None and over == "window" and self.DEMO_WINDOW_SPEAKER is not None:
            # The window after a reply, with stand-in voices (a demo): their own, lower
            # voice bar. The assistant's own echo is still refused by its likeness to the
            # assistant's voice.
            import dataclasses

            rules = dataclasses.replace(rules, speaker_precommit=self.DEMO_WINDOW_SPEAKER)

        def callback(kind, data):
            if epoch == self.endpoint_epoch:
                self.endpoint_decision(owner, kind, data)

        recording, origin = capture.recording, capture.offset
        skew = origin - capture.origin

        def trace(row):
            if not recording:
                return
            row = dict(row, endpoint_origin_samples=origin)
            for field in ("samples", "endpoint_samples", "onset_samples"):
                if type(row.get(field)) is int:
                    row[field] += skew
            recording.endpoint_trace(row)

        capture.endpoint = Endpoint(
            self.config.turn_models,
            callback,
            trace=trace,
            reference=voice.reference,
            # How much speech that voice sample was made from (its scores are adjusted).
            reference_samples=voice.samples,
            rules=rules,
            monitor=over != "request",
            # Stand-in voices (a demo) are checked against themselves, not the people's.
            profile=None if demo_people is not None else getattr(self.config, "voice_profile", None),
            # The reply is over: nothing is playing in the window after it.
            quiet=over == "window",
            people=(
                demo_people
                if demo_people is not None
                else (
                    self.config.voice_people.snapshot()
                    if getattr(self.config, "voice_people", None)
                    else None
                )
            ),
            # A voice sample handed on from the turn before keeps its name.
            who=voice.who if voice.reference is not None else None,
            # And what that voice said goes on counting towards its name.
            heard=voice.heard,
            # Who spoke in the minute before: a request too short to name may take it.
            recent=self.recent_speaker(),
            # While a skill is being built anyone known may speak next; with stand-in
            # voices any of them may.
            any_speaker=self.building_skill() or demo_people is not None,
            # Over a reply, its own voice coming back reopens nothing.
            assistant=self.assistant_voice(),
            assistant_heard=self.assistant_heard(),
            **options,
        )
        return rules

    # How long a named speaker counts as the one who just spoke (SpeechEndpoint.recent).
    RECENT_SPEAKER_S = 60

    def note_speaker(self):
        """Remember who the ending capture's voice was, before its endpoint goes."""
        endpoint = self.capture.endpoint
        if endpoint is not None and endpoint.who is not None:
            self.last_speaker = (endpoint.who, time.monotonic())

    def recent_speaker(self):
        last = getattr(self, "last_speaker", None)
        if last and time.monotonic() - last[1] <= self.RECENT_SPEAKER_S:
            return last[0]
        return None

    def building_skill(self):
        store = self.custom_skill_store()
        try:
            return bool(store and store.conversing())
        except Exception:
            return False

    def show_ignored(self, owner, reason):
        """What was said was heard but not taken as a request (two people talking): the
        device may show it while listening ends."""
        try:
            self.tell(owner, "asr", self.adapter.ignore_voice, owner, reason)
        except OSError:
            pass

    def show_speaker(self, data):
        """Tag the request on the device with the voice it was named as, or "unknown"
        (speaker_shown may hold some back)."""
        assistant = getattr(self, "assistant", None)
        if assistant is None or not self.session:
            return
        if not self.speaker_shown(data):
            return
        try:
            turn = self.session
            self.tell(turn, "asr", self.adapter.name_speaker, turn, data.get("id"), data.get("name"))
        except OSError:
            pass

    def reply_playing(self, owner, playing):
        """Tell the endpoint listening over a reply that it starts or stops being played."""
        endpoint = self.capture.endpoint
        if endpoint is not None and owner == self.asr_owner:
            self.endpoint_playback(endpoint, playing)

    # How the endpoint is told what it needs besides audio (SpeechEndpoint's calls). An
    # adapter whose endpoint takes its device's own events overrides these.

    def endpoint_playback(self, endpoint, playing):
        endpoint.playback(playing)

    def endpoint_words(self, endpoint, samples, count):
        endpoint.words(samples, count)

    def assistant_likeness(self):
        """How much this capture sounds like the assistant itself (SpeechEndpoint.likeness)."""
        endpoint = self.capture.endpoint
        try:
            return None if endpoint is None else endpoint.likeness(self.assistant_voice())
        except Exception:
            return None

    def cross_talk(self):
        """This capture sounds like people talking to each other (SpeechEndpoint.cross_talk)."""
        endpoint = self.capture.endpoint
        try:
            return bool(endpoint is not None and endpoint.cross_talk())
        except Exception:
            return False

    def offer_listening(self, owner, quiet_ms):
        """After the reply to this turn, more speech needs no wake word for quiet_ms."""
        self.listen_window = (owner, int(quiet_ms))

    def interactive_monitor(self, owner):
        """The device went on listening after a reply: watch for the same voice.

        Either an activity is running (it waits two minutes) or this turn was
        offered a short window (3 s after a reply, 15 s while a skill is built).
        What is said then is a new request, never a continuation.
        """
        capture, store = self.capture, self.interaction_store()
        if capture.window:
            return True
        activity = bool(store) and store.load().get("status") == "active"
        offered = self.listen_window is not None and self.listen_window[0] == owner
        if not (activity or offered) or not self.capture_continuity:
            return False
        voice = Voice.of(capture.endpoint)
        # A short request may leave no voice sample of its own; the shared
        # voice profile then stands in. An activity keeps its stricter rule.
        if voice.reference is None and (activity or getattr(self.config, "voice_profile", None) is None):
            if activity:
                self.interaction_update(store.pause("speaker_reference_unavailable"))
            self.tell(owner, "audio", self.adapter.stop_turn, owner)
            return False
        self.note_speaker()
        if capture.endpoint:
            capture.endpoint.close()
        capture.offset = self.capture_continuity.count
        self.new_endpoint(owner, voice, over="window")
        self.monitor_owner = owner
        capture.window = True
        capture.activity = activity
        capture.resume_sent = False
        self.log(
            "interaction.listening",
            session=owner,
            origin_samples=capture.offset,
            activity=activity,
            quiet_ms=None if activity else self.listen_window[1],
            own_voice_sample=voice.reference is not None,
        )
        if self.closes_window and not activity:
            # The window closes by itself after its quiet time (from when the reply stops
            # being audible), whether or not the device says so (monitor_ended).
            delay = self.listen_window[1] / 1000 + max(0.0, self.playback.audible_until - time.monotonic())
            timer = threading.Timer(delay, self._window_over, (owner, self.endpoint_epoch))
            timer.daemon = True
            timer.start()
        return True

    # Whether the session closes the window after a reply itself (the package's sessions);
    # an adapter whose device closes it and says so leaves this False.
    closes_window = False

    def _window_over(self, owner, epoch):
        with self.packet_lock:
            if (
                self.capture.window
                and not self.closed.is_set()
                and self.monitor_owner == owner
                and self.session is None
                and epoch == self.endpoint_epoch
            ):
                self.log("interaction.window_closed", session=owner)
                self.monitor_ended(owner)

    def endpoint_decision(self, owner, kind, data):
        """Inference callbacks never act on a superseded owner/connection."""
        if self.closed.is_set() or owner != self.asr_owner or owner not in {self.session, self.monitor_owner}:
            return
        capture = self.capture
        brain = capture.brain
        if kind == "endpoint":
            if owner != self.session or capture.asr_turn is None or not brain:
                return
            if getattr(brain, "accepted", None) is not None:
                return
            samples = data["stream_samples"]
            capture.boundary = samples
            revision = brain.endpoint()
            if revision is not None:
                capture.asr_turn.request_snapshot(revision, samples, limit=samples)
        elif kind == "speaker":
            self.show_speaker(data)
        elif kind == "resume":
            if brain and getattr(brain, "accepted", None) is not None and self.session == owner:
                # Readiness and resume raced. Seal acknowledgement will dispatch
                # this before allowing the old plan's execution gate to open.
                capture.pending_resume = dict(data)
                return
            if self.monitor_owner == owner:
                self._endpoint_barge(owner, data)
            elif self.session == owner and brain:
                # The voice check's word on this sound goes to the judge of resumes as a hint.
                needed = getattr(getattr(capture.endpoint, "rules", None), "speaker_precommit", None)
                brain.resume(voice=self.voice_hint(data.get("speaker_adjusted"), needed))
                capture.boundary = None
                brain.metrics["resume_confirmation_ms"] = round(data["confirmation_ms"], 2)
        elif kind == "error":
            self.log("endpoint.error", session=owner, **data)
            if brain:
                brain.signal("endpoint", "Desktop speech detection unavailable", state="error")
                brain.cancel("desktop_endpoint_error")
            self.tell(owner, "audio", self.adapter.stop_turn, owner)
        elif kind == "resume_evidence" and brain and not data.get("accepted"):
            # Something that may be the speaker going on is being weighed: an answer
            # already being given holds its pending actions a little longer.
            candidate = getattr(brain, "speech_candidate", None)
            if callable(candidate):
                candidate()
            label = {
                "collecting_cpu_speech": "Speech candidate · checking voice",
                "speaker_reference_unavailable": "Resume unconfirmed · need more voice",
                "speaker_mismatch": "Checking voice · match still low",
            }.get(data.get("reason"))
            if label:
                brain.signal("endpoint", label, state="active")

    def _endpoint_barge(self, owner, data):
        capture = self.capture
        if capture.resume_sent or owner != self.asr_owner or self.closed.is_set():
            return
        interactive_turn = capture.window
        if not interactive_turn and not self.barge_in_allowed():
            self.log("endpoint.resume_observed", session=owner, reason="playback_barge_in_disabled")
            return
        capture.resume_sent = True
        capture.voice = Voice.of(capture.endpoint)
        onset = data["start_samples"] + capture.offset
        # The reply paused instead of cut, while a judge decides.
        paused = not interactive_turn and self.pause.begin(owner, data)
        if capture.brain and not paused:
            capture.brain.cancel("interactive_turn" if interactive_turn else "speech_barge_in")
        # Cancellation can yield while a new wake, or the end of the reply, arrives on the
        # reader thread.
        carrier = self.capture_continuity
        if owner != self.asr_owner or self.closed.is_set() or carrier is None:
            if paused:
                self.pause.end("owner_changed")
            return
        origin = carrier.earliest(max(capture.offset, onset - self.LEAD_IN))
        # Validate availability before asking the device to change owners.
        carrier.prefix(origin)
        following = str(uuid.uuid4())
        pending = {"previous": owner, "next": following, "origin": origin, "stream": carrier.stream}
        capture.handoff = pending

        def expired():
            if self.capture is not capture or capture.handoff is not pending:
                return
            if not self.closed.is_set() and owner == self.asr_owner:
                self.log("endpoint.error", session=owner, reason="continuation_ack_timeout")
                self.tell(owner, "asr", self.adapter.stop_turn, owner)

        timeout = threading.Timer(self.HANDOFF_S, expired)
        timeout.daemon = True
        timeout.start()
        self.tell(
            owner,
            "asr",
            self.adapter.continue_turn,
            owner,
            # A device may start the new turn LEAD_IN samples before the onset it is
            # given, knowing nothing of where this listening began; speech within 0.2 s
            # of that would give it an earlier origin than this one and break the
            # handoff. It is given the onset its rule turns into this origin.
            origin + self.LEAD_IN,
            data["reason"],
            interactive_turn,
            # The device pauses its speaker and keeps what it holds of the reply.
            pause_playback=paused,
            next_turn_id=following,
        )

    def take_back(self, barge):
        """What was heard over the paused reply was not for the assistant: that request is
        dropped whole (no plan, no answer, no recording) and the session listens over the
        reply again. False when the session is closed."""
        old, new, dropped = barge.owner, barge.next, barge.next_turn
        with self.lock:
            if self.closed.is_set():
                return False
            self.asr_owner = old
            self.reply_owner = old
        capture = self.capture
        if dropped is not None:
            dropped.cancel("barge_ignored")
        if self.recognisers:
            self.recognisers.cancel(new)
        if capture.recording:
            capture.recording.close_monitor()
            capture.recording.finish("barge_ignored")
        if capture.endpoint:
            capture.endpoint.close()
        self.session = None
        capture.stopped.set()
        before, stream = barge.capture, self.capture_continuity
        self.capture = Capture(old, before.source, offset=stream.count if stream else 0, brain=barge.turn)
        self.monitor_owner = old
        # Listening over the reply again, as over any reply being played.
        self.new_endpoint(old, before.voice, over="reply")
        self.endpoint_playback(self.capture.endpoint, True)
        return True

    def commit_input(self, owner, cancel):
        """Close capture on answer readiness, without a corrective silence hold."""
        with self.lock:
            if self.closed.is_set() or owner != self.asr_owner:
                raise RuntimeError("Stale input owner")
            capture = self.capture
            capturing = self.session == owner
        if not capturing:
            return
        if not self.tell(
            owner,
            "asr",
            self.adapter.close_mic,
            owner,
            barge_in=self.barge_in_allowed(),
            keep_monitoring=True,
        ):
            raise RuntimeError("Input owner changed")
        deadline = time.monotonic() + 3
        while not capture.stopped.wait(0.02):
            if cancel.is_set() or self.closed.is_set():
                raise RuntimeError("Input commit cancelled")
            with self.lock:
                if owner != self.asr_owner:
                    raise RuntimeError("Input owner changed")
            if time.monotonic() > deadline:
                self.tell(owner, "audio", self.adapter.stop_turn, owner)
                raise TimeoutError("Device did not close capture")
        if capture.pending_resume is not None and owner == self.asr_owner:
            data, capture.pending_resume = capture.pending_resume, None
            self._endpoint_barge(owner, data)

    def stream_speech(self, chunks, owner, cancel, follow_up=False, intermediate=False, listen_ms=None):
        """Speak `chunks` as turn `owner` (Playback.play); `listen_ms`: after it, more speech
        needs no wake word for that long."""
        if intermediate or follow_up:
            listen_ms = None
        if listen_ms:
            listen_ms = int(listen_ms)
            self.offer_listening(owner, listen_ms)
        self.playback.play(chunks, owner, cancel, follow_up, intermediate, listen_ms or None)

    # What the device tells the session. A device adapter calls these one at a time
    # (under packet_lock), in the order its signals arrive.

    def listening_offered(self, turn):
        """The device went on listening after the reply to `turn`."""
        if turn == self.asr_owner:
            self.interactive_monitor(self.asr_owner)

    def start_turn(
        self,
        turn,
        source="wakeword",
        continuous=False,
        interrupted=None,
        transport=None,
        stream_samples=None,
        resume_from=None,
        check=None,
    ):
        """A turn begins: a wake word, a button, or (`continuous`) the handoff of the
        stream to the turn the session asked for in continue_turn. `check` is called
        before the capture opens and may raise to refuse the turn."""
        if self.closed.is_set():
            raise OSError("Connection closed")
        prefix = None
        origin = 0
        # The request heard over a paused reply; any other start of a request ends the
        # pause, and the reply with it.
        barge = self.pause.barge
        if barge is not None and not (continuous and barge.next is None and interrupted == barge.owner):
            self.pause.end("new_wake")
            barge = None
        before = self.capture
        if continuous:
            pending = before.handoff
            carrier = self.capture_continuity
            if (
                not carrier
                or not pending
                or pending["next"] != turn
                or interrupted != pending["previous"]
                or transport != pending["stream"]
                or stream_samples != carrier.count
                or resume_from != pending["origin"]
            ):
                raise ValueError("Invalid continuous capture handoff")
            origin = pending["origin"]
            prefix = carrier.prefix(origin)
            self.log(
                "capture.continued",
                session=turn,
                previous_session=pending["previous"],
                transport_session=carrier.stream,
                stream_samples=carrier.count,
                origin_samples=origin,
                prefix_samples=len(prefix),
            )
        else:
            from ..capture_continuity import CaptureContinuity

            self.capture_continuity = CaptureContinuity(turn)
            self.device_speech_begin = self.device_speech_end = None
            self.stream_base = self.fed
            # A new trigger interrupts the reply: the device drops what it was playing, so
            # the request after the wake word is heard at once.
            self.playback.audible_until = 0.0
        # The voice that went on over the reply, or after it, is this turn's.
        voice = before.voice if before.voice and interrupted == before.turn else Voice()
        self.note_speaker()
        if before.endpoint:
            before.endpoint.close()
        capture = self.capture = Capture(turn, source, origin=origin, offset=origin, woken=not continuous)
        self.monitor_owner = None
        if before.brain and not (barge is not None and before.brain is barge.turn):
            before.brain.cancel("new_wake")
        if before.recording:
            before.recording.close_monitor()
            before.recording.finish("new_wake")
        recording = self.recording_store.begin(turn, self.connection_id) if self.recording_store else None
        capture.recording = recording
        if recording:
            recording.data["device_source"] = source
        with self.lock:
            self.reply_owner = None
            self.asr_owner = turn
        if not continuous:
            self.new_capture()
        if check is not None:
            check()
        self.session = turn
        if self.recording_store:
            self.tell(None, "audio", self.adapter.recording_enabled, turn, recording is not None)
        if not self.recognisers:
            return
        with self.lock:
            self.reply_owner = turn
        # A capture claimed by another tool is only recorded and recognised: no
        # planning, no speech, no actions, no end at a pause.
        if self.claim_capture(turn, continuous, source):
            self.capture_claimed(turn)
        elif self.assistant:
            capture.brain = self.assistant.begin(self, turn)
        brain = capture.brain
        if barge is not None:
            self.pause.attach(barge, turn, brain)

        def publish(data):
            data = dict(data)
            full_text = data.pop("full_text", data["text"])
            if full_text.strip() and not data["error"]:
                capture.words_heard = True
            if data["model"] != getattr(self.recognisers, "primary", data["model"]) and not data["error"]:
                # The second (streaming) recogniser: word evidence for the resume
                # rule and a second hearing for the planner. Never planned on.
                samples = data.get("audio_samples")
                if capture.endpoint and type(samples) is int and not data["final"]:
                    self.endpoint_words(capture.endpoint, samples, len(full_text.split()))
                if brain and callable(getattr(brain, "second_hearing", None)):
                    brain.second_hearing(data["model"], full_text, final=bool(data["final"]))
            boundary = capture.boundary
            tentative = bool(
                boundary is not None and data.get("audio_samples", 0) > boundary and not data["final"]
            )
            if tentative:
                data["tentative"] = True
            try:
                if not self.tell(turn, "asr", self.adapter.show_transcript, turn, data):
                    return
            except OSError:
                self.recognisers.cancel(turn)
                return
            if recording:
                recording.hypothesis(dict(data, text=full_text))
            if brain and not tentative:
                brain.result(dict(data, full_text=full_text))
            self.log(
                "asr.result",
                session=turn,
                model=data["model"],
                final=data["final"],
                error=data["error"],
                characters=len(data["text"]),
            )

        def complete(owner):
            try:
                self.tell(owner, "asr", self.adapter.transcript_done, owner)
            except OSError:
                return
            capture.asr_turn = None
            if recording:
                recording.completed()
            self.log("asr.done", session=owner)

        capture.asr_turn = self.recognisers.begin(turn, publish, complete)
        rules = self.new_endpoint(turn, voice)
        if recording:
            recording.data["desktop_endpointing"] = True
            recording.data["resume_speaker_min"] = rules.speaker
        if continuous:
            if recording:
                recording.data.update(
                    continuous_capture=True,
                    transport_session=self.capture_continuity.stream,
                    prefix_samples=len(prefix),
                    stream_origin_samples=origin,
                )
            # Already decoded audio is replayed at once, without pacing past audio in
            # real time.
            for offset in range(0, len(prefix), FRAME):
                frame = prefix[offset : offset + FRAME].reshape(-1, 1)
                capture.frames.append(frame)
                if recording:
                    recording.write(frame)
                capture.asr_turn.feed(frame)
                capture.endpoint.feed(frame)
            # A short request said after a reply is over before it is recognised as one
            # (the device reported its end 0.8 s before the turn began, and the answer
            # waited 4 s for another).
            ended = self.device_speech_end
            if (
                ended is not None
                and origin < ended <= origin + len(prefix)
                and (self.device_speech_begin or 0) < ended
            ):
                self.log("endpoint.end_carried", session=turn, end_samples=ended - origin)
                self.carried_end(capture.endpoint, ended - origin)

    def wake_audio(self, turn, pcm, speech_from=None):
        """The audio of the wake word that started `turn`: 16 kHz int16 mono, ending exactly
        where the turn's own audio begins (a device whose stream starts before the wake word
        has ended passes the clip cut there, so nothing is heard twice), starting a moment
        before the word. It may come at any time while the turn's capture is open; its
        speech then counts as the request's first for its name (SpeechEndpoint.wake_audio).
        Only the capture the wake word opened takes it: never a handoff (a follow-up or a
        barge-in) or a capture that inherited another's speech. Returns the uses it was
        given to; a turn unknown or over drops it. `speech_from`: the sample of `pcm` where
        the device's own wake word detector located the word, when it knows (the name and
        the reference then take `pcm[speech_from:]` as its speech)."""
        pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
        with self.packet_lock:
            endpoint = self.capture.endpoint
            reason = None
            if turn != self.session:
                reason = "turn_over" if turn == self.asr_owner else "unknown_turn"
            elif not self.capture.woken:
                reason = "handoff"
            elif not len(pcm):
                reason = "empty"
            elif endpoint is not None and getattr(endpoint, "inherited", False):
                reason = "inherited"
            if reason:
                self.log("wake_audio.dropped", session=turn, reason=reason, samples=len(pcm))
                return []
            uses = []
            if self.wake_naming and callable(getattr(endpoint, "wake_audio", None)):
                endpoint.wake_audio(pcm, speech_from)
                uses.append("naming")
            self.log("wake_audio.given", session=turn, samples=len(pcm), speech_from=speech_from, uses=uses)
            return uses

    def carried_end(self, endpoint, sample):
        """The device's own end of speech, heard before this turn began, given to its
        endpoint (`device_speech_end`, which an adapter with a detector keeps)."""
        endpoint.device_score(sample, 1.0)

    def accepts_audio(self, stream):
        """Whether audio of this capture stream belongs to a turn now (checked before decoding,
        so old audio cannot reach a new turn)."""
        carrier = self.capture_continuity
        if carrier:
            return stream == carrier.stream and bool(self.session or self.monitor_owner)
        return stream in {self.session, self.monitor_owner}

    def feed_frame(self, stream, frame):
        """One frame (FRAME samples, int16) of the capture stream `stream`. Without echo
        cancellation the frames heard while the reply may be audible reach nothing as
        sound: they are kept as silence, so every clock stays in step."""
        if not self.echo_cancellation and self.playback.audible():
            frame = np.zeros_like(frame)
        capture = self.capture
        carrier = self.capture_continuity
        if carrier:
            carrier.feed(frame)
        if capture.endpoint:
            capture.endpoint.feed(frame)
        if self.session is not None:
            # Retain at most the current bounded utterance, never an idle-room stream.
            if len(capture.frames) >= MAX_FRAMES:
                return self.capture_limit()
            capture.frames.append(frame)
            if len(capture.frames) == self.NOTHING_SAID_S * RATE // FRAME and self.nothing_said():
                return self.capture_unused()
            if capture.recording and not capture.recording.closed:
                if not capture.recording.write(frame):
                    self.tell(None, "audio", self.adapter.recording_enabled, self.asr_owner, False)
            asr_turn = capture.asr_turn
            if asr_turn:
                # Also after an end-of-speech proposal: new words are evidence that the
                # speaker went on. Until then what they add is tentative (start_turn: publish).
                asr_turn.feed(frame)
        elif self.monitor_owner and (carrier or stream == self.monitor_owner) and capture.recording:
            capture.recording.monitor_write(frame)

    def capture_limit(self):
        """The open capture is as long as one may be (asr.limits), with no end of speech: the
        session closes it, and what was heard is answered like any request."""
        turn = self.session
        self.log("capture.limit", session=turn)
        self.tell(
            turn,
            "asr",
            self.adapter.close_mic,
            turn,
            barge_in=self.barge_in_allowed(),
            keep_monitoring=False,
        )
        self.capture_ended(turn, {"session": turn, "reason": "duration_limit"})

    def nothing_said(self):
        """Whether no speech and no word was heard since the open capture began. Never for a
        capture another tool took (claim_capture): it records whatever there is."""
        capture = self.capture
        endpoint = capture.endpoint
        if capture.words_heard or endpoint is None or capture.brain is None:
            return False
        return not endpoint.heard()

    def capture_unused(self):
        """Nobody spoke: the capture and its turn end in silence."""
        turn = self.session
        self.log("capture.nothing_said", session=turn)
        self.tell(turn, "asr", self.adapter.stop_turn, turn)
        self.turn_cancelled(turn, {"session": turn, "reason": "nothing_said"})

    def turn_cancelled(self, turn, data=None):
        """The device ended the capture and the turn (`data`: reason, continuous_capture)."""
        self._ended("session.cancel", turn, {"session": turn} if data is None else data)

    def playback_done(self, turn, data=None):
        """The device drained a reply (`data`: speech_id, intermediate, interactive_listening)."""
        self._ended("playback.complete", turn, {"session": turn} if data is None else data)

    def _ended(self, name, turn, data):
        barge = self.pause.barge
        if (
            barge is not None
            and name == "session.cancel"
            and turn in (barge.owner, barge.next)
            and not (turn == barge.owner and data.get("continuous_capture") is True)
        ):
            # The device ended the request heard over the reply, or the reply: no resuming.
            self.pause.end("show_" + str(data.get("reason", "cancelled"))[:40])
        capture = self.capture
        if (
            capture.handoff
            and capture.handoff["previous"] == turn
            and (
                (name == "session.cancel" and data.get("continuous_capture") is True)
                # The cut reply reported drained while its stream is being handed over
                # (a device that reports it when the turn ends): the handoff ends the turn.
                or (name == "playback.complete" and data.get("intermediate") is not True)
            )
        ):
            # The following ordered start of a turn changes the logical owner; the
            # physical stream and its decoder must remain untouched between them.
            return
        if name == "playback.complete" and data.get("intermediate") is True:
            return self.playback.drained(turn, data.get("speech_id"))
        if (
            name == "playback.complete"
            and turn == self.asr_owner
            and data.get("interactive_listening") is True
            and self.interactive_monitor(turn)
        ):
            return
        if turn == self.asr_owner and capture.endpoint:
            capture.endpoint.close()
            capture.endpoint = None
        if turn == self.monitor_owner:
            self.monitor_owner = None
        if turn == self.asr_owner:
            self.capture_continuity = None
        if capture.recording and capture.recording.owner == turn:
            capture.recording.close_monitor()
        if capture.recording and capture.recording.owner == turn and name == "session.cancel":
            capture.recording.finish(data.get("reason", "cancelled"), data)
        if name == "session.cancel":
            self.capture_finished(turn, data.get("reason", "cancelled"))
        if self.recognisers and name == "session.cancel":
            if capture.brain and capture.brain.owner == turn:
                capture.brain.cancel(data.get("reason", "cancelled"))
            with self.lock:
                if turn == self.asr_owner:
                    self.asr_owner = None
            self.recognisers.cancel(turn)
            if capture.asr_turn and capture.asr_turn.owner == turn:
                capture.asr_turn = None
        if turn == self.session:
            self.session = None
            capture.frames = []
        with self.lock:
            if turn == self.reply_owner:
                self.reply_owner = None

    def capture_ended(self, turn, data):
        """The device closed the capture (`data`: reason, monitoring: it goes on streaming)."""
        if turn != self.session:
            return
        capture = self.capture
        if capture.recording:
            capture.recording.finish(data.get("reason", "speech_end"), data)
        self.capture_finished(self.session, data.get("reason", "speech_end"))
        if capture.brain:
            capture.brain.end_audio()
        if data.get("monitoring") is True:
            self.monitor_owner = self.session
            if capture.endpoint:
                capture.endpoint.committed()
        frames = capture.frames
        capture.frames = []
        self.log("capture.levels", session=self.session, **audio_levels(frames))
        if self.recognisers and capture.asr_turn:
            if frames and data.get("reason") in {
                "hybrid_eos",
                "duration_limit",
                "max_stream",
                "assistant_ready",
            }:
                capture.asr_turn.finish(limit=capture.boundary)
            else:
                self.recognisers.cancel(self.session)
                capture.asr_turn = None
        self.captured(self.session, frames, data.get("reason"))
        self.session = None
        capture.stopped.set()

    def monitor_ended(self, turn):
        """The device stopped streaming after the capture of `turn` closed."""
        if turn != self.monitor_owner:
            return
        self.monitor_owner = None
        capture = self.capture
        if capture.endpoint:
            capture.endpoint.close()
            capture.endpoint = None
        if capture.recording:
            capture.recording.close_monitor()
        if capture.window:
            store = self.interaction_store()
            if store and capture.activity:
                self.interaction_update(store.pause("quiet_timeout"))
            capture.window = False

    def handoff_rejected(self, turn):
        """The device refused continue_turn."""
        if turn == self.asr_owner and self.capture.handoff:
            self.log("endpoint.error", session=self.asr_owner, reason="continuation_rejected")
            barge = self.pause.barge
            if barge is not None and barge.owner == self.asr_owner and barge.next is None:
                # The reply was only held here, the device never paused: it goes on.
                self.capture.handoff = None
                self.pause.end("continuation_rejected", verdict="ignore")
                return
            owner = self.asr_owner
            self.tell(owner, "asr", self.adapter.stop_turn, owner)

    def pause_answered(self, turn, paused):
        """The device answered a pause request: whether it had something playing to pause."""
        barge = self.pause.barge
        if barge is not None and turn == barge.owner and not paused:
            # Nothing was playing to pause: the barge-in cuts the reply as before.
            self.pause.end("show_not_playing")

    def resume_rejected(self, turn):
        """The device cannot resume a paused reply (it no longer holds it)."""
        brain = self.capture.brain
        if turn == self.asr_owner and brain and brain.owner == turn:
            brain.cancel("speech_barge_in")
            self.tell(turn, "asr", self.adapter.stop_turn, turn)

    def close_turns(self):
        """The connection is gone: end every turn, endpoint, recording and pause."""
        self.closed.set()
        # Not in the middle of a packet or a turn that starts (start_turn refuses from now on).
        with self.packet_lock:
            store = self.interaction_store()
            if store:
                store.pause("disconnect")
            capture = self.capture
            self.capture_continuity = None
            capture.handoff = None
            if capture.endpoint:
                capture.endpoint.close()
                capture.endpoint = None
            self.monitor_owner = None
            # A paused reply cannot resume without the device.
            self.pause.close()
            if capture.brain:
                capture.brain.cancel("disconnect")
            if capture.recording:
                capture.recording.finish("disconnect")
                capture.recording.close_monitor()
            if self.recognisers and capture.asr_turn:
                self.recognisers.cancel(capture.asr_turn.owner)
            capture.asr_turn = None
            self.session = None
            capture.frames = []
            self.reply_owner = None
            self.asr_owner = None

    # Conveniences for an adapter without its own framing (DeviceSession uses them).

    connection_id = None

    def begin(self, trigger=Trigger.BUTTON, turn_id=None):
        """Start a turn now; returns its id."""
        turn = turn_id or str(uuid.uuid4())
        with self.packet_lock:
            try:
                self.start_turn(turn, source=Trigger(trigger).value)
            except Exception:
                # The assistant could not begin (no planner, say): no capture stays open.
                self.turn_cancelled(turn, {"session": turn, "reason": "failed"})
                raise
        return turn

    def stream_id(self):
        """The capture stream audio is fed to now, or None when nothing listens."""
        carrier = self.capture_continuity
        return carrier.stream if carrier else (self.session or self.monitor_owner)

    def feed(self, pcm):
        """Microphone audio: int16 mono at 16 kHz, any length. Ignored while nothing listens."""
        pending = getattr(self, "_pending_pcm", np.empty(0, dtype=np.int16))
        pending = np.concatenate((pending, np.asarray(pcm, dtype=np.int16).reshape(-1)))
        count = len(pending) // FRAME * FRAME
        self._pending_pcm = pending[count:].copy()
        for offset in range(0, count, FRAME):
            frame = pending[offset : offset + FRAME].reshape(-1, 1)
            with self.packet_lock:
                stream = self.stream_id()
                if stream is not None and self.accepts_audio(stream):
                    self.feed_frame(stream, frame)
                self.fed += FRAME

    def device_score(self, sample, probability):
        """The device's one optional score: at `sample` (samples fed since the session
        began), its probability that the person has finished speaking (near 1) or is
        speaking or starting again (near 0). Counted with the device score weight;
        ignored at weight 0 (the engine then decides alone)."""
        with self.packet_lock:
            endpoint = self.capture.endpoint
            if not self.device_weight or endpoint is None or type(sample) is not int:
                return False
            at = sample - self.stream_base - self.capture.offset
            if at < 0:
                return False
            return endpoint.device_score(at, probability)

    def hand_over(self, source="bargein"):
        """Carry out the handoff asked for in continue_turn, as a device with one capture
        stream does: the old turn ends and the next begins on the same stream. Returns
        the new turn's id, or None when no handoff is pending."""
        with self.packet_lock:
            pending, carrier = self.capture.handoff, self.capture_continuity
            if not pending or not carrier:
                return None
            previous = pending["previous"]
            self.turn_cancelled(
                previous, {"session": previous, "reason": "speech_barge_in", "continuous_capture": True}
            )
            self.start_turn(
                pending["next"],
                source=source,
                continuous=True,
                interrupted=previous,
                transport=pending["stream"],
                stream_samples=carrier.count,
                resume_from=pending["origin"],
            )
            return pending["next"]
