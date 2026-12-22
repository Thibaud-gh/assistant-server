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

The names of the state below are those of the code this was extracted from: `session`
is the turn whose capture is open, `asr_owner` the turn the recogniser and the device's
capture belong to, `reply_owner` the turn allowed to play, `monitor_owner` the turn
listening after its capture closed (for a resume, a barge-in or a follow-up). The
assistant's turns read `progress_speech` (the device plays interim speech) and
`ready_response` (it closes its capture on an early commit) by those names.
"""

from __future__ import annotations

import math
import os
import threading
import time
from types import SimpleNamespace
import uuid

import numpy as np

from ..asr.limits import MAX_FRAMES, MAX_SAMPLES
from .adapter import FRAME, RATE, Speech, Trigger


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


class DeviceActions:
    """The device's state and declared actions, as an assistant turn asks for them
    (`engine.gateway.dispatch(request)`), from the adapter's optional `state()` and
    `perform(action, arguments, request_id)`."""

    def __init__(self, device):
        self.device = device

    def dispatch(self, request):
        action = request.get("action")
        if action == "skills.state":
            state = getattr(self.device, "state", None)
            return {"status": "completed", "state": dict(state()) if callable(state) else {}}
        perform = getattr(self.device, "perform", None)
        if not callable(perform):
            return {"status": "unavailable"}
        result = perform(action, dict(request.get("arguments") or {}), request.get("request_id"))
        return result if isinstance(result, dict) else {"status": str(result)}


class TurnEngine:
    """The turn state machine for one device connection (see the module docstring)."""

    # Device state and actions for the assistant's turns (DeviceActions), or None.
    gateway = None

    # (Endpoint class, ResumeRules class), when the engine decides end of speech itself.
    endpoint_types = None
    # The CPU models of the package's own endpoint (endpoint.models.EndpointModels, or any
    # object with `turn` and `turn_stream()`); None: those of the data folder.
    models = None
    # A local sink for the microphone audio (a speaker to monitor it), or None.
    monitor_output = None
    # The voice bar in the window after a reply when demo_people() gives stand-in voices.
    DEMO_WINDOW_SPEAKER = None
    # Samples of audio before a speech onset a handed-over turn starts with (0.2 s): a
    # device may keep this much lead-in before the onset it is given (continue_turn).
    LEAD_IN = 3200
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
        resume_asr=None,
        no_speculative_eou=False,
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
        is named (DeviceSession gives the people enrolled in the assistant's data folder).
        `resume_asr` is accepted and ignored: the recognisers always go on hearing after an
        end-of-speech proposal.

        The engine starts with the mechanics of a device that streams one capture across
        turns: interim speech (`progress_speech`), an early commit (`ready_response`), its
        own end of speech (`session_endpointing`) and the handoff on one stream
        (`continuous_capture`). An adapter whose device lacks one sets it False."""
        self._adapter = adapter
        self.config = SimpleNamespace(
            turn_models=turn_models,
            resume_settings=resume_settings,
            voice_profile=voice_profile,
            voice_people=voice_people,
            speech_levels=speech_levels,
            no_speculative_eou=no_speculative_eou,
            data=data,
        )
        self.endpoint_types = endpoint
        self.models = models
        self.gateway = DeviceActions(adapter)
        self._init_state(log or (lambda event, **fields: None), assistant, asr, recordings)
        self.closes_window = True
        self.echo_cancellation = bool(echo_cancellation)
        self.device_weight = float(device_score_weight)
        self.progress_speech = True
        self.ready_response = True
        self.session_endpointing = True
        self.continuous_capture = True
        # Pausing a reply for a judge listens over it: only with echo cancellation (barge_ready).
        self.can_pause_playback = bool(can_pause_playback)

    def _init_state(self, log, assistant, asr, recordings):
        self.log = log
        # Reentrant: a frame of a reply is checked against a pause and sent under it (send_speech).
        self.lock = threading.RLock()
        # One device signal or audio frame at a time against a barge-in verdict acted on
        # from another thread (barge_settled).
        self.packet_lock = threading.RLock()
        self.reply_owner = None
        self.asr_owner = None
        self.session = None
        self.frames = []
        self.play_frames = 0
        self.closed = threading.Event()
        self.recognisers = asr
        self.asr_turn = None
        self.recording_store = recordings
        self.recording = None
        self.assistant = assistant
        self.brain_turn = None
        self.capture_source = "wakeword"
        self.speculative_eou = False
        self.endpoint_generation = -1
        self.progress_speech = False
        self.speech_waiters = {}
        self.ready_response = False
        self.capture_stopped = threading.Event()
        self.capture_stopped.set()
        self.session_endpointing = False
        self.turn_endpoint = None
        self.monitor_owner = None
        self.endpoint_boundary = None
        # Whether a recogniser has written any word of the open capture (nothing_said).
        self.words_heard = False
        self.pending_resume = None
        self.inherited_reference = None
        self.resume_sent = False
        self.continuous_capture = False
        self.capture_continuity = None
        # Speech over a reply pauses it while a judge decides: whether the device can
        # pause its speaker, the barge-in in progress, a judge process started with the
        # reply, and the reply whose audio is being sent now.
        self.can_pause_playback = False
        self.barge = None
        self.barge_warm = None
        self.speaking = None
        self.speaking_since = None
        self.endpoint_offset = 0
        self.continuation_pending = None
        self.interactive_waiting = False
        # (owner, quiet ms): after this reply more speech needs no wake word.
        self.listen_window = None
        self.device_speech_begin = self.device_speech_end = None
        self.wait_activity = False
        self.endpoint_epoch = 0
        self.recording_origin = 0
        # Whether the microphone is echo-cancelled by the device. An adapter that does not
        # go through __init__ keeps listening over its replies.
        self.echo_cancellation = True
        # The device score's weight for the package's own endpoint; None: the endpoint's
        # own default.
        self.device_weight = None
        # Without echo cancellation: the microphone reaches no detector before this moment
        # (monotonic seconds; the last reply frame sent plus output_latency_s).
        self.audible_until = 0.0
        # Microphone samples fed through feed() since the session began, and where the
        # current capture stream began on that clock (for device_score positions).
        self.fed = 0
        self.stream_base = 0
        # The turn whose capture its wake word opened (start_turn, not a handoff), and what
        # the wake word's own audio is used for (wake_audio), read once:
        # ASSISTANT_SERVER_WAKE_AUDIO_NAMING=0 turns its use for the speaker's name off.
        # Its use by the recogniser is experimental and off unless
        # ASSISTANT_SERVER_WAKE_AUDIO_RECOGNITION=1: on a first check it heard no short
        # request better, and sometimes merged the wake word into the request.
        self.wake_capture = None
        self.wake_naming = os.environ.get("ASSISTANT_SERVER_WAKE_AUDIO_NAMING", "1") != "0"
        self.wake_recognition = os.environ.get("ASSISTANT_SERVER_WAKE_AUDIO_RECOGNITION") == "1"

    @property
    def adapter(self):
        return self._adapter

    def _tell(self, owner, scope, call, *args, **kwargs):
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
        if name == "assistant.done":
            return self._tell(owner, scope, self.adapter.end_turn, turn, data)
        if name == "assistant.event":
            return self._tell(owner, scope, self.adapter.show_progress, turn, data)
        handler = getattr(self.adapter, "event", None)
        return self._tell(owner, scope, handler, name, data) if callable(handler) else False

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

    def new_barge(self, owner, turn, reply, settle, log, judge=None, voice=None, spoken_s=None, request=None):
        """A reply paused at a barge-in while a judge decides (judges.barge.Barge)."""
        from ..judges import barge

        return barge.Barge(
            owner,
            turn,
            reply,
            settle,
            log,
            judge=judge,
            factory=self.new_barge_judge,
            voice=voice,
            spoken_s=spoken_s,
            request=request,
        )

    def new_barge_judge(self):
        """A judge process for a barge-in: the assistant's (judges.barge.new_judge)."""
        from ..judges import barge

        return barge.new_judge(self.assistant)

    def barge_mark(self, turn, event, **values):
        """A line in a turn's timeline, when it keeps one."""
        method = getattr(turn, "mark", None)
        if callable(method):
            method(event, **values)

    def refresh_input(self, owner, revision):
        with self.lock:
            if self.closed.is_set() or owner != self.asr_owner:
                raise RuntimeError("Stale input owner")
            turn = self.asr_turn
            if self.session != owner or turn is None:
                return None
        with turn.condition:
            target = turn.count
        limit = self.endpoint_boundary if self.session_endpointing else None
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
        return getattr(getattr(self, "brain_turn", None), "assistant", None) or self.assistant

    def speaker(self):
        """Who the current request's voice was recognised as ({"id", "name"}), or None."""
        endpoint = self.turn_endpoint
        return endpoint.speaker() if endpoint else None

    def new_endpoint(
        self,
        owner,
        reference=None,
        recording=None,
        monitor=False,
        quiet=False,
        who=None,
        heard=None,
        reference_samples=None,
    ):
        Endpoint, ResumeRules = self.endpoint_classes()
        options = self.endpoint_options(Endpoint)

        self.endpoint_epoch += 1
        epoch = self.endpoint_epoch
        settings = getattr(self.config, "resume_settings", None)
        rules = settings.snapshot() if settings else ResumeRules()
        demo_people = self.demo_people()
        if demo_people is not None and monitor and quiet and self.DEMO_WINDOW_SPEAKER is not None:
            # The window after a reply, with stand-in voices (a demo): their own, lower
            # voice bar. The assistant's own echo is still refused by its likeness to the
            # assistant's voice.
            import dataclasses

            rules = dataclasses.replace(rules, speaker_precommit=self.DEMO_WINDOW_SPEAKER)

        def callback(kind, data):
            if epoch == self.endpoint_epoch:
                self.endpoint_decision(owner, kind, data)

        origin = self.endpoint_offset
        skew = origin - self.recording_origin

        def trace(row):
            if not recording:
                return
            row = dict(row, endpoint_origin_samples=origin)
            for field in ("samples", "endpoint_samples", "onset_samples"):
                if type(row.get(field)) is int:
                    row[field] += skew
            recording.endpoint_trace(row)

        self.turn_endpoint = Endpoint(
            self.config.turn_models,
            callback,
            trace=trace,
            reference=reference,
            # How much speech that voice sample was made from (its scores are adjusted).
            reference_samples=reference_samples,
            rules=rules,
            monitor=monitor,
            # Stand-in voices (a demo) are checked against themselves, not the people's.
            profile=None if demo_people is not None else getattr(self.config, "voice_profile", None),
            quiet=quiet,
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
            who=who if reference is not None else None,
            # And what that voice said goes on counting towards its name.
            heard=heard,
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
        endpoint = self.turn_endpoint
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
            self._tell(owner, "asr", self.adapter.ignore_voice, owner, reason)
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
            self._tell(turn, "asr", self.adapter.name_speaker, turn, data.get("id"), data.get("name"))
        except OSError:
            pass

    def reply_playing(self, owner, playing):
        """Tell the endpoint listening over a reply that it starts or stops being played."""
        endpoint = self.turn_endpoint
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
        endpoint = self.turn_endpoint
        try:
            return None if endpoint is None else endpoint.likeness(self.assistant_voice())
        except Exception:
            return None

    def cross_talk(self):
        """This capture sounds like people talking to each other (SpeechEndpoint.cross_talk)."""
        endpoint = self.turn_endpoint
        try:
            return bool(endpoint is not None and endpoint.cross_talk())
        except Exception:
            return False

    # The device keeps the microphone open after a reply when it is told how long.
    listens_after_reply = True

    def offer_listening(self, owner, quiet_ms):
        """After the reply to this turn, more speech needs no wake word for quiet_ms."""
        self.listen_window = (owner, int(quiet_ms))

    def interactive_monitor(self, owner):
        """The device went on listening after a reply: watch for the same voice.

        Either an activity is running (it waits two minutes) or this turn was
        offered a short window (3 s after a reply, 15 s while a skill is built).
        What is said then is a new request, never a continuation.
        """
        store = self.interaction_store()
        if self.interactive_waiting:
            return True
        activity = bool(store) and store.load().get("status") == "active"
        offered = self.listen_window is not None and self.listen_window[0] == owner
        if not (activity or offered) or not self.capture_continuity:
            return False
        reference = self.turn_endpoint.speaker_reference() if self.turn_endpoint else None
        # A short request may leave no voice sample of its own; the shared
        # voice profile then stands in. An activity keeps its stricter rule.
        if reference is None and (activity or getattr(self.config, "voice_profile", None) is None):
            if activity:
                self.interaction_update(store.pause("speaker_reference_unavailable"))
            self._tell(owner, "audio", self.adapter.stop_turn, owner)
            return False
        who = self.turn_endpoint.who if self.turn_endpoint else None
        heard = self.turn_endpoint.heard() if self.turn_endpoint else None
        samples = getattr(self.turn_endpoint, "reference_samples", None)
        self.note_speaker()
        if self.turn_endpoint:
            self.turn_endpoint.close()
        self.endpoint_offset = self.capture_continuity.count
        # The reply is over: nothing is playing while this monitor listens.
        self.new_endpoint(
            owner,
            reference,
            self.recording,
            monitor=True,
            quiet=True,
            who=who,
            heard=heard,
            reference_samples=samples,
        )
        self.monitor_owner = owner
        self.interactive_waiting = True
        self.wait_activity = activity
        self.resume_sent = False
        self.log(
            "interaction.listening",
            session=owner,
            origin_samples=self.endpoint_offset,
            activity=activity,
            quiet_ms=None if activity else self.listen_window[1],
            own_voice_sample=reference is not None,
        )
        if self.closes_window and not activity:
            # The window closes by itself after its quiet time (from when the reply stops
            # being audible), whether or not the device says so (monitor_ended).
            delay = self.listen_window[1] / 1000 + max(0.0, self.audible_until - time.monotonic())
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
                self.interactive_waiting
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
        if kind == "endpoint":
            if owner != self.session or self.asr_turn is None or not self.brain_turn:
                return
            if getattr(self.brain_turn, "accepted", None) is not None:
                return
            samples = data["stream_samples"]
            self.endpoint_boundary = samples
            revision = self.brain_turn.endpoint()
            if revision is not None:
                self.asr_turn.request_snapshot(revision, samples, limit=samples)
        elif kind == "speaker":
            self.show_speaker(data)
        elif kind == "resume":
            if (
                self.brain_turn
                and getattr(self.brain_turn, "accepted", None) is not None
                and self.session == owner
            ):
                # Readiness and resume raced. Seal acknowledgement will dispatch
                # this before allowing the old plan's execution gate to open.
                self.pending_resume = dict(data)
                return
            if self.monitor_owner == owner:
                self._endpoint_barge(owner, data)
            elif self.session == owner and self.brain_turn:
                # The voice check's word on this sound goes to the judge of resumes as a hint.
                needed = getattr(getattr(self.turn_endpoint, "rules", None), "speaker_precommit", None)
                self.brain_turn.resume(voice=self.voice_hint(data.get("speaker_adjusted"), needed))
                self.endpoint_boundary = None
                self.brain_turn.metrics["resume_confirmation_ms"] = round(data["confirmation_ms"], 2)
        elif kind == "error":
            self.log("endpoint.error", session=owner, **data)
            if self.brain_turn:
                self.brain_turn.signal("endpoint", "Desktop speech detection unavailable", state="error")
                self.brain_turn.cancel("desktop_endpoint_error")
            self._tell(owner, "audio", self.adapter.stop_turn, owner)
        elif kind == "resume_evidence" and self.brain_turn and not data.get("accepted"):
            # Something that may be the speaker going on is being weighed: an answer
            # already being given holds its pending actions a little longer.
            candidate = getattr(self.brain_turn, "speech_candidate", None)
            if callable(candidate):
                candidate()
            label = {
                "collecting_cpu_speech": "Speech candidate · checking voice",
                "speaker_reference_unavailable": "Resume unconfirmed · need more voice",
                "speaker_mismatch": "Checking voice · match still low",
            }.get(data.get("reason"))
            if label:
                self.brain_turn.signal("endpoint", label, state="active")

    def _endpoint_barge(self, owner, data):
        if self.resume_sent or owner != self.asr_owner or self.closed.is_set():
            return
        interactive_turn = self.interactive_waiting
        if not interactive_turn and not self.barge_in_allowed():
            self.log("endpoint.resume_observed", session=owner, reason="playback_barge_in_disabled")
            return
        self.resume_sent = True
        reference = self.turn_endpoint.speaker_reference() if self.turn_endpoint else None
        self.inherited_reference = (
            owner,
            reference,
            self.turn_endpoint.who if self.turn_endpoint else None,
            self.turn_endpoint.heard() if self.turn_endpoint else None,
            getattr(self.turn_endpoint, "reference_samples", None),
        )
        onset = data["start_samples"] + self.endpoint_offset
        # The reply paused instead of cut, while a judge decides (new_barge).
        paused = not interactive_turn and self.pause_voice(owner, data, onset)
        if self.brain_turn and not paused:
            self.brain_turn.cancel("interactive_turn" if interactive_turn else "speech_barge_in")
        # Cancellation can yield while a new wake arrives on the reader thread.
        if owner != self.asr_owner or self.closed.is_set():
            if paused:
                self.barge_end("owner_changed")
            return
        request = {
            "session": owner,
            "start_samples": onset,
            "reason": data["reason"],
            "interactive_turn": interactive_turn,
        }
        if paused:
            # The device pauses its speaker and keeps what it holds of the reply.
            request["pause_playback"] = True
        if self.continuous_capture and self.capture_continuity:
            origin = self.capture_continuity.earliest(max(self.endpoint_offset, onset - self.LEAD_IN))
            # A device may start the new turn LEAD_IN samples before the onset it is
            # given, knowing nothing of where this listening began; speech within 0.2 s
            # of that would give it an earlier origin than this one and break the
            # handoff. It is given the onset its rule turns into this origin.
            request["start_samples"] = origin + self.LEAD_IN
            # Validate availability before asking the device to change owners.
            self.capture_continuity.prefix(origin)
            request["next_session"] = str(uuid.uuid4())
            pending = {
                "previous": owner,
                "next": request["next_session"],
                "origin": origin,
                "stream": self.capture_continuity.stream,
            }
            self.continuation_pending = pending

            def expired():
                if (
                    self.continuation_pending is pending
                    and not self.closed.is_set()
                    and owner == self.asr_owner
                ):
                    self.log("endpoint.error", session=owner, reason="continuation_ack_timeout")
                    self._tell(owner, "asr", self.adapter.stop_turn, owner)

            timeout = threading.Timer(3, expired)
            timeout.daemon = True
            timeout.start()
        self._tell(
            owner,
            "asr",
            self.adapter.continue_turn,
            owner,
            request["start_samples"],
            request["reason"],
            interactive_turn,
            pause_playback=bool(request.get("pause_playback")),
            next_turn_id=request.get("next_session"),
        )

    def barge_ready(self):
        """Whether speech over a reply can pause it instead of cutting it: the device can
        pause its speaker, the capture goes on as one stream, and the assistant has it on."""
        assistant = getattr(self, "assistant", None)
        return bool(
            self.can_pause_playback
            and self.continuous_capture
            and self.capture_continuity
            and getattr(assistant, "barge_pause", False)
            and self.capture_source != "replay"
        )

    def pause_voice(self, owner, data, onset):
        """Speech over the reply: hold it and let a judge decide whether the speech was
        meant for the assistant. False when this reply cannot be paused (no capability, a
        request that would continue in the next turn, the reply already sent whole, or still
        being made by a voice that must leave the GPU to the recognisers): the barge-in then
        cuts the answer."""
        turn = self.brain_turn
        carries = getattr(turn, "carries", None)
        if not self.barge_ready() or turn is None or getattr(turn, "owner", None) != owner:
            return False
        if not callable(carries) or not hasattr(turn, "barge") or carries("speech_barge_in"):
            # An early answer whose request is still settling: the speaker goes on with it.
            return False
        try:
            # The handoff must be possible before anything is held (as checked below).
            self.capture_continuity.prefix(max(self.endpoint_offset, onset - self.LEAD_IN))
        except ValueError:
            return False
        child = getattr(turn, "accepted", None) or turn
        reply = getattr(child, "planned_speech", "") or ""
        request = getattr(child, "request_text", "") or getattr(turn, "candidate_text", "") or ""
        endpoint = self.turn_endpoint
        reference = endpoint.speaker_reference() if endpoint else None
        rules = getattr(endpoint, "rules", None)
        with self.lock:
            if self.speaking != owner or self.barge is not None or self.closed.is_set():
                # The reply has been sent whole: nothing is left to hold.
                return False
            keep = getattr(self.recognisers, "keep_speech", None)
            if callable(keep) and not keep(owner):
                # Its audio is still being made and cannot go on beside the new capture.
                return False
            warm, self.barge_warm = self.barge_warm, None
            if warm is not None and warm[0] != owner:
                warm[1].close()
                warm = None
            spoken = time.monotonic() - self.speaking_since if self.speaking_since else None
            barge = self.new_barge(
                owner,
                turn,
                reply,
                self.barge_settled,
                self.log,
                judge=warm[1] if warm else None,
                voice=self.voice_hint(data.get("speaker_adjusted"), getattr(rules, "speaker", None)),
                spoken_s=spoken,
                request=request,
            )
            barge.source = self.capture_source
            # The voice of the request this reply answers, for listening over it again.
            barge.sample = (
                reference,
                endpoint.who if endpoint else None,
                endpoint.heard() if endpoint else None,
                getattr(endpoint, "reference_samples", None),
            )
            self.barge = barge
        barge.start()
        self.log(
            "barge.paused",
            session=owner,
            spoken_ms=None if spoken is None else round(spoken * 1000),
            reply_words=len(reply.split()),
            warm_judge=warm is not None,
            speaker_similarity=data.get("speaker_similarity"),
            speaker_adjusted=data.get("speaker_adjusted"),
        )
        self.barge_mark(turn, "barge.paused", spoken_ms=None if spoken is None else round(spoken * 1000))
        return True

    def barge_attach(self, barge, owner, turn):
        """The request heard over the paused reply has begun on the device."""
        if turn is None or not hasattr(turn, "barge"):
            self.barge_end("no_request")
            return
        turn.barge = barge

        def words():
            return getattr(turn, "latest_text", "") or getattr(turn, "second_tail", "") or ""

        barge.attach(owner, turn, words)
        self.barge_mark(turn, "barge.listening", over=barge.owner)

    def barge_end(self, why, verdict="continue"):
        """Something other than the judge ends the pause in progress (Barge.abandon)."""
        barge = self.barge
        if barge is not None:
            barge.abandon(why, verdict)

    def barge_settled(self, barge, verdict, why):
        """The verdict on a paused reply (Barge.settle): resume it, or stop it for good.
        Called once, before its held audio is released."""
        paused_ms = barge.paused_ms()
        try:
            # Not in the middle of a packet the reader thread is handling (Session.run).
            with self.packet_lock:
                # Something the reader handled since the verdict (a wake word, a cancel) may
                # have ended both the reply and the request heard over it: nothing resumes.
                if verdict == "ignore" and self.asr_owner in (barge.owner, barge.next):
                    self._barge_resume(barge, paused_ms, why)
                else:
                    self._barge_stop(barge, paused_ms, why)
        finally:
            with self.lock:
                if self.barge is barge:
                    self.barge = None

    def _barge_resume(self, barge, paused_ms, why):
        old, new = barge.owner, barge.next
        if new is None:
            # The device never paused (it refused the handoff): the reply simply goes on.
            self.log("barge.resumed", session=old, paused_ms=paused_ms, why=why, show_paused=False)
            self.barge_mark(barge.turn, "barge.resumed", paused_ms=paused_ms, why=why)
            return
        dropped = barge.next_turn
        with self.lock:
            if self.closed.is_set():
                return
            self.asr_owner = old
            self.reply_owner = old
        # The request heard over the reply is dropped whole: no plan, no answer, no recording.
        if dropped is not None:
            dropped.cancel("barge_ignored")
        if self.recognisers:
            self.recognisers.cancel(new)
        if self.asr_turn is not None and getattr(self.asr_turn, "owner", new) == new:
            self.asr_turn = None
        if self.recording and self.recording.owner == new:
            self.recording.close_monitor()
            self.recording.finish("barge_ignored")
            self.recording = None
        if self.turn_endpoint:
            self.turn_endpoint.close()
            self.turn_endpoint = None
        self.session = None
        self.frames = []
        self.capture_stopped.set()
        self.brain_turn = barge.turn
        self.monitor_owner = old
        self.capture_source = getattr(barge, "source", self.capture_source)
        self.interactive_waiting = False
        self.resume_sent = False
        self.pending_resume = None
        self.continuation_pending = None
        self.endpoint_boundary = None
        carrier = self.capture_continuity
        if carrier is not None:
            self.endpoint_offset = carrier.count
        if self.session_endpointing:
            # Listening over the reply again, as over any reply being played.
            reference, who, heard, samples = getattr(barge, "sample", (None, None, None, None))
            self.new_endpoint(
                old, reference, None, monitor=True, who=who, heard=heard, reference_samples=samples
            )
            self.endpoint_playback(self.turn_endpoint, True)
        try:
            resumed = self._tell(None, "asr", self.adapter.resume_reply, old, new)
        except OSError:
            return
        if resumed is False:
            # The device no longer holds the reply (it said so at once): it cannot go on.
            self.resume_rejected(old)
            return
        self.log("barge.resumed", session=old, dropped_session=new, paused_ms=paused_ms, why=why)
        self.barge_mark(barge.turn, "barge.resumed", paused_ms=paused_ms, why=why)

    def _barge_stop(self, barge, paused_ms, why):
        old = barge.owner
        if not self.closed.is_set():
            try:
                # The device drops what it holds of the reply, as at the old barge-in.
                self._tell(None, "asr", self.adapter.stop_reply, old, "speech_barge_in")
            except OSError:
                pass
        self.log("barge.stopped", session=old, next_session=barge.next, paused_ms=paused_ms, why=why)
        # Marked before the cancel, which writes the reply's turn timeline.
        self.barge_mark(barge.turn, "barge.stopped", paused_ms=paused_ms, why=why)
        barge.turn.cancel(why if why in ("new_wake", "disconnect") else "speech_barge_in")

    def barge_warm_up(self, owner):
        """A reply starts: a barge-in judge process starts with it, so that a barge-in's
        question finds it warm (a fresh one takes about 2 s to answer fast)."""
        if not self.barge_ready() or self.barge_warm is not None:
            return
        try:
            judge = self.new_barge_judge()
        except Exception as error:
            self.log("barge.error", session=owner, error=type(error).__name__, detail=str(error)[:200])
            return
        with self.lock:
            # Kept only while this reply is still being sent and no other is waiting.
            if self.barge_warm is None and self.speaking == owner:
                self.barge_warm, judge = (owner, judge), None
        if judge is not None:
            judge.close()

    def barge_cool(self, owner):
        """The reply has been sent with no barge-in: its waiting judge process goes."""
        with self.lock:
            warm = self.barge_warm
            if warm is None or warm[0] != owner:
                return
            self.barge_warm = None
        warm[1].close()

    def held(self, owner):
        """Whether this reply is paused (a barge-in awaits its verdict)."""
        barge = self.barge
        return barge is not None and barge.owner == owner and not barge.released.is_set()

    def hold_speech(self, owner, cancel):
        """Wait while the reply is paused; False when it ends meanwhile."""
        while self.held(owner):
            if cancel.wait(0.01) or self.closed.is_set():
                return False
        return not cancel.is_set()

    def send_speech(self, speech, encoded):
        """One frame of the reply; None while it is paused (checked under the same
        lock as the pause, so no frame follows the device's pause request)."""
        owner = speech.turn_id
        with self.lock:
            if self.held(owner):
                return None
            return self._tell(owner, "audio", self.adapter.send_reply_frame, speech, encoded)

    def end_speech(self, owner, cancel):
        """The reply's audio has all been sent: no pause may begin from now on. Waits while
        it is paused; False when the reply ends meanwhile."""
        while True:
            if not self.hold_speech(owner, cancel):
                return False
            with self.lock:
                if not self.held(owner):
                    if self.speaking == owner:
                        self.speaking = None
                    return True

    def commit_input(self, owner, cancel):
        """Close capture on answer readiness, without a corrective silence hold."""
        with self.lock:
            if self.closed.is_set() or owner != self.asr_owner:
                raise RuntimeError("Stale input owner")
            stopped = self.capture_stopped
            capturing = self.session == owner
        if not capturing:
            return
        if not self._tell(
            owner,
            "asr",
            self.adapter.close_mic,
            owner,
            barge_in=self.barge_in_allowed(),
            keep_monitoring=self.session_endpointing,
        ):
            raise RuntimeError("Input owner changed")
        deadline = time.monotonic() + 3
        while not stopped.wait(0.02):
            if cancel.is_set() or self.closed.is_set():
                raise RuntimeError("Input commit cancelled")
            with self.lock:
                if owner != self.asr_owner:
                    raise RuntimeError("Input owner changed")
            if time.monotonic() > deadline:
                self._tell(owner, "audio", self.adapter.stop_turn, owner)
                raise TimeoutError("Device did not close capture")
        if self.pending_resume is not None and owner == self.asr_owner:
            data, self.pending_resume = self.pending_resume, None
            self._endpoint_barge(owner, data)

    def stream_speech(self, chunks, owner, cancel, follow_up=False, intermediate=False, listen_ms=None):
        """Pace sentence audio to the device in 20 ms frames, at real time."""
        listening = None
        if listen_ms and not intermediate and not follow_up:
            self.offer_listening(owner, listen_ms)
            listening = int(listen_ms)
        if intermediate and not self.progress_speech:
            raise RuntimeError("Interim speech unsupported by peer")
        from ..speech_levels import SpeechGain

        settings = getattr(self.config, "speech_levels", None)
        level = SpeechGain(settings.snapshot()) if settings else None
        speech = Speech(owner, None)
        self.adapter.open_reply(speech)
        sequence = 0
        started = None
        next_frame = None
        ended = False
        speech_id = str(uuid.uuid4()) if self.progress_speech else None
        waiter = threading.Event() if intermediate else None
        if waiter is not None:
            with self.lock:
                self.speech_waiters[speech_id] = waiter
        speech.speech_id, speech.interim = speech_id, bool(intermediate)
        # The recording of the turn whose reply this is, if it keeps the reply (see "Recordings").
        recording = self.recording if self.recording is not None and self.recording.owner == owner else None
        keep = getattr(recording, "reply_write", None)
        kept = False

        def frames():
            pending = np.empty(0, dtype=np.int16)
            for chunk in chunks:
                pending = np.concatenate((pending, np.asarray(chunk, dtype=np.int16).reshape(-1)))
                count = len(pending) // FRAME * FRAME
                for offset in range(0, count, FRAME):
                    yield pending[offset : offset + FRAME]
                pending = pending[count:].copy()
            if len(pending):
                yield np.pad(pending, (0, FRAME - len(pending)))

        try:
            for frame in frames():
                if cancel.is_set() or self.closed.is_set():
                    return
                if level is not None:
                    frame = level.apply(frame)
                if started is None:
                    if not self._tell(owner, "audio", self.adapter.begin_reply, speech):
                        return
                    started = time.monotonic()
                    with self.lock:
                        self.speaking, self.speaking_since = owner, started
                    if self.barge_ready():
                        # Off this thread: the first frame does not wait for a process to start.
                        threading.Thread(target=self.barge_warm_up, args=(owner,), daemon=True).start()
                    self.reply_playing(owner, True)
                    next_frame = started
                if cancel.wait(max(0, next_frame - time.monotonic())):
                    return
                # A delayed send/chunk must not trigger a burst to catch up.
                next_frame = max(next_frame, time.monotonic()) + 0.02
                encoded = self.adapter.encode_reply_frame(speech, sequence, frame)
                held = False
                while (sent := self.send_speech(speech, encoded)) is None:
                    # The reply is paused for a barge-in: the rest waits.
                    if keep and kept and not held:
                        recording.reply_mark(speech, "held")
                    held = True
                    if not self.hold_speech(owner, cancel):
                        return
                    next_frame = time.monotonic() + 0.02
                if not sent:
                    return
                if keep:
                    if held and kept:
                        recording.reply_mark(speech, "released")
                    kept = keep(speech, frame) or kept
                # This frame is heard until about one output latency after it was sent.
                self.audible_until = time.monotonic() + 0.02 + self.output_latency_s
                sequence += 1
                self.play_frames += 1
            if started is not None and not cancel.is_set():
                cancel.wait(max(0, next_frame - time.monotonic()))
            if started is not None and not cancel.is_set() and not self.end_speech(owner, cancel):
                return
            if started is not None and not cancel.is_set():
                self._tell(
                    owner,
                    "audio",
                    self.adapter.end_reply,
                    speech,
                    follow_up=bool(follow_up) and not intermediate,
                    listen_ms=listening,
                )
                ended = True
                if waiter is not None:
                    deadline = time.monotonic() + 5
                    while not waiter.wait(0.05):
                        if cancel.is_set() or self.closed.is_set():
                            break
                        if time.monotonic() > deadline:
                            raise TimeoutError("Interim playback did not drain")
        finally:
            with self.lock:
                if self.speaking == owner:
                    self.speaking = None
            self.barge_cool(owner)
            if self.held(owner):
                # The reply ended while paused (cancelled): there is nothing to resume.
                self.barge_end("reply_ended")
            if started is not None:
                self.reply_playing(owner, False)
            if level is not None and level.samples:
                self.log("tts.playback.levels", session=owner, speech_id=speech_id, **level.stats())
            if callable(getattr(chunks, "close", None)):
                chunks.close()
            if started is not None and not ended and not self.closed.is_set():
                # Failed/cancelled synthesis must not leave the device awaiting
                # more audio or open a follow-up microphone on a partial reply.
                try:
                    self._tell(owner, "audio", self.adapter.end_reply, speech, follow_up=False)
                except OSError:
                    pass
            if kept:
                recording.reply_mark(speech, "end" if ended else "cut")
            self.adapter.release_reply(speech)
            if waiter is not None:
                with self.lock:
                    self.speech_waiters.pop(speech_id, None)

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
        resume_asr_override=None,
        speculative_eou=False,
        check=None,
    ):
        """A turn begins: a wake word, a button, or (`continuous`) the handoff of the
        stream to the turn the session asked for in continue_turn. `check` is called
        before the capture opens and may raise to refuse the turn. `resume_asr_override` is
        accepted and ignored (see __init__)."""
        if self.closed.is_set():
            raise OSError("Connection closed")
        prefix = None
        origin = 0
        # The request heard over a paused reply; any other start of a request ends the
        # pause, and the reply with it.
        barge = self.barge
        if barge is not None and not (continuous and barge.next is None and interrupted == barge.owner):
            self.barge_end("new_wake")
            barge = None
        if continuous:
            pending = self.continuation_pending
            carrier = self.capture_continuity
            if (
                not self.continuous_capture
                or not carrier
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

            self.capture_continuity = CaptureContinuity(turn) if self.continuous_capture else None
            self.device_speech_begin = self.device_speech_end = None
            self.stream_base = self.fed
            # A new trigger interrupts the reply: the device drops what it was playing, so
            # the request after the wake word is heard at once.
            self.audible_until = 0.0
        self.endpoint_offset = origin
        self.continuation_pending = None
        self.recording_origin = origin
        self.interactive_waiting = False
        reference = inherited_who = inherited_heard = inherited_samples = None
        if self.inherited_reference and interrupted == self.inherited_reference[0]:
            reference, inherited_who, inherited_heard, inherited_samples = self.inherited_reference[1:5]
        self.inherited_reference = None
        self.note_speaker()
        if self.turn_endpoint:
            self.turn_endpoint.close()
            self.turn_endpoint = None
        self.monitor_owner = None
        self.endpoint_boundary = None
        self.words_heard = False
        self.pending_resume = None
        self.resume_sent = False
        self.speculative_eou = bool(
            self.assistant
            and not getattr(self.config, "no_speculative_eou", False)
            and speculative_eou is True
        )
        self.endpoint_generation = -1
        self.capture_source = source
        self.wake_capture = None if continuous else turn
        if self.brain_turn and not (barge is not None and self.brain_turn is barge.turn):
            self.brain_turn.cancel("new_wake")
        if self.recording:
            self.recording.close_monitor()
            self.recording.finish("new_wake")
        self.recording = (
            self.recording_store.begin(turn, self.connection_id) if self.recording_store else None
        )
        if self.recording:
            self.recording.data["device_source"] = source
        with self.lock:
            self.reply_owner = None
            self.asr_owner = turn
        if not continuous:
            self.new_capture()
        if check is not None:
            check()
        self.session = turn
        self.frames = []
        self.capture_stopped = threading.Event()
        if self.recording_store:
            self._tell(None, "audio", self.adapter.recording_enabled, turn, self.recording is not None)
        if not self.recognisers:
            return
        with self.lock:
            self.reply_owner = turn
        # A capture claimed by another tool is only recorded and recognised: no
        # planning, no speech, no actions, no end at a pause.
        claimed = bool(self.claim_capture(turn, continuous, source))
        if claimed:
            self.brain_turn = None
            self.capture_claimed(turn)
        else:
            self.brain_turn = self.assistant.begin(self, turn) if self.assistant else None
        if barge is not None:
            self.barge_attach(barge, turn, self.brain_turn)
        brain = self.brain_turn
        recording = self.recording

        def publish(data):
            data = dict(data)
            full_text = data.pop("full_text", data["text"])
            if full_text.strip() and not data["error"]:
                self.words_heard = True
            if data["model"] != getattr(self.recognisers, "primary", data["model"]) and not data["error"]:
                # The second (streaming) recogniser: word evidence for the resume
                # rule and a second hearing for the planner. Never planned on.
                samples = data.get("audio_samples")
                if self.turn_endpoint and type(samples) is int and not data["final"]:
                    self.endpoint_words(self.turn_endpoint, samples, len(full_text.split()))
                if brain and callable(getattr(brain, "second_hearing", None)):
                    brain.second_hearing(data["model"], full_text, final=bool(data["final"]))
            boundary = self.endpoint_boundary if self.session_endpointing else None
            tentative = bool(
                boundary is not None and data.get("audio_samples", 0) > boundary and not data["final"]
            )
            if tentative:
                data["tentative"] = True
            try:
                if not self._tell(turn, "asr", self.adapter.show_transcript, turn, data):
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
                self._tell(owner, "asr", self.adapter.transcript_done, owner)
            except OSError:
                return
            self.asr_turn = None
            if recording:
                recording.completed()
            self.log("asr.done", session=owner)

        self.asr_turn = self.recognisers.begin(turn, publish, complete)
        if self.session_endpointing:
            rules = self.new_endpoint(
                turn,
                reference,
                recording,
                who=inherited_who,
                heard=inherited_heard,
                reference_samples=inherited_samples,
            )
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
                self.frames.append(frame)
                if recording:
                    recording.write(frame)
                self.asr_turn.feed(frame)
                if self.turn_endpoint:
                    self.turn_endpoint.feed(frame)
            # A short request said after a reply is over before it is recognised as one
            # (the device reported its end 0.8 s before the turn began, and the answer
            # waited 4 s for another).
            ended = self.device_speech_end
            if (
                self.turn_endpoint
                and ended is not None
                and origin < ended <= origin + len(prefix)
                and (self.device_speech_begin or 0) < ended
            ):
                self.log("endpoint.end_carried", session=turn, end_samples=ended - origin)
                self.carried_end(self.turn_endpoint, ended - origin)

    def wake_audio(self, turn, pcm, speech_from=None):
        """The audio of the wake word that started `turn`: 16 kHz int16 mono, ending exactly
        where the turn's own audio begins (a device whose stream starts before the wake word
        has ended passes the clip cut there, so nothing is heard twice), starting a moment
        before the word. It may come at any time while the turn's capture is open; its
        speech then counts as the request's first for its name (SpeechEndpoint.wake_audio),
        and, with ASSISTANT_SERVER_WAKE_AUDIO_RECOGNITION=1 (experimental, off by default),
        the main recogniser's later hearings have it in front (the recogniser's
        `lead_in(pcm)`, when it has one: asr.recognisers.AudioTurn.lead_in), the wake word
        it writes first removed from the text and every position still the turn's own audio's.
        Only the capture the wake word opened takes it: never a handoff (a follow-up or a
        barge-in) or a capture that inherited another's speech. Returns the uses it was
        given to; a turn unknown or over drops it. `speech_from`: the sample of `pcm` where
        the device's own wake word detector located the word, when it knows (the name and
        the reference then take `pcm[speech_from:]` as its speech)."""
        pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
        with self.packet_lock:
            endpoint = self.turn_endpoint
            reason = None
            if turn != self.session:
                reason = "turn_over" if turn == self.asr_owner else "unknown_turn"
            elif turn != self.wake_capture:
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
            asr_turn = self.asr_turn
            if self.wake_recognition and callable(getattr(asr_turn, "lead_in", None)):
                if asr_turn.lead_in(pcm):
                    uses.append("recognition")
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

    # Without echo cancellation, how long after the last reply frame was handed to the
    # device the reply may still be heard (the device's output buffer and the room). A
    # device with a longer output buffer sets more. A smart speaker measured its playback ending
    # 0.3 to 0.6 s after the last frame (endpoint.PLAYBACK_TAIL).
    output_latency_s = 0.6

    def reply_audible(self):
        """Whether the reply may be in the microphone now: being sent, or within
        output_latency_s of its last frame."""
        return self.speaking is not None or time.monotonic() < self.audible_until

    def feed_frame(self, stream, frame):
        """One frame (FRAME samples, int16) of the capture stream `stream`. Without echo
        cancellation the frames heard while the reply may be audible reach nothing as
        sound: they are kept as silence, so every clock stays in step."""
        if not self.echo_cancellation and self.reply_audible():
            frame = np.zeros_like(frame)
        carrier = self.capture_continuity
        if carrier:
            carrier.feed(frame)
        if self.turn_endpoint:
            self.turn_endpoint.feed(frame)
        if self.monitor_output is not None:
            self.monitor_output.write(frame)
        if self.session is not None:
            # Retain at most the current bounded utterance, never an idle-room stream.
            if len(self.frames) >= MAX_FRAMES:
                return self.capture_limit()
            self.frames.append(frame)
            if len(self.frames) == self.NOTHING_SAID_S * RATE // FRAME and self.nothing_said():
                return self.capture_unused()
            if self.recording and not self.recording.closed:
                if not self.recording.write(frame):
                    self._tell(None, "audio", self.adapter.recording_enabled, self.asr_owner, False)
            asr_turn = self.asr_turn
            if asr_turn:
                # Also after an end-of-speech proposal: new words are evidence that the
                # speaker went on. Until then what they add is tentative (start_turn: publish).
                asr_turn.feed(frame)
        elif self.monitor_owner and (carrier or stream == self.monitor_owner) and self.recording:
            self.recording.monitor_write(frame)

    def capture_limit(self):
        """The open capture is as long as one may be (asr.limits), with no end of speech: the
        session closes it, and what was heard is answered like any request."""
        turn = self.session
        self.log("capture.limit", session=turn)
        self._tell(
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
        endpoint = self.turn_endpoint
        if self.words_heard or endpoint is None or self.brain_turn is None:
            return False
        return not endpoint.heard()

    def capture_unused(self):
        """Nobody spoke: the capture and its turn end in silence."""
        turn = self.session
        self.log("capture.nothing_said", session=turn)
        self._tell(turn, "asr", self.adapter.stop_turn, turn)
        self.turn_cancelled(turn, {"session": turn, "reason": "nothing_said"})

    def device_endpoint(self, name, data):
        """The device's own end-of-speech proposals, when the session does not decide them
        ("endpoint.speech.begin" and "endpoint.speech.end", with a generation)."""
        if self.session_endpointing:
            return
        if (
            not self.speculative_eou
            or data.get("session") != self.session
            or not self.brain_turn
            or not self.asr_turn
        ):
            return
        generation = data.get("generation")
        samples = data.get("stream_samples")
        if type(generation) is not int or not 0 <= generation <= 200 or generation < self.endpoint_generation:
            return
        if type(samples) is not int or not 0 <= samples <= MAX_SAMPLES:
            return
        if name == "endpoint.speech.begin":
            if generation > 0:
                self.brain_turn.resume()
        else:
            if generation == self.endpoint_generation:
                return
            self.endpoint_generation = generation
            revision = self.brain_turn.endpoint()
            if revision is not None:
                self.asr_turn.request_snapshot(revision, samples)

    def turn_cancelled(self, turn, data=None):
        """The device ended the capture and the turn (`data`: reason, continuous_capture)."""
        self._ended("session.cancel", turn, {"session": turn} if data is None else data)

    def playback_done(self, turn, data=None):
        """The device drained a reply (`data`: speech_id, intermediate, interactive_listening)."""
        self._ended("playback.complete", turn, {"session": turn} if data is None else data)

    def _ended(self, name, turn, data):
        barge = self.barge
        if (
            barge is not None
            and name == "session.cancel"
            and turn in (barge.owner, barge.next)
            and not (turn == barge.owner and data.get("continuous_capture") is True)
        ):
            # The device ended the request heard over the reply, or the reply: no resuming.
            self.barge_end("show_" + str(data.get("reason", "cancelled"))[:40])
        if (
            self.continuation_pending
            and self.continuation_pending["previous"] == turn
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
            with self.lock:
                waiter = self.speech_waiters.get(data.get("speech_id")) if turn == self.reply_owner else None
                if waiter:
                    waiter.set()
            return
        if (
            name == "playback.complete"
            and turn == self.asr_owner
            and data.get("interactive_listening") is True
            and self.interactive_monitor(turn)
        ):
            return
        if turn == self.asr_owner and self.turn_endpoint:
            self.turn_endpoint.close()
            self.turn_endpoint = None
        if turn == self.monitor_owner:
            self.monitor_owner = None
        if turn == self.asr_owner:
            self.capture_continuity = None
        if self.recording and self.recording.owner == turn:
            self.recording.close_monitor()
        if self.recording and self.recording.owner == turn and name == "session.cancel":
            self.recording.finish(data.get("reason", "cancelled"), data)
        if name == "session.cancel":
            self.capture_finished(turn, data.get("reason", "cancelled"))
        if self.recognisers and name == "session.cancel":
            if self.brain_turn and self.brain_turn.owner == turn:
                self.brain_turn.cancel(data.get("reason", "cancelled"))
            with self.lock:
                if turn == self.asr_owner:
                    self.asr_owner = None
            self.recognisers.cancel(turn)
            if self.asr_turn and self.asr_turn.owner == turn:
                self.asr_turn = None
        if turn == self.session:
            self.session = None
            self.frames = []
        with self.lock:
            if turn == self.reply_owner:
                self.reply_owner = None

    def capture_ended(self, turn, data):
        """The device closed the capture (`data`: reason, monitoring: it goes on streaming)."""
        if turn != self.session:
            return
        if self.recording:
            self.recording.finish(data.get("reason", "speech_end"), data)
        self.capture_finished(self.session, data.get("reason", "speech_end"))
        if self.brain_turn:
            self.brain_turn.end_audio()
        if self.session_endpointing and data.get("monitoring") is True:
            self.monitor_owner = self.session
            if self.turn_endpoint:
                self.turn_endpoint.committed()
        frames = self.frames
        self.frames = []
        self.log("capture.levels", session=self.session, **audio_levels(frames))
        if self.recognisers and self.asr_turn:
            if frames and data.get("reason") in {
                "hybrid_eos",
                "duration_limit",
                "max_stream",
                "assistant_ready",
            }:
                if self.session_endpointing:
                    self.asr_turn.finish(limit=self.endpoint_boundary)
                else:
                    self.asr_turn.finish()
            else:
                self.recognisers.cancel(self.session)
                self.asr_turn = None
        self.captured(self.session, frames, data.get("reason"))
        self.session = None
        self.capture_stopped.set()

    def monitor_ended(self, turn):
        """The device stopped streaming after the capture of `turn` closed."""
        if turn == self.monitor_owner:
            self.monitor_owner = None
            if self.turn_endpoint:
                self.turn_endpoint.close()
                self.turn_endpoint = None
            if self.recording:
                self.recording.close_monitor()
            if self.interactive_waiting:
                store = self.interaction_store()
                if store and self.wait_activity:
                    self.interaction_update(store.pause("quiet_timeout"))
                self.interactive_waiting = False

    def handoff_rejected(self, turn):
        """The device refused continue_turn."""
        if turn == self.asr_owner and self.continuation_pending:
            self.log("endpoint.error", session=self.asr_owner, reason="continuation_rejected")
            barge = self.barge
            if barge is not None and barge.owner == self.asr_owner and barge.next is None:
                # The reply was only held here, the device never paused: it goes on.
                self.continuation_pending = None
                self.barge_end("continuation_rejected", verdict="ignore")
                return
            owner = self.asr_owner
            self._tell(owner, "asr", self.adapter.stop_turn, owner)

    def pause_answered(self, turn, paused):
        """The device answered a pause request: whether it had something playing to pause."""
        barge = self.barge
        if barge is not None and turn == barge.owner and not paused:
            # Nothing was playing to pause: the barge-in cuts the reply as before.
            self.barge_end("show_not_playing")

    def resume_rejected(self, turn):
        """The device cannot resume a paused reply (it no longer holds it)."""
        if turn == self.asr_owner and self.brain_turn and self.brain_turn.owner == turn:
            self.brain_turn.cancel("speech_barge_in")
            self._tell(turn, "asr", self.adapter.stop_turn, turn)

    def close_turns(self):
        """The connection is gone: end every turn, endpoint, recording and pause."""
        self.closed.set()
        # Not in the middle of a packet or a turn that starts (start_turn refuses from now on).
        with self.packet_lock:
            store = self.interaction_store()
            if store:
                store.pause("disconnect")
            self.capture_continuity = None
            self.continuation_pending = None
            if self.turn_endpoint:
                self.turn_endpoint.close()
                self.turn_endpoint = None
            self.monitor_owner = None
            # A paused reply cannot resume without the device.
            self.barge_end("disconnect")
            warm, self.barge_warm = self.barge_warm, None
            if warm is not None:
                warm[1].close()
            if self.brain_turn:
                self.brain_turn.cancel("disconnect")
            if self.recording:
                self.recording.finish("disconnect")
                self.recording.close_monitor()
            if self.recognisers and self.asr_turn:
                self.recognisers.cancel(self.asr_turn.owner)
            self.asr_turn = None
            self.session = None
            self.frames = []
            self.reply_owner = None
            self.asr_owner = None

    # Conveniences for an adapter without its own framing (DeviceSession uses them).

    connection_id = None

    def begin(self, trigger=Trigger.BUTTON, turn_id=None):
        """Start a turn now; returns its id."""
        turn = turn_id or str(uuid.uuid4())
        with self.packet_lock:
            try:
                self.start_turn(turn, source=Trigger(trigger).value, speculative_eou=True)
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
            endpoint = self.turn_endpoint
            if not self.device_weight or endpoint is None or type(sample) is not int:
                return False
            at = sample - self.stream_base - self.endpoint_offset
            if at < 0:
                return False
            return endpoint.device_score(at, probability)

    def hand_over(self, source="bargein"):
        """Carry out the handoff asked for in continue_turn, as a device with one capture
        stream does: the old turn ends and the next begins on the same stream. Returns
        the new turn's id, or None when no handoff is pending."""
        with self.packet_lock:
            pending, carrier = self.continuation_pending, self.capture_continuity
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
                speculative_eou=True,
            )
            return pending["next"]
