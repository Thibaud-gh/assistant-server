"""The streaming endpoint: end-of-speech proposals and acoustically checked continuation.

The desktop proposes the end of speech itself at every pause (EndRules). After a
proposal the resume rule (ResumeRules) merges CPU voice detection, the second
recogniser's new words and the voice check, plus a device's own detector read as one
score (DeviceScore) when the device has one. Inference runs on the endpoint's own
thread, off the transport reader; every input is queued in order and all evidence uses
the audio's sample clock.

Inputs: `feed(pcm)` (16 kHz int16 mono), optionally `device_score(sample, p)` or
`device_event(item)` (device.py), `words(sample, count)` from a second (streaming)
recogniser, `playback(playing)` while the assistant's reply is played, `committed()`
when the answer is committed, and `wake_audio(pcm)`: the wake word that opened the capture. Decisions go to `callback(kind, data)`: "endpoint",
"resume", "resume_evidence", "speaker" and "error".
"""

from dataclasses import replace
import math
import queue
import threading

import numpy as np

from .device import Continuation, ScoreStream
from .free import LEARNED, OnsetTracker, ResumeEvidence, SpeechEnd
from .rules import EndRules, ResumeRules

RATE = 16000
# The in-turn reference: a speaker vector of the request's first words, from at most this
# much of its speech.
REFERENCE_SAMPLES = 4 * RATE

# While the assistant may be speaking, and in the window after its reply, speech this
# close to its own voice (speaker-model cosine against the reply voice) is its reply
# coming back, whichever enrolled voice it also resembles. Measured: its echo scores 0.31
# to 0.38 against its voice, people's follow-ups at most 0.21. This check and
# ASSISTANT_HEARD compare raw scores (not voice_profile.adjusted): they were measured
# raw, on the stretches the voice check sees.
ASSISTANT_VOICE = 0.25
# The assistant's voice as the device's microphones hear it (a speaker vector built from
# replies the device recorded), only while its reply can be heard, so a person who
# sounds like it is never refused otherwise. Its own voice heard back scores 0.37 to 0.67
# against that vector (median 0.56).
ASSISTANT_HEARD = 0.5
# The reply's last words are still in the room and in the device's buffer this long after
# the last frame was sent (a device reported the end of playback 0.3 to 0.6 s after it).
PLAYBACK_TAIL = int(0.6 * RATE)


class SpeechEndpoint:
    """One capture's end of speech, resume and voice checks.

    `models` gives `vad_stream()`, `end(pcm)` and `speaker(pcm)` (turn_models.TurnModels).
    `detector` is the device's own detector read as one score (device.DeviceScore), None
    when the device has none; `device_score()` creates a plain ScoreStream on first use.
    `device_weight` is that device's weight in both rules (None: the rules' own).
    `max_samples` bounds the capture; listening over its reply goes on past it.

    Without device signals (no detector, or a device weight of 0) the end of speech is
    free.SpeechEnd's learned decision, which needs `turn_stream` (a fresh
    streaming_turn.StreamingTurn for this capture; `learned`: another free.LearnedEnd than
    LEARNED's). The resume rule then takes its acoustic part (ResumeRules.weight_acoustic)
    from the server's own onset measurements (free.OnsetTracker,
    free.ResumeEvidence.acoustic).
    """

    def __init__(
        self,
        models,
        callback,
        trace=lambda row: None,
        reference=None,
        rules=None,
        max_samples=16000 * 150,
        monitor=False,
        profile=None,
        quiet=False,
        people=None,
        who=None,
        heard=None,
        recent=None,
        any_speaker=False,
        assistant=None,
        assistant_heard=None,
        end_rules=None,
        device_weight=None,
        detector=None,
        turn_stream=None,
        learned=None,
        reference_samples=None,
    ):
        self.models, self.callback, self.trace = models, callback, trace
        self.detector = detector
        self.turn_stream = turn_stream
        # When the request is done (EndRules). `device_weight`, when given, is this
        # device's weight in both the end-of-speech and the resume rule.
        self.end_rules = end_rules or EndRules()
        if device_weight is not None:
            self.end_rules = replace(self.end_rules, device_weight=float(device_weight))
            rules = replace(rules or ResumeRules(), device_weight=float(device_weight))
        # The assistant's own voice (unit vector): over a reply, speech that sounds like
        # it does not reopen anything (ASSISTANT_VOICE).
        self.assistant = None if assistant is None else np.asarray(assistant, dtype=np.float32).copy()
        self.assistant_score = None
        # The assistant's voice as the device's microphones hear it (ASSISTANT_HEARD).
        self.assistant_heard = (
            None if assistant_heard is None else np.asarray(assistant_heard, dtype=np.float32)
        )
        self.assistant_heard_score = None
        # Whether the reply is being played right now (playback(): the first and the last
        # frame sent), noted in the trace so a review knows when the assistant was talking.
        self.playing = False
        self.playing_until = -1
        # Monitoring after a reply has ended: nothing is playing, so the rule is the one
        # used before an answer, not the stricter one for playback. With no recogniser
        # running there are no new words to rescue quiet speech (a quiet request can
        # peak at 0.62 on the CPU detector for 0.1 s): speech the device's detector is
        # sure of is then a candidate by itself. The voice check still decides.
        self.quiet = bool(quiet and monitor)
        self.rules = rules or ResumeRules()
        # The install's shared voice profile (unit vector): the voice check takes the
        # better of "sounds like what was just said" and "sounds like a known voice".
        self.profile = None if profile is None else np.asarray(profile, dtype=np.float32).copy()
        # Named voices (voice_profile.identify). `who` is the person this turn's
        # voice sample was recognised as, carried over with an inherited sample.
        self.people = list(people or [])
        self.who = who
        # This capture follows another one's speech (a follow-up or a barge-in): it is
        # named from its own voice only (_name_follow_up).
        self.inherited = bool(heard) or who is not None
        self.inherited_who = who
        # What the same voice said just before in the conversation (`heard`: the
        # voice_profile.Speech the turn before handed on), handed on again with this
        # request's own speech to the turn that follows (heard()).
        self.heard_before = heard if heard else None
        # The speech of this capture, as positions in self.audio of the chunks chosen as
        # speech, (start, stop, stretch) (voice_profile.Speech): the speaker model is given
        # the audio from the first chosen chunk to the last, pauses included. `stretch`
        # changes at each accepted resume: a request and its continuation are each kept
        # whole and joined, without the pause between them (voice_profile.speech_span).
        self.stretch = 0
        # All the speech of this request so far (at most eight seconds).
        self.request_voice = []
        # How much speech the speaker was last named from, and how much of it was the wake
        # word's (_name_speaker): naming uses its first voice_profile.NAMING_SAMPLES only.
        self.named_samples = None
        # The speech of the wake word that opened this capture (wake_audio; a
        # voice_profile.Speech of its clip), None until it has come: the first speech of
        # the request, for its name.
        self.wake_voice = None
        # The person named in the request just before (a minute at most): a request
        # too short to name by itself ("Who am I?") may take that name when its
        # voice agrees.
        self.recent = recent
        # When anyone may speak next (a skill being built together), any enrolled voice
        # is accepted after a reply, not only the one that spoke.
        self.any_speaker = bool(any_speaker)
        # Chunk loudness of this request so far, for speech the CPU detector misses
        # (voice_profile.loud).
        self.levels = []
        # Two people talking to each other in one capture (voice_profile.switches),
        # from this capture's own speech (not what was `heard` before it).
        self.window_names = []
        self.own_voice = []
        self.word_counts = []  # (audio samples, running word count) from the second ASR
        self.queue = queue.Queue(1024)
        self.closed = threading.Event()
        self.audio = np.zeros(max_samples, dtype=np.int16)
        self.count = 0
        self.vad = models.vad_stream()
        self.reference = None if reference is None else np.asarray(reference).copy()
        # How much speech the reference was made from: its scores are adjusted for it
        # (voice_profile.adjusted_pair). A reference handed on from the turn before
        # comes with its own length; without one, as much as a reference holds.
        self.reference_samples = REFERENCE_SAMPLES if reference_samples is None else reference_samples
        self.reference_lock = threading.Lock()
        self.initial_voice = []
        # The first words when they were too short for a reference (_reference).
        self.first_words = None
        self.waiting = monitor
        self.monitoring = monitor
        self.end_sample = 0 if monitor else None
        self.pending_end = None
        # The device's speech onsets (DeviceScore "begin" signals), newest last.
        self.device_onsets = []
        self.candidate_start = None
        self.candidate_voice = []
        self.voice_samples = 0
        self.speech_since_end = False
        self.last_voiced = 0
        self.last_check = 0
        self.last_reason = None
        self.cpu_probability = 0
        self.resumed = False
        # The end-of-speech rule's view of the request since listening began or last
        # resumed (EndRules): its last speech, its unvoiced blocks since, the turn-end
        # model's latest answer in this silence, and the device's end of speech and onset.
        self.end_from = 0
        self.end_last_voiced = None
        self.end_last_active = None
        self.end_quiet = 0
        self.end_turn = None
        self.end_device_ended = None
        self.end_device_begun = None
        self.end_voiced = 0
        # Without device signals: the learned end of speech, and the server's own onset
        # measurements for the resume rule's acoustic part.
        self.free_end = None
        self.onsets = None
        if not self.device_on():
            if turn_stream is None:
                raise ValueError(
                    "Without a device score the end of speech needs the streaming end-of-turn model"
                )
            settings = LEARNED if learned is None else replace(LEARNED, learned=learned)
            self.free_end = SpeechEnd(models, turn=turn_stream, settings=settings)
            self.free_end.share(self.audio)
            if self.rules.weight_acoustic > 0:
                self.onsets = OnsetTracker(speech=self.rules.cpu_speech)
                self.acoustic = ResumeEvidence()
                if monitor:
                    self.onsets.ended(0)
        self.thread = threading.Thread(target=self._run, name="speech-endpoint", daemon=True)
        self.thread.start()

    def device_on(self):
        """Whether a device's signals count: a detector, and a device weight above 0."""
        return self.detector is not None and self.rules.device_weight > 0 and self.end_rules.device_weight > 0

    def _put(self, kind, data):
        if self.closed.is_set():
            return False
        try:
            self.queue.put_nowait((kind, data))
            return True
        except queue.Full:
            self.closed.set()
            self.callback("error", {"reason": "desktop_endpoint_queue_full"})
            return False

    def feed(self, pcm):
        return self._put("audio", np.asarray(pcm, dtype=np.int16).reshape(-1).copy())

    def device_score(self, sample, probability):
        """The device's score at `sample` that the person has finished (device.ScoreStream).
        Ignored at a device weight of 0: the device-free decisions stand."""
        if self.rules.device_weight <= 0 or self.end_rules.device_weight <= 0:
            return False
        if self.detector is None:
            # A device that sends scores has a detector: the device-free decisions stand down.
            self.detector = ScoreStream()
            self.free_end = self.onsets = None
        return self._put("device", (sample, probability))

    def device_event(self, item):
        """One raw input for the device's own DeviceScore (`detector`)."""
        return self._put("device", item)

    def words(self, sample, count):
        """The second recogniser's running word count, heard up to audio sample `sample`."""
        return self._put("words", (sample, count))

    def playback(self, playing):
        """The reply starts (True) or stops (False) being played."""
        return self._put("playback", bool(playing))

    def committed(self):
        self._put("committed", None)

    def wake_audio(self, pcm, speech_from=None):
        """The audio of the wake word that opened this capture (16 kHz int16 mono), which the
        capture itself does not hold. Its speech counts as the request's first speech for
        its name. Ignored by a capture that follows another one's speech (`inherited`).
        `speech_from`: the sample of `pcm` where the device's own detector located the word."""
        return self._put("wake", (np.asarray(pcm, dtype=np.int16).reshape(-1).copy(), speech_from))

    def talking(self):
        """Whether the reply can be heard right now: being played, or just ended."""
        return self.playing or self.count <= self.playing_until

    def speaker_reference(self):
        with self.reference_lock:
            return None if self.reference is None else self.reference.copy()

    def speaker(self):
        """The person recognised in this request ({"id", "name"}), or None: unknown."""
        with self.reference_lock:
            return None if self.who is None else {"id": self.who["id"], "name": self.who["name"]}

    # How much of a request's speech is handed on to the turn that follows (heard()).
    HEARD_SAMPLES = 250 * 512

    def heard(self):
        """This request's speech so far (a voice_profile.Speech in an audio of its own), for
        the turn that follows in the same conversation."""
        return self._request()[-self.HEARD_SAMPLES :].compact("heard")

    def _chosen(self, chunks):
        """Chosen chunks of this capture's audio (positions), as voice_profile.Speech."""
        from .. import voice_profile

        return voice_profile.Speech(self.audio, list(chunks))

    def _own(self):
        return self._chosen(self.own_voice)

    def _request(self):
        """What was heard before (heard_before), then this request's speech."""
        own = self._chosen(self.request_voice)
        return own if self.heard_before is None else self.heard_before.then(own)

    def _with_wake(self, speech):
        """The wake word's speech (wake_voice), then `speech` of this capture. The wake
        clip ends where this capture's audio begins, so the audio between the word and the
        request's first chosen chunk is kept (a short gap, as a pause)."""
        wake = self.wake_voice
        return wake.then(speech, contiguous=True) if wake else speech

    def _name_speaker(self):
        """Name the speaker at an end-of-speech proposal, from the first
        voice_profile.NAMING_SAMPLES of this capture's own speech, the wake word's speech
        first when it has come (wake_audio): past that length a score names no better
        (voice_profile.adjusted). Until that much has been heard the name is asked again
        from all of it; after, the answer cannot change and nothing is embedded again.
        Within one request a name is only ever gained here. A capture that follows another
        (a follow-up or a barge-in, `inherited`) may be someone else: it is named from its
        own voice only (_name_follow_up)."""
        if not self.people or not (self.request_voice or self.heard_before):
            return
        from .. import voice_profile

        own = self._own()[: voice_profile.NAMING_SAMPLES]
        wake = None if self.inherited else self.wake_voice
        voiced = (self._with_wake(own) if wake else own)[: voice_profile.NAMING_SAMPLES]
        wake_samples = min(len(wake) if wake else 0, len(voiced))
        if (len(voiced), wake_samples) == self.named_samples:
            return
        self.named_samples = (len(voiced), wake_samples)
        if self.inherited:
            return self._name_follow_up(voice_profile, voiced)
        # Under MINIMUM_TURN a request is named by identify from NAMING_TURN on, and when
        # that names nobody it may keep the name of the request before (carry).
        can_carry = (
            len(voiced) < voice_profile.MINIMUM_TURN
            and self.recent is not None
            and self.who is None
            and len(voiced) >= voice_profile.CARRY_TURN
        )
        if len(voiced) < voice_profile.NAMING_TURN and not can_carry:
            return
        span = voiced.span()
        vector, elapsed = self.models.speaker(span)
        who, best, second = voice_profile.identify(
            vector, self.people, len(voiced), shortest=voice_profile.NAMING_TURN
        )
        short = who is None and can_carry
        if short:
            who, best, second = voice_profile.carry(vector, self.people, self.recent, len(voiced))
        if who is not None:
            with self.reference_lock:
                self.who = who
        self._record(
            "speaker_named",
            voice_samples=len(voiced),
            person=who["id"] if who else None,
            person_score=best,
            person_next=second,
            person_adjusted=voice_profile.adjusted(best, len(voiced)),
            carried=short,
            wake_samples=wake_samples,
            span_samples=len(span),
            compute_ms=elapsed,
        )

    def _wake(self, pcm, speech_from=None):
        """The wake word's audio (wake_audio). Where the device located the word
        (`speech_from`, a sample of `pcm`), the audio from there is its speech. Otherwise
        its speech is chosen as the request's own is (_speech): the CPU detector's, or chunks
        clearly louder than the clip's own quiet (the clip starts a moment before the
        word). A `speech_from` outside the clip counts as none. When a name was already asked without
        it, it is asked again now: no later proposal may come. So is the in-turn reference
        when the first words alone were too short for one (_reference)."""
        if self.inherited or self.wake_voice is not None:
            self._record("wake_audio_ignored", wake_audio_samples=len(pcm), inherited=self.inherited)
            return
        from .. import voice_profile

        located = type(speech_from) is int and 0 <= speech_from < len(pcm)
        if located:
            chunks = [(speech_from, len(pcm), 0)]
        else:
            vad, levels, chunks = self.models.vad_stream(), [], []
            for samples, probability in vad.feed(pcm):
                chunk = pcm[max(0, samples - 512) : samples]
                speech, levels = self._speech(probability >= self.rules.cpu_speech, chunk, levels)
                if speech:
                    chunks.append((max(0, samples - 512), samples, 0))
        voice = voice_profile.Speech(pcm, chunks)
        self.wake_voice = voice
        self._record(
            "wake_audio",
            wake_audio_samples=len(pcm),
            speech_from=speech_from if located else None,
            speech_from_given=speech_from,
            wake_samples=len(voice),
        )
        if self.named_samples is not None:
            self._name_speaker()
            self._announce_speaker()
        if self.reference is None and self.first_words is not None:
            self._reference(self.first_words)

    @staticmethod
    def _speech(voiced, chunk, levels):
        """Whether a detector chunk is speech for naming the voice: the CPU detector's
        (`voiced`), or clearly louder than the quiet of the chunks before it (`levels`; the
        detector misses some voices entirely). Returns it and the levels with this chunk."""
        from .. import voice_profile

        level = voice_profile.chunk_level(chunk)
        return voiced or voice_profile.loud(level, levels), [*levels, level][-250:]

    def _name_follow_up(self, voice_profile, own):
        """A capture that inherited the speech and name of the turn before. The earlier
        speech never counts towards its name (a follow-up said by someone else took the
        earlier speaker's name that way): from NAMING_TURN of its own voice (`own`) it is
        named from that voice alone (identify). When that names nobody and it has under
        MINIMUM_TURN, it keeps the earlier name only when its own voice matches it
        (carry); otherwise, or with too little voice to check, it is unnamed. `own`: a
        voice_profile.Speech."""
        earlier = self.inherited_who or self.recent
        can_carry = earlier is not None and voice_profile.CARRY_TURN <= len(own) < voice_profile.MINIMUM_TURN
        who = best = second = elapsed = span = None
        carried = len(own) < voice_profile.NAMING_TURN
        if len(own) >= voice_profile.NAMING_TURN or can_carry:
            span = own.span()
            vector, elapsed = self.models.speaker(span)
            who, best, second = voice_profile.identify(
                vector, self.people, len(own), shortest=voice_profile.NAMING_TURN
            )
            if who is None and can_carry:
                who, best, second = voice_profile.carry(vector, self.people, earlier, len(own))
                carried = True
        with self.reference_lock:
            self.who = who
        self._record(
            "speaker_named",
            voice_samples=len(own),
            person=who["id"] if who else None,
            person_score=best,
            person_next=second,
            person_adjusted=voice_profile.adjusted(best, len(own)),
            carried=carried,
            inherited=self.inherited_who["id"] if self.inherited_who else None,
            span_samples=None if span is None else len(span),
            compute_ms=elapsed,
        )

    def _announce_speaker(self):
        """Tell the session who this voice is named as (or unknown) when that changes,
        so the device can show it."""
        with self.reference_lock:
            who = self.who
        key = who["id"] if who else None
        if getattr(self, "announced", "never") == key:
            return
        self.announced = key
        self.callback("speaker", {"id": key, "name": who["name"] if who else None})

    def _name_windows(self):
        """Name each second of this request's speech: two people in one capture is cross-talk."""
        from .. import voice_profile

        if len([p for p in self.people if p["vector"] is not None]) < 2 or not self.own_voice:
            return
        voiced = self._own()
        vectors, spans = [], []
        for start in range(0, len(voiced) - voice_profile.WINDOW + 1, voice_profile.WINDOW):
            span = voiced[start : start + voice_profile.WINDOW].span()
            vector, _ = self.models.speaker(span)
            vectors.append(vector / max(float(np.linalg.norm(vector)), 1e-9))
            spans.append(len(span))
        self.window_names = voice_profile.window_names(vectors, self.people)
        self._record(
            "speaker_windows",
            names=self.window_names,
            switches=voice_profile.switches(self.window_names),
            voice_samples=len(voiced),
            span_samples=spans,
        )

    def likeness(self, vector):
        """How much this capture's own speech sounds like a given voice (unit vector), or None
        with too little speech. Used to tell the assistant's own voice coming back."""
        if vector is None:
            return None
        voiced = (self._own() if self.own_voice else self._request())[-2 * RATE :]
        if len(voiced) < RATE // 2:
            return None
        found, _ = self.models.speaker(voiced.span())
        return float(np.dot(np.asarray(vector), found))

    def cross_talk(self):
        """Whether this capture sounds like people talking to each other (voice_profile.cross_talk)."""
        from .. import voice_profile

        return voice_profile.cross_talk(self.window_names, len(self._own()))

    def close(self):
        self.closed.set()

    def _record(self, kind, **values):
        self.trace(dict(kind=kind, samples=self.count, monitoring=self.monitoring, **values))

    def _endpoint(self, samples, source, evidence=None):
        if self.monitoring or self.waiting:
            return
        self.waiting = True
        self.resumed = False
        self.end_sample = samples
        self.candidate_start = None
        self.candidate_voice = []
        self.voice_samples = 0
        self.speech_since_end = False
        self.last_reason = None
        # Start planning before CPU semantic inference; it is not a fixed hold.
        self.callback("endpoint", {"stream_samples": samples, "source": source})
        if self.reference is None:
            self._reference([chunk for chunk in self.initial_voice if chunk[1] <= samples])
        self.initial_voice = []
        if self.onsets is not None:
            self.onsets.ended(samples)
        self._name_speaker()
        self._announce_speaker()
        self._name_windows()
        probability, elapsed = self.models.end(self.audio[:samples])
        self._record(
            "end",
            source=source,
            endpoint_samples=samples,
            completion_probability=probability,
            compute_ms=elapsed,
            rule="fused_end_of_speech",
            end_evidence=evidence,
        )

    def _reference(self, pieces):
        """The in-turn reference from the request's first words (`pieces`), the wake word's
        speech in front of them when it has come (wake_audio). `pieces`: chosen chunks
        (positions in this capture's audio). Under 4000 samples of speech there is none,
        and the first words are kept for a wake word that comes later."""
        wake = self.wake_voice
        own = self._chosen(pieces)[-REFERENCE_SAMPLES:]
        voiced = (self._with_wake(own) if wake else own)[-REFERENCE_SAMPLES:]
        wake_samples = min(len(wake) if wake else 0, len(voiced))
        self.first_words = None
        if len(voiced) >= 4000:
            span = voiced.span()
            vector, elapsed = self.models.speaker(span)
            with self.reference_lock:
                self.reference = vector
                self.reference_samples = len(voiced)
            self._record(
                "speaker_reference",
                voice_samples=len(voiced),
                wake_samples=wake_samples,
                span_samples=len(span),
                compute_ms=elapsed,
            )
        else:
            self.first_words = pieces
            self._record("speaker_reference_unknown", voice_samples=len(voiced), wake_samples=wake_samples)

    def _end_check(self, at, device_sample=None):
        """The end-of-speech rule (EndRules) at sample `at`; proposes the end
        when it is met. `device_sample`: the check follows the device's end of speech there."""
        if self.waiting or self.monitoring:
            return
        rules = self.end_rules
        # A device with a detector of its own, and a weight above 0 (one number per device).
        device = self.detector is not None and rules.device_weight > 0
        if self.end_last_voiced is None and not (device and self.end_device_ended is not None):
            # The CPU detector has heard no voice yet: only the device's own end of speech
            # can end the request (a voice the CPU detector misses), never a silence.
            return
        reference = self.end_last_active if self.end_last_active is not None else self.end_device_begun or 0
        silence = max(0, at - reference) / RATE
        score = None
        if device:
            score = 1.0 if self.end_device_ended is not None else self.detector.finished(at)
        since = None if self.end_device_ended is None else max(0, at - self.end_device_ended) / RATE
        propose, merged, parts = rules.decide(
            silence_s=silence,
            turn=self.end_turn,
            device=score,
            device_since_s=since,
            voiced_s=self.end_voiced / RATE,
        )
        if propose:
            evidence = {
                "score": round(merged, 4),
                "parts": {k: (None if v is None else round(v, 3)) for k, v in parts.items()},
                "silence_s": round(silence, 3),
                "device_weight": rules.device_weight,
            }
            source = "device" if device_sample is not None else "desktop"
            self._endpoint(device_sample if device_sample is not None else at, source, evidence)

    def _end_block(self, samples, voiced):
        """One CPU speech detector block for the end-of-speech rule."""
        if voiced:
            self.end_last_voiced = self.end_last_active = samples
            self.end_quiet, self.end_turn = 0, None
            self.end_voiced += 512
        else:
            self.end_quiet += 1
            if self.end_last_voiced is not None and self.end_quiet in self.end_rules.TURN_CHECKS:
                self.end_turn, elapsed = self.models.end(self.audio[:samples])
        self._end_check(samples)

    def _free_block(self, free_end, samples, probability):
        """One block for the learned end of speech (no device signals); proposes when it does."""
        open_ = not self.waiting and not self.monitoring and samples >= self.end_from
        proposal = free_end.block(samples, probability, propose=open_)
        if proposal is not None and open_:
            evidence = {
                "score": round(proposal.completion, 4),
                "silence_s": proposal.silence,
                "rule": proposal.reason,
                "device_weight": 0.0,
            }
            self._endpoint(samples, "desktop", evidence)

    def _device_end(self, sample):
        """The device proposed the end of speech at `sample`: one more signal."""
        if self.waiting or self.monitoring or sample < self.end_from or self.end_rules.device_weight <= 0:
            return
        self.end_device_ended = sample
        self.end_turn, elapsed = self.models.end(self.audio[: self.count])
        self._end_check(self.count, sample)

    def _end_resumed(self, start):
        """After an accepted resume the rule starts again from the speech that reopened."""
        self.end_from = self.count
        self.end_last_voiced = self.end_last_active = max(self.last_voiced, start)
        self.end_quiet = max(0, self.count - self.end_last_voiced) // 512
        self.end_turn = None
        self.end_device_ended = None
        if self.free_end is not None:
            self.free_end.resumed()

    def _device_input(self, item):
        """One device input, through its detector, into the end-of-speech rule's signals."""
        if self.detector is None:
            return
        for kind, sample in self.detector.observe(item):
            if type(sample) is not int or not 0 <= sample <= len(self.audio):
                continue
            if kind == "end" and not self.monitoring:
                if sample > self.count:
                    self.pending_end = sample
                else:
                    self._device_end(sample)
            elif kind == "begin" and self.rules.device_weight > 0:
                # (At a device weight of 0 the device's onsets are no evidence either.)
                self.device_onsets.append(sample)
                self.device_onsets = self.device_onsets[-16:]
                if sample >= self.end_from and not self.waiting:
                    self.end_device_begun = sample

    def _playback(self, playing):
        self.playing = playing
        if not self.playing:
            self.playing_until = self.count + PLAYBACK_TAIL
        self._record("playback", state="start" if self.playing else "end")

    def _words(self, sample, count):
        if (
            type(sample) is int
            and type(count) is int
            and 0 <= sample <= len(self.audio)
            and 0 <= count <= 4096
        ):
            self.word_counts.append((sample, count))
            self.word_counts = self.word_counts[-250:]

    def new_words(self):
        """Words the second ASR added after the endpoint (None: it has not reported this turn)."""
        if not self.word_counts or self.end_sample is None:
            return None
        edge = self.end_sample + self.rules.word_lag_samples
        before = max((count for sample, count in self.word_counts if sample <= edge), default=0)
        after = max(
            (count for sample, count in self.word_counts if edge < sample <= self.count), default=None
        )
        if after is None:
            # Nothing reported past the catch-up margin yet.
            return 0 if any(sample > self.end_sample for sample, _ in self.word_counts) else None
        return max(0, after - before)

    def _similarity(self, voice):
        """(best voice score, in-turn score, profile score, compute ms) for candidate speech
        (`voice`, a voice_profile.Speech: its span is scored, its voiced samples count),
        each adjusted for how much speech it was made from (voice_profile.adjusted), so the
        rule's thresholds hold for a one-word continuation as for a sentence. The raw
        scores are kept for the trace (`voice_raw`, `people_scores`)."""
        from .. import voice_profile

        with self.reference_lock:
            reference = None if self.reference is None else self.reference.copy()
            reference_samples = self.reference_samples
            who = self.who
        everyone = [p["vector"] for p in self.people if p["vector"] is not None]
        if self.profile is not None:
            everyone.append(self.profile)
        if self.any_speaker:
            # Anyone may speak next: whichever enrolled voice speaks.
            profiles = everyone
        elif who is not None:
            # A recognised speaker is compared with their own profile.
            profiles = [who["vector"]]
        elif reference is not None and everyone:
            # Unknown, but heard: when the first words resemble a profile, only that one
            # counts, so someone else enrolled cannot carry on this person's
            # request; when they resemble none, any profile (see first_words_floor).
            score, closest = max(((float(np.dot(p, reference)), p) for p in everyone), key=lambda r: r[0])
            close = voice_profile.adjusted(score, reference_samples) >= self.rules.first_words_floor
            profiles = [closest] if close else everyone
        else:
            profiles = everyone
        if reference is None and not profiles:
            return None, None, None, None
        heard = len(voice)
        span = voice.span()
        vector, elapsed = self.models.speaker(span)
        self.assistant_score = (
            None if self.assistant is None else round(float(np.dot(self.assistant, vector)), 4)
        )
        self.assistant_heard_score = (
            None if self.assistant_heard is None else round(float(np.dot(self.assistant_heard, vector)), 4)
        )
        # Every named voice's score too: raw for offline studies of the voice rule (trace),
        # adjusted for the rule (relative_voice).
        self.people_scores = {
            p["id"]: round(float(np.dot(p["vector"], vector)), 4)
            for p in self.people
            if p["vector"] is not None
        }
        self.people_adjusted = {
            key: round(voice_profile.adjusted(value, heard), 4) for key, value in self.people_scores.items()
        }
        # How the first words score against each named voice (trace only).
        self.reference_people = (
            None
            if reference is None
            else {
                p["id"]: round(float(np.dot(p["vector"], reference)), 4)
                for p in self.people
                if p["vector"] is not None
            }
        )
        in_turn = None if reference is None else float(np.dot(reference, vector))
        profile = max(float(np.dot(p, vector)) for p in profiles) if profiles else None
        self.voice_raw = (max(v for v in (in_turn, profile) if v is not None), in_turn, profile)
        self.voice_samples_scored = heard
        self.voice_span_scored = len(span)
        # The first words against the new speech: both sides are short.
        in_turn = voice_profile.adjusted_pair(in_turn, reference_samples, heard)
        profile = voice_profile.adjusted(profile, heard)
        return max(v for v in (in_turn, profile) if v is not None), in_turn, profile, elapsed

    # New words that count with no detector hearing speech since the pause (_evaluate).
    UNHEARD_WORDS = 2

    def _evaluate(self):
        from .. import voice_profile

        if not self.waiting or self.count - self.last_check < 2560:
            return
        words = self.new_words() if not self.monitoring else None
        if (
            words
            and words < self.UNHEARD_WORDS
            and not (self.speech_since_end or any(n > (self.end_sample or 0) for n in self.device_onsets))
        ):
            # A streaming recogniser reports the request's own last word up to half a
            # second late ("How do you spell two?": "two" arrived 0.5 s after the end, and
            # nothing followed). A single new word counts only once a detector has heard
            # speech since the pause; more words count by themselves, as speech too quiet
            # for the detectors goes on (the recogniser alone heard "with a plant called").
            words = 0
        device_start = None
        if self.quiet and self.candidate_start is None:
            onsets = [n for n in self.device_onsets if n > (self.end_sample or 0)]
            device_start = onsets[-1] if onsets else None
        if self.candidate_start is None and device_start is None and not words:
            return
        # Quiet continued speech can fall under the CPU VAD while the second ASR
        # still hears words: then the candidate is simply the audio since the endpoint.
        start = (
            self.candidate_start
            if self.candidate_start is not None
            else device_start if device_start is not None else (self.end_sample or 0) + 1
        )
        # Which thresholds apply: playback's only while something may be playing.
        strict = self.monitoring and not self.quiet
        low = max((self.end_sample or 0) + 1, start - 4800)
        high = min(self.count, max(self.last_voiced, start) + self.rules.agreement_samples)
        # The device's evidence within agreement_samples of the candidate's start.
        agree = self.rules.agreement_samples
        device = (
            self.detector.continued(max(low, start - agree), min(high, start + agree))
            if self.detector is not None and self.rules.device_weight > 0
            else Continuation(None)
        )
        similarity = in_turn = profile = elapsed = None
        acoustic = None
        if self.onsets is not None and device.score is None:
            acoustic = self.acoustic.acoustic(self.onsets.recent())
        evidence, parts = self.rules.evidence_score(
            device=device.score, voice_samples=self.voice_samples, words=words, acoustic=acoustic
        )
        voice_samples = self.voice_samples
        voice = self._chosen(self.candidate_voice)[-RATE * 2 :] if self.candidate_voice else None
        if voice_samples < self.rules.minimum_voice_samples and words and words >= self.rules.full_words:
            low = max((self.end_sample or 0) + 1, self.count - RATE * 2)
            if self.count - low >= self.rules.minimum_voice_samples:
                voice, voice_samples = self._chosen([(low, self.count, None)]), self.count - low
        if voice_samples < self.rules.minimum_voice_samples and self.quiet and device.sure:
            # Too quiet for the CPU detector: check the voice on what the device's
            # detector heard, from its onset.
            low = max((self.end_sample or 0) + 1, start - 1600, self.count - RATE * 2)
            if self.count - low >= self.rules.minimum_voice_samples:
                voice, voice_samples = self._chosen([(low, self.count, None)]), self.count - low
        enough = voice is not None and voice_samples >= self.rules.minimum_voice_samples
        since_end = max(0, self.count - (self.end_sample or self.count)) / RATE
        needed = self.rules.evidence_needed(strict, since_end)
        cleared = evidence >= needed and self.rules.below_floor(parts) is None
        if enough and cleared:
            self.last_check = self.count
            similarity, in_turn, profile, elapsed = self._similarity(voice)
        accepted, reason = self.rules.decide_fused(
            evidence=evidence,
            voice_samples=voice_samples,
            similarity=similarity,
            monitoring=strict,
            parts=parts,
            since_end_s=since_end,
            people=self.people_adjusted if elapsed is not None else None,
            named=self.who["id"] if self.who else None,
            profile=profile,
        )
        if (
            accepted
            and self.monitoring
            and elapsed is not None
            and self.assistant_score is not None
            and self.assistant_score >= voice_profile.bar("assistant_voice", ASSISTANT_VOICE)
        ):
            accepted, reason = False, "assistant_voice"
        elif (
            accepted
            and elapsed is not None
            and self.talking()
            and self.assistant_heard_score is not None
            and self.assistant_heard_score >= voice_profile.bar("assistant_heard", ASSISTANT_HEARD)
        ):
            accepted, reason = False, "assistant_voice_heard"
        changed = reason != self.last_reason
        # The raw scores keep their names in the trace and the callbacks, so old and new
        # records compare; the adjusted ones (what the rule used) are noted beside them.
        raw_similarity, raw_in_turn, raw_profile = (
            self.voice_raw if elapsed is not None else (None, None, None)
        )
        # Keep every measured similarity for later threshold experiments. The
        # UI only needs a state transition, not each 160ms re-evaluation.
        if changed or accepted or elapsed is not None:
            self._record(
                "resume",
                accepted=accepted,
                reason=reason,
                onset_samples=start,
                # Which thresholds applied: the playback ones, or those used before an answer.
                strict=strict,
                talking=self.talking(),
                voice_samples=self.voice_samples,
                cpu_probability=self.cpu_probability,
                **device.details,
                speaker_similarity=raw_similarity,
                speaker_adjusted=similarity,
                # The voice floor, on the adjusted score.
                speaker_threshold=self.rules.speaker_needed(strict, since_end),
                compute_ms=elapsed,
                evidence=round(evidence, 4),
                evidence_parts={k: round(v, 3) for k, v in parts.items()},
                new_words=words,
                speaker_in_turn=raw_in_turn,
                speaker_profile=raw_profile,
                speaker_in_turn_adjusted=in_turn,
                speaker_profile_adjusted=profile,
                **(
                    {
                        "speaker_samples": self.voice_samples_scored,
                        # The audio the speaker model was given: the speech and its pauses.
                        "speaker_span_samples": self.voice_span_scored,
                        "speaker_people": self.people_scores,
                        "speaker_people_adjusted": self.people_adjusted,
                        "reference_samples": None if self.reference is None else self.reference_samples,
                        "reference_people": getattr(self, "reference_people", None),
                        "named": self.who["id"] if self.who else None,
                        "assistant_voice": self.assistant_score,
                        "assistant_heard": self.assistant_heard_score,
                    }
                    if elapsed is not None
                    else {}
                ),
            )
            self.last_reason = reason
            if (changed or accepted) and cleared:
                self.callback(
                    "resume_evidence",
                    {
                        "accepted": accepted,
                        "reason": reason,
                        "speaker_similarity": raw_similarity,
                        "speaker_adjusted": similarity,
                        "compute_ms": elapsed,
                    },
                )
        if accepted:
            if not self.monitoring:
                # The speech that reopened the request is part of it: a stretch of its own,
                # kept whole and joined to what came before without the pause between.
                self.stretch += 1
                resumed = [(a, b, self.stretch) for a, b, _ in self.candidate_voice]
                self.request_voice = (self.request_voice + resumed)[-250:]
                self.own_voice = (self.own_voice + resumed)[-500:]
            self.waiting = False
            self.resumed = True
            if not self.monitoring:
                self._end_resumed(start)
            self.callback(
                "resume",
                {
                    "start_samples": start,
                    "stream_samples": self.count,
                    "reason": reason,
                    "speaker_similarity": raw_similarity,
                    "speaker_adjusted": similarity,
                    "confirmation_ms": (self.count - start) / 16,
                },
            )
            self.candidate_start = None
            self.candidate_voice = []
            self.voice_samples = 0
            if self.onsets is not None:
                self.onsets.resumed()
            # Words heard so far belong to the resumed request, not to a later pause.
            self.word_counts = []

    def _audio(self, pcm):
        if self.count + len(pcm) > len(self.audio):
            if not self.monitoring:
                raise ValueError("Capture audio limit exceeded")
            # Listening over a reply, however long it is: the limit is the capture's.
            room = np.zeros(len(self.audio) + len(pcm), dtype=np.int16)
            self.audio = np.concatenate([self.audio, room])
            if self.free_end is not None:
                self.free_end.share(self.audio)
        self.audio[self.count : self.count + len(pcm)] = pcm
        self.count += len(pcm)
        free_end = self.free_end
        if free_end is not None:
            free_end.turn_audio(pcm)
        for samples, probability in self.vad.feed(pcm):
            self.cpu_probability = probability
            self._record("cpu_vad", model_samples=samples, probability=probability)
            voiced = probability >= self.rules.cpu_speech
            onsets = self.onsets
            if onsets is not None:
                onsets.block(probability, self.audio[max(0, samples - 512) : samples])
            # Speech for naming the voice (_speech); `loud` alone is speech the detector missed.
            chunk = self.audio[max(0, samples - 512) : samples]
            loud, self.levels = self._speech(False, chunk, self.levels)
            # This chunk's position (_chosen), should it be chosen as speech.
            position = (max(0, samples - 512), samples, self.stretch)
            if self.end_sample is None:
                if voiced or loud:
                    self.initial_voice = [*self.initial_voice, position][-125:]
                    self.request_voice = [*self.request_voice, position][-250:]
                    self.own_voice = [*self.own_voice, position][-500:]
            elif samples > self.end_sample:
                if voiced:
                    if self.candidate_start is None:
                        self.candidate_start = max(self.end_sample + 1, samples - 512)
                        self.last_reason = None
                    self.last_voiced = samples
                    self.candidate_voice.append(position)
                    if self.resumed and not self.waiting and not self.monitoring:
                        # The request goes on after an accepted pause.
                        self.request_voice = [*self.request_voice, position][-250:]
                        self.own_voice = [*self.own_voice, position][-500:]
                    if len(self.candidate_voice) > 63:
                        self.candidate_voice.pop(0)
                    self.voice_samples += 512
                    self.speech_since_end = True
                elif loud and self.resumed and not self.waiting and not self.monitoring:
                    # Naming only (cross-talk): speech the detector missed
                    # after an accepted pause, as before it. The voice check is unchanged.
                    self.own_voice = [*self.own_voice, position][-500:]
                if not voiced and samples - self.last_voiced > 8000:
                    self.candidate_start = None
                    self.candidate_voice = []
                    self.voice_samples = 0
            if free_end is not None:
                self._free_block(free_end, samples, probability)
            elif not self.waiting and not self.monitoring:
                self._end_block(samples, voiced)
            self._evaluate()
        if self.pending_end is not None and self.pending_end <= self.count:
            sample, self.pending_end = self.pending_end, None
            self._device_end(sample)

    def _run(self):
        try:
            while not self.closed.is_set():
                try:
                    kind, data = self.queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if kind == "audio":
                    self._audio(data)
                elif kind == "device":
                    self._device_input(data)
                    # Evaluate late device reports against preserved candidate PCM too.
                    self._evaluate()
                elif kind == "words":
                    self._words(*data)
                    self._evaluate()
                elif kind == "playback":
                    self._playback(data)
                    self._evaluate()
                elif kind == "committed":
                    self.monitoring = True
                    self.waiting = True
                elif kind == "wake":
                    self._wake(*data)
        except Exception as error:
            self.closed.set()
            self.callback(
                "error",
                {
                    "reason": "desktop_endpoint_model_error",
                    "error": type(error).__name__,
                    "detail": str(error)[:300],
                },
            )
