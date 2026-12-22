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
import queue
import threading

import numpy as np

from .. import voice_profile
from .device import Continuation
from .ends import DeviceEnd
from .free import LEARNED_MODEL, OnsetTracker, ResumeEvidence, SpeechEnd
from .naming import Naming
from .rules import EndRules, ResumeRules

RATE = 16000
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
    when the device has none (a plain ScoreStream reads `device_score()` calls).
    `device_weight` is that device's weight in both rules (None: the rules' own).
    `max_samples` bounds the capture; listening over its reply goes on past it.

    Without device signals (no detector, or a device weight of 0) the end of speech is
    free.SpeechEnd's learned decision, which needs `turn_stream` (a fresh
    streaming_turn.StreamingTurn for this capture; `learned`: another free.LearnedEnd than
    LEARNED_MODEL). The resume rule then takes its acoustic part (ResumeRules.weight_acoustic)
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
        self.word_counts = []  # (audio samples, running word count) from the second ASR
        self.queue = queue.Queue(1024)
        self.closed = threading.Event()
        self.audio = np.zeros(max_samples, dtype=np.int16)
        self.count = 0
        self.vad = models.vad_stream()
        # Whose voice it is (naming.py): the request's name, and whether new speech is the same
        # person's.
        self.naming = Naming(
            models,
            self.rules,
            self._record,
            lambda who: self.callback("speaker", who),
            people=people,
            profile=profile,
            any_speaker=any_speaker,
            recent=recent,
            reference=reference,
            reference_samples=reference_samples,
            who=who,
            heard=heard,
            assistant=assistant,
            assistant_heard=assistant_heard,
        )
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
        # What decides that the request is over (ends.py): the device's score with the silence
        # and the turn-end model, or without a device the learned end of speech; and, without
        # one, the server's own onset measurements for the resume rule's acoustic part.
        self.onsets = None
        if self.device_on():
            self.ending = DeviceEnd(models, detector, self.end_rules)
        else:
            if turn_stream is None:
                raise ValueError(
                    "Without a device score the end of speech needs the streaming end-of-turn model"
                )
            self.ending = SpeechEnd(models, turn_stream, learned or LEARNED_MODEL)
            if self.rules.weight_acoustic > 0:
                self.onsets = OnsetTracker(speech=self.rules.cpu_speech)
                self.acoustic = ResumeEvidence()
                if monitor:
                    self.onsets.ended(0)
        self._share()
        self.thread = threading.Thread(target=self._run, name="speech-endpoint", daemon=True)
        self.thread.start()

    def _share(self):
        """The parts read the capture's audio from one buffer."""
        self.ending.share(self.audio)
        self.naming.share(self.audio)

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
        Ignored without a detector or at a device weight of 0: the device-free decisions
        stand."""
        if not self.device_on():
            return False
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

    # What the session asks about the voice (naming.Naming), from its own threads.

    def speaker_reference(self):
        """A speaker vector of this request's first words, or None."""
        return self.naming.speaker_reference()

    @property
    def reference_samples(self):
        """How much speech that vector was made from."""
        return self.naming.reference_samples

    @property
    def who(self):
        """The person this request is named as (one of `people`), or None."""
        return self.naming.who

    @property
    def inherited(self):
        """Whether this capture follows another one's speech (a follow-up, a barge-in)."""
        return self.naming.inherited

    def speaker(self):
        """The person recognised in this request ({"id", "name"}), or None: unknown."""
        return self.naming.speaker()

    def heard(self):
        """This request's speech so far, for the turn that follows in the conversation."""
        return self.naming.heard()

    def likeness(self, vector):
        """How much this capture's own speech sounds like a given voice (unit vector), or None."""
        return self.naming.likeness(vector)

    def cross_talk(self):
        """Whether this capture sounds like people talking to each other."""
        return self.naming.cross_talk()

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
        if self.onsets is not None:
            self.onsets.ended(samples)
        self.naming.ended(samples)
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

    def _propose(self, end):
        """The end of speech, when a decider has one (ends.End)."""
        if end is not None:
            self._endpoint(end.samples, end.source, end.evidence)

    def _device_end(self, sample):
        """The device proposed the end of speech at `sample`: one more signal."""
        if not self.waiting and not self.monitoring:
            self._propose(self.ending.device_ended(sample, self.count))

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
                if not self.waiting:
                    self.ending.device_began(sample)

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

    # New words that count with no detector hearing speech since the pause (_evaluate).
    UNHEARD_WORDS = 2

    def _evaluate(self):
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
        match = acoustic = None
        if self.onsets is not None and device.score is None:
            acoustic = self.acoustic.acoustic(self.onsets.recent())
        evidence, parts = self.rules.evidence_score(
            device=device.score, voice_samples=self.voice_samples, words=words, acoustic=acoustic
        )
        voice_samples = self.voice_samples
        voice = self.naming.chosen(self.candidate_voice)[-RATE * 2 :] if self.candidate_voice else None
        if voice_samples < self.rules.minimum_voice_samples and words and words >= self.rules.full_words:
            low = max((self.end_sample or 0) + 1, self.count - RATE * 2)
            if self.count - low >= self.rules.minimum_voice_samples:
                voice, voice_samples = self.naming.chosen([(low, self.count, None)]), self.count - low
        if voice_samples < self.rules.minimum_voice_samples and self.quiet and device.sure:
            # Too quiet for the CPU detector: check the voice on what the device's
            # detector heard, from its onset.
            low = max((self.end_sample or 0) + 1, start - 1600, self.count - RATE * 2)
            if self.count - low >= self.rules.minimum_voice_samples:
                voice, voice_samples = self.naming.chosen([(low, self.count, None)]), self.count - low
        enough = voice is not None and voice_samples >= self.rules.minimum_voice_samples
        since_end = max(0, self.count - (self.end_sample or self.count)) / RATE
        needed = self.rules.evidence_needed(strict, since_end)
        cleared = evidence >= needed and self.rules.below_floor(parts) is None
        if enough and cleared:
            self.last_check = self.count
            match = self.naming.compare(voice)
        who = self.naming.who
        named = who["id"] if who else None
        accepted, reason = self.rules.decide_fused(
            evidence=evidence,
            voice_samples=voice_samples,
            similarity=match and match.similarity,
            monitoring=strict,
            parts=parts,
            since_end_s=since_end,
            people=match and match.people,
            named=named,
            profile=match and match.profile,
        )
        if (
            accepted
            and self.monitoring
            and match is not None
            and match.assistant is not None
            and match.assistant >= voice_profile.bar("assistant_voice", ASSISTANT_VOICE)
        ):
            accepted, reason = False, "assistant_voice"
        elif (
            accepted
            and match is not None
            and self.talking()
            and match.assistant_heard is not None
            and match.assistant_heard >= voice_profile.bar("assistant_heard", ASSISTANT_HEARD)
        ):
            accepted, reason = False, "assistant_voice_heard"
        changed = reason != self.last_reason
        # Keep every measured similarity for later threshold experiments. The
        # UI only needs a state transition, not each 160ms re-evaluation.
        if changed or accepted or match is not None:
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
                # The raw scores keep their names in the trace and the callbacks, so old and new
                # records compare; the adjusted ones (what the rule used) are noted beside them.
                speaker_similarity=match and match.raw_similarity,
                speaker_adjusted=match and match.similarity,
                # The voice floor, on the adjusted score.
                speaker_threshold=self.rules.speaker_needed(strict, since_end),
                compute_ms=match and match.compute_ms,
                evidence=round(evidence, 4),
                evidence_parts={k: round(v, 3) for k, v in parts.items()},
                new_words=words,
                speaker_in_turn=match and match.raw_in_turn,
                speaker_profile=match and match.raw_profile,
                speaker_in_turn_adjusted=match and match.in_turn,
                speaker_profile_adjusted=match and match.profile,
                **(
                    {
                        "speaker_samples": match.samples,
                        "speaker_span_samples": match.span_samples,
                        "speaker_people": match.raw_people,
                        "speaker_people_adjusted": match.people,
                        "reference_samples": match.reference_samples,
                        "reference_people": match.reference_people,
                        "named": named,
                        "assistant_voice": match.assistant,
                        "assistant_heard": match.assistant_heard,
                    }
                    if match is not None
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
                        "speaker_similarity": match and match.raw_similarity,
                        "speaker_adjusted": match and match.similarity,
                        "compute_ms": match and match.compute_ms,
                    },
                )
        if accepted:
            if not self.monitoring:
                self.naming.resumed(self.candidate_voice)
            self.waiting = False
            self.resumed = True
            if not self.monitoring:
                self.ending.resumed(self.count, max(self.last_voiced, start))
            self.callback(
                "resume",
                {
                    "start_samples": start,
                    "stream_samples": self.count,
                    "reason": reason,
                    "speaker_similarity": match and match.raw_similarity,
                    "speaker_adjusted": match and match.similarity,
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
            self._share()
        self.audio[self.count : self.count + len(pcm)] = pcm
        self.count += len(pcm)
        self.ending.heard(pcm)
        for samples, probability in self.vad.feed(pcm):
            self.cpu_probability = probability
            self._record("cpu_vad", model_samples=samples, probability=probability)
            voiced = probability >= self.rules.cpu_speech
            onsets = self.onsets
            if onsets is not None:
                onsets.block(probability, self.audio[max(0, samples - 512) : samples])
            # For naming the voice, `loud` alone is speech the detector missed.
            loud = self.naming.loud(self.audio[max(0, samples - 512) : samples])
            # This chunk's position, should it be chosen as speech (naming.Naming).
            position = (max(0, samples - 512), samples, self.naming.stretch)
            if self.end_sample is None:
                if voiced or loud:
                    self.naming.said(position, first=True)
            elif samples > self.end_sample:
                if voiced:
                    if self.candidate_start is None:
                        self.candidate_start = max(self.end_sample + 1, samples - 512)
                        self.last_reason = None
                    self.last_voiced = samples
                    self.candidate_voice.append(position)
                    if self.resumed and not self.waiting and not self.monitoring:
                        # The request goes on after an accepted pause.
                        self.naming.said(position)
                    if len(self.candidate_voice) > 63:
                        self.candidate_voice.pop(0)
                    self.voice_samples += 512
                    self.speech_since_end = True
                elif loud and self.resumed and not self.waiting and not self.monitoring:
                    # The voice check is unchanged by speech the detector missed.
                    self.naming.missed(position)
                if not voiced and samples - self.last_voiced > 8000:
                    self.candidate_start = None
                    self.candidate_voice = []
                    self.voice_samples = 0
            listening = not self.waiting and not self.monitoring
            self._propose(self.ending.block(samples, probability, voiced, listening))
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
                    self.naming.wake(*data)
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
