"""Server-side end of speech and resume evidence for any device that streams 16 kHz mono audio.

A turn starts on a device event (a wake word, a button); from then on the server alone
decides when the request is done. Everything here runs on the audio and on the server's
own CPU models. A device may add ONE score of its own (a probability that speech has
ended, or that speech has started again), merged with a weight configured per device;
weight 0, or no score, is the device-free case.

Two parts:

- `SpeechEnd`: proposes the end of speech. A small learned model (`LEARNED`) decides at
  every voice-detector block of a silence from the streaming end-of-turn model's scores,
  the silence, levels and a voice check of the newest sound against the request's own
  voice. The streaming end-of-turn model is required: without it there is no end of
  speech without a device score (an earlier SmartTurn ladder was removed).
  Proposals are speculative: planning can start at once while the resume rule keeps
  listening for more speech.
- `ResumeEvidence.acoustic` and `OnsetTracker`: after a proposed end, the server's own
  measure of a speech onset (sustained speech clear of the room's noise floor, and how
  loud the new speech is next to the request itself), the resume rule's `acoustic` part
  (rules.ResumeRules.weight_acoustic) in place of a device's onset signals.

Sample positions count 16 kHz samples since the start of the stream. `models` provides
`vad_stream()` (whose `feed(int16)` returns `[(samples, probability)]` per 512-sample block),
`end(int16) -> (probability, milliseconds)` and `speaker(int16) -> (unit embedding,
milliseconds)`, as `turn_models.TurnModels` does; `turn` is a
`streaming_turn.StreamingTurn` (push(int16) -> [(samples, score)]).

Defaults were chosen on recorded requests from a device with hardware echo
cancellation. On a device without it the assistant's own voice
reaches the detector while it speaks; use the voice check against the assistant's voice,
or a device score, there.
"""

from dataclasses import dataclass, replace
import math

import numpy as np

RATE = 16000
BLOCK = 512


def level_db(pcm):
    """Root-mean-square level of int16 audio in dBFS (-90 for silence)."""
    audio = np.asarray(pcm, dtype=np.float32)
    if not len(audio):
        return -90.0
    rms = float(np.sqrt(np.mean(audio * audio)))
    return max(-90.0, 20 * math.log10(max(rms, 1e-9) / 32768.0))


@dataclass(frozen=True)
class SpeechEndSettings:
    """When to propose the end of speech: the learned decision (`learned`) on voice-detector
    blocks, `speech` the detector probability that counts as speech, `burst_blocks` speech
    blocks in a row that end a silence (shorter: a click), and `device_weight` the weight of
    the device's own end-of-speech score."""

    speech: float = 0.5
    burst_blocks: int = 3
    device_weight: float = 0.0
    learned: "LearnedEnd | None" = None


@dataclass(frozen=True)
class LearnedEnd:
    """A logistic model of "the request is finished", asked at every 32 ms block of a
    silence. Features (`SpeechEnd._learned_block`): the voice detector, the silence and
    speech so far, levels next to the request and the noise floor, the streaming end-of-turn
    model's scores in this silence, and the voice check of the newest sound against the
    request's own voice. It proposes when the silence has lasted `min_silence` and
    P >= `threshold`, or when the silence reaches `cap`. Fitted on recorded
    requests."""

    names: tuple
    mean: tuple
    scale: tuple
    weights: tuple
    bias: float
    threshold: float = 0.5
    min_silence: float = 0.3
    cap: float = 2.0

    def probability(self, features):
        z = self.bias
        for name, mean, scale, weight in zip(self.names, self.mean, self.scale, self.weights):
            z += weight * (features[name] - mean) / scale
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))


# Fitted on 714 development recordings (75070 silence blocks); 239 held-out recordings were
# kept for the test. Threshold and minimum silence were
# chosen by cross-validation on the development recordings.
LEARNED_MODEL = LearnedEnd(
    names=(
        "vad",
        "vad_mean5",
        "silence",
        "run",
        "speech_s",
        "since_start",
        "rel_req",
        "rel_floor",
        "eot",
        "eot_peak",
        "eot_mean",
        "eot_max05",
        "voice",
        "voice_age",
    ),  # fmt: skip
    mean=(
        0.31406,
        0.31967,
        1.17336,
        0.07751,
        2.18005,
        5.44485,
        -17.70589,
        2.82056,
        0.26392,
        0.35271,
        0.26465,
        0.29915,
        -0.63045,
        1.45237,
    ),  # fmt: skip
    scale=(
        0.11665,
        0.10757,
        0.9859,
        0.34362,
        1.8471,
        4.89146,
        10.34581,
        6.30532,
        0.20757,
        0.21619,
        0.1866,
        0.21176,
        0.61325,
        1.08552,
    ),  # fmt: skip
    weights=(
        -0.23413,
        -0.18328,
        0.26766,
        -0.11347,
        0.06984,
        -0.4272,
        0.01891,
        -0.0679,
        0.27239,
        -0.71619,
        0.02223,
        0.93168,
        -0.37566,
        -1.05521,
    ),  # fmt: skip
    bias=-0.30284,
)
# The streaming end-of-turn model plus the voice check (models.speaker), decided by the model.
LEARNED = SpeechEndSettings(learned=LEARNED_MODEL)


def merge(model, device, weight):
    """The completion score from the server's model and the device's score (weighted mean;
    the device's score is left out when it is missing or its weight is 0)."""
    if device is None or weight <= 0:
        return model
    if model is None:
        return device
    return (1 - weight) * model + weight * device


@dataclass
class Proposal:
    samples: int  # where speech is taken to have ended (start of the silence)
    decided_at: int  # the sample at which the proposal was made
    silence: float
    completion: float | None
    reason: str


class _LearnedState:
    """What the learned end of speech remembers about the stream (SpeechEnd._learned_block)."""

    def __init__(self):
        self.levels, self.vad, self.spoken, self.eot_recent = [], [], [], []
        self.first = None
        self.speech = 0
        self.eot_peak = self.eot_sum = 0.0
        self.reference_audio, self.references = [], []
        self.sim = None
        self.sim_at = None


class SpeechEnd:
    """Proposes the end of speech from the audio (and an optional device score).

    feed(pcm) returns a Proposal once per silence that ends the request, else None.
    After a proposal it keeps listening: when speech comes back (a resume), the next
    silence can be proposed again.
    """

    def __init__(self, models, turn=None, settings=None, device_weight=None):
        if turn is None:
            raise ValueError("The end of speech without a device needs the streaming end-of-turn model")
        self.models = models
        self.turn = turn
        self.settings = settings or LEARNED
        if self.settings.learned is None:
            self.settings = replace(self.settings, learned=LEARNED_MODEL)
        if device_weight is not None:
            self.settings = replace(self.settings, device_weight=float(device_weight))
        self.vad = models.vad_stream()
        self.audio = np.zeros(0, dtype=np.int16)
        self.count = 0
        self.silence_blocks = 0
        self.run = 0  # speech blocks in a row inside a silence
        self.silence_start = None
        self.turn_scores = []  # (samples, score) from the streaming model, newest last
        self.proposed = False
        self.holding = False
        self.device_score = None
        self.history = []
        self.learned = _LearnedState()

    def device(self, probability):
        """The device's own probability that speech has ended (latest value; None clears it)."""
        if probability is None or not math.isfinite(probability):
            self.device_score = None
        else:
            self.device_score = min(1.0, max(0.0, float(probability)))

    def share(self, audio):
        """Read the audio from another stream's buffer (the same sample clock) instead of
        feed(): then call turn_audio(pcm) with each chunk and block() per voice detector
        block (SpeechEndpoint does, with its own buffer and detector)."""
        self.audio = audio

    def turn_audio(self, pcm):
        """Push one chunk to the streaming end-of-turn model (with share())."""
        self.turn_scores = (self.turn_scores + list(self.turn.push(pcm)))[-64:]

    def block(self, samples, probability, propose=True):
        """One voice detector block (with share()); a Proposal or None. With `propose`
        False the block only updates what the decision remembers."""
        self.holding = not propose
        try:
            return self._learned_block(samples, probability)
        finally:
            self.holding = False

    def feed(self, pcm):
        pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
        self.audio = np.concatenate([self.audio, pcm])
        self.count += len(pcm)
        self.turn_scores = (self.turn_scores + list(self.turn.push(pcm)))[-64:]
        found = None
        for samples, probability in self.vad.feed(pcm):
            proposal = self._learned_block(samples, probability)
            found = found or proposal
        return found

    def resumed(self):
        """The person went on after the proposal (the resume rule's word), so the silence after
        that is proposed in its turn. Speech the voice detector heard has seen to it; after
        speech it missed (the second recogniser's words alone) a new silence starts here."""
        if not self.proposed:
            return
        self.proposed = False
        self.silence_blocks = self.run = 0
        self.silence_start = None
        self.learned.eot_peak = self.learned.eot_sum = 0.0

    def _ready_score(self, samples):
        """The newest streaming end-of-turn score of a step that is complete at `samples`
        (the model answers per step: a frame is known once its whole step has arrived)."""
        step = getattr(self.turn, "step", None) or 1
        best = 0.0
        for at, score in self.turn_scores:
            if -(-at // step) * step <= samples:
                best = score
        return best

    def _learned_block(self, samples, probability):
        s, st = self.settings, self.learned
        block = self.audio[samples - BLOCK : samples]
        index = samples // BLOCK - 1
        x = block.astype(np.float32)
        level = 20 * math.log10(max(1.0, float(np.sqrt(np.mean(x * x)))) / 32768.0)
        st.levels = (st.levels + [level])[-250:]
        st.vad = (st.vad + [probability])[-5:]
        # The voice check: the request's own voice from its first 0.4 s of VAD speech (then
        # its first 1 s), against the last 0.8 s every 160 ms while the VAD hears speech.
        if probability >= 0.5:
            if len(st.reference_audio) * BLOCK < RATE:
                st.reference_audio.append(block.copy())
                heard = len(st.reference_audio) * BLOCK
                if (
                    heard >= int(0.4 * RATE)
                    and len(st.references) == 0
                    or heard >= RATE
                    and len(st.references) == 1
                ):
                    st.references.append(
                        (samples, self.models.speaker(np.concatenate(st.reference_audio))[0])
                    )
            usable = [v for at, v in st.references if at < samples]
            if usable and index % 5 == 0 and samples >= 4000:
                window = self.audio[max(0, samples - int(0.8 * RATE)) : samples]
                st.sim = float(np.dot(usable[-1], self.models.speaker(window)[0]))
                st.sim_at = index
        speech = probability >= s.speech
        if speech and self.silence_blocks:
            self.run += 1
            speech = self.run >= s.burst_blocks
        if speech:
            if st.first is None:
                st.first = index
            st.speech += 1
            st.spoken = (st.spoken + [level])[-200:]
            st.eot_peak = st.eot_sum = 0.0
            self.silence_blocks = 0
            self.silence_start = None
            self.proposed = False
        else:
            if probability < s.speech:
                self.run = 0
            if self.silence_start is None:
                self.silence_start = samples - BLOCK
            self.silence_blocks += 1
        eot = self._ready_score(samples)
        st.eot_recent = (st.eot_recent + [eot])[-16:]
        if not speech:
            st.eot_peak = max(st.eot_peak, eot)
            st.eot_sum += eot
        if speech or st.first is None or self.proposed or self.holding:
            return None
        silence = self.silence_blocks * BLOCK / RATE
        floor = sorted(st.levels)[len(st.levels) // 10]
        bt = BLOCK / RATE
        features = {
            "vad": probability,
            "vad_mean5": sum(st.vad) / len(st.vad),
            "silence": min(3.0, silence),
            "run": min(10, self.run),
            "speech_s": min(15.0, st.speech * bt),
            "since_start": min(20.0, (index - st.first) * bt),
            "rel_req": level - (float(np.median(st.spoken)) if st.spoken else level),
            "rel_floor": level - floor,
            "eot": eot,
            "eot_peak": st.eot_peak,
            "eot_mean": st.eot_sum / self.silence_blocks,
            "eot_max05": max(st.eot_recent),
            "voice": st.sim if st.sim_at is not None and index - st.sim_at <= 16 else -1.0,
            "voice_age": min(3.0, (index - st.sim_at) * bt) if st.sim_at is not None else 3.0,
        }
        completion = merge(s.learned.probability(features), self.device_score, s.device_weight)
        model = s.learned
        finished = completion >= model.threshold and silence + 1e-9 >= model.min_silence
        if not finished and silence + 1e-9 < model.cap:
            return None
        self.proposed = True
        proposal = Proposal(self.silence_start, samples, round(silence, 3), completion, "learned_end")
        self.history.append(proposal)
        return proposal


# ---------------------------------------------------------------------------------------
# Resume


@dataclass(frozen=True)
class EvidenceSettings:
    """The server's own speech-onset measure (ResumeEvidence.acoustic): `onset` (sustained
    speech clear of the noise floor) and `loudness` (how loud the new speech is next to the
    request), averaged with their weights."""

    weight_onset: float = 0.5
    weight_loudness: float = 1.0
    onset_blocks: int = 8  # consecutive speech blocks (32 ms each) for a speech onset
    onset_snr: float = 10.0  # dB above the noise floor
    onset_relative: float = -14.0  # dB next to the request's own speech
    loudness_from: float = -18.0  # dB next to the request where loudness starts counting
    loudness_span: float = 12.0  # dB over which it reaches 1


@dataclass
class AcousticOnset:
    """Speech-onset measurements on the audio since a proposed end (the device-free
    replacement for a device's own speech-onset and turn-taking signals)."""

    run_blocks: int  # longest run of speech blocks since the candidate's start
    level: float | None  # dBFS of the candidate's voiced audio
    request_level: float | None  # dBFS of the request's voiced audio
    floor: float | None  # dBFS noise floor (10th percentile of block levels)


class ResumeEvidence:
    """The server's own evidence of a speech onset after a proposed end (stateless)."""

    def __init__(self, settings=None):
        self.settings = settings or EvidenceSettings()

    def onset_part(self, onset):
        s = self.settings
        if onset is None or onset.level is None:
            return 0.0
        ok = onset.run_blocks >= s.onset_blocks
        if onset.floor is not None:
            ok = ok and onset.level - onset.floor >= s.onset_snr
        if onset.request_level is not None:
            ok = ok and onset.level - onset.request_level >= s.onset_relative
        return 1.0 if ok else 0.0

    def loudness_part(self, onset):
        s = self.settings
        if onset is None or onset.level is None or onset.request_level is None:
            return 0.0
        return min(1.0, max(0.0, (onset.level - onset.request_level - s.loudness_from) / s.loudness_span))

    def acoustic(self, onset):
        """The onset and loudness parts as one score in 0..1 (their weighted mean), the
        server's own stand-in for a device's speech-onset evidence (ResumeRules.acoustic)."""
        s = self.settings
        onsets = onset if isinstance(onset, (list, tuple)) else [onset]
        total = s.weight_onset + s.weight_loudness
        if total <= 0:
            return 0.0
        found = max((self.onset_part(o) for o in onsets), default=0.0)
        loud = max((self.loudness_part(o) for o in onsets), default=0.0)
        return (s.weight_onset * found + s.weight_loudness * loud) / total


class OnsetTracker:
    """Measures AcousticOnset from a stream of voice-detector blocks (probability, int16 block),
    as the desktop endpoint forms a resume candidate: speech blocks after a proposed end, the
    candidate dropped after `reset` seconds without speech. Measurements of the last `hold`
    seconds stay available (a device's onset is likewise looked for within a window)."""

    def __init__(self, speech=0.6, history=250, reset=0.5, hold=0.5):
        self.speech = speech
        self.history = history
        self.reset_blocks = int(round(reset * RATE / BLOCK))
        self.hold_samples = int(hold * RATE)
        self.levels = []
        self.request = []
        self.samples = 0
        self.end = None
        self._clear()

    def _clear(self):
        self.candidate, self.run, self.best, self.quiet = [], 0, 0, 0
        self.measured = []

    def block(self, probability, pcm):
        pcm = np.asarray(pcm, dtype=np.int16)
        self.samples += len(pcm)
        self.levels = (self.levels + [level_db(pcm)])[-self.history :]
        voiced = probability >= self.speech
        if self.end is None:
            if voiced:
                self.request = (self.request + [pcm])[-self.history :]
            return
        if voiced:
            self.run += 1
            self.quiet = 0
            self.best = max(self.best, self.run)
            self.candidate = (self.candidate + [pcm])[-63:]
        else:
            self.run = 0
            self.quiet += 1
            if self.candidate and self.quiet > self.reset_blocks:
                self.candidate, self.best = [], 0
        if self.candidate:
            self.measured = [m for m in self.measured if self.samples - m[0] <= self.hold_samples]
            self.measured.append((self.samples, self.onset()))

    def ended(self, samples=None):
        """A proposed end: new speech from here is a resume candidate."""
        self.end = self.samples if samples is None else samples
        self._clear()

    def resumed(self):
        """The request goes on: its new speech joins the request."""
        self.request = (self.request + self.candidate)[-self.history :]
        self.end = None
        self._clear()

    def onset(self):
        """The current candidate's measurement."""
        floor = float(np.percentile(self.levels, 10)) if self.levels else None
        level = level_db(np.concatenate(self.candidate)[-2 * RATE :]) if self.candidate else None
        request = level_db(np.concatenate(self.request)[-8 * RATE :]) if self.request else None
        return AcousticOnset(self.best, level, request, floor)

    def recent(self):
        """Measurements of the last `hold` seconds, newest last."""
        return [m for at, m in self.measured if self.samples - at <= self.hold_samples]
