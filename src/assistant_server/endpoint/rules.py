"""The end-of-speech and resume rules: the evidence arithmetic.

One definition, shared by the live endpoint (`SpeechEndpoint`) and the offline
benchmarks, so a study can never drift from what runs. Each rule merges the parts of
its evidence that are present as a weighted mean (a missing part leaves the mean; it
never counts as 0). A device's own detector is one part, `device`, whose weight is
the rule's `weight_device` times the device's `device_weight` (0: device signals off).
"""

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import threading

from .. import voice_profile

RATE = 16000


def voice_bar(name, value):
    """A field whose default is the voice bar `name`: `value`, unless a replacement speaker
    model brings its own (voice_profile.bar), read when the rules are made."""
    return field(default_factory=lambda: voice_profile.bar(name, value))


@dataclass(frozen=True)
class ResumeRules:
    """Whether new speech after a proposed end of speech continues the request.

    Every signal but the voice check is merged into one evidence score in [0, 1]; a
    resume needs that score and the voice score both above their thresholds. Voice scores
    and their thresholds here are adjusted for the length of speech they were made from
    (voice_profile.adjusted): the same floor for one word and for a sentence.
    """

    cpu_speech: float = 0.6  # CPU voice detector probability that counts as speech
    # Voice floor while the assistant may be speaking. Raw 0.55 moved by the shift measured
    # at raw 0.40: adjusted 0.42 lets other voices through as often as raw 0.40 did, pooled
    # over 0.4 to 2 s candidates (and 0.4 to 3 s references). 0.55 itself was not measured.
    speaker: float = voice_bar("speaker", 0.57)
    minimum_voice_samples: int = 6144  # 384 ms of CPU-confirmed speech before the voice check
    # A device's evidence counts within this distance of the candidate's start.
    agreement_samples: int = RATE
    # Evidence weights: the device's own score (its evidence that the person went on),
    # CPU-confirmed voiced time, and new words from a second (streaming) recogniser. A
    # part that is not available (no device, no second recogniser, or after the commit)
    # leaves the average. weight_device was tuned with a device that reports a speech
    # onset and a turn-taking score.
    weight_device: float = 1.5
    weight_voice: float = 0.5
    weight_words: float = 2.0
    # Without a device score (no device, or a device weight of 0) the server's own measure
    # of a speech onset takes its place: `acoustic`, 0..1 (free.ResumeEvidence.acoustic:
    # sustained speech clear of the noise floor, and how loud it is next to the request).
    # Never merged beside a device score, so a device's results do not depend on it.
    weight_acoustic: float = 1.5
    # This device's weight: 1 keeps weight_device, 0 leaves the device out (one number per
    # device, shared with EndRules.device_weight).
    device_weight: float = 1.0
    # Voiced audio and a new word count early, and no new word is required, so the
    # decision does not wait for the second recogniser's first word.
    full_voice_samples: int = 6400  # 400 ms of voiced audio counts as full evidence
    full_words: int = 1  # one new word counts as full evidence
    # A streaming recogniser emits words up to about 0.4 s late: text arriving within
    # this margin after the end of speech may belong to speech before it.
    word_lag_samples: int = 6400
    evidence: float = 0.45  # before the answer is committed
    evidence_playback: float = 0.7  # while the assistant may be speaking
    # Individual floors under the merged threshold: every available signal must also
    # clear its own minimum, so one strong signal cannot carry a case alone. Each is on
    # the signal's 0..1 scale; 0 = no floor.
    floor_device: float = 0.0
    floor_acoustic: float = 0.0
    floor_voice: float = 0.0
    floor_words: float = 0.0
    # A short continuation (one word) scores low against every voice, so the absolute
    # voice floor misses it. Before the answer, a voice that matches one enrolled
    # person clearly better than the others is accepted: at least relative_floor,
    # relative_lead ahead of the next, and that person is the named speaker when there
    # is one (0 disables). Replaces raw 0.25 (the same at 1.5 s of candidate speech): the
    # value that lets strangers through as often, pooled over 0.4 to 2 s.
    relative_floor: float = voice_bar("relative_floor", 0.278)  # whole speech: +0.005
    relative_lead: float = voice_bar("relative_lead", 0.15)
    # Voice floor before the commit, where nothing is playing; `speaker` stays the floor
    # during playback, when the assistant's own voice reaches the microphones. Replaces raw
    # 0.30: 0.33 let other voices through as often, pooled over 0.4 to 2 s candidates and
    # 0.4 to 3 s references of read speech; one more labelled false reopening needed 0.34.
    # Refitted on read speech with pauses kept, as the model is given it: the same 0.33
    # (other voices score no higher in-turn with their pauses kept), so no extra margin.
    speaker_precommit: float = voice_bar("speaker_precommit", 0.34)
    # Who may carry on an unknown speaker's request: when the first words resemble an
    # enrolled voice at least this much, only that voice and the first words count, so
    # someone else talking in the background is not taken for a continuation; when they
    # resemble none, any enrolled voice counts. Replaces raw 0.25 (the same at 1.5 s of
    # first words): as many strangers' first words over it, pooled over 0.4 to 3 s.
    first_words_floor: float = voice_bar("first_words_floor", 0.275)  # whole speech: +0.005
    # Less sensitive the longer the pause has lasted. For the first `patience_s` seconds
    # after the end-of-speech proposal the rule is as above; then the evidence needed
    # rises by `patience_rate` per second (up to `patience_max` more) and the voice floor
    # by `patience_voice_rate` (up to `patience_voice_max` more). Before the commit only;
    # a rate of 0 disables it. Real continuations come a median 1.6 s after the pause;
    # false reopenings (another voice assistant, singing) came 12 s and more after it.
    patience_s: float = 2.0
    patience_rate: float = 0.02
    patience_max: float = 0.25
    patience_voice_rate: float = 0.02
    patience_voice_max: float = 0.2

    def evidence_needed(self, monitoring, since_end_s=0.0):
        if monitoring:
            return self.evidence_playback
        late = max(0.0, since_end_s - self.patience_s)
        return self.evidence + min(self.patience_max, self.patience_rate * late)

    def speaker_needed(self, monitoring, since_end_s=0.0):
        if monitoring:
            return self.speaker
        late = max(0.0, since_end_s - self.patience_s)
        return self.speaker_precommit + min(self.patience_voice_max, self.patience_voice_rate * late)

    def relative_voice(self, people, named=None, monitoring=False, profile=None):
        """Whether the voice clearly is one enrolled person's (see relative_floor)."""
        if monitoring or self.relative_floor <= 0 or not people:
            return False
        ranked = sorted(people.items(), key=lambda item: -item[1])
        who, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        if best < self.relative_floor or best - second < self.relative_lead:
            return False
        if named is not None:
            return who == named
        # Unknown speaker: the leading profile must be the one the first words resemble.
        return profile is None or profile >= best - 0.05

    def voice_score(self, similarity, people=None, named=None, monitoring=False, profile=None):
        """The voice score the rule uses: a clearly recognised voice counts as just meeting
        the voice floor at the start of a pause. The floor still rises as the pause goes
        on (patience), so this helps a short continuation, not talk long after."""
        if similarity is not None and self.relative_voice(people, named, monitoring, profile):
            return max(similarity, self.speaker_precommit + 0.005)
        return similarity

    def parts(self, *, device, voice_samples, words, acoustic=None):
        """Evidence parts from raw signals (benchmarks recompute them under any rule)."""
        return self.evidence_score(
            device=device, voice_samples=voice_samples, words=words, acoustic=acoustic
        )[1]

    def fused_margin(
        self, *, parts, similarity, monitoring, since_end_s=0.0, people=None, named=None, profile=None
    ):
        """How far a decision point clears the rule (>= 0 accepts); None without a voice score."""
        if similarity is None or not math.isfinite(similarity):
            return None
        weights = self.weights()
        present = {k: v for k, v in parts.items() if v is not None and weights.get(k, 0) > 0}
        total = sum(weights[k] for k in present)
        merged = sum(weights[k] * present[k] for k in present) / total if total else 0.0
        similarity = self.voice_score(similarity, people, named, monitoring, profile)
        margin = min(
            merged - self.evidence_needed(monitoring, since_end_s),
            similarity - self.speaker_needed(monitoring, since_end_s),
        )
        if self.below_floor(present):
            margin = min(margin, -0.001)
        return margin

    def evidence_score(self, *, device, voice_samples, words, acoustic=None):
        """(merged score, its parts). `device`: the device's evidence that the person went
        on, 0..1 (None: no device score); `words`: None when no second recogniser reports;
        `acoustic`: the server's own onset evidence, used only without a device score."""
        parts = {}
        if device is not None and self.device_weight > 0:
            parts["device"] = min(1.0, max(0.0, device)) if math.isfinite(device) else 0.0
        elif acoustic is not None and self.weight_acoustic > 0:
            parts["acoustic"] = min(1.0, max(0.0, acoustic)) if math.isfinite(acoustic) else 0.0
        parts["voice"] = min(1.0, voice_samples / self.full_voice_samples)
        if words is not None:
            parts["words"] = min(1.0, words / self.full_words)
        weights = self.weights()
        total = sum(weights[k] for k in parts)
        return (sum(weights[k] * parts[k] for k in parts) / total if total else 0.0), parts

    def weights(self):
        """Each evidence part's weight; the device's scaled by device_weight."""
        return {
            "device": self.weight_device * max(0.0, self.device_weight),
            "acoustic": self.weight_acoustic,
            "voice": self.weight_voice,
            "words": self.weight_words,
        }

    def below_floor(self, parts):
        """The first available signal under its own minimum, or None."""
        floors = {
            "device": self.floor_device,
            "acoustic": self.floor_acoustic,
            "voice": self.floor_voice,
            "words": self.floor_words,
        }
        return next((name for name, value in parts.items() if value < floors[name]), None)

    def decide_fused(
        self,
        *,
        evidence,
        voice_samples,
        similarity,
        monitoring,
        parts=None,
        since_end_s=0.0,
        people=None,
        named=None,
        profile=None,
    ):
        weak = self.below_floor(parts or {})
        if weak:
            return False, weak + "_below_floor"
        if evidence < self.evidence_needed(monitoring, since_end_s):
            return False, "evidence_below_threshold"
        if voice_samples < self.minimum_voice_samples:
            return False, "collecting_cpu_speech"
        if similarity is None:
            return False, "speaker_reference_unavailable"
        clear = self.voice_score(similarity, people, named, monitoring, profile)
        if not math.isfinite(clear) or clear < self.speaker_needed(monitoring, since_end_s):
            return False, "speaker_mismatch"
        if clear > similarity:
            return True, "fused_evidence_clear_known_voice"
        return True, "fused_evidence_same_speaker"


@dataclass(frozen=True)
class EndRules:
    """When the request is done, with a device score: one rule for every pause.

    A device starts the turn; the assistant decides when speech ends. At every CPU voice
    detector block of silence it merges its own evidence, each part on 0..1:

    - silence: time since the last CPU-voiced block (full at `full_silence_s`);
    - turn: the turn-end model's completion probability, asked a fixed number of
      unvoiced blocks into the silence (TURN_CHECKS) and at a device's end of speech;
    - device: the device's own score that the person has finished (1 once it has
      proposed the end itself), weighted by `weight_device` times `device_weight`.

    The end is proposed when the weighted mean reaches `threshold` after at least
    `min_silence_s` of silence, and in any case after `max_silence_s`. The resume rule
    (ResumeRules) then decides whether the person went on. Without a device score
    (`device_weight` 0) the endpoint uses the learned end instead (free.LEARNED_MODEL).
    """

    # How much this device's detector counts, for both the end of speech and the resume
    # rule (1 = as tuned, 0 = off). One number per device.
    device_weight: float = 1.0
    # Tuned on 668 recorded requests (random search): with a device that has its own end
    # of speech, that end carries the decision once the CPU detector agrees there is
    # silence; the desktop's own evidence ends the request when the device's end is late
    # or never comes.
    weight_silence: float = 1.0
    weight_turn: float = 1.0
    weight_device: float = 3.0
    full_silence_s: float = 0.8
    threshold: float = 0.5
    min_silence_s: float = 0.2
    # The least silence once the device has proposed the end itself: its end of speech
    # while the CPU detector still hears voice waits for this much of the CPU's silence.
    device_min_silence_s: float = 0.08
    # ... for at most this long after the device's end (0.8 s cut a sentence a device had
    # ended mid-way while the person went on for 1 s more).
    device_wait_s: float = 1.2
    max_silence_s: float = 2.0
    # The least CPU-voiced time before the desktop's own evidence can end the request: the
    # wake word's tail at the start of the audio was otherwise taken for a request and
    # ended 0.5 s later.
    min_voice_s: float = 0.3
    # Unvoiced blocks (32 ms) into a silence at which the turn-end model is asked.
    TURN_CHECKS = (3, 5, 7, 10, 13, 16, 20, 25, 31, 39, 47)

    def score(self, *, silence_s, turn, device):
        """(merged score, parts); a part is None when its signal is unavailable."""
        parts = {
            "silence": min(1.0, max(0.0, silence_s) / self.full_silence_s),
            "turn": None if turn is None else min(1.0, max(0.0, turn)),
            "device": None if device is None or self.device_weight <= 0 else device,
        }
        weights = {
            "silence": self.weight_silence,
            "turn": self.weight_turn,
            "device": self.weight_device * self.device_weight,
        }
        present = {k: v for k, v in parts.items() if v is not None and weights[k] > 0}
        total = sum(weights[k] for k in present)
        return (sum(weights[k] * present[k] for k in present) / total if total else 0.0), parts

    def decide(self, *, silence_s, turn, device, device_since_s=None, voiced_s=None):
        """(propose now, merged score, parts). `device_since_s`: how long ago the device
        proposed the end itself (None: it has not). `voiced_s`: CPU-voiced time heard since
        listening began, not counting the waits on the resume rule (None: not counted)."""
        merged, parts = self.score(silence_s=silence_s, turn=turn, device=device)
        if silence_s >= self.max_silence_s:
            return True, merged, parts
        if parts["device"] != 1.0 and voiced_s is not None and voiced_s < self.min_voice_s:
            # Too little voice for a request of its own yet (the wake word's tail at the
            # start of the audio): only the device's end or the longest silence ends it.
            return False, merged, parts
        least = self.min_silence_s
        if parts["device"] == 1.0:
            # The device's end waits for the CPU detector's silence, but not for ever: a
            # noisy room can keep the CPU detector "hearing voice" long after.
            late = device_since_s is not None and device_since_s >= self.device_wait_s
            least = 0.0 if late else self.device_min_silence_s
        return silence_s >= least and merged >= self.threshold, merged, parts


class ResumeSettings:
    """A per-install voice floor for the resume rule, read from a small JSON file
    ({"speaker_min": 0..1}) at every turn; not a reliable identity probability."""

    def __init__(self, path, log=lambda *a, **kw: None, base=None):
        self.path = Path(path)
        self.log = log
        self.base = base or ResumeRules()
        self.current = self.base
        self.lock = threading.Lock()

    def snapshot(self):
        with self.lock:
            try:
                with self.path.open("rb") as source:
                    raw = source.read(1025)
                if len(raw) > 1024:
                    raise ValueError("Oversized resume settings")
                value = json.loads(raw)
                if not isinstance(value, dict) or set(value) != {"speaker_min"}:
                    raise ValueError("Expected speaker_min")
                minimum = value["speaker_min"]
                if type(minimum) not in {int, float} or not math.isfinite(minimum) or not 0 <= minimum <= 1:
                    raise ValueError("Invalid speaker_min")
                if minimum != self.current.speaker:
                    self.current = replace(self.base, speaker=float(minimum))
                    self.log(
                        "endpoint.rules.config",
                        speaker_threshold=float(minimum),
                        purpose="speech_continuation",
                    )
            except FileNotFoundError:
                self.current = self.base
            except (OSError, ValueError, TypeError):
                self.log("endpoint.rules.config_error", reason="keeping_last_valid_rules")
            return self.current
