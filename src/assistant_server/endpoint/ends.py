"""When a request is over: what a decider of it does, and the one for a device with its own detector.

A SpeechEndpoint asks one of two: `DeviceEnd` (rules.EndRules) when the device has a detector
that counts, else `free.SpeechEnd`, the learned decision that needs no device. Both have the same
methods, called on the endpoint's thread in the order of the audio:

- `share(audio)`: the capture's audio, a buffer the endpoint fills; `heard(pcm)`: its next chunk;
- `block(samples, probability, voiced, listening)`: one voice detector block ending at `samples`,
  `voiced` when it counts as speech. An `End`, or None; always None unless `listening` (an end
  already proposed waits on the resume rule, or the assistant's reply is being listened over);
- `resumed(count, speech)`: the person went on. The request is `count` samples long and last heard
  at `speech`; the next silence may end it;
- `device_began(sample)`, `device_ended(sample, count)`: what the device's detector says.

An `End` is a proposal: planning may start, and the resume rule goes on listening for more.
"""

from dataclasses import dataclass

RATE = 16000
BLOCK = 512


@dataclass
class End:
    samples: int  # where in the capture the end is proposed
    evidence: dict  # what the trace records of the decision
    source: str = "desktop"  # or "device": it follows the device's own end of speech


class DeviceEnd:
    """EndRules, for a device whose detector counts (`detector`: a device.DeviceScore)."""

    def __init__(self, models, detector, rules):
        self.models, self.detector, self.rules = models, detector, rules
        self.audio = None
        # Where the request last went on from: its start, or a resume.
        self.since = 0
        # Its last voiced block; its unvoiced blocks since, and the turn-end model's latest
        # answer in them; how much was voiced; and the device's own end and onset of speech.
        self.last_voiced = None
        self.quiet = 0
        self.turn = None
        self.voiced = 0
        self.ended = None
        self.began = None

    def share(self, audio):
        self.audio = audio

    def heard(self, pcm):
        pass

    def block(self, samples, probability, voiced, listening):
        if not listening:
            return None
        if voiced:
            self.last_voiced = samples
            self.quiet, self.turn = 0, None
            self.voiced += BLOCK
        else:
            self.quiet += 1
            if self.last_voiced is not None and self.quiet in self.rules.TURN_CHECKS:
                self.turn, _ = self.models.end(self.audio[:samples])
        return self._decide(samples)

    def resumed(self, count, speech):
        self.since, self.last_voiced = count, speech
        self.quiet = max(0, count - speech) // BLOCK
        self.turn = self.ended = None

    def device_began(self, sample):
        if sample >= self.since:
            self.began = sample

    def device_ended(self, sample, count):
        if sample < self.since:
            return None
        self.ended = sample
        self.turn, _ = self.models.end(self.audio[:count])
        end = self._decide(count)
        return end and End(sample, end.evidence, "device")

    def _decide(self, at):
        """The rule at sample `at`."""
        if self.last_voiced is None and self.ended is None:
            # The CPU detector has heard no voice yet: only the device's own end of speech
            # can end the request (a voice the CPU detector misses), never a silence.
            return None
        speech = self.last_voiced if self.last_voiced is not None else self.began or 0
        silence = max(0, at - speech) / RATE
        propose, merged, parts = self.rules.decide(
            silence_s=silence,
            turn=self.turn,
            device=1.0 if self.ended is not None else self.detector.finished(at),
            device_since_s=None if self.ended is None else max(0, at - self.ended) / RATE,
            voiced_s=self.voiced / RATE,
        )
        if not propose:
            return None
        return End(
            at,
            {
                "score": round(merged, 4),
                "parts": {k: (None if v is None else round(v, 3)) for k, v in parts.items()},
                "silence_s": round(silence, 3),
                "device_weight": self.rules.device_weight,
            },
        )
