"""A device's own detector, read as one score.

A device may report one probability `p` in 0..1, with the sample position it
describes, that the person has finished speaking (near 1) or is still speaking or
starting again (near 0). The endpoint merges it into both of its rules as one part,
`device`, with one weight per device (`device_weight`; 0 turns it off):

- end of speech (EndRules): `p` itself, and 1 once the device has proposed the end
  of speech on its own;
- resume (ResumeRules): `1 - p` around the start of the new speech.

`ScoreStream` reads plain `DesktopEndpoint.device_score(sample, p)` calls. A device
whose detector speaks another language (several detectors, events) subclasses
`DeviceScore` and is fed with `DesktopEndpoint.device_event(item)`: it turns its own
events into the same three answers, so the rules never see the device's signals.
"""

from dataclasses import dataclass, field
import math

RATE = 16000


@dataclass
class Continuation:
    """The device's evidence that the person went on after a pause."""

    score: float | None  # 0..1, None: the device has nothing to say
    # The device is sure on its own: speech too quiet for the CPU voice detector is then
    # checked for the voice from the device's onset.
    sure: bool = False
    details: dict = field(default_factory=dict)  # what the trace records


class DeviceScore:
    """One device's detector as one score. Every method runs on the endpoint's thread,
    in the order of the audio and the events, so a subclass needs no lock."""

    def observe(self, item):
        """Take one input from the device; return its signals, a list of (kind, sample):
        "end" (the device proposes the end of speech there) or "begin" (it hears speech
        start there)."""
        return []

    def finished(self, at):
        """The device's score at sample `at` that the person has finished, before it has
        proposed the end itself (None: no score)."""
        return None

    def continued(self, low, high):
        """The device's evidence that speech went on, from what it reported between samples
        `low` and `high` (inclusive)."""
        return Continuation(None)

    def voiced(self, low, high):
        """Whether the device heard voice in [low, high) (EndRules.device_voicing)."""
        return False


class ScoreStream(DeviceScore):
    """The plain device score: `observe((sample, p))` for each `device_score(sample, p)`.

    The device's end of speech is `p` rising to `end` or above; a speech onset is `p`
    falling to `begin` or below. The resume evidence is the highest `1 - p` reported in
    the window, counting the last score before it; `sure` when it reaches `sure`.
    """

    def __init__(self, end=0.9, begin=0.1, sure=0.9, keep=250):
        self.end, self.begin, self.sure, self.keep = end, begin, sure, keep
        self.scores = []  # (sample, p), in arrival order

    def observe(self, item):
        sample, p = item
        if type(sample) is not int or isinstance(p, bool) or not isinstance(p, (int, float)):
            return []
        if not math.isfinite(p) or sample < 0:
            return []
        p = min(1.0, max(0.0, float(p)))
        previous = self.scores[-1][1] if self.scores else None
        self.scores = (self.scores + [(sample, p)])[-self.keep :]
        signals = []
        if p >= self.end and (previous is None or previous < self.end):
            signals.append(("end", sample))
        if p <= self.begin and (previous is None or previous > self.begin):
            signals.append(("begin", sample))
        return signals

    def finished(self, at):
        known = [p for n, p in self.scores if n <= at]
        return known[-1] if known else None

    def continued(self, low, high):
        values = [1.0 - p for n, p in self.scores if low <= n <= high]
        before = [p for n, p in self.scores if n < low]
        if before:
            values.append(1.0 - before[-1])
        if not values:
            return Continuation(None)
        best = max(values)
        return Continuation(best, best >= self.sure, {"device_continued": round(best, 3)})

    def voiced(self, low, high):
        return any(low <= n < high and p <= self.begin for n, p in self.scores)
