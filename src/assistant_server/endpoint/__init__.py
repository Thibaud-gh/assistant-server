"""End of speech and resume: the server decides when a request is done.

A turn starts on a device event (a wake word, a button); from then on the server
alone decides when the request is done and whether the person went on after a pause.
It decides from the audio and its own CPU models, plus, when the device has one, the
device's own detector read as one score with one weight per device.

- `SpeechEndpoint` (speech.py): one capture's end-of-speech proposals and resume, on its own
  thread.
- ends.py: what a decider of the end of speech does, and `DeviceEnd`, the one for a device score.
- naming.py: `Naming`, whose voice it is and whether new speech is the same person's.
- `EndRules`, `ResumeRules` (rules.py): the evidence arithmetic both use, shared with
  the benchmarks. `ResumeSettings`: a per-install voice floor read from a file.
- `DeviceScore`, `ScoreStream`, `Continuation` (device.py): the device score.
- free.py: `SpeechEnd`, `ResumeEvidence` and `OnsetTracker`, what decides without a device
  score (a learned end of speech; acoustic onset and loudness for resume).
"""

from .speech import ASSISTANT_HEARD, ASSISTANT_VOICE, PLAYBACK_TAIL, RATE, SpeechEndpoint
from .device import Continuation, DeviceScore, ScoreStream
from .rules import EndRules, ResumeRules, ResumeSettings

__all__ = [
    "ASSISTANT_HEARD",
    "ASSISTANT_VOICE",
    "PLAYBACK_TAIL",
    "RATE",
    "Continuation",
    "DeviceScore",
    "EndRules",
    "ResumeRules",
    "ResumeSettings",
    "ScoreStream",
    "SpeechEndpoint",
]
