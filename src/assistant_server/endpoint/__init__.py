"""End of speech and resume: the server decides when a request is done.

A turn starts on a device event (a wake word, a button); from then on the server
alone decides when the request is done and whether the person went on after a pause.
It decides from the audio and its own CPU models, plus, when the device has one, the
device's own detector read as one score with one weight per device.

- `DesktopEndpoint` (desktop.py): one capture's end-of-speech proposals, resume and
  voice checks, on its own thread.
- `EndRules`, `ResumeRules` (rules.py): the evidence arithmetic both use, shared with
  the benchmarks. `ResumeSettings`: a per-install voice floor read from a file.
- `DeviceScore`, `ScoreStream`, `Continuation` (device.py): the device score.
- free.py: `SpeechEnd`, `ResumeEvidence` and `OnsetTracker`, a second device-free design
  (a silence ladder on a turn-end score; acoustic onset and loudness for resume).

See docs/desktop-endpointing.md.
"""

from .desktop import ASSISTANT_HEARD, ASSISTANT_VOICE, PLAYBACK_TAIL, RATE, DesktopEndpoint
from .device import Continuation, DeviceScore, ScoreStream
from .rules import EndRules, ResumeRules, ResumeSettings

__all__ = [
    "ASSISTANT_HEARD",
    "ASSISTANT_VOICE",
    "PLAYBACK_TAIL",
    "RATE",
    "Continuation",
    "DesktopEndpoint",
    "DeviceScore",
    "EndRules",
    "ResumeRules",
    "ResumeSettings",
    "ScoreStream",
]
