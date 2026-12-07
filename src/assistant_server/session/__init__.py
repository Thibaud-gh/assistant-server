"""One DeviceSession per device connection: the turn engine, and what a device implements.

    from assistant_server.session import Capabilities, DeviceSession, Trigger

    session = DeviceSession(device, log, assistant=assistant, asr=recogniser,
                            endpoint=(Endpoint, ResumeRules), capabilities=Capabilities(...))
    session.begin(Trigger.BUTTON)
    session.feed(pcm)            # int16 mono, 16 kHz
"""

from .device import FRAME, RATE, Capabilities, Device, Listening, Speech, Trigger
from .engine import DeviceSession, audio_levels

__all__ = [
    "FRAME",
    "RATE",
    "Capabilities",
    "Device",
    "DeviceSession",
    "Listening",
    "Speech",
    "Trigger",
    "audio_levels",
]
