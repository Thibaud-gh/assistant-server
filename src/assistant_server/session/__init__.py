"""Sessions: a device's turns, from the microphone to the reply.

    from assistant_server.session import DeviceSession

    session = DeviceSession(assistant, play=speaker.write)
    session.start_turn()         # a wake word fired, or a button was pressed once
    session.feed(pcm)            # microphone audio, 16 kHz mono int16, all the time

`DeviceSession` is the class a device uses; its docstring lists everything a device can
declare. `TurnEngine` (engine.py) is the layer under it, for an adapter with its own wire
format (adapter.py: the callbacks such an adapter implements). `TurnSession` is what the
assistant's turns ask of a session: the engine is one; a stand-in for tests is another.
"""

from .adapter import FRAME, RATE, DeviceAdapter, Speech, Trigger
from .device_session import DeviceSession
from .engine import TurnEngine, audio_levels
from .turn_session import TurnSession

__all__ = [
    "FRAME",
    "RATE",
    "DeviceAdapter",
    "DeviceSession",
    "Speech",
    "Trigger",
    "TurnEngine",
    "TurnSession",
    "audio_levels",
]
