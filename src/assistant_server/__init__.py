"""assistant_server: a desktop voice-assistant pipeline for any device.

A device streams microphone audio, with optional on-device signals, and plays the
audio that comes back. Speech recognition, end-of-speech and resume decisions,
speaker naming, rules, the planner and speech synthesis run on the desktop.

Everything one install downloads or learns lives in one data folder (see
assistant_server.config); the package itself holds code and starter files only.

    from assistant_server import Assistant, DeviceSession, Trigger
"""

# The main entry points, imported when first named (importing the package stays cheap).
_EXPORTS = {
    "Assistant": "assistant",
    "Config": "config",
    "Decision": "rules",
    "DeviceAdapter": "session",
    "DeviceSession": "session",
    "Feature": "features",
    "Rule": "rules",
    "TurnEngine": "session",
    "Trigger": "session",
}


def __getattr__(name):
    if name in _EXPORTS:
        from importlib import import_module

        return getattr(import_module("." + _EXPORTS[name], __name__), name)
    raise AttributeError(name)
