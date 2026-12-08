"""Ready-made devices on DeviceSession: this computer (LocalDevice) and a WAV file (FileDevice)."""

from .file import FileDevice, ScriptedRecogniser, read_wav

__all__ = ["FileDevice", "LocalDevice", "ScriptedRecogniser", "read_wav"]


def __getattr__(name):
    # Imported when first named: only it needs sounddevice and the system's PortAudio.
    if name == "LocalDevice":
        from .local import LocalDevice

        return LocalDevice
    raise AttributeError(name)
