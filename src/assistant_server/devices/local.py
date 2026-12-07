"""This computer's microphone and speakers as a device: Enter starts a turn.

    python -m assistant_server                  # runs it with Assistant()

    from assistant_server.devices import LocalDevice
    LocalDevice(assistant).run()                # Enter talks; q then Enter quits

Audio goes through the optional `sounddevice` package (pip install sounddevice). There is
no echo cancellation, so a reply is interrupted by Enter, not by voice; headphones help.
Every other keyword goes to the DeviceSession (on_event=, asr=, ...).
"""

from __future__ import annotations

import sys

from ..session import FRAME, RATE, DeviceSession


class LocalDevice:
    def __init__(self, assistant, *, input=None, output=None, **options):
        """`input`, `output`: sounddevice device names or indexes (None: the system's)."""
        try:
            import sounddevice as sd
        except (ImportError, OSError) as error:
            raise RuntimeError(f"this needs sounddevice and PortAudio (pip install sounddevice): {error}")
        # The speaker at its own rate (the session resamples); the microphone at 16 kHz.
        self.speaker = sd.OutputStream(channels=1, dtype="int16", device=output)
        self.session = DeviceSession(
            assistant, play=self.play, stop=self.stop, output_rate=int(self.speaker.samplerate), **options
        )
        self.microphone = sd.InputStream(
            samplerate=RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME,
            device=input,
            callback=lambda data, frames, at, status: self.session.feed(data[:, 0]),
        )

    def play(self, pcm):
        self.speaker.write(pcm.reshape(-1, 1))

    def stop(self):
        self.speaker.abort()  # drops what is buffered
        self.speaker.start()

    def run(self, keys=sys.stdin, say=print):
        """Enter starts a turn; q then Enter (or the end of input) stops."""
        self.speaker.start()
        self.microphone.start()
        say("Press Enter, then speak. q then Enter quits.")
        try:
            for line in keys:
                if line.strip().lower() == "q":
                    break
                self.session.start_turn("button")
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self):
        self.microphone.stop()
        self.session.close()
        self.speaker.stop()
