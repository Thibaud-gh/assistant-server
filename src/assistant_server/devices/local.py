"""This computer's microphone and speakers as a device: Enter starts a turn.

    python -m assistant_server                  # runs it with Assistant()
    python -m assistant_server --headphones     # the same, listening over its replies

    from assistant_server.devices import LocalDevice
    LocalDevice(assistant).run()                # Enter talks; q then Enter quits

Audio goes through the `sounddevice` package and the system's PortAudio (on Debian and
Ubuntu: apt install libportaudio2). `EventPrinter()` prints what happens (listening, the words
heard, the reply): pass it as `on_event=`, as the command does. There is no echo
cancellation, so on speakers a reply is interrupted by Enter, not by voice. With
headphones the microphone does not hear the reply: `LocalDevice(assistant,
echo_cancelled=True)` then listens over replies, and speech over one may interrupt it.
Every other keyword goes to the DeviceSession (on_event=, asr=, ...).
"""

from __future__ import annotations

import sys

from ..session import FRAME, RATE, DeviceSession
from ..tts.styles import strip_vocal_events


class EventPrinter:
    """An `on_event` that prints, one short line each, what a person at the computer needs
    to see: when it listens, thinks and is idle again, the words it heard, its reply, and
    errors."""

    def __init__(self, say=print, recogniser=None):
        """`recogniser`: whose words are printed (the assistant's `primary_asr`); the second
        recogniser's hearing is evidence for the end of speech, not what the person said.
        None: every recogniser's."""
        self.say = say
        self.recogniser = recogniser
        # The words last printed for each turn still going on.
        self.heard = {}
        # A reply was printed since listening last started (what follows it is no thinking).
        self.replied = False

    def __call__(self, event):
        name, state = event.get("event"), event.get("state")
        if name == "state" and (state in ("listening", "idle") or (state == "thinking" and not self.replied)):
            self.replied = self.replied and state != "listening"
            self.say("(%s)" % state)
        elif (
            name == "transcript.final"
            and (self.recogniser is None or event.get("model") in (None, self.recogniser))
            and self.heard.get(event.get("turn_id")) != event.get("text")
        ):
            # A request heard again once it went on after a pause is printed again.
            self.heard[event.get("turn_id")] = event.get("text")
            self.say("you: " + (event.get("text") or "(nothing heard)"))
        elif name == "reply.started" and event.get("text"):
            self.replied = True
            # The words as read: no "(laugh)" (tts.styles.VOCAL_EVENTS).
            self.say("assistant: " + strip_vocal_events(event["text"]))
        elif name == "error":
            self.say("(error: %s)" % event.get("error"))
        elif name == "turn.ended":
            self.heard.pop(event.get("turn_id"), None)


class LocalDevice:
    def __init__(self, assistant, *, input=None, output=None, **options):
        """`input`, `output`: sounddevice device names or indexes (None: the system's)."""
        try:
            import sounddevice as sd
        except (ImportError, OSError) as error:
            raise RuntimeError(f"this needs sounddevice and PortAudio (apt install libportaudio2): {error}")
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
