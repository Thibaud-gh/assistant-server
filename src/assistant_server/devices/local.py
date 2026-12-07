"""A reference device: this computer's microphone and speakers, a turn on a key press.

The smallest complete Device (assistant_server.session.device): it streams the
microphone to its DeviceSession, plays what the session paces out, and does what a
device with one capture stream does when the session closes the microphone, stops a
turn or hands the stream over to a follow-up. It has no echo cancellation
(`Capabilities.echo_cancellation` False), so the session does not listen over its replies:
no barge-in by voice (press again to interrupt), but the window after a reply works (also
after an answer given at once, when the turn ends), and a reply that asks something opens
a capture for the answer once it has drained. Audio goes through `sounddevice` when it is
installed (optional); any object with `write(int16 array)` can stand in for the speakers.

    device = LocalDevice()
    session = DeviceSession(device, log, assistant=assistant, asr=recogniser)
    device.attach(session)
    device.start_audio()          # sounddevice microphone and speakers
    device.press()                # a key or button pressed once: a turn starts

Every callback is made with the session's lock held, so it never calls the session
directly: work for the session goes through one queue, handled in order on the
device's own thread, as a network device's reader would.
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np

from ..session.device import FRAME, RATE, Capabilities, Trigger


class LocalDevice:
    capabilities = Capabilities(
        interim_speech=True, early_commit=True, session_endpointing=True, continuous_capture=True
    )

    def __init__(self, output=None, log=print):
        self.output = output
        self.say = log
        self.session = None
        self.work = queue.Queue()
        self.timers = []
        self.results = []
        # Turns whose window after the reply is already open (end_reply); last replies not
        # yet reported drained (until their turn has ended); and turns whose reply asked
        # something, for which a capture opens once the reply is reported drained.
        self.windows = set()
        self.drains = {}
        self.questions = set()
        self.thread = None
        self.input = None
        self.closed = threading.Event()

    # Set up.

    def attach(self, session):
        self.session = session
        self.thread = threading.Thread(target=self._run, name="local-device", daemon=True)
        self.thread.start()
        return self

    def start_audio(self, device=None):
        """Open the microphone and the speakers with sounddevice (pip install sounddevice)."""
        import sounddevice as sd

        if self.output is None:
            self.output = sd.OutputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=FRAME)
            self.output.start()
        self.input = sd.InputStream(
            samplerate=RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME,
            device=device,
            callback=lambda data, frames, at, status: self.microphone(data[:, 0].copy()),
        )
        self.input.start()

    def close(self):
        self.closed.set()
        for timer in self.timers:
            timer.cancel()
        if self.input is not None:
            self.input.stop()
            self.input.close()
        self.work.put(None)
        if self.thread is not None:
            self.thread.join(timeout=2)

    # Into the session, in order, on the device thread.

    def press(self, trigger=Trigger.BUTTON):
        """A key or button pressed once (not held): a turn starts."""
        self._queue(self.session.begin, trigger)

    def microphone(self, pcm):
        """Microphone audio, int16 mono at 16 kHz, any length."""
        self._queue(self.session.feed, pcm)

    def _queue(self, call, *args):
        self.work.put((call, args))

    def _later(self, seconds, call, *args):
        timer = threading.Timer(seconds, self._queue, (call,) + args)
        timer.daemon = True
        self.timers.append(timer)
        timer.start()

    def _run(self):
        while True:
            item = self.work.get()
            if item is None:
                self.work.task_done()
                return
            call, args = item
            try:
                call(*args)
            except Exception as error:  # one bad signal must not stop the device
                self.say(f"device: {type(error).__name__}: {error}")
            finally:
                self.work.task_done()

    def idle(self, timeout=5.0):
        """Wait until the queued work is done (for tests and scripts)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.work.unfinished_tasks == 0:
                return True
            time.sleep(0.005)
        return False

    # Device callbacks.

    def open_reply(self, speech):
        pass

    def begin_reply(self, speech):
        return True

    def encode_reply_frame(self, speech, sequence, frame):
        return frame

    def send_reply_frame(self, speech, frame):
        if self.output is not None:
            self.output.write(np.asarray(frame, dtype=np.int16).reshape(-1, 1))
        return True

    def end_reply(self, speech, follow_up=False, listen_ms=None):
        turn = speech.turn_id
        if speech.interim:
            self._queue(
                self.session.playback_done,
                turn,
                {"session": turn, "intermediate": True, "speech_id": speech.speech_id},
            )
            return True
        data = {"session": turn, "interactive_listening": bool(listen_ms)}
        if listen_ms:
            # The window after the reply opens at once: nothing said in it, it closes.
            self.windows.add(turn)
            self._queue(self.session.playback_done, turn, data)
            self._later(listen_ms / 1000, self.session.monitor_ended, turn)
        else:
            # Reported drained once the turn has ended (end_turn), or after 2 s, as by a
            # speaker that plays a little behind: the turn's end must still reach the device.
            self.drains[turn] = data
            self._later(2.0, self._drained, turn)
        if follow_up:
            # The reply asked something: listen again, as for a new turn, once it has drained.
            self.questions.add(turn)
        return True

    def _drained(self, turn):
        data = self.drains.pop(turn, None)
        if data is not None:
            self.session.playback_done(turn, data)
        if turn in self.questions:
            self.questions.discard(turn)
            self.session.begin(Trigger.FOLLOW_UP)

    def release_reply(self, speech):
        pass

    def resume_reply(self, turn_id, dropped_turn_id):
        return False  # cannot pause, so nothing to resume

    def stop_reply(self, turn_id, reason):
        return True

    def close_mic(self, turn_id, barge_in, keep_monitoring):
        # The request is over. The microphone goes on streaming (for a follow-up); the
        # session decides what that audio is.
        self._queue(
            self.session.capture_ended,
            turn_id,
            {"session": turn_id, "reason": "assistant_ready", "monitoring": bool(keep_monitoring)},
        )
        return True

    def stop_turn(self, turn_id):
        self._queue(self.session.turn_cancelled, turn_id, {"session": turn_id, "reason": "stopped"})
        return True

    def continue_turn(
        self, turn_id, start_sample, reason, interactive, pause_playback=False, next_turn_id=None
    ):
        if next_turn_id is None:
            return False
        self._queue(self.session.hand_over, "followup" if interactive else "bargein")
        return True

    def show_transcript(self, turn_id, result):
        return True

    def transcript_done(self, turn_id):
        return True

    def name_speaker(self, turn_id, speaker_id, name):
        return True

    def ignore_voice(self, turn_id, reason):
        return True

    def recording_enabled(self, turn_id, enabled):
        return True

    def show_progress(self, turn_id, event):
        return True

    def end_turn(self, turn_id, result):
        self.results.append(dict(result))
        listen_ms = result.get("listen_ms")
        if listen_ms and turn_id not in self.windows:
            # An answer given at once was spoken as interim speech and the turn ends here:
            # the window after it opens now, as after a last reply.
            self.windows.add(turn_id)
            self._queue(
                self.session.playback_done, turn_id, {"session": turn_id, "interactive_listening": True}
            )
            self._later(listen_ms / 1000, self.session.monitor_ended, turn_id)
        self._queue(self._drained, turn_id)
        return True

    # The device's own state, for the rules and the planner (DeviceActions).

    def state(self):
        return {"music": {"available": False, "playing": False}, "timers": []}
