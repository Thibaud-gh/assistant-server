"""The parts of the computer device that touch the computer: microphone, echo cancellation,
wake word, speaker and screen, with nothing about turns in them.

    front = DeviceFrontEnd(SoundDeviceMicrophone(), SoundDeviceSpeaker(),
                           wake_word=wakeword.load("hey_jarvis"), screen=Screen())
    front.on_audio = send_microphone      # 16 kHz int16, 20 ms frames, echo already removed
    front.on_trigger = start_turn          # "wake_word" or "button"
    front.on_drained = speech_played       # a piece of speech has been played to the end
    front.start()
    front.play(play_id, frame)             # reply audio, 16 kHz int16, as it comes
    front.end_play(play_id)                # no more frames for this piece
    front.stop_play()                      # drop what is waiting (a new turn, a barge-in)
    front.show({"state": "thinking"})      # the screen

The session that drives it (device.computer_session) can run in the same process, or on
another computer with these calls carried over a network connection: the front end does
not care.

The echo canceller runs on every microphone frame, fed with every sample the speaker plays
(silence included, so the two clocks stay in step). `echo_cancelling` is True only with a
canceller strong enough to listen over the reply (WebRTC's, from the optional `livekit`
package); `barge_in_ready` once it has also settled on the room. A weaker canceller
(SpeexDSP or numpy) still runs, for a cleaner microphone after the reply, but the device
then declares no echo cancellation and the assistant does not listen over its replies.
"""

from __future__ import annotations

from collections import deque
import queue
import threading

import numpy as np

from .audio import FRAME, RATE, PlaybackBuffer, Resampler


def make_canceller(backend="auto", log=print):
    """An EchoCanceller for `backend` ("auto", "webrtc", "speex", "nlms"), or None for "off"."""
    if backend in (None, "off", "none"):
        return None
    from . import echo_cancel

    # One output is sent (_frame), so no second canceller runs for the recognisers.
    try:
        canceller = echo_cancel.EchoCanceller(backend, speech=None)
    except (ImportError, OSError, AttributeError) as error:
        log(f"echo cancellation backend {backend!r} unavailable ({error}); using the best that loads")
        canceller = echo_cancel.EchoCanceller("auto", speech=None)
    if canceller.backend_name != "webrtc":
        log(
            f"echo cancellation: {canceller.backend_name} (weak: no talking over the reply; "
            "pip install livekit for WebRTC's canceller, or use headphones)"
        )
    return canceller


class DeviceFrontEnd:
    """Microphone -> echo canceller -> wake word -> on_audio; play -> buffer -> speaker."""

    def __init__(
        self,
        microphone=None,
        speaker=None,
        wake_word=None,
        echo=None,
        screen=None,
        log=print,
        max_backlog_s=0.5,
        prebuffer_s=0.06,
    ):
        self.microphone, self.speaker, self.wake_word, self.echo, self.screen = (
            microphone,
            speaker,
            wake_word,
            echo,
            screen,
        )
        self.say = log
        self.on_audio = lambda pcm: None
        self.on_trigger = lambda trigger: None
        self.on_drained = lambda play_id: None
        self.on_tap = lambda name, data, state, has_state: None
        self.on_close_screen = lambda: None
        self.on_echo = lambda status: None  # the canceller settled (or not): status()
        self.events = queue.Queue()  # callbacks out, in order, off the audio threads
        self.playback = PlaybackBuffer(drained=self._drained, prebuffer_s=prebuffer_s)
        self.raw = queue.Queue()
        self.max_backlog = max(1, int(max_backlog_s * 50))  # in 20 ms microphone pieces
        self.references = deque()  # (at_sample, samples) played, for the canceller
        self.captured = 0.0  # microphone samples delivered, in 16 kHz samples
        self.skew = 0  # samples dropped before processing (kept out of the reference clock)
        self.dropped_mic = 0
        self.resampler = None
        self.threads = []
        self.closed = threading.Event()
        self.settled = False
        if screen is not None:
            screen.on_press = lambda: self.press("button")
            screen.on_tap = lambda name, data, state, has_state: self._emit(
                self.on_tap, name, data, state, has_state
            )
            screen.on_close = lambda: self._emit(self.on_close_screen)

    # Status.

    @property
    def has_screen(self):
        return self.screen is not None

    @property
    def echo_cancelling(self):
        """A canceller strong enough to listen over the reply is running (WebRTC's)."""
        return self.echo is not None and bool(getattr(self.echo.backend, "barge_in", False))

    @property
    def barge_in_ready(self):
        return self.echo is not None and bool(self.echo.barge_in_ready)

    def echo_status(self):
        echo = self.echo
        if echo is None:
            return {"backend": None, "cancelling": False, "settled": False, "delay_ms": None}
        delay = echo.delay_ms
        return {
            "backend": echo.backend_name,
            "cancelling": self.echo_cancelling,
            "settled": bool(echo.barge_in_ready),
            "delay_ms": None if delay is None else round(delay, 1),
        }

    # Life.

    def start(self):
        self._thread(self._dispatch, "front-events")
        self._thread(self._process, "front-microphone")
        if self.screen is not None:
            self.screen.start()
            self.screen.push({"echo": self.echo_status(), "wake": getattr(self.wake_word, "name", None)})
        if self.speaker is not None:
            self.speaker.start(self._pull)
            self.playback.latency_s = float(getattr(self.speaker, "latency_s", 0.0) or 0.0)
        if self.microphone is not None:
            self.resampler = Resampler(self.microphone.rate, RATE)
            self.microphone.start(self._captured)
        return self

    def close(self):
        self.closed.set()
        for part in (self.microphone, self.speaker, self.screen):
            if part is not None:
                try:
                    part.stop()
                except Exception as error:  # closing must go on with the other parts
                    self.say(f"closing {type(part).__name__}: {error}")
        self.raw.put(None)
        self.events.put(None)
        for thread in self.threads:
            thread.join(timeout=2)

    def _thread(self, target, name):
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        self.threads.append(thread)

    # Into the front end.

    def play(self, play_id, frame):
        self.playback.push(play_id, frame)

    def end_play(self, play_id):
        self.playback.end(play_id)

    def stop_play(self):
        self.playback.stop()

    def show(self, update):
        if self.screen is not None:
            self.screen.push(update)

    def press(self, trigger="button"):
        """A key or the screen's button, pressed once: a turn starts."""
        self._emit(self.on_trigger, trigger)

    # The speaker's side (its audio thread).

    def _pull(self, count):
        samples = self.playback.pull(count)
        if self.echo is not None:
            self.references.append((int(self.captured) - self.skew, samples))
        return samples

    def _drained(self, play_id):
        self._emit(self.on_drained, play_id)

    # The microphone's side.

    def _captured(self, pcm):
        """From the microphone's audio thread: queue it, never block."""
        self.captured += len(pcm) * RATE / self.microphone.rate
        self.raw.put(pcm)

    def feed_microphone(self, pcm, rate=RATE):
        """Microphone audio given directly (no microphone object): for tests and replays."""
        if self.resampler is None:
            self.resampler = Resampler(rate, RATE)
        self.captured += len(pcm) * RATE / rate
        self.raw.put(pcm)

    def _process(self):
        pending = np.zeros(0, dtype=np.int16)
        while True:
            raw = self.raw.get()
            if raw is None:
                return
            backlog = self.raw.qsize()
            if backlog > self.max_backlog:
                # Processing fell behind the microphone: catch up so what is sent stays live.
                for _ in range(backlog):
                    late = self.raw.get_nowait()
                    if late is None:
                        return
                    count = int(round(len(late) * RATE / self.resampler.rate_in))
                    self.skew += count
                    self.dropped_mic += count
            try:
                pending = np.concatenate([pending, self.resampler.process(raw)])
                usable = len(pending) // FRAME * FRAME
                for offset in range(0, usable, FRAME):
                    self._frame(pending[offset : offset + FRAME])
                pending = pending[usable:]
            except Exception as error:  # one bad block must not stop the microphone
                self.say(f"microphone: {type(error).__name__}: {error}")

    def _frame(self, frame):
        echo = self.echo
        if echo is not None:
            while self.references:
                at, samples = self.references.popleft()
                try:
                    echo.reference(samples, at_sample=at)
                except ValueError:
                    pass  # far ahead of a stalled microphone: that bit of reference is lost
            frame = echo.process(frame)
            if bool(echo.barge_in_ready) != self.settled:
                self.settled = not self.settled
                status = self.echo_status()
                self.show({"echo": status})
                self._emit(self.on_echo, status)
        if self.wake_word is not None and self.wake_word.feed(frame):
            # On this thread, so the trigger goes out before the frames that follow it.
            try:
                self.on_trigger("wake_word")
            except Exception as error:
                self.say(f"wake word: {type(error).__name__}: {error}")
        self.on_audio(frame)

    # Callbacks out, in order, on one thread.

    def _emit(self, callback, *args):
        self.events.put((callback, args))

    def _dispatch(self):
        while True:
            item = self.events.get()
            if item is None:
                return
            callback, args = item
            try:
                callback(*args)
            except Exception as error:
                self.say(f"front end: {type(error).__name__}: {error}")
