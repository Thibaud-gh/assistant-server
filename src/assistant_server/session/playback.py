"""`Playback`: a turn's speech on its way to the device's speaker, frame by frame at real time.

The turn that speaks calls `play` on its own thread and stays in it until its speech has been
sent, or was cut. Every frame is checked against the turn's ownership of the speaker and
against a pause (pause.ReplyPause) under the engine's lock, in the same hold in which it is
sent, so no frame follows a cut or the device's pause request.
"""

from __future__ import annotations

import threading
import time
import uuid

import numpy as np

from ..speech_levels import SpeechGain
from .adapter import FRAME, Speech


class Playback:
    """The replies of one session's turns (`engine`: its TurnEngine)."""

    # Without echo cancellation, how long after the last reply frame was handed to the
    # device the reply may still be heard (the device's output buffer and the room). A
    # device with a longer output buffer sets more. A smart speaker measured its playback ending
    # 0.3 to 0.6 s after the last frame (endpoint.PLAYBACK_TAIL).
    output_latency_s = 0.6

    def __init__(self, engine):
        self.engine = engine
        # The turn whose speech is being sent now (no pause may begin once it is None), and
        # since when. Written under the engine's lock.
        self.speaking = None
        self.speaking_since = None
        # Without echo cancellation: the microphone reaches no detector before this moment
        # (monotonic seconds; the last frame sent plus output_latency_s).
        self.audible_until = 0.0
        self.frames_sent = 0  # since the session began
        self.interim = {}  # interim speech the device has not played yet: {speech id: event}

    def audible(self):
        """Whether the reply may be in the microphone now: being sent, or within
        output_latency_s of its last frame."""
        return self.speaking is not None or time.monotonic() < self.audible_until

    def play(self, chunks, owner, cancel, follow_up=False, intermediate=False, listen_ms=None):
        """Pace the audio of turn `owner`'s speech to the device in 20 ms frames, at real time;
        returns once it has all been sent, or was cut (`cancel`, the turn superseded).
        `intermediate`: interim speech, returned from once the device has played it;
        `follow_up`, `listen_ms`: what the device does after it (DeviceAdapter.end_reply)."""
        engine, adapter = self.engine, self.engine.adapter
        settings = getattr(engine.config, "speech_levels", None)
        level = SpeechGain(settings.snapshot()) if settings else None
        speech = Speech(owner, str(uuid.uuid4()), interim=bool(intermediate))
        adapter.open_reply(speech)
        sequence = 0
        started = None
        next_frame = None
        ended = False
        waiter = threading.Event() if intermediate else None
        if waiter is not None:
            with engine.lock:
                self.interim[speech.speech_id] = waiter
        # The recording of the turn whose reply this is, if it keeps the reply (see "Recordings").
        recording = engine.recording
        if recording is not None and recording.owner != owner:
            recording = None
        keep = getattr(recording, "reply_write", None)
        kept = False

        def frames():
            pending = np.empty(0, dtype=np.int16)
            for chunk in chunks:
                pending = np.concatenate((pending, np.asarray(chunk, dtype=np.int16).reshape(-1)))
                count = len(pending) // FRAME * FRAME
                for offset in range(0, count, FRAME):
                    yield pending[offset : offset + FRAME]
                pending = pending[count:].copy()
            if len(pending):
                yield np.pad(pending, (0, FRAME - len(pending)))

        try:
            for frame in frames():
                if cancel.is_set() or engine.closed.is_set():
                    return
                if level is not None:
                    frame = level.apply(frame)
                if started is None:
                    if not engine.tell(owner, "audio", adapter.begin_reply, speech):
                        return
                    started = time.monotonic()
                    with engine.lock:
                        self.speaking, self.speaking_since = owner, started
                    if engine.pause.ready():
                        # Off this thread: the first frame does not wait for a process to start.
                        threading.Thread(target=engine.pause.warm_up, args=(owner,), daemon=True).start()
                    engine.reply_playing(owner, True)
                    next_frame = started
                if cancel.wait(max(0, next_frame - time.monotonic())):
                    return
                # A delayed send/chunk must not trigger a burst to catch up.
                next_frame = max(next_frame, time.monotonic()) + 0.02
                encoded = adapter.encode_reply_frame(speech, sequence, frame)
                held = False
                while (sent := self._send(speech, encoded)) is None:
                    # The reply is paused for a barge-in: the rest waits.
                    if keep and kept and not held:
                        recording.reply_mark(speech, "held")
                    held = True
                    if not engine.pause.wait(owner, cancel):
                        return
                    next_frame = time.monotonic() + 0.02
                if not sent:
                    return
                if keep:
                    if held and kept:
                        recording.reply_mark(speech, "released")
                    kept = keep(speech, frame) or kept
                # This frame is heard until about one output latency after it was sent.
                self.audible_until = time.monotonic() + 0.02 + self.output_latency_s
                sequence += 1
                self.frames_sent += 1
            if started is not None and not cancel.is_set():
                cancel.wait(max(0, next_frame - time.monotonic()))
            if started is not None and not cancel.is_set() and not self._sent(owner, cancel):
                return
            if started is not None and not cancel.is_set():
                engine.tell(
                    owner,
                    "audio",
                    adapter.end_reply,
                    speech,
                    follow_up=bool(follow_up) and not intermediate,
                    listen_ms=listen_ms,
                )
                ended = True
                if waiter is not None:
                    deadline = time.monotonic() + 5
                    while not waiter.wait(0.05):
                        if cancel.is_set() or engine.closed.is_set():
                            break
                        if time.monotonic() > deadline:
                            raise TimeoutError("Interim playback did not drain")
        finally:
            with engine.lock:
                if self.speaking == owner:
                    self.speaking = None
            engine.pause.cool(owner)
            if engine.pause.held(owner):
                # The reply ended while paused (cancelled): there is nothing to resume.
                engine.pause.end("reply_ended")
            if started is not None:
                engine.reply_playing(owner, False)
            if level is not None and level.samples:
                engine.log("tts.playback.levels", session=owner, speech_id=speech.speech_id, **level.stats())
            if callable(getattr(chunks, "close", None)):
                chunks.close()
            if started is not None and not ended and not engine.closed.is_set():
                # Failed/cancelled synthesis must not leave the device awaiting
                # more audio or open a follow-up microphone on a partial reply.
                try:
                    engine.tell(owner, "audio", adapter.end_reply, speech, follow_up=False)
                except OSError:
                    pass
            if kept:
                recording.reply_mark(speech, "end" if ended else "cut")
            adapter.release_reply(speech)
            if waiter is not None:
                with engine.lock:
                    self.interim.pop(speech.speech_id, None)

    def drained(self, owner, speech_id):
        """The device has played the interim speech `speech_id` of turn `owner`."""
        engine = self.engine
        with engine.lock:
            waiter = self.interim.get(speech_id) if owner == engine.reply_owner else None
            if waiter:
                waiter.set()

    def _send(self, speech, encoded):
        """One frame of the reply; None while it is paused (checked under the same
        lock as the pause, so no frame follows the device's pause request)."""
        engine, owner = self.engine, speech.turn_id
        with engine.lock:
            if engine.pause.held(owner):
                return None
            return engine.tell(owner, "audio", engine.adapter.send_reply_frame, speech, encoded)

    def _sent(self, owner, cancel):
        """The reply's audio has all been sent: no pause may begin from now on. Waits while
        it is paused; False when the reply ends meanwhile."""
        engine = self.engine
        while True:
            if not engine.pause.wait(owner, cancel):
                return False
            with engine.lock:
                if not engine.pause.held(owner):
                    if self.speaking == owner:
                        self.speaking = None
                    return True
