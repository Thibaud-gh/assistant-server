"""A device that plays a WAV file as its microphone: whole turns from recorded audio.

`FileDevice` is the reference device (LocalDevice) with a file for a microphone and a
list for a speaker. It streams 16 kHz mono int16 audio to its DeviceSession in 20 ms
pieces, in real time or faster, starts a turn at a given sample (as a wake word or a
button would), and keeps what the assistant would have played. It declares no echo
cancellation and no device score, like most devices: the session alone decides when the
request is done.

    device = FileDevice("request.wav", start_sample=0)
    session = DeviceSession(device, log, assistant=assistant, asr=recogniser)
    device.attach(session)
    device.play(speed=4)          # four times real time; 0: as fast as the session keeps up
    device.idle()
    device.played                 # the assistant's audio, int16 frames

`ScriptedRecogniser` stands in for the speech recognisers when the words are known: it
publishes given hypotheses ({"model", "text", "audio_samples", "final"}) once the audio
it has been fed reaches their position, as a streaming recogniser would.
"""

from __future__ import annotations

import threading
import time
import wave

import numpy as np

from ..session.device import FRAME, RATE, Capabilities, Trigger
from .local import LocalDevice


def read_wav(path):
    """16 kHz mono int16 audio from a WAV file (other formats raise)."""
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("FileDevice needs 16 kHz mono 16-bit audio: " + str(path))
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.int16)


class _Collector:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(np.asarray(frame, dtype=np.int16).reshape(-1).copy())


class FileDevice(LocalDevice):
    capabilities = Capabilities(
        interim_speech=True, early_commit=True, session_endpointing=True, continuous_capture=True
    )

    def __init__(self, audio, start_sample=0, trigger=Trigger.BUTTON, tail_s=0.0, log=print):
        """`audio`: a WAV path or int16 samples. `start_sample`: where the turn starts.
        `tail_s`: silence streamed after the file ends (the room going quiet)."""
        super().__init__(output=_Collector(), log=log)
        pcm = read_wav(audio) if not isinstance(audio, np.ndarray) else np.asarray(audio, dtype=np.int16)
        self.audio = np.concatenate([pcm.reshape(-1), np.zeros(int(tail_s * RATE), dtype=np.int16)])
        self.start_sample = int(start_sample)
        self.trigger = trigger
        self.position = 0  # samples streamed so far
        self.ticks = []  # callables given the position after each piece

    @property
    def played(self):
        return list(self.output.frames)

    def play(self, speed=1.0, until=None):
        """Stream the file (to sample `until`, default its end). `speed`: 1 real time, 2 twice
        as fast, 0 as fast as the device's queue empties (the session keeps up)."""
        end = len(self.audio) if until is None else min(len(self.audio), int(until))
        began = time.monotonic()
        while self.position < end and not self.closed.is_set():
            if self.position <= self.start_sample < self.position + FRAME:
                # The trigger lands on a frame boundary: the turn's audio starts here.
                self.press(self.trigger)
            piece = self.audio[self.position : self.position + FRAME]
            self.microphone(piece)
            self.position += len(piece)
            for tick in self.ticks:
                tick(self.position)
            if speed:
                wait = began + self.position / RATE / speed - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            else:
                self.idle()
        return self.position


class ScriptedRecogniser:
    """The recognisers' interface (begin -> a streaming turn) with known hypotheses."""

    def __init__(self, hypotheses, primary="qwen"):
        """`hypotheses`: for each turn in order, [{"model", "text", "audio_samples", "final"}],
        sorted by audio_samples; a final one is published at finish()."""
        self.script = [list(h) for h in hypotheses]
        self.primary = primary
        self.models = sorted({h["model"] for turn in self.script for h in turn} | {primary})
        self.turns = {}

    def begin(self, owner, publish, complete):
        turn = _ScriptedTurn(
            owner, publish, complete, self.script.pop(0) if self.script else [], self.primary
        )
        self.turns[owner] = turn
        return turn

    def cancel(self, owner):
        turn = self.turns.get(owner)
        if turn is not None:
            turn.cancelled = True


class _ScriptedTurn:
    def __init__(self, owner, publish, complete, hypotheses, primary):
        self.owner, self.publish, self.complete, self.primary = owner, publish, complete, primary
        self.partials = [h for h in hypotheses if not h.get("final")]
        self.finals = [h for h in hypotheses if h.get("final")]
        self.count = 0
        self.condition = threading.Condition()
        self.cancelled = False
        self.finished = None
        self.snapshots = []
        self.latest = {}

    def _send(self, hypothesis, **extra):
        if self.cancelled:
            return
        data = {"error": False, "final": False, **hypothesis, **extra}
        self.latest[data["model"]] = data
        self.publish(data)

    def feed(self, frame):
        with self.condition:
            self.count += len(frame)
            due = [h for h in self.partials if h["audio_samples"] <= self.count]
            self.partials = [h for h in self.partials if h["audio_samples"] > self.count]
        for hypothesis in due:
            self._send(hypothesis)

    def request_snapshot(self, revision, target, force=False, limit=None):
        """The primary recogniser's words up to `target`: its last partial before it."""
        self.snapshots.append((revision, target))
        heard = self.latest.get(self.primary) or {"model": self.primary, "text": ""}
        data = dict(heard, audio_samples=target, endpoint_revision=revision, final=False)
        threading.Thread(target=self._send, args=(data,), daemon=True).start()

    def finish(self, limit=None):
        self.finished = limit if limit is not None else self.count

        def final():
            for hypothesis in self.finals or [
                dict(self.latest.get(self.primary) or {"model": self.primary, "text": ""})
            ]:
                self._send(dict(hypothesis, final=True, audio_samples=self.finished))
            self.complete(self.owner)

        threading.Thread(target=final, daemon=True).start()
