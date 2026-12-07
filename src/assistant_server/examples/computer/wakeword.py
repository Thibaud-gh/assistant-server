"""Ways to start a turn on the computer device: a wake word, or a key pressed once.

A wake word detector is anything with `feed(pcm) -> bool` (16 kHz mono int16, any length;
True when it heard its word) and a `name`. After the trigger the device only streams: it
never decides when the request is over, the assistant does.

`OpenWakeWord` uses openWakeWord (Apache-2.0 code, pip install openwakeword). Its
pretrained models are not part of this package and have their own licence (the project
publishes them under CC BY-NC-SA 4.0, non-commercial): they are downloaded from the
project's releases on first use. Any of its pretrained names works ("hey_jarvis",
"hey_mycroft", "hey_rhasspy", ...), or the path of a model you trained.

`KeyPresses` reads the terminal: Enter starts a turn.
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np

RATE = 16000


class WakeWordUnavailable(RuntimeError):
    """The wake word detector cannot run here (package or model missing)."""


class OpenWakeWord:
    """An openWakeWord model on 80 ms blocks. Fires when its score reaches `threshold`, then
    waits `refractory_s` (the same word is not heard twice)."""

    BLOCK = 1280  # 80 ms: what openWakeWord's models take

    def __init__(self, model="hey_jarvis", threshold=0.5, refractory_s=2.0, download=True):
        try:
            import openwakeword
            from openwakeword.model import Model
        except ImportError as error:
            raise WakeWordUnavailable(
                f"the wake word needs openWakeWord ({error}): pip install openwakeword onnxruntime"
            ) from None
        path = str(model)
        named = not path.endswith((".onnx", ".tflite"))
        if named and download:
            try:
                from openwakeword.utils import download_models

                download_models(model_names=[path])
            except Exception as error:  # no network on first run, or a release moved
                raise WakeWordUnavailable(
                    f"could not download the openWakeWord model {path!r}: {error}"
                ) from None
        try:
            self.model = Model(wakeword_models=[path], inference_framework="onnx")
        except Exception as error:
            known = ", ".join(sorted(getattr(openwakeword, "MODELS", {}))) or "see openWakeWord's README"
            raise WakeWordUnavailable(
                f"openWakeWord could not load {path!r} ({type(error).__name__}: {error}); "
                f"pretrained names: {known}"
            ) from None
        self.key = next(iter(self.model.models))
        self.name = self.key.replace("_", " ")
        self.threshold = float(threshold)
        self.refractory_s = refractory_s
        self.quiet_until = 0.0
        self.pending = np.zeros(0, dtype=np.int16)
        self.last_score = 0.0

    def feed(self, pcm):
        self.pending = np.concatenate([self.pending, np.asarray(pcm, dtype=np.int16).reshape(-1)])
        heard = False
        while len(self.pending) >= self.BLOCK:
            block, self.pending = self.pending[: self.BLOCK], self.pending[self.BLOCK :]
            score = float(self.model.predict(block).get(self.key, 0.0))
            self.last_score = score
            if score >= self.threshold and time.monotonic() >= self.quiet_until:
                self.quiet_until = time.monotonic() + self.refractory_s
                self.model.reset()
                heard = True
        return heard


class KeyPresses:
    """Enter in the terminal starts a turn (`press()` is called); "q" then Enter quits."""

    def __init__(self, press, quit=None, stream=None):
        self.press, self.quit = press, quit
        self.stream = stream or sys.stdin
        self.thread = threading.Thread(target=self._run, name="key-presses", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        for line in self.stream:
            if line.strip().lower() in {"q", "quit", "exit"}:
                if self.quit:
                    self.quit()
                return
            self.press()
        if self.quit:  # end of input (Ctrl-D)
            self.quit()


def load(name, threshold=0.5, log=print):
    """The wake word detector for `name` ("none" or "" for none), or None with a message when
    it cannot run here (the key and the screen's button still start turns)."""
    if not name or str(name).lower() == "none":
        return None
    try:
        return OpenWakeWord(name, threshold=threshold)
    except WakeWordUnavailable as error:
        log(f"wake word off: {error}. Press Enter (or the screen's Talk button) to talk.")
        return None
