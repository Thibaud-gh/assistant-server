"""A streaming end-of-turn model on CPU: one score every 20 ms from the audio alone.

strangelab/streaming-turn-detection-onnx, an ONNX export of p99lab's turn-1-mini (Apache-2.0;
its NOTICE asks that redistributed copies keep the notice, and the names "p99lab" and
"turn-1-mini" may not endorse derived products). Two FP32 graphs, 21.5 MB, read 160 ms
steps of 16 kHz audio and return eight 20 ms frames of end-of-turn, interruption and
voice-activity scores. Used mono, without a playback signal (the model card's mono
readout). It runs continuously: about 0.4 s of one CPU core per second of audio.

Not bundled: `python -m assistant_server.models download` fetches the pinned files into the
data folder (Config.streaming_turn), and the loader checks their sizes and SHA-256.
"""

import copy
import json

import numpy as np

from ..config import current


def verify(directory):
    """The model's folder, after checking its pinned files (assistant_server.models)."""
    from ..models import require

    return require("streaming-turn", folder=directory)


class StreamingTurn:
    """push(int16 pcm) -> [(samples at the frame's end, end-of-turn score)] every 20 ms."""

    def __init__(self, directory=None, threads=1):
        import onnxruntime as ort

        directory = verify(directory or current().streaming_turn)
        self.config = json.loads((directory / "config.json").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.encode = ort.InferenceSession(str(directory / "encode.onnx"), options, providers=providers)
        self.decide = ort.InferenceSession(str(directory / "decide.onnx"), options, providers=providers)
        with np.load(directory / "frontend.npz", allow_pickle=False) as frontend:
            self.window = frontend["window"]
            self.filters = frontend["filterbank"]
        self.step = self.config["step_samples"]
        self.history = self.config["history_samples"]
        self.hop = 160
        self.nfft = len(self.window)
        self.frames = self.config["output_frames"]
        self.rest_width = 2 * len(self.config["rest_lags"]) + 1
        self.state_names = [item.name for item in self.encode.get_inputs()[1:]]
        self.readout = np.asarray(self.config["default_mono_readout"], dtype=np.float32)
        self.reset()

    def fork(self):
        """A new stream on the same loaded graphs, with its own fresh state (one per capture;
        onnxruntime sessions may run from several threads at once)."""
        stream = copy.copy(self)
        stream.reset()
        return stream

    def reset(self):
        shapes = self.config["state_shapes"]
        self.state = {name: np.zeros(shapes[name], dtype=np.float32) for name in self.state_names}
        self.state["key_positions"].fill(-1e9)
        self.pending = np.zeros(0, dtype=np.float32)
        self.tail = np.zeros(self.history, dtype=np.float32)
        self.samples = 0

    def _mel(self, samples):
        from scipy.fft import rfft
        from scipy.signal import resample_poly

        window = np.concatenate([self.tail, samples])
        window = resample_poly(resample_poly(window, 1, 2), 2, 1)[: len(window)]
        recent = window[-(self.nfft - self.hop + self.step) :]
        frames = np.lib.stride_tricks.sliding_window_view(recent, self.nfft)[:: self.hop]
        energy = np.maximum((np.abs(rfft(frames * self.window, axis=-1)) ** 2) @ self.filters.T, 1e-10)
        return np.ascontiguousarray(((np.log(energy) + 10.0) / 5.0).T[None], dtype=np.float32)

    def push(self, pcm):
        audio = np.asarray(pcm, dtype=np.int16).reshape(-1).astype(np.float32) / 32768.0
        self.pending = np.concatenate([self.pending, audio])
        rest = np.zeros((self.frames, self.rest_width), dtype=np.float32)
        out = []
        while len(self.pending) >= self.step:
            segment, self.pending = self.pending[: self.step], self.pending[self.step :]
            mel = self._mel(segment)
            self.tail = segment[-self.history :].copy()
            hidden, _, *cache = self.encode.run(None, {"mel": mel, **self.state})
            self.state = dict(zip(self.state_names, cache))
            end, _ = self.decide.run(
                None, {"hidden": hidden, "readout": self.readout, "rest_eot": rest, "rest_int": rest}
            )
            end = np.asarray(end, dtype=np.float32).reshape(-1)
            for index in range(self.frames):
                at = self.samples + (index + 1) * (self.step // self.frames)
                out.append((at, float(end[index])))
            self.samples += self.step
        return out
