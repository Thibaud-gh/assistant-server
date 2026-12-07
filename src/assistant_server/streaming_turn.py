"""A streaming end-of-turn model on CPU: one score every 20 ms from the audio alone.

strangelab/streaming-turn-detection-onnx, an ONNX export of p99lab's turn-1-mini (Apache-2.0;
its NOTICE asks that redistributed copies keep the notice, and the names "p99lab" and
"turn-1-mini" may not endorse derived products). Two FP32 graphs, 21.5 MB, read 160 ms
steps of 16 kHz audio and return eight 20 ms frames of end-of-turn, interruption and
voice-activity scores. Used mono, without a playback signal (the model card's mono
readout). It runs continuously: about 0.4 s of one CPU core per second of audio.

Not bundled: `download()` fetches the pinned files into the data folder
(Config.streaming_turn), and the loader checks their sizes and SHA-256.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .config import current

REVISION = "8c4e53f0c70da7d9127b2180e3ac30bde5e9b7c5"
REPOSITORY = "strangelab/streaming-turn-detection-onnx"
ASSETS = {
    "encode.onnx": (21244293, "00af7d95990c88f343c2bc2144cc75faf867e27e50e898636e85671538a73df6"),
    "decide.onnx": (298981, "cbe6bfd3edd7cc009f425767ee0d74036043fe32de795a5252928eaa6d682ee6"),
    "frontend.npz": (2189, "9064ebf4552e0ba20bb6d0ea709217e9c3f1c4a232e3da8492b301512a05010b"),
    "config.json": (634, "533c3e86fcfd87491675c64f91acac0ab7ac3e856256d833ae41e985db9c5586"),
}
LICENSE = "Apache-2.0"


def verify(directory):
    """The pinned files' paths, after checking their sizes and hashes."""
    directory = Path(directory)
    for name, (size, digest) in ASSETS.items():
        data = (directory / name).read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Streaming turn model file mismatch: " + name)
    return directory


def download(directory=None):
    """Fetch the pinned files from their publisher (huggingface_hub)."""
    from huggingface_hub import hf_hub_download

    directory = Path(directory or current().streaming_turn)
    directory.mkdir(parents=True, exist_ok=True)
    for name in list(ASSETS) + ["LICENSE", "NOTICE"]:
        hf_hub_download(REPOSITORY, name, revision=REVISION, local_dir=directory)
    return verify(directory)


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
