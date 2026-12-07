"""The CPU models: the speech detector, WeSpeaker verification and the semantic end of turn.

The speech detector is chosen by `Config.vad` (ASSISTANT_SERVER_VAD):

- "ten" (default): TEN VAD, from its runtime folder (`Config.ten_vad`). It hears quiet and
  high voices, a child's included, that Silero misses: on the resume benchmark it reopened
  15 of 17 continuations where Silero reopened 12, with the same refusals.
- "silero": Silero VAD, one of the pinned CPU models (assistant_server.models). It needs nothing
  but onnxruntime, so it is the fallback where TEN VAD's native runtime is not installed.

State is per audio stream for the detector. The other two ONNX graphs are stateless.
No torch thread defaults or process-wide GPU/model placement are changed.
"""

import time
import threading
import numpy as np
from ..config import current
from ..models import require

# The pinned model (assistant_server.models) of each graph.
MODEL_NAMES = {"speaker": "speaker", "end": "end", "vad": "silero-vad"}
FILES = {"speaker": "wespeaker-resnet34.onnx", "end": "smart-turn-3.2-cpu.onnx", "vad": "silero-vad.onnx"}

VADS = ("ten", "silero")


class TurnModels:
    def __init__(self, directory=None, vad=None):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        self.vad = vad or current().vad
        if self.vad not in VADS:
            raise ValueError("Unknown speech detector %r (one of %s)" % (self.vad, ", ".join(VADS)))
        # Silero's graph is loaded only when it is the detector.
        names = ("speaker", "end", "vad") if self.vad == "silero" else ("speaker", "end")
        self.sessions = {}
        directory = directory or current().turn_models
        for name in names:
            path = require(MODEL_NAMES[name], folder=directory) / FILES[name]
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1 if name == "vad" else 2
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.sessions[name] = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        self.extractor = WhisperFeatureExtractor(chunk_length=8)
        self.feature_lock = threading.Lock()

    def vad_stream(self):
        """A new stream of the speech detector (Config.vad, see the module docstring)."""
        if self.vad == "silero":
            return VadStream(self.sessions["vad"])
        return TenVadStream()

    def speaker(self, pcm):
        import torch
        import torchaudio.compliance.kaldi as kaldi

        audio = np.asarray(pcm, dtype=np.int16).reshape(-1)
        if len(audio) < 4000:
            raise ValueError("Speaker evidence must contain at least250ms")
        # Publisher preprocessing: signed16-bit scale, 80-band Kaldi fbank,
        # 25ms Hamming windows,10ms hop, no dither; subtract per-band mean.
        started = time.perf_counter()
        waveform = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0)
        with torch.inference_mode():
            features = kaldi.fbank(
                waveform,
                num_mel_bins=80,
                frame_length=25,
                frame_shift=10,
                dither=0.0,
                sample_frequency=16000,
                window_type="hamming",
                use_energy=False,
            )
            features -= features.mean(dim=0)
        output = self.sessions["speaker"].run(["embs"], {"feats": features.unsqueeze(0).numpy()})[0]
        embedding = np.asarray(output, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if not np.isfinite(embedding).all() or norm < 1e-8:
            raise ValueError("Invalid speaker embedding")
        return embedding / norm, (time.perf_counter() - started) * 1000

    def end(self, pcm):
        started = time.perf_counter()
        audio = np.asarray(pcm, dtype=np.int16).reshape(-1)[-128000:].astype(np.float32) / 32768
        # Match publisher's left-padded eight-second context.
        if len(audio) < 128000:
            audio = np.pad(audio, (128000 - len(audio), 0))
        with self.feature_lock:
            inputs = self.extractor(
                audio,
                sampling_rate=16000,
                return_tensors="np",
                padding="max_length",
                max_length=128000,
                truncation=True,
                do_normalize=True,
            )
        output = self.sessions["end"].run(None, {"input_features": inputs.input_features.astype(np.float32)})
        probability = float(np.asarray(output[0]).reshape(-1)[0])
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid semantic endpoint probability")
        return probability, (time.perf_counter() - started) * 1000


class VadStream:
    def __init__(self, session):
        self.session = session
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)
        self.pending = np.empty(0, dtype=np.float32)
        self.samples = 0

    def feed(self, pcm):
        audio = np.asarray(pcm, dtype=np.int16).reshape(-1).astype(np.float32) / 32768
        self.pending = np.concatenate((self.pending, audio))
        rows = []
        while len(self.pending) >= 512:
            block = self.pending[:512].reshape(1, 512)
            self.pending = self.pending[512:]
            probability, self.state = self.session.run(
                None,
                {
                    "input": np.concatenate((self.context, block), axis=1),
                    "state": self.state,
                    "sr": np.array(16000, dtype=np.int64),
                },
            )
            self.context = block[:, -64:].copy()
            self.samples += 512
            value = float(np.asarray(probability).reshape(-1)[0])
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid CPU VAD probability")
            rows.append((self.samples, value))
        return rows


def load_ten_vad():
    """The TEN VAD class (pip ten-vad), with the LLVM C++ runtime it is built against
    loaded first from a private folder (it is not a system library here)."""
    import ctypes
    import os
    import sys
    from pathlib import Path

    from ..config import current

    base = current().ten_vad
    runtime = base / "root/usr/lib/x86_64-linux-gnu"
    for name in ("libunwind.so.1", "libc++abi.so.1", "libc++.so.1"):
        if (runtime / name).exists():
            ctypes.CDLL(str(runtime / name), mode=ctypes.RTLD_GLOBAL)
    if str(base / "site") not in sys.path:
        sys.path.append(str(base / "site"))
    from ten_vad import TenVad

    return TenVad


class TenVadStream:
    """TEN VAD in VadStream's shape: one (samples, probability) per 512-sample block,
    the higher of its two 256-sample hops, so the resume rule's blocks are unchanged."""

    HOP = 256
    BLOCK = 512

    def __init__(self):
        try:
            self.vad = load_ten_vad()(hop_size=self.HOP, threshold=0.5)
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "TEN VAD, the default speech detector, does not load (%s). Install it and the "
                "system's libc++ (pip install ten-vad; apt install libc++1), or use Silero: "
                "ASSISTANT_SERVER_VAD=silero" % error
            ) from error
        self.pending = np.empty(0, dtype=np.int16)
        self.samples = 0

    def feed(self, pcm):
        audio = np.asarray(pcm, dtype=np.int16).reshape(-1)
        self.pending = np.concatenate((self.pending, audio))
        rows = []
        while len(self.pending) >= self.BLOCK:
            block = self.pending[: self.BLOCK]
            self.pending = self.pending[self.BLOCK :]
            value = max(
                float(self.vad.process(np.ascontiguousarray(block[i : i + self.HOP]))[0])
                for i in range(0, self.BLOCK, self.HOP)
            )
            self.samples += self.BLOCK
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid TEN VAD probability")
            rows.append((self.samples, value))
        return rows
