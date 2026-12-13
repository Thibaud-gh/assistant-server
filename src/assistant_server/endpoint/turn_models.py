"""The CPU models: the speech detector (TEN VAD), WeSpeaker verification and the semantic
end of turn.

TEN VAD comes from the ten-vad package (`TenVadStream`). It hears quiet and high voices, a
child's included. It needs the LLVM C++ runtime (libc++), a system library on Linux:
`apt install libc++1` on Debian and Ubuntu.

State is per audio stream for the detector. The other two ONNX graphs are stateless.
No torch thread defaults or process-wide GPU/model placement are changed.
"""

import time
import threading
import numpy as np
from ..config import current
from ..models import require
from ..voice_profile import model_tag

# The pinned model (assistant_server.models) of each graph.
MODEL_NAMES = {"speaker": "speaker", "end": "end"}
FILES = {"speaker": "wespeaker-resnet34.onnx", "end": "smart-turn-3.2-cpu.onnx"}


class TurnModels:
    """`directory`: the pinned models' folder (default: the data folder's). The speaker model
    is the replacement config.speaker_model names when it is set (`tag`: voice_profile.model_tag)."""

    def __init__(self, directory=None):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        self.sessions = {}
        directory = directory or current().turn_models
        replacement = current().speaker_model
        self.tag = model_tag()
        for name in MODEL_NAMES:
            if name == "speaker" and replacement is not None:
                if not replacement.is_file():
                    raise FileNotFoundError("The speaker model %s is not a file" % replacement)
                path = replacement
            else:
                path = require(MODEL_NAMES[name], folder=directory) / FILES[name]
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.sessions[name] = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        speaker = self.sessions["speaker"]
        if [i.name for i in speaker.get_inputs()] != ["feats"] or "embs" not in [
            o.name for o in speaker.get_outputs()
        ]:
            raise ValueError("The speaker model must take `feats` and give `embs`, as the pinned one does")
        self.extractor = WhisperFeatureExtractor(chunk_length=8)
        self.feature_lock = threading.Lock()

    def vad_stream(self):
        """A new stream of the speech detector (TenVadStream)."""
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


def load_ten_vad():
    """The TEN VAD class (pip ten-vad). Where the LLVM C++ runtime cannot be installed as a
    system library (no root), `Config.ten_vad` (ASSISTANT_SERVER_TEN_VAD_DIR) may name a
    folder holding it as extracted from its packages (root/usr/lib/x86_64-linux-gnu), and
    the ten-vad package itself (site/): both are loaded from there first. Without that
    folder this is the plain `from ten_vad import TenVad`."""
    import ctypes
    import sys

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
    """TEN VAD as a stream: one (samples, probability) per 512-sample block (32 ms), the
    higher of its two 256-sample hops."""

    HOP = 256
    BLOCK = 512

    def __init__(self):
        try:
            self.vad = load_ten_vad()(hop_size=self.HOP, threshold=0.5)
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "TEN VAD, the speech detector, does not load (%s). It needs the LLVM C++ "
                "runtime: apt install libc++1 on Debian or Ubuntu" % error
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
