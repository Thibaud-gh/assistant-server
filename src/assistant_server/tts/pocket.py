"""A voice on the CPU: Pocket TTS, English, with one of its ready-made voices.

    pip install "assistant-server[voice]"
    python -m assistant_server.models download --only voice

The model speaks at 24 kHz; the audio is resampled to 16 kHz as it streams. One sentence
at a time: replies are spoken in order, so the voice holds a lock while it speaks.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import time

import numpy as np

from .. import models

RATE = 16000


def load_model(folder):
    """The Pocket TTS model from the downloaded files in `folder` (no other download)."""
    from pocket_tts import TTSModel
    from pocket_tts.utils.config import CONFIGS_DIR
    import yaml

    settings = yaml.safe_load((Path(CONFIGS_DIR) / "english_2026-10.yaml").read_text())
    settings["weights_path"] = str(folder / "model.safetensors")
    settings.pop("weights_path_without_voice_cloning", None)
    settings["flow_lm"]["lookup_table"]["tokenizer_path"] = str(folder / "tokenizer.json")
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as written:
        yaml.safe_dump(settings, written)
        written.flush()
        return TTSModel.load_model(config=written.name)


class PocketVoice:
    """The TTS protocol (assistant_server.tts) over Pocket TTS on the CPU.

    folder: the downloaded model (default: in the data folder, Config.tts_models); voice:
    the name of a downloaded voice ("alba"); gain: applied before the conversion to int16."""

    voice_label = "Pocket TTS"

    def __init__(self, folder=None, voice="alba", gain=1.0, config=None):
        try:
            import pocket_tts  # noqa: F401
        except ImportError as error:
            raise ImportError(
                'The CPU voice needs Pocket TTS: pip install "assistant-server[voice]"'
            ) from error
        folder = models.require("voice", config, folder=folder)
        self.model = load_model(folder)
        self.state = self.model.get_state_for_audio_prompt(folder / (voice + ".safetensors"))
        self.rate = self.model.sample_rate
        self.gain = gain
        self.lock = threading.Lock()

    def chunks(self, text, cancel, *, on_chunk=None, **options):
        from ..streaming_pcm import StreamingPCM16

        if not text.strip():
            return
        with self.lock:
            convert = StreamingPCM16(self.rate, RATE, gain=self.gain)
            started = time.perf_counter()
            for chunk in self.model.generate_audio_stream(self.state, text, stop=cancel):
                if cancel.is_set():
                    return
                audio = convert.feed(chunk.detach().cpu().numpy().astype(np.float32))
                if on_chunk:
                    on_chunk(
                        {
                            "compute_ms": round((time.perf_counter() - started) * 1000, 1),
                            "audio_ms": round(len(audio) * 1000 / RATE, 1),
                        }
                    )
                if len(audio):
                    yield audio
                started = time.perf_counter()
            tail = convert.finish()
            if len(tail) and not cancel.is_set():
                yield tail
