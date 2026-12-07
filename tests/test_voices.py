"""The CPU voice really speaks (skipped when Pocket TTS or its downloaded model is missing)."""

import threading
import unittest

import numpy as np

from assistant_server import models
from assistant_server.tts import TTS


def available():
    try:
        import pocket_tts  # noqa: F401
    except ImportError:
        return False
    return models.installed("voice")


@unittest.skipUnless(available(), "Pocket TTS or its model is not installed (models download --only voice)")
class PocketVoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from assistant_server.tts.pocket import PocketVoice

        cls.voice = PocketVoice()

    def test_it_speaks_a_sentence_at_16_khz(self):
        self.assertIsInstance(self.voice, TTS)
        stats = []
        audio = np.concatenate(
            list(self.voice.chunks("Hello, this is the voice.", threading.Event(), on_chunk=stats.append))
        )
        self.assertEqual(audio.dtype, np.int16)
        self.assertGreater(len(audio) / 16000, 0.8)
        self.assertGreater(np.sqrt(np.mean(audio.astype(float) ** 2)), 300, "not silence")
        self.assertTrue(stats and all({"compute_ms", "audio_ms"} <= set(row) for row in stats))

    def test_a_cancelled_reply_stops(self):
        cancel = threading.Event()
        chunks = self.voice.chunks(
            "This sentence is long enough to be cut off after its first piece.", cancel
        )
        next(chunks)
        cancel.set()
        self.assertEqual(list(chunks), [])


if __name__ == "__main__":
    unittest.main()
