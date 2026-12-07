import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from assistant_server.speech_levels import Level, SpeechLevels, SpeechGain


class SpeechLevelTests(unittest.TestCase):
    def test_gain_is_constant_across_chunks_preserves_silence_and_reports_levels(self):
        signal = np.array([0, 1000, -1000, 2000, -2000] * 300, dtype=np.int16)
        expected = SpeechGain(Level(6, -1)).apply(signal)
        gain = SpeechGain(Level(6, -1))
        actual = np.concatenate(
            [gain.apply(signal[:17]), gain.apply(signal[17:519]), gain.apply(signal[519:])]
        )
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual[0], 0)
        self.assertEqual(actual[1], 1995)
        stats = gain.stats()
        self.assertEqual(stats["limited_samples"], 0)
        self.assertAlmostEqual(stats["output_rms_dbfs"] - stats["input_rms_dbfs"], 6, places=2)

    def test_loud_input_is_bounded_without_integer_wrap(self):
        gain = SpeechGain(Level(12, -1))
        result = gain.apply(np.array([32767, -32768, 0, 1000], dtype=np.int16))
        self.assertGreater(result[0], 0)
        self.assertLess(result[1], 0)
        self.assertLessEqual(int(np.abs(result.astype(np.int32)).max()), 29204)
        self.assertEqual(gain.stats()["limited_samples"], 2)

    def test_peaks_are_rounded_off_under_the_ceiling_not_clipped(self):
        gain = SpeechGain(Level(12, -1))
        loud = np.array([2000, 4000, 6000, 8000, 12000], dtype=np.int16)
        out = np.abs(gain.apply(loud).astype(np.int32))
        self.assertTrue(np.all(np.diff(out) > 0), "louder input stays louder")
        self.assertLess(out[-1], 29204)
        self.assertEqual(
            int(gain.apply(np.array([1000], dtype=np.int16))[0]), 3981, "below the knee: plain gain"
        )

    def test_without_a_boost_the_voice_passes_untouched_below_the_ceiling(self):
        gain = SpeechGain(Level(0, -1))
        loud = np.array([20000, -25000, 29000], dtype=np.int16)
        np.testing.assert_array_equal(gain.apply(loud), loud)
        self.assertEqual(gain.stats()["limited_samples"], 0)

    def test_invalid_values_are_rejected(self):
        for data in [
            {"gain_db": float("nan"), "peak_dbfs": -1},
            {"gain_db": True, "peak_dbfs": -1},
            {"gain_db": 13, "peak_dbfs": -1},
            {"gain_db": 6, "peak_dbfs": 1},
            {"gain_db": 6, "peak_dbfs": -1, "music": 0},
        ]:
            with self.assertRaises(ValueError):
                Level.parse(data)

    def test_live_reload_takes_effect_between_segments_and_keeps_last_good_on_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "levels.json"
            settings = SpeechLevels(path)
            self.assertEqual(settings.snapshot().gain_db, 0)
            path.write_text(json.dumps({"gain_db": 6, "peak_dbfs": -1}))
            old = settings.snapshot()
            path.write_text(json.dumps({"gain_db": 3, "peak_dbfs": -1}))
            new = settings.snapshot()
            self.assertEqual(old.gain_db, 6)
            self.assertEqual(new.gain_db, 3)
            path.write_text("{partial")
            self.assertEqual(settings.snapshot(), new)
            path.write_text(" " * 4097)
            self.assertEqual(settings.snapshot(), new)
            path.unlink()
            self.assertEqual(settings.snapshot().gain_db, 0)
