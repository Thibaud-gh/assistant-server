import unittest

import numpy as np
from scipy.signal import resample_poly

from assistant_server.streaming_pcm import StreamingPCM16


class StreamingPCMTests(unittest.TestCase):
    @staticmethod
    def reference(audio, input_rate=24000, output_rate=16000, gain=0.45):
        import math

        factor = math.gcd(input_rate, output_rate)
        value = resample_poly(audio.astype(np.float64), output_rate // factor, input_rate // factor)
        return np.clip(np.rint(np.clip(value * gain, -1, 1) * 32768), -32768, 32767).astype(np.int16)

    def convert(self, audio, sizes, **kwargs):
        stream = StreamingPCM16(**kwargs)
        pieces = []
        at = 0
        index = 0
        while at < len(audio):
            count = sizes[index % len(sizes)]
            index += 1
            pieces.append(stream.feed(audio[at : at + count]))
            at += count
        pieces.append(stream.finish())
        self.assertEqual(len(stream.finish()), 0)
        return np.concatenate(pieces)

    def test_chunk_boundaries_match_whole_signal_and_preserve_tail(self):
        rng = np.random.default_rng(7)
        # Noise detects phase/boundary artifacts; impulses at the ends detect
        # missing startup/tail samples. Deliberately odd chunk lengths vary phase.
        audio = rng.normal(0, 0.2, 24007).astype(np.float32)
        audio[0] = 0.8
        audio[-1] = -0.8
        expected = self.reference(audio)
        for sizes in [[1], [1920], [17, 1, 31, 4096, 13, 2]]:
            with self.subTest(sizes=sizes):
                actual = self.convert(audio, sizes)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(len(actual), (len(audio) * 2 + 2) // 3)

    def test_tiny_utterances_and_supported_ratios(self):
        for length in [1, 2, 3, 15, 16, 17, 30, 31]:
            for rates in [(24000, 16000), (16000, 24000), (48000, 16000), (16000, 16000)]:
                with self.subTest(length=length, rates=rates):
                    audio = np.linspace(-0.6, 0.6, length, dtype=np.float32)
                    actual = self.convert(audio, [1, 2], input_rate=rates[0], output_rate=rates[1])
                    np.testing.assert_array_equal(actual, self.reference(audio, *rates))

    def test_gain_is_fixed_and_oversized_audio_saturates_without_wrap(self):
        audio = np.r_[np.full(4800, 0.1), np.full(4800, 0.6), np.full(4800, 4.0), np.full(4800, -4.0)].astype(
            np.float32
        )
        actual = self.convert(audio, [1920], gain=0.5)
        np.testing.assert_array_equal(actual, self.reference(audio, gain=0.5))
        self.assertAlmostEqual(float(np.median(actual[100:3000])), 0.05 * 32768, delta=1)
        self.assertAlmostEqual(float(np.median(actual[3300:6300])), 0.3 * 32768, delta=1)
        self.assertEqual(int(actual.max()), 32767)
        self.assertEqual(int(actual.min()), -32768)

    def test_stream_keeps_only_filter_context(self):
        stream = StreamingPCM16()
        count = 0
        for _ in range(1000):
            count += len(stream.feed(np.zeros(37, dtype=np.float32)))
            self.assertLessEqual(len(stream._history), 31)
        count += len(stream.finish())
        self.assertEqual(count, (37000 * 2 + 2) // 3)

    def test_invalid_input_and_finished_stream(self):
        for bad in [
            np.array([np.nan]),
            np.array([np.inf]),
            np.zeros((2, 2)),
            np.array([1j]),
            np.array(["text"]),
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    StreamingPCM16().feed(bad)
        empty = StreamingPCM16()
        self.assertEqual(len(empty.feed(np.zeros(0))), 0)
        self.assertEqual(len(empty.finish()), 0)
        with self.assertRaises(RuntimeError):
            empty.feed(np.zeros(1))
        for kwargs in [{"input_rate": 0}, {"output_rate": True}, {"gain": float("nan")}, {"gain": -1}]:
            with self.assertRaises(ValueError):
                StreamingPCM16(**kwargs)


if __name__ == "__main__":
    unittest.main()
