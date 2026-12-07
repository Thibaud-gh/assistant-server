"""The computer device's echo canceller (assistant_server.examples.computer.echo_cancel) on synthetic
signals."""

import importlib.util
import unittest

import numpy as np


from assistant_server.examples.computer import echo_cancel as ec

RATE = 16000


def babble(seconds, seed):
    """Speech-like noise: coloured, with a syllable-rate envelope and short pauses."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    spectrum *= 1 / (1 + (freqs / 1500) ** 2) * (freqs > 100)
    coloured = np.fft.irfft(spectrum, n)
    t = np.arange(n) / RATE
    envelope = np.clip(np.sin(2 * np.pi * 3.7 * t + rng.uniform(0, 6)) + 0.3, 0, None)
    signal = coloured * envelope
    return signal / np.sqrt(np.mean(signal**2))


def voiced(seconds, f0, seed):
    """A voice-like signal: harmonics of a wavering pitch, a syllable envelope, some breath."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    pitch = f0 * (1 + 0.08 * np.sin(2 * np.pi * 0.7 * t) + 0.04 * np.sin(2 * np.pi * 5.1 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / RATE
    x = sum(np.sin(k * phase) / k for k in range(1, 30) if k * f0 < 6000)
    envelope = np.clip(np.sin(2 * np.pi * 2.9 * t + rng.uniform(0, 6)) + 0.4, 0, None)
    x = (x + 0.05 * rng.standard_normal(n)) * envelope
    return x / np.sqrt(np.mean(x**2))


def room(delay, seed=1, taps=1200):
    """A direct path at `delay` samples and a decaying reflection tail."""
    rng = np.random.default_rng(seed)
    h = np.zeros(delay + taps)
    h[delay] = 0.6
    h[delay + 40 : delay + taps] = rng.standard_normal(taps - 40) * 0.08 * np.exp(-np.arange(taps - 40) / 250)
    return h


def to16(x):
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)


def run(canceller, ref, mic, frame=320):
    out = np.zeros(len(mic), dtype=np.int16)
    for i in range(0, len(mic) // frame * frame, frame):
        canceller.reference(ref[i : i + frame], at_sample=i)
        out[i : i + frame] = canceller.process(mic[i : i + frame])
    return out


def power_db(x):
    return 10 * np.log10(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-9)


class DelayEstimatorTests(unittest.TestCase):
    def test_finds_the_lag_of_a_delayed_filtered_copy(self):
        ref = babble(2.0, 3) * 3000
        for delay in (320, 1600, 3200):
            mic = np.convolve(ref, room(delay))[: len(ref)]
            estimator = ec.DelayEstimator(max_delay=8000)
            window = mic[8000:24000]
            lag, confidence = estimator.estimate(ref[0:24000], window)
            self.assertLessEqual(abs(lag - delay), 2, delay)
            self.assertGreater(confidence, 16)

    def test_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            ec.DelayEstimator(max_delay=100).estimate(np.zeros(200), np.zeros(150))


class EchoCancellerTests(unittest.TestCase):
    def setUp(self):
        self.ref = to16(babble(10.0, 5) * 4000)
        self.delay = 1600  # 100 ms of device latency
        self.echo = np.convolve(self.ref.astype(np.float64), room(self.delay))[: len(self.ref)]
        self.noise = np.random.default_rng(9).standard_normal(len(self.ref)) * 3

    def test_estimates_the_delay_and_cancels_the_echo(self):
        for backend in ec.available_backends():
            with self.subTest(backend=backend):
                canceller = ec.EchoCanceller(backend)
                mic = to16(self.echo + self.noise)
                out = run(canceller, self.ref, mic)
                self.assertIsNotNone(canceller.delay_ms)
                self.assertLessEqual(abs(canceller.delay_ms - 100), 1.0)
                erle = power_db(mic[4 * RATE :]) - power_db(out[4 * RATE :])
                self.assertGreater(erle, 15, f"{backend}: {erle:.1f} dB")

    def test_near_end_speech_survives_double_talk(self):
        """A lower voice talks over a higher one: what is left is mostly the near end. WebRTC's
        suppressor is built for real speech and holds synthetic voices back more during double
        talk (the room simulation measures it on speech: notes/echo-cancel-2026-12-07.md)."""
        ref = to16(voiced(10.0, 210, 5) * 4000)
        echo = np.convolve(ref.astype(np.float64), room(1600))[: len(ref)]
        near = voiced(3.0, 120, 11) * 1500
        start = 5 * RATE
        track = np.zeros(len(ref))
        track[start : start + len(near)] = near
        mic = to16(echo + track + self.noise[: len(ref)])
        for backend in ec.available_backends():
            with self.subTest(backend=backend):
                out = run(ec.EchoCanceller(backend), ref, mic)
                kept = power_db(out[start : start + len(near)]) - power_db(near)
                self.assertGreater(kept, -10, f"{backend}: near end at {kept:.1f} dB")
                length = len(near) - 640
                best = max(
                    np.corrcoef(out[start + lag : start + lag + length], near[:length])[0, 1]
                    for lag in range(0, 640, 16)  # each backend delays its output by about 10 ms
                )
                self.assertGreater(
                    best, 0.3 if backend == "webrtc" else 0.7, f"{backend}: correlation {best:.2f}"
                )

    def test_without_a_reference_the_microphone_passes(self):
        mic = to16(babble(3.0, 2) * 2000)
        for backend in ec.available_backends():
            with self.subTest(backend=backend):
                canceller = ec.EchoCanceller(backend)
                out = np.concatenate([canceller.process(mic[i : i + 320]) for i in range(0, len(mic), 320)])
                self.assertEqual(len(out), len(mic))
                self.assertLess(abs(power_db(out[RATE:]) - power_db(mic[RATE:])), 3)
                self.assertIsNone(canceller.delay_ms)

    def test_settled_after_hearing_enough_reply(self):
        canceller = ec.EchoCanceller("nlms", settle_s=2.5)
        mic = to16(self.echo + self.noise)
        run(canceller, self.ref[: 2 * RATE], mic[: 2 * RATE])
        self.assertFalse(canceller.settled)  # 0.5 s to find the delay, then 1.5 s heard
        run_from = 2 * RATE
        for i in range(run_from, 7 * RATE, 320):  # babble pauses between syllables
            canceller.reference(self.ref[i : i + 320], at_sample=i)
            canceller.process(mic[i : i + 320])
        self.assertTrue(canceller.settled)
        canceller.reset()
        self.assertFalse(canceller.settled)

    def test_barge_in_only_with_a_strong_backend_once_settled(self):
        mic = to16(self.echo + self.noise)
        for backend in ec.available_backends():
            with self.subTest(backend=backend):
                canceller = ec.EchoCanceller(backend)
                self.assertFalse(canceller.barge_in_ready)
                run(canceller, self.ref, mic)
                self.assertTrue(canceller.settled)
                self.assertEqual(canceller.barge_in_ready, backend == "webrtc")

    def test_the_speech_output(self):
        """A linear canceller's output for the recognisers runs beside WebRTC's; with any
        other main backend the speech output is the cleaned output itself."""
        mic = to16(self.echo + self.noise)
        for backend in ec.available_backends():
            with self.subTest(backend=backend):
                canceller = ec.EchoCanceller(backend)
                cleaned, speech = canceller.process_pair(mic[:3200])
                if backend == "webrtc":
                    self.assertIn(canceller.speech_backend_name, {"speex", "nlms"})
                    self.assertIsNot(cleaned, speech)
                else:
                    self.assertIsNone(canceller.speech_backend_name)
                    self.assertIs(cleaned, speech)
        canceller = ec.EchoCanceller("nlms", speech="nlms")
        for i in range(0, len(mic) // 320 * 320, 320):
            canceller.reference(self.ref[i : i + 320], at_sample=i)
            cleaned, speech = canceller.process_pair(mic[i : i + 320])
        self.assertEqual(len(speech), 320)
        self.assertLessEqual(abs(canceller.delay_ms - 100), 1.0)

    def test_a_known_delay_is_used_without_estimating(self):
        canceller = ec.EchoCanceller("nlms", delay_ms=100, estimate=False)
        mic = to16(self.echo + self.noise)
        out = run(canceller, self.ref, mic)
        self.assertEqual(canceller.delay_ms, 100)
        self.assertEqual(canceller.estimates, [])
        self.assertGreater(power_db(mic[4 * RATE :]) - power_db(out[4 * RATE :]), 15)

    def test_a_delay_change_is_followed(self):
        """The device's buffer grows by 40 ms halfway: the estimate moves after two checks."""
        ref = to16(babble(16.0, 6) * 4000)
        half = 8 * RATE
        first = np.convolve(ref.astype(np.float64), room(1600))[: len(ref)]
        second = np.convolve(ref.astype(np.float64), room(2240))[: len(ref)]
        mic = to16(np.concatenate([first[:half], second[half:]]))
        canceller = ec.EchoCanceller("nlms")
        out = run(canceller, ref, mic)
        self.assertLessEqual(abs(canceller.delay_ms - 140), 1.0)
        self.assertGreater(power_db(mic[-3 * RATE :]) - power_db(out[-3 * RATE :]), 12)

    def test_reference_timing(self):
        canceller = ec.EchoCanceller("nlms")
        canceller.process(np.zeros(3200, dtype=np.int16))
        # No timestamp: starts at the current position, then follows on.
        canceller.reference(np.ones(320, dtype=np.int16) * 1000)
        self.assertEqual(canceller.ref_end, 3200 + 320)
        canceller.reference(np.ones(320, dtype=np.int16) * 1000)
        self.assertEqual(canceller.ref_end, 3200 + 640)
        # Too far ahead of the microphone is a caller error.
        with self.assertRaises(ValueError):
            canceller.reference(np.zeros(320, dtype=np.int16), at_sample=3200 + 10 * RATE)
        # Far in the past: ignored.
        canceller.process(np.zeros(16 * RATE // 320 * 320, dtype=np.int16))
        canceller.reference(np.ones(320, dtype=np.int16), at_sample=0)

    def test_process_takes_multiples_of_ten_ms(self):
        canceller = ec.EchoCanceller("nlms")
        self.assertEqual(len(canceller.process(np.zeros(160, dtype=np.int16))), 160)
        self.assertEqual(len(canceller.process(np.zeros(960, dtype=np.int16))), 960)
        with self.assertRaises(ValueError):
            canceller.process(np.zeros(100, dtype=np.int16))

    def test_the_calibration_chirp_gives_the_delay_before_the_first_reply(self):
        chirp = ec.calibration_chirp()
        self.assertEqual(len(chirp), int(0.4 * RATE))
        self.assertLess(np.abs(chirp).max(), 32767 * 0.11)
        ref = np.concatenate([chirp, np.zeros(RATE, dtype=np.int16)])
        mic = to16(
            np.convolve(ref.astype(np.float64), room(2400))[: len(ref)]
            + 2 * np.random.default_rng(1).standard_normal(len(ref))
        )
        canceller = ec.EchoCanceller("nlms")
        run(canceller, ref, mic)
        self.assertIsNotNone(canceller.delay_ms)
        self.assertLessEqual(abs(canceller.delay_ms - 150), 1.0)

    def test_backends(self):
        names = ec.available_backends()
        self.assertIn("nlms", names)
        self.assertEqual(ec.EchoCanceller().backend_name, names[0])
        with self.assertRaises(KeyError):
            ec.EchoCanceller("no-such-backend")

    @unittest.skipUnless(importlib.util.find_spec("livekit"), "livekit not installed")
    def test_webrtc_is_preferred_when_installed(self):
        self.assertEqual(ec.available_backends()[0], "webrtc")


if __name__ == "__main__":
    unittest.main()
