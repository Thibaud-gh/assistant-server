"""Server-side end of speech and resume evidence (assistant_server.endpoint.free) on synthetic audio."""

import unittest

import numpy as np


from assistant_server.endpoint.free import (
    LEARNED,
    LEARNED_MODEL,
    AcousticOnset,
    LearnedEnd,
    OnsetTracker,
    ResumeEvidence,
    SpeechEnd,
    SpeechEndSettings,
    level_db,
    merge,
)

RATE = 16000


def tone(seconds, amplitude=8000, frequency=220):
    t = np.arange(int(seconds * RATE)) / RATE
    return (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.int16)


def quiet(seconds, amplitude=20, seed=1):
    return (np.random.default_rng(seed).normal(0, amplitude, int(seconds * RATE))).astype(np.int16)


class EnergyVad:
    """A stand-in voice detector: a 512-sample block is speech when it is loud."""

    def __init__(self):
        self.pending = np.zeros(0, dtype=np.int16)
        self.samples = 0

    def feed(self, pcm):
        self.pending = np.concatenate([self.pending, pcm])
        rows = []
        while len(self.pending) >= 512:
            block, self.pending = self.pending[:512], self.pending[512:]
            self.samples += 512
            rows.append((self.samples, 0.95 if level_db(block) > -40 else 0.02))
        return rows


class FakeModels:
    def __init__(self, completion=0.9):
        self.completion = completion
        self.calls = 0

    def vad_stream(self):
        return EnergyVad()

    def end(self, pcm):
        self.calls += 1
        value = self.completion(pcm) if callable(self.completion) else self.completion
        return value, 1.0


def run(detector, audio, step=320):
    found = []
    for offset in range(0, len(audio), step):
        proposal = detector.feed(audio[offset : offset + step])
        if proposal is not None:
            found.append(proposal)
    return found


class FakeTurn:
    """A stand-in streaming end-of-turn model: one score per 20 ms frame."""

    def __init__(self, score):
        self.score, self.pending, self.samples = score, 0, 0

    def push(self, pcm):
        self.pending += len(pcm)
        out = []
        while self.pending >= 320:
            self.pending -= 320
            self.samples += 320
            out.append((self.samples, self.score))
        return out


class VoiceModels(FakeModels):
    """FakeModels with a voice check: every sound has the same voice."""

    def __init__(self):
        super().__init__(0.0)
        self.speaker_calls = 0

    def speaker(self, pcm):
        self.speaker_calls += 1
        return np.array([1.0, 0.0], dtype=np.float32), 1.0


# A hand-made model: finished when the silence is long or the turn score is high.
TOY = LearnedEnd(
    names=("silence", "eot_peak"), mean=(0.0, 0.0), scale=(1.0, 1.0), weights=(10.0, 8.0), bias=-6.0,
    threshold=0.58, min_silence=0.0,
)  # fmt: skip


class SpeechEndTests(unittest.TestCase):
    def test_nothing_is_proposed_before_any_speech(self):
        self.assertEqual(run(SpeechEnd(VoiceModels(), turn=FakeTurn(0.99)), quiet(3.0)), [])

    def test_the_device_score_counts_only_with_a_weight(self):
        audio = np.concatenate([tone(1.0), quiet(2.0)])
        plain = SpeechEnd(VoiceModels(), turn=FakeTurn(0.0), settings=SpeechEndSettings(learned=TOY))
        plain.device(1.0)
        weighted = SpeechEnd(
            VoiceModels(), turn=FakeTurn(0.0), settings=SpeechEndSettings(learned=TOY), device_weight=0.8
        )
        weighted.device(1.0)
        self.assertLess(run(weighted, audio)[0].silence, run(plain, audio)[0].silence)

    def test_merge(self):
        self.assertEqual(merge(0.2, None, 0.5), 0.2)
        self.assertEqual(merge(0.2, 0.9, 0.0), 0.2)
        self.assertAlmostEqual(merge(0.2, 1.0, 0.5), 0.6)
        self.assertEqual(merge(None, 0.7, 0.3), 0.7)


class LearnedEndTests(unittest.TestCase):
    def settings(self, model=TOY):
        return SpeechEndSettings(learned=model)

    def test_a_finished_sounding_request_ends_soon(self):
        audio = np.concatenate([tone(1.0), quiet(2.0)])
        found = run(SpeechEnd(VoiceModels(), turn=FakeTurn(0.9), settings=self.settings()), audio)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].reason, "learned_end")
        self.assertAlmostEqual(found[0].samples / RATE, 1.0, delta=0.04)
        self.assertLess(found[0].silence, 0.2)
        self.assertGreaterEqual(found[0].completion, TOY.threshold)

    def test_an_unfinished_sounding_request_waits_for_the_model(self):
        audio = np.concatenate([tone(1.0), quiet(2.5)])
        found = run(SpeechEnd(VoiceModels(), turn=FakeTurn(0.0), settings=self.settings()), audio)
        # 10 * silence - 6 crosses logit(0.58) at about 0.63 s of silence.
        self.assertAlmostEqual(found[0].silence, 0.63, delta=0.05)

    def test_the_minimum_silence_comes_first(self):
        model = LearnedEnd(TOY.names, TOY.mean, TOY.scale, TOY.weights, TOY.bias, min_silence=0.3)
        audio = np.concatenate([tone(1.0), quiet(2.0)])
        found = run(SpeechEnd(VoiceModels(), turn=FakeTurn(0.9), settings=self.settings(model)), audio)
        self.assertAlmostEqual(found[0].silence, 0.3, delta=0.04)

    def test_the_cap_ends_any_silence(self):
        never = LearnedEnd(names=("silence",), mean=(0.0,), scale=(1.0,), weights=(0.0,), bias=-10.0)
        audio = np.concatenate([tone(1.0), quiet(3.0)])
        found = run(SpeechEnd(VoiceModels(), turn=FakeTurn(0.0), settings=self.settings(never)), audio)
        self.assertAlmostEqual(found[0].silence, never.cap, delta=0.04)

    def test_speech_after_a_proposal_allows_a_second_one(self):
        audio = np.concatenate([tone(0.8), quiet(1.0), tone(0.8), quiet(1.0)])
        found = run(SpeechEnd(VoiceModels(), turn=FakeTurn(0.9), settings=self.settings()), audio)
        self.assertEqual(len(found), 2)

    def test_the_voice_check_runs_only_on_speech_every_160_ms(self):
        models = VoiceModels()
        run(
            SpeechEnd(models, turn=FakeTurn(0.9), settings=self.settings()),
            np.concatenate([tone(2.0), quiet(2.0)]),
        )
        # Two references (0.4 s and 1 s of speech) and one check per 5 blocks of speech after 0.4 s.
        self.assertGreater(models.speaker_calls, 5)
        self.assertLess(models.speaker_calls, 16)

    def test_it_needs_the_streaming_model(self):
        with self.assertRaises(ValueError):
            SpeechEnd(VoiceModels(), settings=self.settings())
        with self.assertRaises(ValueError):
            SpeechEnd(VoiceModels())

    def test_it_is_the_default(self):
        self.assertIs(SpeechEnd(VoiceModels(), turn=FakeTurn(0.5)).settings, LEARNED)

    def test_the_shipped_model_is_complete(self):
        model = LEARNED_MODEL
        self.assertEqual(len(model.names), len(model.weights))
        self.assertEqual(len(model.names), len(model.mean))
        self.assertEqual(len(model.names), len(model.scale))
        self.assertIs(LEARNED.learned, model)


class ResumeTests(unittest.TestCase):
    def tracked(self, after):
        """The onset measured on `after`, heard once a 1 s request and a pause have ended."""
        tracker = OnsetTracker()
        request = np.concatenate([quiet(0.5), tone(1.0), quiet(0.6)])
        for samples, probability in EnergyVad().feed(request):
            tracker.block(probability, request[samples - 512 : samples])
        tracker.ended(len(request))
        for samples, probability in EnergyVad().feed(after):
            tracker.block(probability, after[samples - 512 : samples])
        return tracker.onset()

    def test_a_loud_sustained_continuation_is_an_onset(self):
        onset = self.tracked(tone(0.5))
        evidence = ResumeEvidence()
        self.assertGreaterEqual(onset.run_blocks, 6)
        self.assertEqual(evidence.onset_part(onset), 1.0)
        self.assertGreater(evidence.loudness_part(onset), 0.9)

    def test_distant_speech_is_not_an_onset(self):
        onset = self.tracked(tone(0.5, amplitude=300))
        self.assertEqual(ResumeEvidence().onset_part(onset), 0.0)

    def test_a_click_is_not_an_onset(self):
        onset = self.tracked(np.concatenate([tone(0.07), quiet(0.4)]))
        self.assertEqual(ResumeEvidence().onset_part(onset), 0.0)

    def test_the_acoustic_score_is_the_weighted_onset_and_loudness(self):
        evidence = ResumeEvidence()
        strong = AcousticOnset(10, -20.0, -20.0, -70.0)
        self.assertEqual(evidence.acoustic(strong), 1.0)
        weak = AcousticOnset(2, -60.0, -20.0, -70.0)
        self.assertEqual(evidence.acoustic(weak), 0.0)
        self.assertEqual(evidence.acoustic([weak, strong]), 1.0, "the best of the recent onsets")


if __name__ == "__main__":
    unittest.main()
