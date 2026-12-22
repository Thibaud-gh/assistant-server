"""The duration-aware speaker score, and naming from the first seconds of speech.

A speaker score depends on how much speech it was made from, so every decision compares
an adjusted score (voice_profile.adjusted) with one threshold for every length. The tests
read the module's constants, so a refit of them keeps the tests true.
"""

import math
import unittest

import numpy as np

from assistant_server import voice_profile as vp
from assistant_server.endpoint import SpeechEndpoint
from assistant_server.endpoint.device import ScoreStream
from placed_speech import place

RATE = vp.RATE
REFERENCE = int(vp.SCORE_REFERENCE_S * RATE)


def raw_floor(threshold, samples):
    """The raw score that adjusts to exactly `threshold` for this much speech."""
    return threshold - vp.adjusted(0.0, samples)


def toward(cosine):
    """A unit vector with this cosine against (1, 0)."""
    return np.array([cosine, math.sqrt(1 - cosine * cosine)], dtype=np.float32)


ANN = {"id": "a", "name": "Ann", "vector": np.array([1.0, 0.0], dtype=np.float32)}
BEA = {"id": "b", "name": "Bea", "vector": np.array([0.0, 1.0], dtype=np.float32)}


class AdjustedScoreTests(unittest.TestCase):
    def test_nothing_changes_at_the_reference_length(self):
        self.assertAlmostEqual(vp.adjusted(0.5, REFERENCE), 0.5)

    def test_shorter_speech_gains_and_longer_speech_loses(self):
        short, long = int(0.8 * RATE), int(2.5 * RATE)
        self.assertAlmostEqual(
            vp.adjusted(0.5, short), 0.5 - vp.SCORE_SLOPE * math.log(0.8 / vp.SCORE_REFERENCE_S)
        )
        self.assertGreater(vp.adjusted(0.5, short), 0.5)
        self.assertLess(vp.adjusted(0.5, long), 0.5)

    def test_the_length_is_clipped_at_both_ends(self):
        shortest, longest = int(vp.SCORE_SHORTEST_S * RATE), int(vp.SCORE_LONGEST_S * RATE)
        self.assertAlmostEqual(vp.adjusted(0.5, shortest // 2), vp.adjusted(0.5, shortest))
        self.assertAlmostEqual(vp.adjusted(0.5, longest * 3), vp.adjusted(0.5, longest))

    def test_no_score_stays_none(self):
        self.assertIsNone(vp.adjusted(None, RATE))
        self.assertIsNone(vp.adjusted_pair(None, RATE, RATE))

    def test_the_shorter_side_of_a_pair_decides(self):
        short, long = int(0.5 * RATE), int(3 * RATE)
        expected = 0.4 - vp.PAIR_SLOPE * math.log(0.5 / vp.SCORE_REFERENCE_S)
        self.assertAlmostEqual(vp.adjusted_pair(0.4, short, long), expected)
        self.assertAlmostEqual(vp.adjusted_pair(0.4, long, short), expected)
        self.assertAlmostEqual(vp.adjusted_pair(0.4, REFERENCE, long), 0.4)


class OneThresholdTests(unittest.TestCase):
    def named(self, raw, samples):
        return vp.identify(toward(raw), [ANN], samples)[0]

    def test_a_request_is_named_when_its_adjusted_score_reaches_the_floor(self):
        for seconds in (0.8, 1.5, 3.0):
            samples = int(seconds * RATE)
            raw = raw_floor(vp.IDENTIFY_FLOOR, samples)
            self.assertEqual(self.named(raw + 0.002, samples)["id"], "a", seconds)
            self.assertIsNone(self.named(raw - 0.002, samples), seconds)

    def test_the_same_raw_score_names_a_short_request_but_not_a_long_one(self):
        raw = vp.IDENTIFY_FLOOR
        self.assertIsNotNone(self.named(raw, int(0.8 * RATE)))
        self.assertIsNone(self.named(raw, int(3 * RATE)))

    def test_two_close_profiles_leave_the_speaker_unknown(self):
        # 1.0 against Ann, 0.99 against a near twin: far less apart than IDENTIFY_MARGIN.
        twin = {"id": "t", "name": "Twin", "vector": toward(0.99)}
        self.assertIsNone(vp.identify(np.array([1.0, 0.0]), [ANN, twin], 2 * RATE)[0])

    def test_too_little_speech_is_never_named(self):
        self.assertIsNone(self.named(0.99, vp.MINIMUM_TURN - 1))
        self.assertIsNone(vp.identify(toward(0.99), [ANN], vp.NAMING_TURN - 1, shortest=vp.NAMING_TURN)[0])

    def test_a_request_as_it_is_heard_is_named_from_half_a_second_on_the_same_floor(self):
        samples = vp.NAMING_TURN
        raw = raw_floor(vp.IDENTIFY_FLOOR, samples)
        self.assertEqual(vp.identify(toward(raw + 0.002), [ANN], samples, shortest=samples)[0]["id"], "a")
        self.assertIsNone(vp.identify(toward(raw - 0.002), [ANN], samples, shortest=samples)[0])

    def test_identify_returns_the_raw_scores(self):
        _, best, second = vp.identify(toward(0.8), [ANN, BEA], RATE)
        self.assertAlmostEqual(best, 0.8, places=5)
        self.assertAlmostEqual(second, 0.6, places=5)

    def test_carry_and_windows_use_the_adjusted_score_too(self):
        samples = vp.CARRY_TURN
        raw = raw_floor(vp.CARRY_FLOOR, samples)
        self.assertEqual(vp.carry(toward(raw + 0.002), [ANN], ANN, samples)[0]["id"], "a")
        self.assertIsNone(vp.carry(toward(raw - 0.002), [ANN], ANN, samples)[0])
        raw = raw_floor(vp.WINDOW_FLOOR, vp.WINDOW)
        self.assertEqual(vp.window_names([toward(raw + 0.002), toward(raw - 0.002)], [ANN]), ["a", None])


class Vad:
    def feed(self, pcm):
        return []


class Models:
    """Positive audio is Ann's voice, negative audio Bea's (by the mean of the piece)."""

    def __init__(self):
        self.embedded = []

    def vad_stream(self):
        return Vad()

    def end(self, pcm):
        return 0.9, 1.0

    def speaker(self, pcm):
        self.embedded.append(len(pcm))
        vector = ANN["vector"] if float(np.mean(pcm)) > 0 else BEA["vector"]
        return vector.copy(), 1.0


def voice(person, seconds):
    level = 1000 if person is ANN else -1000
    return [np.full(512, level, dtype=np.int16) for _ in range(int(seconds * RATE / 512))]


class FirstSecondsTests(unittest.TestCase):
    def endpoint(self):
        models = Models()
        endpoint = SpeechEndpoint(models, lambda kind, data: None, people=[ANN, BEA], detector=ScoreStream())
        self.addCleanup(endpoint.close)
        return endpoint, models

    def speak(self, endpoint, pieces):
        placed = place(endpoint, pieces)
        endpoint.naming.request_voice += placed
        endpoint.naming.own_voice += placed
        endpoint.naming.name()

    def test_a_request_is_named_from_its_first_seconds_of_speech(self):
        endpoint, models = self.endpoint()
        # Ann for the first seconds, then more of Bea than of Ann.
        self.speak(endpoint, voice(ANN, vp.SCORE_LONGEST_S) + voice(BEA, 2 * vp.SCORE_LONGEST_S))
        self.assertEqual(endpoint.speaker()["id"], "a")
        self.assertEqual(models.embedded, [vp.NAMING_SAMPLES])

    def test_once_the_first_seconds_are_used_nothing_is_embedded_again(self):
        endpoint, models = self.endpoint()
        self.speak(endpoint, voice(ANN, 1.0))
        self.speak(endpoint, voice(ANN, vp.SCORE_LONGEST_S))
        self.speak(endpoint, voice(ANN, 1.0))
        self.assertEqual(len(models.embedded), 2)
        self.assertEqual(models.embedded[-1], vp.NAMING_SAMPLES)

    def test_a_short_request_is_named_from_its_own_voice_before_any_carry(self):
        endpoint, models = self.endpoint()
        self.speak(endpoint, voice(BEA, 0.6))
        self.assertEqual(endpoint.speaker()["id"], "b")
        endpoint, models = self.endpoint()
        endpoint.naming.recent = ANN
        self.speak(endpoint, voice(BEA, 0.6))
        self.assertEqual(endpoint.speaker()["id"], "b")
        # Under half a second only carry can name it.
        endpoint, models = self.endpoint()
        endpoint.naming.recent = ANN
        self.speak(endpoint, voice(ANN, 0.45))
        self.assertEqual(endpoint.speaker()["id"], "a")
        endpoint, models = self.endpoint()
        self.speak(endpoint, voice(ANN, 0.45))
        self.assertIsNone(endpoint.speaker())
        self.assertEqual(models.embedded, [])

    def test_the_same_speech_is_not_embedded_twice(self):
        endpoint, models = self.endpoint()
        self.speak(endpoint, voice(ANN, 1.0))
        endpoint.naming.name()
        self.assertEqual(len(models.embedded), 1)


class ResumeVoiceCheckTests(unittest.TestCase):
    def test_the_resume_check_adjusts_its_scores_and_keeps_the_raw_ones(self):
        samples = 3 * RATE
        endpoint = SpeechEndpoint(
            Models(),
            lambda kind, data: None,
            people=[ANN],
            # The first words sound like nobody enrolled: every profile counts.
            reference=toward(0.0),
            reference_samples=samples,
            who=None,
            detector=ScoreStream(),
        )
        self.addCleanup(endpoint.close)
        candidate = vp.Speech.whole(np.concatenate(voice(ANN, 0.5)))
        match = endpoint.naming.compare(candidate)
        # The candidate is Ann's voice: raw 0 against the reference, 1 against Ann.
        self.assertAlmostEqual(match.in_turn, vp.adjusted_pair(0.0, samples, len(candidate)), places=5)
        self.assertAlmostEqual(match.profile, vp.adjusted(1.0, len(candidate)), places=5)
        self.assertAlmostEqual(match.similarity, match.profile)
        self.assertAlmostEqual(match.raw_similarity, 1.0, places=5)
        self.assertEqual(match.raw_people["a"], 1.0)
        self.assertAlmostEqual(match.people["a"], vp.adjusted(1.0, len(candidate)), places=4)


if __name__ == "__main__":
    unittest.main()
