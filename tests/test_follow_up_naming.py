"""A follow-up is named from its own voice.

A capture that inherits the earlier request's speech and name (a follow-up or a barge-in)
used to be named over the last 8 s of the conversation's speech, mostly the earlier
request's, so a follow-up said by someone else took the earlier speaker's name.
"""

import unittest

import numpy as np


from assistant_server.endpoint import SpeechEndpoint
from assistant_server.endpoint.device import ScoreStream
from placed_speech import heard as handed_on, place

RATE = 16000
A = {"id": "a", "name": "Ann", "vector": np.array([1.0, 0.0], dtype=np.float32)}
B = {"id": "b", "name": "Bea", "vector": np.array([0.0, 1.0], dtype=np.float32)}


class Vad:
    def feed(self, pcm):
        return []


class Models:
    """Positive audio is Ann's voice, negative audio Bea's (over the whole piece)."""

    def vad_stream(self):
        return Vad()

    def end(self, pcm):
        return 0.9, 1.0

    def speaker(self, pcm):
        vector = A["vector"] if float(np.mean(pcm)) > 0 else B["vector"]
        return vector.copy(), 1.0


def voice(person, seconds):
    level = 1000 if person is A else -1000
    return [np.full(512, level, dtype=np.int16) for _ in range(int(seconds * RATE / 512))]


class FollowUpNamingTests(unittest.TestCase):
    def endpoint(self, own, heard=None, who=None, recent=None):
        endpoint = SpeechEndpoint(
            Models(),
            lambda kind, data: None,
            people=[A, B],
            heard=handed_on(heard),
            who=who,
            recent=recent,
            detector=ScoreStream(),
        )
        self.addCleanup(endpoint.close)
        endpoint.naming.request_voice = endpoint.naming.own_voice = place(endpoint, own)
        endpoint.naming.name()
        return endpoint.speaker()

    def test_someone_else_s_follow_up_is_named_from_its_own_voice(self):
        self.assertEqual(self.endpoint(voice(B, 1.0), heard=voice(A, 3.0), who=A)["id"], "b")

    def test_a_short_follow_up_keeps_the_earlier_name_only_when_its_voice_matches(self):
        self.assertEqual(self.endpoint(voice(A, 0.5), heard=voice(A, 3.0), who=A)["id"], "a")
        self.assertIsNone(self.endpoint(voice(B, 0.5), heard=voice(A, 3.0), who=A))

    def test_too_little_voice_to_check_leaves_a_follow_up_unnamed(self):
        self.assertIsNone(self.endpoint(voice(A, 0.2), heard=voice(A, 3.0), who=A))

    def test_an_inherited_capture_without_a_name_may_carry_the_recent_speaker(self):
        self.assertEqual(self.endpoint(voice(A, 0.5), heard=voice(A, 3.0), recent=A)["id"], "a")

    def test_a_first_request_is_named_from_its_own_speech(self):
        self.assertEqual(self.endpoint(voice(B, 1.0))["id"], "b")
        self.assertEqual(self.endpoint(voice(B, 0.6))["id"], "b")
        # Too short by itself, and no one spoke before: unknown.
        self.assertIsNone(self.endpoint(voice(B, 0.45)))

    def test_a_short_follow_up_is_named_from_its_own_voice_before_any_carry(self):
        self.assertEqual(self.endpoint(voice(B, 0.6), heard=voice(A, 3.0), who=A)["id"], "b")
        self.assertEqual(self.endpoint(voice(B, 0.6), recent=A)["id"], "b")


if __name__ == "__main__":
    unittest.main()
