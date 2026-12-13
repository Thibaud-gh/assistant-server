"""Qwen looping on near-silence is collapsed (a one-word name repeated for a whole 60 s
capture), and cut short: it writes at most so many tokens a second of audio."""

import unittest


from pathlib import Path

from assistant_server.asr import local
from assistant_server.asr.local import collapse_loops, token_limit


class LoopTests(unittest.TestCase):
    def test_a_word_or_phrase_said_four_times_or_more_in_a_row_is_kept_once(self):
        self.assertEqual(collapse_loops("Pepper. Pepper. Pepper. Pepper. Pepper. Pepper."), "Pepper.")
        self.assertEqual(collapse_loops("How is Pepper? Pepper. Pepper. Pepper. Pepper."), "How is Pepper?")
        self.assertEqual(
            collapse_loops("play it again play it again play it again play it again"), "play it again"
        )

    def test_ordinary_speech_and_short_repeats_stay_as_said(self):
        for text in (
            "No, no, no.",
            "bye bye",
            "Let's make a new skill with a plant called Pepper.",
            "",
            "Set a timer for ten ten minutes",
        ):
            self.assertEqual(collapse_loops(text), text.strip())


class TokenLimitTests(unittest.TestCase):
    def test_a_loop_on_two_seconds_of_noise_stops_after_96_tokens_not_1024(self):
        self.assertEqual(token_limit(32000), 96)
        self.assertEqual(token_limit(1), 64)
        self.assertEqual(token_limit(16000 * 60), 1024)

    def test_the_densest_hearing_measured_fits_with_room(self):
        # 56 tokens on 2.2 s of fast speech: the most tokens a second among 10,963 hearings.
        self.assertGreaterEqual(token_limit(int(2.22 * 16000)) - 56, 43)

    def test_every_transcription_of_qwen_is_bounded(self):
        source = Path(local.__file__).read_text()
        self.assertEqual(source.count("max_new_tokens=token_limit(len(audio))"), 2)
        self.assertNotIn("max_new_tokens=1024", source)


if __name__ == "__main__":
    unittest.main()
