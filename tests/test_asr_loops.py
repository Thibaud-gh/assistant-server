"""Qwen looping on near-silence is collapsed (a one-word name repeated for a whole 60 s
capture)."""

import unittest


from assistant_server.asr_runtime import collapse_loops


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


if __name__ == "__main__":
    unittest.main()
