"""How likely the main recogniser found each word of a hearing (asr.local.word_confidence),
told with every hearing at no extra pass (Recognisers._periodic), so the judge of resumes can
be told the recogniser's doubt without waiting for anything."""

import threading
import unittest

import numpy as np

from assistant_server import text_norm
from assistant_server.testing import wait
from assistant_server.asr.local import TokenProbabilities, collapse_loops, loop_kept, word_confidence
from assistant_server.asr.recognisers import AudioTurn, Recognisers

RATE = 16000


class WordConfidenceTests(unittest.TestCase):
    def test_a_word_takes_its_least_likely_token(self):
        pieces = [("Set", 0.9), (" a", 0.8), (" tim", 0.7), ("er", 0.2), (".", 0.99)]
        self.assertEqual(word_confidence("Set a timer.", pieces), [0.9, 0.8, 0.2])

    def test_words_kept_from_the_last_hearing_take_what_was_known_of_them(self):
        # "Set a" was kept from the last update; " timer" was written now.
        pieces = [(" timer", 0.4)]
        self.assertEqual(
            word_confidence("Set a timer", pieces, offset=5, known=[0.9, 0.3, 0.8]), [0.9, 0.3, 0.4]
        )
        self.assertEqual(word_confidence("Set a timer", pieces, offset=5), [None, None, 0.4])

    def test_a_word_cut_by_the_rollback_is_judged_on_what_was_written_now(self):
        pieces = [("er", 0.6), (" now", 0.5)]
        self.assertEqual(
            word_confidence("Set a timer now", pieces, offset=9, known=[0.9, 0.9, 0.1]), [0.9, 0.9, 0.6, 0.5]
        )

    def test_pieces_that_do_not_spell_the_text_tell_nothing(self):
        self.assertIsNone(word_confidence("Set a timer", [("Set", 0.9), (" a", 0.9)]))
        self.assertEqual(word_confidence("", []), [])

    def test_special_tokens_written_as_nothing_count_for_no_word(self):
        self.assertEqual(word_confidence("Hi", [("Hi", 0.7), ("", 0.01)]), [0.7])

    def test_what_collapse_loops_keeps_is_known_by_position(self):
        words = "How is Pepper? Pepper. Pepper. Pepper. Pepper.".split()
        self.assertEqual(loop_kept(words), [0, 1, 2])
        for text in ("No, no, no.", "", "play it again play it again play it again play it again"):
            self.assertEqual(" ".join(text.split()[i] for i in loop_kept(text.split())), collapse_loops(text))


class TokenProbabilityTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        self.torch = torch

    def test_the_probability_of_each_token_written_as_the_model_gave_it(self):
        torch = self.torch
        kept = TokenProbabilities(torch)
        steps = [torch.tensor([[0.0, 0.0, 10.0]]), torch.tensor([[0.0, 0.0, 0.0]])]
        written = [5, 2]  # the prompt's last token, then each step's choice
        for step, scores in enumerate(steps):
            self.assertIs(kept(torch.tensor([written[: step + 1]]), scores), scores, "scores unchanged")
        probabilities = kept.of([2, 0])
        self.assertAlmostEqual(probabilities[0], float(torch.softmax(steps[0][0], -1)[2]), places=5)
        self.assertAlmostEqual(probabilities[1], 1 / 3, places=5)
        self.assertEqual(TokenProbabilities(torch).of([]), [])


class Hearer:
    """A main recogniser that tells its words' probabilities; the wake word written first
    when it hears the wake word's audio in front."""

    def __init__(self, lead=False):
        self.lead, self.known, self.asked = lead, [], []

    def transcribe_prefix(self, audio, previous, index, cancel, known=None):
        self.known.append(known)
        text, each = (
            ("Computer, set a timer.", [0.99, 0.9, 0.2, 0.3])
            if self.lead
            else ("Set a timer.", [0.9, 0.2, 0.3])
        )
        return {"text": text, "total_ms": 1.0, "word_confidence": each}

    def hypotheses(self, audio, text):
        self.asked.append(text)
        return {"asr_confidence": 0.2}


class Plain:
    """A recogniser that tells no probabilities, with the old four-argument update."""

    def transcribe_prefix(self, audio, previous, index, cancel):
        return {"text": "Set a timer.", "total_ms": 1.0}


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        before = text_norm.WAKE_WORDS
        text_norm.set_wake_words(("computer",))
        self.addCleanup(text_norm.set_wake_words, before)

    def hear(self, model, lead=False):
        turn = AudioTurn("t")
        turn.feed(np.zeros(2 * RATE, dtype=np.int16))
        if lead:
            turn.lead_in(np.zeros(RATE // 2, dtype=np.int16))
        turn.finish()
        rows = []
        text = Recognisers._periodic(turn, model, lambda text, **kw: rows.append(kw), "qwen", "qwen")
        return text, turn

    def test_the_final_hearing_tells_how_likely_each_word_was(self):
        text, turn = self.hear(Hearer())
        self.assertEqual(text, "Set a timer.")
        self.assertEqual(turn.final_extra["word_confidence"], [0.9, 0.2, 0.3])
        self.assertEqual(turn.final_extra["asr_confidence"], 0.2)

    def test_the_wake_word_s_probability_goes_with_its_word(self):
        text, turn = self.hear(Hearer(lead=True), lead=True)
        self.assertEqual(text, "Set a timer.")
        self.assertEqual(turn.final_extra["word_confidence"], [0.9, 0.2, 0.3])

    def test_the_teacher_forced_final_probabilities_win(self):
        model = Hearer()
        model.hypotheses = lambda audio, text: {"asr_confidence": 0.2, "word_confidence": [0.8, 0.1, 0.4]}
        text, turn = self.hear(model)
        self.assertEqual(turn.final_extra["word_confidence"], [0.8, 0.1, 0.4])

    def test_each_hearing_carries_its_probabilities_and_the_next_update_gets_them(self):
        model, rows = Hearer(), []
        turn = AudioTurn("t")
        turn.feed(np.zeros(RATE, dtype=np.int16))
        worker = threading.Thread(
            target=Recognisers._periodic,
            args=(turn, model, lambda text, **kw: rows.append(kw), "qwen", "qwen"),
        )
        worker.start()
        self.assertTrue(wait(lambda: rows))
        turn.feed(np.zeros(RATE, dtype=np.int16))
        turn.finish()
        worker.join(5)
        self.assertEqual(rows[0]["word_confidence"], [0.9, 0.2, 0.3])
        self.assertEqual(model.known, [None, [0.9, 0.2, 0.3]])

    def test_a_recogniser_that_tells_none_is_used_as_before(self):
        text, turn = self.hear(Plain())
        self.assertEqual(text, "Set a timer.")
        self.assertNotIn("word_confidence", getattr(turn, "final_extra", {}) or {})


if __name__ == "__main__":
    unittest.main()
