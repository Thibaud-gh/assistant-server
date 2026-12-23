"""An integration's words in the judges' prompts, and its wake word in what code decides first."""

import unittest
from unittest import mock

from assistant_server import wording
from assistant_server.judges import barge, resume


def prompt(command):
    return command[command.index("--system-prompt") + 1]


class JudgeWordingTests(unittest.TestCase):
    def test_an_integration_s_words_reach_both_prompts(self):
        self.assertEqual(prompt(resume.command()), resume.PROMPT)
        with mock.patch.object(wording, "_PAIRS", []), mock.patch.object(resume, "Judge") as judge:
            wording.reword([("a voice assistant", "a kitchen assistant")])
            self.assertIn("You help a kitchen assistant decide", prompt(resume.command()))
            barge.new_judge(mock.Mock(barge_judge_factory=None, judge_model="opus"))
            self.assertIn("You help a kitchen assistant decide", judge.call_args.kwargs["prompt"])
            self.assertEqual(judge.call_args.kwargs["model"], "opus")
            # A prompt given for a measurement is asked as it is written.
            self.assertEqual(
                prompt(resume.command(prompt="Is a voice assistant meant?")), "Is a voice assistant meant?"
            )

    def test_a_first_hearing_of_the_wake_word_alone_is_the_start_of_a_sentence(self):
        self.assertEqual(resume.rule("Um.", "Um, what time is it?")[0], "continue")
        self.assertIsNone(resume.rule("Computer.", "Computer, thanks.")[0])
        with mock.patch.object(resume, "NAMES", frozenset(("computer",))):
            self.assertEqual(resume.rule("Computer.", "Computer, thanks.")[0], "continue")
        self.assertIsNone(resume.rule("Yes.", "Yes please.")[0])


if __name__ == "__main__":
    unittest.main()
