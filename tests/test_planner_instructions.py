"""The default standing rules name only what a default install offers: its web search, the
action catalogue and the services describe the rest."""

import unittest

from assistant_server.planner.contract import INSTRUCTIONS_FILE


class InstructionsTests(unittest.TestCase):
    def test_no_tool_skill_or_channel_a_default_install_lacks(self):
        text = INSTRUCTIONS_FILE.read_text()
        for absent in (
            "clock_now",
            "timers.",
            "timer",
            "cooking",
            "music skill",
            "commentary",
            "final_answer",
        ):
            self.assertNotIn(absent, text)
        self.assertIn("A live web\nsearch tool is available.", text)

    def test_no_word_runs_into_a_number(self):
        self.assertNotRegex(INSTRUCTIONS_FILE.read_text(), r"[a-z][0-9]")


if __name__ == "__main__":
    unittest.main()
