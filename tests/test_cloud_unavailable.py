"""A planner that cannot run: the quoted reset time of a usage limit, and a sign-in that ran out."""

import unittest

from assistant_server.planner.contract import retry_epoch


class Classification(unittest.TestCase):

    def test_retry_time_is_next_occurrence(self):
        import datetime

        now = datetime.datetime(2026, 11, 15, 19, 30).timestamp()
        self.assertEqual(retry_epoch("8:00 PM", now), datetime.datetime(2026, 11, 15, 20, 0).timestamp())
        self.assertEqual(retry_epoch("7:00 PM", now), datetime.datetime(2026, 11, 16, 19, 0).timestamp())
        self.assertIsNone(retry_epoch("soon", now))

    def test_expired_sign_in_reads_as_signed_out(self):
        from assistant_server.planner.claude_cli import LIMIT_TEXT, SIGNED_OUT

        expired = (
            "Failed to authenticate: this login reached its time limit and cannot be renewed. "
            "Run `claude auth login` to sign in again"
        )
        for message in (expired, "Not logged in · Please run /login", "Invalid API key"):
            self.assertTrue(SIGNED_OUT.search(message), message)
        for message in ("You've hit your usage limit, resets 8pm", "The plan was not valid JSON"):
            self.assertFalse(SIGNED_OUT.search(message), message)
        self.assertTrue(LIMIT_TEXT.search("You've hit your usage limit, resets 8pm"))


if __name__ == "__main__":
    unittest.main()
