"""Luna out of usage: Bolt answers alone (or says when to retry), never silence."""

import unittest

from assistant_server.planner.contract import retry_epoch

LIMIT = {
    "message": "You’ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), visit "
    "https://chatgpt.com/settings/usage to purchase more credits or try again at 8:00 PM.",
    "codexErrorInfo": "usageLimitExceeded",
}


class Classification(unittest.TestCase):

    def test_retry_time_is_next_occurrence(self):
        import datetime

        now = datetime.datetime(2026, 11, 15, 19, 30).timestamp()
        self.assertEqual(retry_epoch("8:00 PM", now), datetime.datetime(2026, 11, 15, 20, 0).timestamp())
        self.assertEqual(retry_epoch("7:00 PM", now), datetime.datetime(2026, 11, 16, 19, 0).timestamp())
        self.assertIsNone(retry_epoch("soon", now))


if __name__ == "__main__":
    unittest.main()
