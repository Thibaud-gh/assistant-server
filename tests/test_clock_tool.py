from datetime import datetime, timezone
import unittest

from assistant_server.rules.clock import read_clock, direct_plan


class ClockTests(unittest.TestCase):

    def test_timezone_rules_include_day_rollover_and_dst(self):
        at = datetime(2026, 10, 29, 23, 45, tzinfo=timezone.utc)
        tokyo = read_clock("Asia/Tokyo", now=at)
        self.assertEqual(tokyo["date"], "2026-10-30")
        self.assertEqual(tokyo["time"], "08:45:00")
        before = read_clock("Europe/London", now=datetime(2026, 3, 29, 0, 59, tzinfo=timezone.utc))
        after = read_clock("Europe/London", now=datetime(2026, 3, 29, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(before["time"], "00:59:00")
        self.assertEqual(after["time"], "02:01:00")
        self.assertEqual(after["utc_offset_seconds"], 3600)

    def test_a_zone_that_is_none_is_refused_and_reads_no_file(self):
        for zone in ("../../etc/passwd", "/etc/localtime", "Not/AZone", 42):
            with self.assertRaises(ValueError):
                read_clock(zone)

    def test_direct_requests_are_whole_utterance_only(self):
        for text in [
            "What time is it?",
            "What is the time?",
            "What time is it in Tokyo?",
            "What's today's date?",
            "What day of the week is it?",
        ]:
            self.assertIsNotNone(direct_plan(text), text)
        for text in [
            "What time is it and set a timer for five minutes?",
            "Do not tell me the time",
            "What time is it in Tokyo and Paris?",
        ]:
            self.assertIsNone(direct_plan(text), text)
