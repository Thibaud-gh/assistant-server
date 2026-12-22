import unittest
from unittest.mock import patch

from assistant_server.tool_timing import ToolTiming
from assistant_server.rules.clock import fast_answer


class ToolTimingTests(unittest.TestCase):
    def test_overlapping_tool_ids_have_independent_durations_and_no_phantom_rows(self):
        events = []
        t = ToolTiming(lambda name, **kw: events.append((name, kw)))
        with patch("assistant_server.tool_timing.time.perf_counter", side_effect=[1, 1.2, 1.5, 2]):
            t.begin("a", "Spotify search")
            t.begin("b", "Current time")
            t.end("a")
            t.end("b", failed=True)
        t.end("unknown")
        self.assertEqual(len(events), 4)
        ended = [row for _, row in events if "duration_ms" in row]
        self.assertEqual([row["duration_ms"] for row in ended], [500, 800])
        self.assertEqual(ended[1]["state"], "error")

    def test_fast_clock_emits_one_measured_tool_but_chat_emits_none(self):
        events = []
        callback = lambda name, **kw: events.append((name, kw))
        self.assertIsNone(fast_answer("Tell me a joke", progress=callback))
        self.assertFalse(events)
        plan, metrics = fast_answer("What time is it?", progress=callback)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], "planner.tool")
        self.assertEqual(events[0][1]["state"], "complete")
        self.assertGreaterEqual(events[0][1]["duration_ms"], 0)
