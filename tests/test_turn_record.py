"""What a turn reports (turn.record.TurnRecord), on its own with a stand-in turn."""

import threading
import time
from types import SimpleNamespace
import unittest

from assistant_server.turn.record import TurnRecord


class Session:
    def __init__(self, fail=False):
        self.events, self.screens, self.fail = [], [], fail

    def event(self, name, data, owner=None, scope=None):
        if self.fail:
            raise OSError("gone")
        self.events.append((name, data))
        return True

    def skill_update(self, screen, owner=None):
        self.screens.append((screen, owner))


class Assistant:
    def __init__(self):
        self.logged, self.emitted, self.hooks = [], [], []
        self.history, self.history_lock, self.memory = [], threading.Lock(), None
        self.covered = False
        self.custom_skills = SimpleNamespace(working_screen=lambda on: {"working": on})

    def log(self, name, **fields):
        self.logged.append((name, fields))

    def emit(self, name, **fields):
        self.emitted.append((name, fields))

    def planner_hook(self, name, **fields):
        self.hooks.append(name)

    def screen_covered(self):
        return self.covered

    def history_actions(self, actions):
        return [a["action"] for a in actions]


def turn(assistant=None, session=None, root=None, sink=None):
    t = SimpleNamespace(
        assistant=assistant or Assistant(),
        session=session or Session(),
        owner="turn-1",
        lock=threading.RLock(),
        cancelled=threading.Event(),
        started=time.perf_counter(),
        recording=None,
        signal_sink=sink,
        root=root,
        route="fast",
        listen_ms=0,
        memory_changes=[],
        request_text="",
        planned_speech="",
        action_records=[],
    )
    t.record = TurnRecord(t)
    return t


class SignalTests(unittest.TestCase):
    def test_a_line_goes_to_the_device_and_the_log(self):
        t = turn()
        self.assertTrue(t.record.signal("nlu", "Fast intent check", state="active"))
        self.assertTrue(t.record.signal("reply", "x" * 900, duration_ms=12.345))
        (name, first), (_, second) = t.session.events
        self.assertEqual(
            (name, first["stage"], first["state"], first["sequence"]), ("assistant.event", "nlu", "active", 0)
        )
        self.assertEqual((second["sequence"], len(second["label"]), second["duration_ms"]), (1, 800, 12.35))
        self.assertEqual(
            [f["stage"] for n, f in t.assistant.logged if n == "assistant.stage"], ["nlu", "reply"]
        )

    def test_labels_other_than_the_reply_are_cut_shorter(self):
        t = turn()
        t.record.signal("planner", "y" * 300)
        self.assertEqual(len(t.session.events[0][1]["label"]), 160)

    def test_nothing_is_sent_once_cancelled(self):
        t = turn()
        t.cancelled.set()
        self.assertFalse(t.record.signal("nlu", "x"))
        self.assertEqual((t.session.events, t.assistant.logged), ([], []))

    def test_a_device_gone_cancels_the_turn(self):
        t = turn(session=Session(fail=True))
        self.assertFalse(t.record.signal("nlu", "x"))
        self.assertTrue(t.cancelled.is_set())

    def test_an_attempt_reports_through_its_sink(self):
        seen = []
        t = turn(sink=lambda stage, label, **kw: seen.append((stage, label, kw["state"])) or "sent")
        self.assertEqual(t.record.signal("planner", "Thinking", state="active"), "sent")
        self.assertEqual(seen, [("planner", "Thinking", "active")])
        self.assertEqual((t.session.events, t.record.sequence), ([], 0))


class MarkTests(unittest.TestCase):
    def test_a_mark_is_a_timeline_line_and_an_event(self):
        t = turn()
        t.record.mark("plan.ready", route="fast", observed={"speech": "Hi."})
        (row,) = t.record.timeline
        self.assertEqual((row["event"], row["route"]), ("plan.ready", "fast"))
        self.assertNotIn("speech", row, "the words are for observers only")
        name, fields = t.assistant.emitted[0]
        self.assertEqual((name, fields["speech"], fields["turn_id"]), ("plan.ready", "Hi.", "turn-1"))

    def test_public_names_and_chosen_names(self):
        t = turn()
        t.record.mark("commit", early=False)
        t.record.mark("cancelled", name="turn.cancelled")
        self.assertEqual([n for n, _ in t.assistant.emitted], ["turn.committed", "turn.cancelled"])

    def test_an_attempt_writes_into_its_root_turns_timeline(self):
        root = turn()
        attempt = turn(assistant=root.assistant, session=root.session, root=root)
        attempt.record.mark("attempt", number=1)
        self.assertEqual([r["event"] for r in root.record.timeline], ["attempt"])
        self.assertEqual(attempt.record.timeline, [])


class SignTests(unittest.TestCase):
    def test_put_up_once_and_taken_away_once(self):
        t = turn()
        for on in (True, True, False, False):
            t.record.working_sign(on)
        self.assertEqual(t.session.screens, [({"working": True}, None), ({"working": False}, None)])
        self.assertEqual([r["event"] for r in t.record.timeline], ["sign.on", "sign.off"])

    def test_not_put_up_after_the_turn_was_cancelled(self):
        t = turn()
        t.cancelled.set()
        t.record.working_sign(True)
        self.assertEqual(t.session.screens, [])

    def test_not_sent_over_another_screen(self):
        t = turn()
        t.assistant.covered = True
        t.record.working_sign(True)
        self.assertEqual((t.session.screens, t.record.sign_shown), ([], False))

    def test_the_sign_belongs_to_the_whole_turn(self):
        root = turn()
        first = turn(assistant=root.assistant, session=root.session, root=root)
        second = turn(assistant=root.assistant, session=root.session, root=root)
        first.record.working_sign(True)
        second.record.working_sign(True)
        self.assertEqual(len(root.session.screens), 1, "a restarted attempt leaves it up")
        self.assertTrue(root.record.sign_shown)


class TurnOverTests(unittest.TestCase):
    def test_the_timeline_is_written_once_and_the_planner_goes_idle(self):
        t = turn()
        t.record.mark("done")
        t.record.turn_over()
        t.record.turn_over()
        timelines = [f for n, f in t.assistant.logged if n == "assistant.timeline"]
        self.assertEqual([[e["event"] for e in f["events"]] for f in timelines], [["done"]])
        self.assertEqual(t.assistant.hooks, ["idle"])
        ended = [f for n, f in t.assistant.emitted if n == "turn.ended"]
        self.assertEqual((len(ended), ended[0]["route"], ended[0]["listen_ms"]), (1, "fast", None))

    def test_the_answering_attempt_gives_its_route(self):
        root = turn()
        root.route = None
        attempt = turn(assistant=root.assistant, session=root.session, root=root)
        attempt.route = "planner"
        attempt.record.turn_over()
        ended = [f for n, f in root.assistant.emitted if n == "turn.ended"]
        self.assertEqual(ended[0]["route"], "planner")


class HistoryTests(unittest.TestCase):
    def plan(self, **extra):
        return {"speech": "Timer set.", "actions": [{"action": "timers.create"}], **extra}

    def test_an_answer_is_remembered_once(self):
        t = turn()
        t.speaker_name = "Ann"
        t.memory_changes = [{"change": "saved", "kind": "memory", "key": "k"}]
        entry, kept = t.record.remember("Set a timer.", self.plan(voice="cheerful"), failed=False)
        self.assertTrue(kept)
        self.assertEqual(
            {k: entry[k] for k in ("request", "reply", "actions", "action_status", "route", "voice", "speaker")},
            {"request": "Set a timer.", "reply": "Timer set.", "actions": ["timers.create"],
             "action_status": "acknowledged", "route": "fast", "voice": "cheerful", "speaker": "Ann"},
        )  # fmt: skip
        self.assertEqual(entry["memory_changes"], t.memory_changes)
        self.assertEqual(t.assistant.history, [entry])
        _, again = t.record.remember("Set a timer.", self.plan(), failed=True)
        self.assertFalse(again)
        self.assertEqual(len(t.assistant.history), 1)

    def test_a_failed_answer_says_so(self):
        entry, _ = turn().record.remember("Set a timer.", self.plan(), failed=True)
        self.assertEqual(entry["action_status"], "failed_or_unknown")
        self.assertNotIn("voice", entry)

    def test_a_cut_reply_is_remembered_as_perhaps_partly_heard(self):
        t = turn()
        t.request_text, t.planned_speech = "Tell me a story.", "Once upon a time"
        t.record.remember_interrupted()
        (entry,) = t.assistant.history
        self.assertEqual(
            (entry["reply"], entry["action_status"]), ("Once upon a time", "check_current_state")
        )
        self.assertIn("interrupted", entry["reply_status"])
        _, kept = t.record.remember("Tell me a story.", self.plan(), failed=False)
        self.assertFalse(kept, "the cut exchange is the one kept")

    def test_a_cut_after_the_answer_marks_its_entry(self):
        t = turn()
        entry, _ = t.record.remember("Set a timer.", self.plan(), failed=False)
        t.record.remember_interrupted()
        self.assertEqual(t.assistant.history, [entry])
        self.assertIn("interrupted", entry["reply_status"])

    def test_the_history_is_kept_when_there_is_a_memory(self):
        t = turn()
        saved = []
        t.record.save_history()
        t.assistant.memory = SimpleNamespace(save_recent=lambda history: saved.append(list(history)))
        t.record.remember("Hi.", {"speech": "Hello.", "actions": []}, failed=False)
        t.record.save_history()
        self.assertEqual(len(saved), 1)


if __name__ == "__main__":
    unittest.main()
