"""When a ready plan is committed (turn.confirmation.Confirmation), with a stand-in turn."""

import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from assistant_server.planner.contract import Cancelled
from assistant_server.turn import limits
from assistant_server.turn.confirmation import Confirmation, TranscriptUnconfirmed


class Plan:
    def __init__(self):
        self.cancelled, self.commit, self.confirmed = threading.Event(), threading.Event(), threading.Event()
        self.metrics, self.asr_alternatives, self.early, self.settle_at = {}, [], False, None

    def wait_barge(self):
        pass


class Judging:
    kept_first = False

    def wait(self, child):
        pass

    def ask_unheard(self, child):
        return False

    def holds(self, child):
        return False

    def close(self, reason="superseded"):
        pass


class Session:
    ready_response = True

    def __init__(self, answer=None):
        self.refreshed, self.committed, self.answer = [], [], answer

    def refresh_input(self, owner, revision):
        self.refreshed.append(revision)
        return 1600

    def commit_input(self, owner, cancel):
        self.committed.append(owner)


class Turn:
    def __init__(self, session=None, text="Set a timer"):
        self.session, self.owner = session or Session(), "t1"
        self.assistant = SimpleNamespace(primary_asr="qwen", log=lambda *a, **k: None)
        self.lock, self.cancelled = threading.RLock(), threading.Event()
        self.active, self.accepted, self.waiting, self.revision = Plan(), None, True, 1
        self.candidate_text = self.latest_text = text
        self.endpoint_at, self.audio_end, self.final_received = time.perf_counter(), None, False
        self.metrics, self.marks, self.signals, self.started = {}, [], [], []
        self.judging = Judging()
        self.confirmation = Confirmation(self)

    def mark(self, event, **values):
        self.marks.append(event)

    def signal(self, stage, label, **kw):
        self.signals.append(label)

    def note_asr_confidence(self, data):
        pass

    def _hand_over(self, child, **metrics):
        child.metrics.update(metrics)

    def _start(self, text, committed=False, alternatives=None):
        self.started.append((text, alternatives))
        self.active = Plan()

    def cancel(self, reason):
        self.cancelled.set()


def answer_check(turn, data, after=0.02):
    """The recogniser's confirmation, as the turn's transcripts deliver it."""

    def deliver():
        deadline = time.monotonic() + 2
        while turn.confirmation.check is None and time.monotonic() < deadline:
            time.sleep(0.002)
        time.sleep(after)
        turn.confirmation.check["data"] = data
        turn.confirmation.check["done"].set()

    threading.Thread(target=deliver, daemon=True).start()


class EarlyTests(unittest.TestCase):
    def test_a_rules_answer_is_committed_at_once(self):
        turn = Turn()
        child = turn.active
        turn.confirmation.early(child)
        self.assertTrue(child.early and child.commit.is_set())
        self.assertIs(turn.accepted, child)
        self.assertEqual(turn.session.committed, ["t1"])
        self.assertAlmostEqual(child.settle_at - turn.endpoint_at, limits.SETTLE_S, places=3)
        self.assertEqual(turn.marks, ["early.commit", "capture.closed"])
        self.assertTrue(child.metrics["early_response"])

    def test_not_on_a_device_that_cannot(self):
        session = Session()
        session.ready_response = False
        turn = Turn(session)
        turn.confirmation.early(turn.active)
        self.assertEqual((turn.session.committed, turn.accepted), ([], None))

    def test_a_replaced_plan_is_not_committed(self):
        turn = Turn()
        child = turn.active
        turn.active = Plan()
        with self.assertRaises(Cancelled):
            turn.confirmation.early(child)


class ReadyTests(unittest.TestCase):
    def test_committed_once_the_words_are_confirmed(self):
        turn = Turn()
        child = turn.active
        answer_check(turn, {"text": "Set a timer"})
        turn.confirmation.ready(child)
        self.assertTrue(child.commit.is_set() and child.confirmed.is_set())
        self.assertEqual((turn.session.refreshed, turn.accepted), ([1], child))
        self.assertIn("confirm.answer", turn.marks)
        self.assertIn("Answer ready · responding now", turn.signals)

    def test_an_unsure_confirmation_replans_with_the_other_hearings(self):
        turn = Turn()
        child = turn.active
        answer_check(
            turn, {"text": "Set a timer", "full_text": "Set a timer", "alternatives": ["Set a time"]}
        )
        with self.assertRaises(Cancelled):
            turn.confirmation.ready(child)
        self.assertEqual(turn.started, [("Set a timer", ["Set a time"])])
        self.assertFalse(child.commit.is_set())
        self.assertIs(turn.accepted, turn.active)

    def test_no_confirmation_in_time_answers_when_the_words_are_the_same(self):
        turn = Turn()
        child = turn.active
        with mock.patch.object(limits, "READY_CHECK_S", 0.05):
            turn.confirmation.ready(child)
        self.assertTrue(child.commit.is_set())
        self.assertTrue(child.metrics["asr_ready_check_timeout"])
        self.assertIn("confirm.timeout", turn.marks)

    def test_no_confirmation_and_other_words_last_heard_is_a_failure(self):
        turn = Turn()
        child = turn.active
        turn.latest_text = "Set a timer for ten minutes"
        with mock.patch.object(limits, "READY_CHECK_S", 0.05):
            with self.assertRaises(TranscriptUnconfirmed):
                turn.confirmation.ready(child)
        self.assertTrue(child.commit.is_set(), "committed, so the failure notice is said")
        self.assertIn("Could not confirm what I heard", turn.signals)


class HoldTests(unittest.TestCase):
    def test_words_that_stop_mid_sentence_wait(self):
        turn = Turn(text="What's a good recipe with")
        started = time.perf_counter()
        with mock.patch.object(limits, "UNFINISHED_HOLD_S", 0.1):
            self.assertFalse(turn.confirmation.hold_unfinished(turn.active))
        self.assertGreaterEqual(time.perf_counter() - started, 0.09)
        self.assertEqual(turn.marks, ["unfinished.hold"])

    def test_a_finished_sentence_does_not(self):
        turn = Turn(text="What's a good recipe with beef?")
        self.assertFalse(turn.confirmation.hold_unfinished(turn.active))
        self.assertEqual(turn.marks, [])


class DoubtsTests(unittest.TestCase):
    def test_asked_once_for_the_same_words(self):
        turn = Turn()
        turn.active.commit = threading.Event()
        turn.confirmation.ask_doubts(turn.active)
        turn.confirmation.ask_doubts(turn.active)
        self.assertEqual((turn.session.refreshed, turn.marks), ([1], ["doubts.request"]))

    def test_not_once_the_speaker_goes_on(self):
        turn = Turn()
        turn.waiting = False
        turn.confirmation.ask_doubts(turn.active)
        self.assertEqual(turn.session.refreshed, [])


if __name__ == "__main__":
    unittest.main()
