"""A request cut short, continued as one sentence (turn.carry.Carry), with a stand-in turn."""

import threading
import time
from types import SimpleNamespace
import unittest

from assistant_server.turn import limits
from assistant_server.turn.carry import Carry

TIMER = {"action": "timers.create", "arguments": {"seconds": 600}}
PAUSE = {"action": "music.pause", "arguments": {}}


class Assistant:
    wake_word = "computer"
    immediate_actions = frozenset({"music.pause"})

    def __init__(self):
        self.kept = []

    def only_stop(self, text):
        return text.strip(" .!").lower() == "stop"

    def keep_unfinished(self, carry):
        self.kept.append(carry)

    def history_actions(self, actions):
        return [{"action": a["action"]} for a in actions]


class Attempt:
    def __init__(self, early=False, settle_at=None, spoke=False):
        self.cancelled, self.finished = threading.Event(), threading.Event()
        self.early, self.settle_at, self.final_speech_started = early, settle_at, spoke
        self.actions_begun, self.carried = [], False


class Turn:
    def __init__(self, carry=None):
        self.assistant, self.owner, self.carry, self.marks = Assistant(), "t1", carry, []
        self.cancelled, self.finished = threading.Event(), threading.Event()
        self.accepted, self.audio_end, self.active, self.carried = None, None, None, False
        self.waiting, self.revision = False, 1
        self.latest_text, self.candidate_text, self.second_text, self.second_tail = "", "", "", ""
        self.carrying = Carry(self)

    def mark(self, event, **values):
        self.marks.append(event)


class JoinTests(unittest.TestCase):
    def test_the_first_part_goes_in_front(self):
        turn = Turn({"text": "Set a timer for computer.", "second": "Set a timer four"})
        data = turn.carrying.join(
            {"text": "ten minutes", "full_text": "ten minutes", "alternatives": ["tin minutes"]}
        )
        self.assertEqual(data["full_text"], "Set a timer for ten minutes")
        self.assertEqual(data["alternatives"], ["Set a timer for tin minutes"])
        self.assertEqual(turn.carrying.join_second("ten minutes"), "Set a timer four ten minutes")


class DropTests(unittest.TestCase):
    def test_the_wake_word_and_a_lone_stop_start_afresh(self):
        turn = Turn({"text": "Tell me a story", "reason": "new_wake", "done": []})
        turn.second_tail = "stop"
        turn.carrying.drop_on_stop({"text": "Stop.", "final": True})
        self.assertIsNone(turn.carry)
        self.assertEqual((turn.latest_text, turn.second_text, turn.marks), ("", "stop", ["carry.dropped"]))

    def test_not_after_more_speech_nor_when_the_first_part_acted(self):
        for carry in (
            {"text": "Tell me a story", "reason": "speech_barge_in", "done": []},
            {"text": "Set a timer", "reason": "new_wake", "done": [TIMER]},
        ):
            turn = Turn(dict(carry))
            turn.carrying.drop_on_stop({"text": "Stop.", "final": True})
            self.assertIsNotNone(turn.carry, carry)

    def test_harmless_actions_do_not_keep_it(self):
        turn = Turn({"text": "Pause", "reason": "new_wake", "done": [PAUSE]})
        turn.carrying.drop_on_stop({"text": "Stop.", "final": True})
        self.assertIsNone(turn.carry)


class UnfinishedTests(unittest.TestCase):
    def test_still_listening_only_the_wake_word_carries(self):
        turn = Turn()
        turn.latest_text = "Set a timer"
        self.assertIsNone(turn.carrying.unfinished("speech_barge_in"))
        self.assertEqual(turn.carrying.unfinished("new_wake"), ("Set a timer", None))
        self.assertIsNone(turn.carrying.unfinished("interactive_turn"))

    def test_an_early_answer_not_yet_settled_carries(self):
        turn = Turn()
        turn.accepted = turn.active = Attempt(early=True, settle_at=time.perf_counter() + 1)
        turn.candidate_text = "Set a timer"
        self.assertEqual(turn.carrying.unfinished("speech_barge_in")[0], "Set a timer")
        turn.active.settle_at = time.perf_counter() - limits.CARRY_GRACE_S - 0.1
        self.assertIsNone(turn.carrying.unfinished("speech_barge_in"), "settled: an interruption")

    def test_the_wake_word_before_the_reply_carries(self):
        turn = Turn()
        turn.accepted = turn.active = Attempt()
        turn.candidate_text = "Tell me a story"
        self.assertIsNotNone(turn.carrying.unfinished("new_wake"))
        turn.active.final_speech_started = True
        self.assertIsNone(turn.carrying.unfinished("new_wake"))


class KeepTests(unittest.TestCase):
    def test_the_first_part_and_what_it_began_go_to_the_next_turn(self):
        turn = Turn()
        attempt = turn.accepted = turn.active = Attempt(early=True, settle_at=time.perf_counter() + 1)
        attempt.actions_begun = [TIMER]
        turn.candidate_text, turn.second_text = "Set a timer", "Set a timer"
        turn.carrying.keep("speech_barge_in")
        (kept,) = turn.assistant.kept
        self.assertEqual(
            (kept["text"], kept["done"], kept["reason"]),
            ("Set a timer", [{"action": "timers.create"}], "speech_barge_in"),
        )
        self.assertTrue(attempt.carried and turn.carried)
        self.assertEqual(turn.marks, ["carry.saved"])

    def test_nothing_kept_for_an_interruption(self):
        turn = Turn()
        turn.carrying.keep("speech_barge_in")
        self.assertEqual(turn.assistant.kept, [])


if __name__ == "__main__":
    unittest.main()
