"""From a ready plan to carried out (turn.commit.Commit), with a stand-in turn."""

import threading
import time
from types import SimpleNamespace
import unittest

from assistant_server.memory.lists import MemoryFull
from assistant_server.planner.contract import Cancelled
from assistant_server.turn.commit import Commit
from assistant_server.turn.planning import Answer

TIMER = {"action": "timers.create", "arguments": {"seconds": 60}}
PAUSE = {"action": "music.pause", "arguments": {}}


class Memory:
    def __init__(self, full=None):
        self.full, self.applied = full, []
        self.last_changes = [{"change": "saved", "kind": "memory", "key": "pets", "value": "a cat"}]
        self.last_quick_voice = None

    def apply(self, updates, people=None):
        if self.full:
            raise MemoryFull(self.full)
        self.applied.append((updates, people))


class Voice:
    styles = True

    def __init__(self):
        self.asked = []

    def chunks(self, text, cancel, **options):
        self.asked.append(text)
        yield b"audio"


class Assistant:
    immediate_actions = frozenset({"music.pause"})
    planner_route = "planner"

    def voice_label(self):
        return "voice"

    def __init__(self, memory=None):
        self.memory = memory
        self.history, self.said, self.history_lock = [], [], threading.Lock()
        self.committed, self.forgot, self.notes = [], [], []
        self.features = [SimpleNamespace(committed=lambda turn, plan: self.committed.append(plan))]
        self.tts = Voice()
        self.custom_skills = SimpleNamespace(
            note_reply=lambda speech: self.notes.append(("reply", speech)),
            note_turn=lambda asked, building: self.notes.append(("turn", asked)),
        )

    def feature_of(self, action):
        return None

    def retry_action(self, turn, action, index, result):
        return result

    def forgotten(self, changes):
        self.forgot.append(changes)

    def redo_after_echo(self, action):
        return action["action"] == "music.next"


class Session:
    def __init__(self, cross_talk=False, likeness=None):
        self.cross_talk = lambda: cross_talk
        self.assistant_likeness = lambda: likeness
        self.ignored, self.memories = [], []

    def show_ignored(self, owner, why):
        self.ignored.append(why)

    def memory_changed(self, changes, owner):
        self.memories.append(changes)


class Turn:
    def __init__(self, assistant=None, session=None, source="wakeword", statuses=None, people=()):
        self.assistant, self.session = assistant or Assistant(), session or Session()
        self.capture_source, self.owner, self.request_text = source, "t1", "Set a timer."
        self.metrics, self.signals, self.marks, self.outcomes = {}, [], [], []
        self.cancelled, self.settled, self.lock = threading.Event(), threading.Event(), threading.RLock()
        self.commit, self.on_early, self.on_ready, self.asr_alternatives = None, None, None, []
        self.early, self.route, self.actions_begun, self.memory_changes = False, "fast", [], []
        self.statuses, self.sent, self._people = list(statuses or []), [], list(people)

    def signal(self, stage, label, **kw):
        self.signals.append((stage, label))

    def mark(self, event, **values):
        self.marks.append(event)

    def dispatch(self, action, arguments, index):
        self.sent.append(action)
        return {"status": self.statuses.pop(0) if self.statuses else "accepted"}

    def review_outcome(self, status, **extra):
        self.outcomes.append((status, extra))

    def people(self):
        return self._people

    def wait_barge(self):
        pass

    def wait_settled(self):
        self.settled.wait(2)


def answer(*actions, speech="Okay.", custom=False, **plan):
    plan = {"speech": speech, "actions": list(actions), **plan}
    return Answer("Set a timer.", {}, custom, plan, time.perf_counter(), True)


class CarryOutTests(unittest.TestCase):
    def test_actions_are_carried_out_and_the_skills_told(self):
        turn = Turn()
        got = answer(TIMER)
        self.assertTrue(Commit(turn).carry_out(got))
        self.assertEqual((turn.sent, got.failed), (["timers.create"], False))
        # A rule's line is synthesised while its actions run (Reply.prepare).
        self.assertEqual(turn.marks, ["commit", "tts.ahead", "action.start", "action.done"])
        self.assertEqual(turn.assistant.tts.asked, ["Okay."])
        self.assertEqual(turn.assistant.notes, [("reply", "Okay.")])
        self.assertIn("plan_ready_to_commit_ms", turn.metrics)

    def test_an_action_not_confirmed_stops_the_rest(self):
        turn = Turn(statuses=["error"])
        got = answer(TIMER, PAUSE)
        Commit(turn).carry_out(got)
        self.assertEqual((turn.sent, got.failed, turn.assistant.notes), (["timers.create"], True, []))

    def test_an_early_answer_holds_what_creates_something(self):
        turn = Turn()
        turn.early = True
        got = answer(TIMER)
        Commit(turn).carry_out(got)
        self.assertEqual(turn.sent, [], "waits for the request to settle")
        turn.settled.set()
        got.held["thread"].join(2)
        self.assertEqual((turn.sent, got.held["ok"]), (["timers.create"], True))

    def test_an_early_answer_carries_out_what_is_harmless_at_once(self):
        turn = Turn()
        turn.early = True
        got = answer(PAUSE)
        Commit(turn).carry_out(got)
        self.assertEqual((turn.sent, got.held), (["music.pause"], None))

    def test_the_builder_keeps_the_next_reply_after_a_question(self):
        turn = Turn()
        Commit(turn).carry_out(answer(speech="Which colour?", custom=True))
        self.assertEqual(turn.assistant.notes, [("turn", True)])
        turn = Turn()
        close = {"action": "skill.close", "arguments": {"expected_revision": 1}}
        Commit(turn).carry_out(answer(close, speech="Closed?", custom=True))
        self.assertEqual(turn.assistant.notes, [("turn", False)], "leaving the builder ends it")

    def test_a_cancelled_turn_does_nothing(self):
        turn = Turn()
        turn.cancelled.set()
        with self.assertRaises(Cancelled):
            Commit(turn).carry_out(answer(TIMER))
        self.assertEqual(turn.sent, [])


class IgnoredTests(unittest.TestCase):
    def test_people_talking_to_each_other(self):
        turn = Turn(session=Session(cross_talk=True), source="followup")
        self.assertFalse(Commit(turn).carry_out(answer(TIMER)))
        self.assertEqual((turn.sent, turn.session.ignored), ([], ["cross_talk"]))
        self.assertEqual(turn.outcomes, [("interrupted", {"ignored": "cross_talk"})])

    def test_not_after_the_wake_word(self):
        turn = Turn(session=Session(cross_talk=True))
        self.assertTrue(Commit(turn).carry_out(answer(TIMER)))

    def test_the_finished_reply_heard_back(self):
        turn = Turn(session=Session(likeness=0.4), source="followup")
        turn.assistant.history = [{"reply": "Your next appointment is at nine.", "at": time.time()}]
        turn.request_text = "Your next appointment is at nine"
        self.assertFalse(Commit(turn).carry_out(answer(TIMER)))
        self.assertEqual(turn.outcomes, [("interrupted", {"ignored": "own_echo"})])

    def test_a_voice_unlike_the_assistants_is_a_request(self):
        turn = Turn(session=Session(likeness=0.1), source="followup")
        turn.assistant.history = [{"reply": "Your next appointment is at nine.", "at": time.time()}]
        turn.request_text = "Your next appointment is at nine"
        self.assertTrue(Commit(turn).carry_out(answer(TIMER)))

    def test_a_reply_cut_by_its_own_echo_is_said_again(self):
        turn = Turn(source="bargein")
        last = {"reply": "Your next song is on.", "at": time.time(), "reply_status": "interrupted"}
        last["actions"] = [{"action": "music.next", "arguments": {}}, TIMER]
        turn.assistant.history = [last]
        turn.assistant.said = [
            {"owner": "old", "speech": "Your next song is on. Enjoy!", "follow_up": False, "voice": "calm"}
        ]
        turn.request_text = "Your next"
        got = answer(TIMER, speech="")
        self.assertTrue(Commit(turn).carry_out(got))
        self.assertEqual((got.plan["speech"], got.plan["voice"]), ("Your next song is on. Enjoy!", "calm"))
        self.assertEqual(turn.sent, ["music.next"], "only what the integration redoes")
        self.assertEqual(turn.metrics["planner"], "echo.repeat")


class MemoryTests(unittest.TestCase):
    def test_saved_reported_and_kept_for_the_history(self):
        memory = Memory()
        turn = Turn(Assistant(memory))
        Commit(turn).carry_out(answer(memory_updates=[{"kind": "memory", "key": "pets"}]))
        self.assertEqual(memory.applied, [([{"kind": "memory", "key": "pets"}], None)])
        self.assertEqual(turn.memory_changes, [{"change": "saved", "kind": "memory", "key": "pets"}])
        self.assertEqual((len(turn.assistant.forgot), len(turn.session.memories)), (1, 1))
        self.assertIn(("memory", "Memory saved"), turn.signals)

    def test_with_people_their_entries_are_theirs(self):
        memory = Memory()
        people = [{"id": "a", "name": "Ann"}]
        Commit(Turn(Assistant(memory), people=people)).carry_out(answer(memory_updates=[{"key": "k"}]))
        self.assertEqual(memory.applied[0][1], people)

    def test_a_full_list_replaces_the_reply(self):
        turn = Turn(Assistant(Memory(full="preference")))
        got = answer(speech="Saving that.", voice="cheerful", memory_updates=[{"key": "k"}])
        Commit(turn).carry_out(got)
        self.assertIn("my list of preferences is full", got.plan["speech"])
        self.assertNotIn("voice", got.plan)
        self.assertEqual((turn.marks[-1], turn.memory_changes), ("memory.full", []))

    def test_no_memory_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "Preference storage"):
            Commit(Turn()).carry_out(answer(memory_updates=[{"key": "k"}]))

    def test_nothing_saved_when_an_action_failed(self):
        memory = Memory()
        Commit(Turn(Assistant(memory), statuses=["error"])).carry_out(
            answer(TIMER, memory_updates=[{"key": "k"}])
        )
        self.assertEqual(memory.applied, [])


if __name__ == "__main__":
    unittest.main()
