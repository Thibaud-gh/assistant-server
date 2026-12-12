"""From a routed request to a ready plan (turn.planning.Planning), with a stand-in turn."""

import threading
from types import SimpleNamespace
import unittest

from assistant_server.planner.contract import Cancelled
from assistant_server.rules import Decision
from assistant_server.turn.planning import Planning
from assistant_server.turn.router import Lane, Route

PAUSE = [{"action": "music.pause", "arguments": {}}]
TIMER = [{"action": "timers.create", "arguments": {"seconds": 60}}]


class Assistant:
    label, catalog_label, planner_route = "Planner", "catalog", "planner"
    rule_planners = ("clock.local",)
    asr_models = ("main",)
    capture_limit_s = None
    planner = SimpleNamespace()

    def __init__(self, tool=None, voice=None):
        self.tool, self.voice = tool, voice
        self.asked, self.said, self.history_lock = [], [], threading.Lock()

    def rule_reply(self, actions, state, text):
        self.confirmed = text
        return "Okay."

    def rule_route(self, text, state):
        return self.tool

    def choose_effort(self, turn, text, state):
        return "low"

    def ask(self, text, state, cancel, progress=None, effort=None, **kw):
        self.asked.append((text, effort, dict(state), kw))
        progress("planner.tool", tool_name="Search", state="done")
        return {"speech": "Blue light scatters.", "actions": []}, {"planner_total_ms": 5, "planner": "cloud"}

    def planner_data(self, turn, timing):
        return {"planner": timing["planner"]}

    def planner_label(self, planner, summary=False):
        return None

    def validate_plan(self, plan):
        return {**plan, "validated": True}

    def check_plan(self, turn, plan, text, state):
        return plan

    def rule_voice(self, state):
        return self.voice


class Turn:
    def __init__(self, assistant=None, carry=None, alternatives=()):
        self.assistant = assistant or Assistant()
        self.metrics, self.signals, self.marks, self.signs = {}, [], [], []
        self.cancelled, self.lock = threading.Event(), threading.RLock()
        self.carry, self.asr_alternatives = carry, list(alternatives)
        self.root, self.second_source, self.second_text = None, None, ""
        self.route, self.stopping, self.tool_uses, self.progress_voice = None, False, [], None
        self.owner, self.capture_source, self.started, self.audio_end = "t1", "wakeword", 0.0, None
        self.record = SimpleNamespace(working_sign=self.signs.append)

    def signal(self, stage, label, **kw):
        self.signals.append((stage, label))

    def mark(self, event, observed=None, **values):
        self.marks.append(event)


def routed(decision=None, stop=None, lane=None, custom=False):
    return Route(decision or Decision(reason="no_command"), stop, lane or Lane(), custom)


class PlanTests(unittest.TestCase):
    def test_a_rule_answers_with_its_confirmation(self):
        turn = Turn()
        plan = Planning(turn).plan("Pause.", {}, routed(Decision(PAUSE, "music")))
        self.assertEqual(
            (plan, turn.route, turn.marks), ({"actions": PAUSE, "speech": "Okay."}, "fast", ["rule.match"])
        )
        self.assertEqual(turn.rule_check, (PAUSE, {}))
        self.assertEqual(turn.assistant.confirmed, "Pause.", "the confirmation knows the request")

    def test_after_a_lone_stop_nothing_is_said(self):
        turn = Turn()
        turn.stopping = True
        self.assertEqual(Planning(turn).plan("Stop.", {}, routed(Decision(PAUSE), stop=PAUSE))["speech"], "")

    def test_a_stop_in_the_builder_is_silence(self):
        turn = Turn()
        plan = Planning(turn).plan("Stop.", {}, routed(Decision([], "complete_bare_stop"), stop=[]))
        self.assertEqual((plan, turn.metrics["planner"]), ({"speech": "", "actions": []}, "stop.quiet"))

    def test_what_the_first_part_did_is_not_done_again(self):
        turn = Turn(carry={"text": "Set a timer", "done": TIMER})
        plan = Planning(turn).plan("Set a timer.", {}, routed(Decision(TIMER)))
        self.assertEqual(plan["actions"], [])

    def test_an_integrations_own_plan(self):
        turn = Turn()
        lane = Lane(plan={"speech": "Closed.", "actions": []}, planner="cards.close", note="Cards")
        plan = Planning(turn).plan("Close it.", {}, routed(lane=lane))
        self.assertEqual(
            (plan["speech"], turn.metrics["planner"], turn.signals),
            ("Closed.", "cards.close", [("planner", "Cards")]),
        )

    def test_close_said_to_an_open_skill(self):
        turn = Turn()
        state = {"custom_skill": {"status": "open", "revision": 4}}
        plan = Planning(turn).plan("Close it.", state, routed(custom=True))
        self.assertEqual(plan["actions"], [{"action": "skill.close", "arguments": {"expected_revision": 4}}])

    def test_the_planner_with_its_effort(self):
        turn = Turn()
        plan = Planning(turn).plan("Why is the sky blue?", {}, routed())
        ((text, effort, state, kw),) = turn.assistant.asked
        self.assertEqual((text, effort, kw), ("Why is the sky blue?", "low", {}))
        self.assertTrue(plan["validated"])
        self.assertEqual(turn.signs, [True], "the working sign goes up")
        self.assertEqual(turn.marks, ["planner.start", "planner.ready"])
        self.assertEqual(turn.tool_uses, [{"tool_name": "Search", "state": "done"}])
        self.assertFalse(turn.cloud_pending)

    def test_a_fixed_tool_has_no_effort_and_no_sign(self):
        turn = Turn(Assistant(tool="clock"))
        Planning(turn).plan("What time is it?", {}, routed())
        self.assertEqual(turn.assistant.asked[0][1], None)
        self.assertEqual(
            (turn.signs, turn.marks[0], turn.metrics["fixed_tool_route"]), ([], "rule.match", "clock")
        )

    def test_a_saved_skill_is_given_more_time(self):
        turn = Turn()
        Planning(turn).plan(
            "Make a quiz.", {"custom_skill": {"status": "building", "revision": 1}}, routed(custom=True)
        )
        self.assertEqual(turn.assistant.asked[0][3], {"timeout": 120})

    def test_a_cancelled_turn_does_not_ask(self):
        turn = Turn()
        turn.cancelled.set()
        with self.assertRaises(Cancelled):
            Planning(turn).plan("Why?", {}, routed())
        self.assertEqual(turn.assistant.asked, [])


class CheckTests(unittest.TestCase):
    def test_skill_actions_need_saved_skills_and_their_revision(self):
        open_ = {"action": "skill.open", "arguments": {"expected_revision": 2}}
        planning = Planning(Turn())
        with self.assertRaisesRegex(ValueError, "without any saved skill"):
            planning.check({"actions": [open_]}, "Open it.", {}, custom=False)
        with self.assertRaisesRegex(ValueError, "Stale"):
            planning.check({"actions": [open_]}, "Open it.", {"custom_skill": {"revision": 3}}, custom=True)


class ReadyTests(unittest.TestCase):
    def test_the_plan_is_kept_as_the_last_reply(self):
        turn = Turn()
        turn.route = "planner"
        turn.assistant.said = [{"owner": "old", "speech": "A"}, {"owner": "older", "speech": "B"}]
        answer = Planning(turn).ready({"speech": "Hi.", "actions": [], "follow_up": True}, "Hello", {}, False)
        self.assertEqual([r["owner"] for r in turn.assistant.said], ["older", "t1"])
        self.assertEqual(turn.assistant.said[-1]["follow_up"], True)
        self.assertEqual(
            (answer.text, answer.rule_answer, turn.planned_speech, turn.marks),
            ("Hello", False, "Hi.", ["plan.ready"]),
        )

    def test_a_rule_answer_takes_the_saved_voice(self):
        turn = Turn(Assistant(voice="cheerful"))
        turn.route = "fast"
        answer = Planning(turn).ready({"speech": "Okay.", "actions": []}, "Pause.", {}, False)
        self.assertEqual((answer.rule_answer, answer.plan["voice"]), (True, "cheerful"))


class NotesTests(unittest.TestCase):
    def test_the_planner_is_told_about_the_request(self):
        turn = Turn(
            carry={"text": "Set a timer", "reason": "new_wake", "done": TIMER}, alternatives=["Set a time"]
        )
        state = {}
        Planning(turn).notes(state)
        self.assertEqual(state["asr_alternatives"], ["Set a time"])
        self.assertEqual(state["request_continued"]["how"], "the wake word was said again mid-request")
        self.assertEqual(state["request_continued"]["already_done"], TIMER)
        self.assertIn("capture", state)


if __name__ == "__main__":
    unittest.main()
