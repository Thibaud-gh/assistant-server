"""One list of rules in front of one planner: answer rules in order, command rules first,
held requests and saved skills go to the planner."""

from pathlib import Path
import tempfile
import threading
import unittest

from assistant_server import Assistant
from assistant_server.config import Config
from assistant_server.planner.contract import CloudUnavailable
from assistant_server.rules import Decision, Rule, default_rules


class Planner:
    label = "Planner"

    def __init__(self):
        self.asked = []

    def ask(self, text, state, cancel, progress=None, timeout=50, effort=None):
        self.asked.append(text)
        return {"speech": "Light scatters.", "actions": []}, {"planner_total_ms": 1}


class Dice(Rule):
    name = "dice"
    planners = ("dice.roll",)
    label = "Dice"

    def matches(self, text, state):
        return "roll a die" in text.lower()

    def answer(self, text, state, cancel, progress):
        return {"speech": "Four.", "actions": []}, {"planner": "dice.roll"}


class Lights:
    """A command rule: device actions said in full."""

    def classify(self, text, state):
        if text == "Lights on.":
            return Decision([{"action": "lights.on", "arguments": {}}], reason="lights", duration_ms=1)
        return Decision(reason="not_lights")


class RulesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.planner = Planner()
        self.assistant = Assistant(
            planner=self.planner,
            rules=[*default_rules(), Dice(), Lights()],
            tts=False,
            memory=False,
            config=Config(Path(folder.name)),
        )

    def ask(self, text, state=None):
        return self.assistant.ask(text, state or {}, threading.Event())

    def test_an_answer_rule_answers_without_the_planner(self):
        plan, metrics = self.ask("Roll a die for me")
        self.assertEqual((plan["speech"], metrics["planner"]), ("Four.", "dice.roll"))
        self.assertIn("planner_total_ms", metrics)
        self.assertEqual(self.ask("What time is it?")[1]["planner"], "clock.now")
        self.assertEqual(self.planner.asked, [])

    def test_everything_else_goes_to_the_planner(self):
        plan, metrics = self.ask("Why is the sky blue?")
        self.assertEqual(self.planner.asked, ["Why is the sky blue?"])
        self.assertEqual((plan["speech"], metrics["planner"]), ("Light scatters.", "rules-to-planner"))

    def test_rule_names_labels_and_planners_come_from_the_rules(self):
        self.assertEqual(self.assistant.rule_route("Roll a die", {}), "dice")
        self.assertIsNone(self.assistant.rule_route("Why is the sky blue?", {}))
        self.assertIn("dice.roll", self.assistant.rule_planners)
        self.assertIn("clock.now", self.assistant.rule_planners)
        self.assertEqual(self.assistant.planner_label("dice.roll"), "Dice")
        self.assertIsNone(self.assistant.planner_label("rules-to-planner"))

    def test_command_rules_classify_wherever_they_are_in_the_list(self):
        self.assertEqual(self.assistant.classify("Lights on.", {}).actions[0]["action"], "lights.on")
        self.assertEqual(self.assistant.classify("Hello.", {}).actions, [])
        self.assertEqual(Assistant(planner=False, rules=[], tts=False).classify("Lights on.", {}), Decision())

    def test_an_unsure_hearing_and_a_saved_skill_go_to_the_planner(self):
        unsure = {"asr_alternatives": ["Roll a pie"]}
        self.assertIsNone(self.assistant.rule_route("Roll a die", unsure))
        skill = {"_custom_skill_request": True, "custom_skill": {"status": "open"}}
        self.assertIsNone(self.assistant.rule_route("Roll a die", skill))
        # Thanks also answers beside an open skill.
        self.assertEqual(self.assistant.rule_route("Thank you!", skill), "thanks")

    def test_rules_keep_working_when_the_planner_cannot_run(self):
        self.planner.cloud_unavailable_error = lambda: CloudUnavailable("limit", retry_at="8:00 PM")
        plan, metrics = self.ask("Why is the sky blue?")
        self.assertIn("8:00 PM", plan["speech"])
        self.assertEqual(metrics["planner"], "rules.cloud_unavailable")
        self.assertEqual(self.ask("Roll a die")[1]["planner"], "dice.roll")


if __name__ == "__main__":
    unittest.main()
