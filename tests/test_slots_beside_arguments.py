"""A slot written beside `arguments` instead of inside it is read as inside it.

In a long answer (a skill's whole draft) the planner now and then closes `arguments` early
and writes a slot or two after it, beside "action". The command line refused such an answer
and had the whole draft written again, about ten seconds lost each time."""

import unittest

from jsonschema import Draft7Validator, ValidationError

from assistant_server.planner import claude_cli
from assistant_server.planner.actions import CATALOG, tolerate_mixed_slots

DRAFT = {
    "name": "Guess the film",
    "description": "A guessing game.",
    "triggers": ["guess the film"],
    "instructions": "Show one clue at a time and wait for a guess.",
    "html": "<div id=a></div><script>window.render=function(d){}</script>",
    "data": '{"n": 0}',
    "expected_revision": 3,
}


def answer(item):
    return {
        "speech": "Here it is.",
        "actions": [item],
        "memory_updates": [],
        "follow_up": False,
        "voice": "normal",
    }


class SlotsBesideArguments(unittest.TestCase):
    def setUp(self):
        # The skills' actions alone, whatever features other tests have put in the catalog.
        self.check = Draft7Validator(tolerate_mixed_slots(CATALOG.plan_schema({"custom"})))

    def test_the_answer_check_accepts_a_slot_beside_the_arguments(self):
        inside = {k: v for k, v in DRAFT.items() if k != "name"}
        self.check.validate(
            answer({"action": "skill.draft", "arguments": inside, "name": DRAFT["name"], "edits": None})
        )
        self.check.validate(answer({"action": "skill.draft", "arguments": dict(DRAFT)}))
        with self.assertRaises(ValidationError):
            self.check.validate(answer({"action": "skill.draft", "arguments": dict(DRAFT), "colour": "red"}))

    def test_the_plan_reads_it_as_inside(self):
        inside = {k: v for k, v in DRAFT.items() if k != "name"}
        plan = CATALOG.validate_plan(
            answer({"action": "skill.draft", "arguments": inside, "name": DRAFT["name"], "edits": None})
        )
        self.assertEqual(plan["actions"], [{"action": "skill.draft", "arguments": DRAFT}])
        # The same slot inside and beside, with the same value or null: one slot.
        plan = CATALOG.validate_plan(
            answer({"action": "skill.draft", "arguments": dict(DRAFT), "name": DRAFT["name"], "html": None})
        )
        self.assertEqual(plan["actions"], [{"action": "skill.draft", "arguments": DRAFT}])

    def test_a_slot_written_twice_differently_or_wrongly_is_still_refused(self):
        with self.assertRaises(ValueError):
            CATALOG.validate_plan(
                answer({"action": "skill.draft", "arguments": dict(DRAFT), "name": "Another"})
            )
        with self.assertRaises(ValidationError):
            # Beside or inside, a slot is checked the same way.
            CATALOG.validate_plan(
                answer(
                    {
                        "action": "skill.draft",
                        "arguments": {k: v for k, v in DRAFT.items() if k != "name"},
                        "name": "x",
                    }
                )
            )

    def test_the_log_says_what_was_written_beside(self):
        shape = claude_cli.answer_shape(
            answer({"action": "skill.draft", "arguments": {"html": "x"}, "name": "Wall", "edits": None})
        )
        self.assertEqual(
            shape["actions"],
            [{"action": "skill.draft", "arguments": ["html"], "beside": ["edits=null", "name"]}],
        )
        shape = claude_cli.answer_shape(answer({"action": "skill.draft", "arguments": {"html": "x"}}))
        self.assertEqual(shape["actions"], [{"action": "skill.draft", "arguments": ["html"]}])


if __name__ == "__main__":
    unittest.main()
