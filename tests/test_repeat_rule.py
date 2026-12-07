""""Say that again": the last reply said again at once by a rule."""

import time
import unittest


from assistant_server import repeat_rule


def state(reply="Tomorrow will be sunny and 18 degrees.", age=20, **extra):
    return {
        "recent_interactions": [{"request": "Weather tomorrow?", "reply": reply, "at": time.time() - age}],
        **extra,
    }


class RepeatRuleTests(unittest.TestCase):
    def test_a_request_to_repeat_gets_the_last_reply_and_nothing_is_done_again(self):
        for text in (
            "Please say that again.",
            "What did you say?",
            "Come again?",
            "Sorry, could you repeat that?",
            "I didn't catch that.",
            "Pardon?",
        ):
            plan = repeat_rule.direct_plan(text, state())
            self.assertEqual(plan["speech"], "Tomorrow will be sunny and 18 degrees.", text)
            self.assertEqual(plan["actions"], [])
        # A question is asked again, and listened for again.
        self.assertTrue(
            repeat_rule.direct_plan("Say that again", state("Want the live version?"))["follow_up"]
        )

    def test_the_whole_reply_and_its_voice_not_the_historys_400_characters(self):
        full = "Here is the recipe. " * 40
        s = state(full[:400])
        s["recent_interactions"][0]["voice"] = "cheerful"
        s["_last_reply_full"] = full
        plan = repeat_rule.direct_plan("Repeat that", s)
        self.assertEqual(plan["speech"], full.strip())
        self.assertEqual(plan["voice"], "cheerful")

    def test_anything_else_or_nothing_recent_goes_to_the_planner(self):
        for text in (
            "Repeat after me: hello.",
            "Say hello again.",
            "What did you say about the weather?",
            "Play that song again",
            "One more time.",
            "Sorry.",
        ):
            self.assertIsNone(repeat_rule.direct_plan(text, state()), text)
        self.assertIsNone(repeat_rule.direct_plan("Say that again", state(age=600)), "too long ago")
        self.assertIsNone(repeat_rule.direct_plan("Say that again", {}), "no reply yet")


if __name__ == "__main__":
    unittest.main()
