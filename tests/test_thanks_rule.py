"""Thanks and compliments answered at once by a rule, and the wake word as the integration's
setting (text_norm.set_wake_words; the package has none)."""

import time
import unittest

from assistant_server import repeat_rule, text_norm, thanks_rule
from assistant_server.skills.pictures import empty_gallery


class ThanksRuleTests(unittest.TestCase):
    def setUp(self):
        text_norm.set_wake_words(["computer"])
        self.addCleanup(text_norm.set_wake_words, ())

    def test_a_whole_thanks_or_compliment_gets_a_short_warm_reply(self):
        plan = thanks_rule.direct_plan(
            "Thank you, Computer, that was awesome!", choose=lambda options: options[0]
        )
        self.assertEqual(
            plan,
            {"speech": "Anytime! That was fun.", "actions": [], "memory_updates": [], "follow_up": False},
        )
        self.assertEqual(thanks_rule.kind("Computer, thanks."), "thanks")
        self.assertEqual(thanks_rule.kind("Thanks for the help."), "thanks")
        for options in thanks_rule.REPLIES.values():
            self.assertTrue(all(len(reply.split()) <= 7 for reply in options), "short")
        # The wake word in the middle can leave only the praise; a cut can leave only the thanks.
        self.assertEqual(thanks_rule.kind("that was awesome"), "praise")

        first = lambda options: options[0]  # noqa: E731
        self.assertEqual(thanks_rule.direct_plan("Thank you.", choose=first)["speech"], "Anytime!")

        def after(seconds, **state):
            return {
                "recent_interactions": [{"reply": "Your 8:10 is cancelled.", "at": time.time() - seconds}],
                **state,
            }

        # Closing a conversation: a warmer line; "That was fun." only beside an open skill,
        # not after a cancelled train.
        self.assertEqual(
            thanks_rule.direct_plan("Thank you.", choose=first, state=after(30))["speech"],
            "Anytime! Glad I could help.",
        )
        open_skill = after(30, custom_skill={"status": "open", "name": "Pepper"})
        self.assertEqual(
            thanks_rule.direct_plan("Thank you.", choose=first, state=open_skill)["speech"],
            "Anytime! That was fun.",
        )
        self.assertEqual(
            thanks_rule.direct_plan("Thank you.", choose=first, state=after(3600))["speech"], "Anytime!"
        )
        for text in (
            "Thanks, and can you also set a timer?",
            "Thank you, but that's wrong.",
            "Thanks for nothing.",
        ):
            self.assertIsNone(thanks_rule.direct_plan(text), text)


class WakeWordTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(text_norm.set_wake_words, ())

    def test_the_name_is_ignored_only_when_it_is_the_assistants(self):
        text_norm.set_wake_words(())
        self.assertIsNone(thanks_rule.kind("Computer, thanks."))
        self.assertFalse(repeat_rule.asks("Computer, say that again."))
        self.assertEqual(text_norm.strip_polite("Computer, play jazz"), "Computer, play jazz")
        self.assertIn("Say “Create a new animated picture”", empty_gallery())
        text_norm.set_wake_words(["computer"])
        self.assertEqual(thanks_rule.kind("Computer, thanks."), "thanks")
        self.assertTrue(repeat_rule.asks("Computer, say that again."))
        self.assertEqual(text_norm.strip_polite("Computer, please play jazz"), "play jazz")
        self.assertEqual(text_norm.hearing_key("Computer, stop."), ("stop",))
        self.assertIn("Say “Computer, create a new animated picture”", empty_gallery())


if __name__ == "__main__":
    unittest.main()
