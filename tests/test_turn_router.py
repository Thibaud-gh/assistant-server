"""Where a request goes (turn.router.Router), as tables, with stand-in rules.

The stand-in's rules: "Pause the music." and "Set a timer." are device commands said in
full; "stop" is a lone stop (it pauses music that plays, dismisses a ringing timer);
anything else is no command.
"""

import unittest

from assistant_server.rules import Decision
from assistant_server.turn.router import Lane, Router

PAUSE = [{"action": "music.pause", "arguments": {}}]
TIMER = [{"action": "timers.create", "arguments": {"seconds": 60}}]
DISMISS = [{"action": "timers.dismiss", "arguments": {}}]
CLOSE = [{"action": "skill.close", "arguments": {"expected_revision": 7}}]


class Rules:
    """The assistant as the router sees it: its command rules and two settings."""

    immediate_actions = frozenset({"music.pause"})
    commands_beside_skills = ("music.",)

    def classify(self, text, state):
        if text == "Pause the music.":
            return Decision(PAUSE, "music", duration_ms=3)
        if text == "Set a timer.":
            return Decision(TIMER, "timer", duration_ms=3)
        if state.get("_custom_skill_request"):
            return Decision(reason="custom_seen", duration_ms=3)
        return Decision(reason="no_command", duration_ms=3)

    def lone_stop_actions(self, text, state):
        if text.lower().strip(" .!") not in ("stop", "stop stop"):
            return None
        if any(t.get("ringing") for t in state.get("timers", [])):
            return DISMISS, True
        playing = state.get("music", {}).get("playing", False)
        return (PAUSE if playing else []), playing


def state(skill=None, playing=False, ringing=False, custom=False):
    found = {"music": {"playing": playing}, "timers": [{"ringing": True}] if ringing else []}
    if skill:
        found["custom_skill"] = {"status": skill, "revision": 7}
    if custom:
        found["_custom_skill_request"] = True
    return found


def route(text, found=None, lane=None, custom=False, alternatives=(), carry=None, taken_back=False):
    found = found or state()
    got = Router(Rules()).route(
        text, found, lane or Lane(), custom, alternatives=alternatives, carry=carry, taken_back=taken_back
    )
    return got.decision.actions, got.decision.reason, got.stop


class RouteTests(unittest.TestCase):
    def test_the_rules_or_the_planner(self):
        for text, found, actions, reason, stop in (
            ("Pause the music.", state(), PAUSE, "music", None),
            ("Set a timer.", state(), TIMER, "timer", None),
            ("Why is the sky blue?", state(), [], "no_command", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(route(text, found), (actions, reason, stop))

    def test_a_lone_stop(self):
        for found, actions in (
            (state(playing=True), PAUSE),  # what plays is paused
            (state(ringing=True, skill="open"), DISMISS),  # a ringing timer first, even over a skill
            (state(), []),  # nothing to stop: the assistant falls silent
            (state(skill="open"), CLOSE),  # a saved skill on screen closes
            (state(skill="building"), []),  # in the builder it only falls silent
            (state(skill="closed"), []),
        ):
            with self.subTest(found=found):
                self.assertEqual(route("Stop.", found), (actions, "complete_bare_stop", actions))

    def test_a_lane_that_keeps_stop_for_itself(self):
        self.assertEqual(route("Stop.", state(playing=True), lane=Lane(stop=False)), ([], "no_command", None))

    def test_a_claimed_request_goes_to_the_planner(self):
        self.assertEqual(route("Pause the music.", lane=Lane(reason="cooking")), ([], "cooking", None))
        self.assertEqual(
            route("Stop.", state(playing=True), lane=Lane(reason="cooking")),
            (PAUSE, "complete_bare_stop", PAUSE),
        )

    def test_saved_skills(self):
        for text, skill, actions, reason in (
            ("Why is the sky blue?", "open", [], "custom_skill"),
            ("Pause the music.", "open", PAUSE, "music"),  # a command beside an open skill
            ("Set a timer.", "open", [], "custom_skill"),  # not one of commands_beside_skills
            ("Pause the music.", "building", [], "custom_skill"),  # the builder reads every request
            ("Pause the music.", "closed", [], "custom_skill"),
        ):
            with self.subTest(text=text, skill=skill):
                got = route(text, state(skill=skill, custom=True), custom=True)
                self.assertEqual(got, (actions, reason, None))

    def test_unsure_hearings(self):
        for text, found, alternatives, actions, reason, stop in (
            ("Stop.", state(playing=True), ["Stop stop."], PAUSE, "complete_bare_stop", PAUSE),
            ("Stop.", state(playing=True), ["Shop."], [], "asr_uncertain", None),
            ("Pause the music.", state(), ["Pause the music."], PAUSE, "music", None),
            ("Set a timer.", state(), ["Set a time."], [], "asr_uncertain", None),
            ("Why is the sky blue?", state(), ["Why is the sky glue?"], [], "no_command", None),
        ):
            with self.subTest(text=text, alternatives=alternatives):
                got = route(text, found, alternatives=alternatives)
                self.assertEqual(got, (actions, reason, stop))

    def test_the_second_part_of_a_sentence(self):
        for done, actions, reason in (
            ([], TIMER, "timer"),
            (PAUSE, TIMER, "timer"),  # pausing is harmless to repeat (immediate_actions)
            (TIMER, [], "continued_after_action"),  # a second timer would be made
        ):
            with self.subTest(done=done):
                self.assertEqual(
                    route("Set a timer.", carry={"text": "Wait", "done": done}), (actions, reason, None)
                )

    def test_a_lone_no_that_took_a_request_back(self):
        # Silence, as after a stop with nothing to stop, whatever plays or claims the request.
        for text in ("No.", "No. No."):
            with self.subTest(text=text):
                self.assertEqual(route(text, taken_back=True), ([], "taken_back", []))
        got = Router(Rules()).route("No.", state(playing=True), Lane(reason="cooking"), True, taken_back=True)
        self.assertEqual((got.stop, got.lane, got.custom), ([], Lane(), False))
        # More words are a request; a lone "no" that took nothing back is one too.
        self.assertEqual(route("No, make it ten minutes.", taken_back=True), ([], "no_command", None))
        self.assertEqual(route("No."), ([], "no_command", None))

    def test_the_rules_time_is_kept(self):
        got = Router(Rules()).route("Set a timer.", state(), Lane(), False, alternatives=["Set a time."])
        self.assertEqual(got.decision.duration_ms, 3)


class LoneStopTests(unittest.TestCase):
    def test_other_words_are_not_a_stop(self):
        self.assertIsNone(Router(Rules()).lone_stop("Stop the music.", state(playing=True)))


if __name__ == "__main__":
    unittest.main()
