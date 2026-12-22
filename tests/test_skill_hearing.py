"""A hand-written skill that hears numbers and says lines (skills.hearing).

The number in a hearing, the fields' checks, installing such a skill, a number handed to
the page instead of the planner (Planning.heard) with no settling after it (Reply), and the
whole path through a DeviceSession with the stand-in models: the page gets the number, the
planner and the voice are never asked, the device listens on, and words with no number
still reach the planner.
"""

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from assistant_server import Assistant, DeviceSession  # noqa: E402
from assistant_server.config import Config  # noqa: E402
from assistant_server.rules import Decision, default_rules  # noqa: E402
from assistant_server.session import TurnSession  # noqa: E402
from assistant_server.skills import install as installer  # noqa: E402
from assistant_server.skills.hearing import check, first_number  # noqa: E402
from assistant_server.skills.pages import page  # noqa: E402
from assistant_server.skills.store import SkillStore  # noqa: E402
from assistant_server.testing import (  # noqa: E402
    QUIET,
    Commands,
    Endpoint,
    Judge,
    Planner,
    Recogniser,
    Rules,
    Speaker,
    Voice,
    speech,
    wait,
)
from assistant_server.turn import limits  # noqa: E402
from assistant_server.turn.planning import Answer, Planning  # noqa: E402
from assistant_server.turn.reply import Reply  # noqa: E402
from assistant_server.turn.router import Lane, Route  # noqa: E402
import test_turn_planning as planning_stand_ins  # noqa: E402

GAME = {
    "name": "Sum Drop",
    "description": "Say the answer to the sum.",
    "triggers": ["sum drop"],
    "instructions": "A sums game. New game: new_game.",
    "html": "<div id=s></div><script>window.render=function(d){s.textContent=d.best}</script>",
    "data": {"best": 0},
    "interactive": True,
    "hears": ["numbers"],
    "lines": {"great": "Great!", "no_7": "No, it's seven."},
}


class FirstNumberTests(unittest.TestCase):
    def test_digits_and_words_up_to_twenty(self):
        words = (
            "zero one two three four five six seven eight nine ten eleven twelve thirteen "
            "fourteen fifteen sixteen seventeen eighteen nineteen twenty"
        ).split()
        for value, word in enumerate(words):
            self.assertEqual(first_number(word.title() + "."), value, word)
            self.assertEqual(first_number(str(value) + "."), value)

    def test_the_first_number_wins(self):
        self.assertEqual(first_number("Seven. No, eight."), 7)
        self.assertEqual(first_number("Is it 12 or 13?"), 12)
        self.assertEqual(first_number("I think it's fourteen"), 14)
        self.assertEqual(first_number("Um, six?"), 6)

    def test_a_number_is_read_whole(self):
        self.assertEqual(first_number("Fourteen."), 14, "not four")
        self.assertEqual(first_number("Twenty one."), 21, "not twenty")
        self.assertEqual(first_number("twenty-three"), 23)
        self.assertEqual(first_number("Thirty."), 30)
        self.assertEqual(first_number("One hundred and five."), 105)
        self.assertEqual(first_number("A hundred."), 100)
        self.assertEqual(first_number("21"), 21)

    def test_a_number_said_alone_and_written_as_a_word_that_sounds_the_same(self):
        self.assertEqual(first_number("For."), 4)
        self.assertEqual(first_number("Too!"), 2)
        self.assertEqual(first_number("Ate."), 8)
        self.assertIsNone(first_number("Talk to me."), "only when it is the whole hearing")
        self.assertIsNone(first_number("Wait for it."))

    def test_no_number(self):
        for text in ("Start a new game.", "Close it.", "Stop.", "What?", "", "Someone is at the door."):
            self.assertIsNone(first_number(text), text)


class CheckTests(unittest.TestCase):
    def test_what_a_skill_may_hear_and_say(self):
        check(dict(GAME))
        check({"name": "Plain"})
        for bad in (
            {"hears": ["letters"]},
            {"hears": "numbers"},
            {"lines": {"Great": "Great!"}},
            {"lines": {"great": ""}},
            {"lines": {"great": "x" * 121}},
            {"lines": {"n%d" % i: "x" for i in range(65)}},
        ):
            with self.assertRaises(ValueError, msg=bad):
                check(bad)

    def test_the_page_offers_say_listen_and_tells_what_is_heard(self):
        html = page(GAME["html"])
        for name in (
            "say:function",
            "listen:function",
            "__assistantHeard",
            "__assistantHearing",
            "__assistantSaid",
        ):
            self.assertIn(name, html)


class InstallTests(unittest.TestCase):
    def test_installed_checked_with_a_backup_and_kept_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            store_folder = Path(folder) / "default"
            path = installer.install(
                dict(GAME, data={"best": 0, "lives": 3}), store_folder, clock=lambda: 100
            )
            self.assertEqual(path.name, "sum-drop.json")
            saved = json.loads(path.read_text())
            saved["data"]["best"] = 9
            path.write_text(json.dumps(saved))
            installer.install(GAME, store_folder, keep=["best", "absent"], clock=lambda: 200)
            again = json.loads(path.read_text())
            self.assertEqual(
                (again["data"], again["hears"], again["lines"]), ({"best": 9}, ["numbers"], GAME["lines"])
            )
            backup = store_folder / installer.BACKUP / "sum-drop-200.json"
            self.assertEqual(json.loads(backup.read_text())["data"]["best"], 9)
            store = SkillStore(folder)
            store.open_from_screen("Sum Drop")
            self.assertIsNotNone(store.listener())
            self.assertTrue(store.conversing(), "an interactive skill keeps the long window")
            with self.assertRaises(ValueError):
                installer.install(dict(GAME, hears=["letters"]), store_folder)
            with self.assertRaises(ValueError):
                installer.install(dict(GAME, html="<iframe src=//x></iframe>" + "x" * 20), store_folder)

    def test_a_plain_skill_hears_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            installer.install(
                {k: v for k, v in GAME.items() if k not in ("hears", "lines")}, Path(folder) / "default"
            )
            store = SkillStore(folder)
            self.assertIsNone(store.listener())
            store.open_from_screen("Sum Drop")
            self.assertIsNone(store.listener())


class HeardSession(TurnSession):
    def __init__(self, hearing=True):
        self.skill_hearing = hearing
        self.heard = []
        self.heard_ms = []

    def skill_heard(self, name, number, words, owner=None, ms=None):
        self.heard.append((name, number, words, owner))
        self.heard_ms.append(ms)


def turn_for(hears=("numbers",), hearing=True):
    from assistant_server.skills.listeners import BUILT_IN

    turn = planning_stand_ins.Turn()
    hear = next((BUILT_IN[h] for h in hears), None)
    turn.assistant.custom_skills = SimpleNamespace(listener=lambda: ("Sum Drop", hear, {}) if hear else None)
    turn.session = HeardSession(hearing)
    return turn


OPEN = {"custom_skill": {"status": "open", "revision": 3, "open": "Sum Drop"}}


def routed():
    return Route(Decision(reason="custom_skill"), None, Lane(), True)


class PlanningTests(unittest.TestCase):
    def test_a_number_goes_to_the_page_and_nothing_is_planned_or_said(self):
        turn = turn_for()
        plan = Planning(turn).plan("Twelve.", dict(OPEN), routed())
        self.assertEqual(plan, {"speech": "", "actions": []})
        self.assertEqual(turn.session.heard, [("Sum Drop", 12, "Twelve.", "t1")])
        self.assertEqual(
            (turn.route, turn.metrics["planner"], turn.heard_only), ("fast", "skill.heard", True)
        )
        self.assertEqual(turn.assistant.asked, [])
        self.assertIn("skill.heard", turn.marks)

    def test_the_first_number_of_the_turn_is_the_only_one(self):
        root = turn_for()
        attempt = turn_for()
        attempt.root, attempt.session = root, root.session
        Planning(root).plan("Seven.", dict(OPEN), routed())
        # The same turn heard again (more words, a different final transcript): silent.
        plan = Planning(attempt).plan("Seventeen.", dict(OPEN), routed())
        again = Planning(attempt).plan("What?", dict(OPEN), routed())
        self.assertEqual((plan, again), ({"speech": "", "actions": []},) * 2)
        self.assertEqual([h[1] for h in root.session.heard], [7])
        self.assertEqual(attempt.assistant.asked, [])

    def test_words_without_a_number_are_planned(self):
        turn = turn_for()
        Planning(turn).plan("Start a new game.", dict(OPEN), routed())
        self.assertEqual((turn.session.heard, len(turn.assistant.asked)), ([], 1))

    def test_nothing_changes_unless_the_open_skill_hears_and_the_device_takes_numbers(self):
        for turn, state in (
            (turn_for(hears=()), dict(OPEN)),
            (turn_for(hearing=False), dict(OPEN)),
            (turn_for(), {"custom_skill": {"status": "closed", "revision": 3}}),
        ):
            Planning(turn).plan("Twelve.", state, routed())
            self.assertEqual((turn.session.heard, len(turn.assistant.asked)), ([], 1))
        plain = planning_stand_ins.Turn()
        plain.session = TurnSession()
        Planning(plain).plan("Twelve.", dict(OPEN), routed())
        self.assertEqual(len(plain.assistant.asked), 1, "a session that knows nothing of numbers")

    def test_a_device_command_said_in_full_stays_a_rule(self):
        turn = turn_for()
        volume = [{"action": "music.volume", "arguments": {"level": 5}}]
        Planning(turn).plan("Volume five.", dict(OPEN), Route(Decision(volume, "music"), None, Lane(), True))
        self.assertEqual(turn.session.heard, [])


class NoSettleTests(unittest.TestCase):
    def test_a_heard_number_ends_its_turn_at_once(self):
        import test_turn_reply as reply_stand_ins

        turn = reply_stand_ins.Turn(conversing=True)
        turn.early, turn.heard_only = True, True
        settled = []
        turn.wait_settled = lambda: settled.append(True)
        now = time.perf_counter()
        Reply(turn).speak(
            Answer("Twelve.", {}, True, {"speech": "", "actions": []}, now, True, committed_at=now)
        )
        self.assertEqual((settled, turn.session.streams, turn.listen_ms), ([], [], limits.BUILDER_QUIET_MS))
        # Any other early answer still waits for its request to settle.
        del turn.heard_only
        Reply(turn).speak(
            Answer("Pause.", {}, False, {"speech": "", "actions": []}, now, True, committed_at=now)
        )
        self.assertEqual(settled, [True])


class WholePathTests(unittest.TestCase):
    """A DeviceSession with heard=, the skill open, the stand-in recogniser and planner."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        config = Config(Path(folder.name))
        installer.install(GAME, config.custom_skills / "default")
        self.planner = Planner({"Start a new game.": ("Here we go!", False)})
        self.voice = Voice()
        self.errors = []

        def log(event, **fields):
            if event == "assistant.error":
                self.errors.append(fields)

        self.assistant = Assistant(
            planner=self.planner,
            rules=[Commands(), *default_rules()],
            tts=self.voice,
            config=config,
            log=log,
        )
        self.assistant.custom_skills.open_from_screen("Sum Drop")
        self.heard, self.events, self.screens = [], [], []
        Endpoint.made = []
        self.session = DeviceSession(
            self.assistant,
            play=Speaker().write,
            asr=Recogniser(["Twelve.", "Seven, no, eight.", "Start a new game."]),
            endpoint=(Endpoint, Rules),
            on_event=self.events.append,
            screen=self.screens.append,
            heard=lambda name, number, words: self.heard.append((name, number, words)),
            log=log,
        )
        self.assistant.judge_factory = self.assistant.barge_judge_factory = lambda: Judge("continue")
        self.addCleanup(self.assistant.close)
        self.addCleanup(self.session.close)

    def say(self, frames, level=3000):
        self.session.feed(speech(frames, level))
        self.session.idle()

    def ended(self):
        return [e for e in self.events if e["event"] == "turn.ended"]

    def test_numbers_to_the_page_then_words_to_the_planner(self):
        self.session.start_turn("button")
        self.say(30)
        self.say(12, QUIET)
        self.assertTrue(wait(lambda: len(self.ended()) == 1, 10), self.errors)
        self.assertEqual(self.heard, [("Sum Drop", 12, "Twelve.")])
        self.assertEqual((self.planner.asked, self.voice.said), ([], []))
        # The device listens on, as long as for any interactive skill.
        self.assertEqual(self.ended()[0]["listen_ms"], limits.BUILDER_QUIET_MS)
        # The next answer needs no wake word and is a request of its own.
        self.assertTrue(wait(lambda: self.session.engine.capture.window, 5), self.errors)
        self.say(20)
        self.say(12, QUIET)
        self.assertTrue(wait(lambda: len(self.ended()) == 2, 10), self.errors)
        self.assertEqual(self.heard[1], ("Sum Drop", 7, "Seven, no, eight."))
        self.assertEqual(self.planner.asked, [])
        # Words without a number take the ordinary path.
        self.assertTrue(wait(lambda: self.session.engine.capture.window, 5), self.errors)
        self.say(20)
        self.say(12, QUIET)
        self.assertTrue(wait(lambda: len(self.ended()) == 3, 10), self.errors)
        self.assertEqual([a[0] for a in self.planner.asked], ["Start a new game."])
        self.assertEqual(self.voice.said, ["Here we go!"])
        self.assertEqual(len(self.heard), 2)
        self.assertEqual(self.errors, [])

    def test_a_session_without_heard_plans_the_number(self):
        self.session.engine.skill_hearing = False
        self.planner.answers["Twelve."] = ("Twelve what?", False)
        self.session.start_turn("button")
        self.say(30)
        self.say(12, QUIET)
        self.assertTrue(wait(lambda: len(self.ended()) == 1, 10), self.errors)
        self.assertEqual((self.heard, [a[0] for a in self.planner.asked]), ([], ["Twelve."]))


if __name__ == "__main__":
    unittest.main()
