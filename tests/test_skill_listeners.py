"""A hand-written skill's listener (skills.listeners, turn.listening).

The built-in numbers listener on hearings like those of a sums game played aloud, a
streaming hearing taken before any plan, one value a request, the request then planned in
silence, a skill's own listener file installed from the command line only, and a listener
that fails leaving the request to the usual path.
"""

from pathlib import Path
import sys
import threading
import time
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from assistant_server import Assistant  # noqa: E402
from assistant_server.config import Config  # noqa: E402
from assistant_server.skills import install as installer  # noqa: E402
from assistant_server.skills.listeners import Hearing, answer_number, numbers, settled  # noqa: E402
from assistant_server.skills.store import SkillStore  # noqa: E402
from assistant_server.testing import Planner  # noqa: E402
from assistant_server.turn.planning import Planning  # noqa: E402
from assistant_server.turn.speculative import SpeculativeTurn  # noqa: E402
from test_skill_hearing import GAME, OPEN, HeardSession, routed  # noqa: E402

OWN = """
def hear(hearing):
    words = hearing.text.lower().strip(" .!?")
    if words in ("red", "blue") and hearing.data.get("asking"):
        return {"colour": words, "who": hearing.speaker}
    return None
"""


def streaming(text, primary=False, at_end=False, final=False):
    return Hearing(text, "qwen" if primary else "nemotron", primary, final, at_end)


class NumbersTests(unittest.TestCase):
    def test_a_short_answer_holds_a_number_in_its_first_two_words(self):
        for text, number in (
            ("Nine.", 9),
            ("But nine.", 9),
            ("So thirteen", 13),
            ("Twenty-three.", 23),
            ("Five. Fifteen. Fifteen.", 5),
            ("Sixteen. Sixteen.", 16),
            ("For.", 4),
        ):
            self.assertEqual(answer_number(text), number, text)
        for text in (
            "How can you do the shampoo bowl play? You haven't done for two.",
            "Do not ask zero, please.",
            "No.",
            "That.",
            "Wait for it.",
        ):
            self.assertIsNone(answer_number(text), text)

    def test_a_streaming_number_is_taken_once_it_cannot_grow(self):
        for text in ("Six", "Four", "Twenty", "Twenty th", "Seven", "Eight", "Nine"):
            self.assertFalse(settled(text), text)
        for text in (
            "Sixteen",
            "Five",
            "Twelve",
            "Three",
            "Eleven",
            "Twenty three",
            "Four fourteen",
            "Six please",
        ):
            self.assertTrue(settled(text), text)

    def test_the_main_recogniser_counts_at_an_end_of_speech(self):
        # Between ends of speech its hearing is remade every second: "Fifty." for fifteen.
        self.assertIsNone(numbers(streaming("Fifty.", primary=True)))
        self.assertEqual(numbers(streaming("Fifteen.", primary=True, at_end=True)), 15)
        self.assertEqual(numbers(streaming("Fifteen.", primary=True, final=True)), 15)
        # The second recogniser streams word by word: settled is enough.
        self.assertIsNone(numbers(streaming("Twenty")))
        self.assertEqual(numbers(streaming("Twenty three")), 23)
        self.assertEqual(numbers(streaming("Sixteen")), 16)
        self.assertIsNone(numbers(streaming("Can you stop", at_end=True)))


class Store:
    def __init__(self, hear, data=None):
        self.found = ("Sum Drop", hear, data or {})

    def listener(self):
        return self.found


class Session(HeardSession):
    recording = None

    def event(self, *args, **kwargs):
        return True


def speculative(hear, data=None, hearing=True):
    assistant = Assistant(planner=Planner({}))
    assistant.custom_skills = Store(hear, data)
    session = Session(hearing)
    turn = SpeculativeTurn(assistant, session, "t1")
    return assistant, session, turn


def partial(text, model="nemotron", samples=16000, **extra):
    return dict(
        {"model": model, "text": text, "final": False, "error": False, "audio_samples": samples}, **extra
    )


class StreamingTests(unittest.TestCase):
    def test_a_settled_number_goes_to_the_page_before_any_end_of_speech(self):
        assistant, session, turn = speculative(numbers)
        self.addCleanup(assistant.close)
        for text in ("S", "Sixt", "Sixteen"):
            turn.result(partial(text, samples=61120))
        self.assertEqual(session.heard, [("Sum Drop", 16, "Sixteen", "t1")])
        self.assertEqual(session.heard_ms, [3820])
        # Later hearings of the same request give nothing more.
        turn.result(partial("Sixteen sixteen", samples=129920))
        turn.result(partial("Sixteen. Sixteen.", model="qwen", samples=140288, endpoint_revision=7))
        self.assertEqual(len(session.heard), 1)
        # The plan for its words is silent: the page has its answer.
        attempt = planning_turn()
        attempt.root = turn
        self.assertEqual(
            Planning(attempt).plan("Sixteen. Sixteen.", dict(OPEN), routed()), {"speech": "", "actions": []}
        )
        self.assertEqual(attempt.assistant.asked, [])

    def test_the_main_recogniser_between_ends_of_speech_waits(self):
        assistant, session, turn = speculative(numbers)
        self.addCleanup(assistant.close)
        turn.result(partial("Fifty.", model="qwen", endpoint_revision=0))
        self.assertEqual(session.heard, [])
        turn.result(partial("Fifteen.", model="qwen", samples=22080, endpoint_revision=1))
        self.assertEqual([h[1] for h in session.heard], [15])

    def test_room_talk_and_a_device_without_heard_values_take_nothing(self):
        assistant, session, turn = speculative(numbers)
        self.addCleanup(assistant.close)
        turn.result(
            partial(
                "How can you do the shampoo bowl play? You haven't done for two.",
                model="qwen",
                endpoint_revision=1,
            )
        )
        self.assertEqual(session.heard, [])
        assistant, session, turn = speculative(numbers, hearing=False)
        self.addCleanup(assistant.close)
        turn.result(partial("Sixteen"))
        self.assertEqual(session.heard, [])

    def test_a_listener_that_fails_leaves_the_request_to_the_usual_path(self):
        def broken(hearing):
            raise RuntimeError("bug in the skill")

        assistant, session, turn = speculative(broken)
        self.addCleanup(assistant.close)
        turn.result(partial("Sixteen"))
        self.assertEqual(
            (session.heard, turn.heard_value if hasattr(turn, "heard_value") else None), ([], None)
        )

    def test_a_listener_sees_the_data_and_its_value_may_be_any_small_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "colours.py"
            path.write_text(OWN)
            from assistant_server.skills.listeners import load

            hear = load(path)
        assistant, session, turn = speculative(hear, {"asking": True})
        self.addCleanup(assistant.close)
        turn.result(partial("Blue.", model="qwen", endpoint_revision=1))
        self.assertEqual(session.heard[0][1], {"colour": "blue", "who": None})


class Ending(Session):
    """A device that commits a capture when asked, and records what happens to it."""

    ready_response = True

    def __init__(self):
        super().__init__(True)
        self.committed = threading.Event()
        self.events = []

    def commit_input(self, owner, cancelled=None):
        self.committed.set()

    def event(self, name, *args, **kwargs):
        self.events.append(name)
        return True


class EndingTests(unittest.TestCase):
    """A request whose value was taken ends at its end of speech, not when a plan finally runs."""

    def turn(self):
        assistant = Assistant(planner=Planner({}))
        assistant.custom_skills = Store(numbers)
        session = Ending()
        turn = SpeculativeTurn(assistant, session, "t1")
        self.addCleanup(assistant.close)
        return assistant, session, turn

    def test_the_main_recogniser_stalled_the_second_heard_it(self):
        # 13 Dec, 17 - 1: the second recogniser heard "Sixteen" at +2.0 s while the main one
        # was stuck for 13 s; ends of speech were proposed at +2.1, +4.6 and +7.0 s.
        assistant, session, turn = self.turn()
        turn.endpoint()
        turn.resume()
        turn.result(partial("Sixteen", samples=32000))
        self.assertEqual([h[1] for h in session.heard], [16])
        self.assertFalse(session.committed.is_set(), "still speaking: nothing ends yet")
        proposed = time.perf_counter()
        turn.endpoint()
        self.assertTrue(session.committed.wait(2), "the capture is closed at that end of speech")
        took = time.perf_counter() - proposed
        self.assertLess(took, 0.5)
        self.assertTrue(turn.active.taken_ending)
        self.assertEqual(assistant.planner.asked, [])
        # The main recogniser's words, much later, change nothing.
        turn.result(
            partial("Sixteen. Sixteen.", model="qwen", samples=140480, endpoint_revision=turn.revision)
        )
        turn.end_audio()
        turn.result(dict(partial("Sixteen. Sixteen.", model="qwen", samples=140480), final=True))
        self.assertTrue(turn.finished.wait(2))
        self.assertEqual(len(session.heard), 1)
        self.assertEqual(assistant.planner.asked, [])

    def test_taken_at_an_end_of_speech_it_ends_at_once(self):
        assistant, session, turn = self.turn()
        turn.endpoint()
        turn.result(partial("Fifteen.", model="qwen", samples=22080, endpoint_revision=turn.revision))
        self.assertTrue(session.committed.wait(2))
        self.assertEqual([h[1] for h in session.heard], [15])

    def test_taken_then_the_device_ends_the_audio(self):
        assistant, session, turn = self.turn()
        turn.result(partial("Sixteen"))
        turn.end_audio()
        self.assertTrue(session.committed.wait(2))

    def test_nothing_taken_waits_for_the_words_as_before(self):
        assistant, session, turn = self.turn()
        turn.result(partial("Start a new game"))
        turn.endpoint()
        self.assertFalse(session.committed.wait(0.3))
        self.assertIsNone(turn.active)


def planning_turn():
    import test_turn_planning as stand_ins

    return stand_ins.Turn()


class OwnListenerTests(unittest.TestCase):
    def test_installed_from_the_command_line_only_and_used_while_the_skill_is_open(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Config(Path(folder))
            profile = config.custom_skills / "default"
            own = Path(folder) / "listener.py"
            own.write_text(OWN)
            plain = {k: v for k, v in GAME.items() if k != "hears"}
            installer.main(["--data", folder, "--listener", str(own), _write(folder, plain)])
            self.assertTrue((profile / "listeners" / "sum-drop.py").exists())
            store = SkillStore(config.custom_skills)
            self.assertIsNone(store.listener(), "nothing while the skill is closed")
            store.open_from_screen("Sum Drop")
            name, hear, data = store.listener()
            self.assertEqual((name, data), ("Sum Drop", {"best": 0}))
            self.assertEqual(
                hear(Hearing("Red", "qwen", True, True, True, data={"asking": True}))["colour"], "red"
            )
            # A skill that only hears numbers gets the built-in listener.
            installer.install(dict(GAME, name="Other"), profile)
            store.open_from_screen("Other")
            self.assertIs(store.listener()[1], numbers)
            # A file without hear() is refused, and nothing is written.
            bad = Path(folder) / "bad.py"
            bad.write_text("x = 1\n")
            with self.assertRaises(ValueError):
                installer.install(dict(GAME, name="Third"), profile, listener=bad)
            self.assertFalse((profile / "listeners" / "third.py").exists())
            self.assertFalse((profile / "skills" / "third.json").exists())

    def test_the_store_never_writes_a_listener(self):
        source = (Path(installer.__file__).with_name("store.py")).read_text()
        self.assertNotIn(
            "write_text", source[source.index("    def listener(self):") :].split("\n    def ")[0]
        )


def _write(folder, skill):
    import json

    path = Path(folder) / "skill.json"
    path.write_text(json.dumps(skill))
    return str(path)


if __name__ == "__main__":
    unittest.main()
