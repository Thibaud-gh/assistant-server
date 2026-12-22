"""An early answer the final transcript does not bear out: what was done for the words heard
first is corrected once, never refused and never repeated. Whole turns, on stand-ins."""

from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
import uuid

from assistant_server import Assistant, DeviceSession
from assistant_server.config import Config
from assistant_server.devices import ScriptedRecogniser
from assistant_server.planner.actions import CATALOG, ActionSet
from assistant_server.rules import Decision
from assistant_server.services.music import ACTIONS
from assistant_server.session import TurnSession
from assistant_server.testing import QUIET, Endpoint, Judge, Planner, Rules, Voice, speech, wait
from assistant_server.turn import AssistantTurn

PERCENT = {"Volume fifteen.": 15, "Volume at fifteen.": 15, "Volume fifty.": 50}


class Commands:
    def classify(self, text, state):
        percent = PERCENT.get(text)
        return Decision(
            [{"action": "music.volume", "arguments": {"percent": percent}}] if percent else [], "rule"
        )


class Asked(Planner):
    """Keeps what each request came with."""

    def ask(self, text, state, *args, **kw):
        self.corrected = state.get("request_corrected")
        return super().ask(text, state, *args, **kw)


class LateFinal(ScriptedRecogniser):
    """The final transcript comes once `ready()` is true: after the early answer acted."""

    def __init__(self, hypotheses, ready):
        super().__init__(hypotheses)
        self.ready = ready

    def begin(self, owner, publish, complete):
        turn = super().begin(owner, publish, complete)
        finish = turn.finish
        turn.finish = lambda limit=None: threading.Thread(
            target=lambda: wait(self.ready) and finish(limit), daemon=True
        ).start()
        return turn


class CorrectedRequestTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, CATALOG, "sets", list(CATALOG.sets))
        CATALOG.sets = [s for s in CATALOG.sets if s.name != "device"]
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.planner = Asked({"Volume of the box?": ("Four litres.", False)})
        self.assistant = Assistant(
            planner=self.planner, rules=[Commands()], tts=Voice(), config=Config(Path(folder.name))
        )
        self.assistant.immediate_actions = frozenset({"music.volume"})
        self.assistant.judge_factory = lambda: Judge("continue")
        self.addCleanup(self.assistant.close)

    def hear(self, first, final):
        """A request heard as `first` at its end, then as `final` once its capture closed."""
        performed, ended = [], []
        volume = next(a for a in ACTIONS if a["name"] == "music.volume")
        session = DeviceSession(
            self.assistant,
            play=lambda pcm: None,
            asr=LateFinal(
                [
                    [
                        {"model": "qwen", "text": first, "audio_samples": 9600},
                        {"model": "qwen", "text": final, "final": True},
                    ]
                ],
                ready=lambda: performed,
            ),
            endpoint=(Endpoint, Rules),
            actions=[volume],
            perform=lambda action, arguments: performed.append(arguments["percent"]),
            on_event=lambda event: ended.append(event) if event["event"] == "turn.ended" else None,
        )
        self.addCleanup(session.close)
        session.start_turn()
        session.feed(speech(30))
        session.feed(speech(12, QUIET))
        self.assertTrue(wait(lambda: ended, 10))
        return performed

    def test_another_value_is_set_after_the_first(self):
        self.assertEqual(self.hear("Volume fifteen.", "Volume fifty."), [15, 50])

    def test_the_same_action_is_not_carried_out_twice(self):
        self.assertEqual(self.hear("Volume fifteen.", "Volume at fifteen."), [15])

    def test_the_planner_is_told_what_was_done(self):
        self.assertEqual(self.hear("Volume fifteen.", "Volume of the box?"), [15])
        self.assertEqual(
            self.planner.corrected,
            {
                "first_heard": "Volume fifteen.",
                "already_done": [{"action": "music.volume", "arguments": {"percent": 15}}],
            },
        )

    def test_a_correction_has_an_id_of_its_own_and_a_repetition_has_not(self):
        CATALOG.register(ActionSet("device", {a["name"]: a for a in ACTIONS}))
        requests = []
        session = TurnSession()
        session.event = lambda *args, **kw: True
        session.gateway = SimpleNamespace(dispatch=lambda r: requests.append(r) or {"status": "completed"})
        owner = str(uuid.uuid4())
        for percent in (15, 50, 15):
            AssistantTurn(self.assistant, session, owner).dispatch("music.volume", {"percent": percent}, 0)
        first, corrected, again = [r["request_id"] for r in requests]
        self.assertNotEqual(first, corrected)
        self.assertEqual(first, again)


if __name__ == "__main__":
    unittest.main()
