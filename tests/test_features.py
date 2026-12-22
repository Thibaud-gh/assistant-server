"""A feature of one's own: the README's example, as it is written there, from the planner's
command to a whole request; and how several features share one request. No model, no account."""

from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
import uuid

from assistant_server import Assistant, Feature
from assistant_server.config import Config
from assistant_server.planner.actions import CATALOG
from assistant_server.planner.claude_cli import ClaudeCLIPlanner, Key
from assistant_server.services import services
from assistant_server.session import TurnSession
from assistant_server.testing import Commands, Voice
from assistant_server.turn import AssistantTurn, Lane

ROOT = Path(__file__).resolve().parents[1]


def example(document, title):
    """The first Python block after `title` in a document."""
    text = (ROOT / document).read_text().split(title, 1)[1]
    return re.search(r"```python\n(.*?)```", text, re.S)[1]


class Engine(TurnSession):
    """A device's session that only keeps what it is told."""

    recording = None

    def __init__(self):
        self.spoken = []
        self.gateway = types.SimpleNamespace(dispatch=self.dispatch)

    def dispatch(self, request):
        known = request["action"] == "skills.state"
        return {"status": "completed" if known else "unavailable", "state": {}}

    def event(self, *args, **kwargs):
        return True

    def offer_listening(self, *args):
        pass

    def stream_speech(self, chunks, *args, **kwargs):
        self.spoken.extend(chunks)


class FeatureTestCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = Config(Path(folder.name))
        sets, sections = CATALOG.sets, CATALOG.sections
        self.addCleanup(setattr, CATALOG, "sets", sets)
        self.addCleanup(setattr, CATALOG, "sections", sections)

    def ask(self, features, text, plan):
        """One request the planner answers with `plan`: (what the planner was told, the turn)."""
        told = {}

        def ask(text, state, cancel, progress=None, timeout=50):
            told.update(state)
            return {"actions": [], "memory_updates": [], **plan}, {}

        planner = types.SimpleNamespace(ask=ask)
        assistant = Assistant(planner, [Commands()], tts=Voice(), config=self.config, features=features)
        turn = AssistantTurn(assistant, Engine(), str(uuid.uuid4()))
        turn.run(text)
        return told, turn


class ExampleTests(FeatureTestCase):
    def test_the_readme_s_feature_is_offered_told_and_carried_out(self):
        names = {}
        exec(example("README.md", "## Add a feature"), names)
        lamp = names["assistant"].features[-1]
        self.assertEqual(names["assistant"].features[:-1], list(services()))
        planner = ClaudeCLIPlanner(
            directory=self.config.planner, config=self.config, features=names["assistant"].features
        )
        command = " ".join(planner._command(planner.setup(Key())))
        self.assertIn("Turn the desk lamp on or off", command)
        self.assertIn('"enum": ["lamp.set"]', command)
        plan = {"speech": "There you are.", "actions": [{"action": "lamp.set", "arguments": {"on": True}}]}
        told, turn = self.ask([lamp], "It's dark in here", plan)
        self.assertEqual(told["lamp"], "off")
        self.assertIs(lamp.on, True)
        self.assertEqual([record["status"] for record in turn.action_records], ["completed"])
        self.assertEqual(turn.assistant.tts.said, ["There you are."])

    def test_the_service_of_ones_own_runs_in_the_tool_server_the_planner_starts(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        (Path(folder.name) / "ferry.py").write_text(example("docs/services.md", "## A service of your own"))
        sys.path.insert(0, folder.name)
        self.addCleanup(sys.path.remove, folder.name)
        import ferry

        planner = ClaudeCLIPlanner(
            directory=self.config.planner, config=self.config, features=[ferry.Ferry()]
        )
        self.assertIn(ferry.Ferry.missing, " ".join(planner._command(planner.setup(Key()))))
        (self.config.planner / "ferry.key").write_text("k")
        self.assertIn("mcp__services", planner._command(planner.setup(Key())))
        server = planner.tool_servers()["services"]
        call = '{"id": 1, "method": "tools/call", "params": {"name": "next_ferry", "arguments": {}}}\n'
        done = subprocess.run(
            [server["command"], *server["args"]],
            input=call,
            env={**os.environ, **server["env"]},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertIn("09:10", done.stdout, done.stderr)

    def test_a_feature_with_tools_in_the_script_itself_is_refused_at_start(self):
        kind = type("Here", (Feature,), {"tools": ({"name": "here"},), "__module__": "__main__"})
        planner = ClaudeCLIPlanner(directory=self.config.planner, config=self.config, features=[kind()])
        with self.assertRaisesRegex(ValueError, "in a module"):
            planner.tool_servers()


class SeveralFeaturesTests(FeatureTestCase):
    def test_claims_on_one_request_add_up(self):
        plan = {"speech": "Done.", "actions": []}
        claims = [
            Lane(reason="first", stop=False),
            None,
            Lane(reason="second", label="Second", plan=plan, planner="second.own", fixed_tools=False),
            Lane(plan={"speech": "Late."}, planner="late", note="Late"),
        ]
        lane = Lane()
        for claim in claims:
            lane = lane.join(claim)
        self.assertEqual(lane, Lane("first", "Second", False, False, plan, "second.own", None))

    def test_a_feature_not_ready_is_not_offered(self):
        class Shed(Feature):
            name = "shed"
            actions = {"shed.open": {"description": "Open the shed", "arguments_schema": {"properties": {}}}}
            section = ("Shed", 5)

            def ready(self, setup):
                return setup.mode == "garden"

            def instructions(self):
                return "The shed is at the back."

        planner = ClaudeCLIPlanner(directory=self.config.planner, config=self.config, features=[Shed()])
        self.assertNotIn("shed", " ".join(planner._command(planner.setup(Key()))))
        command = " ".join(planner._command(planner.setup(Key(mode="garden"))))
        for told in ("Open the shed", "The shed is at the back.", "shed.open"):
            self.assertIn(told, command)


if __name__ == "__main__":
    unittest.main()
