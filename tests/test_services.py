"""Services a person connects with their own account: what the planner is offered when one
is set up, the sentence it is told to say when one is not, and the services' tool server.
Fake services and a fake `claude` command: no account, no network, no model."""

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from assistant_server import services
from assistant_server.config import Config
from assistant_server.features import Feature, Setup
from assistant_server.planner import claude_cli
from assistant_server.planner.actions import CATALOG, ActionSet
from assistant_server.services import tools as tool_server


class Agenda(Feature):
    name = "agenda"
    title = "Agenda"
    needs = "the user's agenda"
    missing = "The agenda isn't connected yet: connect Agenda in your Claude account."
    connector = "Agenda"
    reads = ("list_items",)
    writes = ("delete_item",)

    def note(self, setup):
        return "\nAgenda: read it with list_items."

    def check_call(self, tool, arguments, setup):
        if arguments.get("folder") == "private":
            raise RuntimeError("Folder outside the choice")


class Ferry(Feature):
    name = "ferry"
    title = "Ferry times"
    needs = "ferry crossings"
    missing = "Ferry times aren't set up yet: add the ferry key to the data folder."
    tools = ({"name": "ferry_times", "description": "Ferry times.", "inputSchema": {"type": "object"}},)

    def ready(self, setup):
        return (setup.config.planner / "ferry.key").exists()

    def call(self, tool, arguments, setup):
        if arguments.get("port") == "nowhere":
            raise ValueError("Unknown port")
        if arguments.get("port") == "down":
            raise OSError("https://ferry.example/?key=SECRET refused")
        return {"next": "09:10", "port": arguments.get("port")}


class Records(Feature):
    name = "records"
    title = "Records"
    needs = "playing a record"
    missing = "Records aren't connected yet: connect Records in your Claude account."
    connector = "Records"
    reads = ("search",)
    device_action = "records.play"

    def finish(self, plan, state, results, extras):
        found = "".join(str(call["result"]) for call in results)
        for action in plan["actions"]:
            if action["action"] == "records.play" and action["arguments"]["id"] not in found:
                raise ValueError("A record played must come from this request's search")
        return plan


AGENDA, FERRY, RECORDS = Agenda(), Ferry(), Records()


class ServicesTestCase(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.config = Config(Path(self.folder.name))
        self.config.planner.mkdir(parents=True)
        patch = mock.patch.object(services, "services", return_value=(AGENDA, FERRY, RECORDS))
        patch.start()
        self.addCleanup(patch.stop)

    def setup(self, connectors=(), device=()):
        return Setup(self.config, list(connectors)).of((AGENDA, FERRY, RECORDS), device)


class FlagsTests(ServicesTestCase):
    def test_a_service_set_up_is_offered_read_only_and_every_other_connector_is_refused(self):
        allowed, refused, note = services.flags(self.setup(["Agenda", "Mail"]))
        self.assertEqual(allowed, ["mcp__claude_ai_Agenda__list_items"])
        self.assertIn("mcp__claude_ai_Agenda__delete_item", refused)
        self.assertIn("mcp__claude_ai_Mail", refused)
        self.assertNotIn("mcp__claude_ai_Agenda", refused)
        self.assertIn("Agenda: read it with list_items.", note)
        self.assertNotIn("agenda (", note)

    def test_a_service_not_set_up_gets_its_sentence_and_nothing_to_call(self):
        allowed, refused, note = services.flags(self.setup(["Mail"]))
        self.assertEqual(allowed, [])
        self.assertEqual(refused, ["mcp__claude_ai_Mail"])
        self.assertIn('agenda (the user\'s agenda): say "%s"' % AGENDA.missing, note)
        self.assertIn('ferry (ferry crossings): say "%s"' % FERRY.missing, note)
        self.assertIn("never silence", note)
        self.assertEqual(note.count("Not set up on this install"), 1)

    def test_a_service_that_needs_a_device_action_applies_only_to_a_device_that_declared_it(self):
        allowed, refused, note = services.flags(self.setup(["Records"]))
        self.assertNotIn("records", note)
        self.assertIn("mcp__claude_ai_Records", refused)
        allowed, refused, note = services.flags(self.setup(["Records"], {"records.play": {}}))
        self.assertEqual(allowed, ["mcp__claude_ai_Records__search"])
        allowed, refused, note = services.flags(self.setup([], {"records.play": {}}))
        self.assertIn(RECORDS.missing, note)

    def test_with_every_service_set_up_there_is_no_rule_about_missing_ones(self):
        (self.config.planner / "ferry.key").write_text("k")
        setup = self.setup(["Agenda", "Records"], {"records.play": {}})
        self.assertEqual(setup.ready, [AGENDA, FERRY, RECORDS])
        self.assertNotIn("Not set up", services.flags(setup)[2])

    def test_set_up_is_decided_from_the_connectors_and_the_key_file(self):
        self.assertEqual(self.setup().ready, [])
        self.assertEqual(self.setup(["Agenda"]).ready, [AGENDA])
        (self.config.planner / "ferry.key").write_text("k")
        self.assertEqual(self.setup().ready, [FERRY])
        self.assertEqual(
            [(s.name, ready) for s, ready, _ in services.status(self.config, ["Records"])],
            [("agenda", False), ("ferry", True), ("records", True)],
        )

    def test_a_tool_name_finds_its_service(self):
        for name, found in (
            ("mcp__claude_ai_Agenda__list_items", (AGENDA, "list_items")),
            ("mcp__services__ferry_times", (FERRY, "ferry_times")),
            ("mcp__services__other", (None, None)),
            ("WebSearch", (None, None)),
        ):
            self.assertEqual(services.owner((AGENDA, FERRY, RECORDS), name), found)


class PlannerTests(ServicesTestCase):
    def planner(self, connectors=()):
        planner = claude_cli.ClaudeCLIPlanner(directory=self.config.planner, config=self.config)
        planner.connectors = list(connectors)
        return planner

    def command(self, planner):
        command = planner._command(planner.setup(claude_cli.Key()))
        return command, command[command.index("--system-prompt") + 1]

    def test_the_default_planner_tells_the_model_which_services_are_not_set_up(self):
        command, system = self.command(self.planner(["Mail"]))
        self.assertIn(AGENDA.missing, system)
        self.assertIn(FERRY.missing, system)
        self.assertNotIn(RECORDS.missing, system, "no device here plays records")
        self.assertIn("mcp__claude_ai_Mail", command)
        self.assertNotIn("--mcp-config", command)
        # The rule is in the standing prompt, never in the turn: the cached prefix stays put.
        turn = claude_cli.turn_input("What's on my agenda?", {})
        self.assertNotIn("host_notes", turn)

    def test_a_connected_service_is_offered_and_its_rule_leaves_the_prompt(self):
        (self.config.planner / "ferry.key").write_text("k")
        planner = self.planner(["Agenda", "Mail"])
        servers = planner.tool_servers()
        self.assertEqual(servers["services"]["args"], ["-m", "assistant_server.services.tools"])
        told = servers["services"]["env"]
        self.assertEqual(told["ASSISTANT_SERVER_DATA"], str(self.config.data))
        self.assertEqual(told["ASSISTANT_SERVER_FEATURES"], Ferry.__module__ + ":Ferry")
        self.assertIn(str(Path(services.__file__).parents[2]), told["PYTHONPATH"].split(":"))
        command, system = self.command(planner)
        self.assertNotIn("Not set up", system)
        allowed = command[command.index("--allowedTools") + 1 : command.index("--disallowedTools")]
        self.assertIn("mcp__claude_ai_Agenda__list_items", allowed)
        self.assertIn("mcp__services", allowed)
        self.assertIn("--mcp-config", command)
        self.assertEqual(planner.connector_names(), ["Agenda"])
        # Records is connected, but no device here plays: its connector is not in use.
        self.assertEqual(self.planner(["Agenda", "Records"]).connector_names(), ["Agenda"])

    def test_a_device_that_declares_the_action_brings_its_service_in(self):
        before = list(CATALOG.sets)
        self.addCleanup(setattr, CATALOG, "sets", before)
        CATALOG.register(
            ActionSet(
                "device",
                {
                    "records.play": {
                        "name": "records.play",
                        "description": "Play.",
                        "arguments_schema": {
                            "type": "object",
                            "properties": {"id": {"type": "string"}},
                            "required": ["id"],
                        },
                    }
                },
            )
        )
        _, system = self.command(self.planner())
        self.assertIn(RECORDS.missing, system)
        command, system = self.command(self.planner(["Records"]))
        self.assertIn("mcp__claude_ai_Records__search", command)
        self.assertNotIn(RECORDS.missing, system)

    def test_service_calls_are_labelled_checked_and_their_results_kept_for_the_plan(self):
        planner = self.planner(["Agenda", "Records"])
        timing, open_tools = mock.Mock(), {}
        request = {"calls": {}, "setup": planner.setup()}
        call = {"type": "tool_use", "id": "t1", "name": "mcp__claude_ai_Records__search", "input": {}}
        planner._on_block(
            "assistant", call, timing, open_tools, {"web_calls": 0}, lambda *a, **k: None, request
        )
        timing.begin.assert_called_once_with("t1", "Records · search")
        result = {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "rec-42"}]}
        planner._on_block("user", result, timing, open_tools, {}, lambda *a, **k: None, request)
        good = {"speech": "Playing.", "actions": [{"action": "records.play", "arguments": {"id": "rec-42"}}]}
        self.assertEqual(planner._finish(good, {}, request), (good, {}))
        made_up = {
            "speech": "Playing.",
            "actions": [{"action": "records.play", "arguments": {"id": "rec-7"}}],
        }
        with self.assertRaises(ValueError):
            planner._finish(made_up, {}, request)
        refused = {
            "type": "tool_use",
            "id": "t2",
            "name": "mcp__claude_ai_Agenda__list_items",
            "input": {"folder": "private"},
        }
        with self.assertRaises(RuntimeError):
            planner._on_block("assistant", refused, timing, open_tools, {}, lambda *a, **k: None, request)

    def test_a_fresh_process_waits_for_the_connectors_only_while_they_are_in_use(self):
        cancel = claude_cli.threading.Event()
        planner = self.planner([])
        worker = mock.Mock(started=claude_cli.time.monotonic(), setup=planner.setup())
        planner.CONNECTOR_SETTLE_S = 0.3
        started = claude_cli.time.monotonic()
        planner._before_send(worker, {}, cancel, {})
        self.assertLess(claude_cli.time.monotonic() - started, 0.1)
        planner = self.planner(["Agenda"])
        planner.CONNECTOR_SETTLE_S = 0.3
        worker.setup = planner.setup()
        planner._before_send(worker, {}, cancel, {})
        self.assertGreaterEqual(claude_cli.time.monotonic() - worker.started, 0.3)


class ToolServerTests(ServicesTestCase):
    def run_server(self, *messages):
        out = io.StringIO()
        with (
            mock.patch.object(tool_server, "current", return_value=self.config),
            mock.patch.dict(os.environ, ASSISTANT_SERVER_FEATURES=Ferry.__module__ + ":Ferry"),
        ):
            tool_server.main([json.dumps(m) + "\n" for m in messages], out)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_it_serves_only_the_tools_of_services_set_up(self):
        listed = self.run_server({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertEqual(listed[0]["result"]["tools"], [])
        (self.config.planner / "ferry.key").write_text("k")
        answers = self.run_server(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "ferry_times", "arguments": {"port": "Dover"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "ferry_times", "arguments": {"port": "nowhere"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "ferry_times", "arguments": {"port": "down"}},
            },
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "list_items"}},
        )
        self.assertEqual([a["id"] for a in answers], [1, 2, 3, 4, 5, 6])
        self.assertEqual([t["name"] for t in answers[1]["result"]["tools"]], ["ferry_times"])
        self.assertEqual(
            json.loads(answers[2]["result"]["content"][0]["text"]), {"next": "09:10", "port": "Dover"}
        )
        self.assertEqual(answers[3]["result"]["content"][0]["text"], "Unknown port")
        self.assertEqual(answers[4]["result"]["content"][0]["text"], "Ferry times failed: OSError")
        self.assertTrue(answers[5]["result"]["isError"])
        self.assertNotIn("SECRET", json.dumps(answers))


if __name__ == "__main__":
    unittest.main()
