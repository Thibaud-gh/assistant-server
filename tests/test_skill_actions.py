"""A saved skill's own actions, run in a sandbox: written while the
skill is built, picked with skill.act while it is used."""

import json
import shutil
import tempfile
import time
import unittest
from unittest import mock


from assistant_server.skills import sandbox as skill_actions
from assistant_server.skills.edits import check_edits, EditRefused
from assistant_server.skills.store import SkillStore

RIGHT = {
    "name": "right_answer",
    "description": "A right guess: a point for who answered, then the next film.",
    "arguments": ["player"],
    "example": {"player": "Sam"},
    "code": (
        "def run(data, args):\n"
        "    scores = data.setdefault('scores', {})\n"
        "    scores[args['player']] = scores.get(args['player'], 0) + 1\n"
        "    data['i'] = (data['i'] + 1) % len(data['films'])\n"
        "    return data\n"
    ),
}
NEW_GAME = {
    "name": "new_game",
    "description": "Scores back to zero, first film.",
    "arguments": [],
    "example": {},
    "code": "def run(data, args):\n    data['scores'] = {}\n    data['i'] = 0\n    return data\n",
}
DATA = {
    "i": 0,
    "scores": {},
    "films": [{"e": "🦁👑", "t": "The Lion King"}, {"e": "🐠🔍", "t": "Finding Nemo"}],
}
HTML = "<div id=e></div><script>window.render=function(d){document.getElementById('e').textContent=d.films[d.i].e}</script>"


def draft(store, actions=(RIGHT, NEW_GAME)):
    return store.apply(
        "skill.draft",
        {
            "name": "Emoji Movies",
            "description": "Guess the film",
            "triggers": ["emoji movies"],
            "instructions": "Judge the guess loosely; right: right_answer with who said it.",
            "html": HTML,
            "data": json.dumps(DATA),
            "actions": list(actions),
            "expected_revision": store.revision(),
        },
        "draft-%d" % store.revision(),
    )


def sandbox_problem():
    """Why the sandbox cannot run on this machine, or None. bubblewrap needs unprivileged
    user namespaces, which some systems (and some CI runners) switch off."""
    if not shutil.which("bwrap"):
        return "bubblewrap is not installed"
    try:
        skill_actions.run("def run(d, a):\n    return d", {}, {})
    except skill_actions.ActionFailed as error:
        return "bubblewrap cannot start a sandbox here: %s" % error
    return None


SANDBOX_PROBLEM = sandbox_problem()


@unittest.skipIf(SANDBOX_PROBLEM, SANDBOX_PROBLEM)
class SandboxTests(unittest.TestCase):
    def test_the_code_changes_the_data_it_is_given(self):
        self.assertEqual(
            skill_actions.run(RIGHT["code"], json.loads(json.dumps(DATA)), {"player": "Sam"})["i"], 1
        )

    def test_nothing_outside_the_sandbox_is_reachable(self):
        for code, why in (
            ("def run(d, a):\n    import os\n    return {'x': os.listdir('/home')}", "No such file"),
            (
                "def run(d, a):\n    import socket\n    socket.create_connection(('192.0.2.1', 80), 1)\n    return d",
                "unreachable",
            ),
            # The CPU limit, or the wall-clock one first on a busy machine: both refuse it.
            ("def run(d, a):\n    while True:\n        pass", "too much time|longer than"),
            ("def run(d, a):\n    return [1]", "whole data object"),
        ):
            with self.assertRaises(skill_actions.ActionFailed) as caught:
                skill_actions.run(code, {"a": 1}, {})
            self.assertRegex(str(caught.exception), why)

    def test_no_new_process_or_thread_so_a_fork_bomb_ends_at_its_first_fork(self):
        for code in (
            "def run(d, a):\n    import os\n    while True:\n        os.fork()",
            "def run(d, a):\n    import threading\n    threading.Thread(target=print).start()\n    return d",
            "def run(d, a):\n    import subprocess\n    subprocess.run(['/usr/bin/true'])\n    return d",
        ):
            with self.assertRaises(skill_actions.ActionFailed) as caught:
                skill_actions.run(code, {"a": 1}, {})
            self.assertRegex(str(caught.exception), "temporarily unavailable|can't start new thread")

    def test_a_flood_of_output_is_cut_at_the_limit_not_read_into_memory(self):
        for stream in ("stdout", "stderr"):
            code = (
                "def run(d, a):\n    import sys\n    while True:\n        sys.%s.write('x' * 65536)" % stream
            )
            started = time.monotonic()
            with self.assertRaises(skill_actions.ActionFailed) as caught:
                skill_actions.run(code, {"a": 1}, {})
            self.assertEqual(str(caught.exception), "it returned too much")
            # Stopped at the limit, long before its CPU limit (2 s) would have.
            self.assertLess(time.monotonic() - started, 1.5)

    def test_no_file_of_the_host_and_nothing_written(self):
        for code, why in (
            ("def run(d, a):\n    return {'x': open('/etc/passwd').read()}", "No such file"),
            (
                "def run(d, a):\n    with open('/tmp/x', 'w') as f:\n        f.write('x')\n    return d",
                "File too large",
            ),
            ("def run(d, a):\n    open('/usr/x', 'w')\n    return d", "Read-only file system"),
            ("def run(d, a):\n    import os\n    return {'env': dict(os.environ)}", None),
        ):
            if why is None:
                env = skill_actions.run(code, {}, {})["env"]
                self.assertFalse(set(env) - {"PWD", "LC_CTYPE"}, "a clean environment")
                continue
            with self.assertRaises(skill_actions.ActionFailed) as caught:
                skill_actions.run(code, {"a": 1}, {})
            self.assertRegex(str(caught.exception), why)

    def test_a_draft_keeps_its_actions_and_skill_act_runs_one_while_built_and_when_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            store = SkillStore(directory=folder)
            draft(store)
            played = store.apply(
                "skill.act",
                {
                    "name": "right_answer",
                    "arguments": {"player": "Sam"},
                    "expected_revision": store.revision(),
                },
                "guess",
            )
            self.assertEqual(
                (played["status"], played["data"]["scores"], played["data"]["i"]), ("building", {"Sam": 1}, 1)
            )
            store.apply("skill.save", {"expected_revision": store.revision()}, "save")
            store.close()
            store.apply("skill.open", {"name": "Emoji Movies", "expected_revision": store.revision()}, "open")
            again = store.apply(
                "skill.act",
                {"name": "new_game", "arguments": {}, "expected_revision": store.revision()},
                "new",
            )
            self.assertEqual((again["data"]["scores"], again["data"]["i"]), ({}, 0))
            with self.assertRaises(skill_actions.ActionFailed) as caught:
                store.apply(
                    "skill.act", {"name": "jump", "arguments": {}, "expected_revision": store.revision()}, "x"
                )
            self.assertIn("right_answer, new_game", str(caught.exception))

    def test_the_planner_sees_the_code_while_building_and_only_the_names_when_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            store = SkillStore(directory=folder)
            draft(store)
            view, _ = store.context("make the films harder")
            self.assertIn("def run", view["draft"]["actions"][0]["code"])
            store.apply("skill.save", {"expected_revision": store.revision()}, "save")
            view, _ = store.context("Lion King")
            saved = view["saved"][0]["actions"]
            self.assertEqual([a["name"] for a in saved], ["right_answer", "new_game"])
            self.assertNotIn("code", saved[0])

    def test_an_action_that_fails_on_the_drafts_data_is_sent_back_before_anything_is_done(self):
        broken = {
            **RIGHT,
            "code": "def run(data, args):\n    data['i'] = data['index'] + 1\n    return data\n",
        }
        plan = [
            {
                "action": "skill.draft",
                "arguments": {"name": "Emoji Movies", "data": json.dumps(DATA), "actions": [broken]},
            }
        ]
        with self.assertRaises(EditRefused) as caught:
            check_edits(plan, {"status": "closed", "saved": []})
        self.assertIn("right_answer failed on the draft's data: KeyError", str(caught.exception))
        check_edits(
            [{"action": "skill.draft", "arguments": {**plan[0]["arguments"], "actions": [RIGHT]}}],
            {"saved": []},
        )


class NoSandboxTests(unittest.TestCase):
    def test_a_sandbox_that_cannot_run_is_not_the_actions_fault(self):
        """An ActionFailed has the planner write its action again, for nothing."""
        refused = ["sh", "-c", "echo 'bwrap: No permissions to create new namespace' >&2; exit 1"]
        with mock.patch.object(skill_actions, "SANDBOX", refused):
            with self.assertRaisesRegex(RuntimeError, "cannot run here: bwrap: No permissions"):
                skill_actions.run("def run(data, args):\n    return data", {}, {})


if __name__ == "__main__":
    unittest.main()
