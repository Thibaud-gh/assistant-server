"""A saved skill's own actions, run in a sandbox: written while the
skill is built, picked with skill.act while it is used."""

import json
import shutil
import tempfile
import unittest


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


@unittest.skipUnless(shutil.which("bwrap"), "bubblewrap is not installed")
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


if __name__ == "__main__":
    unittest.main()
