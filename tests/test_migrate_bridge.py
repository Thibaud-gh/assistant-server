"""migrate-bridge: saved pages written with the page bridge's old names, brought to today's."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from assistant_server import config
from assistant_server.skills import migrate, pages
from assistant_server.skills.pictures import html_key
from assistant_server.skills.store import SkillStore

OLD, OLD_BRIDGE, OLD_INTERNAL = migrate.OLD_API, migrate.OLD_BRIDGE, migrate.OLD_INTERNAL
STILL = "data:image/jpeg;base64,/9j/AAAA"


def old(text):
    """A page written with the old names (OLD, OLD_BRIDGE for the new ones)."""
    return text.replace("AssistantBridge", OLD_BRIDGE).replace("Assistant.", OLD + ".")


COUNTER = (
    "<style>button{font-size:40px}</style><p>Press Assistant.setData to count</p>"
    '<button onclick="Assistant.setData({n:(window.n||0)+1})">+1</button>'
    "<script>var MyAssistant={};window.render=function(d,s){window.n=d.n||0;"
    "Assistant.setState(Assistant.state());var x=Assistant.limit}</script>"
)
DRAWING = "<svg></svg><script>function clear(){Assistant.setState(null)}window.render=function(){}</script>"


class RenameTests(unittest.TestCase):
    def test_the_api_names_in_scripts_and_handlers_and_not_in_the_text(self):
        html, count = migrate.rename_html(old(COUNTER))
        self.assertEqual(count, 4)
        # The page's text keeps its words; the rest reads as written today.
        self.assertEqual(html, COUNTER.replace("Assistant.setData to", OLD + ".setData to"))

    def test_not_inside_longer_names(self):
        code = "var %sX=1;my%s.setData(1);%s.setDataLater();%s;" % (OLD, OLD, OLD, OLD)
        self.assertEqual(migrate.rename_code(code), (code, 0))

    def test_the_device_object_and_the_internals(self):
        code = "window.%s.post(t);window.%s.setData(d);%sShow(d);" % (OLD_BRIDGE, OLD, OLD_INTERNAL)
        self.assertEqual(
            migrate.rename_code(code),
            ("window.AssistantBridge.post(t);window.Assistant.setData(d);__assistantShow(d);", 3),
        )


class MigrateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.folder = config.Config(self.data).custom_skills
        profile = self.folder / "default"
        for kind in ("skills", "pictures"):
            (profile / kind).mkdir(parents=True)
        self.skill = {
            "name": "Counter",
            "description": "",
            "triggers": ["counter"],
            "instructions": "A tap calls %s.setData with the new count." % OLD,
            "html": old(COUNTER),
            "data": {"n": 1},
        }
        drawing = old(DRAWING)
        self.picture = {
            "name": "Drawing",
            "kind": "picture",
            "html": drawing,
            "state": [[1, 2]],
            "poster": {"image": STILL, "of": html_key(drawing)},
        }
        self.write(profile / "skills/counter.json", self.skill)
        self.write(profile / "pictures/drawing.json", self.picture)
        self.write(
            profile / "skills/plain.json",
            {**self.skill, "name": "Plain", "html": "<p>Hello there</p>", "instructions": "Says hello."},
        )
        draft = {**self.skill, "name": "Draft"}
        self.write(
            profile / "session.json", {"session": {"status": "building", "draft": draft}, "operations": {}}
        )
        self.profile = profile

    def write(self, path, value):
        path.write_text(json.dumps(value, ensure_ascii=False) + "\n")

    def run_command(self, *options):
        out = io.StringIO()
        with redirect_stdout(out):
            code = migrate.main(["--data", str(self.data), *options])
        return code, out.getvalue()

    def test_rewrites_saved_pages_keeps_a_copy_and_is_safe_to_run_twice(self):
        before = {p: p.read_text() for p in self.profile.rglob("*.json")}
        code, said = self.run_command()
        self.assertEqual(code, 0)
        self.assertIn("default/skills/counter.json: html 4, instructions 1", said)
        self.assertIn("default/pictures/drawing.json: html 1", said)
        self.assertIn("default/session.json: html 4, instructions 1", said)
        self.assertIn("3 files changed, 11 names replaced", said)
        skill = json.loads((self.profile / "skills/counter.json").read_text())
        self.assertEqual(skill["html"], COUNTER.replace("Assistant.setData to", OLD + ".setData to"))
        self.assertEqual(skill["instructions"], "A tap calls Assistant.setData with the new count.")
        self.assertEqual(
            {k: v for k, v in skill.items() if k not in ("html", "instructions")},
            {k: v for k, v in self.skill.items() if k not in ("html", "instructions")},
        )
        picture = json.loads((self.profile / "pictures/drawing.json").read_text())
        self.assertEqual(picture["html"], DRAWING)
        self.assertEqual(
            picture["poster"], {"image": STILL, "of": html_key(DRAWING)}, "kept for the new html"
        )
        draft = json.loads((self.profile / "session.json").read_text())["session"]["draft"]
        self.assertEqual(draft["html"], skill["html"])
        # The originals, as they were.
        backup = self.profile / migrate.BACKUP
        for path in ("skills/counter.json", "pictures/drawing.json", "session.json"):
            self.assertEqual((backup / path).read_text(), before[self.profile / path])
        self.assertFalse((backup / "skills/plain.json").exists())
        # The store reads them.
        store = SkillStore(self.folder)
        self.assertEqual(sorted(store.skills), ["counter", "plain"])
        self.assertIn("Assistant.setData", store.session["draft"]["html"])
        after = {p: p.read_text() for p in self.profile.rglob("*.json")}
        code, said = self.run_command()
        self.assertEqual((code, said.splitlines()[-1]), (0, "0 files changed, 0 names replaced"))
        self.assertEqual({p: p.read_text() for p in self.profile.rglob("*.json")}, after)

    def test_a_dry_run_changes_nothing(self):
        before = {p: p.read_text() for p in self.profile.rglob("*.json")}
        code, said = self.run_command("--dry-run")
        self.assertIn("3 files would change, 11 names replaced", said)
        self.assertEqual({p: p.read_text() for p in self.profile.rglob("*.json")}, before)
        self.assertFalse((self.profile / migrate.BACKUP).exists())

    def test_a_page_that_no_longer_fits_is_left_as_it_is(self):
        head = old("<script>Assistant.setData(1)</script>")
        long = head + "<p>" + "x" * (16000 - 2 - len(head) - 7) + "</p>"  # 5 characters longer after
        self.write(self.profile / "skills/long.json", {**self.skill, "name": "Long", "html": long})
        code, said = self.run_command()
        self.assertEqual(code, 1)
        self.assertIn("default/skills/long.json: left as it is", said)
        self.assertEqual(json.loads((self.profile / "skills/long.json").read_text())["html"], long)

    def test_a_page_library_is_given_as_the_device_declares_it(self):
        url = "https://pages.example/lib.js"
        self.addCleanup(pages.LIBRARIES.pop, url, None)
        scene = old('<script src="%s"></script><script>Assistant.setState(1)</script>' % url)
        self.write(self.profile / "pictures/scene.json", {"name": "Scene", "kind": "picture", "html": scene})
        self.assertEqual(self.run_command("--dry-run")[0], 1)
        code, said = self.run_command("--library", url)
        self.assertEqual(code, 0, said)
        self.assertIn("default/pictures/scene.json: html 1", said)


if __name__ == "__main__":
    unittest.main()
