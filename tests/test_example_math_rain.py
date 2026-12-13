"""The example skill written by hand (examples/skills/math-rain): its file, install, listener
and page.

The skill file is the build of its page and passes the install checks; it installs with its
listener into a scratch data folder, where the store gives the listener while it is open;
the listener takes what the built-in numbers rule takes; the page goes into the shared page
and calls the browser's timers itself. The game core (sums, judging, timing) runs under
Nashorn (jjs, ES5) with a fake clock and a fake device when jjs is installed; the screen
half (DOM, CSS animation) needs a browser and is not run here.
"""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from assistant_server.config import Config
from assistant_server.skills import install as installer
from assistant_server.skills.listeners import Hearing, numbers
from assistant_server.skills.pages import page
from assistant_server.skills.store import SkillStore

FOLDER = Path(__file__).resolve().parents[1] / "examples/skills/math-rain"
sys.path.insert(0, str(FOLDER))
import build  # noqa: E402

JJS = shutil.which("jjs")

HARNESS = r"""
var clock=0,timers=[],seq=0,said=[],listens=[],overs=0,sayOk=true,draws=0;
var io={random:Math.random,
 after:function(ms,f){var t={at:clock+ms,f:f,id:++seq};timers.push(t);return t.id},
 cancel:function(id){timers=timers.filter(function(t){return t.id!==id})},
 say:function(n){said.push(n);return sayOk},listen:function(on){listens.push(on)},
 draw:function(){draws++},over:function(){overs++}};
function advance(ms){var end=clock+ms;for(;;){timers.sort(function(a,b){return a.at-b.at});
 if(!timers.length||timers[0].at>end)break;var t=timers.shift();clock=t.at;t.f()}clock=end}
function check(ok,what){if(!ok)throw new Error('FAILED: '+what)}
function fresh(){clock=0;timers=[];said=[];listens=[];overs=0;sayOk=true;var g=MR.Game(io);g.start(4);
 advance(MR.START_MS);check(g.phase=='falling','a ball falls after the start');return g}
function last(){return said[said.length-1]}

// Sums: every allowed pair, nothing else.
var plus=MR.pairs('+'),minus=MR.pairs('-'),i,p;
check(plus.length==190,'190 additions: '+plus.length);
for(i=0;i<plus.length;i++){p=plus[i];check(p[0]+p[1]<=20,'addition '+p)}
for(i=0;i<minus.length;i++){p=minus[i];check(p[1]<=p[0]&&!(p[0]>10&&p[1]>10),'subtraction '+p)}

// A right answer: a cheer, never the same twice running, then the next ball after it.
var g=fresh(),cheers=[];
for(i=0;i<30;i++){check(g.heard(g.sum.answer),'judged');check(MR.CHEERS.indexOf(last())>=0,'a cheer '+last());
 cheers.push(last());g.said(last());check(g.phase=='falling','next ball after the cheer')}
for(i=1;i<cheers.length;i++)check(cheers[i]!=cheers[i-1],'not the same cheer twice running');

// A wrong answer fails at once, with the right answer said; a number during the line is ignored.
g=fresh();var answer=g.sum.answer;advance(1000);g.heard(answer+1);
check(g.phase=='speaking'&&last()=='no_'+answer&&g.lives==2,'wrong fails at once: '+last());
check(g.heard(answer)===false,'a number during the line is ignored');

// Silence when the ball lands fails; speech heard then waits for the answer.
g=fresh();answer=g.sum.answer;advance(MR.FALL_MS);check(g.phase=='speaking'&&g.lives==2,'landed in silence fails');
g=fresh();answer=g.sum.answer;g.hearingChanged(true);advance(MR.FALL_MS+3000);check(g.phase=='landed','waits while hearing');
g.heard(answer);check(g.phase=='speaking'&&g.score==1,'the answer heard after landing counts');

// Three lives, then game over; a device without lines pauses instead.
g=fresh();for(i=0;i<3;i++){g.heard(g.sum.answer+1);g.said(last())}
check(g.phase=='over'&&overs==1&&listens[listens.length-1]===false,'game over after three misses');
g=fresh();sayOk=false;g.heard(g.sum.answer);advance(MR.SILENT_MS);check(g.phase=='falling','next ball after the pause');
print('PASS');
"""


def skill_file():
    return json.loads((FOLDER / "math-rain.json").read_text())


class ExampleFiles(unittest.TestCase):
    def test_the_file_is_the_build_of_the_page(self):
        saved = skill_file()
        self.assertEqual(
            saved, json.loads(json.dumps(build.skill())), "run examples/skills/math-rain/build.py"
        )
        self.assertEqual(saved["html"], (FOLDER / "page.html").read_text())

    def test_it_passes_the_install_checks_and_names_the_lines_the_page_asks_for(self):
        skill = installer.checked(skill_file())
        self.assertEqual((skill["interactive"], skill["hears"]), (True, ["numbers"]))
        self.assertEqual(len([n for n in skill["lines"] if n.startswith("no_")]), 21)
        cheers = [n for n in skill["lines"] if not n.startswith("no_")]
        self.assertIn("'no_'+g.sum.answer", skill["html"])
        self.assertEqual(
            re.search(r"CHEERS=\[([^\]]*)\]", skill["html"])[1].replace("'", "").split(","), cheers
        )
        self.assertEqual(skill["data"]["best"], 0, "every reader starts from nothing")

    def test_it_ships_words_not_audio(self):
        # Paths, addresses and names: test_public_boundary reads these files too.
        self.assertEqual(
            sorted(p.suffix for p in FOLDER.iterdir() if p.is_file() and p.suffix not in (".py",)),
            [".html", ".json", ".md"],
            "no audio",
        )


class Install(unittest.TestCase):
    def test_it_installs_with_its_listener_and_keeps_the_best_score(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            argv = ["--data", folder, "--listener", str(FOLDER / "listener.py"), "--keep", "best"]
            installer.main(argv + [str(FOLDER / "math-rain.json")])
            profile = Config(data).custom_skills / "default"
            self.assertTrue((profile / "listeners" / "math-rain.py").exists())
            store = SkillStore(Config(data).custom_skills)
            self.assertIsNone(store.listener(), "nothing while the game is closed")
            store.open_from_screen("Math Rain")
            name, hear, saved = store.listener()
            self.assertEqual(name, "Math Rain")
            # The listener is the built-in numbers rule, as the file says.
            for text, primary, at_end in (
                ("Sixteen", False, False),
                ("Twenty", False, False),
                ("Twenty three", False, False),
                ("Fifty.", True, False),
                ("Fifteen.", True, True),
                ("Start a new game.", True, True),
            ):
                heard = Hearing(text, "qwen" if primary else "nemotron", primary, False, at_end, data=saved)
                self.assertEqual(hear(heard), numbers(heard), text)
            # A new version of the page keeps the best score saved meanwhile.
            path = profile / "skills" / "math-rain.json"
            played = json.loads(path.read_text())
            played["data"]["best"] = 9
            path.write_text(json.dumps(played))
            installer.main(argv + [str(FOLDER / "math-rain.json")])
            self.assertEqual(json.loads(path.read_text())["data"]["best"], 9)

    def test_new_game_keeps_the_best(self):
        namespace = {}
        exec(skill_file()["actions"][0]["code"], namespace)
        self.assertEqual(
            namespace["run"]({"score": 4, "lives": 0, "best": 8, "over": True, "n": 2}, {}),
            {"score": 0, "lives": 3, "best": 8, "over": False, "n": 3},
        )


class Page(unittest.TestCase):
    def test_it_goes_into_the_shared_page(self):
        html = page(skill_file()["html"])
        for name in ("window.render", "__assistantHeard", "__assistantHearing", "__assistantSaid"):
            self.assertIn(name, html)

    def test_the_page_calls_the_browsers_timers_itself(self):
        """Handed over as `cancel:clearTimeout`, the browser's function is called as a method
        of the game's device object and throws "Illegal invocation": every spoken answer was
        once lost that way, a timer being pending whenever a number is heard."""
        html = (FOLDER / "page.html").read_text()
        self.assertIsNone(re.search(r":\s*(clearTimeout|setTimeout)\s*[,}]", html))

    @unittest.skipUnless(JJS, "jjs (Nashorn) needed to run the page's game core")
    def test_sums_judging_and_timing(self):
        html = (FOLDER / "page.html").read_text()
        core = re.search(r"<script>\s*(/\*.*?var MR=.*?)</script>", html, re.S)[1]
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "core.js"
            script.write_text(core + HARNESS)
            run = subprocess.run([JJS, str(script)], capture_output=True, text=True, timeout=300)
        self.assertEqual(run.stdout.strip(), "PASS", run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
