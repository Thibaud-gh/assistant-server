"""A skill written by hand, put among the saved skills.

    python -m assistant_server.skills install FILE [--data FOLDER] [--profile NAME] [--keep KEY ...]

FILE is one skill in the store's own format (name, description, triggers, instructions,
html, data, and optionally interactive, actions, hears and lines: skills.hearing). It is
checked as the store checks what the builder makes, then written to the profile's saved
skills under its name's file. A skill already saved under that name is kept first under
`<profile>/install-backup/`; --keep KEY carries that skill's data[KEY] over (a best score).
Install it while the skill is closed: an open skill's next tap would write its old copy back.
"""

import argparse
import copy
import json
from pathlib import Path
import time

from ..config import Config, current
from .hearing import check as check_hearing
from .pages import check_html
from .routing import slug, words
from .store import parse_data

BACKUP = "install-backup"


def checked(skill):
    """The skill as it will be saved, or ValueError saying what is wrong with it."""
    if not isinstance(skill, dict) or not isinstance(skill.get("name"), str) or not skill["name"].strip():
        raise ValueError("A skill needs a name")
    if not isinstance(skill.get("instructions"), str) or not skill["instructions"].strip():
        raise ValueError("A skill needs instructions")
    skill = copy.deepcopy(skill)
    check_html(skill.get("html"))
    skill["data"] = parse_data(skill.get("data") or {})
    skill["triggers"] = [words(t) for t in skill.get("triggers") or [skill["name"]] if words(t)][:6]
    skill.setdefault("description", "")
    if "interactive" in skill:
        skill["interactive"] = bool(skill["interactive"])
    if skill.get("actions"):
        from .sandbox import check_actions

        skill["actions"] = check_actions(skill["actions"])
    return check_hearing(skill)


def install(skill, folder, keep=(), clock=time.time):
    """Write `skill` into `folder` (a profile's custom-skills folder). Returns the path."""
    skill = checked(skill)
    path = Path(folder) / "skills" / (slug(skill["name"]) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        before = json.loads(path.read_text())
        for key in keep:
            if key in (before.get("data") or {}):
                skill["data"][key] = before["data"][key]
        backup = Path(folder) / BACKUP
        backup.mkdir(exist_ok=True, mode=0o700)
        (backup / ("%s-%d.json" % (path.stem, int(clock())))).write_text(path.read_text())
    skill["data"] = parse_data(skill["data"])
    skill["saved_at"] = clock()
    temporary = path.with_suffix(".new")
    temporary.write_text(json.dumps(skill, ensure_ascii=False) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m assistant_server.skills install",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--data", type=Path, help="the data folder (default: ASSISTANT_SERVER_DATA, else ./build)"
    )
    parser.add_argument("--profile", default="default")
    parser.add_argument("--keep", action="append", default=[], help="a data key to carry over")
    args = parser.parse_args(argv)
    config = Config(args.data.resolve()) if args.data else current()
    path = install(json.loads(args.file.read_text()), config.custom_skills / args.profile, args.keep)
    print("Installed %s" % path)
    return 0
