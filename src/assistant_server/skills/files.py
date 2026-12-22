"""What the skill store keeps on disk: the saved skills and pictures, each a file of its own, and
the session (what is on screen, its revision), and the shapes a skill's data may have."""

import json
from pathlib import Path
import threading
import time

from .routing import slug

# A hand-written skill's own listener (skills.listeners), put there by `install --listener` only.
LISTENERS = "listeners"
DATA_LIMIT = 4000
# What the screen itself keeps (Assistant.setState: a drawing's strokes, a game's board).
# It never reaches the planner, so it can be larger than the data; with the largest
# page it still fits a 64 KiB device packet.
STATE_LIMIT = 16000


def parse_data(value):
    """Skill data: a small JSON object, sent by the model as a JSON string."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError("Skill data is not valid JSON") from None
    if not isinstance(value, dict):
        raise ValueError("Skill data must be a JSON object")
    if len(json.dumps(value, ensure_ascii=False)) > DATA_LIMIT:
        raise ValueError("Skill data exceeds 4000 characters")

    def visit(item, depth=0):
        if depth > 8:
            raise ValueError("Skill data is nested too deeply")
        if isinstance(item, str) and any(ord(c) < 32 and c not in "\n\t" for c in item):
            raise ValueError("Control characters in skill data")
        if isinstance(item, dict):
            for child in item.values():
                visit(child, depth + 1)
        elif isinstance(item, list):
            for child in item:
                visit(child, depth + 1)

    visit(value)
    return value


def parse_state(value):
    """A skill's screen state: any JSON value the page saved, or None to clear it."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError("Screen state is not valid JSON") from None
    if len(json.dumps(value, ensure_ascii=False, separators=(",", ":"))) > STATE_LIMIT:
        raise ValueError("Screen state exceeds %d characters" % STATE_LIMIT)

    def visit(item, depth=0):
        if depth > 8:
            raise ValueError("Screen state is nested too deeply")
        if isinstance(item, str) and any(ord(c) < 32 and c not in "\n\t" for c in item):
            raise ValueError("Control characters in screen state")
        for child in item.values() if isinstance(item, dict) else item if isinstance(item, list) else ():
            visit(child, depth + 1)

    visit(value)
    return value


class SkillFiles:
    """The saved skills and pictures and the session, read at start and written as they change
    (in memory only without a folder)."""

    def __init__(self, directory=None, profile="default", clock=time.time):
        self.lock = threading.RLock()
        self.clock = clock
        self.folder = None
        self.session = {"status": "closed", "revision": 0, "name": None, "draft": None, "touched": 0}
        self.operations = {}
        self.skills = {}
        self.pictures = {}
        if directory is not None:
            self.folder = Path(directory) / profile
            for kind in ("skills", "pictures"):
                (self.folder / kind).mkdir(parents=True, exist_ok=True, mode=0o700)
            path = self.folder / "session.json"
            if path.exists():
                saved = json.loads(path.read_text())
                self.session.update(saved.get("session", {}))
                self.operations = saved.get("operations", {})
            self._sync()

    def _sync(self):
        """Reload saved skills and pictures when their folders changed on disk (a file
        added or removed by hand, or skills moved to the gallery)."""
        if self.folder is None:
            return
        stamp = tuple((self.folder / kind).stat().st_mtime_ns for kind in ("skills", "pictures"))
        if stamp == getattr(self, "stamp", None):
            return
        for kind in ("skills", "pictures"):
            saved = {}
            for file in sorted((self.folder / kind).glob("*.json")):
                item = json.loads(file.read_text())
                saved[slug(item["name"])] = item
            setattr(self, kind, saved)
        # Last: a file that cannot be read is met again, never passed over with the old lists.
        self.stamp = stamp
        shelf = {"skill": self.skills, "picture": self.pictures}.get(self._kind())
        if (
            self.session["status"] == "open"
            and shelf is not None
            and slug(self.session["name"] or "x") not in shelf
        ):
            self.session.update(status="closed", name=None, kind=None)

    def _kind(self):
        """What is open on screen: a "skill", a "picture" or the "gallery"."""
        return self.session.get("kind") or "skill"

    def _write(self, path, value):
        temporary = path.with_suffix(".new")
        temporary.write_text(json.dumps(value, ensure_ascii=False) + "\n")
        temporary.chmod(0o600)
        temporary.replace(path)

    def _save_session(self):
        if self.folder is not None:
            self._write(
                self.folder / "session.json", {"session": self.session, "operations": self.operations}
            )

    def _save_skill(self, skill):
        self.skills[slug(skill["name"])] = skill
        if self.folder is not None:
            self._write(self.folder / "skills" / (slug(skill["name"]) + ".json"), skill)

    def _save_picture(self, picture):
        self.pictures[slug(picture["name"])] = picture
        if self.folder is not None:
            self._write(self.folder / "pictures" / (slug(picture["name"]) + ".json"), picture)
