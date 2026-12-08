"""Saved skills and pictures written before the page bridge was renamed (December 2026),
brought to today's names.

    python -m assistant_server.skills migrate-bridge [--data FOLDER] [--library URL ...] [--dry-run]

A screen calls the page's API: `Assistant.setData(...)`, `Assistant.setState(...)`,
`Assistant.state()`, `Assistant.limit`, and the device's `AssistantBridge` (pages.py).
These were `Echo.*`, `EchoBridge` and `__echo*` before. This rewrites the old names in the
saved skills, the saved pictures and the open draft of every profile in the data folder's
custom skills: in a screen's scripts and its `on...` attributes (never in the text it
shows), and in a skill's instructions. A picture's still (`poster`) taken of the old html
is kept for the new one. It prints what it changed per file, keeps the file as it was
under `<profile>/bridge-rename-backup/`, and changes nothing the second time.

Each page it changes must pass the store's checks again (the names are longer). A page
that loads a library the device serves (three.js, say) passes only with that library's
address given with --library, as the device declares it (pages.declare_libraries).
"""

import argparse
import json
from pathlib import Path
import re
import sys

from ..config import Config, current
from .pages import HTML_LIMIT, PICTURE_HTML_LIMIT, check_html, declare_libraries

BACKUP = "bridge-rename-backup"
# The old names: the page's API, the device's object, the page's internals.
OLD_API, OLD_BRIDGE, OLD_INTERNAL = "Echo", "EchoBridge", "__echo"
# Where they are code: never inside a longer name.
RULES = (
    (re.compile(r"(?<![\w$])%s(?![\w$])" % OLD_BRIDGE), "AssistantBridge"),
    (
        re.compile(r"(?<![\w$])%s(Draw|Data|State|Drawn|Sign|Show|Working|Go)(?![\w$])" % OLD_INTERNAL),
        r"__assistant\1",
    ),
    (re.compile(r"(?<![\w$])%s(?=\s*\.\s*(?:setData|setState|state|limit)(?![\w$]))" % OLD_API), "Assistant"),
    (re.compile(r"((?<![\w$])window\s*\.\s*)%s(?![\w$])" % OLD_API), r"\1Assistant"),
)
SCRIPT = re.compile(r"(<script\b[^>]*>)(.*?)(</script\s*>)", re.S | re.I)
HANDLER = re.compile(r"""(\son[a-z]+\s*=\s*)("[^"]*"|'[^']*'|[^\s>]+)""", re.I)


def rename_code(text):
    """(text with the old names replaced, how many)."""
    count = 0
    for pattern, new in RULES:
        text, n = pattern.subn(new, text)
        count += n
    return text, count


def rename_html(html):
    """(html with the old names replaced in its scripts and on... attributes, how many)."""
    count = 0

    def code(match):
        nonlocal count
        body, n = rename_code(match.group(2))
        count += n
        return match.group(1) + body + match.group(3)

    def handler(match):
        nonlocal count
        value, n = rename_code(match.group(2))
        count += n
        return match.group(1) + value

    parts = []
    at = 0
    for match in SCRIPT.finditer(html):
        parts.append(HANDLER.sub(handler, html[at : match.start()]))
        parts.append(code(match))
        at = match.end()
    parts.append(HANDLER.sub(handler, html[at:]))
    return "".join(parts), count


def migrate_item(item, picture):
    """A saved skill, picture or draft with the names replaced: (item, {field: count})."""
    from .pictures import html_key, picture_fits

    changes = {}
    item = dict(item)
    if isinstance(item.get("html"), str):
        old = item["html"]
        item["html"], n = rename_html(old)
        if n:
            changes["html"] = n
            check_html(item["html"], PICTURE_HTML_LIMIT if picture else HTML_LIMIT)
            if picture:
                picture_fits(item)
            poster = item.get("poster")
            if isinstance(poster, dict) and poster.get("of") == html_key(old):
                item["poster"] = {**poster, "of": html_key(item["html"])}
    if isinstance(item.get("instructions"), str):
        item["instructions"], n = rename_code(item["instructions"])
        if n:
            changes["instructions"] = n
    return item, changes


def migrate_file(path, profile, dry_run=False):
    """Migrate one saved file of a profile folder: {field: count} of what changed."""
    raw = path.read_text()
    value = json.loads(raw)
    if path.name == "session.json":
        draft = (value.get("session") or {}).get("draft")
        if not isinstance(draft, dict):
            return {}
        draft, changes = migrate_item(draft, draft.get("kind") == "picture")
        value = {**value, "session": {**value["session"], "draft": draft}}
    else:
        value, changes = migrate_item(value, path.parent.name == "pictures")
    if changes and not dry_run:
        backup = profile / BACKUP / path.relative_to(profile)
        if not backup.exists():  # a second run keeps the first original
            backup.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            backup.write_text(raw)
            backup.chmod(0o600)
        temporary = path.with_suffix(".new")
        temporary.write_text(json.dumps(value, ensure_ascii=False) + "\n")
        temporary.chmod(0o600)
        temporary.replace(path)
    return changes


def profiles(folder):
    return sorted(p for p in Path(folder).iterdir() if p.is_dir() and (p / "session.json").exists())


def migrate(folder, dry_run=False, out=print):
    """Every profile's saved skills, pictures and open draft under `folder` (the data folder's
    custom skills). Returns (files changed, replacements, files refused)."""
    files = replacements = 0
    refused = []
    for profile in profiles(folder):
        paths = [profile / "session.json"]
        for kind in ("skills", "pictures"):
            paths += sorted((profile / kind).glob("*.json"))
        for path in paths:
            name = path.relative_to(folder)
            try:
                changes = migrate_file(path, profile, dry_run)
            except ValueError as error:
                refused.append(name)
                out("%s: left as it is: %s" % (name, error))
                continue
            if changes:
                files += 1
                replacements += sum(changes.values())
                out("%s: %s" % (name, ", ".join("%s %d" % item for item in changes.items())))
    verb = "would change" if dry_run else "changed"
    out(
        "%d files %s, %d names replaced%s"
        % (files, verb, replacements, ", %d refused" % len(refused) if refused else "")
    )
    return files, replacements, refused


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m assistant_server.skills migrate-bridge",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data", type=Path, help="the data folder (default: ASSISTANT_SERVER_DATA, else ./build)"
    )
    parser.add_argument(
        "--library", action="append", default=[], help="the address of a page library the device serves"
    )
    parser.add_argument("--dry-run", action="store_true", help="say what would change, change nothing")
    args = parser.parse_args(argv)
    declare_libraries(*((url, url, "") for url in args.library))
    config = Config(args.data.resolve()) if args.data else current()
    folder = config.custom_skills
    if not folder.is_dir():
        print("No saved skills in %s" % folder)
        return 0
    print("Saved skills: %s" % folder)
    _, _, refused = migrate(folder, args.dry_run)
    return 1 if refused else 0
