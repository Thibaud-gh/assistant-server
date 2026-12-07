"""Memories and preferences: two lists the planner keeps itself, per household and per person.

Two lists, always given to the planner: memories are facts about the household,
preferences say how the assistant should behave. The planner saves, updates and
forgets entries itself and says so aloud (the plan's memory_updates); a device's
menu can list them and delete one. At most LIMIT entries of each kind. An entry
may belong to one person (named by the speaker model, assistant_server.voice_profile):
the planner reads the household's entries plus the speaker's own.
"""

import json
import os
from pathlib import Path
import re
import threading
import time
import fcntl
from contextlib import contextmanager

from ..config import current

# One preference at a time may give the rule answers a voice:
# the rules answer at once and cannot weigh several preferences. The planner sets
# it with `quick_answer_voice` on a preference update: a voice takes the slot,
# "normal" empties it, and nothing leaves it alone. The store keeps the voice
# with its preference (the planner need not repeat it when it saves that entry
# again) and ends it when the preference is forgotten.
QUICK = "quick_answer_voice"
NO_QUICK = "normal"
RECENT_INTERACTION_LIMIT = 20
KINDS = ("memory", "preference")
# Where each kind lives in the profile (file and planner input).
LISTS = {"memory": "memories", "preference": "preferences"}
LIMIT = 50


def styles():
    """The voices a preference may give quick answers: the plan's voices but "normal"."""
    from ..planner.actions import CATALOG

    return set(CATALOG.voices) - {NO_QUICK}


class MemoryFull(ValueError):
    """A list already holds LIMIT entries; `kind` says which."""

    def __init__(self, kind):
        super().__init__("No room for another " + kind)
        self.kind = kind


def explicit_memory_request(text):
    return bool(
        re.search(r"\b(remember|forget|my name is|call me|i prefer|i like|my favou?rite)\b", text.lower())
    )


def validate_updates(updates):
    if not isinstance(updates, list) or len(updates) > 4:
        raise ValueError("At most four preference updates")
    result = []
    for update in updates:
        if not isinstance(update, dict) or not {"key", "value"} <= set(update) <= {
            "key",
            "value",
            "kind",
            QUICK,
            "person",
        }:
            raise ValueError("Invalid preference update")
        key, value = update["key"], update["value"]
        # Without a kind (earlier planners): a preference, as all entries used to be.
        kind = update.get("kind") or "preference"
        if kind not in KINDS:
            raise ValueError("Invalid memory kind")
        if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", key):
            raise ValueError("Invalid preference key")
        if value is not None and (
            not isinstance(value, str) or not 1 <= len(value) <= 300 or any(ord(c) < 32 for c in value)
        ):
            raise ValueError("Invalid preference value")
        quick = update.get(QUICK)
        if quick is not None and quick != NO_QUICK and quick not in styles():
            raise ValueError("Invalid quick answer voice")
        # Only a lasting preference carries one. Nothing: leave the slot as it is.
        quick = quick if kind == "preference" and value is not None else None
        # Whose entry it is: a person's name, or nothing for the whole household.
        person = update.get("person")
        if person is not None and (not isinstance(person, str) or len(person) > 40):
            raise ValueError("Invalid person")
        person = (person or "").strip() or None
        result.append(
            {
                "key": key,
                "value": value,
                "kind": kind,
                **({QUICK: quick} if quick else {}),
                **({"person": person} if person else {}),
            }
        )
    return result


def people_names(people):
    """{id: name} for the household's people (voice_profile.load_people rows or plain dicts)."""
    return {person["id"]: person["name"] for person in people or ()}


class MemoryLists:
    def __init__(self, directory=None, profile="default"):
        if not re.fullmatch(r"[a-z0-9_-]{1,32}", profile):
            raise ValueError("Invalid profile")
        self.directory = Path(directory) if directory is not None else current().memory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.directory.chmod(0o700)
        self.profile = profile
        self.path = self.directory / (profile + ".json")
        self.lock = threading.RLock()
        # What the last apply() did: [{change, kind, key, text}].
        self.last_changes = []
        self.last_quick_voice = None

    @contextmanager
    def transaction(self):
        """Serialize agent summary publishing with live preference corrections."""
        with self.lock:
            fd = os.open(self.directory / (self.profile + ".lock"), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    def summary_reset_after(self):
        if not self.path.exists():
            return 0
        return json.loads(self.path.read_text()).get("summary_reset_after", 0)

    def _read(self):
        if not self.path.exists():
            return {
                "profile": self.profile,
                "preferences": {},
                "memories": {},
                "saved": {},
                "owners": {},
                "quick_voices": {},
            }
        data = json.loads(self.path.read_text())
        if data.get("profile") != self.profile or not isinstance(data.get("preferences"), dict):
            raise ValueError("Invalid profile file")
        # Files from before the two lists hold preferences only.
        data.setdefault("memories", {})
        data.setdefault("saved", {})
        # Entries that belong to one person: key -> person id. Others are the household's.
        data.setdefault("owners", {})
        # One voice of quick answers per owner ("" is the household).
        data.setdefault("quick_voices", {"": data.pop(QUICK)} if isinstance(data.get(QUICK), dict) else {})
        return data

    def load(self, speaker=None, people=()):
        """The two lists (key -> one sentence) as they apply to whoever is speaking.

        `preferences` and `memories` are the household's entries plus the recognised
        speaker's own, and `quick_answer_voice` the voice of quick answers that applies:
        what the rules read. `speaker` is the speaker's name, None when the voice was not
        recognised, `people` every name. With people, `household` holds the household's
        own entries and `personal` each person's: the planner is given those, which stay
        the same whoever speaks (planner.contract.planner_profile), with the speaker as a
        fact of the turn.
        """
        with self.lock:
            data = self._read()
        names = people_names(people)
        who = speaker["id"] if speaker and speaker.get("id") in names else None
        view = {"profile": self.profile, "preferences": {}, "memories": {}}
        household = {"preferences": {}, "memories": {}}
        personal = {}
        for kind in KINDS:
            for key, text in data[LISTS[kind]].items():
                owner = data["owners"].get(key)
                if owner in names:
                    lists = personal.setdefault(names[owner], {"preferences": {}, "memories": {}})
                    lists[LISTS[kind]][key] = text
                else:
                    # The household's, or its owner is no longer among the people.
                    household[LISTS[kind]][key] = text
                if owner not in names or owner == who:
                    view[LISTS[kind]][key] = text
        # A list at its limit: the planner is told on that turn only (planner.contract.turn_notes).
        full = [LISTS[kind] for kind in KINDS if len(data[LISTS[kind]]) >= LIMIT]
        if full:
            view["full"] = full
        quick = self._quick(data, who)
        if quick:
            view[QUICK] = quick
        if names:
            view["speaker"] = names[who] if who else None
            view["people"] = list(names.values())
            slots = self._quick_slots(data)
            if "" in slots:
                household[QUICK] = slots[""]
            for owner, slot in slots.items():
                if owner in names:
                    personal.setdefault(names[owner], {"preferences": {}, "memories": {}})[QUICK] = slot
            view["household"] = household
            if personal:
                view["personal"] = personal
        return view

    @staticmethod
    def _quick_slots(data):
        """{owner id ("" household): {"voice", "preference"}} for slots whose preference still exists."""
        slots = {}
        for owner, held in (data.get("quick_voices") or {}).items():
            if (
                isinstance(held, dict)
                and held.get("voice") in styles()
                and held.get("preference") in data.get("preferences", {})
                and (data.get("owners", {}).get(held["preference"]) or "") == owner
            ):
                slots[owner] = {"voice": held["voice"], "preference": held["preference"]}
        return slots

    @classmethod
    def _quick(cls, data, who=None):
        """The voice of quick answers that applies now: the speaker's own, else the household's."""
        slots = cls._quick_slots(data)
        return slots.get(who) if who and who in slots else slots.get("")

    def entries(self, people=()):
        """Every entry, newest first: for a device's menu and for reviews."""
        with self.lock:
            data = self._read()
        names = people_names(people)
        quick = {held["preference"]: held["voice"] for held in self._quick_slots(data).values()}
        rows = [
            {
                "kind": kind,
                "key": key,
                "text": text,
                "saved_at": data["saved"].get(key, 0),
                **({QUICK: quick[key]} if kind == "preference" and key in quick else {}),
                **({"person": names[data["owners"][key]]} if data["owners"].get(key) in names else {}),
            }
            for kind in KINDS
            for key, text in data[LISTS[kind]].items()
        ]
        return sorted(rows, key=lambda row: -row["saved_at"])

    def apply(self, updates, people=()):
        """Save, update or forget entries. `last_changes` says what happened to each.

        An update's `person` is one of `people` by name; an unknown name, or none,
        is the household. An entry keeps its owner when it is saved again without one.
        """
        updates = validate_updates(updates)
        ids = {name.casefold(): key for key, name in people_names(people).items()}
        with self.transaction():
            data = self._read()
            reset_after = self.summary_reset_after()
            now = time.time()
            changes = []
            quick_before = self._quick_slots(data)
            for update in updates:
                key, value, kind = update["key"], update["value"], update["kind"]
                held = next((k for k in KINDS if key in data[LISTS[k]]), None)
                before = data[LISTS[held]].pop(key, None) if held else None
                owner = ids.get((update.get("person") or "").casefold()) or data["owners"].get(key) or ""
                # The voice of quick answers belongs to one preference of each owner.
                # Saving one with a voice takes the slot over, "normal" empties it and
                # forgetting the preference ends it; saved again without a word about
                # the voice, the entry keeps it (and takes it along to a new owner).
                slots = data["quick_voices"]
                kept = None
                for slot in [o for o, h in slots.items() if h.get("preference") == key and o != owner]:
                    kept = slots.pop(slot)
                if value is None:
                    if (slots.get(owner) or {}).get("preference") == key:
                        del slots[owner]
                elif update.get(QUICK) == NO_QUICK:
                    slots.pop(owner, None)
                elif update.get(QUICK):
                    slots[owner] = {"voice": update[QUICK], "preference": key}
                elif kept and owner not in slots:
                    slots[owner] = kept
                if value is None:
                    data["owners"].pop(key, None)
                    data["saved"].pop(key, None)
                    if before is not None:
                        changes.append({"change": "forgotten", "kind": held, "key": key, "text": before})
                    continue
                # A key lives in one list: saving it under the other kind moves it.
                data[LISTS[kind]][key] = value
                data["saved"][key] = now
                if owner:
                    data["owners"][key] = owner
                else:
                    data["owners"].pop(key, None)
                if before != value or held != kind:
                    changes.append(
                        {
                            "change": "saved" if before is None else "updated",
                            "kind": kind,
                            "key": key,
                            "text": value,
                        }
                    )
            for kind in KINDS:
                if len(data[LISTS[kind]]) > LIMIT:
                    raise MemoryFull(kind)
            if len(json.dumps(data).encode()) > 65536:
                raise ValueError("Preference capacity reached")
            data["version"] = 2
            data["updated_at"] = now
            # Keep the archive, but never rebuild forgotten facts from old evidence.
            if any(update["value"] is None for update in updates):
                reset_after = data["updated_at"]
            if reset_after:
                data["summary_reset_after"] = reset_after
            temporary = self.path.with_suffix(".json.tmp")
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as output:
                json.dump(data, output, indent=2)
                output.write("\n")
            temporary.replace(self.path)
            self.path.chmod(0o600)
            self.last_changes = changes
            # None: untouched. Otherwise the voice now active for quick answers ("normal": none).
            quick = self._quick_slots(data)
            changed = [o for o in {*quick, *quick_before} if quick.get(o) != quick_before.get(o)]
            self.last_quick_voice = (quick.get(changed[0]) or {}).get("voice", "normal") if changed else None
            return self.load(people=people)

    def load_recent(self):
        with self.lock:
            path = self.directory / (self.profile + "-recent.json")
            if not path.exists():
                return []
            data = json.loads(path.read_text())
            if time.time() - data.get("updated_at", 0) > 86400:
                return []
            return data.get("interactions", [])[-RECENT_INTERACTION_LIMIT:]

    def save_recent(self, interactions):
        with self.lock:
            path = self.directory / (self.profile + "-recent.json")
            temporary = path.with_suffix(".json.tmp")
            data = {
                "profile": self.profile,
                "updated_at": time.time(),
                "interactions": list(interactions)[-RECENT_INTERACTION_LIMIT:],
            }
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as output:
                json.dump(data, output, indent=2)
                output.write("\n")
            temporary.replace(path)
            path.chmod(0o600)
