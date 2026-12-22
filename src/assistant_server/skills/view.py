"""What the skill store shows: the planner's view of the skills and pictures (which are saved, which
is open or being built, which one a request names) and the screen the device renders."""

import copy

from .files import LISTENERS, SkillFiles
from .pages import WORKING, page
from .pictures import GALLERY_NAME, gallery_page, picture_page
from .routing import BUILDER, GALLERY, PICTURE, said, slug, words

# After this long without a skill action or tap the device stops routing every
# request to the open skill; its name and triggers still reach it.
ENGAGED_S = {"open": 300, "building": 900}


class SkillView(SkillFiles):
    """The store as it is read: nothing here changes a skill."""

    def revision(self):
        with self.lock:
            return self.session["revision"]

    def saved_names(self):
        with self.lock:
            return [skill["name"] for skill in self.skills.values()]

    def picture_names(self):
        """The gallery's pictures, in its order."""
        with self.lock:
            self._sync()
            return [picture["name"] for picture in self._gallery()]

    def names(self):
        """The names a request may well contain: the draft (being built, or closed unsaved:
        a misheard name for a closed draft) and every saved skill and picture."""
        with self.lock:
            self._sync()
            draft = self.session.get("draft")
            saved = [item["name"] for item in (*self.skills.values(), *self.pictures.values())]
            return [n for n in [(draft or {}).get("name"), *saved] if n]

    def subject(self):
        """The name of the skill or picture being built or open on screen, or None."""
        with self.lock:
            self._sync()
            if self.session["status"] == "building" and self.session.get("draft"):
                return self.session["draft"]["name"]
            shown = self._open_skill() or self._open_picture()
            return shown["name"] if shown else None

    def _open_skill(self):
        if self.session["status"] != "open" or self._kind() != "skill":
            return None
        return self.skills.get(slug(self.session["name"]))

    def _open_picture(self):
        if self.session["status"] != "open" or self._kind() != "picture":
            return None
        return self.pictures.get(slug(self.session["name"]))

    def _gallery(self):
        """The saved pictures in the gallery's order: the newest first, so the one just
        made is the first one sees. An edited picture keeps its place."""
        return sorted(
            self.pictures.values(),
            key=lambda picture: picture.get("created_at") or picture.get("saved_at") or 0,
            reverse=True,
        )

    def engaged(self):
        with self.lock:
            if self.clock() < self.session.get("talking_until", 0):
                return True
            limit = ENGAGED_S.get(self.session["status"])
            return bool(limit) and self.clock() - self.session["touched"] < limit

    def expected_mode(self):
        """How the request now being spoken will most likely take part, before a word of
        it is known: always "available", as custom_mode_of will say (offers_actions). The
        planner's processes are started with it."""
        return "available"

    def listing(self):
        """Saved skills for a device's menu: name and its one-sentence description. The
        gallery, when it holds pictures, is the first row: the menu opens it like a skill."""
        with self.lock:
            self._sync()
            names = [picture["name"] for picture in self._gallery()]
            count = "%d picture%s: " % (len(names), "" if len(names) == 1 else "s")
            gallery = [{"name": GALLERY_NAME, "summary": (count + ", ".join(names))[:200]}] if names else []
            return gallery + [
                {"name": skill["name"], "summary": str(skill.get("description") or "")[:200]}
                for skill in sorted(self.skills.values(), key=lambda skill: skill["name"].casefold())
            ]

    def conversing(self):
        """A back-and-forth is going on: the skill builder is in use (a draft on screen,
        or its question waiting for an answer), or an interactive skill is open (a quiz).
        A saved skill that is not interactive, or was only talked about, is something to
        look at."""
        with self.lock:
            if self.session["status"] == "building" or self.clock() < self.session.get("building_until", 0):
                return True
            skill = self._open_skill()
            return bool(skill and skill.get("interactive"))

    def listener(self):
        """The open saved skill's listener (skills.listeners) as (name, hear, data), or None:
        its own file under listeners/ (put there by `install --listener` only), else the
        built-in one its `hears` asks for."""
        with self.lock:
            self._sync()
            skill = self._open_skill()
            if not skill:
                return None
            hear = None
            if self.folder is not None:
                path = self.folder / LISTENERS / (slug(skill["name"]) + ".py")
                if path.exists():
                    stamp = (str(path), path.stat().st_mtime_ns)
                    if getattr(self, "_listener_loaded", (None, None))[0] != stamp:
                        from .listeners import load

                        self._listener_loaded = (stamp, load(path))
                    hear = self._listener_loaded[1]
            if hear is None:
                from .listeners import BUILT_IN

                hear = next((BUILT_IN[h] for h in skill.get("hears") or () if h in BUILT_IN), None)
            return (skill["name"], hear, copy.deepcopy(skill.get("data") or {})) if hear else None

    def match(self, text, alternatives=()):
        """The saved skill named outright: its name or a trigger phrase, in the transcript or
        in an alternative hearing. Anything less literal is the planner's call, from context.

        When several skills are named (two charts both answering to "chore chart"), the
        longest phrase wins, then the skill saved last: a remake replaces what it remade.
        """
        with self.lock:
            for heard in [text, *alternatives]:
                spoken = " " + words(heard) + " "
                found = []
                for skill in self.skills.values():
                    for phrase in [skill["name"], *skill.get("triggers", [])]:
                        phrase = words(phrase)
                        if phrase and " " + phrase + " " in spoken:
                            found.append((len(phrase.split()), skill.get("saved_at") or 0, skill))
                if found:
                    return max(found, key=lambda row: row[:2])[2]
        return None

    def picture_named(self, text, alternatives=()):
        """The saved picture whose name is said outright, as whole words, in the transcript
        or an alternative hearing: the longest name, then the newest."""
        with self.lock:
            for heard in [text, *alternatives]:
                spoken = " " + words(heard) + " "
                found = [
                    (len(words(picture["name"]).split()), picture.get("saved_at") or 0, picture)
                    for picture in self.pictures.values()
                    if words(picture["name"]) and " " + words(picture["name"]) + " " in spoken
                ]
                if found:
                    return max(found, key=lambda row: row[:2])[2]
        return None

    def look_alikes(self, draft):
        """Saved skills, other than the one this draft edits, that share its name or a
        trigger phrase, and saved pictures that have one of them as their name. A fact
        for the planner; whether they do the same job is its call."""
        with self.lock:
            picture = draft.get("kind") == "picture"
            phrases = {words(p) for p in [draft.get("name") or "", *(draft.get("triggers") or [])]} - {""}
            edited = slug(draft.get("name") or "x")
            return [
                skill["name"]
                for key, skill in self.skills.items()
                if (picture or key != edited)
                and phrases & {words(p) for p in [skill["name"], *skill.get("triggers", [])]}
            ] + [
                other["name"]
                for key, other in self.pictures.items()
                if (not picture or key != edited) and words(other["name"]) in phrases
            ]

    def context(self, text, alternatives=()):
        """(state for the planner, whether the request goes straight to the custom-skill lane).

        The lane is certain cases only: a skill is open or being built, the
        builder was asked for, a skill was named outright, or the last reply
        was about one. Everything else is decided from context by the planner,
        which always sees the saved skills and may open or change them.

        Pictures are the same with less to read: the planner sees the saved ones as
        names (`pictures`). Markup is sent for one picture at most, the one that may
        be changed now: the draft, or `picture`, the saved picture on screen. A
        picture named outright reaches the lane as a name ("open the garden" was
        the commonest request of the hour that led to pictures).
        """
        with self.lock:
            self._sync()
            status = self.session["status"]
            detail = ("name", "description", "interactive", "triggers", "instructions", "data")
            matched = self.match(text, alternatives)
            on_screen = self._open_skill()
            # Full detail (prompt and data) for a few skills keeps "add a star"
            # to one turn; a long list falls back to names and descriptions, except for
            # the skill on screen and the one named: their instructions and data are what
            # a turn plays by (with six skills saved, a guessing game opened without its
            # answers, "I can't see the clue from here", and without its rules).
            full = lambda s: len(self.skills) <= 4 or s is on_screen or (matched is not None and s is matched)
            view = {
                "status": status,
                "revision": self.session["revision"],
                "saved": [
                    self._saved_view(s, detail if full(s) else detail[:4]) for s in self.skills.values()
                ],
            }
            if self.pictures:
                view["pictures"] = [picture["name"] for picture in self._gallery()]
            draft = self.session["draft"]
            pictured = self.picture_named(text, alternatives)
            mentioned = bool(self.skills or self.pictures) and self.clock() < self.session.get(
                "mentioned_until", 0
            )
            builder = bool(BUILDER.search(text) or PICTURE.search(text))
            # A draft closed before it was saved, named outright ("show Mint", "I
            # watered Mint"): skill.draft with its name brings it back.
            draft_named = (
                bool(draft)
                and status != "building"
                and said([draft["name"], *draft.get("triggers", [])], text, alternatives)
            )
            wanted = (
                self.engaged()
                or matched is not None
                or pictured is not None
                or mentioned
                or builder
                or draft_named
                or bool(GALLERY.search(text))
            )
            if draft and (status == "building" or builder or draft_named):
                # The builder edits the html, so it needs the current source.
                key = "draft" if status == "building" else "unsaved_draft"
                view[key] = self._draft_view(draft, detail)
                alike = self.look_alikes(draft)
                if alike:
                    # Saving would leave two skills answering to the same words: the
                    # builder asks whether to replace the saved one (SKILL.md).
                    view[key]["resembles"] = alike
            elif draft and draft.get("kind") == "picture":
                view["unsaved_draft"] = {"kind": "picture", "name": draft["name"]}
            elif draft:
                # Otherwise only what it is, so "show it" or "bring him back" can still find it.
                view["unsaved_draft"] = {k: draft.get(k) for k in ("name", "description")}
            skill = self._open_skill()
            if skill:
                view["open"] = skill["name"]
            if matched:
                view["named_in_request"] = matched["name"]
            shown = self._open_picture()
            if shown:
                # The saved picture on screen is the one a request may change: its markup,
                # to start from (a scene saved as a skill was redrawn from its description).
                view["picture"] = {"name": shown["name"], **self._picture_source(shown)}
            if status == "open" and self._kind() == "gallery":
                view["gallery_on_screen"] = True
            return view, wanted

    @staticmethod
    def _picture_source(picture):
        """What the planner needs to change a picture: its markup, and its data when it has any."""
        source = {"html": picture["html"]}
        if picture.get("data"):
            source["data"] = copy.deepcopy(picture["data"])
        return source

    def _draft_view(self, draft, detail):
        """The draft as the planner reads it while it may change it: its actions with their
        code, which the builder may change."""
        if draft.get("kind") == "picture":
            return {"kind": "picture", "name": draft["name"], **self._picture_source(draft)}
        view = copy.deepcopy({k: draft.get(k) for k in (*detail, "html")})
        if draft.get("actions"):
            view["actions"] = copy.deepcopy(draft["actions"])
        return view

    @staticmethod
    def _saved_view(skill, keys):
        """A saved skill as the planner reads it; with its instructions, the names of its
        actions (skill.act), without their code."""
        from .sandbox import described

        view = copy.deepcopy({k: skill.get(k) for k in keys})
        if "instructions" in keys and skill.get("actions"):
            view["actions"] = described(skill["actions"])
        return view

    def screen(self):
        """What the device renders."""
        with self.lock:
            self._sync()
            status = self.session["status"]
            if status == "open" and self._kind() == "gallery":
                drawn, self.session["page"] = gallery_page(self._gallery(), self.session.get("page") or 0)
                return {
                    "status": "open",
                    "revision": self.session["revision"],
                    "name": GALLERY_NAME,
                    "page": drawn,
                    "data": {},
                    "badge": "",
                }
            source = (
                self.session["draft"] if status == "building" else self._open_skill() or self._open_picture()
            )
            if status == "closed" or not source:
                return {"status": "closed", "revision": self.session["revision"]}
            screen = {
                "status": status,
                "revision": self.session["revision"],
                "name": source["name"],
                "data": copy.deepcopy(source.get("data") or {}),
            }
            if source.get("kind") == "picture":
                # An unsaved picture carries its own "in progress" banner (BANNER), so the
                # device draws it as an ordinary screen; `draft` says what it is to the host.
                screen.update(status="open", page=picture_page(source["html"], draft=True))
                screen.update(badge="PICTURE", draft=True)
            elif status == "open" and self._kind() == "picture":
                screen["page"] = picture_page(source["html"], neighbours=len(self.pictures) > 1)
                screen["badge"] = "PICTURE"
            else:
                screen["page"] = page(source["html"])
            if source.get("state") is not None:
                # What the screen saved last time (a drawing): the page gets it back.
                screen["state"] = copy.deepcopy(source["state"])
            return screen

    def working_screen(self, on):
        """The screen as it is, marked for its page to show (or take away) the "working
        on it" sign; None when neither a draft nor a picture is on screen. Nothing here
        changes: no revision (a plan being made stays valid) and no touch."""
        with self.lock:
            self._sync()
            building = self.session["status"] == "building" and self.session.get("draft")
            if not building and not self._open_picture():
                return None
            screen = self.screen()
            screen["data"] = {**screen["data"], WORKING: bool(on)}
            return screen
