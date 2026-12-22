"""Custom skills, made by voice: a saved prompt, an HTML screen and a small data object.

The device has one custom-skill state at a time: closed, building (the skill
builder, itself a skill, with a live draft) or open (a saved skill in use). The
planner proposes skill.* actions; this store validates and commits them and the
device renders the screen in a network-blocked WebView. Screen taps change the
data here directly, without a model turn.

A picture is the lighter kind: a name and one animated screen, with
no instructions or trigger phrases, kept in the gallery (picture.* actions). The
planner sees saved pictures as names; it gets the markup of one picture only, the
draft being made or the saved picture on screen.

This module is the changes: what a planned action, a touch on the screen or a reply does.
What is kept on disk is files.py; what the planner and the device are shown is view.py,
drawn by pages.py (the page and its safety) and pictures.py (a picture's page, the
gallery); a change sent as edits is made by edits.py; what in a request points at the
skills is in routing.py; the actions and the builder's rules are actions.py. While a request about a draft or a picture is planned, the page
shows a small "working on it" sign (SkillStore.working_screen).
"""

import copy
import hashlib
import json

from ..planner.actions import CATALOG
from .edits import redraw
from .files import parse_data, parse_state
from .pages import PICTURE_HTML_LIMIT, POSTER, check_html, loads_library
from .pictures import (
    GALLERY_NAME,
    PICTURE_KEYS,
    check_poster,
    current_poster,
    gallery_pages,
    html_key,
    picture_fits,
)
from .routing import slug, words
from .view import SkillView

# A lane turn that asked a question or changed a skill keeps the next replies in
# the lane even before any draft exists ("create a skill" -> "what should it
# show?" -> "a star chart").
CONVERSATION_S = 180
# After any reply that names a saved skill ("your Chore Chart is saved"), short
# follow-ups such as "open", "yes" or "show it to me" belong to that skill.
MENTION_S = 120


class SkillStore(SkillView):
    def _bump(self, tap=False):
        self.session["revision"] += 1
        self.session["touched"] = self.clock()
        if not tap:
            # The revision after the last change a plan could be wrong about. What a
            # finger does on the screen meanwhile is judged apart (_stale).
            self.session["settled"] = self.session["revision"]

    def _stale(self, action, arguments):
        """Whether the plan was made from a view that no longer holds.

        A plan takes many seconds, and the screen is touched meanwhile: someone drawing
        while a new screen was planned had every stroke fail the request. A stroke is screen state, which no plan sees. A tap that changed
        the data only matters to skill.update, which would put a saved skill's count
        back. A draft is a working copy: the plan's version of it stands, and the
        flowers tapped in while it was made are not worth a failed request.
        """
        expected, session = arguments["expected_revision"], self.session
        if not session.get("settled", session["revision"]) <= expected <= session["revision"]:
            return True
        return action == "skill.update" and session.get("tapped", 0) > expected

    def open_from_screen(self, name):
        """Opened from a device's menu: no model, no revision guard (the touch is the request)."""
        with self.lock:
            self._sync()
            if name == GALLERY_NAME and self.pictures:
                self._picture_gallery({})
            else:
                self._open({"name": name})
            self.session["touched"] = self.clock()
            self._bump()
            self._save_session()
            return self.screen()

    def note_turn(self, continuing, building=False):
        """After a committed lane turn: keep the conversation in the lane, or let it go.
        `building`: the request asked for the builder, so its question is the builder's."""
        with self.lock:
            now = self.clock()
            building = building or now < self.session.get("building_until", 0)
            self.session["talking_until"] = now + CONVERSATION_S if continuing else 0
            self.session["building_until"] = now + CONVERSATION_S if continuing and building else 0
            self._save_session()

    def note_reply(self, speech):
        """Any committed reply: remember briefly that it named a saved skill or picture."""
        spoken = " " + words(speech) + " "
        with self.lock:
            named = any(
                " " + words(item["name"]) + " " in spoken
                for item in (*self.skills.values(), *self.pictures.values())
            )
            until = self.clock() + MENTION_S if named else 0
            if until != self.session.get("mentioned_until", 0):
                self.session["mentioned_until"] = until
                self._save_session()

    def apply(self, action, arguments, identity):
        arguments = CATALOG.validate_action(action, arguments)["arguments"]
        fingerprint = hashlib.sha256(json.dumps([action, arguments], sort_keys=True).encode()).hexdigest()
        with self.lock:
            previous = self.operations.get(identity)
            if previous:
                if previous != fingerprint:
                    raise ValueError("Custom skill operation ID reused")
                return self.screen()
            if action == "skill.close" and self.session["status"] == "closed":
                # Already closed while the plan was made (a "stop" closed it on the device):
                # what was asked is done, not a failed request.
                return self.screen()
            if self._stale(action, arguments):
                raise ValueError("Custom skill changed; refresh before updating")
            # skill.draft is _draft; picture.draft is _picture_draft.
            method = action.split(".", 1)[1] if action.startswith("skill.") else action.replace(".", "_")
            getattr(self, "_" + method)(arguments)
            self._bump()
            self.operations = dict([*self.operations.items(), (identity, fingerprint)][-32:])
            self._save_session()
            return self.screen()

    def _draft(self, arguments):
        name = arguments["name"].strip()
        draft = self.session["draft"]
        if draft and (self.session["status"] == "building" or slug(draft["name"]) == slug(name)):
            base = copy.deepcopy(draft)
            # A picture's draft carried on as a skill is a skill from here.
            base.pop("kind", None)
            base.pop("poster", None)
        elif slug(name) in self.skills:
            # Editing a saved skill starts from its current definition and data.
            base = copy.deepcopy(self.skills[slug(name)])
        else:
            base = {}
        renamed = base.get("name") if base.get("name") and slug(base["name"]) != slug(name) else None
        base["name"] = name
        for key in ("description", "triggers", "instructions"):
            if arguments.get(key) is not None:
                base[key] = arguments[key]
        redraw(base, arguments)
        if arguments.get("interactive") is not None:
            base["interactive"] = bool(arguments["interactive"])
        if renamed and arguments.get("triggers") is None:
            # A corrected name ("Eye" was Ivy): the phrases follow it.
            base["triggers"] = [
                (" " + words(t) + " ").replace(" " + words(renamed) + " ", " " + words(name) + " ").strip()
                for t in base.get("triggers") or []
            ]
        if arguments.get("data") is not None:
            base["data"] = parse_data(arguments["data"])
        if arguments.get("actions") is not None:
            # The skill's own actions (skills.sandbox): tried on the draft's data before
            # the plan is carried out (check_edits), kept with the skill when it is saved.
            from .sandbox import check_actions

            base["actions"] = copy.deepcopy(check_actions(arguments["actions"]))
        if not base.get("html") or not base.get("instructions"):
            raise ValueError("A first draft needs both a screen and instructions")
        base.setdefault("description", "")
        base.setdefault("data", {})
        base["triggers"] = [words(t) for t in base.get("triggers") or [name] if words(t)][:6] or [words(name)]
        check_html(base["html"])
        self.session.update(status="building", name=name, kind=None, draft=base)

    def _picture_draft(self, arguments):
        """A new picture, a change to the one being made, or a saved picture taken up
        again: a name and a screen, nothing else to invent."""
        name = arguments["name"].strip()
        draft = self.session["draft"]
        if draft and (self.session["status"] == "building" or slug(draft["name"]) == slug(name)):
            # The draft on screen (under a new name: renamed), or the unsaved one coming
            # back. A skill's draft carried on as a picture keeps its screen and data.
            base = {k: copy.deepcopy(v) for k, v in draft.items() if k in PICTURE_KEYS}
        elif slug(name) in self.pictures:
            # Changing a saved picture starts from it; saving puts it back in its place.
            base = copy.deepcopy(self.pictures[slug(name)])
        else:
            base = {}
        base.update(name=name, kind="picture")
        redraw(base, arguments)
        if arguments.get("data") is not None:
            base["data"] = parse_data(arguments["data"])
        if not base.get("html"):
            raise ValueError("A new picture needs a screen")
        check_html(base["html"], PICTURE_HTML_LIMIT)
        picture_fits(base)
        self.session.update(status="building", name=name, kind=None, draft=base)

    def _save(self, arguments):
        draft = self.session["draft"]
        # A draft the screen closed before it was saved is saved as it is: "Save it."
        # after the idle timer. Not while a saved skill is open.
        if self.session["status"] == "open" or not draft:
            raise ValueError("No draft to save")
        if draft.get("kind") == "picture":
            # What the draft is decides where it goes, whichever save was sent.
            picture = {k: v for k, v in copy.deepcopy(draft).items() if k != "kind"}
            picture["saved_at"] = self.clock()
            picture.setdefault("created_at", picture["saved_at"])
            self._save_picture(picture)
            self.session.update(status="open", name=picture["name"], kind="picture", draft=None)
            return
        skill = {**copy.deepcopy(draft), "saved_at": self.clock()}
        self._save_skill(skill)
        self.session.update(status="open", name=skill["name"], kind="skill", draft=None)

    _picture_save = _save

    def _open(self, arguments):
        skill = self.skills.get(slug(arguments["name"]))
        if not skill:
            raise ValueError("No saved skill with that name")
        self.session.update(status="open", name=skill["name"], kind="skill")

    def _picture_open(self, arguments):
        picture = self.pictures.get(slug(arguments["name"]))
        if not picture:
            raise ValueError("No saved picture with that name")
        self.session.update(status="open", name=picture["name"], kind="picture")

    def _picture_gallery(self, arguments):
        """The gallery, on the page that holds the picture it is opened from."""
        shown, index = self._open_picture(), 0
        if shown:
            pages = gallery_pages(self._gallery())
            index = next(i for i, tiles in enumerate(pages) if shown in tiles)
        self.session.update(status="open", name=GALLERY_NAME, kind="gallery", page=index)

    def _picture_delete(self, arguments):
        key = slug(arguments["name"])
        if key not in self.pictures:
            raise ValueError("No saved picture with that name")
        if self._open_picture() is self.pictures[key]:
            self.session.update(status="closed", name=None, kind=None)
        del self.pictures[key]
        if self.folder is not None:
            (self.folder / "pictures" / (key + ".json")).unlink(missing_ok=True)

    def _update(self, arguments):
        draft = self.session["draft"]
        if self.session["status"] == "building" and draft and draft.get("kind") != "picture":
            # Played while still a draft (a guessing game scored a right answer with
            # skill.update and was refused): the data on screen is the draft's.
            draft["data"] = parse_data(arguments["data"])
            return
        skill = self._open_skill()
        if not skill:
            raise ValueError("No open skill to update")
        self._save_skill({**skill, "data": parse_data(arguments["data"])})

    def _act(self, arguments):
        """One of the skill's own actions, run in the sandbox on its data (skills.sandbox)."""
        from .sandbox import perform

        draft = self.session["draft"]
        if self.session["status"] == "building" and draft and draft.get("kind") != "picture":
            draft["data"] = perform(draft, arguments["name"], arguments.get("arguments"))
            return
        skill = self._open_skill()
        if not skill:
            raise ValueError("No open skill to act on")
        self._save_skill({**skill, "data": perform(skill, arguments["name"], arguments.get("arguments"))})

    def _close(self, arguments):
        if self.session["status"] == "closed":
            raise ValueError("Nothing to close")
        self.session.update(
            status="closed", name=None, kind=None, talking_until=0, building_until=0, mentioned_until=0
        )

    def _delete(self, arguments):
        key = slug(arguments["name"])
        if key not in self.skills:
            raise ValueError("No saved skill with that name")
        if self._open_skill() is self.skills[key]:
            self.session.update(status="closed", name=None, kind=None)
        del self.skills[key]
        if self.folder is not None:
            (self.folder / "skills" / (key + ".json")).unlink(missing_ok=True)

    def tap(self, name, data=None, state=None, has_state=False):
        """The device's screen changed the data (a tap) or saved its own state (a drawing),
        for the open skill or the draft being previewed.

        Both carry the complete value and the last one wins, so quick repeated taps
        are never dropped; only a change from another skill's screen is refused.
        `has_state`: the state was sent (None then clears it). A 3D picture's page posts
        its still the same way ({POSTER: ...}): it is kept as the poster, never as data.
        """
        if isinstance(data, dict) and POSTER in data:
            self.poster(name, data[POSTER])
            with self.lock:
                return self.screen()
        data = parse_data(data) if data is not None else None
        state = parse_state(state) if has_state else None
        if data is None and not has_state:
            raise ValueError("Nothing changed")

        def changed(source):
            source = dict(source)
            if data is not None:
                source["data"] = data
            if has_state:
                if state is None:
                    source.pop("state", None)
                else:
                    source["state"] = state
            return source

        with self.lock:
            if not isinstance(name, str) or slug(name or "x") != slug(self.session["name"] or "y"):
                raise ValueError("Stale screen")
            skill, picture = self._open_skill(), self._open_picture()
            if skill:
                self._save_skill(changed(skill))
            elif picture:
                # A picture may be larger than a skill: with what its screen keeps now,
                # its full screen must still fit one device packet.
                self._save_picture(picture_fits(changed(picture)))
            elif self.session["status"] == "building" and self.session["draft"]:
                draft = changed(self.session["draft"])
                self.session["draft"] = picture_fits(draft) if draft.get("kind") == "picture" else draft
            else:
                raise ValueError("No skill on screen")
            self._bump(tap=True)
            if data is not None:
                self.session["tapped"] = self.session["revision"]
            self._save_session()
            return self.screen()

    def poster(self, name, image):
        """The still a 3D picture on screen (saved, or its draft) took of itself, for its
        gallery tile. The first one for the picture's html as it is wins: True when it was
        kept, False when the picture already had one. ValueError for anything else (not
        a 3D picture on screen, an image that is not a small JPEG). Nothing a plan could
        be wrong about changes: no revision."""
        image = check_poster(image)
        with self.lock:
            if not isinstance(name, str) or slug(name or "x") != slug(self.session["name"] or "y"):
                raise ValueError("Stale screen")
            picture, draft = self._open_picture(), self.session.get("draft")
            if not picture and not (
                self.session["status"] == "building" and draft and draft.get("kind") == "picture"
            ):
                raise ValueError("No picture on screen")
            shown = picture or draft
            if not loads_library(shown["html"]):
                raise ValueError("Only a 3D picture keeps a still")
            if current_poster(shown):
                return False
            kept = {**shown, "poster": {"image": image, "of": html_key(shown["html"])}}
            if picture:
                self._save_picture(kept)
            else:
                self.session["draft"] = kept
            self._save_session()
            return True

    def navigate(self, name, data):
        """A touch on the gallery (a miniature, a page arrow) or on a picture's buttons
        (the gallery, the next or the previous picture): the pages this store draws post
        {"_gallery": where}. Returns the new screen, or None when the tap is not one of
        these (the page's own data). No model, like the menu; a plan being made
        meanwhile is not made stale by it.
        """
        if not isinstance(data, dict) or "_gallery" not in data:
            return None
        with self.lock:
            self._sync()
            kind, move = self._kind(), data["_gallery"]
            if (
                self.session["status"] != "open"
                or kind not in ("gallery", "picture")
                or not isinstance(name, str)
                or slug(name or "x") != slug(self.session["name"] or "y")
            ):
                raise ValueError("Stale screen")
            order = [picture["name"] for picture in self._gallery()]
            if kind == "gallery" and move == "open" and isinstance(data.get("name"), str):
                self._picture_open({"name": data["name"]})
            elif kind == "gallery" and move == "page" and type(data.get("page")) is int:
                self.session["page"] = data["page"]
            elif kind == "picture" and move == "grid":
                self._picture_gallery({})
            elif kind == "picture" and move in ("next", "previous") and self.session["name"] in order:
                step = 1 if move == "next" else -1
                place = (order.index(self.session["name"]) + step) % len(order)
                self._picture_open({"name": order[place]})
            else:
                raise ValueError("Unknown gallery move")
            self._bump(tap=True)
            self._save_session()
            return self.screen()

    def close_saved(self):
        """After a save was announced: the saved skill leaves the screen. None when the
        screen is no longer that skill's (closed by hand, or a new draft started)."""
        with self.lock:
            if self.session["status"] != "open":
                return None
            return self.close()

    def close(self):
        """Closed from the screen. A draft is kept for later."""
        with self.lock:
            if self.session["status"] != "closed":
                self.session.update(status="closed", name=None, kind=None, talking_until=0, building_until=0)
                self._bump()
                self._save_session()
            return self.screen()
