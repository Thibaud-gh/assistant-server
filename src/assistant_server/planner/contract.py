"""What every planner shares: its standing rules, the turn it is sent, and its errors.

A planner turns one request into a plan: the words to speak, the actions to carry out
(validated by the host before anything happens, assistant_server.planner.actions), the
memory updates, whether to listen for an answer, and the voice. This module builds the
JSON user turn from the request and the host's state, keeps the stable parts (the
household's lists, the saved skills) apart so a planner's session can hold them, and
adds the notes a turn needs beyond the standing rules (host_notes, last in the turn so
the cached prefix never moves).
"""

from __future__ import annotations

import datetime
from pathlib import Path
import re
import time

from .. import wording
from ..memory.lists import LIMIT as MEMORY_LIMIT

INSTRUCTIONS_FILE = Path(__file__).with_name("instructions.md")


def instructions():
    """The standing rules every request is planned by (package data, through the
    integration's wording)."""
    return wording.apply(INSTRUCTIONS_FILE.read_text())


def voice_note():
    """What the planner is told about choosing a delivery style and writing vocal events, when
    the voice can perform styles (Assistant offers them: CATALOG.voices); otherwise nothing."""
    from ..tts.styles import planner_note
    from .actions import CATALOG

    return planner_note(CATALOG.voices) if len(CATALOG.voices) > 1 else ""


class Cancelled(Exception):
    pass


class CloudUnavailable(RuntimeError):
    """The planner's service cannot run now: a usage limit (`retry_at`, when it was quoted)
    or a signed-out client (`reason` "signed_out")."""

    def __init__(self, message, retry_at=None, reason="usage_limit"):
        super().__init__(message)
        self.retry_at = retry_at
        self.reason = reason


def retry_epoch(retry_at, now=None):
    """'8:00 PM' -> next local occurrence, or None if unparseable."""
    if not retry_at:
        return None
    now = datetime.datetime.fromtimestamp(now if now is not None else time.time())
    for pattern in ("%I:%M %p", "%I %p"):
        try:
            clock = datetime.datetime.strptime(retry_at.strip().upper(), pattern).time()
            break
        except ValueError:
            continue
    else:
        return None
    moment = datetime.datetime.combine(now.date(), clock)
    if moment <= now:
        moment += datetime.timedelta(days=1)
    return moment.timestamp()


class UsageLimitMemory:
    """Remembers a subscription usage limit so requests skip a doomed round trip."""

    unavailable = None
    unavailable_until = 0
    # Re-probe at least every 15 minutes, so bought credits or an early reset
    # are noticed; never wait past the quoted retry time.
    UNAVAILABLE_RECHECK_S = 900

    def cloud_unavailable_error(self):
        """The cached limit while it applies, so requests skip a doomed round trip."""
        if self.unavailable is not None and time.time() < self.unavailable_until:
            return self.unavailable
        self.unavailable = None
        return None

    def _mark_unavailable(self, error):
        self.log("planner.unavailable", reason=error.reason, retry_at=error.retry_at)
        if error.reason == "signed_out":
            # Not remembered: it ends when the person signs in, which nothing announces.
            return
        now = time.time()
        retry = retry_epoch(error.retry_at, now)
        self.unavailable = error
        self.unavailable_until = (
            min(retry, now + self.UNAVAILABLE_RECHECK_S) if retry else now + self.UNAVAILABLE_RECHECK_S
        )


def custom_mode_of(state):
    """Whether custom skills take part in this request: "available" or False.

    A request that is surely about one (a skill or picture open, being built or named)
    gets the same planner as any other: the planner sees what is open and decides from
    context, and the host keeps an open skill's screen (skills.routing.one_screen). A
    separate planner kind for such requests started a cold process whenever the kind was
    guessed wrong when listening began."""
    if state.get("_custom_skill_request") or state.get("_custom_skills_available"):
        return "available"
    return False


# Instructions that apply to few turns: the host knows when, so the planner reads them
# only then. They go last in the turn, after everything the standing prompt and the
# tools share between turns, so nothing cached moves. register_note adds one.
TURN_NOTES = {
    "asr_alternatives": (
        "observed_device_state.asr_alternatives: speech recognition was unsure. request is "
        "its best guess and the list holds other plausible hearings. Use request unless it "
        "makes little sense in context and an alternative clearly does; if the difference "
        "matters and none is clear, ask briefly. Never mention transcription."
    ),
    "asr_second_hearing": (
        "observed_device_state.asr_second_hearing: a second speech recogniser heard the same "
        "request differently. Neither is authoritative: names and unusual words are often "
        "garbled in both, in different ways, and the second hearing may contain words the "
        "first one lost at the end. Work out the most plausible request from both and the "
        "context; ask briefly only if they point to different actions. Never mention "
        "transcription."
    ),
    "request_continued": (
        "observed_device_state.request_continued: the user paused, or said the wake word "
        "again, in the middle of this request. request already joins both parts and "
        "first_part is the earlier one. Treat it as one sentence, unless the later part is "
        "plainly a fresh start that replaces the first. Anything in already_done was carried "
        "out for the first part: do not repeat it."
    ),
    "request_corrected": (
        "observed_device_state.request_corrected: first_heard was a mishearing of this request, "
        "acted on before the recogniser was sure. Answer request only. Anything in already_done "
        "was carried out for the mishearing: put it right where it is not what request asks for, "
        "and do not repeat it where it is."
    ),
}


def register_note(key, text):
    """A note the planner reads on every turn whose state has `key` set (after the others)."""
    TURN_NOTES[key] = text


# While the skill builder has a draft on screen, the next sentences are most likely about
# it. The rules are the builder's own (skills/SKILL.md); this says that they apply now.
BUILDING_NOTE = (
    "A skill is being built: observed_device_state.custom_skill.draft is on screen. Read this "
    "request as a change to that draft unless it plainly cannot be one (its name is often "
    "misheard), and follow the custom skills rules for a draft on screen. Nothing about how the "
    "skill looks, sounds or reacts is saved as a memory or preference."
)
# The same for a picture, often made one short request at a time.
PICTURE_NOTE = (
    "A picture is being made: observed_device_state.custom_skill.draft is on screen, not saved "
    "yet. Read this request as a change to that picture unless it plainly cannot be one, and "
    "follow the custom skills rules for pictures and for a draft on screen: change draft.html with "
    "edits and leave everything that was not asked to change. Nothing about the picture is saved "
    "as a memory or preference."
)


# How the capture began, and whether the device's capture limit cut it off. It reaches
# the planner as observed_device_state.capture on every turn; the rule about talk that is
# not for the assistant only when it applies.
CAPTURE_HOW = {
    "follow_up": "in the few seconds the microphone stays open after your reply",
    "barge_in": "over your own voice while you were speaking",
    "activity_turn": "on the listener's turn in an ongoing activity, where most of what is said is for you",
}
CAPTURE_NOTE = (
    "observed_device_state.capture: this was heard without the wake word, %s. It may be "
    "people in the room talking to each other. When it is plainly said to someone else (a "
    "question or remark to another person, a call, people chatting, a video), it is not a "
    "request, even a command inside it: empty speech, no actions, no memory updates, follow_up "
    "false. A follow-up to what you just said, or a request that makes sense said to you "
    "(however short, even a child's), is yours: answer it."
)
LIMIT_NOTE = (
    "observed_device_state.capture.ran_to_limit: the device listened until its capture limit cut "
    "it off, which a request to you never needs: it is almost always people talking or a video "
    "playing, and the commands inside it are theirs. Unless it is plainly one request to you, "
    "return empty speech, no actions, no memory updates, follow_up false."
)
FULL_NOTE = "The %s list is full (%d entries): update or forget an entry instead of adding one."


def capture(began, ran_to_limit=False):
    """observed_device_state.capture: how the capture began (wake_word, button, follow_up,
    barge_in, activity_turn) and whether the device's capture limit ended it."""
    return {"began": began, "ran_to_limit": bool(ran_to_limit)}


# How a capture began, from the session's own capture source (DeviceSession.capture_source).
CAPTURE_BEGAN = {
    "wakeword": "wake_word",
    "replay": "wake_word",
    "followup": "follow_up",
    "interactive": "activity_turn",
    "bargein": "barge_in",
}


def capture_state(source, listened_s=None, limit_s=None):
    """observed_device_state.capture for a capture from `source` that listened `listened_s`
    seconds (None: not known), on a device that ends every capture after `limit_s` seconds
    (None: no limit). It reaches the planner on every turn."""
    return capture(
        CAPTURE_BEGAN.get(source, source),
        limit_s is not None and listened_s is not None and listened_s >= limit_s,
    )


def turn_notes(state):
    """The instructions this turn needs beyond the standing prompt, in a fixed order."""
    notes = [text for key, text in TURN_NOTES.items() if state.get(key)]
    began = (state.get("capture") or {}).get("began")
    if began in CAPTURE_HOW:
        notes.append(CAPTURE_NOTE % CAPTURE_HOW[began])
    if (state.get("capture") or {}).get("ran_to_limit"):
        notes.append(LIMIT_NOTE)
    custom = state.get("custom_skill") or {}
    if custom.get("status") == "building":
        notes.append(PICTURE_NOTE if (custom.get("draft") or {}).get("kind") == "picture" else BUILDING_NOTE)
    if state.get("_page_libraries"):
        # A skill turn on a device that serves page libraries: what each one offers.
        from ..skills.pages import LIBRARIES

        notes.extend(library.note for library in LIBRARIES.values())
    for name in (state.get("user_profile") or {}).get("full") or ():
        notes.append(FULL_NOTE % (name, MEMORY_LIMIT))
    return [wording.apply(note) for note in notes]


def ago(seconds):
    """How long ago, as a person would say it."""
    seconds = max(0, int(seconds))
    if seconds < 60:
        return "moments ago"
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            count = seconds // size
            return "%d %s%s ago" % (count, unit, "" if count == 1 else "s")


def with_ages(interactions, now=None):
    """The history as the planner reads it, with a notion of time.

    Each exchange carries how long ago it happened instead of a clock time, so a
    request made at breakfast does not read like one made a minute ago. Nothing
    is dropped: old subjects stay there to be picked up when they fit.
    """
    now = time.time() if now is None else now
    aged = []
    for entry in interactions:
        if isinstance(entry, dict) and isinstance(entry.get("at"), (int, float)):
            entry = {**{k: v for k, v in entry.items() if k != "at"}, "ago": ago(now - entry["at"])}
        aged.append(entry)
    return aged


def as_heard(state):
    """Device state as the people in the room hear it. A device that holds music while the
    assistant listens and speaks, and plays it again by itself after the reply
    (`interrupted` with `resume_after_interruption`), is playing for them: read as paused,
    "What are you playing?" got "it's paused, want me to carry on?" while the music came
    back a moment later."""
    music = state.get("music")
    if not (isinstance(music, dict) and music.get("interrupted") and music.get("resume_after_interruption")):
        return state
    held = {k: v for k, v in music.items() if k not in ("interrupted", "resume_after_interruption")}
    held.update(playing=True, held_while_assistant_speaks=True)
    return {**state, "music": held}


# What stays the same from one request to the next: kept in a core session the
# planner's processes are forked from (planner.sessions), and left out of a turn
# while it is unchanged.
STABLE_KEYS = ("user_profile", "long_term_memory", "saved_skills")
# What saved_skills lists of every saved skill; the full entries (instructions, data,
# actions) stay in observed_device_state.custom_skill.saved, which changes as skills are used.
CATALOG_KEYS = ("name", "description", "interactive", "triggers")


def turn_input(text, state, read_only=False, known=None, history=None):
    """The JSON user turn: request, context and fresh device state (no `_` flags).
    known: the stable parts the planner already has (its core session): those that
    are unchanged are left out, those that changed are sent.
    history: the exchanges to send when the planner's session already holds the others
    (planner.sessions, a conversation's session): only those, and none when it holds all."""
    message = _turn_input(text, state, read_only)
    if history is not None:
        if history:
            message["recent_interactions"] = with_ages(history)
        else:
            del message["recent_interactions"]
    for key in STABLE_KEYS:
        if known is not None and key in known and message.get(key) == known[key]:
            del message[key]
    return message


def stable_context(state):
    """The stable parts of a turn (STABLE_KEYS), as turn_input gives them."""
    message = _turn_input("", state)
    return {key: message[key] for key in STABLE_KEYS if key in message}


def _turn_input(text, state, read_only=False):
    state = as_heard(state)
    notes = turn_notes(state)
    custom = state.get("custom_skill")
    catalog = None
    if isinstance(custom, dict) and isinstance(custom.get("saved"), list):
        # Every saved skill in short, stable from one request to the next (it is held by
        # the core session); custom_skill.saved keeps only the full entries.
        catalog = [{k: s[k] for k in CATALOG_KEYS if k in s} for s in custom["saved"]]
        full = [s for s in custom["saved"] if "instructions" in s]
        state = {**state, "custom_skill": {**custom, "saved": full}}
    profile, speaking = planner_profile(
        state.get("user_profile", {"profile": "default", "preferences": {}, "memories": {}})
    )
    return {
        **({"saved_skills": catalog} if catalog is not None else {}),
        "request": text,
        **(
            {"response_mode": "information_only: answer the request; no device changes or preference saves"}
            if read_only
            else {}
        ),
        "recent_interactions": with_ages(state.get("recent_interactions", [])),
        "user_profile": profile,
        "long_term_memory": state.get("long_term_memory", []),
        "observed_device_state": {
            k: v
            for k, v in state.items()
            if k not in {"recent_interactions", "user_profile", "long_term_memory"} and not k.startswith("_")
        },
        **speaking,
        **({"host_notes": notes} if notes else {}),
    }


def planner_profile(profile):
    """(user_profile as the planner reads it, {"speaker": name or None} or {}).

    The planner's user_profile stays the same whoever speaks, so a planner's session can
    hold it (STABLE_KEYS): the household's entries, every person's own (`personal`) and the
    people. Who is speaking is a fact of the turn, sent after everything else. Without
    people (memory.lists.MemoryLists.load gives no `household`) every entry is the
    household's and there is no speaker."""
    speaking = {"speaker": profile["speaker"]} if "speaker" in profile else {}
    if "household" not in profile:
        return {k: v for k, v in profile.items() if k != "speaker"}, speaking
    view = {"profile": profile.get("profile", "default"), **profile["household"]}
    if "full" in profile:
        view["full"] = profile["full"]
    view["people"] = profile.get("people", [])
    if profile.get("personal"):
        view["personal"] = profile["personal"]
    return view, speaking


def spoken_text(text):
    """Keep web source addresses out of speech even when the model cites them."""
    text = re.sub(r"\[([^\]]*)\]\(https?://[^\s)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"cite[^]*", "", text)
    return re.sub(r"\s+", " ", text).strip()
