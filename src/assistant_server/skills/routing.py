"""What in a request or a plan belongs to the custom skills and pictures.

The fixed patterns a request is read with before any model (`BUILDER`, `PICTURE`,
`GALLERY`, `CLOSE`), how a name is matched (`words`, `said`, `slug`), and the rules a
plan's actions follow around a skill's screen (`one_screen`, `is_action`). Anything less
literal than these is the planner's call, from context.
"""

import re

BUILDER = re.compile(
    r"\b(?:create|make|build|building|design|start|add|write|want|new|continue|resume|finish|edit)\b"
    r"[^.?!]{0,40}\bskills?\b|\bskill builder\b",
    re.I,
)
# The same for a picture ("create a new animated picture", "draw me a picture of a cat").
PICTURE = re.compile(
    r"\b(?:create|make|build|design|draw|paint|start|add|want|new|continue|finish|edit|change)\b"
    r"[^.?!]{0,40}\b(?:pictures?|paintings?)\b",
    re.I,
)
# The gallery asked for outright ("open the gallery", "show my pictures").
GALLERY = re.compile(r"\bgallery\b|\b(?:my|our|your|her|his) pictures\b", re.I)
CLOSE = re.compile(
    r"(?:(?:okay|ok|alright|thanks|thank you)[, ]+)*"
    r"(?:close (?:it|this|that|the (?:skill|screen|chart|builder|calendar|picture|gallery))|go back|exit|"
    r"(?:i'm|i am|we're|we are) done|that's all|leave (?:it|the builder))(?: (?:please|thanks|thank you|for now))*",
    re.I,
)


def words(text):
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", str(text).lower().replace("’", "'")).split())


def slug(name):
    """The key a skill or picture is known by (its file name): "Star Chart" is star-chart."""
    value = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")
    if not value:
        raise ValueError("Skill name needs letters or digits")
    return value[:40]


def said(phrases, text, alternatives=()):
    """One of the phrases, as whole words, in the transcript or an alternative hearing."""
    phrases = [" " + words(p) + " " for p in phrases if words(p)]
    return any(p in " " + words(heard) + " " for heard in [text, *alternatives] for p in phrases)


def close_request(text):
    return bool(CLOSE.fullmatch(words(text)))


def building_request(text, state):
    """Whether this request will (re)draw a skill's or a picture's screen, which takes several seconds."""
    return state.get("custom_skill", {}).get("status") == "building" or bool(
        BUILDER.search(text) or PICTURE.search(text)
    )


def offers_actions(view):
    """Whether the planner gets the skill actions outside the lane: always, since a new
    skill may be asked for in any words. Offered only with something saved, "Make a
    whack-a-mole game I can play on the screen" got a spoken game and "Save it." got
    "I can't save games"."""
    return True


def is_action(name):
    """A custom skill's or picture's action (skill.*, picture.*): the store's."""
    return str(name).startswith(("skill.", "picture."))


def history_arguments(arguments):
    """Keep screens and data out of the rolling conversation history."""
    return {k: v for k, v in arguments.items() if k in {"name", "expected_revision"}}


def one_screen(plan, view):
    """A custom skill or picture keeps the screen while it is open or being built,
    and when the plan acts on one: the reply's own card (screen.show) is left out, and
    an activity, which has a screen of its own, is refused. The planner is told so
    (SKILL.md).

    A plan that closes it first (skill.close, as SKILL.md asks on "shall I stop building
    and do that?" -> yes) frees the screen for what follows the close: an activity or
    the reply's card there is kept, unless a skill or picture action comes after it."""
    names = [a["action"] for a in plan["actions"]]
    first = names.index("skill.close") if "skill.close" in names else None
    if first is not None and any(is_action(n) and n != "skill.close" for n in names[first:]):
        first = None  # the plan opens or builds something again after closing
    freed = lambda i: first is not None and i > first  # noqa: E731
    on_screen = (view or {}).get("status") in ("open", "building")
    if on_screen and any(n.startswith("interaction.") and not freed(i) for i, n in enumerate(names)):
        raise ValueError("Activity while a custom skill is on screen")
    if on_screen or any(is_action(n) for n in names):
        plan["actions"] = [
            a for i, a in enumerate(plan["actions"]) if a["action"] != "screen.show" or freed(i)
        ]
    return plan
