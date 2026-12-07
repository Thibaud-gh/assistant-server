"""A change to a screen sent as edits: exact find-and-replace steps on the markup the
planner was given.

The edits are made all at once or not at all (`apply_edits`). Before a plan is carried
out, `check_edits` tries them on the markup the planner saw (and a draft's own actions on
its data), so a refusal can go back to the planner within the same request
(planner.claude_cli); the store then makes them again on its own copy, in the one place a
draft's screen is replaced (`redraw`).
"""

from .pages import HTML_LIMIT, PICTURE_HTML_LIMIT, check_html, html_limit
from .routing import slug


class EditRefused(ValueError):
    """A change sent as edits cannot be made on the screen it was written for. The text
    is for the planner: what did not fit, and what to send instead (it is asked once
    more in the same request, planner.claude_cli). Nothing has been changed."""


def apply_edits(html, edits):
    """The page with every edit made, in order: `find` gives way to `replace`, where it
    occurs once, or everywhere with `all`. An edit whose text is not there, or is there
    more than once without `all`, refuses the whole change: the page is returned
    complete or not at all, never half edited."""
    for number, edit in enumerate(edits, 1):
        found = html.count(edit["find"])
        if not found:
            raise EditRefused(
                "edit %d was not made: its find text is not in the html. Copy it character for "
                "character from the html you were given (the same quotes, spaces and order of "
                "attributes), and keep it short" % number
            )
        if found > 1 and not edit.get("all"):
            raise EditRefused(
                "edit %d was not made: its find text occurs %d times in the html. Copy a little "
                "more around the one you mean so that it occurs once, or set all to true to "
                "change every one" % (number, found)
            )
        html = html.replace(edit["find"], edit["replace"])
    return html


def changed_html(html, arguments, limit=HTML_LIMIT):
    """The screen a draft action asks for, from the screen there is (`html`, or None):
    the whole page it sends, the page with its edits made, or the page as it is.
    `limit`: the size a skill's (HTML_LIMIT) or a picture's (PICTURE_HTML_LIMIT) may have."""
    edits = arguments.get("edits")
    if edits and arguments.get("html") is not None:
        raise EditRefused("html and edits were both sent: send the whole page as html, or edits, not both")
    if not edits:
        return html if arguments.get("html") is None else arguments["html"]
    if not html:
        raise EditRefused(
            "edits change a screen whose html you were given, and you were not given this one: "
            "send the complete html, or for a saved picture that is not on screen open it first"
        )
    try:
        return check_html(apply_edits(html, edits), limit)
    except EditRefused:
        raise
    except ValueError as error:
        # The edited page is too long, or reaches outside the page.
        raise EditRefused("the page these edits give is refused: " + str(error)) from None


def redraw(base, arguments):
    """The one place a draft's screen is replaced, for a skill and for a picture: by
    the whole page the plan sends, or by its edits made on the page there is. A
    refused edit leaves the draft exactly as it was (changed_html raises first)."""
    limit = PICTURE_HTML_LIMIT if base.get("kind") == "picture" else HTML_LIMIT
    html = changed_html(base.get("html"), arguments, limit)
    if html is not None:
        base["html"] = html


def shown_html(view, action, name):
    """The markup the planner was given for the screen this draft action changes, or None
    when it was given none: what its edits were written against. `view` is the
    custom_skill state of the request (SkillStore.context)."""
    draft = view.get("draft")
    if draft:
        # While building, the draft on screen is what any draft action changes.
        return draft.get("html")
    for key, kinds in (("unsaved_draft", ("skill.draft", "picture.draft")), ("picture", ("picture.draft",))):
        source = view.get(key) or {}
        if action in kinds and source.get("html") and slug(source.get("name") or "x") == slug(name):
            return source["html"]
    return None


def check_edits(actions, view):
    """Try a plan's edits on the markup the planner was given, and a draft's own actions on
    its data, before anything is carried out: raises EditRefused with what to tell the
    planner. The store makes the edits again on its own copy when the plan is carried out
    (redraw)."""
    for item in actions:
        arguments = item["arguments"]
        if item["action"] == "skill.draft" and arguments.get("actions"):
            from .sandbox import check_actions, try_all
            from .store import parse_data

            try:
                data = arguments.get("data")
                if data is None:
                    shown = view.get("draft") or next(
                        (
                            s
                            for s in view.get("saved") or []
                            if slug(s.get("name") or "x") == slug(arguments["name"])
                        ),
                        {},
                    )
                    data = shown.get("data") or {}
                try_all(check_actions(arguments["actions"]), parse_data(data))
            except ValueError as refused:
                raise EditRefused("skill.draft: %s" % refused) from None
        if item["action"] in ("skill.draft", "picture.draft") and arguments.get("edits"):
            try:
                changed_html(
                    shown_html(view, item["action"], arguments["name"]), arguments, html_limit(item["action"])
                )
            except EditRefused as refused:
                raise EditRefused("%s: %s" % (item["action"], refused)) from None
