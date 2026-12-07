"""Custom skills, made by voice: a saved prompt, an HTML screen and a small data object.

The device has one custom-skill state at a time: closed, building (the skill
builder, itself a skill, with a live draft) or open (a saved skill in use). The
planner proposes skill.* actions; this store validates and commits them and the
device renders the screen in a network-blocked WebView. Screen taps change the
data here directly, without a model turn.

A picture is the lighter kind: a name and one animated screen, with
no instructions or trigger phrases, kept in the gallery (picture.* actions). The
planner sees saved pictures as names; it gets the markup of one picture only, the
draft being made or the saved picture on screen. The gallery is a page this store draws.

A change to a screen is sent as edits: exact find-and-replace steps on the
markup the planner was given, made here all at once or not at all (apply_edits). While a
request about a draft or a picture is planned, the page shows a small "working on it"
sign (CustomSkillStore.working_screen).
"""

import base64
import copy
import hashlib
import html as markup
import json
from pathlib import Path
import re
import threading
import time

from .. import wording

SKILL_FILE = Path(__file__).with_name("SKILL.md")
HTML_LIMIT = 16000
# A picture is all in its html (no data, no instructions), and a 3D one carries its scene
# in code: it may be larger than a skill's screen. Its full screen must still fit one
# device packet (picture_fits).
PICTURE_HTML_LIMIT = 24000
DATA_LIMIT = 4000
# What the screen itself keeps (Echo.setState: a drawing's strokes, a game's board).
# It never reaches the planner, so it can be larger than the data; with the largest
# page it still fits a 64 KiB device packet.
STATE_LIMIT = 16000
# After this long without a skill action or tap the device stops routing every
# request to the open skill; its name and triggers still reach it.
ENGAGED_S = {"open": 300, "building": 900}
# A lane turn that asked a question or changed a skill keeps the next replies in
# the lane even before any draft exists ("create a skill" -> "what should it
# show?" -> "a star chart").
CONVERSATION_S = 180
# After any reply that names a saved skill ("your Chore Chart is saved"), short
# follow-ups such as "open", "yes" or "show it to me" belong to that skill.
MENTION_S = 120
FORBIDDEN_HTML = re.compile(
    r"<\s*(?:iframe|object|embed|link|base|form|meta|frame|applet)\b"
    r"|(?:src|href|action|srcset|poster)\s*=\s*[\"']?\s*(?:[a-z][a-z0-9+.-]*:)?//"
    r"|@import|url\(\s*[\"']?\s*(?:https?:)?//"
    r"|\b(?:fetch|XMLHttpRequest|WebSocket|EventSource|importScripts|sendBeacon)\b|\bimport\s*\(",
    re.I,
)
# A device may carry three.js r160 for skill screens at this address: this one script tag
# is the only external load a screen may have.
THREE_JS_URL = "https://appassets.androidplatform.net/three.min.js"
THREE_JS_TAG = re.compile(
    r"<script\s+src\s*=\s*([\"'])%s\1\s*>\s*</script\s*>" % re.escape(THREE_JS_URL), re.I
)
# Read only on a skill turn whose device announced it (turn.py sets _three_js for
# planner.contract.turn_notes): no page needs it on an older app, where it stays blank.
# A 3D picture runs only full screen; in the gallery it is a still (still_tile): six WebGL
# scenes at once are too much for the device.
THREE_JS_NOTE = (
    'A skill or picture screen can draw in 3D: put <script src="%s"></script> before its own '
    "script, then use window.THREE (three.js r160, the core only: no addons, controls, loaders "
    "or modules). Only when 3D was asked for or clearly helps; otherwise draw as usual. The "
    "device is slow: a small low-poly scene, renderer.setPixelRatio(1), a few thousand points "
    "at most, one WebGLRenderer, draw each frame in requestAnimationFrame, and stop the "
    "animation loop while document.hidden." % THREE_JS_URL
)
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
# The gallery's screen and its row in a device's menu.
GALLERY_NAME = "Gallery"
# Miniatures on one gallery page, and the room one page may take of the 64 KiB packet
# a device accepts (JSON-encoded): with the gallery page around it and the packet's own
# fields, 61,000 leaves over 1 KB spare (tested). A page holds fewer when its pictures
# are large: two pictures of 24,000 characters share one.
GALLERY_TILES = 6
GALLERY_BUDGET = 61000
# What a picture is, saved or as a draft. `data` only for a picture whose screen draws
# from it (the scenes first saved as skills); `state` is what its screen keeps; `poster`
# the still a 3D picture's page took of itself, for the gallery (check_poster).
PICTURE_KEYS = ("name", "html", "data", "state", "poster", "created_at", "saved_at", "from_skill")
CLOSE = re.compile(
    r"(?:(?:okay|ok|alright|thanks|thank you)[, ]+)*"
    r"(?:close (?:it|this|that|the (?:skill|screen|chart|builder|calendar|picture|gallery))|go back|exit|"
    r"(?:i'm|i am|we're|we are) done|that's all|leave (?:it|the builder))(?: (?:please|thanks|thank you|for now))*",
    re.I,
)


def instructions():
    """The skill builder's rules, as the planner reads them (package data, through the
    integration's wording)."""
    return wording.apply(SKILL_FILE.read_text().split("---", 2)[-1].strip())


def words(text):
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", str(text).lower().replace("’", "'")).split())


def slug(name):
    value = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")
    if not value:
        raise ValueError("Skill name needs letters or digits")
    return value[:40]


def offers_actions(view):
    """Whether the planner gets the skill actions outside the lane: always, since a new
    skill may be asked for in any words. Offered only with something saved, "Make a
    whack-a-mole game I can play on the screen" got a spoken game and "Save it." got
    "I can't save games"."""
    return True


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


def check_html(html, limit=HTML_LIMIT):
    """Reject anything that reaches outside the page. The WebView also blocks the network.
    `limit`: HTML_LIMIT for a skill's screen, PICTURE_HTML_LIMIT for a picture."""
    if not isinstance(html, str) or not 20 <= len(html) <= limit:
        raise ValueError("Skill screen must be 20 to %d characters of HTML" % limit)
    if any(ord(c) < 32 and c not in "\n\t\r" for c in html):
        raise ValueError("Control characters in skill screen")
    match = FORBIDDEN_HTML.search(THREE_JS_TAG.sub("", html))
    if match:
        raise ValueError("Skill screen may not load or contact anything external: " + match[0][:30])
    if len(json.dumps(html)) > (40000 if limit <= HTML_LIMIT else 48000):
        # As sent (JSON-escaped). A picture is measured again with its page, data and
        # state when it is drawn or touched (picture_fits).
        raise ValueError("Skill screen is too large to send to the device")
    # A screen without window.render is a still picture (a drawing of a dog):
    # the page draws it as it is, so it is not refused.
    return html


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


def shown_html(view, action, name):
    """The markup the planner was given for the screen this draft action changes, or None
    when it was given none: what its edits were written against. `view` is the
    custom_skill state of the request (CustomSkillStore.context)."""
    draft = view.get("draft")
    if draft:
        # While building, the draft on screen is what any draft action changes.
        return draft.get("html")
    for key, kinds in (("unsaved_draft", ("skill.draft", "picture.draft")), ("picture", ("picture.draft",))):
        source = view.get(key) or {}
        if action in kinds and source.get("html") and slug(source.get("name") or "x") == slug(name):
            return source["html"]
    return None


def html_limit(action):
    """How long the html of a draft action may be: a picture's is larger."""
    return PICTURE_HTML_LIMIT if str(action).startswith("picture.") else HTML_LIMIT


def check_edits(actions, view):
    """Try a plan's edits on the markup the planner was given, and a draft's own actions on
    its data, before anything is carried out: raises EditRefused with what to tell the
    planner. The store makes the edits again on its own copy when the plan is carried out
    (CustomSkillStore._redraw)."""
    for item in actions:
        arguments = item["arguments"]
        if item["action"] == "skill.draft" and arguments.get("actions"):
            from .sandbox import check_actions, try_all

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


# The "working on it" sign: a change to a picture takes 9 to 14 s of silence, and people
# said the wake word again and again while waiting. While a request
# about the draft or picture on screen is planned, the host sends the same screen again
# with WORKING true in its data (CustomSkillStore.working_screen): the page is the same
# text, so the device does not load it again, and its __echoShow takes the mark out of the
# data, shows the sign and draws nothing again (what a finger is drawing meanwhile stays).
# WORKING false, or any ordinary screen, takes the sign away. It is drawn over the screen
# with its own tag names and inline styles, like a picture's banner, and lets touches through.
WORKING = "__echoWorking"
SIGN_STYLE = (
    "position:fixed;display:block;box-sizing:border-box;margin:0;left:50%;bottom:18px;width:184px;"
    "height:72px;margin-left:-92px;padding:0;border-radius:36px;background:rgba(8,16,24,.82);"
    "border:3px solid rgba(255,255,255,.85);z-index:2147483001;pointer-events:none"
)
SIGN_DOT = (
    "position:absolute;display:block;box-sizing:border-box;margin:0;padding:0;top:24px;width:26px;"
    "height:26px;border-radius:13px;-webkit-animation:echo-working 1.05s ease-in-out infinite;"
    "animation:echo-working 1.05s ease-in-out infinite;"
)
SIGN = "".join(
    '<echo-d style="%sleft:%dpx;background:%s;-webkit-animation-delay:%s;animation-delay:%s"></echo-d>'
    % (SIGN_DOT, left, colour, delay, delay)
    for left, colour, delay in ((30, "#ffc43d", "0s"), (76, "#60e2c3", ".16s"), (122, "#ff7eb6", ".32s"))
)
PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline' https://appassets.androidplatform.net/three.min.js; img-src data:">
<style>html,body{margin:0;height:100%;overflow:hidden;background:#0f1c26;color:#edf3f7;font-family:sans-serif;-webkit-user-select:none;user-select:none}canvas{touch-action:none}
@-webkit-keyframes echo-working{0%,55%,100%{-webkit-transform:translateY(0);opacity:.65}28%{-webkit-transform:translateY(-14px);opacity:1}}
@keyframes echo-working{0%,55%,100%{transform:translateY(0);opacity:.65}28%{transform:translateY(-14px);opacity:1}}</style>
<script>
window.__echoDraw=function(d,s){window.__echoData=d;if(s!==undefined)window.__echoState=s;window.__echoDrawn=true;try{if(window.render)window.render(d,window.__echoState)}catch(e){document.body.setAttribute('data-error',String(e))}};
window.__echoSign=function(on){var e=document.getElementById('__echoWorking');if(!on){if(e)e.parentNode.removeChild(e);return}
if(e||!document.body)return;e=document.createElement('echo-w');e.id='__echoWorking';e.setAttribute('style','<!--SIGN_STYLE-->');e.innerHTML='<!--SIGN-->';document.body.appendChild(e)};
window.__echoShow=function(d,s){var marked=!!d&&Object.prototype.hasOwnProperty.call(d,'<!--WORKING-->'),on=marked&&!!d['<!--WORKING-->'];
if(marked)delete d['<!--WORKING-->'];if(!(marked&&window.__echoDrawn))window.__echoDraw(d,s);window.__echoSign(on)};
window.Echo={limit:16000,state:function(){return window.__echoState===undefined?null:window.__echoState},
setData:function(d){try{window.EchoBridge&&EchoBridge.post(JSON.stringify(d))}catch(e){}window.__echoDraw(d)},
setState:function(s){var t=JSON.stringify(s===undefined?null:s);if(t.length>16000)return false;window.__echoState=s===undefined?null:s;try{window.EchoBridge&&EchoBridge.save&&EchoBridge.save(t)}catch(e){}return true}};
</script><!--HEAD--></head><body><!--SCREEN--></body></html>"""
PAGE = (
    PAGE.replace("<!--SIGN_STYLE-->", SIGN_STYLE)
    .replace("<!--SIGN-->", SIGN)
    .replace("<!--WORKING-->", WORKING)
)


# An unquoted attribute value written right against "/>" swallows the slash, so the tag
# is not closed and, inside an svg, everything after it is drawn inside that tag: nothing
# shows (a forest and a beach came up black: fill=url(#g)/>). A space
# before the slash closes the tag as it was meant, wherever the markup is written.
UNCLOSED = re.compile(r"""(=[^\s"'`<>=/][^\s"'`<>=]*)/>""")


# Names the page itself owns for good: a script declaring one of them at its top level
# ("function top(){...}", "let location") is refused by the browser as a whole and none of
# it runs (a whack-a-mole game came up as an empty field with a dead Start
# button: its script had function top() and function stop()).
OWNED = r"(?:top|location|window|document)"
CLAIMS = re.compile(r"\bfunction\s+%s\s*\(|\b(?:let|const|class)\s+%s\b" % (OWNED, OWNED))
SCRIPT = re.compile(r"(<script\b[^>]*>)(.*?)(</script>)", re.S | re.I)
DECLARED = re.compile(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\(")


def own_scope(html):
    """The page with each script that claims one of those names run inside a function of
    its own, where the name is its own; its functions are still reachable by name from the
    page's onclick attributes. Every other script is left exactly as written."""

    def scoped(match):
        opening, body, closing = match.groups()
        if not CLAIMS.search(body):
            return match.group(0)
        names = sorted(set(DECLARED.findall(body)) - {"top", "location", "window", "document"})
        exports = "".join("if(typeof %s=='function')window.%s=%s;" % (n, n, n) for n in names)
        return "%s(function(){%s\n;%s})();%s" % (opening, body, exports, closing)

    return SCRIPT.sub(scoped, html)


def page(html, over="", head="", limit=HTML_LIMIT):
    """The complete document the device loads: no network, one bridge call for taps.
    `over`: what the host itself draws over the screen (a picture's arrows, its banner);
    `head`: the host's own script that runs before the screen's (a 3D picture's SNAPSHOT)."""
    screen = own_scope(UNCLOSED.sub(r"\1 />", check_html(html, limit)))
    return PAGE.replace("<!--HEAD-->", head).replace("<!--SCREEN-->", screen + over)


# ---- pictures and the gallery ------------------------------------------------
# What the host draws over a picture has its own tag names and inline styles, so the
# picture's CSS (svg{width:100vw}, div{position:absolute}) does not reach it.
OVER = "position:fixed;display:block;box-sizing:border-box;margin:0;padding:0;z-index:2147483000;"
AMBER = "#ffc43d"
# An unsaved picture says so itself: a draft's own banner reads "SKILL IN PROGRESS",
# so a picture's draft is sent as an ordinary screen with this frame and label in the
# page (no app change). They let every touch through to the picture.
BANNER = (
    '<echo-f style="' + OVER + "left:0;top:0;right:0;bottom:0;pointer-events:none;"
    "border:4px solid " + AMBER + '"></echo-f>'
    '<echo-t style="' + OVER + "left:14px;top:12px;padding:6px 14px;border-radius:10px;"
    "pointer-events:none;background:" + AMBER + ';color:#221800;font:bold 16px sans-serif">'
    'PICTURE IN PROGRESS<echo-s style="font-weight:normal"> \u00b7 not saved yet \u00b7 '
    "say what to change, or \u201csave it\u201d</echo-s></echo-t>"
)
BUTTON = (
    OVER + "width:68px;height:68px;border-radius:34px;background:rgba(8,16,24,.5);"
    "border:2px solid rgba(255,255,255,.75);"
)
MARK = "position:absolute;display:block;box-sizing:border-box;"
ARROW = MARK + "top:22px;width:20px;height:20px;-webkit-transform:rotate(45deg);transform:rotate(45deg);"
GLYPHS = {
    "previous": ARROW + "left:26px;border-left:5px solid #fff;border-bottom:5px solid #fff",
    "next": ARROW + "left:18px;border-right:5px solid #fff;border-top:5px solid #fff",
    # Four squares: the gallery's grid.
    "grid": MARK + "left:17px;top:17px;width:10px;height:10px;border-radius:2px;background:#fff;"
    "box-shadow:20px 0 #fff,0 20px #fff,20px 20px #fff",
}
PLACES = {
    "previous": "left:10px;top:50%;margin-top:-34px",
    "next": "right:10px;top:50%;margin-top:-34px",
    "grid": "left:10px;top:10px",
}
# A touch on them reaches the store as a tap whose only content is where to go
# (CustomSkillStore.navigate); the picture's own data is not involved.
GO = "<script>function __echoGo(d){try{EchoBridge.post(JSON.stringify(d))}catch(e){}}</script>"


def button(move):
    return (
        '<echo-b style="%s%s" onclick="event.stopPropagation();__echoGo({_gallery:\'%s\'})">'
        '<echo-i style="%s"></echo-i></echo-b>' % (BUTTON, PLACES[move], move, GLYPHS[move])
    )


def three_d(html):
    """Whether a screen loads the device's three.js (a 3D scene)."""
    return bool(THREE_JS_TAG.search(html or ""))


# ---- a 3D picture's still ------------------------------------------------------
# In the gallery a 3D picture is a still, never a live scene. While it is open full
# screen (a draft or saved), the page's own wrapper takes one small JPEG of the running
# scene and posts it like a tap: {"_poster": "data:image/jpeg;base64,..."}. The store
# keeps it with the picture (`poster`, for the html it was taken of) and the gallery tile
# shows it; until then, or when none can be taken, a drawn tile (still_tile).
#
# A WebGL canvas without preserveDrawingBuffer can be read only right after a draw, in
# the same task. The wrapper does not set that flag (it can cost every frame on the
# device's tiled GPU): it notes the WebGL canvases the page makes and copies them right
# after a requestAnimationFrame callback, once the scene has run for POSTER_WAIT_MS. A
# copy that is all one colour (taken after a callback that drew nothing) is tried again
# on later frames. The device's bridge takes at most 4000 characters a post, so the
# image is made smaller (quality, then size) until it fits POSTER_LIMIT.
POSTER = "_poster"
POSTER_PREFIX = "data:image/jpeg;base64,"
POSTER_LIMIT = 3900
POSTER_WIDTH = 240
POSTER_MAX = (320, 200)
POSTER_WAIT_MS = 1500
SNAPSHOT = """<script>(function(){
var P=HTMLCanvasElement.prototype,get=P.getContext,raf=window.requestAnimationFrame,gl=[],first=0,frames=0,tries=0,done=false;
P.getContext=function(kind){var c=get.apply(this,arguments);if(c&&/webgl/i.test(String(kind))&&gl.indexOf(this)<0)gl.push(this);return c};
function snap(){var w=innerWidth,h=innerHeight;if(!w||!h)return false;
var W=<!--WIDTH-->,H=Math.min(150,Math.round(W*h/w)),c=document.createElement('canvas');c.width=W;c.height=H;var x=c.getContext('2d');
var bg=getComputedStyle(document.body).backgroundColor;x.fillStyle=!bg||/^rgba\\(.*,\\s*0\\)$/.test(bg)?'#0f1c26':bg;x.fillRect(0,0,W,H);
for(var i=0;i<gl.length;i++){var r=gl[i].getBoundingClientRect();if(r.width>0&&r.height>0)x.drawImage(gl[i],r.left*W/w,r.top*H/h,r.width*W/w,r.height*H/h)}
var d=x.getImageData(0,0,W,H).data,lo=255,hi=0;for(var k=0;k<d.length;k+=28){var v=(3*d[k]+6*d[k+1]+d[k+2])/10;if(v<lo)lo=v;if(v>hi)hi=v}
if(hi-lo<12)return false;
for(var s=0;s<3;s++){var o=c;if(s){o=document.createElement('canvas');o.width=Math.round(W*(1-.2*s));o.height=Math.round(H*(1-.2*s));o.getContext('2d').drawImage(c,0,0,o.width,o.height)}
for(var q=.7;q>.2;q-=.12){var u=o.toDataURL('image/jpeg',q);if(u.indexOf('<!--PREFIX-->')==0&&u.length<=<!--LIMIT-->){try{EchoBridge.post(JSON.stringify({<!--KEY-->:u}))}catch(e){}return true}}}
return true}
window.requestAnimationFrame=function(f){return raf.call(window,function(t){f(t);if(done||!gl.length)return;if(!first)first=t;frames++;
if(frames>=30&&t-first>=<!--WAIT-->){try{if(snap()||++tries>=20)done=true}catch(e){done=true}}})};
})();</script>"""
SNAPSHOT = (
    SNAPSHOT.replace("<!--WIDTH-->", str(POSTER_WIDTH))
    .replace("<!--PREFIX-->", POSTER_PREFIX)
    .replace("<!--LIMIT-->", str(POSTER_LIMIT))
    .replace("<!--KEY-->", POSTER)
    .replace("<!--WAIT-->", str(POSTER_WAIT_MS))
)


def jpeg_size(raw):
    """(width, height) of a baseline or progressive JPEG, or None when it is not one."""
    if raw[:3] != b"\xff\xd8\xff" or not raw.endswith(b"\xff\xd9"):
        return None
    at = 2
    while at + 9 < len(raw):
        if raw[at] != 0xFF:
            return None
        marker = raw[at + 1]
        if marker == 0xFF:
            at += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            at += 2
            continue
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(raw[at + 7 : at + 9], "big"), int.from_bytes(raw[at + 5 : at + 7], "big")
        at += 2 + int.from_bytes(raw[at + 2 : at + 4], "big")
    return None


def check_poster(value):
    """A 3D picture's still as its page sent it: a small JPEG data URI, or ValueError."""
    if not isinstance(value, str) or not value.startswith(POSTER_PREFIX):
        raise ValueError("A picture's still must be a JPEG data URI")
    if len(value) > POSTER_LIMIT:
        raise ValueError("A picture's still exceeds %d characters" % POSTER_LIMIT)
    try:
        raw = base64.b64decode(value[len(POSTER_PREFIX) :], validate=True)
    except ValueError:
        raise ValueError("A picture's still is not base64") from None
    size = jpeg_size(raw)
    if not size or not (0 < size[0] <= POSTER_MAX[0] and 0 < size[1] <= POSTER_MAX[1]):
        raise ValueError("A picture's still must be a JPEG of at most %dx%d" % POSTER_MAX)
    return value


def html_key(html):
    """What a still was taken of: a changed picture needs a new one."""
    return hashlib.sha256(html.encode()).hexdigest()[:16]


def current_poster(picture):
    """The picture's still when it was taken of its html as it is now, else None."""
    poster = picture.get("poster")
    if not isinstance(poster, dict) or poster.get("of") != html_key(picture.get("html") or ""):
        return None
    try:
        return check_poster(poster.get("image"))
    except ValueError:
        return None


def picture_page(html, draft=False, neighbours=False):
    """A picture's document: the picture, and over it the "in progress" banner while it
    is unsaved, or the way back to the gallery and (with other pictures) to the next
    and the previous one once it is saved. A 3D picture's page takes its still (SNAPSHOT)."""
    head = SNAPSHOT if three_d(html) else ""
    if draft:
        return page(html, BANNER, head, PICTURE_HTML_LIMIT)
    moves = ("grid", "previous", "next") if neighbours else ("grid",)
    return page(html, "".join(button(move) for move in moves) + GO, head, PICTURE_HTML_LIMIT)


# What a device receives for one screen: the skill.state event the host sends
# (audio_protocol.encode_event: a 6-byte header and compact JSON, with the session and
# connection ids). A device refuses a larger packet and drops the connection.
PACKET_LIMIT = 65536
PACKET_SPARE = 512


def packet_bytes(screen):
    body = {"name": "skill.state", "data": {"session": "0" * 36, "skill": screen, "connection": "0" * 36}}
    return 6 + len(json.dumps(body, separators=(",", ":")).encode())


def picture_fits(picture):
    """Refuse a picture whose full screen (its html in the page, with the banner or the
    buttons, its data and what its screen keeps) would not fit one device packet."""
    for draft in (True, False):
        screen = {
            "status": "open",
            "revision": 10**9,
            "name": picture["name"],
            "page": picture_page(picture["html"], draft=draft, neighbours=True),
            "data": {**(picture.get("data") or {}), WORKING: True},
            "badge": "PICTURE",
            "draft": True,
        }
        if picture.get("state") is not None:
            screen["state"] = picture["state"]
        if packet_bytes(screen) > PACKET_LIMIT - PACKET_SPARE:
            raise ValueError("The picture is too large to send to the device")
    return picture


# A miniature is the picture itself, alive, in a frame of the gallery's page. Its Echo
# has no way out: touching a miniature opens the picture, it does not change it. It loads
# no three.js: a 3D picture is a still in the gallery (still_tile). It never shows the
# "working on it" sign either, so that is left out: each tile on a gallery page carries
# this document, and the room saved is room for larger pictures.
FRAME = re.sub(r"try\{window\.EchoBridge[^}]*\}catch\(e\)\{\}", "", PAGE)
FRAME = re.sub(r"\n@-webkit-keyframes echo-working.*\n@keyframes echo-working[^\n]*\}\}", "", FRAME)
FRAME = re.sub(r"window\.__echoSign=function.*?appendChild\(e\)\};\n", "", FRAME, flags=re.S)
FRAME = FRAME.replace("window.__echoSign(on)", "").replace(" " + THREE_JS_URL, "").replace("<!--HEAD-->", "")
GALLERY_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; child-src about:; frame-src about:">
<style>html,body{margin:0;height:100%;overflow:hidden;background:#0f1c26;color:#edf3f7;font-family:sans-serif;-webkit-user-select:none;user-select:none}
#g{position:absolute;left:0;top:0;right:0;bottom:0;display:-webkit-flex;display:flex;-webkit-flex-wrap:wrap;flex-wrap:wrap;-webkit-align-content:center;align-content:center;-webkit-justify-content:center;justify-content:center}
.t{position:relative;width:30vw;margin:1.2vh 1.1vw}
.m{position:relative;width:30vw;height:30vh;overflow:hidden;border-radius:12px;background:#0b141c;box-shadow:0 0 0 2px #2b4152}
.m iframe{display:block;width:100vw;height:100vh;border:0;pointer-events:none;-webkit-transform:scale(.3);transform:scale(.3);-webkit-transform-origin:0 0;transform-origin:0 0}
.m img,.m svg{display:block;width:100%;height:100%;object-fit:cover}
.d{position:absolute;right:8px;top:8px;padding:2px 9px;border-radius:9px;background:rgba(8,16,24,.7);color:#ffc43d;font:bold 16px sans-serif}
.n{height:9vh;line-height:9vh;font-size:26px;font-weight:bold;text-align:center;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h{position:absolute;left:0;top:0;right:0;bottom:0}
.t:active .m{box-shadow:0 0 0 4px #60e2c3}
.paged .t,.paged .m{width:26vw}.paged .m{height:26vh}
.paged .m iframe{-webkit-transform:scale(.26);transform:scale(.26)}
.a{position:absolute;top:50%;margin-top:-34px;width:68px;height:68px;border-radius:34px;box-sizing:border-box;background:#1c3040;border:2px solid rgba(255,255,255,.75)}
.a i{position:absolute;top:22px;width:20px;height:20px;box-sizing:border-box;-webkit-transform:rotate(45deg);transform:rotate(45deg)}
.l{left:4px}.l i{left:26px;border-left:5px solid #fff;border-bottom:5px solid #fff}
.r{right:4px}.r i{left:18px;border-right:5px solid #fff;border-top:5px solid #fff}
.p{position:absolute;left:0;right:0;bottom:1vh;text-align:center;font-size:18px;color:#9fb6c6}
.e{margin:auto;font-size:28px;text-align:center;line-height:1.6;color:#9fb6c6}</style>
<script>function go(d){try{EchoBridge.post(JSON.stringify(d))}catch(e){}}</script>
</head><body><!--GALLERY--></body></html>"""
# The drawn tiles, when there is no still or no live miniature: a cube for a 3D picture,
# hills under a sun for a 2D one too large for a live frame on a gallery page.
DRAWN = (
    '<svg viewBox="0 0 160 100" preserveAspectRatio="xMidYMid slice">'
    '<rect width="160" height="100" fill="#13283a"/>%s</svg>'
)
CUBE = (
    '<polygon points="80,22 106,36 80,50 54,36" fill="#60e2c3"/>'
    '<polygon points="54,36 80,50 80,80 54,66" fill="#2f8f7c"/>'
    '<polygon points="106,36 80,50 80,80 106,66" fill="#ffc43d"/>'
)
HILLS = (
    '<circle cx="118" cy="30" r="12" fill="#ffc43d"/>'
    '<polygon points="0,100 0,70 40,46 78,72 110,54 160,80 160,100" fill="#2f8f7c"/>'
)


def empty_gallery():
    """The gallery with nothing in it: how to make a picture, addressed by the assistant's
    name when it has one (text_norm.WAKE_WORDS)."""
    from ..text_norm import WAKE_WORDS

    said = "%s, create" % min(WAKE_WORDS).capitalize() if WAKE_WORDS else "Create"
    return (
        '<div id="g"><div class="e">No pictures yet.<br>Say \u201c%s a new animated picture\u201d.</div></div>'
        % said
    )


def script_json(value):
    """JSON that is safe inside a <script> element."""
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def attribute(text):
    """Text inside a single-quoted attribute (a miniature's srcdoc). Only & and ' need
    escaping there; < is escaped too, so no tag ("</script>", "<b>") stands in the
    gallery's page outside its own markup. A double quote stays as it is: it costs two
    characters in the JSON packet, &quot; six (pictures are written with them)."""
    return text.replace("&", "&amp;").replace("'", "&#39;").replace("<", "&lt;")


def tile(picture, inside, badge=""):
    """One gallery tile around what it shows; the layer over it takes the touch."""
    return (
        '<div class="t"><div class="m">%s%s</div><div class="n">%s</div>'
        "<div class=\"h\" onclick='go(%s)'></div></div>"
        % (
            inside,
            badge,
            markup.escape(picture["name"]),
            markup.escape(json.dumps({"_gallery": "open", "name": picture["name"]}), quote=True),
        )
    )


def still_tile(picture):
    """A 3D picture in the gallery: its still, or the drawn cube until one was taken."""
    poster = current_poster(picture)
    inside = '<img src="%s" alt="">' % poster if poster else DRAWN % CUBE
    return tile(picture, inside, '<i class="d">3D</i>')


def miniature(picture):
    """One gallery tile. A 2D picture is its own document, with its data and what its
    screen keeps, drawn at full size in a sandboxed frame and scaled down by the page's
    CSS. A 3D picture is a still (still_tile), and a 2D one whose live frame alone would
    not fit a gallery page is drawn hills: never a blank tile, never a live WebGL frame."""
    if three_d(picture["html"]):
        return still_tile(picture)
    drawn = "<script>window.__echoShow(%s,%s)</script>" % (
        script_json(picture.get("data") or {}),
        script_json(picture.get("state")),
    )
    document = FRAME.replace(
        "<!--SCREEN-->",
        own_scope(UNCLOSED.sub(r"\1 />", check_html(picture["html"], PICTURE_HTML_LIMIT))) + drawn,
    )
    live = tile(
        picture,
        '<iframe sandbox="allow-scripts" scrolling="no" tabindex="-1" srcdoc=\'%s\'></iframe>'
        % attribute(document),
    )
    if len(json.dumps(live)) > GALLERY_BUDGET:
        return tile(picture, DRAWN % HILLS)
    return live


def gallery_pages(pictures):
    """The gallery's pages, each a list of pictures: at most GALLERY_TILES, and fewer
    when their miniatures together would not fit a device packet."""
    pages, size = [], 0
    for picture in pictures:
        cost = len(json.dumps(miniature(picture)))
        if not pages or len(pages[-1]) == GALLERY_TILES or size + cost > GALLERY_BUDGET:
            pages.append([])
            size = 0
        pages[-1].append(picture)
        size += cost
    return pages


def gallery_page(pictures, index=0):
    """(the gallery document showing page `index`, that index within range)."""
    pages = gallery_pages(pictures)
    if not pages:
        return GALLERY_PAGE.replace("<!--GALLERY-->", empty_gallery()), 0
    index = max(0, min(index, len(pages) - 1))
    body = '<div id="g"%s>%s</div>' % (
        ' class="paged"' if len(pages) > 1 else "",
        "".join(miniature(picture) for picture in pages[index]),
    )
    if len(pages) > 1:
        for side, other in (("l", index - 1), ("r", index + 1)):
            body += "<div class=\"a %s\" onclick='go(%s)'><i></i></div>" % (
                side,
                markup.escape(json.dumps({"_gallery": "page", "page": other % len(pages)}), quote=True),
            )
        body += '<div class="p">%d / %d</div>' % (index + 1, len(pages))
    return GALLERY_PAGE.replace("<!--GALLERY-->", body), index


def validate_payload(action, arguments):
    if arguments.get("html") is not None:
        check_html(arguments["html"], html_limit(action))
    if arguments.get("data") is not None:
        parse_data(arguments["data"])
    if arguments.get("name") is not None:
        slug(arguments["name"])


def for_local_planner(view):
    """What the small local planner needs: which skills exist, not their contents."""
    return {
        "status": view.get("status", "closed"),
        "saved": [
            {"name": s.get("name"), "description": s.get("description")} for s in view.get("saved", [])
        ],
        **({"open": view["open"]} if view.get("open") else {}),
    }


def history_arguments(arguments):
    """Keep screens and data out of the rolling conversation history."""
    return {k: v for k, v in arguments.items() if k in {"name", "expected_revision"}}


def is_action(name):
    """A custom skill's or picture's action (skill.*, picture.*): this store's."""
    return str(name).startswith(("skill.", "picture."))


class CustomSkillStore:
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
        self.stamp = stamp
        for kind in ("skills", "pictures"):
            saved = {}
            for file in sorted((self.folder / kind).glob("*.json")):
                item = json.loads(file.read_text())
                saved[slug(item["name"])] = item
            setattr(self, kind, saved)
        shelf = {"skill": self.skills, "picture": self.pictures}.get(self._kind())
        if (
            self.session["status"] == "open"
            and shelf is not None
            and slug(self.session["name"] or "x") not in shelf
        ):
            self.session.update(status="closed", name=None, kind=None)

    # ---- persistence -------------------------------------------------------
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

    # ---- views -------------------------------------------------------------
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

    def _kind(self):
        """What is open on screen: a "skill", a "picture" or the "gallery"."""
        return self.session.get("kind") or "skill"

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

    def note_turn(self, continuing, building=False):
        """After a committed lane turn: keep the conversation in the lane, or let it go.
        `building`: the request asked for the builder, so its question is the builder's."""
        with self.lock:
            now = self.clock()
            building = building or now < self.session.get("building_until", 0)
            self.session["talking_until"] = now + CONVERSATION_S if continuing else 0
            self.session["building_until"] = now + CONVERSATION_S if continuing and building else 0
            self._save_session()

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

    # ---- changes -----------------------------------------------------------
    def apply(self, action, arguments, identity):
        from ..planner.actions import CATALOG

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
        self._redraw(base, arguments)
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

    @staticmethod
    def _redraw(base, arguments):
        """The one place a draft's screen is replaced, for a skill and for a picture: by
        the whole page the plan sends, or by its edits made on the page there is. A
        refused edit leaves the draft exactly as it was (changed_html raises first)."""
        limit = PICTURE_HTML_LIMIT if base.get("kind") == "picture" else HTML_LIMIT
        html = changed_html(base.get("html"), arguments, limit)
        if html is not None:
            base["html"] = html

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
        self._redraw(base, arguments)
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

    # ---- from the screen ---------------------------------------------------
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
            if not three_d(shown["html"]):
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
