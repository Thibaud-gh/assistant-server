"""Pictures and the gallery: the pages the store draws for them.

A picture is a name and one animated screen (`PICTURE_KEYS`). Full screen it is drawn
in the shared page (pages.page) with what the host puts over it: the "in progress"
banner while it is a draft, the way back to the gallery and to the next and previous
picture once it is saved (`picture_page`). Its whole screen must fit one device packet
(`picture_fits`).

The gallery is a page of miniatures (`gallery_page`), split into pages that each fit a
packet (`gallery_pages`). A 2D picture's miniature is the picture itself, alive in a
sandboxed frame (`miniature`); a picture that loads a page library (a 3D scene) is a still
(`still_tile`): the JPEG its full-screen page took of itself (`check_poster`,
`current_poster`), or a drawn cube until it has one.
"""

import base64
import hashlib
import html as markup
import json
import re

from .pages import (
    COLOURS,
    PAGE,
    PICTURE_HTML_LIMIT,
    POSTER_LIMIT,
    POSTER_PREFIX,
    SNAPSHOT,
    WORKING,
    loads_library,
    page,
    screen_markup,
)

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

# ---- a picture full screen -----------------------------------------------------
# What the host draws over a picture has its own tag names and inline styles, so the
# picture's CSS (svg{width:100vw}, div{position:absolute}) does not reach it.
OVER = "position:fixed;display:block;box-sizing:border-box;margin:0;padding:0;z-index:2147483000;"
AMBER = "#ffc43d"
# An unsaved picture says so itself: a draft's own banner reads "SKILL IN PROGRESS",
# so a picture's draft is sent as an ordinary screen with this frame and label in the
# page (no app change). They let every touch through to the picture.
BANNER = (
    '<assistant-f style="' + OVER + "left:0;top:0;right:0;bottom:0;pointer-events:none;"
    "border:4px solid " + AMBER + '"></assistant-f>'
    '<assistant-t style="' + OVER + "left:14px;top:12px;padding:6px 14px;border-radius:10px;"
    "pointer-events:none;background:" + AMBER + ';color:#221800;font:bold 16px sans-serif">'
    'PICTURE IN PROGRESS<assistant-s style="font-weight:normal"> · not saved yet · '
    "say what to change, or “save it”</assistant-s></assistant-t>"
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
# (SkillStore.navigate); the picture's own data is not involved.
GO = "<script>function __assistantGo(d){try{AssistantBridge.post(JSON.stringify(d))}catch(e){}}</script>"


def button(move):
    return (
        '<assistant-b style="%s%s" onclick="event.stopPropagation();__assistantGo({_gallery:\'%s\'})">'
        '<assistant-i style="%s"></assistant-i></assistant-b>' % (BUTTON, PLACES[move], move, GLYPHS[move])
    )


def picture_page(html, draft=False, neighbours=False):
    """A picture's document: the picture, and over it the "in progress" banner while it
    is unsaved, or the way back to the gallery and (with other pictures) to the next
    and the previous one once it is saved. A 3D picture's page takes its still (SNAPSHOT)."""
    head = SNAPSHOT if loads_library(html) else ""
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


# ---- a 3D picture's still (taken by pages.SNAPSHOT) ------------------------------
POSTER_MAX = (320, 200)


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


# ---- the gallery -----------------------------------------------------------------
# A miniature is the picture itself, alive, in a frame of the gallery's page. Its bridge
# has no way out: touching a miniature opens the picture, it does not change it. It loads
# no page library: a 3D picture is a still in the gallery (still_tile). It never shows the
# "working on it" sign either, so that is left out: each tile on a gallery page carries
# this document, and the room saved is room for larger pictures.
FRAME = re.sub(r"try\{window\.AssistantBridge[^}]*\}catch\(e\)\{\}", "", PAGE)
FRAME = re.sub(r"\n@-webkit-keyframes assistant-working.*\n@keyframes assistant-working[^\n]*\}\}", "", FRAME)
FRAME = re.sub(r"window\.__assistantSign=function.*?appendChild\(e\)\};\n", "", FRAME, flags=re.S)
FRAME = (
    FRAME.replace("window.__assistantSign(on)", "").replace("<!--LIBRARIES-->", "").replace("<!--HEAD-->", "")
)
GALLERY_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; child-src about:; frame-src about:">
<style>html,body{margin:0;height:100%;overflow:hidden;background:<!--background-->;color:<!--text-->;font-family:sans-serif;-webkit-user-select:none;user-select:none}
#g{position:absolute;left:0;top:0;right:0;bottom:0;display:-webkit-flex;display:flex;-webkit-flex-wrap:wrap;flex-wrap:wrap;-webkit-align-content:center;align-content:center;-webkit-justify-content:center;justify-content:center}
.t{position:relative;width:30vw;margin:1.2vh 1.1vw}
.m{position:relative;width:30vw;height:30vh;overflow:hidden;border-radius:12px;background:<!--tile-->;box-shadow:0 0 0 2px <!--rule-->}
.m iframe{display:block;width:100vw;height:100vh;border:0;pointer-events:none;-webkit-transform:scale(.3);transform:scale(.3);-webkit-transform-origin:0 0;transform-origin:0 0}
.m img,.m svg{display:block;width:100%;height:100%;object-fit:cover}
.d{position:absolute;right:8px;top:8px;padding:2px 9px;border-radius:9px;background:rgba(8,16,24,.7);color:#ffc43d;font:bold 16px sans-serif}
.n{height:9vh;line-height:9vh;font-size:26px;font-weight:bold;text-align:center;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h{position:absolute;left:0;top:0;right:0;bottom:0}
.t:active .m{box-shadow:0 0 0 4px <!--accent-->}
.paged .t,.paged .m{width:26vw}.paged .m{height:26vh}
.paged .m iframe{-webkit-transform:scale(.26);transform:scale(.26)}
.a{position:absolute;top:50%;margin-top:-34px;width:68px;height:68px;border-radius:34px;box-sizing:border-box;background:<!--button-->;border:2px solid rgba(255,255,255,.75)}
.a i{position:absolute;top:22px;width:20px;height:20px;box-sizing:border-box;-webkit-transform:rotate(45deg);transform:rotate(45deg)}
.l{left:4px}.l i{left:26px;border-left:5px solid #fff;border-bottom:5px solid #fff}
.r{right:4px}.r i{left:18px;border-right:5px solid #fff;border-top:5px solid #fff}
.p{position:absolute;left:0;right:0;bottom:1vh;text-align:center;font-size:18px;color:<!--muted-->}
.e{margin:auto;font-size:28px;text-align:center;line-height:1.6;color:<!--muted-->}</style>
<script>function go(d){try{AssistantBridge.post(JSON.stringify(d))}catch(e){}}</script>
</head><body><!--GALLERY--></body></html>"""
# In the page's colours (pages.COLOURS).
for _name, _value in COLOURS.items():
    GALLERY_PAGE = GALLERY_PAGE.replace("<!--%s-->" % _name, _value)
# The drawn tiles, when there is no still or no live miniature: a cube for a 3D picture,
# hills under a sun for a 2D one too large for a live frame on a gallery page.
DRAWN = (
    '<svg viewBox="0 0 160 100" preserveAspectRatio="xMidYMid slice">'
    '<rect width="160" height="100" fill="' + COLOURS["rule"] + '"/>%s</svg>'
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
        '<div id="g"><div class="e">No pictures yet.<br>Say “%s a new animated picture”.</div></div>' % said
    )


def script_json(value):
    """JSON that is safe inside a <script> element."""
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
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
    if loads_library(picture["html"]):
        return still_tile(picture)
    drawn = "<script>window.__assistantShow(%s,%s)</script>" % (
        script_json(picture.get("data") or {}),
        script_json(picture.get("state")),
    )
    document = FRAME.replace("<!--SCREEN-->", screen_markup(picture["html"], PICTURE_HTML_LIMIT) + drawn)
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
