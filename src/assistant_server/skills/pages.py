"""The page a skill's or a picture's screen is drawn in, and what keeps it inside the page.

A screen is markup the planner wrote. Before a device gets it, `check_html` refuses
anything that would reach outside the page (another document, a network call), and
`page` puts it in the one document every screen shares (`shell`): a content security
policy that allows no network, the bridge the screen calls for taps (`window.Assistant`) and
the host's "working on it" sign. `own_scope` keeps a script that declares a name the
browser owns from being refused as a whole.

The only external script a screen may load is a page library a device declared it
serves (`PageLibrary`, `declare_libraries`): one exact script tag each, the same URLs in
the policy, and the library's note for the planner on a skill turn
(planner.contract.turn_notes). With none declared, no external script is allowed.

A hand-written skill may also hear numbers and say lines (skills.hearing). The page then
has `Assistant.say(name)` (plays one of its lines; false when the device cannot),
`Assistant.listen(on)` (asks the device to keep listening without the wake word while
`on`, a game in progress, within the device's own limit), `Assistant.hearing` (whether
speech is being heard or recognised now) and sets `Assistant.onHeard(value, words)` (what
the skill's listener took), `Assistant.onHearing(on)` and `Assistant.onSaid(name, ok)` to be
told. A device that
offers none of it leaves `say` and `listen` false and calls nothing.

A screen that loads a library (a 3D scene) gets SNAPSHOT in its head when it is a
picture: it takes one still of itself for the gallery (pictures.py keeps it).
"""

import functools
import json
import re
from typing import NamedTuple

HTML_LIMIT = 16000
# A picture is all in its html (no data, no instructions), and a 3D one carries its scene
# in code: it may be larger than a skill's screen. Its full screen must still fit one
# device packet (pictures.picture_fits).
PICTURE_HTML_LIMIT = 24000
# What the check refuses on sight. The page's policy is what stops a request; this catches
# a screen written to reach out before a device shows it. WebRTC is here because no
# content security policy governs it: a peer connection to a server of anyone's choosing
# would carry what the page holds past the policy.
FORBIDDEN_HTML = re.compile(
    r"<\s*(?:iframe|object|embed|link|base|form|meta|frame|applet)\b"
    r"|(?:src|href|action|srcset|poster)\s*=\s*[\"']?\s*(?:[a-z][a-z0-9+.-]*:)?//"
    r"|@import|url\(\s*[\"']?\s*(?:https?:)?//"
    r"|\b(?:fetch|XMLHttpRequest|WebSocket|EventSource|importScripts|sendBeacon)\b|\bimport\s*\("
    r"|RTC(?:PeerConnection|DataChannel)",
    re.I,
)


def html_limit(action):
    """How long the html of a draft action may be: a picture's is larger."""
    return PICTURE_HTML_LIMIT if str(action).startswith("picture.") else HTML_LIMIT


# ---- page libraries --------------------------------------------------------------
class PageLibrary(NamedTuple):
    """A script a device serves to the pages it shows (three.js, say).

    `name`: what it is called; `url`: the address the device serves it at, which a
    screen loads with exactly <script src="URL"></script>; `note`: what the planner is
    told on a skill turn of a device that serves it (how to load it, what it offers,
    what the device can afford)."""

    name: str
    url: str
    note: str


# The libraries the process's devices serve, by name (DeviceSession's page_libraries=,
# or an integration's own declaration at start-up).
LIBRARIES = {}


def declare_libraries(*libraries):
    """Allow these libraries in every page from now on. A name declared again must be
    the same library."""
    for library in libraries:
        library = PageLibrary(**library) if isinstance(library, dict) else PageLibrary(*library)
        if not re.fullmatch(r"https?://[^\s\"'<>]+", library.url):
            raise ValueError("A page library's url must be an http(s) address: %r" % (library.url,))
        known = LIBRARIES.get(library.name)
        if known is not None and known != library:
            raise ValueError("Page library %r is already declared differently" % library.name)
        LIBRARIES[library.name] = library


@functools.lru_cache(maxsize=None)
def library_tag(url):
    """The one script tag that loads the library at `url`."""
    return re.compile(r"<script\s+src\s*=\s*([\"'])%s\1\s*>\s*</script\s*>" % re.escape(url), re.I)


def without_libraries(html):
    """The markup with the declared libraries' script tags taken out."""
    for library in LIBRARIES.values():
        html = library_tag(library.url).sub("", html)
    return html


def loads_library(html):
    """Whether a screen loads one of the declared libraries (a 3D scene): it runs full
    screen only, and is a still in the gallery (pictures.still_tile)."""
    return any(library_tag(library.url).search(html or "") for library in LIBRARIES.values())


def check_html(html, limit=HTML_LIMIT):
    """Reject anything that reaches outside the page. The WebView also blocks the network.
    `limit`: HTML_LIMIT for a skill's screen, PICTURE_HTML_LIMIT for a picture."""
    if not isinstance(html, str) or not 20 <= len(html) <= limit:
        raise ValueError("Skill screen must be 20 to %d characters of HTML" % limit)
    if any(ord(c) < 32 and c not in "\n\t\r" for c in html):
        raise ValueError("Control characters in skill screen")
    match = FORBIDDEN_HTML.search(without_libraries(html))
    if match:
        raise ValueError("Skill screen may not load or contact anything external: " + match[0][:30])
    if len(json.dumps(html)) > (40000 if limit <= HTML_LIMIT else 48000):
        # As sent (JSON-escaped). A picture is measured again with its page, data and
        # state when it is drawn or touched (pictures.picture_fits).
        raise ValueError("Skill screen is too large to send to the device")
    # A screen without window.render is a still picture (a drawing of a dog):
    # the page draws it as it is, so it is not refused.
    return html


# ---- the page --------------------------------------------------------------------
# The page's colours, in one place: light frosted glass with dark text. A screen stands
# on `background` in `text` until it paints its own (most screens paint their own), and
# the pictures' gallery is drawn in all of them. Written out as they are, not as CSS
# variables: every character of a page counts against a device's packet. Contrast of the
# text colours on `background` / `tile`: text 10.7 / 12.7, muted 7.3 / 8.7, accent 6.3 /
# 7.6; white on `button` 7.6.
COLOURS = {
    "background": "#b8cee6",
    "text": "#0d1b30",
    "muted": "#223858",
    "tile": "#d0dff0",
    "rule": "#688ab6",
    "button": "#345484",
    "accent": "#004852",
}
# The "working on it" sign: a change to a picture takes 9 to 14 s of silence, and people
# said the wake word again and again while waiting. While a request
# about the draft or picture on screen is planned, the host sends the same screen again
# with WORKING true in its data (SkillStore.working_screen): the page is the same
# text, so the device does not load it again, and its __assistantShow takes the mark out of the
# data, shows the sign and draws nothing again (what a finger is drawing meanwhile stays).
# WORKING false, or any ordinary screen, takes the sign away. It is drawn over the screen
# with its own tag names and inline styles, like a picture's banner, and lets touches through.
WORKING = "__assistantWorking"
SIGN_STYLE = (
    "position:fixed;display:block;box-sizing:border-box;margin:0;left:50%;bottom:18px;width:184px;"
    "height:72px;margin-left:-92px;padding:0;border-radius:36px;background:rgba(8,16,24,.82);"
    "border:3px solid rgba(255,255,255,.85);z-index:2147483001;pointer-events:none"
)
SIGN_DOT = (
    "position:absolute;display:block;box-sizing:border-box;margin:0;padding:0;top:24px;width:26px;"
    "height:26px;border-radius:13px;-webkit-animation:assistant-working 1.05s ease-in-out infinite;"
    "animation:assistant-working 1.05s ease-in-out infinite;"
)
SIGN = "".join(
    '<assistant-d style="%sleft:%dpx;background:%s;-webkit-animation-delay:%s;animation-delay:%s"></assistant-d>'
    % (SIGN_DOT, left, colour, delay, delay)
    for left, colour, delay in ((30, "#ffc43d", "0s"), (76, "#60e2c3", ".16s"), (122, "#ff7eb6", ".32s"))
)
# <!--LIBRARIES--> is where the declared libraries' URLs join the policy (shell).
PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'<!--LIBRARIES-->; img-src data:">
<style>html,body{margin:0;height:100%;overflow:hidden;background:<!--BACKGROUND-->;color:<!--TEXT-->;font-family:sans-serif;-webkit-user-select:none;user-select:none}canvas{touch-action:none}
@-webkit-keyframes assistant-working{0%,55%,100%{-webkit-transform:translateY(0);opacity:.65}28%{-webkit-transform:translateY(-14px);opacity:1}}
@keyframes assistant-working{0%,55%,100%{transform:translateY(0);opacity:.65}28%{transform:translateY(-14px);opacity:1}}</style>
<script>
window.__assistantDraw=function(d,s){window.__assistantData=d;if(s!==undefined)window.__assistantState=s;window.__assistantDrawn=true;try{if(window.render)window.render(d,window.__assistantState)}catch(e){document.body.setAttribute('data-error',String(e))}};
window.__assistantSign=function(on){var e=document.getElementById('__assistantWorking');if(!on){if(e)e.parentNode.removeChild(e);return}
if(e||!document.body)return;e=document.createElement('assistant-w');e.id='__assistantWorking';e.setAttribute('style','<!--SIGN_STYLE-->');e.innerHTML='<!--SIGN-->';document.body.appendChild(e)};
window.__assistantShow=function(d,s){var marked=!!d&&Object.prototype.hasOwnProperty.call(d,'<!--WORKING-->'),on=marked&&!!d['<!--WORKING-->'];
if(marked)delete d['<!--WORKING-->'];if(!(marked&&window.__assistantDrawn))window.__assistantDraw(d,s);window.__assistantSign(on)};
window.Assistant={limit:16000,state:function(){return window.__assistantState===undefined?null:window.__assistantState},
setData:function(d){try{window.AssistantBridge&&AssistantBridge.post(JSON.stringify(d))}catch(e){}window.__assistantDraw(d)},
setState:function(s){var t=JSON.stringify(s===undefined?null:s);if(t.length>16000)return false;window.__assistantState=s===undefined?null:s;try{window.AssistantBridge&&AssistantBridge.save&&AssistantBridge.save(t)}catch(e){}return true},
hearing:false,
say:function(n){var r=false;try{window.AssistantBridge&&AssistantBridge.say&&(r=!!AssistantBridge.say(String(n)))}catch(e){}return r},
listen:function(on){var r=false;try{window.AssistantBridge&&AssistantBridge.listen&&(r=!!AssistantBridge.listen(!!on))}catch(e){}return r}};
window.__assistantHeard=function(n,t){try{if(Assistant.onHeard)Assistant.onHeard(n,t)}catch(e){document.body.setAttribute('data-error',String(e))}};
window.__assistantHearing=function(on){Assistant.hearing=!!on;try{if(Assistant.onHearing)Assistant.onHearing(!!on)}catch(e){}};
window.__assistantSaid=function(n,ok){try{if(Assistant.onSaid)Assistant.onSaid(n,!!ok)}catch(e){document.body.setAttribute('data-error',String(e))}};
</script><!--HEAD--></head><body><!--SCREEN--></body></html>"""
PAGE = (
    PAGE.replace("<!--BACKGROUND-->", COLOURS["background"])
    .replace("<!--TEXT-->", COLOURS["text"])
    .replace("<!--SIGN_STYLE-->", SIGN_STYLE)
    .replace("<!--SIGN-->", SIGN)
    .replace("<!--WORKING-->", WORKING)
)


def shell():
    """The document every screen is drawn in, its policy allowing the declared libraries.
    Two marks are left in it: <!--HEAD--> for the host's own script and <!--SCREEN--> for
    the screen (an integration's own cards fill the second)."""
    return PAGE.replace("<!--LIBRARIES-->", "".join(" " + library.url for library in LIBRARIES.values()))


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


def screen_markup(html, limit=HTML_LIMIT):
    """A screen's markup as it goes into a page: checked, its tags closed, its scripts
    in their own scope."""
    return own_scope(UNCLOSED.sub(r"\1 />", check_html(html, limit)))


def page(html, over="", head="", limit=HTML_LIMIT):
    """The complete document the device loads: no network, one bridge call for taps.
    `over`: what the host itself draws over the screen (a picture's arrows, its banner);
    `head`: the host's own script that runs before the screen's (a 3D picture's SNAPSHOT)."""
    return shell().replace("<!--HEAD-->", head).replace("<!--SCREEN-->", screen_markup(html, limit) + over)


# ---- a 3D picture's still --------------------------------------------------------
# In the gallery a 3D picture is a still, never a live scene. While it is open full
# screen (a draft or saved), the page's own wrapper takes one small JPEG of the running
# scene and posts it like a tap: {"_poster": "data:image/jpeg;base64,..."}. The store
# keeps it with the picture (`poster`, for the html it was taken of) and the gallery tile
# shows it; until then, or when none can be taken, a drawn tile (pictures.still_tile).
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
POSTER_WAIT_MS = 1500
SNAPSHOT = """<script>(function(){
var P=HTMLCanvasElement.prototype,get=P.getContext,raf=window.requestAnimationFrame,gl=[],first=0,frames=0,tries=0,done=false;
P.getContext=function(kind){var c=get.apply(this,arguments);if(c&&/webgl/i.test(String(kind))&&gl.indexOf(this)<0)gl.push(this);return c};
function snap(){var w=innerWidth,h=innerHeight;if(!w||!h)return false;
var W=<!--WIDTH-->,H=Math.min(150,Math.round(W*h/w)),c=document.createElement('canvas');c.width=W;c.height=H;var x=c.getContext('2d');
var bg=getComputedStyle(document.body).backgroundColor;x.fillStyle=!bg||/^rgba\\(.*,\\s*0\\)$/.test(bg)?'<!--BACKGROUND-->':bg;x.fillRect(0,0,W,H);
for(var i=0;i<gl.length;i++){var r=gl[i].getBoundingClientRect();if(r.width>0&&r.height>0)x.drawImage(gl[i],r.left*W/w,r.top*H/h,r.width*W/w,r.height*H/h)}
var d=x.getImageData(0,0,W,H).data,lo=255,hi=0;for(var k=0;k<d.length;k+=28){var v=(3*d[k]+6*d[k+1]+d[k+2])/10;if(v<lo)lo=v;if(v>hi)hi=v}
if(hi-lo<12)return false;
for(var s=0;s<3;s++){var o=c;if(s){o=document.createElement('canvas');o.width=Math.round(W*(1-.2*s));o.height=Math.round(H*(1-.2*s));o.getContext('2d').drawImage(c,0,0,o.width,o.height)}
for(var q=.7;q>.2;q-=.12){var u=o.toDataURL('image/jpeg',q);if(u.indexOf('<!--PREFIX-->')==0&&u.length<=<!--LIMIT-->){try{AssistantBridge.post(JSON.stringify({<!--KEY-->:u}))}catch(e){}return true}}}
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
    .replace("<!--BACKGROUND-->", COLOURS["background"])
)
