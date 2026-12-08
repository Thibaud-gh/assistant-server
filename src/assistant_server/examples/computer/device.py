"""The computer device: a DeviceSession on the computer's parts, with three options filled in.

    front = DeviceFrontEnd(microphone, speaker, wake_word=..., echo=..., screen=Screen())
    session = computer_session(front, assistant)
    front.start()

- the wake word, a key or the page's Talk button start a turn (`front.on_trigger`);
- the echo canceller sets `echo_cancelled` once it is a strong one and has settled on the
  room (`front.on_echo`), so talking over a reply works from then on;
- the browser page is the `screen`, and shows the session's events (`ScreenView`);
- music: it declares music.play_uri and opens what the planner found in the Spotify app
  (`play_on_this_computer`), so the Spotify search is offered once the Spotify connector is
  connected in the Claude account (assistant_server.services, docs/services.md). Give your
  own `actions=` and `perform=` to replace it.

`front` is a DeviceFrontEnd (frontend.py) or anything with its calls and callbacks, such as
a proxy for a front end on another computer. Every other keyword goes to the DeviceSession.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading

from ...services.music import ACTIONS as MUSIC_ACTIONS, PLAY
from ...session import DeviceSession

# The music action this computer carries out.
PLAY_ACTION = next(action for action in MUSIC_ACTIONS if action["name"] == PLAY)


def play_on_this_computer(action, arguments, run=subprocess.run):
    """music.play_uri: the system opens the spotify: uri, which the Spotify app (installed and
    signed in) takes. Without the app nothing can open it, and the action fails."""
    uri = arguments["uri"]
    if sys.platform == "win32":
        os.startfile(uri)
        return "completed"
    opener = "open" if sys.platform == "darwin" else "xdg-open"
    done = run([opener, uri], capture_output=True, timeout=15)
    if done.returncode != 0:
        return {
            "status": "error",
            "error": "Nothing on this computer opens Spotify links: install the Spotify app",
        }
    return "completed"


def computer_session(front, assistant, **options):
    """A DeviceSession for `front` (see the module docstring)."""
    view = ScreenView(front, primary=getattr(assistant, "primary_asr", None))
    player = Player(front)
    extra = options.pop("on_event", None)
    if "actions" not in options and "perform" not in options:
        options.update(actions=[PLAY_ACTION], perform=play_on_this_computer)

    def on_event(event):
        view.event(event)
        if extra is not None:
            extra(event)

    session = DeviceSession(
        assistant,
        play=player.play,
        stop=player.stop,
        echo_cancelled=bool(front.echo_cancelling and front.barge_in_ready),
        screen=view.page if front.has_screen else None,
        on_event=on_event,
        **options,
    )
    session.view = view
    front.on_audio = session.feed
    front.on_trigger = session.start_turn  # "wake_word" or "button"
    front.on_tap = lambda name, data, state, has_state: (
        session.tap(name, data, state) if has_state else session.tap(name, data)
    )
    front.on_close_screen = session.close_screen
    front.on_echo = lambda status: setattr(
        session, "echo_cancelled", bool(status.get("cancelling") and status.get("settled"))
    )
    return session


class Player:
    """The session's playback on the front end's buffer: each cut starts a new piece."""

    def __init__(self, front):
        self.front = front
        self.piece = 1

    def play(self, pcm):
        self.front.play(self.piece, pcm)

    def stop(self):
        self.front.stop_play()
        self.piece += 1


class ScreenView:
    """What the page shows, from the session's events: the state, the words heard (grey until
    final), the reply, a note, the assistant's pages. Only what changed is sent: a key whose
    value is already shown is left out (pages always go)."""

    def __init__(self, front, primary=None):
        self.front, self.primary = front, primary
        self.lock = threading.Lock()
        self.shown = {}

    def show(self, update):
        with self.lock:
            changed = {k: v for k, v in update.items() if k == "page" or self.shown.get(k, self) != v}
            if "heard" in changed or "final" in changed:
                changed.update({k: update[k] for k in ("heard", "final") if k in update})
            self.shown.update(update)
        if changed:
            self.front.show(changed)

    def page(self, page):
        self.show({"page": dict(page)})

    def event(self, event):
        name = event.get("event")
        if name == "state":
            self.show({"state": event["state"]})
        elif name == "turn.started":
            self.show({"heard": "", "reply": "", "note": ""})
        elif name in ("transcript.partial", "transcript.final"):
            if not event.get("error") and self.primary in (None, event.get("model")):
                self.show({"heard": event.get("text", ""), "final": name == "transcript.final"})
        elif name == "reply.started" and event.get("text"):
            self.show({"reply": event["text"]})
        elif name == "error":
            self.show({"note": "Something went wrong: " + str(event.get("error", ""))[:120]})
        elif name == "memory.changed":
            kinds = sorted(
                {str(c).split(":")[1] for c in event.get("changes") or () if str(c).count(":") >= 2}
            )
            if kinds:
                self.show({"note": "Saved to " + " and ".join(kinds) + "."})
        elif name == "refused":
            self.show({"state": "busy", "note": event.get("reason", "")})
