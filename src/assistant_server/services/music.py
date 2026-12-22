"""Music: search through the Spotify connector of the user's Claude account; the device plays.

Set up: Spotify is connected in the Claude account the `claude` command is signed in to.
The planner may search the catalog and read what the account is playing; making playlists
and changing the library are refused. The package plays nothing itself: a device that can
play declares the music actions below (at least music.play_uri) and carries them out, and
the search is offered only to such a device.

Spotify withholds some results from this connector for licensing reasons: a request for
one of them finds covers or playlists instead. The planner is told to say so rather than
play a cover as the original. A played uri must come from this request's own search.

    from assistant_server.services.music import ACTIONS
    session = DeviceSession(assistant, play=..., actions=ACTIONS, perform=my_player)

On a computer with the Spotify app: `actions=[PLAY_ACTION], perform=play_on_this_computer`.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

from ..features import Feature

CONNECTOR = "Spotify"
READS = ("search", "get_currently_playing")
WRITES = ("generate_playlist", "save_to_library", "remove_from_library")
PLAY = "music.play_uri"
URI = re.compile(r"spotify:(track|album|artist|playlist):([A-Za-z0-9]{22})")
LINK = re.compile(r"open\.spotify\.com/(?:intl-[A-Za-z-]+/)?(track|album|artist|playlist)/([A-Za-z0-9]{22})")


def _action(name, description, properties=None, required=()):
    return {
        "name": name,
        "description": description,
        "arguments_schema": {
            "type": "object",
            "properties": properties or {},
            **({"required": list(required)} if required else {}),
            "additionalProperties": False,
        },
    }


# The music actions a device may declare (any of them; music.play_uri brings the search in).
ACTIONS = [
    _action(
        PLAY,
        "Play a Spotify track, album, artist or playlist; the uri must come from this request's Spotify search",
        {"uri": {"type": "string", "pattern": "^" + URI.pattern + "$"}},
        ["uri"],
    ),
    _action("music.pause", "Pause the music"),
    _action("music.resume", "Resume the music that was paused"),
    _action("music.next", "Skip to the next track"),
    _action(
        "music.volume",
        "Set the music volume",
        {"percent": {"type": "integer", "minimum": 0, "maximum": 100}},
        ["percent"],
    ),
]

# The music action a computer carries out by itself: the system opens what was found in the
# Spotify app (python -m assistant_server and the computer example declare it).
PLAY_ACTION = ACTIONS[0]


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


def found_uris(results):
    """The Spotify uris in a request's search results (links read as uris)."""
    text = " ".join(str(result) for result in results)
    return {"spotify:%s:%s" % match for pattern in (URI, LINK) for match in pattern.findall(text)}


class Music(Feature):
    name = "music"
    title = "Spotify"
    needs = "playing music on this device: a song, an artist, an album or a playlist"
    missing = "Music isn't connected yet: connect Spotify in your Claude account."
    connector = CONNECTOR
    reads = READS
    writes = WRITES
    device_action = PLAY

    def note(self, setup):
        return (
            "\nMusic: find what to play with mcp__claude_ai_Spotify__search, then play it with "
            "music.play_uri and a uri from that search, never one from memory. "
            "mcp__claude_ai_Spotify__get_currently_playing says what the Spotify account is playing. "
            "The search withholds some music for licensing: when what was asked for is not in the "
            "results, say so in a few words and offer what came closest; never play a cover or a "
            "playlist as if it were the original."
        )

    def finish(self, plan, state, results, extras):
        found = found_uris(call["result"] for call in results if call["tool"] == "search")
        for action in plan.get("actions") or ():
            if action.get("action") == PLAY and action["arguments"].get("uri") not in found:
                raise ValueError("A played uri must come from this request's Spotify search")
        return plan


MUSIC = Music()
