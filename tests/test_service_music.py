"""The music service: Spotify search through the user's Claude account for a device that plays.
No account and no player: the planner's command is built, the computer's opener is a stand-in."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from assistant_server.config import Config
from assistant_server.examples.computer import device
from assistant_server.planner import claude_cli
from assistant_server.planner.actions import CATALOG, ActionSet
from assistant_server.services import music
from assistant_server.services.music import ACTIONS, MUSIC, found_uris

TRACK = "spotify:track:67Hna13dNDkZvBpTXRIaOJ"
ALBUM_ID = "4m2880jivSbbyEGAKfITCa"
PREFIX = "mcp__claude_ai_Spotify__"


def play(uri):
    return {"speech": "Playing.", "actions": [{"action": "music.play_uri", "arguments": {"uri": uri}}]}


class MusicTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = Config(Path(folder.name))
        before = list(CATALOG.sets)
        self.addCleanup(setattr, CATALOG, "sets", before)
        CATALOG.sets = [s for s in CATALOG.sets if s.name != "device"]

    def system(self, connectors):
        planner = claude_cli.ClaudeCLIPlanner(directory=self.config.planner, config=self.config)
        planner.connectors = connectors
        command = planner._command(planner.setup(claude_cli.Key()))
        return command, command[command.index("--system-prompt") + 1]

    def declare(self, actions):
        CATALOG.register(ActionSet("device", {a["name"]: a for a in actions}))

    def test_a_device_that_cannot_play_is_not_offered_the_search_nor_told_it_is_missing(self):
        command, system = self.system(["Spotify"])
        self.assertIn("mcp__claude_ai_Spotify", command)
        self.assertNotIn(PREFIX + "search", command)
        self.assertNotIn(MUSIC.missing, system)
        self.assertNotIn("Music:", system)

    def test_a_device_that_plays_gets_the_search_when_spotify_is_connected(self):
        self.declare(ACTIONS)
        command, system = self.system(["Spotify"])
        allowed = command[command.index("--allowedTools") + 1 : command.index("--disallowedTools")]
        self.assertEqual(
            [t for t in allowed if "Spotify" in t], [PREFIX + "search", PREFIX + "get_currently_playing"]
        )
        for tool in ("generate_playlist", "save_to_library", "remove_from_library"):
            self.assertIn(PREFIX + tool, command)
            self.assertNotIn(PREFIX + tool, allowed)
        self.assertIn("withholds some music for licensing", system)
        self.assertIn("music.play_uri", command[command.index("--json-schema") + 1])

    def test_a_device_that_plays_hears_the_sentence_when_spotify_is_not_connected(self):
        self.declare(ACTIONS[:1])
        command, system = self.system([])
        self.assertIn('say "Music isn\'t connected yet: connect Spotify in your Claude account."', system)
        self.assertNotIn(PREFIX + "search", command)

    def test_a_played_uri_must_come_from_this_request_s_search(self):
        def check(plan, *results):
            calls = [{"tool": tool, "result": result} for tool, result in results]
            self.assertEqual(MUSIC.finish(plan, {}, calls, {}), plan)

        found = ("search", [{"type": "text", "text": '{"uri": "%s"}' % TRACK}])
        check(play(TRACK), found)
        linked = ("search", "https://open.spotify.com/intl-fr/album/%s?si=1" % ALBUM_ID)
        check(play("spotify:album:" + ALBUM_ID), linked)
        for plan, *results in (
            (play(TRACK),),
            (play(TRACK), ("get_currently_playing", TRACK)),
            (play("spotify:track:" + "A" * 22), found),
        ):
            with self.assertRaises(ValueError):
                check(plan, *results)
        check({"speech": "Paused.", "actions": [{"action": "music.pause", "arguments": {}}]})
        self.assertEqual(
            found_uris(["spotify:artist:%s and spotify:track:short" % ALBUM_ID]),
            {"spotify:artist:" + ALBUM_ID},
        )

    def test_the_music_actions_are_neutral_declarations_a_device_may_use(self):
        self.assertEqual(
            [a["name"] for a in ACTIONS],
            ["music.play_uri", "music.pause", "music.resume", "music.next", "music.volume"],
        )
        CATALOG.register(ActionSet("device", {a["name"]: a for a in ACTIONS}))
        CATALOG.validate_action("music.play_uri", {"uri": TRACK})
        with self.assertRaises(Exception):
            CATALOG.validate_action("music.play_uri", {"uri": "https://example.com/song"})


class ComputerPlayTests(unittest.TestCase):
    def test_the_computer_opens_the_uri_for_the_spotify_app(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0))
        with mock.patch.object(music.sys, "platform", "linux"):
            self.assertEqual(
                music.play_on_this_computer("music.play_uri", {"uri": TRACK}, run=run), "completed"
            )
        self.assertEqual(run.call_args[0][0], ["xdg-open", TRACK])
        with mock.patch.object(music.sys, "platform", "darwin"):
            music.play_on_this_computer("music.play_uri", {"uri": TRACK}, run=run)
        self.assertEqual(run.call_args[0][0], ["open", TRACK])
        run.return_value = mock.Mock(returncode=4)
        with mock.patch.object(music.sys, "platform", "linux"):
            failed = music.play_on_this_computer("music.play_uri", {"uri": TRACK}, run=run)
        self.assertEqual(failed["status"], "error")
        self.assertIn("Spotify app", failed["error"])

    def test_the_computer_example_plays_on_this_computer_and_a_bare_session_declares_nothing(self):
        from assistant_server.examples.computer import run

        given = {}

        def Session(assistant, **options):
            given.clear()
            given.update(options)
            return mock.Mock()

        front = mock.Mock(echo_cancelling=False, barge_in_ready=False, has_screen=False)
        with mock.patch.object(device, "DeviceSession", Session):
            device.computer_session(front, mock.Mock(primary_asr=None))
            self.assertNotIn("actions", given, "a front end elsewhere (a proxy) plays nothing here")
            with (
                mock.patch.object(run, "build_front_end", return_value=front),
                mock.patch.object(run, "open_screen"),
                mock.patch.object(run, "wait_for_quit"),
            ):
                run.run_local(mock.Mock(primary_asr=None), mock.Mock(), log=lambda *a: None)
        self.assertEqual([a["name"] for a in given["actions"]], ["music.play_uri"])
        self.assertIs(given["perform"], music.play_on_this_computer)


if __name__ == "__main__":
    unittest.main()
