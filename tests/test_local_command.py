"""`python -m assistant_server`: this computer's microphone and speakers, on speakers (no
echo cancellation, the default) or with headphones (--headphones)."""

import contextlib
import io
from pathlib import Path
import unittest
from unittest import mock

from assistant_server import __main__ as command
from assistant_server.config import Config
from assistant_server.defaults import SetupError
from assistant_server.devices.local import EventPrinter
from assistant_server.services import music


class LocalCommandTests(unittest.TestCase):
    def run_command(self, *argv):
        out = io.StringIO()
        with (
            mock.patch("assistant_server.assistant.Assistant") as assistant,
            mock.patch("assistant_server.devices.local.LocalDevice") as device,
            contextlib.redirect_stdout(out),
        ):
            assistant.return_value.config = Config(Path("/data"))
            self.assertEqual(command.main(list(argv)), 0)
        assistant.return_value.prepare.assert_called_once_with()
        # A line before each long step: the recognisers, then the voice (and how long it takes).
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "Loading the speech recognisers...")
        self.assertTrue(lines[1].startswith("Loading the voice: about 4 minutes the first time"), lines)
        self.assertEqual(
            lines[2], "(kept for later starts in /data/models/tts/breeze-work), under 3 minutes after..."
        )
        device.return_value.run.assert_called_once_with()
        self.assertIsInstance(device.call_args.kwargs.pop("on_event"), EventPrinter)
        # Music found by the planner opens in this computer's Spotify app.
        self.assertEqual(device.call_args.kwargs.pop("actions"), [music.PLAY_ACTION])
        self.assertIs(device.call_args.kwargs.pop("perform"), music.play_on_this_computer)
        return device.call_args

    def test_on_speakers_there_is_no_echo_cancellation(self):
        call = self.run_command()
        self.assertEqual(call.kwargs, {"input": None, "output": None, "echo_cancelled": False})

    def test_headphones_listen_over_the_reply(self):
        call = self.run_command("--headphones", "--input", "1", "--output", "USB")
        self.assertEqual(call.kwargs, {"input": 1, "output": "USB", "echo_cancelled": True})

    def test_a_setup_error_is_its_message(self):
        error = io.StringIO()
        with (
            mock.patch("assistant_server.assistant.Assistant") as assistant,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(error),
        ):
            assistant.return_value.prepare.side_effect = SetupError("The `claude` command is not signed in.")
            self.assertEqual(command.main([]), 1)
        self.assertEqual(error.getvalue(), "The `claude` command is not signed in.\n")

    def test_the_sign_in_is_checked_before_the_recognisers_load(self):
        out, error = io.StringIO(), io.StringIO()

        class Unsigned:
            config = mock.MagicMock()

            @property
            def planner(self):
                raise SetupError("The `claude` command is not signed in.")

            @property
            def asr(self):
                raise AssertionError("the recognisers loaded before the sign-in was checked")

        with (
            mock.patch("assistant_server.assistant.Assistant", Unsigned),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(error),
        ):
            self.assertEqual(command.main([]), 1)
        self.assertEqual((out.getvalue(), error.getvalue()), ("", "The `claude` command is not signed in.\n"))


class EventPrinterTests(unittest.TestCase):
    def test_listening_the_words_heard_and_the_reply(self):
        lines = []
        show = EventPrinter(lines.append)
        for event in (
            {"event": "state", "state": "listening"},
            {"event": "endpoint.proposed", "turn_id": "a"},
            {"event": "state", "state": "thinking"},
            {"event": "transcript.final", "turn_id": "a", "text": "Tell me a joke."},
            {"event": "transcript.final", "turn_id": "a", "text": "Tell me a joke."},
            {"event": "reply.started", "turn_id": "a", "text": "Why did the owl cross the road?"},
            {"event": "state", "state": "speaking"},
            {"event": "state", "state": "thinking"},
            {"event": "state", "state": "listening"},
            {"event": "turn.ended", "turn_id": "a"},
            {"event": "state", "state": "idle"},
        ):
            show(event)
        self.assertEqual(
            lines,
            [
                "(listening)",
                "(thinking)",
                "you: Tell me a joke.",
                "assistant: Why did the owl cross the road?",
                "(listening)",
                "(idle)",
            ],
        )


if __name__ == "__main__":
    unittest.main()


class EventPrinterRecogniserTests(unittest.TestCase):
    def test_only_the_main_recognisers_words_are_printed(self):
        lines = []
        show = EventPrinter(lines.append, recogniser="qwen")
        show({"event": "transcript.final", "turn_id": "a", "model": "qwen", "text": "What time is it?"})
        show({"event": "transcript.final", "turn_id": "a", "model": "nemotron", "text": "Whatever is it"})
        self.assertEqual(lines, ["you: What time is it?"])
