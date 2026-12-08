"""`python -m assistant_server`: this computer's microphone and speakers, on speakers (no
echo cancellation, the default) or with headphones (--headphones)."""

import contextlib
import io
import unittest
from unittest import mock

from assistant_server import __main__ as command
from assistant_server.defaults import SetupError
from assistant_server.devices.local import EventPrinter
from assistant_server.services import music


class LocalCommandTests(unittest.TestCase):
    def run_command(self, *argv):
        with (
            mock.patch("assistant_server.assistant.Assistant") as assistant,
            mock.patch("assistant_server.devices.local.LocalDevice") as device,
        ):
            self.assertEqual(command.main(list(argv)), 0)
        assistant.return_value.prepare.assert_called_once_with()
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
