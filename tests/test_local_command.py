"""`python -m assistant_server`: this computer's microphone and speakers, on speakers (no
echo cancellation, the default) or with headphones (--headphones)."""

import unittest
from unittest import mock

from assistant_server import __main__ as command


class LocalCommandTests(unittest.TestCase):
    def run_command(self, *argv):
        with (
            mock.patch("assistant_server.assistant.Assistant") as assistant,
            mock.patch("assistant_server.devices.local.LocalDevice") as device,
        ):
            self.assertEqual(command.main(list(argv)), 0)
        assistant.return_value.prepare.assert_called_once_with()
        device.return_value.run.assert_called_once_with()
        return device.call_args

    def test_on_speakers_there_is_no_echo_cancellation(self):
        call = self.run_command()
        self.assertEqual(call.kwargs, {"input": None, "output": None, "echo_cancelled": False})

    def test_headphones_listen_over_the_reply(self):
        call = self.run_command("--headphones", "--input", "1", "--output", "USB")
        self.assertEqual(call.kwargs, {"input": 1, "output": "USB", "echo_cancelled": True})


if __name__ == "__main__":
    unittest.main()
