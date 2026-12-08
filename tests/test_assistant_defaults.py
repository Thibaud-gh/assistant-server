"""Assistant(): every part optional, built from the data folder on first use, and the
errors a missing default gives."""

from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from assistant_server import Assistant, defaults, models
from assistant_server.config import Config
from assistant_server.rules import ClockRule, RepeatRule, ThanksRule
from assistant_server.testing import Planner, Voice


class Part:
    def __init__(self, name):
        self.name = name
        self.closed = False

    def close(self):
        self.closed = True


class DefaultsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = Config(Path(folder.name))
        self.built = []

        def builder(name, value):
            def build(*args, **kwargs):
                self.built.append(name)
                return value

            return build

        self.planner, self.asr, self.voice = Part("planner"), Part("asr"), Part("voice")
        for name, value in (("planner", self.planner), ("recogniser", self.asr), ("voice", self.voice)):
            patch = mock.patch.object(defaults, name, builder(name, value))
            patch.start()
            self.addCleanup(patch.stop)

    def test_nothing_is_built_until_it_is_used(self):
        assistant = Assistant(config=self.config)
        self.assertEqual(self.built, [])
        self.assertFalse(self.config.memory.exists())
        self.assertEqual([type(rule) for rule in assistant.rules], [ThanksRule, RepeatRule, ClockRule])
        self.assertEqual(assistant.asr_models, ("qwen", "nemotron"))
        self.assertEqual(self.built, [], "the recogniser names are known without loading it")
        self.assertIs(assistant.planner, self.planner)
        self.assertIs(assistant.asr, self.asr)
        self.assertIs(assistant.tts, self.voice)
        self.assertEqual(self.built, ["planner", "recogniser", "voice"])
        self.assertIs(assistant.planner, self.planner)
        self.assertEqual(len(self.built), 3, "built once")

    def test_prepare_builds_every_part_at_once(self):
        assistant = Assistant(config=self.config)
        self.assertIs(assistant.prepare(), assistant)
        self.assertEqual(self.built, ["planner", "recogniser", "voice"])
        self.assertTrue(self.config.memory.is_dir())

    def test_a_data_folder_given_as_text(self):
        config = Config(str(self.config.data))
        self.assertEqual(config.memory, self.config.data / "memory")

    def test_prepare_starts_the_planner_once(self):
        self.planner.started = False
        self.planner.start = mock.Mock(side_effect=lambda: setattr(self.planner, "started", True))
        assistant = Assistant(config=self.config)
        assistant.prepare()
        assistant.prepare()
        self.planner.start.assert_called_once_with()

    def test_the_stores_live_in_the_data_folder(self):
        assistant = Assistant(config=self.config)
        self.assertEqual(list(assistant.history), [])
        self.assertTrue(self.config.memory.is_dir())
        self.assertEqual(assistant.custom_skills.folder.parent, self.config.custom_skills)

    def test_given_parts_are_used_and_false_leaves_one_out(self):
        planner, voice = Planner({}), Voice()
        assistant = Assistant(planner=planner, tts=voice, memory=False, rules=[], config=self.config)
        self.assertIs(assistant.planner, planner)
        self.assertIs(assistant.tts, voice)
        self.assertIsNone(assistant.memory)
        self.assertEqual(assistant.rules, [])
        self.assertFalse(self.config.memory.exists())
        self.assertIsNone(Assistant(planner=False, config=self.config).planner)
        self.assertEqual(self.built, [])

    def test_close_closes_what_it_holds_and_only_the_recogniser_it_built(self):
        given = Part("given asr")
        assistant = Assistant(asr=given, config=self.config)
        assistant.planner, assistant.tts
        assistant.close()
        self.assertTrue(self.planner.closed and self.voice.closed)
        self.assertFalse(given.closed)
        built = Assistant(config=self.config)
        built.asr
        built.close()
        self.assertTrue(self.asr.closed)

    def test_the_label_is_the_planners(self):
        planner = Planner({})
        planner.label = "Sonnet"
        self.assertEqual(Assistant(planner=planner, config=self.config).label, "Sonnet")


class SetupErrorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = Config(Path(folder.name))

    def test_no_claude_command(self):
        with mock.patch("assistant_server.planner.claude_cli.claude_executable", return_value=None):
            with self.assertRaises(defaults.SetupError) as raised:
                defaults.planner(self.config)
        self.assertIn("claude auth login", str(raised.exception))

    def test_claude_signed_out(self):
        done = mock.Mock(stdout='{"loggedIn": false}')
        with (
            mock.patch("assistant_server.planner.claude_cli.claude_executable", return_value="/bin/claude"),
            mock.patch("subprocess.run", return_value=done),
        ):
            with self.assertRaises(defaults.SetupError) as raised:
                defaults.planner(self.config)
        self.assertIn("run: claude auth login", str(raised.exception))

    def test_a_recogniser_model_not_downloaded(self):
        torch = mock.Mock()
        torch.cuda.is_available.return_value = True
        with mock.patch.dict("sys.modules", {"torch": torch, "transformers": mock.Mock()}):
            with self.assertRaises(models.MissingModel) as raised:
                defaults.recogniser(self.config)
        self.assertIn("python -m assistant_server.models download --only qwen", str(raised.exception))

    def test_no_gpu(self):
        torch = mock.Mock()
        torch.cuda.is_available.return_value = False
        with mock.patch.dict("sys.modules", {"torch": torch, "transformers": mock.Mock()}):
            with self.assertRaises(defaults.SetupError) as raised:
                defaults.recogniser(self.config)
        self.assertIn("Assistant(asr=...)", str(raised.exception))

    def test_a_loaded_driver_pytorch_cannot_use_is_named(self):
        driver = Path(self.config.data) / "version"
        driver.write_text("NVRM version: NVIDIA UNIX x86_64 Kernel Module  570.10  Mon Jan 1 2026\n")
        hint = defaults.driver_hint("13.0", driver)
        self.assertIn("(570.10)", hint)
        self.assertIn("CUDA 13.0 (CUDA 13 needs driver 580 or newer)", hint)
        self.assertEqual(defaults.driver_hint("13.0", Path(self.config.data) / "none"), "")

    def test_the_voice_model_not_downloaded(self):
        try:
            import pocket_tts  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError) as raised:
                defaults.voice(self.config)
            self.assertIn("pip install -e .", str(raised.exception))
            return
        with self.assertRaises(models.MissingModel) as raised:
            defaults.voice(self.config)
        self.assertIn("download --only voice", str(raised.exception))

    def test_a_missing_second_hearing_says_what_to_run_like_qwen(self):
        model = models.MODELS["qwen"]
        for file in model.files:
            path = model.folder(self.config) / file.path
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as handle:
                handle.truncate(file.bytes)
        torch = mock.Mock()
        torch.cuda.is_available.return_value = True
        with mock.patch.dict("sys.modules", {"torch": torch, "transformers": mock.Mock()}):
            with self.assertRaises(models.MissingModel) as raised:
                defaults.recogniser(self.config)
        self.assertIn("python -m assistant_server.models download --only nemotron", str(raised.exception))

    def test_the_default_runs_both_recognisers(self):
        self.assertEqual(defaults.RECOGNISERS, ("qwen", "nemotron"))
        self.assertEqual(Assistant(planner=Planner({}), config=self.config).asr_models, ("qwen", "nemotron"))


class EventLogTests(unittest.TestCase):
    def test_it_writes_the_lines_the_dashboard_reads(self):
        import json

        from assistant_server.config import EventLog

        with tempfile.TemporaryDirectory() as folder:
            config = Config(Path(folder))
            log = EventLog(config)
            log("turn.started", trigger="button")
            log("reply.started", text="Hi.")
            rows = [json.loads(line) for line in config.event_log.read_text().splitlines()]
        self.assertEqual([row["event"] for row in rows], ["turn.started", "reply.started"])
        self.assertEqual(rows[0]["trigger"], "button")
        self.assertIsInstance(rows[0]["at"], float)


if __name__ == "__main__":
    unittest.main()
