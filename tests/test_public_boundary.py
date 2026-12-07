"""The package stands alone: it imports only the standard library, itself and its declared
dependencies, names no personal path or address, reads only ASSISTANT_SERVER_* settings or
Config, builds in no wake word, and a fresh install starts empty and works empty."""

import ast
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

import assistant_server

PACKAGE = Path(assistant_server.__file__).resolve().parent
REPOSITORY = PACKAGE.parents[1] if (PACKAGE.parents[1] / "pyproject.toml").exists() else None
# Third-party modules the package may import: the dependencies and extras of pyproject.toml.
DECLARED = {
    "numpy",
    "scipy",
    "jsonschema",
    "torch",
    "torchaudio",
    "transformers",
    "onnxruntime",
    "pocket_tts",
    "yaml",
    "ten_vad",
    "soundfile",
    "sounddevice",
    "openwakeword",
    "livekit",
}
PATTERNS = {
    "email address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}"),
    "IP address": re.compile(
        r"\b(?!127\.0\.0\.1\b|192\.0\.2\.)(?:\d{1,3}\.){3}\d{1,3}\b"
    ),  # loopback, documentation
    "home folder": re.compile(r"/home/|/Users/"),
    "data path": re.compile(r"\bbuild/"),
    "private setting name": re.compile(r"\bECHO_[A-Z0-9_]+"),
}
# Only the configuration and the README may name the data folder's default (build/).
ALLOWED = {("config.py", "data path"), ("README.md", "data path"), (".gitignore", "data path")}
TEXT = {".py", ".md", ".json", ".txt", ".html", ".js", ".toml", ""}


def files():
    roots = [REPOSITORY] if REPOSITORY else [PACKAGE]
    for root in roots:
        for path in sorted(root.rglob("*")):
            parts = set(path.relative_to(root).parts)
            if (
                path.is_file()
                and path.suffix in TEXT
                and not parts & {".git", "__pycache__", "build", ".venv"}
                and not any(part.endswith(".egg-info") for part in parts)
                and path.resolve() != Path(__file__).resolve()
            ):
                yield root, path


class PublicBoundaryTests(unittest.TestCase):
    def test_the_package_imports_only_the_standard_library_itself_and_declared_dependencies(self):
        for path in PACKAGE.rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module.split(".")[0]]
                for name in names:
                    self.assertTrue(
                        name in sys.stdlib_module_names or name == "assistant_server" or name in DECLARED,
                        f"{path.relative_to(PACKAGE)}:{node.lineno} imports {name}",
                    )

    def test_no_personal_paths_addresses_or_private_setting_names(self):
        for root, path in files():
            for number, line in enumerate(path.read_text().splitlines(), 1):
                for kind, pattern in PATTERNS.items():
                    if (path.name, kind) not in ALLOWED and pattern.search(line):
                        self.fail(f"{path.relative_to(root)}:{number}: {kind}")

    def test_no_dated_personal_notes(self):
        """Rationale is written as neutral text, not "(user, 22 Nov 2026: ...)"."""
        months = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
        note = re.compile(r"\buser[,:]? (?:decision,? |design,? )?(?:\d{1,2} )?%s\b" % months, re.I)
        for root, path in files():
            for number, line in enumerate(path.read_text().splitlines(), 1):
                self.assertIsNone(note.search(line), f"{path.relative_to(root)}:{number}")

    def test_no_wake_word_is_built_in(self):
        """The wake word is the integration's setting (text_norm.set_wake_words)."""
        from assistant_server import text_norm

        self.assertEqual(text_norm.WAKE_WORDS, frozenset())

    def test_a_fresh_install_starts_empty_and_works_empty(self):
        from assistant_server import config, defaults, voice_profile

        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.dict("os.environ", {"ASSISTANT_SERVER_DATA": folder}),
        ):
            settings = config.current()
            self.assertEqual(settings.data, Path(folder))
            created = defaults.prepare()
            self.assertTrue(
                settings.memory.is_dir() and settings.custom_skills.is_dir() and settings.recordings.is_dir()
            )
            self.assertEqual(voice_profile.load_people(settings.people), [])
            self.assertIsNone(voice_profile.load(settings.people.parent / "voice-profile.json"))
            # A second run creates nothing and never overwrites the user's files.
            settings.people.write_text('{"mine": true}')
            self.assertEqual(defaults.prepare(), [])
            self.assertEqual(settings.people.read_text(), '{"mine": true}')
            self.assertIn(settings.people, created)

    def test_the_layout_is_a_fresh_installs_unless_one_is_declared(self):
        from assistant_server import config

        data = Path("/data")
        fresh = config.Config(data)
        self.assertEqual(fresh.turn_models, data / "models/turn")
        self.assertEqual(fresh.people, data / "people/people.json")
        self.assertEqual(fresh.recordings, data / "recordings")
        self.addCleanup(config.use_layout, config.Layout())
        config.use_layout(config.Layout(turn_models="cpu-models", recordings="turns"))
        kept = config.Config(data)
        self.assertEqual((kept.turn_models, kept.recordings), (data / "cpu-models", data / "turns"))
        self.assertEqual(kept.memory, fresh.memory)
        self.assertEqual(
            fresh.turn_models, data / "models/turn", "a Config keeps the layout it was built with"
        )

    def test_the_speech_detector_is_a_config_setting(self):
        from assistant_server import config

        with mock.patch.dict("os.environ", {"ASSISTANT_SERVER_VAD": ""}):
            self.assertEqual(config.current().vad, "ten")
        with mock.patch.dict("os.environ", {"ASSISTANT_SERVER_VAD": "silero"}):
            self.assertEqual(config.current().vad, "silero")


if __name__ == "__main__":
    unittest.main()
