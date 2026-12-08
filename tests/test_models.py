"""The model download command against a stand-in publisher (local files): pinned sizes
and hashes, nothing replaced by a bad download, status and the recogniser manifest."""

import contextlib
import hashlib
import http.server
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from assistant_server import models
from assistant_server.config import Config


def published(folder, name, data):
    path = Path(folder) / "publisher" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return models.File(name, path.as_uri(), len(data), hashlib.sha256(data).hexdigest())


class ModelsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.config = Config(self.folder / "data")
        self.files = (
            published(self.folder, "weights.bin", b"w" * 1000),
            published(self.folder, "a.json", b"{}"),
        )
        self.model = models.Model(
            "toy", "toy recogniser", "asr_models", "toy", "MIT", "https://example.org/toy", self.files,
            repository="example/toy", revision="abc",
        )  # fmt: skip
        patch = mock.patch.dict(models.MODELS, {"toy": self.model}, clear=True)
        patch.start()
        self.addCleanup(patch.stop)

    def test_download_checks_and_writes_the_manifest(self):
        self.assertEqual(models.state("toy", self.config), "missing")
        folder = models.download("toy", self.config, log=lambda *a: None)
        self.assertEqual((folder / "weights.bin").read_bytes(), b"w" * 1000)
        self.assertEqual(models.state("toy", self.config, hash_files=True), "ok")
        manifest = json.loads((folder / "download-manifest.json").read_text())
        self.assertEqual((manifest["model"], manifest["revision"]), ("example/toy", "abc"))
        self.assertEqual(manifest["files"]["weights.bin"]["bytes"], 1000)
        self.assertEqual(models.require("toy", self.config), folder)

    def test_a_file_that_does_not_match_its_pin_is_refused_and_replaces_nothing(self):
        models.download("toy", self.config, log=lambda *a: None)
        target = self.model.folder(self.config) / "weights.bin"
        (self.folder / "publisher/weights.bin").write_bytes(b"x" * 1000)
        target.write_bytes(b"y" * 1000)
        self.assertEqual(models.state("toy", self.config), "ok", "status alone checks sizes")
        self.assertEqual(models.state("toy", self.config, hash_files=True), "wrong hash")
        with self.assertRaises(ValueError):
            models.download("toy", self.config, log=lambda *a: None)
        self.assertEqual(target.read_bytes(), b"y" * 1000)
        self.assertFalse(target.with_name("weights.bin.part").exists())
        (self.folder / "publisher/weights.bin").write_bytes(b"w" * 2000)
        with self.assertRaisesRegex(ValueError, "larger"):
            models.download("toy", self.config, log=lambda *a: None)

    def test_a_download_cut_short_goes_on_where_it_stopped(self):
        data = bytes(range(256)) * 400
        asked = []

        class Publisher(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                asked.append(self.headers.get("Range"))
                start = int(self.headers["Range"][6:-1]) if self.headers.get("Range") else 0
                body = data[start:]
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                # The first answer stops after 30,000 bytes, as a dropped connection does.
                self.wfile.write(body if len(asked) > 1 else body[:30000])

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Publisher)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = "http://127.0.0.1:%d/big.bin" % server.server_port
        file = models.File("big.bin", url, len(data), hashlib.sha256(data).hexdigest())
        target = self.folder / "out" / "big.bin"
        lines = []
        with mock.patch.object(models, "PROGRESS_FROM", 1):
            with self.assertRaises(Exception):
                models.fetch(file, target, lines.append)
            self.assertEqual(target.with_name("big.bin.part").stat().st_size, 30000, "kept")
            models.fetch(file, target, lines.append)
        self.assertEqual(target.read_bytes(), data)
        self.assertEqual(asked, [None, "bytes=30000-"])
        self.assertIn("    resuming at 30.0 kB of 102.4 kB", lines)
        self.assertIn("    100%  102.4 kB of 102.4 kB", lines)
        self.assertFalse(target.with_name("big.bin.part").exists())

    def test_a_missing_model_says_what_to_run(self):
        with self.assertRaises(models.MissingModel) as raised:
            models.require("toy", self.config)
        self.assertIn("python -m assistant_server.models download --only toy", str(raised.exception))

    def test_the_command_prints_licences_and_status(self):
        out = io.StringIO()
        with (
            mock.patch.dict("os.environ", {"ASSISTANT_SERVER_DATA": str(self.config.data)}),
            mock.patch.object(models, "ten_vad_line", return_value="ten-vad: stand-in"),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(models.main(["status"]), 1)
            self.assertEqual(models.main(["download"]), 0)
            self.assertEqual(models.main(["status", "--verify"]), 0)
            self.assertEqual(models.main(["list"]), 0)
        text = out.getvalue()
        self.assertIn("licence: MIT", text)
        self.assertIn("source: https://example.org/toy", text)
        self.assertIn("toy             ok          models/asr/toy", text)
        self.assertIn("folder: models/asr/toy", text)


class PinTests(unittest.TestCase):
    def test_every_published_model_is_pinned(self):
        for model in models.MODELS.values():
            self.assertTrue(model.licence and model.source.startswith("https://"), model.name)
            for file in model.files:
                self.assertTrue(file.url.startswith("https://"), file.url)
                self.assertEqual(len(file.sha256), 64, file.path)
                self.assertGreater(file.bytes, 0)
                if model.revision:
                    self.assertIn(model.revision, file.url)


class SpeechDetectorTests(unittest.TestCase):
    def test_a_detector_that_does_not_load_says_what_to_install(self):
        from assistant_server.endpoint import turn_models

        missing = OSError("libc++.so.1: cannot open shared object file")
        with mock.patch.object(turn_models, "load_ten_vad", side_effect=missing):
            with self.assertRaises(RuntimeError) as raised:
                turn_models.TenVadStream()
            line = models.ten_vad_line()
        self.assertIn("apt install libc++1", str(raised.exception))
        self.assertIn("libc++.so.1", str(raised.exception))
        self.assertIn("ten-vad: speech detector (CPU), from the ten-vad package: does not load", line)


if __name__ == "__main__":
    unittest.main()
