"""The model download command against a stand-in publisher (local files): pinned sizes
and hashes, nothing replaced by a bad download, status and the recogniser manifest."""

import contextlib
import hashlib
import http.client
import http.server
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error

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
        self.assertTrue(any(line.startswith("    100%  102.4 kB of 102.4 kB, ") for line in lines), lines)
        self.assertTrue(lines[-1].endswith(" MB/s"), lines)
        self.assertFalse(target.with_name("big.bin.part").exists())

    def publisher(self, data, cut):
        """A local publisher of `data` whose first `cut` answers stop early: the first after
        30,000 bytes, the others at once."""
        asked = []

        class Publisher(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                asked.append(self.headers.get("Range"))
                start = int(self.headers["Range"][6:-1]) if self.headers.get("Range") else 0
                body = data[start:]
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body if len(asked) > cut else body[: 30000 if len(asked) == 1 else 0])

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Publisher)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = "http://127.0.0.1:%d/big.bin" % server.server_port
        return models.File("big.bin", url, len(data), hashlib.sha256(data).hexdigest()), asked

    def test_a_dropped_download_goes_on_by_itself_a_few_times(self):
        data = bytes(range(256)) * 400
        file, asked = self.publisher(data, cut=1)
        self.model = models.Model("toy", "toy", "asr_models", "toy", "MIT", "https://example.org", (file,))
        lines = []
        with (
            mock.patch.dict(models.MODELS, {"toy": self.model}),
            mock.patch.object(models, "RETRY_WAIT", 0),
        ):
            folder = models.download("toy", self.config, lines.append)
        self.assertEqual((folder / "big.bin").read_bytes(), data)
        self.assertEqual(asked, [None, "bytes=30000-"])
        self.assertTrue(any("(attempt 2 of 5)" in line for line in lines), lines)
        # A link that keeps dropping: the command stops after five attempts, keeping the part.
        (folder / "big.bin").unlink()
        file, asked = self.publisher(data, cut=99)
        self.model = models.Model("toy", "toy", "asr_models", "toy", "MIT", "https://example.org", (file,))
        with (
            mock.patch.dict(models.MODELS, {"toy": self.model}),
            mock.patch.object(models, "RETRY_WAIT", 0),
        ):
            with self.assertRaises(OSError):
                models.download("toy", self.config, lines.append)
            self.assertEqual(len(asked), 5)
            self.assertEqual(models.state("toy", self.config), "partial (30.0 kB of 102.4 kB)")

    def test_a_publisher_error_is_not_tried_again(self):
        error = urllib.error.HTTPError("https://example.org", 404, "Not Found", {}, None)
        self.assertFalse(models.dropped(error))
        self.assertFalse(models.dropped(OSError(28, "No space left on device")))
        self.assertTrue(models.dropped(TimeoutError("The read operation timed out")))
        self.assertTrue(models.dropped(urllib.error.URLError(TimeoutError("timed out"))))
        self.assertTrue(models.dropped(http.client.IncompleteRead(b"", 10)))

    def test_status_names_a_partial_download_and_what_to_run(self):
        folder = self.model.folder(self.config)
        folder.mkdir(parents=True)
        (folder / "a.json").write_bytes(b"{}")
        (folder / "weights.bin.part").write_bytes(b"w" * 400)
        self.assertEqual(models.state("toy", self.config), "partial (402 B of 1.0 kB)")
        out = io.StringIO()
        with (
            mock.patch.dict("os.environ", {"ASSISTANT_SERVER_DATA": str(self.config.data)}),
            mock.patch.object(models, "ten_vad_line", return_value="ten-vad: stand-in"),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(models.main(["status"]), 1)
        self.assertIn("toy             partial (402 B of 1.0 kB) models/asr/toy", out.getvalue())
        self.assertIn(
            "to download (a partial download goes on where it stopped): python -m assistant_server.models download",
            out.getvalue(),
        )

    def test_the_room_a_download_needs_is_what_is_left_of_it(self):
        folder = self.model.folder(self.config)
        folder.mkdir(parents=True)
        (folder / "weights.bin.part").write_bytes(b"w" * 400)
        self.assertEqual(models.remaining("toy", self.config), 602)
        for free, code in ((601, 1), (602, 0)):
            out = io.StringIO()
            with (
                mock.patch.dict("os.environ", {"ASSISTANT_SERVER_DATA": str(self.config.data)}),
                mock.patch.object(models.shutil, "disk_usage") as disk,
                contextlib.redirect_stdout(out),
            ):
                disk.return_value.free = free + 512 * 1024**2
                self.assertEqual(models.main(["download"]), code, out.getvalue())
        self.assertEqual(models.remaining("toy", self.config), 0)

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
