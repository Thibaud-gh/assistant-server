"""What keeps a household's data at home (SECURITY.md): the checks on model-written pages,
the local web pages' guards, and the modes of what is stored. The sandbox's own tests are
in test_skill_actions.py."""

import http.client
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock

from assistant_server.config import Config, EventLog
from assistant_server.dashboard import server as dashboard
from assistant_server.examples.computer.screen import Screen
from assistant_server.skills.pages import check_html


class PageTests(unittest.TestCase):
    def test_a_screen_may_not_open_a_peer_connection(self):
        # No content security policy governs WebRTC: a connection to a server of anyone's
        # choosing would carry the page's data past the policy.
        for script in (
            "new RTCPeerConnection({iceServers:[{urls:'stun:example.org'}]})",
            "new webkitRTCPeerConnection({})",
            "var c=window.RTCDataChannel",
        ):
            with self.assertRaisesRegex(ValueError, "external"):
                check_html("<p>hi</p><script>%s</script>" % script)

    def test_an_ordinary_screen_passes(self):
        check_html("<p id=x>hi</p><script>window.render=function(d){x.textContent=d.t}</script>")


def request(port, method, path, host=None, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.putrequest(method, path, skip_host=host is not None)
    if host is not None:
        connection.putheader("Host", host)
    for name, value in (headers or {}).items():
        connection.putheader(name, value)
    connection.endheaders(body)
    response = connection.getresponse()
    answer = (response.status, dict(response.getheaders()), response.read())
    connection.close()
    return answer


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        sources = dashboard.Sources.from_config(Config(Path(self.folder.name)))
        self.server = dashboard.make_server("127.0.0.1", 0, sources, live=False)
        self.port = self.server.server_address[1]
        import threading

        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.folder.cleanup()

    def test_a_name_that_is_not_this_computers_is_refused(self):
        # DNS rebinding: a web page points a name of its own at 127.0.0.1 and reads the
        # transcripts with the browser of the person running the dashboard.
        for host in ("attacker.example", "attacker.example:%d" % self.port, "", "127.0.0.1.attacker.example"):
            status, _, _ = request(self.port, "GET", "/history/0/1", host=host)
            self.assertEqual(status, 403, host)

    def test_this_computers_addresses_and_names_are_served(self):
        with mock.patch("socket.gethostname", return_value="Desk"):
            for host in (
                "127.0.0.1:%d" % self.port,
                "localhost:%d" % self.port,
                "[::1]:%d" % self.port,
                "192.0.2.7:%d" % self.port,
                "desk:%d" % self.port,
                "desk.local",
                "dash.localhost",
            ):
                status, _, body = request(self.port, "GET", "/history/0/1", host=host)
                self.assertEqual(status, 200, host)
                self.assertIn("turns", json.loads(body))


class ComputerScreenTests(unittest.TestCase):
    def setUp(self):
        self.screen = Screen(port=0).start()
        self.taps = []
        self.screen.on_tap = lambda *tap: self.taps.append(tap)

    def tearDown(self):
        self.screen.stop()

    def test_the_page_keeps_the_assistants_screens_in_their_frame(self):
        status, headers, body = request(self.screen.port, "GET", "/?k=" + self.screen.token)
        self.assertEqual(status, 200)
        policy = headers["Content-Security-Policy"]
        self.assertIn("frame-src 'self'", policy, "the frame cannot be sent to another address")
        self.assertIn("frame-ancestors 'none'", policy)
        self.assertEqual(headers["Referrer-Policy"], "no-referrer", "the token never leaves as a referrer")
        self.assertIn(b'sandbox="allow-scripts"', body, "no popups, no navigation of the page")

    def test_without_the_token_nothing_is_served_or_done(self):
        for method, path in (("GET", "/"), ("GET", "/events"), ("POST", "/tap"), ("POST", "/press")):
            for query in ("", "?k=", "?k=" + self.screen.token[:-1] + "x"):
                status, _, _ = request(self.screen.port, method, path + query, body=b"{}")
                self.assertEqual(status, 403, (method, path, query))
        self.assertEqual(self.taps, [])

    def test_a_body_over_the_limit_or_of_a_negative_length_is_refused(self):
        path = "/tap?k=" + self.screen.token
        for length in ("64001", "-1", "many"):
            status, _, _ = request(
                self.screen.port, "POST", path, body=b"{}", headers={"Content-Length": length}
            )
            self.assertIn(status, (400, 413), length)
        status, _, _ = request(
            self.screen.port, "POST", path, body=json.dumps({"name": "x", "data": {}}).encode()
        )
        self.assertEqual(status, 204)
        self.assertEqual(len(self.taps), 1)


class StoredFileTests(unittest.TestCase):
    def test_the_event_log_is_its_owners_only(self):
        with tempfile.TemporaryDirectory() as folder:
            log = EventLog(Config(Path(folder)))
            log("transcript.final", text="my bank's number is in the drawer")
            self.assertEqual(stat.S_IMODE(os.stat(log.path).st_mode), 0o600)

    def test_a_fresh_data_folder_is_its_owners_only(self):
        from assistant_server import defaults

        with tempfile.TemporaryDirectory() as parent:
            config = Config(Path(parent) / "data")
            created = defaults.prepare(config)
            self.assertIn(config.data, created)
            for path in created:
                expected = 0o600 if path.is_file() else 0o700
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), expected, path)


if __name__ == "__main__":
    unittest.main()
