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

