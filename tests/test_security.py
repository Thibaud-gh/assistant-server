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
