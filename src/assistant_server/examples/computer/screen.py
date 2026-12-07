"""The computer device's screen: a small web page served on this computer only (127.0.0.1) and
opened in the browser. No GUI toolkit, nothing to install.

It shows the device's state (idle, listening, thinking, speaking, busy), the words heard as
they arrive, the reply, the echo canceller's state, and the assistant's own screens (skill
pages, pictures) in a sandboxed frame. Its Talk button starts a turn like a key press, and
a touch on a skill page goes back to the assistant.

    screen = Screen(port=0)          # 0: any free port
    screen.start()
    print(screen.url)                # open it in a browser (screen.open() does)
    screen.push({"state": "listening", "heard": ""})

Updates reach the page as server-sent events. Every request carries a token made for this
run, so another web page open in the same browser cannot press Talk or tap a skill.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import secrets
import threading
from urllib.parse import parse_qs, urlparse

PAGE = Path(__file__).with_name("screen.html")
STATES = ("idle", "listening", "thinking", "speaking", "busy", "offline")


class Screen:
    def __init__(self, port=0, host="127.0.0.1", title="Computer device"):
        self.host, self.port, self.title = host, int(port), title
        self.token = secrets.token_urlsafe(16)
        self.on_press = lambda: None
        self.on_tap = lambda name, data, state, has_state: None
        self.on_close = lambda: None
        self.snapshot = {"state": "idle", "heard": "", "reply": "", "note": "", "page": None}
        self.lock = threading.Lock()
        self.listeners = []
        self.server = None
        self.thread = None

    @property
    def url(self):
        return f"http://{self.host}:{self.port}/?k={self.token}"

    def start(self):
        screen = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _allowed(self):
                query = parse_qs(urlparse(self.path).query)
                if query.get("k", [""])[0] != screen.token:
                    self.send_error(403)
                    return False
                return True

            def do_GET(self):
                path = urlparse(self.path).path
                if not self._allowed():
                    return
                if path == "/":
                    body = (
                        PAGE.read_text()
                        .replace("__TOKEN__", json.dumps(screen.token))
                        .replace("__TITLE__", screen.title)
                        .encode()
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    screen._stream(self.wfile)
                else:
                    self.send_error(404)

            def do_POST(self):
                path = urlparse(self.path).path
                if not self._allowed():
                    return
                length = min(int(self.headers.get("Content-Length") or 0), 64000)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    self.send_error(400)
                    return
                if path == "/press":
                    screen.on_press()
                elif path == "/tap" and isinstance(body, dict):
                    screen.on_tap(body.get("name"), body.get("data"), body.get("state"), "state" in body)
                elif path == "/close":
                    screen.on_close()
                else:
                    self.send_error(404)
                    return
                self.send_response(204)
                self.end_headers()

        self.server = ThreadingHTTPServer((self.host, self.port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, name="screen", daemon=True)
        self.thread.start()
        return self

    def open(self):
        """Open the page in the default browser (False when no browser could be started)."""
        import webbrowser

        try:
            return webbrowser.open(self.url)
        except Exception:
            return False

    def push(self, update):
        """Merge `update` into what the page shows and send it to every open page. Keys: state,
        heard, reply, note, page (an assistant screen: {"status", "name", "page", "data"}),
        echo, wake."""
        update = dict(update)
        if "state" in update and update["state"] not in STATES:
            raise ValueError(f"unknown screen state: {update['state']}")
        page = update.get("page")
        if page is not None and page.get("status") == "closed":
            update["page"] = None
        with self.lock:
            self.snapshot.update(update)
            listeners = list(self.listeners)
        for listener in listeners:
            listener.put(update)

    def _stream(self, out):
        feed = queue.Queue()
        with self.lock:
            self.listeners.append(feed)
            first = dict(self.snapshot)
        try:
            self._send(out, first)
            while self.server is not None:
                try:
                    update = feed.get(timeout=15)
                except queue.Empty:
                    out.write(b": still here\n\n")
                    out.flush()
                    continue
                if update is None:
                    return
                self._send(out, update)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with self.lock:
                if feed in self.listeners:
                    self.listeners.remove(feed)

    @staticmethod
    def _send(out, update):
        out.write(b"data: " + json.dumps(update).encode() + b"\n\n")
        out.flush()

    def stop(self):
        server, self.server = self.server, None
        with self.lock:
            listeners = list(self.listeners)
        for listener in listeners:
            listener.put(None)
        if server is not None:
            server.shutdown()
            server.server_close()
