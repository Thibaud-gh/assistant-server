"""The private link between a computer device on one machine (client.py, a laptop) and the
assistant on another (server.py, the desktop): framing, the link file, and authentication.
Standard library and numpy only, so the laptop needs nothing more.

Transport: one TLS connection over TCP. The laptop pins the desktop's self-signed
certificate by its SHA-256 (the link file carries it), so nobody in between can read or
change the audio. Then the desktop sends a random challenge and the laptop answers with an
HMAC-SHA256 of it under the shared secret: the secret itself never crosses the network.

Every message is a frame: a 4-byte big-endian length, one kind byte, then the payload.

    J  JSON object {"t": type, ...}           control, both ways
    M  int16 little-endian PCM, 16 kHz mono   microphone, laptop -> desktop (20 ms per frame)
    P  uint32 play id + int16 LE PCM          reply audio, desktop -> laptop (20 ms per frame)

Control messages. Laptop -> desktop: hello {proof, version, echo, wake, name}, trigger
{trigger: "wake_word" | "button", id}, drained {id}, tap {name, data, state?}, close_screen,
echo {status}, ping. Desktop -> laptop: challenge {nonce}, welcome, refused {reason},
trigger_done {id} (the turn was started or refused), end_play {id}, stop_play,
show {update}, pong. A trigger the desktop has not confirmed when the link drops is sent
again after the reconnect while it is fresh (3 s), else refused on the laptop's screen.

The link file (computer-link.json, mode 600) holds the secret, the certificate, the
desktop's addresses and its port. It is made on the desktop (`prepare`) and copied to the
laptop by hand; a copy is a key to the assistant.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import select
import socket
import ssl
import struct
import subprocess
import threading
import time

import numpy as np

VERSION = 1
PORT = 8766
MAX_FRAME = 1 << 20
JSON, MIC, PLAY = b"J", b"M", b"P"
LENGTH = struct.Struct("!I")
PLAY_ID = struct.Struct("!I")
LINK_FILE = "computer-link.json"


class LinkError(RuntimeError):
    """The link failed in a way the user can act on (the message says how)."""


# The link file.


def fingerprint(pem):
    return hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest()


def prepare(directory, hosts, port=PORT):
    """Make (or keep) the desktop's certificate and the shared secret; write the link file.
    Returns its path. An existing secret and certificate are kept, so a copy already on
    the laptop goes on working."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    cert, key = directory / "server-cert.pem", directory / "server-key.pem"
    if not cert.exists() or not key.exists():
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "3650",
                "-subj",
                "/CN=computer-link",
                "-keyout",
                str(key),
                "-out",
                str(cert),
            ],
            check=True,
            capture_output=True,
        )
    key.chmod(0o600)
    cert.chmod(0o600)
    path = directory / LINK_FILE
    old = json.loads(path.read_text()) if path.exists() else {}
    link = {
        "version": VERSION,
        "hosts": list(hosts),
        "port": int(port),
        "secret": old.get("secret") or secrets.token_hex(32),
        "certificate": cert.read_text(),
    }
    temporary = path.with_suffix(".tmp")
    temporary.touch(mode=0o600)
    temporary.chmod(0o600)
    temporary.write_text(json.dumps(link, indent=2) + "\n")
    os.replace(temporary, path)
    return path


def read_link(path):
    """The link file's contents. It holds the secret: a file others could read is made private."""
    path = Path(path).expanduser()
    if not path.exists():
        raise LinkError(f"no link file at {path}: copy {LINK_FILE} from the desktop (see the README)")
    if path.stat().st_mode & 0o077:  # a copy others can read
        path.chmod(0o600)
    try:
        link = json.loads(path.read_text())
        assert link["version"] == VERSION and link["secret"] and link["certificate"] and link["hosts"]
    except (ValueError, KeyError, AssertionError, TypeError):
        raise LinkError(f"{path} is not a valid link file: copy it again from the desktop") from None
    return link


def proof(secret, nonce):
    return hmac.new(
        bytes.fromhex(secret), b"computer-link:" + bytes.fromhex(nonce), hashlib.sha256
    ).hexdigest()


# Framing.


class Wire:
    """Frames over a connected (TLS) socket. `send_*` may be called from any thread, while one
    other thread calls `receive()`.

    One TLS connection must never be read and written by two threads at the same moment:
    with OpenSSL underneath, a read that overlaps a write on another thread can come back
    as a false end of stream, and the link drops (a trigger pressed right after
    connecting once dropped it). So the socket is non-blocking, and every TLS call,
    read or write, is made under one lock; waiting for the network (select) happens outside
    it. A second lock keeps one frame whole: while a full send buffer makes one thread wait
    in the middle of its frame, another thread's frame must not go out in between. `timeout`
    (seconds, or None) bounds how long `receive()` waits for a frame."""

    WRITE_TIMEOUT_S = 10.0

    def __init__(self, sock, timeout=None):
        self.sock = sock
        self.timeout = timeout
        self.lock = threading.Lock()
        self.sending = threading.Lock()  # held for a whole frame; taken before `lock`
        self.buffer = bytearray()
        self.closed = False
        sock.setblocking(False)

    def _wait(self, read, write, seconds):
        try:
            select.select([self.sock] if read else [], [self.sock] if write else [], [], seconds)
        except (ValueError, OSError):  # closed by another thread meanwhile
            raise EOFError("connection closed") from None
        if self.closed:
            raise EOFError("connection closed")

    def _send(self, kind, payload):
        with self.sending:
            self._send_frame(memoryview(LENGTH.pack(len(payload) + 1) + kind + payload))

    def _send_frame(self, data):
        deadline = time.monotonic() + self.WRITE_TIMEOUT_S
        while data:
            with self.lock:
                if self.closed:
                    raise OSError("connection closed")
                try:
                    data = data[self.sock.send(data) :]
                    continue
                except (ssl.SSLWantWriteError, BlockingIOError):
                    want_read = False
                except ssl.SSLWantReadError:
                    want_read = True
            if time.monotonic() > deadline:
                raise TimeoutError("the other side stopped reading")
            try:
                self._wait(want_read, not want_read, 0.2)
            except EOFError:
                raise OSError("connection closed") from None

    def _read(self, count):
        """Exactly `count` bytes (EOFError at the end of the stream, TimeoutError after
        `timeout` seconds without them)."""
        deadline = None if self.timeout is None else time.monotonic() + self.timeout
        while len(self.buffer) < count:
            with self.lock:
                if self.closed:
                    raise EOFError("connection closed")
                try:
                    chunk = self.sock.recv(65536)
                except (ssl.SSLWantReadError, BlockingIOError):
                    chunk, want_write = None, False
                except ssl.SSLWantWriteError:
                    chunk, want_write = None, True
                except ssl.SSLZeroReturnError:
                    chunk = b""
                pending = getattr(self.sock, "pending", int)() if chunk is None else 0
            if chunk == b"":
                raise EOFError("connection closed")
            if chunk:
                self.buffer += chunk
                continue
            if pending:
                continue
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("nothing received in time")
            self._wait(not want_write, want_write, 0.2)
        data = bytes(self.buffer[:count])
        del self.buffer[:count]
        return data

    def send_json(self, message):
        self._send(JSON, json.dumps(message, separators=(",", ":")).encode())

    def send_mic(self, pcm):
        self._send(MIC, np.asarray(pcm, dtype="<i2").tobytes())

    def send_play(self, play_id, pcm):
        self._send(PLAY, PLAY_ID.pack(play_id) + np.asarray(pcm, dtype="<i2").tobytes())

    def receive(self):
        """(kind, value): a dict for J, int16 samples for M, (play id, samples) for P."""
        (length,) = LENGTH.unpack(self._read(4))
        if not 1 <= length <= MAX_FRAME:
            raise ValueError("bad frame length")
        body = self._read(length)
        kind, payload = body[:1], body[1:]
        if kind == JSON:
            message = json.loads(payload)
            if not isinstance(message, dict) or not isinstance(message.get("t"), str):
                raise ValueError("bad control message")
            return kind, message
        if kind == MIC:
            return kind, np.frombuffer(payload, dtype="<i2").astype(np.int16)
        if kind == PLAY:
            (play_id,) = PLAY_ID.unpack(payload[:4])
            return kind, (play_id, np.frombuffer(payload[4:], dtype="<i2").astype(np.int16))
        raise ValueError("unknown frame kind")

    def close(self):
        self.closed = True
        try:
            self.sock.close()
        except OSError:
            pass


def tune(sock):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)


# The laptop's side of the handshake.


def connect(link, host, timeout=4.0, hello=None):
    """A Wire to `host`, after pinning the certificate and answering the challenge. Raises
    LinkError with a message for each step that can fail."""
    port = int(link["port"])
    try:
        raw = socket.create_connection((host, port), timeout=timeout)
    except OSError as error:
        raise LinkError(f"cannot reach {host}:{port} ({error})") from None
    tune(raw)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE  # the certificate is pinned below instead
    try:
        sock = context.wrap_socket(raw)
        der = sock.getpeercert(binary_form=True)
    except (OSError, ssl.SSLError) as error:
        raw.close()
        raise LinkError(f"TLS with {host}:{port} failed ({error})") from None
    if not hmac.compare_digest(hashlib.sha256(der).hexdigest(), fingerprint(link["certificate"])):
        sock.close()
        raise LinkError(f"{host}:{port} is not the desktop of this link file (certificate differs)")
    wire = Wire(sock, timeout=timeout)
    try:
        kind, challenge = wire.receive()
        if kind != JSON or challenge.get("t") != "challenge":
            raise LinkError("unexpected answer from the desktop")
        wire.send_json(
            {
                "t": "hello",
                "version": VERSION,
                "proof": proof(link["secret"], challenge["nonce"]),
                **(hello or {}),
            }
        )
        kind, answer = wire.receive()
    except (OSError, EOFError, ValueError) as error:
        wire.close()
        raise LinkError(f"the desktop closed the link during the handshake ({error})") from None
    if answer.get("t") != "welcome":
        wire.close()
        raise LinkError(f"the desktop refused the link: {answer.get('reason', 'no reason given')}")
    wire.timeout = None
    return wire, answer
