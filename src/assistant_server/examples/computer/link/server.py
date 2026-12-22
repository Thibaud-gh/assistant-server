"""The computer device on a laptop, served by the assistant on this machine: the laptop gets a
DeviceSession of its own on the running Assistant and recognisers.

The laptop runs the device's parts (microphone, echo canceller, wake word, speaker, screen)
through client.py. Here the example's session (../device.computer_session) runs on a proxy of
those parts, `RemoteFrontEnd`, so the laptop's microphone feeds a session here and the
session's replies, states, transcripts and screens go back. The wire format and
authentication are in wire.py.

**One recogniser, two devices.** The recognisers (asr.recognisers.Recognisers) and the GPU
handoff serve one turn at a time: a new turn cancels the recognition and the speech of the
one before, whichever device it belongs to. So the two devices take turns:

- the laptop may start a turn only while no other device's turn is open on the shared
  Assistant (seen from its events, `TurnWatch`); otherwise its screen says the assistant
  is busy and nothing starts;
- when another device starts a turn while the laptop's is open, the laptop's turn is
  cancelled cleanly and its screen says why: the other device wins.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import queue
import secrets
import socket
import ssl
import threading
import time
from types import SimpleNamespace

import numpy as np

from ..device import computer_session
from . import wire

BUSY = "The assistant is busy with another device. Try again in a moment."
TAKEN = "Another device started talking, so this request was stopped."


class TurnWatch:
    """The turns open on the shared Assistant that are not this link's, from its events
    (Assistant.observe): a turn is open from turn.started to turn.ended. A turn that has
    said nothing for `stale_s` no longer counts (a turn that ended without its event must
    not lock the laptop out)."""

    def __init__(self, assistant, stale_s=90.0):
        self.stale_s = stale_s
        self.lock = threading.Lock()
        self.open = {}  # turn id -> monotonic time of its last event
        self.mine = set()
        self.session = None
        self.started = lambda turn: None  # another device's turn began
        self.assistant = assistant
        assistant.observe(self.observe)

    def close(self):
        self.assistant.unobserve(self.observe)

    def _is_mine(self, turn):
        if turn in self.mine:
            return True
        session = self.session
        if session is not None and turn in {session.asr_owner, session.session, session.reply_owner}:
            self.mine.add(turn)
            return True
        return False

    def observe(self, event):
        turn, name = event.get("turn_id"), event.get("event")
        if not turn:
            return
        began = False
        with self.lock:
            if self._is_mine(turn):
                return
            if name == "turn.started":
                began = turn not in self.open
                self.open[turn] = time.monotonic()
            elif name == "turn.ended":
                self.open.pop(turn, None)
            elif turn in self.open:
                self.open[turn] = time.monotonic()
        if began:
            self.started(turn)

    def busy(self):
        now = time.monotonic()
        with self.lock:
            for turn, last in list(self.open.items()):
                if now - last > self.stale_s:
                    del self.open[turn]
            return bool(self.open)


class RemoteFrontEnd:
    """The laptop's front end as seen from here: the calls of DeviceFrontEnd, sent over the
    link; what the laptop sends comes back through the same handlers."""

    has_screen = True

    def __init__(self, link_wire, hello, log, max_queue=400):
        self.wire = link_wire
        self.log = log
        echo = hello.get("echo") or {}
        self.echo_cancelling = bool(echo.get("cancelling"))
        self.barge_in_ready = bool(echo.get("settled"))
        self.on_audio = lambda pcm: None
        self.on_trigger = lambda trigger: None
        self.on_drained = lambda play_id: None
        self.on_tap = lambda name, data, state, has_state: None
        self.on_close_screen = lambda: None
        self.on_echo = lambda status: None
        self.outgoing = queue.Queue(maxsize=max_queue)
        self.broken = threading.Event()
        self.writer = threading.Thread(target=self._write, name="computer-link-writer", daemon=True)
        self.writer.start()

    # DeviceFrontEnd's calls: never block (the session's playback thread makes them).

    def _put(self, item):
        try:
            self.outgoing.put_nowait(item)
        except queue.Full:  # the laptop stopped reading: give up on this connection
            if not self.broken.is_set():
                self.log("computer.link_stalled")
            self.broken.set()
            self.wire.close()

    def play(self, play_id, frame):
        self._put(("play", play_id, np.asarray(frame, dtype=np.int16)))

    def end_play(self, play_id):
        self._put(("json", {"t": "end_play", "id": play_id}))

    def stop_play(self):
        self._put(("json", {"t": "stop_play"}))

    def show(self, update):
        self._put(("json", {"t": "show", "update": update}))

    def close(self):
        self.broken.set()
        try:
            self.outgoing.put_nowait(None)
        except queue.Full:
            pass

    def _write(self):
        while True:
            item = self.outgoing.get()
            if item is None or self.broken.is_set():
                return
            try:
                if item[0] == "play":
                    self.wire.send_play(item[1], item[2])
                else:
                    self.wire.send_json(item[1])
            except OSError:
                self.broken.set()
                self.wire.close()
                return


class ComputerLink:
    """Listens for one laptop at a time (a new one replaces the old: a laptop that comes back
    after a network drop is not refused while the old connection times out)."""

    def __init__(
        self,
        assistant,
        asr,
        log,
        directory,
        hosts=None,
        port=None,
        session_options=None,
        endpoint=None,
        streaming=None,
        idle_timeout_s=20.0,
    ):
        self.assistant, self.asr, self.log = assistant, asr, log
        self.directory = Path(directory)
        self.session_options = dict(session_options or {})
        self.endpoint = endpoint
        self.streaming = streaming
        self.idle_timeout_s = idle_timeout_s
        path = self.directory / wire.LINK_FILE
        if not path.exists() or hosts is not None or port is not None:
            old = wire.read_link(path) if path.exists() else {}
            wire.prepare(
                self.directory,
                hosts or old["hosts"],
                port if port is not None else old.get("port", wire.PORT),
            )
        self.link = wire.read_link(path)
        self.hosts = list(hosts or self.link["hosts"])
        self.port = int(port if port is not None else self.link["port"])
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.minimum_version = ssl.TLSVersion.TLSv1_2
        self.context.load_cert_chain(self.directory / "server-cert.pem", self.directory / "server-key.pem")
        self.watch = TurnWatch(assistant)
        self.watch.started = self._other_device_started
        self.listeners = []
        self.lock = threading.Lock()
        self.current = None  # (wire, front, session, engine)
        self.closed = threading.Event()

    # Listening.

    def start(self):
        for host in self.hosts:
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                listener.bind((host, self.port))
            except OSError as error:  # an interface that is down (a VPN off)
                self.log("computer.bind_failed", host=host, port=self.port, error=str(error))
                listener.close()
                continue
            listener.listen(2)
            self.listeners.append(listener)
            self.port = listener.getsockname()[1]
            threading.Thread(target=self._accept, args=(listener,), name="computer-link", daemon=True).start()
            self.log("computer.listening", host=host, port=self.port)
        if not self.listeners:
            self.log("computer.not_listening", port=self.port)
        return self

    def close(self):
        self.closed.set()
        for listener in self.listeners:
            listener.close()
        self._drop()
        self.watch.close()

    def _accept(self, listener):
        while not self.closed.is_set():
            try:
                raw, peer = listener.accept()
            except OSError:
                return
            threading.Thread(
                target=self._serve, args=(raw, peer), name="computer-link-conn", daemon=True
            ).start()

    def _serve(self, raw, peer):
        link_wire = None
        try:
            raw.settimeout(8)
            wire.tune(raw)
            sock = self.context.wrap_socket(raw, server_side=True)
            link_wire = wire.Wire(sock, timeout=8)
            nonce = secrets.token_hex(32)
            link_wire.send_json({"t": "challenge", "nonce": nonce})
            kind, hello = link_wire.receive()
            if (
                kind != wire.JSON
                or hello.get("t") != "hello"
                or not wire.hmac.compare_digest(
                    str(hello.get("proof", "")), wire.proof(self.link["secret"], nonce)
                )
            ):
                self.log("computer.refused", peer=peer[0], reason="unauthenticated")
                link_wire.send_json({"t": "refused", "reason": "wrong link file"})
                link_wire.close()
                return
            if hello.get("version") != wire.VERSION:
                link_wire.send_json({"t": "refused", "reason": "update the laptop's copy of the code"})
                link_wire.close()
                return
            link_wire.timeout = self.idle_timeout_s
            self._run(link_wire, hello, peer)
        except (OSError, EOFError, ValueError, ssl.SSLError) as error:
            self.log(
                "computer.connection_failed", peer=peer[0], error=f"{type(error).__name__}: {error}"[:200]
            )
            if link_wire is not None:
                link_wire.close()
            else:
                raw.close()

    def _models(self):
        """The loaded CPU models for the package's own end of speech (no device score),
        with one streaming end-of-turn stream per capture; None with an injected endpoint."""
        if self.endpoint is not None or self.streaming is None:
            return None
        return SimpleNamespace(turn=self.session_options.get("turn_models"), turn_stream=self.streaming.fork)

    def _run(self, link_wire, hello, peer):
        front = RemoteFrontEnd(link_wire, hello, self.log)
        session = computer_session(
            front,
            self.assistant,
            asr=self.asr,
            endpoint=self.endpoint,
            models=self._models(),
            log=self.log,
            tuning=self.session_options,
            gate=self._gate,
            on_event=lambda event: self._event(event, session),
        )
        engine = session.engine
        engine.connection_id = "computer"
        with self.lock:
            old, self.current = self.current, (link_wire, front, session, engine)
        if old is not None:
            self.log("computer.replaced")
            self._close(old)
        self.watch.session = engine
        link_wire.send_json({"t": "welcome", "echo_cancellation": session.echo_cancelled})
        session.view.show({"state": "busy" if self.watch.busy() else "idle", "note": "", "page": None})
        self.log(
            "computer.connected",
            peer=peer[0],
            echo=(hello.get("echo") or {}).get("backend"),
            echo_cancellation=session.echo_cancelled,
            wake=hello.get("wake"),
        )
        late = 0
        try:
            while not front.broken.is_set():
                kind, value = link_wire.receive()
                if kind == wire.MIC:
                    if session.pending > 50:
                        # The session here fell a second behind: drop audio to stay live.
                        late += 1
                        if late % 50 == 1:
                            self.log("computer.mic_dropped", frames=late)
                        continue
                    front.on_audio(value)
                elif kind == wire.JSON:
                    self._message(value, front, link_wire)
        except (OSError, EOFError, ValueError) as error:
            self.log("computer.disconnected", peer=peer[0], error=f"{type(error).__name__}: {error}"[:200])
        finally:
            with self.lock:
                mine = self.current is not None and self.current[0] is link_wire
                if mine:
                    self.current = None
            self._close((link_wire, front, session, engine))
            if mine:
                self.watch.session = None

    def _message(self, message, front, link_wire):
        kind = message["t"]
        if kind == "trigger":
            front.on_trigger(str(message.get("trigger", "button")))
            if type(message.get("id")) is int:
                # The turn is queued on the session (in order with the microphone audio): the
                # laptop then knows the trigger arrived and need not send it again after a
                # reconnect.
                front._put(("json", {"t": "trigger_done", "id": message["id"]}))
        elif kind == "drained" and type(message.get("id")) is int:
            front.on_drained(message["id"])
        elif kind == "tap":
            front.on_tap(message.get("name"), message.get("data"), message.get("state"), "state" in message)
        elif kind == "close_screen":
            front.on_close_screen()
        elif kind == "echo":
            status = message.get("status") or {}
            front.barge_in_ready = bool(status.get("settled")) and front.echo_cancelling
            # Talking over a reply: only with a strong canceller that has settled.
            front.on_echo({"cancelling": front.echo_cancelling, "settled": front.barge_in_ready})
            self.log("computer.echo", **{k: status.get(k) for k in ("backend", "settled", "delay_ms")})
        elif kind == "ping":
            front._put(("json", {"t": "pong"}))

    def _close(self, current):
        link_wire, front, session, engine = current
        try:
            session.close()
        except Exception as error:
            self.log("computer.close_error", error=type(error).__name__)
        front.close()
        link_wire.close()

    def _drop(self):
        with self.lock:
            current, self.current = self.current, None
        if current is not None:
            self._close(current)

    # Two devices, one recogniser.

    def _gate(self, trigger):
        return BUSY if self.watch.busy() else None

    def _other_device_started(self, turn):
        with self.lock:
            current = self.current
        if current is not None:
            self.taken_by = turn
            current[2].cancel("other_device")  # only an open turn is cancelled

    def _event(self, event, session):
        """The laptop's turn was cancelled because another device started talking."""
        if event.get("event") == "cancelled" and event.get("reason") == "other_device":
            self.log("computer.preempted", session=event.get("turn_id"), by=getattr(self, "taken_by", None))
            session.view.show({"state": "busy", "note": TAKEN})


def main(argv=None):
    parser = argparse.ArgumentParser(description="The computer device link: make the link file.")
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("prepare", help="make (or keep) the secret and certificate; write the link file")
    make.add_argument("--hosts", required=True, help="addresses the laptop may reach, best first")
    make.add_argument("--port", type=int, default=wire.PORT)
    make.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args(argv)
    path = wire.prepare(args.dir, [h.strip() for h in args.hosts.split(",") if h.strip()], args.port)
    print(f"Link file: {path} (mode 600). Copy it to the laptop; never commit or share it.")


if __name__ == "__main__":
    main()
