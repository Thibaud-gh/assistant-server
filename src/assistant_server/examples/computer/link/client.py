"""The computer device on this laptop, talking to the assistant on the desktop.

Runs the device's parts here (microphone, echo canceller, wake word, speaker, screen) and
streams them to the desktop's computer link (server.py). Setup: ../README.md.

    python -m assistant_server.examples.computer.link.client --link ~/computer-link.json
    python -m assistant_server.examples.computer.link.client --list-devices

Needs Python 3.10+, numpy and sounddevice; openwakeword (+ onnxruntime) for the wake word
and livekit for the strong echo canceller are optional: without them Enter (or the
screen's Talk button) starts a turn, and use headphones.
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys
import threading
import time

import numpy as np

from . import wire

DEFAULT_LINK = Path("~/computer-link.json")
STATES = {"idle", "listening", "thinking", "speaking", "busy", "offline"}


def say(line):
    print(time.strftime("%H:%M:%S"), line, flush=True)


class Client:
    """Carries a DeviceFrontEnd's calls to and from the desktop, reconnecting when the link
    drops. Microphone audio waits in a short queue: if the network falls behind by more
    than `max_backlog_s`, the oldest audio is dropped so what arrives stays live."""

    def __init__(self, front, link, hosts=None, log=say, max_backlog_s=0.4, retry_s=3.0):
        self.front, self.link, self.say = front, link, log
        self.hosts = list(hosts or link["hosts"])
        self.retry_s = retry_s
        self.max_backlog = max(1, int(max_backlog_s * 50))
        self.wire = None
        self.connected = threading.Event()
        self.closed = threading.Event()
        self.mic = deque()
        self.mic_ready = threading.Condition()
        self.dropped = 0
        self.heard_sound = False
        self.silent_frames = 0
        self.played_frames = 0
        # Triggers not yet confirmed by the desktop (trigger_done): id -> (monotonic time, kind).
        # One that the link lost is sent again after the reconnect while it is fresh, and
        # otherwise refused on the screen: a trigger is never dropped silently.
        self.pending = {}
        self.sent = set()  # ids of triggers written to the current link
        self.trigger_ids = 0
        front.on_audio = self._audio
        front.on_trigger = self._trigger
        front.on_drained = lambda play_id: self._send({"t": "drained", "id": play_id})
        front.on_tap = lambda name, data, state, has_state: self._send(
            {"t": "tap", "name": name, "data": data, **({"state": state} if has_state else {})}
        )
        front.on_close_screen = lambda: self._send({"t": "close_screen"})
        front.on_echo = self._echo

    # Out to the desktop.

    def _send(self, message):
        link_wire = self.wire
        if link_wire is None:
            return
        try:
            link_wire.send_json(message)
        except OSError:
            link_wire.close()

    def _audio(self, pcm):
        self._check_level(pcm)
        if self.wire is None:
            return
        with self.mic_ready:
            self.mic.append(pcm)
            frames = sum(1 for item in self.mic if not isinstance(item, dict))
            if frames > self.max_backlog:
                # The network fell behind: drop the oldest audio, keep any trigger in place.
                extra = frames - self.max_backlog
                kept = deque()
                for item in self.mic:
                    if extra and not isinstance(item, dict):
                        extra -= 1
                        self.dropped += 1
                        continue
                    kept.append(item)
                self.mic = kept
            self.mic_ready.notify()

    SILENT_FRAMES = 150  # 3 s

    def _check_level(self, pcm):
        """A microphone that gives exact silence for 3 s is almost always one the system does
        not let this program use (macOS: Privacy & Security, Microphone)."""
        if self.heard_sound:
            return
        if np.any(pcm):
            self.heard_sound = True
            return
        self.silent_frames += 1
        if self.silent_frames == self.SILENT_FRAMES:
            self.say(
                "the microphone gives only silence: allow the terminal to use the microphone "
                "(System Settings > Privacy & Security > Microphone), then restart the terminal; "
                "or choose another --input (--list-devices)"
            )
            self.front.show({"note": "The microphone gives only silence (see the terminal)."})

    TRIGGER_FRESH_S = 3.0  # a trigger older than this is not carried out after a reconnect

    def _trigger(self, trigger):
        """A trigger goes out in order with the microphone audio around it. Without a link it
        waits (start-up, a reconnect) and goes out when the link is up, if still fresh."""
        with self.mic_ready:
            self.trigger_ids += 1
            message = {"t": "trigger", "trigger": trigger, "id": self.trigger_ids}
            self.pending[self.trigger_ids] = (time.monotonic(), message)
            if self.wire is not None:
                self.mic.append(message)
                self.mic_ready.notify()
                return
        self.front.show({"state": "offline", "note": "Connecting to the desktop..."})

    def _connected(self, link_wire):
        """The link is up: from now on triggers go straight out. The fresh unconfirmed ones
        go first (in the same step, so none is sent twice); the old are refused."""
        now = time.monotonic()
        with self.mic_ready:
            self.wire = link_wire
            self.sent = set()
            stale = [i for i, (at, _) in self.pending.items() if now - at > self.TRIGGER_FRESH_S]
            for i in stale:
                del self.pending[i]
            for i in sorted(self.pending):
                self.mic.append(self.pending[i][1])
            self.mic_ready.notify()
        if stale:
            self._refuse_stale()

    def _expire_pending(self):
        """Without a link, or with no answer, a trigger that is no longer fresh is refused."""
        now = time.monotonic()
        with self.mic_ready:
            stale = [i for i, (at, _) in self.pending.items() if now - at > self.TRIGGER_FRESH_S]
            for i in stale:
                del self.pending[i]
        if stale:
            self._refuse_stale()

    def _refuse_stale(self):
        note = "That request did not reach the desktop. Please try again."
        self.say(note)
        self.front.show({"state": "offline" if self.wire is None else "idle", "note": note})

    def _echo(self, status):
        self.say(
            f"echo canceller: {status['backend']}"
            + (" settled: talking over replies works now" if status["settled"] else " not settled")
        )
        self._send({"t": "echo", "status": status})

    def _send_mic(self, link_wire):
        while not self.closed.is_set() and self.wire is link_wire:
            with self.mic_ready:
                while not self.mic and self.wire is link_wire and not self.closed.is_set():
                    self.mic_ready.wait(0.5)
                frames = list(self.mic)
                self.mic.clear()
            try:
                for item in frames:
                    if isinstance(item, dict):
                        link_wire.send_json(item)
                        self.sent.add(item.get("id"))
                    else:
                        link_wire.send_mic(item)
            except OSError:
                link_wire.close()
                return

    def _ping(self, link_wire):
        ticks = 0
        while not self.closed.wait(1.0) and self.wire is link_wire:
            # A trigger the desktop never confirmed (more than TRIGGER_FRESH_S ago + 2 s).
            now = time.monotonic()
            with self.mic_ready:
                lost = [i for i, (at, _) in self.pending.items() if now - at > self.TRIGGER_FRESH_S + 2]
                for i in lost:
                    del self.pending[i]
            if lost:
                self._refuse_stale()
            ticks += 1
            if ticks % 5:
                continue
            try:
                link_wire.send_json({"t": "ping"})
            except OSError:
                link_wire.close()
                return

    # In from the desktop.

    def _read(self, link_wire):
        front = self.front
        while True:
            kind, value = link_wire.receive()
            if kind == wire.PLAY:
                front.play(*value)
                self.played_frames += 1
            elif kind == wire.JSON:
                t = value["t"]
                if t == "trigger_done":
                    with self.mic_ready:
                        self.pending.pop(value.get("id"), None)
                elif t == "end_play" and type(value.get("id")) is int:
                    front.end_play(value["id"])
                elif t == "stop_play":
                    front.stop_play()
                elif t == "show" and isinstance(value.get("update"), dict):
                    update = value["update"]
                    if update.get("state") in {"listening", "busy"}:
                        # The desktop started (or refused) a turn: the triggers already sent
                        # on this link have arrived (a desktop without trigger_done says so).
                        with self.mic_ready:
                            for i in self.sent & set(self.pending):
                                del self.pending[i]
                    if update.get("state", "idle") in STATES:
                        front.show(update)
                        if update.get("note"):
                            self.say(update["note"])

    # The connection, kept up.

    def hello(self):
        return {
            "echo": self.front.echo_status(),
            "wake": getattr(self.front.wake_word, "name", None),
            "name": "computer",
        }

    def connect_once(self):
        errors = []
        for host in self.hosts:
            try:
                link_wire, _ = wire.connect(self.link, host, hello=self.hello())
                return link_wire, host
            except wire.LinkError as error:
                errors.append(str(error))
        raise wire.LinkError("; ".join(errors))

    def run(self):
        """Connect, serve, reconnect, until close()."""
        reported = None
        while not self.closed.is_set():
            try:
                link_wire, host = self.connect_once()
            except wire.LinkError as error:
                if str(error) != reported:
                    self.say(f"not connected: {error}. Retrying every {self.retry_s:.0f} s.")
                    reported = str(error)
                self.front.show({"state": "offline", "note": "Connecting to the desktop..."})
                self._expire_pending()
                self.closed.wait(self.retry_s)
                continue
            reported = None
            self.say(f"connected to the desktop at {host}")
            self._connected(link_wire)
            self.connected.set()
            threading.Thread(target=self._send_mic, args=(link_wire,), daemon=True).start()
            threading.Thread(target=self._ping, args=(link_wire,), daemon=True).start()
            try:
                self._read(link_wire)
            except (OSError, EOFError, ValueError) as error:
                if not self.closed.is_set():
                    self.say(f"link lost ({type(error).__name__}: {error}); reconnecting")
            finally:
                self.wire = None
                self.connected.clear()
                link_wire.close()
                with self.mic_ready:
                    self.mic.clear()
                    self.mic_ready.notify_all()
                self.front.stop_play()
                self.front.show({"state": "offline", "note": "Link to the desktop lost; reconnecting..."})

    def start(self):
        threading.Thread(target=self.run, name="computer-link-client", daemon=True).start()
        return self

    def close(self):
        self.closed.set()
        link_wire = self.wire
        if link_wire is not None:
            link_wire.close()


def main(argv=None):
    from .. import run
    from ..audio import AudioUnavailable, list_devices

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--link", type=Path, default=DEFAULT_LINK, help="the link file copied from the desktop"
    )
    parser.add_argument("--host", help="the desktop's address, instead of those in the link file")
    run.add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        if args.list_devices:
            print(list_devices())
            return 0
        link = wire.read_link(args.link)
        front = run.build_front_end(args, log=say, title="Assistant on this laptop")
    except (AudioUnavailable, wire.LinkError) as error:
        say(f"cannot start: {error}")
        return 2
    client = Client(front, link, hosts=[args.host] if args.host else None)
    front.start()
    client.start()
    run.open_screen(front, args, log=say)
    try:
        run.wait_for_quit(front, log=say)
    finally:
        client.close()
        front.close()
        if client.dropped:
            say(f"{client.dropped} microphone frames dropped while the network was behind")
    return 0


if __name__ == "__main__":
    sys.exit(main())
