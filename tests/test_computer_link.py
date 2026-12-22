"""The computer example on two machines (examples/computer/link), both here on loopback: the
laptop's client with a WAV file for a microphone, the nlms echo canceller and a paced null
speaker, against the desktop's listener. The assistant is the public Assistant with the
stand-in planner, voice and rules of assistant_server.testing, with its scripted recogniser
and end-of-speech detector. Also: authentication, the pinned certificate, other devices on
the same assistant that win (busy, and one taking over), and the three commands."""

import contextlib
import io
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import wave

import numpy as np

import assistant_server
from assistant_server import Assistant
from assistant_server.config import Config
from assistant_server.examples.computer import run
from assistant_server.examples.computer.audio import NullSpeaker, WavMicrophone
from assistant_server.examples.computer.frontend import DeviceFrontEnd, make_canceller
from assistant_server.examples.computer.link import __main__ as command, server, wire
from assistant_server.examples.computer.link.client import Client
from assistant_server.rules import default_rules
from assistant_server.testing import wait, Commands, Endpoint, Planner, Recogniser, Rules, Voice
from assistant_server.testing import Judge

RATE = 16000


def tone(seconds, hz=300.0, level=4000):
    t = np.arange(int(seconds * RATE)) / RATE
    return np.round(level * np.sin(2 * np.pi * hz * t)).astype(np.int16)


def silence(seconds):
    return np.zeros(int(seconds * RATE), dtype=np.int16)


class FakeScreen:
    def __init__(self):
        self.updates = []
        self.on_press = self.on_tap = self.on_close = None

    def start(self):
        pass

    def stop(self):
        pass

    def push(self, update):
        self.updates.append(dict(update))

    def states(self):
        return [u["state"] for u in self.updates if "state" in u]

    def has(self, **fields):
        return any(all(u.get(k) == v for k, v in fields.items()) for u in self.updates)


class LinkCase(unittest.TestCase):
    others_first = False

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.planner = Planner(
            {"And what should I cook tonight?": ("Pasta or soup?", True), "Soup.": ("Soup it is.", False)}
        )
        self.voice = Voice()
        self.events = []
        self.assistant = Assistant(
            planner=self.planner,
            rules=[Commands(), *default_rules()],
            tts=self.voice,
            config=Config(self.folder / "data"),
            log=self.log,
        )
        # The package's judges are on by default; each would be a `claude` process: stand-ins.
        self.assistant.judge_factory = self.assistant.barge_judge_factory = lambda: Judge("continue")
        self.addCleanup(self.assistant.close)
        Endpoint.made = []
        self.asr = Recogniser(["What time is it?", "And what should I cook tonight?", "Soup."])
        wire.prepare(self.folder / "link", ["127.0.0.1"], 0)
        self.link_server = server.ComputerLink(
            self.assistant,
            self.folder / "link",
            others_first=self.others_first,
            log=self.log,
            asr=self.asr,
            endpoint=(Endpoint, Rules),
        ).start()
        self.addCleanup(self.link_server.close)
        self.link = dict(wire.read_link(self.folder / "link" / wire.LINK_FILE), port=self.link_server.port)

    def log(self, event, **fields):
        self.events.append((event, fields))

    def logged(self, name):
        return [fields for event, fields in self.events if event == name]

    def client(self, microphone=None, link=None, start=True):
        self.screen = FakeScreen()
        self.speaker = NullSpeaker(speed=1)
        front = DeviceFrontEnd(
            microphone=microphone,
            speaker=self.speaker,
            echo=make_canceller("nlms", log=lambda line: None),
            screen=self.screen,
            log=lambda line: None,
        )
        self.lines = []
        client = Client(front, link or self.link, log=self.lines.append, retry_s=0.2)
        if start:
            front.start()
            client.start()
        self.addCleanup(front.close)
        self.addCleanup(client.close)
        return front, client

    def session(self):
        self.assertTrue(wait(lambda: self.link_server.current is not None, 5), self.events)
        session = self.link_server.current[3]
        session.playback.output_latency_s = 0.05
        return session


class LinkTests(LinkCase):
    def test_the_link_file_is_private_and_complete(self):
        path = self.folder / "link" / wire.LINK_FILE
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        link = wire.read_link(path)
        self.assertEqual(link["hosts"], ["127.0.0.1"])
        self.assertEqual(len(link["secret"]), 64)
        # Preparing again keeps the secret: a copy on the laptop goes on working.
        wire.prepare(self.folder / "link", ["127.0.0.1"], 0)
        self.assertEqual(wire.read_link(path)["secret"], link["secret"])
        self.assertFalse(any(link["secret"] in repr(fields) for _, fields in self.events))

    def test_a_link_file_others_can_read_is_made_private(self):
        path = self.folder / "link" / wire.LINK_FILE
        path.chmod(0o644)
        wire.read_link(path)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_without_a_link_file_it_says_how_to_make_one(self):
        with self.assertRaisesRegex(wire.LinkError, "make it first.* prepare ADDRESS"):
            server.ComputerLink(self.assistant, self.folder / "empty")
        self.assertFalse((self.folder / "empty").exists())

    def test_a_whole_conversation_from_a_wav_microphone(self):
        """Talk, the assistant's end of speech, the reply played on the laptop, a request in
        the window after it (no trigger), and the answer to the planner's question."""
        audio = np.concatenate(
            [silence(1.5), tone(0.6), silence(1.9), tone(0.6), silence(2.4), tone(0.6), silence(2.0)]
        )
        path = self.folder / "request.wav"
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes(audio.astype("<i2").tobytes())
        # The file starts with 1.5 s of quiet room: time to connect and press the key.
        front, client = self.client(microphone=WavMicrophone(path, speed=1))
        self.assertTrue(client.connected.wait(5), self.lines)
        session = self.session()
        self.assertFalse(session.echo_cancellation, "nlms is not a strong canceller")
        # The trigger: a key press, before the speech in the file.
        front.press("button")
        self.assertTrue(wait(lambda: session.session is not None, 1), self.events)
        self.assertTrue(wait(lambda: len(self.voice.said) == 3, 15), (self.voice.said, self.events))
        self.assertTrue(self.voice.said[0].startswith("It's "))
        self.assertEqual(self.voice.said[1:], ["Pasta or soup?", "Soup it is."])
        self.assertEqual(
            [asked[:2] for asked in self.planner.asked],
            [("And what should I cook tonight?", "follow_up"), ("Soup.", "follow_up")],
        )
        # The replies were played on the laptop's speaker, and the screen followed the turns.
        self.assertTrue(wait(lambda: len(self.speaker.heard) >= 15, 5), len(self.speaker.heard))
        screen = self.screen
        self.assertTrue(wait(lambda: screen.states()[-1] == "listening" or screen.states()[-1] == "idle", 5))
        states = screen.states()
        for state in ("listening", "thinking", "speaking"):
            self.assertIn(state, states)
        self.assertTrue(screen.has(heard="What time is it?", final=True), screen.updates)
        self.assertTrue(screen.has(reply="Pasta or soup?"), screen.updates)
        self.assertTrue(screen.has(heard="Soup.", final=True))
        self.assertEqual(client.dropped, 0)
        self.assertEqual([entry["route"] for entry in self.assistant.history], ["planner"] * 3)
        self.assertEqual(self.logged("computer.connected")[0]["echo"], "nlms")

    def test_a_wrong_secret_or_desktop_is_refused(self):
        bad = dict(self.link, secret="00" * 32)
        with self.assertRaisesRegex(wire.LinkError, "refused the link: wrong link file"):
            wire.connect(bad, "127.0.0.1")
        self.assertTrue(wait(lambda: self.logged("computer.refused")))
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        stranger = wire.read_link(wire.prepare(other.name, ["127.0.0.1"], self.link["port"]))
        with self.assertRaisesRegex(wire.LinkError, "certificate differs"):
            wire.connect(dict(self.link, certificate=stranger["certificate"]), "127.0.0.1")
        with self.assertRaisesRegex(wire.LinkError, "cannot reach"):
            wire.connect(dict(self.link, port=1), "127.0.0.1", timeout=1)

    def test_other_devices_do_not_hold_it_up_unless_asked(self):
        front, client = self.client()
        self.assertTrue(client.connected.wait(5))
        session = self.session()
        self.assertIsNone(self.link_server.watch)
        self.assistant.emit("turn.started", turn_id="other-turn")
        front.press("button")
        self.assertTrue(wait(lambda: session.session is not None, 3))

    def test_a_trigger_at_once_after_connecting_is_carried_out(self):
        """A key pressed right after the link came up once dropped the link
        (a false end of stream from a TLS read overlapping a write) and the trigger with it."""
        for attempt in range(8):
            with self.subTest(attempt=attempt):
                front, client = self.client(microphone=WavMicrophone(silence(5.0), speed=1))
                self.assertTrue(client.connected.wait(5), self.lines)
                front.press("button")
                self.assertTrue(wait(lambda: self.screen.has(state="listening"), 3), self.screen.updates)
                self.assertTrue(wait(lambda: not client.pending, 3), "the desktop confirmed the trigger")
                self.assertEqual([line for line in self.lines if "lost" in line], [])
                client.close()
                front.close()
                self.assertTrue(wait(lambda: self.link_server.current is None, 3))
        self.assertEqual(self.logged("computer.disconnected")[:0], [])
        self.assertTrue(all("EOFError" in d["error"] for d in self.logged("computer.disconnected")))

    def test_every_frame_after_the_trigger_reaches_the_turn(self):
        """The trigger travels in order with the microphone audio, and the desktop starts the turn
        before it feeds the frames that followed: no speech after the trigger is lost, so
        no pre-roll is needed (one would hand the wake word's tail to the recogniser)."""
        front, client = self.client()
        self.assertTrue(client.connected.wait(5))
        session = self.session()
        for _ in range(5):
            client._audio(silence(0.02))  # before the trigger: nothing listens yet
            time.sleep(0.02)
        client._trigger("wake_word")
        for _ in range(25):
            client._audio(tone(0.02))
            time.sleep(0.02)  # as a microphone delivers them
        self.assertTrue(wait(lambda: session.session is not None, 3))
        owner = session.session
        self.assertTrue(wait(lambda: self.asr.turns[owner].count == 25 * 320, 3), self.asr.turns[owner].count)
        self.assertEqual(client.dropped, 0)

    def test_a_trigger_pressed_before_the_link_is_up_is_carried_out(self):
        front, client = self.client(microphone=WavMicrophone(silence(5.0), speed=1), start=False)
        front.start()
        front.press("button")  # at start-up, before connecting
        client.start()
        self.assertTrue(client.connected.wait(5))
        self.assertTrue(wait(lambda: self.screen.has(state="listening"), 3), self.screen.updates)
        self.assertTrue(wait(lambda: not client.pending, 3))

    def test_an_unconfirmed_trigger_is_sent_again_after_a_reconnect(self):
        front, client = self.client(microphone=WavMicrophone(silence(8.0), speed=1))
        self.assertTrue(client.connected.wait(5))
        first = self.session()
        # A trigger the link lost: pending, never confirmed, then the link drops.
        client.pending[99] = (time.monotonic(), {"t": "trigger", "trigger": "button", "id": 99})
        client.wire.close()
        self.assertTrue(
            wait(lambda: self.link_server.current is not None and self.link_server.current[3] is not first, 5)
        )
        session = self.link_server.current[3]
        self.assertTrue(wait(lambda: session.session is not None, 3), "the trigger was carried out")
        self.assertTrue(wait(lambda: not client.pending, 3))

    def test_a_dropped_link_reconnects(self):
        front, client = self.client()
        self.assertTrue(client.connected.wait(5))
        first = self.session()
        client.wire.close()
        self.assertTrue(wait(lambda: self.screen.has(state="offline"), 3))
        self.assertTrue(wait(lambda: client.connected.is_set() and self.link_server.current is not None, 5))
        self.assertTrue(wait(lambda: self.link_server.current[3] is not first, 5))


class OthersFirstTests(LinkCase):
    """The Assistant's other devices win over the laptop (others_first=True)."""

    others_first = True

    def test_busy_while_another_device_talks(self):
        front, client = self.client()
        self.assertTrue(client.connected.wait(5))
        session = self.session()
        self.assertTrue(wait(lambda: self.logged("computer.connected")))  # its first screen is sent
        watch = self.link_server.watch
        watch.observe({"event": "turn.started", "turn_id": "other-turn"})
        front.press("button")
        self.assertTrue(wait(lambda: self.screen.has(state="busy", note=server.BUSY), 3), self.screen.updates)
        self.assertIsNone(session.session, "no turn started")
        watch.observe({"event": "turn.ended", "turn_id": "other-turn"})
        front.press("button")
        self.assertTrue(wait(lambda: session.session is not None, 3))

    def test_the_other_device_takes_over(self):
        front, client = self.client()
        self.assertTrue(client.connected.wait(5))
        session = self.session()
        front.press("button")
        self.assertTrue(wait(lambda: session.session is not None, 3))
        mine = session.session
        self.assertFalse(self.link_server.watch.busy(), "its own turn does not make it busy")
        # The other device's turn starts on the same Assistant: this one stops cleanly.
        self.link_server.watch.observe({"event": "turn.started", "turn_id": "other-turn"})
        self.assertTrue(
            wait(lambda: self.screen.has(state="busy", note=server.TAKEN), 3), self.screen.updates
        )
        self.assertIsNone(session.session)
        self.assertEqual(self.logged("computer.preempted")[0]["session"], mine)


class ClientTests(unittest.TestCase):
    def test_a_silent_microphone_is_reported_once(self):
        front = DeviceFrontEnd(log=lambda line: None)
        shown = []
        front.show = shown.append
        lines = []
        client = Client(front, {"hosts": ["127.0.0.1"], "port": 1}, log=lines.append)
        for _ in range(Client.SILENT_FRAMES + 10):
            client._audio(silence(0.02))
        self.assertEqual(len(lines), 1)
        self.assertIn("Privacy & Security > Microphone", lines[0])
        self.assertEqual(len(shown), 1)

    def test_a_trigger_keeps_its_place_among_the_microphone_frames(self):
        front = DeviceFrontEnd(log=lambda line: None)
        client = Client(front, {"hosts": ["127.0.0.1"], "port": 1}, log=lambda line: None, max_backlog_s=0.1)
        client.wire = object()  # connected (nothing is sent: the queue is read directly)
        for index in range(3):
            client._audio(tone(0.02))
        client._trigger("wake_word")
        for index in range(6):
            client._audio(tone(0.02))
        items = list(client.mic)
        self.assertEqual(len([i for i in items if not isinstance(i, dict)]), 5, "the newest 0.1 s kept")
        self.assertEqual(
            [i for i in items if isinstance(i, dict)], [{"t": "trigger", "trigger": "wake_word", "id": 1}]
        )
        self.assertEqual(client.dropped, 4)

    def test_a_trigger_without_a_link_waits_then_is_refused_on_the_screen(self):
        front = DeviceFrontEnd(log=lambda line: None)
        shown = []
        front.show = shown.append
        client = Client(front, {"hosts": ["127.0.0.1"], "port": 1}, log=lambda line: None)
        client._trigger("button")
        self.assertIn(1, client.pending)
        self.assertEqual(shown[-1]["state"], "offline")
        client._expire_pending()
        self.assertIn(1, client.pending, "still fresh: it goes out when the link comes up")
        client.pending[1] = (time.monotonic() - 10, client.pending[1][1])
        client._expire_pending()
        self.assertEqual(client.pending, {})
        self.assertIn("did not reach the desktop", shown[-1]["note"])


class WireTests(unittest.TestCase):
    def test_reading_and_writing_from_two_threads_keeps_the_link(self):
        """Both sides read on one thread and write on others at once, from the first moment
        after the handshake, the desktop with a read timeout as the listener has. Before the
        fix about four rounds in ten ended in a false end of stream on both sides."""
        import secrets
        import socket
        import ssl

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        link = wire.read_link(wire.prepare(folder.name, ["127.0.0.1"], 0))
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(Path(folder.name) / "server-cert.pem", Path(folder.name) / "server-key.pem")
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(5)
        self.addCleanup(listener.close)
        link["port"] = listener.getsockname()[1]
        failures, pcm, count = [], np.zeros(320, dtype=np.int16), 200

        def desktop_side():
            for _ in range(rounds):
                raw, _ = listener.accept()
                try:
                    w = wire.Wire(context.wrap_socket(raw, server_side=True), timeout=8)
                    nonce = secrets.token_hex(32)
                    w.send_json({"t": "challenge", "nonce": nonce})
                    w.receive()
                    w.send_json({"t": "welcome"})
                    w.timeout = 20

                    def write():
                        try:
                            for _ in range(count):
                                w.send_json({"t": "show", "update": {"state": "thinking"}})
                                w.send_play(1, pcm)
                        except OSError as error:
                            failures.append(("desktop write", repr(error)))

                    threading.Thread(target=write, daemon=True).start()
                    for _ in range(count):
                        w.receive()
                except Exception as error:
                    failures.append(("desktop read", repr(error)))
                finally:
                    raw.close()

        rounds = 15
        threading.Thread(target=desktop_side, daemon=True).start()
        for _ in range(rounds):
            w, _ = wire.connect(link, "127.0.0.1")
            writer = threading.Thread(target=lambda: [w.send_mic(pcm) for _ in range(count)])
            writer.start()
            try:
                for _ in range(2 * count):
                    w.receive()
            except Exception as error:
                failures.append(("laptop read", repr(error)))
            writer.join()
            w.close()
        self.assertEqual(failures, [])

    def test_two_threads_sending_into_a_full_buffer_keep_every_frame_whole(self):
        """A laptop's microphone and ping threads while the network stalls: a frame waiting
        for room was cut by the other thread's, and the link dropped."""
        import socket
        import ssl

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        wire.prepare(folder.name, ["127.0.0.1"], 0)
        a, b = socket.socketpair()
        a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server.load_cert_chain(Path(folder.name) / "server-cert.pem", Path(folder.name) / "server-key.pem")
        client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        client.check_hostname, client.verify_mode = False, ssl.CERT_NONE
        secure = {}
        accepting = threading.Thread(target=lambda: secure.update(b=server.wrap_socket(b, server_side=True)))
        accepting.start()
        left = wire.Wire(client.wrap_socket(a))
        accepting.join()
        right = wire.Wire(secure["b"], timeout=3)
        self.addCleanup(left.close)
        self.addCleanup(right.close)
        pcm, count, failures = np.full(320, 7, dtype=np.int16), 300, []

        def send(call, value):
            try:
                for _ in range(count):
                    call(value)
            except OSError as error:
                failures.append(repr(error))

        for call, value in ((left.send_mic, pcm), (left.send_json, {"t": "ping"})):
            threading.Thread(target=send, args=(call, value), daemon=True).start()
        heard = {wire.MIC: 0, wire.JSON: 0}
        for n in range(2 * count):
            kind, value = right.receive()
            self.assertTrue(np.array_equal(value, pcm) if kind == wire.MIC else value == {"t": "ping"})
            heard[kind] += 1
            if n % 20 == 0:
                time.sleep(0.002)  # slower than the senders: the buffer stays full
        self.assertEqual((heard, failures), ({wire.MIC: count, wire.JSON: count}, []))

    def test_a_read_times_out(self):
        import socket

        a, b = socket.socketpair()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        quiet = wire.Wire(a, timeout=0.2)
        with self.assertRaises(TimeoutError):
            quiet.receive()

    def test_frames_round_trip(self):
        import socket

        a, b = socket.socketpair()
        left, right = wire.Wire(a), wire.Wire(b)
        self.addCleanup(left.close)
        self.addCleanup(right.close)
        pcm = np.arange(-160, 160, dtype=np.int16)
        left.send_json({"t": "ping"})
        left.send_mic(pcm)
        left.send_play(7, pcm)
        self.assertEqual(right.receive(), (wire.JSON, {"t": "ping"}))
        kind, value = right.receive()
        self.assertEqual(kind, wire.MIC)
        self.assertTrue(np.array_equal(value, pcm))
        kind, (play_id, value) = right.receive()
        self.assertEqual((kind, play_id), (wire.PLAY, 7))
        self.assertTrue(np.array_equal(value, pcm))


# What `serve --assistant` runs in the test below: stand-ins for the assistant and, in the
# laptop's session, for the end-of-speech models.
STAND_IN = """
from assistant_server import Assistant
from assistant_server.endpoint import models
from assistant_server.examples.computer.link import server
from assistant_server.testing import Commands, Endpoint, Planner, Recogniser, Rules, Voice

def build():
    models.shared = server.shared = lambda config=None: None
    session = server.computer_session
    server.computer_session = lambda *a, **kw: session(*a, endpoint=(Endpoint, Rules), **kw)
    asr = Recogniser(["And what should I cook tonight?"])
    planner = Planner({"And what should I cook tonight?": ("Pasta.", False)})
    return Assistant(planner=planner, rules=[Commands()], tts=Voice(), asr=asr)
"""


class CommandTests(unittest.TestCase):
    """python -m assistant_server.examples.computer.link prepare / serve / connect"""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_command(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = command.main([str(arg) for arg in args])
        return code, out.getvalue(), err.getvalue()

    def test_prepare_writes_the_link_file_into_the_data_folder(self):
        with mock.patch.dict(os.environ, ASSISTANT_SERVER_DATA=str(self.folder)):
            code, out, _ = self.run_command("prepare", "192.0.2.10", "192.0.2.11", "--port", 9000)
        path = self.folder / "computer-link" / wire.LINK_FILE
        self.assertEqual((code, str(path) in out), (0, True))
        link = wire.read_link(path)
        self.assertEqual((link["hosts"], link["port"]), (["192.0.2.10", "192.0.2.11"], 9000))
        self.assertNotIn(link["secret"], out)

    def test_serve_without_a_link_file_says_so_before_anything_loads(self):
        code, _, err = self.run_command(
            "serve", "--folder", self.folder, "--assistant", "no_such_module:build"
        )
        self.assertEqual(code, 1)
        self.assertIn("make it first", err)

    def test_the_laptop_side_loads_none_of_the_assistants_packages(self):
        code = (
            "import sys\n"
            "from assistant_server.examples.computer.link import __main__\n"
            "print(*{'scipy', 'torch', 'jsonschema', 'onnxruntime', 'transformers'} & set(sys.modules))"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(done.stdout.strip(), "")

    def test_the_two_commands_talk_to_each_other(self):
        """`serve` in a process of its own with stand-ins, `connect` here with a front end
        without audio devices: a request, its reply played on the laptop, and Ctrl-C."""
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        self.run_command("prepare", "127.0.0.1", "--port", port, "--folder", self.folder)
        (self.folder / "stand_in.py").write_text(STAND_IN)
        paths = [str(self.folder), str(Path(assistant_server.__file__).parents[1])]
        env = os.environ | {"PYTHONPATH": os.pathsep.join(paths), "ASSISTANT_SERVER_DATA": str(self.folder)}
        module = "assistant_server.examples.computer.link"
        serving = subprocess.Popen(
            [sys.executable, "-m", module, "serve", "--folder", self.folder, "--assistant", "stand_in:build"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(serving.kill)
        self.assertIn(f"computer.listening host=127.0.0.1 port={port}", serving.stdout.readline())
        self.assertIn("ready", serving.stdout.readline())

        screen, speaker = FakeScreen(), NullSpeaker(speed=1)
        audio = np.concatenate([silence(1.0), tone(0.6), silence(4.0)])
        front = DeviceFrontEnd(WavMicrophone(audio, speed=1), speaker, screen=screen, log=lambda line: None)

        def talk(front, log):
            front.press("button")
            self.assertTrue(wait(lambda: screen.has(reply="Pasta."), 10), screen.updates)
            self.assertTrue(wait(lambda: len(speaker.heard), 5))

        with (
            mock.patch.object(run, "build_front_end", return_value=front),
            mock.patch.object(run, "open_screen"),
            mock.patch.object(run, "wait_for_quit", talk),
        ):
            code, _, err = self.run_command("connect", "--link", self.folder / wire.LINK_FILE)
        self.assertEqual((code, err), (0, ""))
        serving.send_signal(signal.SIGINT)
        out, err = serving.communicate(timeout=10)
        self.assertEqual((serving.returncode, err), (0, ""), out)


if __name__ == "__main__":
    unittest.main()
