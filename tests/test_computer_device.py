"""The computer device example (assistant_server.examples.computer) with fake audio devices
and synthetic audio: the resampler, the playback buffer, the front end (microphone, echo
canceller, wake word, speaker), the screen's web page, and whole turns of the example's
DeviceSession (computer_session) with the scripted stand-ins of assistant_server.testing."""

import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

import numpy as np


from assistant_server.examples.computer import audio, echo_cancel, wakeword
from assistant_server.examples.computer.audio import NullSpeaker, PlaybackBuffer, Resampler
from assistant_server.examples.computer.device import ScreenView, computer_session
from assistant_server.examples.computer.frontend import DeviceFrontEnd, make_canceller
from assistant_server.examples.computer.screen import Screen
from assistant_server.testing import (
    speech,
    wait,
    Endpoint,
    Recogniser,
    Rules,
    ScriptedAssistant as Assistant,
)

RATE = 16000
EXAMPLE = Path(audio.__file__).parent


def tone(seconds, hz=440.0, rate=RATE, level=4000):
    t = np.arange(int(seconds * rate)) / rate
    return np.round(level * np.sin(2 * np.pi * hz * t)).astype(np.int16)


def dominant_hz(pcm, rate):
    spectrum = np.abs(np.fft.rfft(pcm.astype(np.float64) * np.hanning(len(pcm))))
    return np.fft.rfftfreq(len(pcm), 1 / rate)[int(np.argmax(spectrum))]


def rms(pcm):
    return float(np.sqrt(np.mean(np.asarray(pcm, dtype=np.float64) ** 2)))


class ResamplerTests(unittest.TestCase):
    def check(self, rate_in, rate_out, hz=500.0, chunk=441):
        source = tone(2.0, hz, rate_in)
        resampler = Resampler(rate_in, rate_out)
        out = np.concatenate([resampler.process(source[i : i + chunk]) for i in range(0, len(source), chunk)])
        self.assertLessEqual(abs(len(out) - len(source) * rate_out / rate_in), 4)
        middle = out[len(out) // 4 : 3 * len(out) // 4]
        self.assertLessEqual(abs(dominant_hz(middle, rate_out) - hz), 3)
        self.assertLess(abs(rms(middle) - rms(source)) / rms(source), 0.05)

    def test_down_and_up_at_common_rates(self):
        for rate_in, rate_out in ((48000, 16000), (44100, 16000), (16000, 48000), (16000, 44100)):
            with self.subTest(rate_in=rate_in, rate_out=rate_out):
                self.check(rate_in, rate_out)

    def test_what_the_lower_rate_cannot_hold_is_removed(self):
        high = tone(1.0, 12000.0, 48000)
        out = Resampler(48000, 16000).process(high)
        self.assertLess(rms(out[100:]), rms(high) * 0.05)

    def test_the_same_rate_passes(self):
        pcm = tone(0.1)
        self.assertTrue(np.array_equal(Resampler(RATE, RATE).process(pcm), pcm))

    def test_blocks_of_any_length_come_out_as_the_whole(self):
        # 48 kHz in blocks of 512 came out 0.2 % too long, with a jump at every block.
        for rate, block in ((48000, 512), (48000, 1024), (48000, 1), (44100, 512), (32000, 333)):
            pcm = (8000 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)).astype(np.int16)
            resampler = Resampler(rate, RATE)
            pieces = [resampler.process(pcm[i : i + block]) for i in range(0, len(pcm), block)]
            whole = Resampler(rate, RATE).process(pcm)
            joined = np.concatenate(pieces)
            self.assertEqual(len(joined), len(whole), (rate, block))
            self.assertLessEqual(int(np.abs(joined.astype(int) - whole).max()), 1, (rate, block))


class PlaybackBufferTests(unittest.TestCase):
    def setUp(self):
        self.drained = []
        self.buffer = PlaybackBuffer(drained=self.drained.append, prebuffer_s=0.06)

    def test_waits_for_the_prebuffer_then_reports_the_piece_drained(self):
        b = self.buffer
        b.push(1, np.full(320, 100, dtype=np.int16))
        self.assertFalse(b.pull(160).any(), "20 ms is less than the 60 ms prebuffer")
        for _ in range(3):
            b.push(1, np.full(320, 100, dtype=np.int16))
        self.assertTrue(b.pull(160).all())
        b.end(1)
        played = sum(int(np.count_nonzero(b.pull(160))) for _ in range(10))
        self.assertEqual(played, 4 * 320 - 160)
        self.assertEqual(self.drained, [1])

    def test_a_short_piece_plays_without_the_prebuffer(self):
        b = self.buffer
        b.push(2, np.full(160, 100, dtype=np.int16))
        b.end(2)
        self.assertTrue(b.pull(160).all())
        b.pull(160)
        self.assertEqual(self.drained, [2])

    def test_stop_drops_everything_and_late_frames_of_the_cut_piece(self):
        b = self.buffer
        for _ in range(5):
            b.push(3, np.full(320, 100, dtype=np.int16))
        b.pull(160)
        b.stop()
        self.assertEqual(self.drained, [])
        b.push(3, np.full(320, 100, dtype=np.int16))  # arrived after the stop
        self.assertFalse(b.pull(320).any())
        b.end(3)
        self.assertEqual(self.drained, [3], "the cut piece still ends, at once")

    def test_falling_behind_resyncs_to_a_short_buffer(self):
        b = self.buffer
        for _ in range(40):  # 0.8 s arriving at once
            b.push(4, np.full(320, 100, dtype=np.int16))
        self.assertLessEqual(b.buffered, int(0.5 * RATE))
        self.assertGreater(b.dropped, 0)


class FakeWakeWord:
    """Fires on the first loud frame after quiet."""

    name = "test word"

    def __init__(self):
        self.armed = True

    def feed(self, pcm):
        loud = rms(pcm) > 1000
        fired = loud and self.armed
        self.armed = not loud
        return fired


class FrontEndTests(unittest.TestCase):
    def make(self, **options):
        front = DeviceFrontEnd(log=lambda line: None, **options)
        self.addCleanup(front.close)
        self.order = []
        front.on_audio = lambda pcm: self.order.append(("audio", rms(pcm) > 1000, len(pcm)))
        front.on_trigger = lambda trigger: self.order.append(("trigger", trigger))
        return front.start()

    def test_microphone_audio_comes_out_at_16_khz_in_20_ms_frames(self):
        front = self.make()
        front.feed_microphone(tone(0.2, rate=48000), rate=48000)
        self.assertTrue(wait(lambda: len(self.order) == 10))
        self.assertEqual({entry[2] for entry in self.order}, {320})

    def test_the_wake_word_goes_out_before_the_frames_after_it(self):
        front = self.make(wake_word=FakeWakeWord())
        front.feed_microphone(np.zeros(320 * 3, dtype=np.int16))
        front.feed_microphone(tone(0.1))
        self.assertTrue(wait(lambda: len(self.order) == 9))
        names = [entry[0] for entry in self.order]
        self.assertEqual(names.index("trigger"), 3, names)
        self.assertEqual(self.order[3], ("trigger", "wake_word"))

    def test_the_speakers_sound_is_cancelled_from_the_microphone(self):
        canceller = make_canceller("nlms", log=lambda line: None)
        speaker = NullSpeaker(speed=0)  # pulls as fast as it can: the test feeds the echo itself
        front = DeviceFrontEnd(echo=canceller, log=lambda line: None)
        self.addCleanup(front.close)
        out = []
        front.on_audio = out.append
        rng = np.random.default_rng(3)
        reply = np.round(rng.standard_normal(6 * RATE) * 3000).astype(np.int16)
        # The speaker takes the reply in 20 ms pieces; the microphone hears it 50 ms later.
        front.start()
        delay = 800
        for i in range(0, len(reply), 320):
            front.play(1, reply[i : i + 320])
            played = front._pull(320)
            start = i - delay
            heard = reply[start : start + 320] * 0.5 if start >= 0 else np.zeros(320)
            front.feed_microphone(np.round(heard).astype(np.int16))
            wait(lambda: len(out) * 320 >= i + 320, 1)
            self.assertEqual(len(played), 320)
        mic = np.round(reply[:-delay] * 0.5)
        cleaned = np.concatenate(out)[delay + 3 * RATE :]
        self.assertLess(rms(cleaned), rms(mic[3 * RATE :]) / 4, "at least 12 dB of echo removed")
        self.assertIsNotNone(canceller.delay_ms)
        self.assertEqual(front.echo_status()["backend"], "nlms")
        self.assertFalse(front.echo_cancelling, "a weak canceller declares no echo cancellation")
        del speaker

    def test_without_a_strong_canceller_nothing_is_declared(self):
        for echo in (None, make_canceller("nlms", log=lambda line: None)):
            front = DeviceFrontEnd(echo=echo, log=lambda line: None)
            self.assertFalse(front.echo_cancelling)
            self.assertFalse(front.barge_in_ready)
            session = computer_session(front, Assistant(), asr=Recogniser([]), endpoint=(Endpoint, Rules))
            self.assertFalse(session.echo_cancelled)
            session.close()

    def test_only_the_canceller_that_is_heard_runs(self):
        class Strong(echo_cancel.NlmsBackend):
            name, barge_in = "webrtc", True

        with mock.patch.dict(echo_cancel.BACKENDS, {"webrtc": Strong}):
            canceller = make_canceller("webrtc", log=lambda line: None)
        self.assertTrue(canceller.backend.barge_in)
        self.assertIsNone(canceller.speech, "a second one for an output nobody reads")

    def test_the_echo_canceller_off_and_unknown(self):
        self.assertIsNone(make_canceller("off"))
        lines = []
        canceller = make_canceller("nlms", log=lines.append)
        self.assertEqual(canceller.backend_name, "nlms")
        self.assertTrue(any("weak" in line for line in lines))


class OptionalPartsTests(unittest.TestCase):
    def test_without_sounddevice_the_message_says_what_to_install(self):
        with mock.patch.dict(sys.modules, {"sounddevice": None}):
            with self.assertRaisesRegex(audio.AudioUnavailable, "pip install sounddevice"):
                audio.sounddevice()

    def test_without_openwakeword_the_key_still_works(self):
        lines = []
        with mock.patch.dict(sys.modules, {"openwakeword": None, "openwakeword.model": None}):
            self.assertIsNone(wakeword.load("hey_jarvis", log=lines.append))
        self.assertIn("pip install openwakeword", lines[0])
        self.assertIn("Enter", lines[0])
        self.assertIsNone(wakeword.load("none"))

    def test_key_presses(self):
        import io

        pressed, quit = [], threading.Event()
        keys = wakeword.KeyPresses(lambda: pressed.append(1), quit=quit.set, stream=io.StringIO("\n\nq\n"))
        keys.start()
        self.assertTrue(quit.wait(2))
        self.assertEqual(len(pressed), 2)

    def test_a_device_name_or_index(self):
        self.assertEqual(audio.as_device("3"), 3)
        self.assertEqual(audio.as_device("MacBook"), "MacBook")
        self.assertIsNone(audio.as_device(None))


class FakeSoundDevice:
    """Stands in for the sounddevice module: a 48 kHz stereo output and a 44.1 kHz input whose
    callbacks the test calls itself, as PortAudio's audio thread would."""

    class Stream:
        latency = 0.012

        def __init__(self, samplerate, channels, dtype, blocksize, device, latency, callback):
            self.samplerate, self.channels, self.blocksize, self.callback = (
                samplerate,
                channels,
                blocksize,
                callback,
            )
            self.started = self.closed = False
            FakeSoundDevice.streams.append(self)

        def start(self):
            self.started = True

        def stop(self):
            self.started = False

        def close(self):
            self.closed = True

    streams = []
    InputStream = OutputStream = Stream

    def query_devices(self, device=None, kind=None):
        if kind == "input":
            return {"name": "Built-in Microphone", "default_samplerate": 44100.0, "max_input_channels": 1}
        return {"name": "Built-in Output", "default_samplerate": 48000.0, "max_output_channels": 2}


class SoundDeviceTests(unittest.TestCase):
    def setUp(self):
        FakeSoundDevice.streams = []
        patcher = mock.patch.object(audio, "sounddevice", lambda: FakeSoundDevice())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_speaker_plays_16_khz_audio_at_its_own_rate_on_both_channels(self):
        speaker = audio.SoundDeviceSpeaker()
        source = tone(0.5)
        pulled = []

        def pull(count):
            start = sum(len(p) for p in pulled)
            chunk = source[start : start + count]
            chunk = np.concatenate([chunk, np.zeros(count - len(chunk), dtype=np.int16)])
            pulled.append(chunk)
            return chunk

        speaker.start(pull)
        stream = FakeSoundDevice.streams[0]
        self.assertEqual((stream.samplerate, stream.channels), (48000, 2))
        self.assertEqual(speaker.latency_s, 0.012)
        blocks = []
        for _ in range(40):  # 40 blocks of 10 ms at 48 kHz
            out = np.zeros((480, 2), dtype=np.int16)
            stream.callback(out, 480, None, None)
            blocks.append(out)
        played = np.concatenate(blocks)
        self.assertTrue(np.array_equal(played[:, 0], played[:, 1]))
        self.assertLessEqual(abs(dominant_hz(played[2000:16000, 0], 48000) - 440), 4)
        self.assertLess(abs(rms(played[2000:16000, 0]) - rms(source)) / rms(source), 0.05)
        speaker.stop()
        self.assertTrue(stream.closed)

    def test_the_microphone_is_opened_at_its_own_rate_and_resampled_by_the_front_end(self):
        microphone = audio.SoundDeviceMicrophone("Built-in")
        front = DeviceFrontEnd(microphone=microphone, log=lambda line: None)
        self.addCleanup(front.close)
        out = []
        front.on_audio = out.append
        front.start()
        stream = FakeSoundDevice.streams[0]
        self.assertEqual((stream.samplerate, stream.channels, stream.blocksize), (44100, 1, 882))
        source = tone(1.0, rate=44100)
        for i in range(0, len(source) - 882, 882):
            stream.callback(source[i : i + 882].reshape(-1, 1), 882, None, None)
            time.sleep(0.004)  # a burst of a second at once would be dropped as backlog
        self.assertTrue(wait(lambda: len(out) >= 48), len(out))
        self.assertEqual(front.dropped_mic, 0)
        heard = np.concatenate(out)
        self.assertLessEqual(abs(dominant_hz(heard[1600:], RATE) - 440), 4)


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.screen = Screen(port=0).start()
        self.addCleanup(self.screen.stop)

    def get(self, path, token=True):
        joiner = "&" if "?" in path else "?"
        url = f"http://127.0.0.1:{self.screen.port}{path}" + (
            f"{joiner}k={self.screen.token}" if token else ""
        )
        return urllib.request.urlopen(url, timeout=5)

    def post(self, path, body=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.screen.port}{path}?k={self.screen.token}",
            data=json.dumps(body or {}).encode(),
            method="POST",
        )
        return urllib.request.urlopen(request, timeout=5)

    def test_the_page_needs_its_token(self):
        page = self.get("/").read().decode()
        self.assertIn(json.dumps(self.screen.token), page)
        self.assertIn('sandbox="allow-scripts"', page)
        with self.assertRaises(urllib.error.HTTPError) as refused:
            self.get("/", token=False)
        self.assertEqual(refused.exception.code, 403)

    def test_updates_arrive_as_events(self):
        stream = self.get("/events")
        first = json.loads(stream.readline().decode()[len("data: ") :])
        self.assertEqual(first["state"], "idle")
        stream.readline()
        self.screen.push({"state": "listening", "heard": "what time"})
        update = json.loads(stream.readline().decode()[len("data: ") :])
        self.assertEqual(update, {"state": "listening", "heard": "what time"})
        self.screen.push({"page": {"status": "closed"}})
        self.assertIsNone(self.screen.snapshot["page"])
        with self.assertRaises(ValueError):
            self.screen.push({"state": "dancing"})

    def test_talk_and_taps_reach_the_device(self):
        pressed, taps = [], []
        self.screen.on_press = lambda: pressed.append(1)
        self.screen.on_tap = lambda *args: taps.append(args)
        self.assertEqual(self.post("/press").status, 204)
        self.post("/tap", {"name": "Counter", "data": '{"n": 2}'})
        self.post("/tap", {"name": "Counter", "state": None})
        self.assertEqual(pressed, [1])
        self.assertEqual(taps, [("Counter", '{"n": 2}', None, False), ("Counter", None, None, True)])


class Front:
    """A front end that plays at once."""

    echo_cancelling = False
    barge_in_ready = False
    has_screen = True

    def __init__(self):
        self.shown, self.played, self.stops = [], {}, 0

    def play(self, play_id, frame):
        self.played.setdefault(play_id, []).append(frame)

    def stop_play(self):
        self.stops += 1

    def show(self, update):
        self.shown.append(dict(update))

    def states(self):
        return [update["state"] for update in self.shown if "state" in update]


class ComputerSessionTests(unittest.TestCase):
    def make(self, texts, front=None, gate=None, listen_ms=3000):
        Endpoint.made = []
        self.front = front or Front()
        self.problems = []
        self.assistant = Assistant(listen_ms)
        self.session = computer_session(
            self.front,
            self.assistant,
            asr=Recogniser(texts),
            endpoint=(Endpoint, Rules),
            gate=gate,
            output_latency_s=0.05,
            log=lambda event, **fields: self.problems.append((event, fields)) if "error" in event else None,
        )
        self.engine = self.session.engine
        self.addCleanup(self.session.close)

    def say(self, frames, level=3000):
        self.front.on_audio(speech(frames, level))
        self.session.idle()

    def test_a_wake_word_turn_its_reply_played_and_a_follow_up(self):
        self.make(["What time is it?", "And tomorrow?"])
        front, s = self.front, self.engine
        front.on_trigger("wake_word")
        self.session.idle()
        self.assertEqual(self.assistant.sources, ["wakeword"])
        self.say(30)
        self.say(12, 0)
        first = self.assistant.turns[0]
        self.assertTrue(wait(first.finished.is_set), self.problems)
        self.session.idle()
        self.assertEqual(sum(len(frames) for frames in front.played.values()), 10, "the reply, 20 ms frames")
        # Played: the window after the reply is open, and the screen says it listens.
        self.assertTrue(wait(lambda: s.interactive_waiting), self.problems)
        self.assertTrue(wait(lambda: front.states()[-1] == "listening"), front.states())
        self.assertTrue(wait(lambda: not s.reply_audible()))
        self.say(20)
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.problems)
        self.assertEqual(self.assistant.sources, ["wakeword", "followup"])
        self.say(12, 0)
        self.assertTrue(wait(self.assistant.turns[1].finished.is_set), self.problems)
        states = front.states()
        for state in ("listening", "thinking", "speaking"):
            self.assertIn(state, states)
        self.assertLess(states.index("listening"), states.index("speaking"))
        self.assertEqual(self.problems, [])

    def test_the_window_closes_to_idle(self):
        self.make(["Thanks."], listen_ms=200)
        self.front.on_trigger("button")
        self.session.idle()
        self.say(20)
        self.say(12, 0)
        self.assertTrue(wait(self.assistant.turns[0].finished.is_set), self.problems)
        self.assertTrue(wait(lambda: self.front.states()[-1] == "idle", 3), self.front.states())

    def test_the_screen_gets_only_what_changed(self):
        front = Front()
        view = ScreenView(front)
        for _ in range(9):
            view.show({"state": "thinking"})
        view.show({"state": "thinking", "reply": "It's late."})
        view.show({"heard": "Hi", "final": False})
        view.show({"heard": "Hi", "final": True})
        view.show({"heard": "Hi", "final": True})
        page = {"status": "open", "name": "Counter", "page": "<html></html>", "data": {}}
        view.page(page)
        view.page(page)
        self.assertEqual(
            front.shown,
            [
                {"state": "thinking"},
                {"reply": "It's late."},
                {"heard": "Hi", "final": False},
                {"heard": "Hi", "final": True},
                {"page": page},
                {"page": page},
            ],
        )

    def test_the_screen_follows_the_assistant_s_events(self):
        front = Front()
        view = ScreenView(front, primary="qwen")
        view.event({"event": "turn.started", "turn_id": "t"})
        view.event({"event": "transcript.partial", "model": "nemotron", "text": "what"})
        view.event({"event": "transcript.final", "model": "qwen", "text": "What time is it?"})
        view.event({"event": "reply.started", "text": "It's late."})
        view.event({"event": "memory.changed", "changes": ["add:memories:dog", "add:preferences:tea"]})
        self.assertEqual(
            front.shown,
            [
                {"heard": "", "reply": "", "note": ""},
                {"heard": "What time is it?", "final": True},
                {"reply": "It's late."},
                {"note": "Saved to memories and preferences."},
            ],
        )

    def test_a_refused_turn_starts_nothing_and_says_why(self):
        self.make(["Hello."], gate=lambda trigger: "Another device is talking.")
        self.front.on_trigger("wake_word")
        self.session.idle()
        self.assertEqual(self.assistant.turns, [])
        self.assertIn({"state": "busy", "note": "Another device is talking."}, self.front.shown)

    def test_talking_over_a_reply_waits_for_a_settled_strong_canceller(self):
        front = Front()
        front.echo_cancelling = True
        self.make([], front=front)
        self.assertFalse(self.session.echo_cancelled, "a strong canceller, not settled yet")
        front.on_echo({"cancelling": True, "settled": True})
        self.assertTrue(self.session.echo_cancelled)
        self.assertTrue(self.engine.barge_in_allowed())
        front.on_echo({"cancelling": False, "settled": True})
        self.assertFalse(self.session.echo_cancelled, "a weak canceller never declares it")

    def test_the_assistants_screens_and_taps(self):
        self.make([])

        class Store:
            def __init__(self):
                self.taps = []

            def navigate(self, name, data):
                return None

            def tap(self, name, data, state=None, has_state=False):
                self.taps.append((name, data, state, has_state))

            def close(self):
                return {"status": "closed", "revision": 2}

        store = Store()
        self.assistant.custom_skills = store
        self.engine.skill_update({"status": "open", "name": "Counter", "page": "<html></html>", "data": {}})
        self.session.idle()
        self.assertEqual(self.front.shown[-1]["page"]["name"], "Counter")
        self.front.on_tap("Counter", '{"n": 1}', None, False)
        self.front.on_close_screen()
        self.session.idle()
        self.assertEqual(store.taps, [("Counter", '{"n": 1}', None, False)])
        self.assertEqual(self.front.shown[-1], {"page": {"status": "closed", "revision": 2}})


class RealFrontEndTurnTests(unittest.TestCase):
    """The session with the real front end: a paced speaker, the playback buffer, and the
    screen updates, through one whole turn."""

    def test_a_turn_through_the_real_front_end(self):
        Endpoint.made = []
        speaker = NullSpeaker(speed=4)
        front = DeviceFrontEnd(speaker=speaker, log=lambda line: None)
        shown = []
        front.show = shown.append
        assistant = Assistant(300)
        session = computer_session(
            front, assistant, asr=Recogniser(["Hi."]), endpoint=(Endpoint, Rules), output_latency_s=0.05
        )
        front.start()
        self.addCleanup(front.close)
        self.addCleanup(session.close)
        front.press("button")
        self.assertTrue(wait(lambda: assistant.turns, 2))
        for level, frames in ((3000, 20), (0, 12)):
            front.feed_microphone(speech(frames, level))
        self.assertTrue(wait(assistant.turns[0].finished.is_set, 5))
        self.assertTrue(wait(lambda: len(speaker.heard) == 10, 5), len(speaker.heard))
        states = [update["state"] for update in shown if "state" in update]
        self.assertTrue(wait(lambda: [u for u in shown if u.get("state") == "idle"], 5), states)
        self.assertEqual(states[0], "listening")


class PublicExampleTests(unittest.TestCase):
    def test_the_front_end_imports_no_session_code(self):
        """The parts that run on a remote computer need numpy alone (and the optional audio,
        wake word and canceller packages), not the assistant."""
        for name in ("audio", "frontend", "screen", "wakeword", "echo_cancel"):
            source = (EXAMPLE / f"{name}.py").read_text()
            # The resampler is numpy alone.
            self.assertNotRegex(
                source, r"from \.\.\.(?!resample )|import assistant_server|from \.device", name
            )


if __name__ == "__main__":
    unittest.main()
