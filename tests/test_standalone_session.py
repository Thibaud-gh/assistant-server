"""A DeviceSession with nothing injected: the package's own end of speech, for any device.

The session builds its own DesktopEndpoint: without a device score the learned end of
speech (endpoint.free.LEARNED) on a fresh streaming end-of-turn stream per capture, with
one the fused rule. Whole turns run from a FileDevice (synthetic audio) through the real
endpoint code, with stand-ins for the CPU models (loud audio is speech) so no model file
is needed, and a scripted recogniser. Also: what a device without echo cancellation
loses (barge-in by voice) and keeps (the window after a reply).
"""

import time
import unittest
from unittest.mock import patch

import numpy as np


from assistant_server.devices import FileDevice, LocalDevice, ScriptedRecogniser
from assistant_server.endpoint import DesktopEndpoint
from assistant_server.endpoint.device import ScoreStream
from assistant_server.session import Capabilities, DeviceSession
from assistant_server.testing import (
    speech,
    wait,
    Endpoint,
    Recogniser,
    Rules,
    ScriptedAssistant as Assistant,
    Speaker,
)

RATE = 16000


class Vad:
    def __init__(self):
        self.pending = np.empty(0, dtype=np.int16)
        self.samples = 0

    def feed(self, pcm):
        self.pending = np.concatenate([self.pending, np.asarray(pcm, dtype=np.int16).reshape(-1)])
        out = []
        while len(self.pending) >= 512:
            block, self.pending = self.pending[:512], self.pending[512:]
            self.samples += 512
            loud = float(np.sqrt(np.mean(block.astype(np.float64) ** 2))) > 1000
            out.append((self.samples, 0.95 if loud else 0.02))
        return out


class TurnStream:
    """A streaming end-of-turn stand-in: finished (0.9) in silence, 0.05 during speech."""

    step = 2560
    made = 0

    def __init__(self):
        TurnStream.made += 1
        self.samples = 0

    def push(self, pcm):
        pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
        loud = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) > 1000 if len(pcm) else False
        out = []
        for _ in range(len(pcm) // 320):
            self.samples += 320
            out.append((self.samples, 0.05 if loud else 0.9))
        return out


class TurnModels:
    def vad_stream(self):
        return Vad()

    def end(self, pcm):
        return 0.9, 1.0

    def speaker(self, pcm):
        return np.array([1.0, 0.0], dtype=np.float32), 1.0


class Models:
    """endpoint.models.EndpointModels with stand-ins."""

    def __init__(self):
        self.turn = TurnModels()

    def turn_stream(self):
        return TurnStream()


def request(seconds_before=0.5, speech_s=1.5, after_s=3.0, level=3000):
    quiet = np.zeros(int(seconds_before * RATE), dtype=np.int16)
    voice = (np.sign(np.sin(np.arange(int(speech_s * RATE)) / 3.0)) * level).astype(np.int16)
    return np.concatenate([quiet, voice, np.zeros(int(after_s * RATE), dtype=np.int16)])


class StandaloneTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("assistant_server.endpoint.models.shared", lambda config=None: Models())
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_file(self, audio, capabilities=None, hypotheses=None):
        self.logged = []
        device = FileDevice(audio, start_sample=0, log=self.logged.append)
        if capabilities is not None:
            device.capabilities = capabilities
        assistant = Assistant(listen_ms=0)
        asr = ScriptedRecogniser(
            hypotheses or [[{"model": "qwen", "text": "what time is it", "audio_samples": 16000}]]
        )
        session = DeviceSession(
            device, lambda event, **f: self.logged.append(event), assistant=assistant, asr=asr
        )
        device.attach(session)
        self.addCleanup(device.close)
        self.addCleanup(session.close_turns)
        device.play(speed=0)
        device.idle()
        return session, device, assistant, asr

    def test_without_a_device_score_the_learned_end_decides(self):
        made = TurnStream.made
        audio = request()
        session, device, assistant, asr = self.run_file(audio)
        turn = assistant.turns[0]
        self.assertTrue(wait(turn.finished.is_set), self.logged)
        endpoint = session.turn_endpoint or None
        self.assertEqual(TurnStream.made - made, 1, "one fresh streaming stream for the capture")
        # Where the session ended the request: after the speech (2.0 s), within the cap.
        boundary = asr.turns[turn.owner].snapshots[0][1]
        self.assertGreaterEqual(boundary, int(2.0 * RATE))
        self.assertLessEqual(boundary, int(4.1 * RATE))
        self.assertEqual(device.results[0]["heard"], "what time is it")
        self.assertGreater(len(device.played), 0, "the reply was collected")
        del endpoint

    def test_the_package_endpoint_is_built_with_the_learned_end_or_the_device_score(self):
        session = DeviceSession(LocalDevice(log=lambda line: None))
        Endpoint_, _ = session.endpoint_classes()
        self.assertIs(Endpoint_, DesktopEndpoint)
        options = session.endpoint_options(DesktopEndpoint)
        self.assertEqual(options["device_weight"], 0.0)
        self.assertIsInstance(options["turn_stream"], TurnStream)
        scored = DeviceSession(
            LocalDevice(log=lambda line: None), capabilities=Capabilities(device_score_weight=1.0)
        )
        options = scored.endpoint_options(DesktopEndpoint)
        self.assertEqual(options["device_weight"], 1.0)
        self.assertIsInstance(options["detector"], ScoreStream)
        self.assertNotIn("turn_stream", options)
        # An injected endpoint is built as its adapter wants.
        injected = DeviceSession(LocalDevice(log=lambda line: None), endpoint=(Endpoint, Rules))
        self.assertEqual(injected.endpoint_options(Endpoint), {})

    def test_a_device_score_reaches_the_endpoint_on_its_clock_only_with_a_weight(self):
        Endpoint.made = []
        for weight, expected in ((0.0, 0), (1.0, 1)):
            device = LocalDevice(log=lambda line: None)
            caps = Capabilities(
                interim_speech=True,
                early_commit=True,
                session_endpointing=True,
                continuous_capture=True,
                device_score_weight=weight,
            )
            session = DeviceSession(
                device, capabilities=caps, endpoint=(Endpoint, Rules), asr=Recogniser([""])
            )
            device.attach(session)
            self.addCleanup(device.close)
            self.addCleanup(session.close_turns)
            session.feed(np.zeros(3200, dtype=np.int16))  # before the turn
            session.begin()
            session.feed(np.zeros(1600, dtype=np.int16))
            session.device_score(3200 + 960, 0.95)
            scores = [s for s in Endpoint.made[-1].signals if isinstance(s, tuple)]
            self.assertEqual(len(scores), expected)
            if expected:
                self.assertEqual(scores[0][1:], (960, 0.95), "on the capture's own clock")


class EchoCancellationTests(unittest.TestCase):
    """A device that cancels its own echo listens over its replies; one that does not
    hears nothing while the reply may be audible, and gets no barge-in by voice."""

    def make(self, echo_cancellation, listen_ms=0, reply_frames=100):
        Endpoint.made = []
        self.problems, self.logged = [], []
        self.device = LocalDevice(output=Speaker(), log=self.problems.append)
        self.assistant = Assistant(listen_ms)
        caps = Capabilities(
            interim_speech=True,
            early_commit=True,
            session_endpointing=True,
            continuous_capture=True,
            echo_cancellation=echo_cancellation,
        )
        self.session = DeviceSession(
            self.device,
            lambda event, **fields: self.logged.append((event, fields)),
            assistant=self.assistant,
            asr=Recogniser(["Tell me a story.", "Stop."]),
            endpoint=(Endpoint, Rules),
            capabilities=caps,
        )
        self.reply_frames = reply_frames
        original = self.session.stream_speech

        def longer(chunks, owner, cancel, **kw):
            return original(iter([speech(reply_frames, 50)]), owner, cancel, **kw)

        self.session.stream_speech = longer
        self.device.attach(self.session)
        self.addCleanup(self.device.close)
        self.addCleanup(self.session.close_turns)

    def say(self, frames, level=3000):
        self.device.microphone(speech(frames, level))
        self.device.idle()

    def start_and_wait_for_the_reply(self):
        self.device.press()
        self.device.idle()
        self.say(30)
        self.say(12, 0)
        self.assertTrue(wait(lambda: self.session.speaking is not None), self.problems)
        return self.assistant.turns[0]

    def test_speech_over_the_reply_reaches_the_detector_with_echo_cancellation(self):
        self.make(True)
        self.start_and_wait_for_the_reply()
        monitor = Endpoint.made[-1]
        before = monitor.voiced
        self.say(20)
        self.assertEqual(monitor.voiced - before, 20)
        self.assertTrue(self.session.barge_in_allowed())

    def test_speech_over_the_reply_is_not_heard_without_echo_cancellation(self):
        self.make(False)
        self.start_and_wait_for_the_reply()
        monitor = Endpoint.made[-1]
        before = monitor.voiced
        self.say(20)
        self.assertEqual(monitor.voiced - before, 0, "the microphone is silence while the reply plays")
        self.assertFalse(self.session.barge_in_allowed())
        self.assertFalse(self.session.can_pause_playback)

    def resume_over_the_reply(self):
        turn = self.start_and_wait_for_the_reply()
        with self.session.packet_lock:
            self.session.desktop_decision(
                turn.owner,
                "resume",
                {"start_samples": 0, "reason": "verified", "speaker_similarity": 0.9, "confirmation_ms": 1.0},
            )
        self.device.idle()
        return turn

    def test_a_resume_heard_over_the_reply_barges_in_only_with_echo_cancellation(self):
        self.make(True)
        turn = self.resume_over_the_reply()
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.problems)
        self.assertIn("cancel:speech_barge_in", turn.calls)
        self.assertEqual(self.assistant.sources, ["button", "bargein"])

    def test_without_echo_cancellation_no_resume_barges_in_and_the_reply_goes_on(self):
        self.make(False)
        turn = self.resume_over_the_reply()
        time.sleep(0.1)
        self.assertEqual(len(self.assistant.turns), 1)
        self.assertNotIn("cancel:speech_barge_in", turn.calls)
        self.assertIn(("endpoint.resume_observed"), [e for e, _ in self.logged])
        # Only a new trigger interrupts her.
        self.device.press()
        self.device.idle()
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2))
        self.assertIn("cancel:new_wake", turn.calls)
        self.assertFalse(self.session.reply_audible(), "the request after the wake word is heard at once")

    def test_without_echo_cancellation_the_window_opens_after_the_reply_s_tail(self):
        self.make(False, listen_ms=3000, reply_frames=10)
        self.session.output_latency_s = 0.3
        turn = self.start_and_wait_for_the_reply()
        self.assertTrue(wait(turn.finished.is_set))
        self.assertTrue(wait(lambda: self.session.interactive_waiting))
        # The tail of her own voice opens nothing...
        if self.session.reply_audible():
            window = Endpoint.made[-1]
            before = window.voiced
            self.say(3)
            self.assertEqual(window.voiced, before)
        # ...speech once it has passed does.
        self.assertTrue(wait(lambda: not self.session.reply_audible()))
        self.say(20)
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.problems)
        self.assertEqual(self.assistant.sources, ["button", "followup"])

    def test_the_window_after_a_reply_closes_by_itself(self):
        # A device that never says the window is over (no monitor_ended).
        self.make(False, listen_ms=300, reply_frames=5)
        self.session.output_latency_s = 0.05
        later = self.device._later
        self.device._later = lambda seconds, call, *args: (
            None if call == self.session.monitor_ended else later(seconds, call, *args)
        )
        turn = self.start_and_wait_for_the_reply()
        self.assertTrue(wait(turn.finished.is_set))
        self.assertTrue(wait(lambda: self.session.interactive_waiting))
        self.assertTrue(wait(lambda: not self.session.interactive_waiting, 2))
        self.assertIsNone(self.session.monitor_owner)
        self.assertIn("interaction.window_closed", [e for e, _ in self.logged])
        self.say(20)
        time.sleep(0.1)
        self.assertEqual(len(self.assistant.turns), 1, "speech after the window opens nothing")


class ReviewFixTests(unittest.TestCase):
    """Bugs found reviewing the extracted engine."""

    def test_a_reply_the_device_cannot_resume_after_a_pause_is_stopped(self):
        device = LocalDevice(log=lambda line: None)  # resume_reply returns False
        session = DeviceSession(device, capabilities=Capabilities())
        device.attach(session)
        self.addCleanup(device.close)
        cancelled = []
        turn = type("Turn", (), {"owner": "old", "cancel": lambda self, why: cancelled.append(why)})()
        session.asr_owner = session.session = "new"
        session.brain_turn = turn
        barge = type(
            "Barge", (), {"owner": "old", "next": "new", "next_turn": None, "turn": turn, "source": "button"}
        )()
        session._barge_resume(barge, 0, "judge")
        device.idle()
        self.assertEqual(cancelled, ["speech_barge_in"])

    def test_a_question_s_answer_is_a_follow_up_for_the_assistant(self):
        from assistant_server.session import Trigger

        self.assertEqual(Trigger.FOLLOW_UP.value, "followup")

    def test_a_carried_device_end_reaches_the_package_endpoint_as_its_score(self):
        seen = []
        endpoint = type("E", (), {"device_score": lambda self, sample, p: seen.append((sample, p))})()
        DeviceSession(LocalDevice(log=lambda line: None)).carried_end(endpoint, 960)
        self.assertEqual(seen, [(960, 1.0)])


if __name__ == "__main__":
    unittest.main()
