"""A DeviceSession with nothing injected: the package's own end of speech, for any device.

The session builds its own SpeechEndpoint: without a device score the learned end of
speech (endpoint.free.LEARNED_MODEL) on a fresh streaming end-of-turn stream per capture, with
one the fused rule. Whole turns run from a FileDevice (synthetic audio) through the real
endpoint code, with stand-ins for the CPU models (loud audio is speech) so no model file
is needed, and a scripted recogniser. Also: the window after a reply without echo
cancellation, and bugs found reviewing the engine.
"""

import time
import unittest
from unittest.mock import patch

import numpy as np


from assistant_server.devices import FileDevice, ScriptedRecogniser
from assistant_server.endpoint import SpeechEndpoint
from assistant_server.endpoint.device import ScoreStream
from assistant_server.session import DeviceSession, Trigger
from assistant_server.session.capture import Capture, Voice
from assistant_server.testing import Endpoint, Recogniser, Rules, ScriptedAssistant, speech, wait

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
    def run_file(self, audio, hypotheses=None, **options):
        self.logged = []
        assistant = ScriptedAssistant(listen_ms=0)
        asr = ScriptedRecogniser(
            hypotheses or [[{"model": "qwen", "text": "what time is it", "audio_samples": 16000}]]
        )
        device = FileDevice(
            audio,
            assistant,
            asr=asr,
            models=Models(),
            log=lambda event, **f: self.logged.append(event),
            **options,
        )
        self.addCleanup(device.close)
        device.play(speed=0)
        device.session.idle()
        return device, assistant, asr

    def test_without_a_device_score_the_learned_end_decides(self):
        made = TurnStream.made
        device, assistant, asr = self.run_file(request())
        turn = assistant.turns[0]
        self.assertTrue(wait(turn.finished.is_set), self.logged)
        self.assertEqual(TurnStream.made - made, 1, "one fresh streaming stream for the capture")
        # Where the session ended the request: after the speech (2.0 s), within the cap.
        boundary = asr.turns[turn.owner].snapshots[0][1]
        self.assertGreaterEqual(boundary, int(2.0 * RATE))
        self.assertLessEqual(boundary, int(4.1 * RATE))
        self.assertEqual(turn.heard, "what time is it")
        self.assertTrue(wait(lambda: len(device.played) > 0), "the reply was played")

    def test_the_package_endpoint_is_built_with_the_learned_end_or_the_device_score(self):
        def engine(**options):
            session = DeviceSession(ScriptedAssistant(), play=print, asr=Recogniser([]), **options)
            self.addCleanup(session.close)
            return session.engine

        plain = engine(models=Models())
        Endpoint_, _ = plain.endpoint_classes()
        self.assertIs(Endpoint_, SpeechEndpoint)
        options = plain.endpoint_options(SpeechEndpoint)
        self.assertEqual(options["device_weight"], 0.0)
        self.assertIsInstance(options["turn_stream"], TurnStream)
        options = engine(models=Models(), device_score_weight=1.0).endpoint_options(SpeechEndpoint)
        self.assertEqual(options["device_weight"], 1.0)
        self.assertIsInstance(options["detector"], ScoreStream)
        self.assertNotIn("turn_stream", options)
        # An injected endpoint is built as its adapter wants.
        self.assertEqual(engine(endpoint=(Endpoint, Rules)).endpoint_options(Endpoint), {})

    def test_the_data_folder_s_models_are_loaded_at_once(self):
        with patch("assistant_server.endpoint.models.shared", lambda config=None: Models()) as shared:
            session = DeviceSession(ScriptedAssistant(), play=print, asr=Recogniser([]))
            self.addCleanup(session.close)
            self.assertIsInstance(session.engine.models, Models)
        del shared

        def missing(config=None):
            raise FileNotFoundError("turn models")

        with patch("assistant_server.endpoint.models.shared", missing):
            with self.assertRaisesRegex(RuntimeError, "end-of-speech models.*endpoint="):
                DeviceSession(ScriptedAssistant(), play=print, asr=Recogniser([]))


class WindowTests(unittest.TestCase):
    """Without echo cancellation the window after a reply opens once the reply has played."""

    def test_the_reply_s_tail_opens_nothing_and_speech_after_it_does(self):
        assistant = ScriptedAssistant(listen_ms=3000, reply_frames=10)
        session = DeviceSession(
            assistant,
            play=lambda pcm: None,
            asr=Recogniser(["Tell me a story.", "Stop."]),
            endpoint=(Endpoint, Rules),
            output_latency_s=0.3,
        )
        self.addCleanup(session.close)
        engine = session.engine
        session.start_turn()
        session.feed(speech(30))
        session.feed(speech(12, 0))
        turn = assistant.turns[0] if wait(lambda: assistant.turns) else None
        self.assertTrue(wait(turn.finished.is_set))
        self.assertTrue(wait(lambda: engine.capture.window))
        if engine.playback.audible():
            window = Endpoint.made[-1]
            before = window.voiced
            session.feed(speech(3))
            session.idle()
            self.assertEqual(window.voiced, before)
        self.assertTrue(wait(lambda: not engine.playback.audible()))
        session.feed(speech(20))
        self.assertTrue(wait(lambda: len(assistant.turns) == 2))
        self.assertEqual(assistant.sources, ["button", "followup"])


class ReviewFixTests(unittest.TestCase):
    """Bugs found reviewing the extracted engine."""

    def session(self, **options):
        session = DeviceSession(
            ScriptedAssistant(), play=print, asr=Recogniser([]), endpoint=(Endpoint, Rules), **options
        )
        self.addCleanup(session.close)
        return session

    def test_a_reply_the_device_cannot_resume_after_a_pause_is_stopped(self):
        session = self.session()  # no resume=: nothing to resume
        engine = session.engine
        cancelled = []
        turn = type("Turn", (), {"owner": "old", "cancel": lambda self, why: cancelled.append(why)})()
        engine.asr_owner = engine.session = "new"
        engine.capture.brain = turn
        barge = type(
            "Barge",
            (),
            {
                "owner": "old",
                "next": "new",
                "next_turn": None,
                "turn": turn,
                "capture": Capture(voice=Voice()),
            },
        )()
        engine.pause._resume(barge, 0, "judge")
        session.idle()
        self.assertEqual(cancelled[0], "speech_barge_in")

    def test_a_question_s_answer_is_a_follow_up_for_the_assistant(self):
        self.assertEqual(Trigger.FOLLOW_UP.value, "followup")

    def test_a_request_resumed_by_words_alone_still_ends(self):
        # A request, a pause, then a continuation too quiet for the voice detector (only the
        # second recogniser hears its words) and silence. Without a device score its end was
        # never proposed again: the request stayed open until its capture ran out.
        told = []
        endpoint = SpeechEndpoint(
            TurnModels(),
            lambda kind, data: told.append((kind, data.get("stream_samples"))),
            device_weight=0.0,
            turn_stream=TurnStream(),
        )
        self.addCleanup(endpoint.close)

        def feed(frames, level):
            for _ in range(frames):
                endpoint.feed(speech(1, level))

        def rows():
            return [row for row in told if row[0] in ("endpoint", "resume", "error")]

        feed(60, 3000)
        feed(50, 0)
        endpoint.words(20000, 4)
        feed(50, 900)
        endpoint.words(50000, 8)
        feed(250, 0)
        wait(lambda: len(rows()) == 3)
        found = rows()
        self.assertEqual([kind for kind, _ in found], ["endpoint", "resume", "endpoint"])
        self.assertLess(found[2][1] - found[1][1], 2.1 * RATE)

    def test_a_reply_longer_than_the_capture_s_limit_is_listened_over_to_its_end(self):
        for options in ({"detector": ScoreStream()}, {"device_weight": 0.0, "turn_stream": TurnStream()}):
            told = []
            endpoint = SpeechEndpoint(
                TurnModels(), lambda kind, data: told.append(kind), max_samples=2 * RATE, **options
            )
            self.addCleanup(endpoint.close)
            endpoint.feed(speech(40))
            endpoint.feed(speech(40, 0))
            endpoint.committed()
            endpoint.feed(speech(300, 0))
            self.assertTrue(wait(lambda: endpoint.queue.empty() and endpoint.count == 380 * 320))
            self.assertEqual(told, ["endpoint", "speaker"])
            endpoint.feed(speech(60))
            self.assertTrue(wait(lambda: "resume" in told), "speech over the reply is still heard")
            self.assertNotIn("error", told)

    def test_a_score_from_a_device_with_no_detector_leaves_the_learned_end_in_charge(self):
        # It used to change the rule in the middle of a request, from the caller's thread: one
        # whose words were over by then never ended.
        told = []
        endpoint = SpeechEndpoint(
            TurnModels(),
            lambda kind, data: told.append(kind),
            device_weight=1.0,
            turn_stream=TurnStream(),
        )
        self.addCleanup(endpoint.close)
        endpoint.feed(speech(60))
        endpoint.feed(speech(5, 0))
        self.assertTrue(wait(lambda: endpoint.queue.empty() and endpoint.count == 65 * 320))
        self.assertFalse(endpoint.device_score(endpoint.count, 0.6))
        endpoint.feed(speech(150, 0))
        self.assertTrue(wait(lambda: "endpoint" in told))

    def test_an_endpoint_that_fails_says_why(self):
        told = []

        def callback(kind, data):
            told.append((kind, data))
            if kind == "endpoint":
                raise ValueError("outside the kept audio")

        endpoint = SpeechEndpoint(TurnModels(), callback, detector=ScoreStream())
        self.addCleanup(endpoint.close)
        endpoint.feed(speech(40))
        endpoint.feed(speech(120, 0))
        self.assertTrue(wait(lambda: told and told[-1][0] == "error"))
        self.assertEqual(told[-1][1]["detail"], "outside the kept audio")

    def test_a_carried_device_end_reaches_the_package_endpoint_as_its_score(self):
        seen = []
        endpoint = type("E", (), {"device_score": lambda self, sample, p: seen.append((sample, p))})()
        self.session().engine.carried_end(endpoint, 960)
        self.assertEqual(seen, [(960, 1.0)])


if __name__ == "__main__":
    unittest.main()
