"""A reply paused by speech over it while its audio is still being made: whole sessions with
the real recognisers' turns, GPU handoff and voice prefetch, on stand-in models."""

import threading
import time
import unittest

import numpy as np

from assistant_server.asr.recognisers import Recognisers
from assistant_server.session import DeviceSession
from assistant_server.testing import (
    QUIET,
    Endpoint,
    Judge,
    Rules,
    ScriptedAssistant,
    ScriptedTurn,
    speech,
    wait,
)
from assistant_server.tts.breeze import BreezeVoice

CHUNK = 1600  # 0.1 s of audio
CHUNKS = 45  # a reply longer than what the voice makes ahead (32 chunks)


class Model:
    """A recogniser that always hears the same words."""

    def transcribe_prefix(self, audio, previous, index, cancelled):
        return {"text": "Wait a moment."}


class Voice(BreezeVoice):
    """The voice without its process: chunks as fast as they are taken."""

    def __init__(self, resident):
        super().__init__(resident=resident)
        self.made = []

    def activate(self, cancel):
        pass

    def park(self):
        pass

    def _audio(self, text, cancel, on_chunk, style=None):
        for _ in range(CHUNKS):
            if cancel.is_set():
                return
            self.made.append(text)
            yield np.full(CHUNK, 50, dtype=np.int16)


class Turn(ScriptedTurn):
    """Speaks through the voice, as an assistant's turn does."""

    def _answer(self):
        session = self.session
        session.refresh_input(self.owner, self.revision)
        if not wait(lambda: self.heard is not None, 3):
            return
        if self.barge is not None:
            self.barge.heard(self.heard)
            if self.barge.wait(self.cancelled) != "continue":
                self.finished.set()
                return
        session.commit_input(self.owner, self.cancelled)
        audio = self.assistant.tts.chunks(self.owner, self.cancelled, owner=self.owner)
        session.stream_speech(audio, self.owner, self.cancelled)
        session.event("assistant.done", {"session": self.owner}, owner=self.owner)
        self.finished.set()


class Assistant(ScriptedAssistant):
    def begin(self, session, owner):
        self.turns.append(Turn(self, session, owner))
        return self.turns[-1]


class HeldReplyTests(unittest.TestCase):
    def interrupted(self, resident=True):
        """A reply interrupted while it is being made; the judge's verdict waits for `decide`."""
        Endpoint.made = []
        self.assistant = Assistant(listen_ms=0)
        self.asr = Recognisers({"qwen": Model()})
        self.voice = self.assistant.tts = Voice(resident)
        self.voice.share_gpu(self.asr)
        self.decide, self.verdict = threading.Event(), "ignore"
        judge = Judge(hold=self.decide)
        ask = judge.ask
        judge.ask = lambda question: (ask(question) and self.verdict, 1.0)
        self.assistant.barge_judge_factory = lambda: judge
        self.played, self.calls, self.logged = [], [], []
        self.session = DeviceSession(
            self.assistant,
            play=self.played.append,
            asr=self.asr,
            endpoint=(Endpoint, Rules),
            echo_cancelled=True,
            stop=lambda: self.calls.append("stop"),
            pause=lambda: self.calls.append("pause"),
            resume=lambda: self.calls.append("resume"),
            log=lambda event, **fields: self.logged.append((event, fields)),
            output_latency_s=0.05,
        )
        self.addCleanup(self.asr.close)
        self.addCleanup(self.session.close)
        self.session.start_turn()
        self.session.feed(speech(30))
        self.session.feed(speech(12, QUIET))
        self.assertTrue(wait(lambda: len(self.played) > 10), self.logged)
        reply = self.assistant.turns[0]
        self.assertEqual(self.asr.gpu.speech_owner, reply.owner, "still being made")
        with self.session.engine.packet_lock:
            self.session.engine.endpoint_decision(
                reply.owner,
                "resume",
                {"start_samples": 0, "reason": "verified", "speaker_similarity": 0.9, "confirmation_ms": 1.0},
            )
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.logged)
        self.session.feed(speech(30))
        self.session.feed(speech(12, QUIET))
        self.session.idle()
        return reply

    def test_it_is_heard_over_beside_the_voice_and_resumes_to_its_end(self):
        reply = self.interrupted()
        over = self.assistant.turns[1]
        self.assertTrue(wait(lambda: over.heard), "recognised while the held reply has the GPU")
        self.assertEqual(self.asr.gpu.speech_owner, reply.owner)
        self.assertFalse(reply.cancelled.is_set())
        self.assertEqual(self.calls, ["stop", "pause"])
        self.decide.set()
        self.assertTrue(wait(reply.finished.is_set, 8), self.logged)
        self.assertTrue(self.session.idle())
        self.assertEqual(self.calls, ["stop", "pause", "resume"])
        self.assertEqual(sum(map(len, self.played)), CHUNKS * CHUNK, "every word of it was played")
        self.assertIsNone(self.asr.gpu.speech_owner)

    def test_a_stop_ends_the_voice_at_once_and_the_new_request_is_answered(self):
        reply = self.interrupted()
        self.verdict = "continue"
        self.decide.set()
        over = self.assistant.turns[1]
        self.assertTrue(wait(lambda: self.asr.gpu.speech_owner == over.owner, 1), self.logged)
        self.assertTrue(reply.cancelled.is_set())
        self.assertLess(self.voice.made.count(reply.owner), CHUNKS)
        self.assertEqual(self.calls, ["stop", "pause", "stop"])

    def test_the_wake_word_ends_the_voice_at_once(self):
        reply = self.interrupted()
        self.session.start_turn("wake_word")
        self.session.idle()
        self.assertTrue(wait(lambda: self.asr.gpu.speech_owner is None, 1), self.logged)
        self.assertTrue(reply.cancelled.is_set())
        self.assertTrue(self.assistant.turns[1].cancelled.is_set())
        self.session.feed(speech(30))
        self.session.feed(speech(12, QUIET))
        self.assertTrue(wait(lambda: self.asr.gpu.speech_owner == self.assistant.turns[2].owner), self.logged)

    def test_a_voice_that_must_leave_the_gpu_is_cut_not_paused(self):
        reply = self.interrupted(resident=False)
        self.assertNotIn("pause", self.calls)
        self.assertTrue(reply.cancelled.is_set())
        over = self.assistant.turns[1]
        self.assertTrue(wait(lambda: self.asr.gpu.speech_owner == over.owner), self.logged)

    def test_losing_the_gpu_is_an_error_of_the_voice_not_a_cancelled_turn(self):
        asr = Recognisers({"qwen": Model()})
        self.addCleanup(asr.close)
        voice, cancel = Voice(resident=True), threading.Event()
        voice.share_gpu(asr)
        asr.gpu.new_turn("reply")
        audio = voice.chunks("reply", cancel, owner="reply")
        next(audio)
        asr.gpu.new_turn("another device")
        with self.assertRaisesRegex(RuntimeError, "has the GPU"):
            list(audio)
        self.assertFalse(cancel.is_set())
        self.assertIsNone(asr.gpu.phase)


if __name__ == "__main__":
    unittest.main()
