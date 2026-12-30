"""Saying the answer (turn.reply.Reply), with a stand-in turn, session and voice."""

import threading
import time
from types import SimpleNamespace
import unittest

from assistant_server.planner.contract import Cancelled
from assistant_server.turn import limits
from assistant_server.turn.planning import Answer
from assistant_server.turn.reply import ACTION_FAILED, FAILURE_REPLY, Reply


class Voice:
    styles = True

    def __init__(self):
        self.asked = []

    def chunks(self, text, cancel, **options):
        self.asked.append((text, options.get("style")))
        if "on_chunk" in options:
            options["on_chunk"]({"compute_ms": 2.0, "audio_ms": 10.0})
        yield b"audio"


class Session:
    def __init__(self):
        self.streams, self.screens = [], []

    def stream_speech(self, chunks, owner, cancel, **options):
        self.streams.append((b"".join(chunks), options))


class Turn:
    def __init__(self, conversing=False):
        skills = SimpleNamespace(conversing=lambda: conversing, close_saved=lambda: None)
        self.assistant = SimpleNamespace(
            tts=Voice(), planner_route="planner", custom_skills=skills, voice_label=lambda: "voice", log=print
        )
        self.session, self.owner = Session(), "t1"
        self.metrics, self.signals, self.marks, self.signs = {}, [], [], []
        self.cancelled, self.lock = threading.Event(), threading.RLock()
        self.route, self.early, self.stopping, self.listen_ms = "fast", False, False, 0
        self.commit, self.audio_end, self.final_speech_started = None, None, False
        self.progress_voice = SimpleNamespace(finish=lambda: None)
        self.record = SimpleNamespace(working_sign=self.signs.append)

    def signal(self, stage, label, **kw):
        self.signals.append((stage, label, kw.get("state", "complete")))

    def mark(self, event, **values):
        self.marks.append(event)

    def wait_settled(self):
        pass


def answer(speech="Okay.", failed=False, **plan):
    now = time.perf_counter()
    got = Answer("Pause.", {}, False, {"speech": speech, "actions": [], **plan}, now, True, committed_at=now)
    got.failed = failed
    return got


class SpeakTests(unittest.TestCase):
    def test_the_reply_in_its_voice_then_the_device_listens_on(self):
        turn = Turn()
        Reply(turn).speak(answer("Paused.", voice="cheerful"))
        self.assertEqual(turn.assistant.tts.asked, [("Paused.", "cheerful")])
        self.assertEqual(turn.session.streams, [(b"audio", {"listen_ms": limits.FOLLOW_UP_MS})])
        self.assertEqual(turn.marks, ["tts.request", "tts.first_audio", "speech.end"])
        self.assertTrue(turn.final_speech_started)
        self.assertEqual((turn.metrics["tts_compute_ms"], turn.signs), (2.0, [False]))

    def test_a_question_opens_a_capture_for_the_answer(self):
        turn = Turn()
        Reply(turn).speak(answer("Which one?", follow_up=True))
        self.assertEqual((turn.session.streams[0][1], turn.listen_ms), ({"follow_up": True}, 0))

    def test_a_failed_action_is_said_plainly(self):
        turn = Turn()
        Reply(turn).speak(answer("Paused!", failed=True, voice="cheerful", follow_up=True))
        self.assertEqual(turn.assistant.tts.asked, [(ACTION_FAILED, None)])
        self.assertEqual((turn.session.streams[0][1], turn.listen_ms), ({}, 0))

    def test_silence_says_nothing(self):
        turn = Turn()
        Reply(turn).speak(answer(""))
        self.assertEqual((turn.session.streams, turn.final_speech_started), ([], False))

    def test_an_early_answer_waits_for_its_held_actions(self):
        turn = Turn()
        turn.early = True
        done = threading.Thread(target=lambda: None)
        done.start()
        got = answer()
        got.held = {"ok": False, "thread": done}
        Reply(turn).speak(got)
        self.assertTrue(got.failed)
        self.assertEqual([text for text, _ in turn.assistant.tts.asked], ["Okay.", ACTION_FAILED])
        self.assertIn(("reply", ACTION_FAILED, "error"), turn.signals)

    def test_a_cancelled_early_answer_stops(self):
        turn = Turn()
        turn.early = True
        turn.cancelled.set()
        with self.assertRaises(Cancelled):
            Reply(turn).speak(answer(""))


class ListenAfterTests(unittest.TestCase):
    def test_how_long_the_device_listens_on(self):
        self.assertEqual(Reply(Turn()).listen_after(), limits.FOLLOW_UP_MS)
        self.assertEqual(Reply(Turn(conversing=True)).listen_after(), limits.BUILDER_QUIET_MS)
        turn = Turn()
        turn.stopping = True
        self.assertEqual(Reply(turn).listen_after(), 0, "after a lone stop")

    def test_a_device_whose_room_is_talking_to_someone_else_waits_for_the_wake_word(self):
        for conversing in (False, True):
            turn = Turn(conversing=conversing)
            turn.session.listens_after_reply = False
            self.assertEqual(Reply(turn).listen_after(), 0)
            turn.session.listens_after_reply = True
            self.assertNotEqual(Reply(turn).listen_after(), 0)


class FailureTests(unittest.TestCase):
    def test_a_failed_turn_says_so_once(self):
        turn = Turn()
        self.assertTrue(Reply(turn).speak_failure())
        self.assertFalse(Reply(turn).speak_failure())
        self.assertEqual([text for text, _ in turn.assistant.tts.asked], [FAILURE_REPLY])
        self.assertEqual(turn.planned_speech, FAILURE_REPLY)

    def test_a_cancelled_turn_stays_quiet(self):
        turn = Turn()
        turn.cancelled.set()
        self.assertFalse(Reply(turn).speak_failure())
        self.assertEqual(turn.session.streams, [])


if __name__ == "__main__":
    unittest.main()
