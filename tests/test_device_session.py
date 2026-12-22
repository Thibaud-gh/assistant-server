"""The simple DeviceSession: a whole turn with no device option, then each option on its own,
a follow-up, a barge-in by trigger and a cancel. The recogniser, the end-of-speech detector
and the assistant's turns are the scripted stand-ins of assistant_server.testing."""

import threading
import time
import unittest
from unittest import mock

import numpy as np

from assistant_server.asr.limits import MAX_SAMPLES
from assistant_server.judges.barge import Barge
from assistant_server.planner.actions import CATALOG
from assistant_server.session import DeviceSession, TurnEngine
from assistant_server.testing import (
    QUIET,
    Endpoint,
    Judge,
    Recogniser,
    Rules,
    ScriptedAssistant,
    ScriptedTurn,
    speech,
    wait,
)

TEXTS = ["What time is it?", "And tomorrow?", "Stop."]


class Device:
    """What a device gives its session: a speaker and the optional callables, as records."""

    def __init__(self):
        self.played, self.calls, self.events, self.pages = [], [], [], []

    def play(self, pcm):
        self.played.append(np.array(pcm))

    def stop(self):
        self.calls.append("stop")

    def pause(self):
        self.calls.append("pause")

    def resume(self):
        self.calls.append("resume")

    def states(self):
        return [e["state"] for e in self.events if e["event"] == "state"]


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.device = Device()
        self.stops = []

    def make(self, listen_ms=3000, reply_frames=10, texts=TEXTS, **options):
        Endpoint.made = []
        self.assistant = ScriptedAssistant(listen_ms, reply_frames)
        self.asr = Recogniser(list(texts))
        self.logged = []
        self.session = DeviceSession(
            self.assistant,
            play=self.device.play,
            asr=self.asr,
            endpoint=(Endpoint, Rules),
            on_event=self.device.events.append,
            log=lambda event, **fields: self.logged.append((event, fields)),
            output_latency_s=options.pop("output_latency_s", 0.05),
            **options,
        )
        self.engine = self.session.engine
        self.addCleanup(self.session.close)
        return self.session

    def say(self, frames, level=3000):
        self.session.feed(speech(frames, level))
        self.session.idle()

    def request(self, frames=30):
        """A trigger, speech, then a pause: the session's own end of speech."""
        self.session.start_turn()
        self.say(frames)
        self.say(12, QUIET)

    def resume_over_the_reply(self, turn):
        """The detector's word that the person went on, heard over the reply."""
        with self.engine.packet_lock:
            self.engine.endpoint_decision(
                turn.owner,
                "resume",
                {"start_samples": 0, "reason": "verified", "speaker_similarity": 0.9, "confirmation_ms": 1.0},
            )
        self.session.idle()


class SimpleCaseTests(SessionTest):
    def test_a_whole_turn_with_no_device_option(self):
        session = self.make(listen_ms=0)
        self.request()
        turn = self.assistant.turns[0]
        self.assertTrue(wait(turn.finished.is_set), self.logged)
        self.assertEqual(turn.heard, "What time is it?")
        self.assertEqual(self.assistant.sources, ["button"])
        self.assertEqual(self.asr.turns[turn.owner].finished, 30 * 320, "recognised up to the end of speech")
        self.assertTrue(wait(lambda: session.idle() and len(self.device.played) == 10))
        self.assertEqual({len(pcm) for pcm in self.device.played}, {320}, "20 ms pieces at 16 kHz")
        self.assertTrue(wait(lambda: self.device.states()[-1:] == ["idle"], 2), self.device.states())
        self.assertEqual(self.device.states(), ["listening", "thinking", "speaking", "idle"])

    def test_the_recognisers_go_on_hearing_after_an_end_of_speech_proposal(self):
        self.make()
        self.assistant.begin = lambda session, owner: None  # nobody commits the capture
        self.request(30)
        turn = self.asr.turns[self.engine.session]
        self.engine.capture.boundary = 30 * 320
        self.say(20)
        self.assertEqual(turn.count, (30 + 12 + 20) * 320)

    def ended(self):
        return self.engine.session is None and self.device.states()[-1] == "idle"

    def test_a_capture_in_which_nobody_speaks_ends_by_itself(self):
        self.make()
        self.session.start_turn()
        self.say(7 * 50, QUIET)
        self.assertIsNotNone(self.engine.session)
        self.say(2 * 50, QUIET)
        self.assertTrue(self.ended(), self.device.states())
        self.assertIn("cancel:nothing_said", self.assistant.turns[0].calls)
        # Speech, or a word the detector missed, keeps it open.
        self.session.start_turn()
        self.say(5)
        self.engine.turn_endpoint.proposed = True  # no end of speech in this test
        self.say(10 * 50, QUIET)
        self.assertIsNotNone(self.engine.session)
        self.session.start_turn()
        self.say(1, QUIET)
        self.asr.turns[self.engine.session].request_snapshot(0, 320)
        self.assertTrue(wait(lambda: self.engine.capture.words_heard))
        self.say(10 * 50, QUIET)
        self.assertIsNotNone(self.engine.session)

    def test_a_capture_with_no_end_of_speech_is_answered_at_its_limit(self):
        self.make(listen_ms=0)
        self.session.start_turn()
        for _ in range(65):
            self.say(50)
        turn = self.assistant.turns[0]
        self.assertIsNone(self.engine.session)
        self.assertEqual(self.device.states(), ["listening", "thinking"])
        self.assertTrue(wait(lambda: turn.heard), self.logged)
        self.assertEqual(turn.calls, ["end_audio"])
        self.assertEqual(self.asr.turns[turn.owner].count, MAX_SAMPLES)
        self.assertNotIn("session.error", [event for event, _ in self.logged])

    def test_a_turn_the_assistant_cannot_begin_leaves_nothing_open(self):
        self.make()

        def begin(session, owner):
            raise RuntimeError("no planner")

        self.assistant.begin = begin
        self.session.start_turn()
        self.say(20)
        self.assertIsNone(self.engine.session)
        self.assertIsNone(self.engine.stream_id())
        self.assertEqual([f["detail"] for e, f in self.logged if e == "session.error"], ["no planner"])
        self.assertEqual(self.device.states()[-1:], ["idle"])

    def test_nothing_starts_once_the_session_is_closed(self):
        entered, go = threading.Event(), threading.Event()
        self.make(gate=lambda trigger: entered.set() or go.wait(5) and None)
        self.session.start_turn()  # under way when the session is closed
        self.assertTrue(entered.wait(5))
        self.session.start_turn()  # still queued
        closing = threading.Thread(target=self.session.close)
        closing.start()
        self.assertTrue(wait(self.engine.closed.is_set))
        go.set()
        closing.join(5)
        self.assertFalse(any(thread.is_alive() for thread in self.session._threads))
        self.assertEqual((self.assistant.turns, self.asr.turns, Endpoint.made), ([], {}, []))

    def test_a_turn_that_starts_as_the_session_closes_is_ended_with_it(self):
        self.make()
        begin, entered, go = self.assistant.begin, threading.Event(), threading.Event()

        def slow(session, owner):
            entered.set()
            go.wait(5)
            return begin(session, owner)

        self.assistant.begin = slow
        self.session.start_turn()
        self.assertTrue(entered.wait(5))
        closing = threading.Thread(target=self.session.close)
        closing.start()
        self.assertTrue(wait(self.engine.closed.is_set))
        go.set()
        closing.join(5)
        self.assertIn("cancel:disconnect", self.assistant.turns[0].calls)
        self.assertTrue(all(turn.cancelled for turn in self.asr.turns.values()))
        self.assertTrue(all(endpoint.closed for endpoint in Endpoint.made))

    def test_a_turn_given_to_another_assistant_uses_its_stores(self):
        self.make()
        self.assistant.custom_skills = "live"
        other = ScriptedAssistant()
        other.custom_skills = "apart"
        self.assertEqual(self.engine.custom_skill_store(), "live")
        self.assistant.begin = other.begin
        self.session.start_turn("button")
        self.session.idle()
        self.assertEqual(self.engine.custom_skill_store(), "apart")
        self.assertIsNone(self.engine.interaction_store())
        other.custom_skills = None  # a stand-in store: nothing to ask at the end

    def test_what_is_needed_is_said(self):
        assistant = ScriptedAssistant()
        with self.assertRaisesRegex(ValueError, "asr="):
            DeviceSession(assistant, play=print)
        with self.assertRaisesRegex(TypeError, "assistant"):
            DeviceSession(None, play=print, asr=Recogniser([]))
        with self.assertRaisesRegex(TypeError, "play"):
            DeviceSession(assistant, play=None, asr=Recogniser([]))
        options = dict(asr=Recogniser([]), endpoint=(Endpoint, Rules))
        with self.assertRaisesRegex(ValueError, "go together"):
            DeviceSession(assistant, play=print, pause=print, **options)
        with self.assertRaisesRegex(ValueError, "actions="):
            DeviceSession(assistant, play=print, perform=print, **options)
        with self.assertRaisesRegex(ValueError, "perform="):
            DeviceSession(assistant, play=print, actions=[{"name": "a.b", "description": "x"}], **options)

    def test_the_assistant_s_recogniser_is_used_by_default(self):
        assistant = ScriptedAssistant()
        assistant.asr = Recogniser(["Hello."])
        session = DeviceSession(assistant, play=print, endpoint=(Endpoint, Rules))
        self.addCleanup(session.close)
        self.assertIs(session.engine.recognisers, assistant.asr)

    def test_a_follow_up_in_the_window_after_the_reply_on_the_same_stream(self):
        session = self.make()
        self.request()
        first = self.assistant.turns[0]
        self.assertTrue(wait(first.finished.is_set), self.logged)
        self.assertTrue(wait(lambda: self.engine.capture.window))
        self.assertTrue(wait(lambda: self.device.states()[-1] == "listening"), self.device.states())
        self.assertTrue(wait(lambda: not self.engine.playback.audible()))
        self.say(20)
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.logged)
        second = self.assistant.turns[1]
        self.assertEqual(self.assistant.sources, ["button", "followup"])
        self.assertIn("cancel:interactive_turn", first.calls)
        self.assertEqual(self.engine.capture_continuity.stream, first.owner, "one physical stream")
        self.assertGreaterEqual(self.asr.turns[second.owner].count, 20 * 320, "the speech before the handoff")
        self.say(12, QUIET)
        self.assertTrue(wait(second.finished.is_set), self.logged)
        self.assertEqual(second.heard, "And tomorrow?")
        self.assertIn("capture.continued", [event for event, _ in self.logged])
        session.idle()

    def test_the_window_closes_by_itself_when_nothing_is_said(self):
        self.make(listen_ms=200)
        self.request(20)
        self.assertTrue(wait(self.assistant.turns[0].finished.is_set))
        self.assertTrue(wait(lambda: self.engine.capture.window))
        self.assertTrue(wait(lambda: not self.engine.capture.window, 3))
        self.assertTrue(wait(lambda: self.device.states()[-1] == "idle"), self.device.states())
        self.say(20)
        self.assertEqual(len(self.assistant.turns), 1, "speech after the window opens nothing")

    def test_a_new_trigger_interrupts_the_reply(self):
        self.make(listen_ms=0, reply_frames=150, stop=self.device_stop)
        self.request()
        first = self.assistant.turns[0]
        self.assertTrue(wait(lambda: self.engine.playback.speaking is not None), self.logged)
        self.session.start_turn("wake_word")
        self.session.idle()
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2))
        self.assertIn("cancel:new_wake", first.calls)
        self.assertEqual(self.assistant.sources, ["button", "wakeword"])
        self.assertIn("stop", self.stops)
        self.assertFalse(self.engine.playback.audible(), "the request after the trigger is heard at once")
        played = len(self.device.played)
        time.sleep(0.1)
        self.session.idle()
        self.assertEqual(len(self.device.played), played, "nothing more of the reply")

    def device_stop(self):
        self.stops.append("stop")

    def test_cancel_ends_the_open_turn(self):
        self.make(stop=self.device_stop)
        self.session.start_turn()
        self.say(10)
        turn = self.assistant.turns[0]
        self.assertEqual(self.stops, ["stop"], "a new turn cuts any reply")
        self.session.cancel("user")
        self.session.idle()
        self.assertIn("cancel:user", turn.calls)
        self.assertIsNone(self.engine.session)
        self.assertEqual(self.stops, ["stop", "stop"])
        self.assertIn({"event": "cancelled", "turn_id": turn.owner, "reason": "user"}, self.device.events)
        self.assertEqual(self.device.states()[-1], "idle")
        # Nothing open: a cancel does nothing.
        self.session.cancel()
        self.session.idle()
        self.assertEqual(self.stops, ["stop", "stop"])


class QuestionTurn(ScriptedTurn):
    """Answers with a question: the device listens again once it has been heard."""

    def _answer(self):
        self.session.refresh_input(self.owner, self.revision)
        wait(lambda: self.heard is not None)
        self.session.commit_input(self.owner, self.cancelled)
        self.session.stream_speech(iter([speech(5, 50)]), self.owner, self.cancelled, follow_up=True)
        self.session.event("assistant.done", {"session": self.owner}, owner=self.owner)
        self.finished.set()


class QuestionTests(SessionTest):
    def ask(self):
        """A question was said, and its last 0.4 s are still being heard."""
        self.make(output_latency_s=0.4, stop=lambda: self.stops.append("stop"))
        begin = self.assistant.begin

        def first(session, owner):
            self.assistant.begin = begin
            self.assistant.sources.append(session.capture_source)
            self.assistant.turns.append(QuestionTurn(self.assistant, session, owner))
            return self.assistant.turns[-1]

        self.assistant.begin = first
        self.request()
        turn = self.assistant.turns[0]
        self.assertTrue(wait(turn.finished.is_set), self.logged)
        self.session.idle()
        self.assertIn(turn.owner, self.session._questions)
        return turn

    def test_the_device_listens_for_the_answer(self):
        self.ask()
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2))
        self.assertEqual(self.assistant.sources, ["button", "followup"])

    def test_a_turn_the_person_starts_first_is_kept(self):
        self.ask()
        mine = self.session.start_turn("wake_word")
        time.sleep(0.7)
        self.session.idle()
        self.assertEqual(self.assistant.sources, ["button", "wakeword"])
        self.assertEqual(self.engine.session, mine)
        self.assertEqual(self.assistant.turns[1].calls, [])

    def test_a_cancel_while_the_question_ends_opens_nothing(self):
        turn = self.ask()
        self.session.cancel("user")
        self.session.idle()
        self.assertEqual(self.stops, ["stop", "stop"])
        self.assertEqual(self.device.states()[-1], "idle")
        self.assertIn({"event": "cancelled", "turn_id": turn.owner, "reason": "user"}, self.device.events)
        time.sleep(0.7)
        self.session.idle()
        self.assertEqual(len(self.assistant.turns), 1)

    def test_a_cancel_closes_the_window_after_a_reply(self):
        self.make()
        self.request()
        self.assertTrue(wait(lambda: self.engine.capture.window))
        self.session.cancel()
        self.session.idle()
        self.assertEqual(self.device.states()[-1], "idle")
        self.say(20)
        self.assertEqual(len(self.assistant.turns), 1)


class EchoTests(SessionTest):
    """echo_cancelled: listened to over its replies, or not at all while one may be heard."""

    def start_reply(self):
        self.request()
        self.assertTrue(wait(lambda: self.engine.playback.speaking is not None), self.logged)
        return self.assistant.turns[0]

    def test_without_echo_cancellation_speech_over_a_reply_is_not_heard(self):
        self.make(listen_ms=0, reply_frames=100)
        turn = self.start_reply()
        monitor = Endpoint.made[-1]
        before = monitor.voiced
        self.say(20)
        self.assertEqual(monitor.voiced - before, 0, "the microphone is silence while the reply plays")
        self.resume_over_the_reply(turn)
        time.sleep(0.1)
        self.assertEqual(len(self.assistant.turns), 1, "no barge-in by voice")
        self.assertIn("endpoint.resume_observed", [event for event, _ in self.logged])

    def test_with_echo_cancellation_speech_over_a_reply_interrupts_it(self):
        self.make(listen_ms=0, reply_frames=100, echo_cancelled=True, stop=self.device.stop)
        turn = self.start_reply()
        monitor = Endpoint.made[-1]
        before = monitor.voiced
        self.say(20)
        self.assertEqual(monitor.voiced - before, 20)
        self.resume_over_the_reply(turn)
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.logged)
        self.assertIn("cancel:speech_barge_in", turn.calls)
        self.assertEqual(self.assistant.sources, ["button", "bargein"])
        self.assertIn("stop", self.device.calls)

    def test_speech_over_a_reply_recognised_late_keeps_its_last_seconds(self):
        # The voice check first passed 9 s after the person began: more than the stream
        # keeps. The request goes on without its first words; it was lost, with the reply.
        self.make(listen_ms=0, reply_frames=100, echo_cancelled=True, stop=self.device.stop)
        turn = self.start_reply()
        self.say(9 * 50)
        self.resume_over_the_reply(turn)
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.logged)
        heard = self.asr.turns[self.assistant.turns[1].owner].count
        self.assertEqual(heard, 7 * 16000)
        self.assertEqual([fields for event, fields in self.logged if "error" in event], [])

    def test_echo_cancellation_may_come_later(self):
        session = self.make(listen_ms=0, reply_frames=100)
        self.assertFalse(session.echo_cancelled)
        session.echo_cancelled = True  # a canceller has settled
        turn = self.start_reply()
        self.resume_over_the_reply(turn)
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.logged)


class PauseTests(SessionTest):
    """pause= and resume=: speech over a reply holds it while a judge decides."""

    def hold(self, verdict):
        """A reply held for speech over it: (its turn, the pause, the event that lets the
        judge answer `verdict` once it is asked)."""
        self.make(
            listen_ms=0,
            reply_frames=150,
            echo_cancelled=True,
            stop=self.device.stop,
            pause=self.device.pause,
            resume=self.device.resume,
        )
        decide = threading.Event()
        self.assistant.barge_judge_factory = lambda: Judge(verdict, hold=decide)
        self.request()
        turn = self.assistant.turns[0]
        self.assertTrue(wait(lambda: self.engine.playback.speaking is not None), self.logged)
        # The speech comes once some of the reply is out: `speaking` is set just before the
        # first frame is sent, and a hold before it has no reply to hold yet.
        self.assertTrue(wait(self.reply_out), self.logged)
        self.resume_over_the_reply(turn)
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.logged)
        self.assertTrue(wait(lambda: "pause" in self.device.calls))
        barge = self.engine.pause.barge
        self.assertIsNotNone(barge, "the reply is held")
        return turn, barge, decide

    def barge(self, verdict):
        turn, barge, decide = self.hold(verdict)
        held = len(self.device.played)
        time.sleep(0.1)
        self.session.idle()
        self.assertEqual(len(self.device.played), held, "nothing is played while it is held")
        barge.heard("wait a moment", ended=True)
        decide.set()
        self.assertTrue(wait(barge.decided.is_set), self.logged)
        self.session.idle()
        return turn

    def reply_out(self):
        return bool(self.device.played)

    def test_ignored_speech_resumes_the_reply(self):
        turn = self.barge("ignore")
        self.assertEqual(self.device.calls, ["stop", "pause", "resume"], "the first stop: the trigger")
        self.assertNotIn("cancel:speech_barge_in", turn.calls)
        self.assertIn("cancel:barge_ignored", self.assistant.turns[1].calls)
        self.assertEqual(self.device.states()[-2:], ["listening", "speaking"])
        self.assertTrue(wait(turn.finished.is_set, 6), "the reply went on to its end")

    def test_a_request_over_the_reply_stops_it(self):
        turn = self.barge("continue")
        self.assertEqual(self.device.calls, ["stop", "pause", "stop"])
        self.assertIn("cancel:speech_barge_in", turn.calls)

    def test_without_echo_cancellation_nothing_pauses(self):
        self.make(pause=self.device.pause, resume=self.device.resume)
        self.assertFalse(self.engine.pause.ready())


class PauseEdgeTests(SessionTest):
    hold, reply_out = PauseTests.hold, PauseTests.reply_out

    def test_a_wake_word_handled_before_an_ignore_is_acted_on_keeps_its_turn(self):
        turn, barge, decide = self.hold("ignore")
        barge.heard("um", ended=True)
        with self.engine.packet_lock:
            # The verdict is there and waits for the packet being handled: a wake word.
            decide.set()
            self.assertTrue(wait(lambda: barge.verdict == "ignore"))
            new = self.engine.begin("wakeword")
        self.assertTrue(wait(barge.decided.is_set), self.logged)
        self.session.idle()
        self.assertEqual((self.engine.session, self.engine.asr_owner), (new, new))
        self.assertIs(self.engine.brain_turn, self.assistant.turns[2])
        self.assertEqual(self.assistant.turns[2].calls, [])
        self.assertIn("cancel:speech_barge_in", turn.calls)
        self.assertNotIn("resume", self.device.calls)

    def test_a_resumed_reply_outlives_the_time_its_handoff_had(self):
        # The device had HANDOFF_S to begin the request heard over the reply, and did: that the
        # reply's turn is the capture's owner again when the time is up means nothing.
        with mock.patch.object(TurnEngine, "HANDOFF_S", 0.5):
            turn = PauseTests.barge(self, "ignore")
            time.sleep(0.6)
        self.session.idle()
        self.assertEqual(self.device.calls, ["stop", "pause", "resume"])
        self.assertTrue(wait(turn.finished.is_set, 6), "the reply went on to its end")
        self.assertEqual([f for e, f in self.logged if e == "endpoint.error"], [])

    def test_a_new_turn_drops_the_resume_kept_for_the_end_of_a_commit(self):
        # The person went on while the capture was being closed for the answer, and then said the
        # wake word: the old turn's thread, waking up in the middle of the new turn's start, must
        # not ask the device to go on with the old one.
        self.make()
        self.session.start_turn()
        self.say(30)
        turn, capture = self.assistant.turns[0], self.engine.capture
        commit = threading.Thread(target=self.engine.commit_input, args=(turn.owner, turn.cancelled))

        def cancel(reason):
            self.assertEqual((reason, self.engine.asr_owner), ("new_wake", turn.owner))
            capture.stopped.set()
            commit.join(5)

        turn.cancel = cancel
        resume = {"start_samples": 0, "reason": "verified", "confirmation_ms": 1.0}
        with self.engine.packet_lock:
            commit.start()
            capture.pending_resume = resume
            new = self.engine.begin("wakeword")
        self.assertFalse(commit.is_alive())
        self.session.idle()
        self.assertIs(capture.pending_resume, resume, "it went with its capture")
        self.assertIsNone(self.engine.capture.handoff)
        self.assertEqual((self.engine.session, self.engine.asr_owner), (new, new))
        self.assertEqual(len(self.assistant.turns), 2)

    def test_the_assistant_s_switch_turns_the_pause_off(self):
        self.make(
            listen_ms=0,
            reply_frames=150,
            echo_cancelled=True,
            pause=self.device.pause,
            resume=self.device.resume,
        )
        self.assistant.barge_pause = False
        self.request()
        self.assertTrue(wait(lambda: self.device.played), self.logged)
        turn = self.assistant.turns[0]
        self.resume_over_the_reply(turn)
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.logged)
        self.assertIn("cancel:speech_barge_in", turn.calls)
        self.assertNotIn("pause", self.device.calls)

    def test_a_pause_that_ended_before_it_started_leaves_no_judge(self):
        for during in (False, True):
            judges = []

            def factory():
                judges.append(Judge())
                if during:
                    barge.abandon("new_wake")
                return judges[-1]

            barge = Barge("turn", None, "Hi.", lambda *a: None, lambda *a, **k: None, factory=factory)
            if not during:
                barge.abandon("new_wake")
            barge.start()
            self.assertEqual([judge.closed for judge in judges], [True] * during)
            self.assertEqual(barge.timers, [])


class Recordings:
    """A recording store whose recordings keep the reply (TurnEngine "Recordings")."""

    def __init__(self):
        self.made = []

    def begin(self, turn, connection):
        self.made.append(Recording(turn))
        return self.made[-1]


class Recording:
    def __init__(self, owner):
        self.owner, self.data, self.closed = owner, {}, False
        self.reply, self.marks = [], []

    def write(self, frame):
        return True

    def reply_write(self, speech, frame):
        self.reply.append(np.array(frame))
        return True

    def reply_mark(self, speech, event):
        self.marks.append(event)

    def finish(self, reason, data=None):
        self.closed = True

    def __getattr__(self, name):  # the traces this test does not look at
        return lambda *args, **kwargs: None


class ReplyRecordingTests(PauseTests):
    """A recording that keeps the reply gets every frame as the device got it, and how the
    reply was held and ended."""

    def barge(self, verdict):
        self.recordings = Recordings()
        self.make_session = self.make
        self.make = lambda **options: self.recorded(**options)
        return super().barge(verdict)

    def recorded(self, **options):
        session = self.make_session(**options)
        self.engine.recording_store = self.recordings
        return session

    def first(self):
        return self.recordings.made[0]

    def reply_out(self):
        # Kept by the recording, not only played: its marks name a hold only once some of
        # the reply is kept (TurnEngine "Recordings").
        return bool(self.recordings.made and self.first().reply)

    def test_ignored_speech_resumes_the_reply(self):
        turn = self.barge("ignore")
        self.assertTrue(wait(turn.finished.is_set, 6))
        self.assertTrue(wait(lambda: self.first().marks[-1:] == ["end"]))
        self.assertEqual(self.first().marks, ["held", "released", "end"])
        self.assertTrue(
            np.array_equal(np.concatenate(self.first().reply), np.concatenate(self.device.played))
        )

    def test_a_request_over_the_reply_stops_it(self):
        self.barge("continue")
        self.assertTrue(wait(lambda: self.first().marks[-1:] == ["cut"]))
        self.assertEqual(self.first().marks, ["held", "cut"])
        second = self.recordings.made[1]
        self.assertTrue(wait(lambda: second.marks[-1:] == ["end"]), "the request over the reply answers")
        kept = np.concatenate(self.first().reply + second.reply)
        self.assertTrue(np.array_equal(kept, np.concatenate(self.device.played)))

    def test_without_echo_cancellation_nothing_pauses(self):
        pass

    def test_a_whole_reply(self):
        self.recordings = Recordings()
        self.make()
        self.engine.recording_store = self.recordings
        self.request()
        turn = self.assistant.turns[0]
        self.assertTrue(wait(turn.finished.is_set, 6))
        self.assertTrue(wait(lambda: self.first().marks == ["end"]))
        self.assertEqual(sum(len(f) for f in self.first().reply), 10 * 320)


class DeviceScoreTests(SessionTest):
    def test_the_device_score_reaches_the_detector_on_its_capture_clock_only_with_a_weight(self):
        for weight, expected in ((0.0, 0), (1.0, 1)):
            session = self.make(device_score_weight=weight)
            session.feed(np.zeros(3200, dtype=np.int16))  # before the turn
            session.start_turn()
            session.feed(np.zeros(1600, dtype=np.int16))
            session.device_score(3200 + 960, 0.95)
            session.idle()
            scores = [s for s in Endpoint.made[-1].signals if isinstance(s, tuple)]
            self.assertEqual(len(scores), expected)
            if expected:
                self.assertEqual(scores[0][1:], (960, 0.95), "on the capture's own clock")
            session.close()


class Store:
    """A skill store's screen calls, as the session's taps use them."""

    def __init__(self):
        self.taps = []

    def navigate(self, name, data):
        return {"status": "open", "name": name, "page": data.get("page")} if "page" in data else None

    def tap(self, name, data, state=None, has_state=False):
        self.taps.append((name, data, state, has_state))

    def close(self):
        return {"status": "closed", "revision": 2}

    def screen(self):
        return {"status": "open"}


class ScreenTests(SessionTest):
    def test_without_a_screen_nothing_is_drawn(self):
        self.make()
        self.assertIsNone(self.engine.skill_update)

    def test_pages_are_shown_and_taps_come_back(self):
        self.make(screen=self.device.pages.append)
        self.assistant.custom_skills = Store()
        self.assertTrue(self.engine.skill_update({"status": "open", "name": "Quiz"}, "turn"))
        self.session.tap("Quiz", {"page": 2})
        self.session.tap("Quiz", {"score": 3}, state={"round": 1})
        self.session.close_screen()
        self.session.idle()
        self.assertEqual(
            self.device.pages,
            [
                {"status": "open", "name": "Quiz"},
                {"status": "open", "name": "Quiz", "page": 2},
                {"status": "closed", "revision": 2},
            ],
        )
        self.assertEqual(self.assistant.custom_skills.taps, [("Quiz", {"score": 3}, {"round": 1}, True)])


class ActionTests(SessionTest):
    LIGHTS = {
        "name": "lights.set",
        "description": "Turn the lights on or off.",
        "arguments_schema": {
            "type": "object",
            "properties": {"on": {"type": "boolean"}},
            "required": ["on"],
            "additionalProperties": False,
        },
    }

    def test_declared_actions_are_checked_offered_and_carried_out_and_the_state_read(self):
        done = []
        self.make(
            actions=[self.LIGHTS],
            perform=lambda action, arguments: done.append((action, arguments)) or "completed",
            state=lambda: {"lights": {"on": False}},
        )
        gateway = self.engine.gateway
        self.assertIn("lights.set", CATALOG.named("device").actions, "offered to the planner")
        self.assertEqual(
            gateway.dispatch({"action": "skills.state"}),
            {"status": "completed", "state": {"lights": {"on": False}}},
        )
        self.assertEqual(
            gateway.dispatch({"action": "lights.set", "arguments": {"on": True}}), {"status": "completed"}
        )
        self.assertEqual(done, [("lights.set", {"on": True})])
        refused = gateway.dispatch({"action": "lights.set", "arguments": {"on": "yes"}})
        self.assertEqual(refused["status"], "error")
        self.assertEqual(
            gateway.dispatch({"action": "music.play", "arguments": {}}), {"status": "unavailable"}
        )
        self.assertEqual(len(done), 1)

    def test_sessions_open_together_declare_the_same_actions(self):
        perform = lambda action, arguments: "completed"  # noqa: E731
        self.make(actions=[self.LIGHTS], perform=perform)
        options = dict(asr=Recogniser([]), endpoint=(Endpoint, Rules), perform=perform)
        same = DeviceSession(ScriptedAssistant(), play=print, actions=[self.LIGHTS], **options)
        other = {**self.LIGHTS, "name": "fan.set"}
        with self.assertRaisesRegex(ValueError, "other actions="):
            DeviceSession(ScriptedAssistant(), play=print, actions=[other], **options)
        self.assertEqual(list(CATALOG.named("device").actions), ["lights.set"])
        same.close()
        self.assertIn("lights.set", CATALOG.named("device").actions, "the first session's still")
        self.session.close()
        with self.assertRaises(StopIteration):
            CATALOG.named("device")
        later = DeviceSession(ScriptedAssistant(), play=print, actions=[other], **options)
        self.addCleanup(later.close)
        self.assertEqual(list(CATALOG.named("device").actions), ["fan.set"])

    def test_without_state_or_actions(self):
        self.make()
        gateway = self.engine.gateway
        self.assertEqual(gateway.dispatch({"action": "skills.state"}), {"status": "completed", "state": {}})
        self.assertEqual(gateway.dispatch({"action": "lights.set"}), {"status": "unavailable"})


class EventTests(SessionTest):
    def test_a_refused_turn_starts_nothing_and_says_why(self):
        busy = ["Another device is talking."]
        self.make(gate=lambda trigger: busy[0])
        self.session.start_turn()
        self.session.idle()
        self.assertEqual(self.assistant.turns, [])
        self.assertIn(
            {"event": "refused", "reason": "Another device is talking.", "trigger": "button"},
            self.device.events,
        )
        busy[0] = None
        self.session.start_turn()
        self.session.idle()
        self.assertEqual(len(self.assistant.turns), 1)

    def test_a_failing_callable_does_not_stop_the_session(self):
        def broken(event):
            raise RuntimeError("boom")

        self.make(listen_ms=0)
        self.session._on_event = broken
        self.request()
        self.assertTrue(wait(self.assistant.turns[0].finished.is_set))
        self.assertIn("session.error", [event for event, _ in self.logged])


class OutputRateTests(SessionTest):
    def test_the_reply_is_resampled_to_the_device_rate(self):
        self.make(listen_ms=0, output_rate=48000)
        self.request()
        self.assertTrue(wait(self.assistant.turns[0].finished.is_set))
        self.session.idle()
        total = sum(len(pcm) for pcm in self.device.played)
        self.assertAlmostEqual(total, 10 * 320 * 3, delta=64)


if __name__ == "__main__":
    unittest.main()
