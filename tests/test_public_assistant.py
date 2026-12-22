"""The public Assistant end to end, with only the public package and stand-in models.

A stranger's setup: assistant_server.Assistant built from a data folder, a stand-in
planner behind the built-in rules (the clock answers "What time is it?" with no
model), a stand-in voice, and a DeviceSession with no device option, the scripted
recogniser and end-of-speech detector of assistant_server.testing. A button press, a
rule's answer, a question for the planner in
the window after that reply (no button), and the planner's own question answered
on a capture the device opens for it.
"""

from pathlib import Path
import tempfile
import unittest
import uuid

from assistant_server import Assistant, DeviceSession
from assistant_server.config import Config
from assistant_server.rules import default_rules
from assistant_server.tts import TTS
from assistant_server.testing import (
    QUIET,
    Commands,
    Endpoint,
    Judge,
    Planner,
    Recogniser,
    Rules,
    Speaker,
    Voice,
    speech,
    wait,
)
from assistant_server.turn import AssistantTurn


class PublicAssistantTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.planner = Planner(
            {
                "And what should I cook tonight?": ("Pasta or soup?", True),
                "Soup.": ("Soup it is.", False),
            }
        )
        self.voice = Voice()
        self.errors, self.timelines = [], []

        def log(event, **fields):
            if event == "assistant.error":
                self.errors.append(fields)
            elif event == "assistant.timeline":
                self.timelines.append([row["event"] for row in fields["events"]])

        self.assistant = Assistant(
            planner=self.planner,
            rules=[Commands(), *default_rules()],
            tts=self.voice,
            config=Config(Path(folder.name)),
            log=log,
        )
        Endpoint.made = []
        self.speaker = Speaker()
        self.events = []
        self.session = DeviceSession(
            self.assistant,
            play=self.speaker.write,
            asr=Recogniser(["What time is it?", "And what should I cook tonight?", "Soup."]),
            endpoint=(Endpoint, Rules),
            on_event=self.events.append,
            log=log,
        )
        # Both judges are on by default; each would be a `claude` process: stand-ins here.
        self.assistant.judge_factory = self.assistant.barge_judge_factory = lambda: Judge("continue")
        self.addCleanup(self.assistant.close)
        self.addCleanup(self.session.close)

    def say(self, frames, level=3000):
        self.session.feed(speech(frames, level))
        self.session.idle()

    def ended(self):
        return [e for e in self.events if e["event"] == "turn.ended"]

    def test_both_judges_are_on_by_default(self):
        self.assertIs(Assistant.resume_judge, True)
        self.assertIs(Assistant.barge_pause, True)

    def test_the_stand_ins_are_what_the_assistant_needs(self):
        self.assertIsInstance(self.voice, TTS)
        self.assertEqual(self.assistant.rule_route("What time is it?", {}), "clock")

    def test_a_committed_request_that_takes_long_is_acknowledged_in_the_assistant_s_voice(self):
        engine, spoken = self.session.engine, []
        engine.stream_speech = lambda chunks, *args, **options: spoken.extend(chunks)
        turn = AssistantTurn(self.assistant, engine, str(uuid.uuid4()))
        turn.progress_voice.submit("Let me check.")
        turn.progress_voice.thread.join(5)
        self.assertEqual(self.voice.said, ["Let me check."])
        self.assertTrue(spoken)

    def test_a_rule_answer_then_a_question_for_the_planner_and_its_follow_up(self):
        self.session.start_turn("button")
        self.say(30)
        self.say(12, QUIET)
        self.assertTrue(wait(lambda: len(self.ended()) == 1, 10), self.errors)
        # The clock rule answered at once: the planner was never asked, and the device
        # listens on for a moment after the reply.
        self.assertEqual(self.planner.asked, [])
        self.assertTrue(self.voice.said[0].startswith("It's "), self.voice.said)
        self.assertEqual(self.ended()[0]["listen_ms"], 3000)
        self.assertTrue(wait(lambda: self.timelines, 5), self.errors)
        for mark in (
            "endpoint.proposed",
            "rule.match",
            "early.commit",
            "capture.closed",
            "tts.first_audio",
            "done",
        ):
            self.assertIn(mark, self.timelines[0])
        # In the window after the reply the same voice goes on, with no button: a new
        # request, which the planner answers with a question.
        self.assertTrue(wait(lambda: self.session.engine.interactive_waiting, 5), self.errors)
        self.say(20)
        self.say(12, QUIET)
        self.assertTrue(wait(lambda: len(self.ended()) == 2, 10), self.errors)
        self.assertEqual(self.voice.said[1], "Pasta or soup?")
        # The reply asked something: the device opens a capture for the answer.
        self.assertTrue(wait(lambda: self.session.engine.session is not None, 5), self.errors)
        self.say(20)
        self.say(12, QUIET)
        self.assertTrue(wait(lambda: len(self.ended()) == 3, 10), self.errors)
        self.assertEqual(self.voice.said[2], "Soup it is.")
        self.assertEqual(
            self.planner.asked,
            [
                ("And what should I cook tonight?", "follow_up", ["What time is it?"]),
                ("Soup.", "follow_up", ["What time is it?", "And what should I cook tonight?"]),
            ],
        )
        self.assertEqual(self.errors, [])
        history = list(self.assistant.history)
        self.assertEqual([entry["route"] for entry in history], ["planner", "planner", "planner"])
        self.assertEqual(history[-1]["reply"], "Soup it is.")
        self.assertGreater(len(self.speaker.frames), 0, "spoken through play")
        states = lambda: [e["state"] for e in self.events if e["event"] == "state"]  # noqa: E731
        self.assertTrue(wait(lambda: states()[-1] == "idle", 6), states())
        for state in ("listening", "thinking", "speaking", "idle"):
            self.assertIn(state, states())
        heard = [e["text"] for e in self.events if e["event"] == "transcript.final"]
        self.assertEqual(heard[0], "What time is it?")
        self.assertIn("listening", self.planner.events)


if __name__ == "__main__":
    unittest.main()
