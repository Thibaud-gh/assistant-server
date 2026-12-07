"""The public Assistant end to end, with only the public package and stand-in models.

A stranger's setup: assistant_server.Assistant built from a data folder, a stand-in
planner behind the built-in rules (the clock answers "What time is it?" with no
model), a stand-in voice, and the reference device (LocalDevice) on a
DeviceSession with the scripted recogniser and end-of-speech detector of
assistant_server.testing. A button press, a rule's answer, a question for the planner in
the window after that reply (no button), and the planner's own question answered
on a capture the device opens for it.
"""

from pathlib import Path
import tempfile
import unittest


from assistant_server import Assistant, DeviceSession, Trigger
from assistant_server.config import Config
from assistant_server.devices import LocalDevice
from assistant_server.rules import default_rules
from assistant_server.tts import TTS
from assistant_server.testing import (
    QUIET,
    Commands,
    Endpoint,
    Planner,
    Recogniser,
    Rules,
    Speaker,
    Voice,
    speech,
    wait,
)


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
        self.device = LocalDevice(output=self.speaker, log=self.errors.append)
        self.session = DeviceSession(
            self.device,
            log,
            assistant=self.assistant,
            asr=Recogniser(["What time is it?", "And what should I cook tonight?", "Soup."]),
            endpoint=(Endpoint, Rules),
        )
        self.device.attach(self.session)
        self.addCleanup(self.assistant.close)
        self.addCleanup(self.device.close)
        self.addCleanup(self.session.close_turns)

    def say(self, frames, level=3000):
        self.device.microphone(speech(frames, level))
        self.device.idle()

    def test_the_stand_ins_are_what_the_assistant_needs(self):
        self.assertIsInstance(self.voice, TTS)
        self.assertEqual(self.assistant.rule_route("What time is it?", {}), "clock")

    def test_a_rule_answer_then_a_question_for_the_planner_and_its_follow_up(self):
        device = self.device
        device.press(Trigger.BUTTON)
        self.say(30)
        self.say(12, QUIET)
        self.assertTrue(wait(lambda: len(device.results) == 1, 10), self.errors)
        # The clock rule answered at once: the planner was never asked, and the device
        # listens on for a moment after the reply.
        self.assertEqual(self.planner.asked, [])
        self.assertTrue(self.voice.said[0].startswith("It's "), self.voice.said)
        self.assertEqual(device.results[0]["listen_ms"], 3000)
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
        self.assertTrue(wait(lambda: self.session.interactive_waiting, 5), self.errors)
        self.say(20)
        self.say(12, QUIET)
        self.assertTrue(wait(lambda: len(device.results) == 2, 10), self.errors)
        self.assertEqual(self.voice.said[1], "Pasta or soup?")
        # The reply asked something: the device opens a capture for the answer.
        self.assertTrue(wait(lambda: self.session.session is not None, 5), self.errors)
        self.say(20)
        self.say(12, QUIET)
        self.assertTrue(wait(lambda: len(device.results) == 3, 10), self.errors)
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
        self.assertGreater(len(self.speaker.frames), 0, "spoken through the device")
        self.assertIn("listening", self.planner.events)


if __name__ == "__main__":
    unittest.main()
