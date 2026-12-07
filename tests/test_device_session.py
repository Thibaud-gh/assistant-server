"""Whole turns through the public turn engine (assistant_server.session.DeviceSession) with
the reference device (assistant_server.devices.LocalDevice) and scripted stand-ins for
the recogniser, the end-of-speech detector and the assistant (assistant_server.testing): a
button press, speech, the session's own end of speech, the commit, the reply, the window
after it, and a follow-up handed over on the same stream.
"""

import unittest


from assistant_server.devices import LocalDevice
from assistant_server.session import Device, DeviceSession
from assistant_server.testing import (
    LOUD,
    QUIET,
    Endpoint,
    Recogniser,
    Rules,
    ScriptedAssistant as Assistant,
    Speaker,
    speech,
    wait,
)


class DeviceSessionTests(unittest.TestCase):
    def make(self, texts, listen_ms=3000):
        Endpoint.made = []
        self.speaker = Speaker()
        self.device = LocalDevice(output=self.speaker, log=lambda line: self.problems.append(line))
        self.problems, self.logged = [], []
        self.assistant = Assistant(listen_ms)
        self.asr = Recogniser(texts)
        self.session = DeviceSession(
            self.device,
            lambda event, **fields: self.logged.append(event),
            assistant=self.assistant,
            asr=self.asr,
            endpoint=(Endpoint, Rules),
        )
        # The reply's tail (no echo cancellation) is short in these tests.
        self.session.output_latency_s = 0.05
        self.device.attach(self.session)
        self.addCleanup(self.device.close)
        self.addCleanup(self.session.close_turns)

    def say(self, frames, level=LOUD, chunk=500):
        audio = speech(frames, level)
        for offset in range(0, len(audio), chunk):
            self.device.microphone(audio[offset : offset + chunk])
        self.device.idle()

    def test_the_reference_device_is_a_device(self):
        self.assertIsInstance(LocalDevice(), Device)
        caps = LocalDevice.capabilities
        self.assertEqual(
            (caps.session_endpointing, caps.continuous_capture, caps.can_pause_playback), (True, True, False)
        )

    def test_a_button_turn_a_reply_and_a_follow_up_on_the_same_stream(self):
        self.make(["What time is it?", "And tomorrow?"])
        s, device = self.session, self.device
        device.press()
        device.idle()
        self.assertEqual(self.assistant.sources, ["button"])
        first = self.assistant.turns[0]
        self.assertEqual(s.session, first.owner)
        # Speech, then a pause: the session's own end of speech, then the commit.
        self.say(30)
        self.say(12, QUIET)
        self.assertTrue(wait(first.finished.is_set), self.problems)
        self.assertEqual(device.results[0]["heard"], "What time is it?")
        self.assertEqual(device.results[0]["listen_ms"], 3000)
        self.assertIn("end_audio", first.calls)
        self.assertEqual(self.asr.turns[first.owner].finished, 30 * 320, "recognised up to the end of speech")
        self.assertEqual(len(self.speaker.frames), 10, "the reply, paced in 20 ms frames")
        # The reply drained: the window after it is open, on the same capture stream.
        self.assertTrue(wait(lambda: s.interactive_waiting))
        self.assertEqual(s.monitor_owner, first.owner)
        self.assertIsNone(s.session)
        # No echo cancellation: the reply's tail is not listened to.
        self.assertTrue(wait(lambda: not s.reply_audible()))
        # The same voice goes on: a new turn on the same stream, its first words kept.
        self.say(20)
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.problems)
        second = self.assistant.turns[1]
        self.assertEqual(self.assistant.sources, ["button", "followup"])
        self.assertIn("cancel:interactive_turn", first.calls)
        self.assertEqual(s.session, second.owner)
        self.assertEqual(s.capture_continuity.stream, first.owner, "one physical stream")
        self.assertGreaterEqual(self.asr.turns[second.owner].count, 20 * 320, "the speech before the handoff")
        self.say(12, QUIET)
        self.assertTrue(wait(second.finished.is_set), self.problems)
        self.assertEqual([r["heard"] for r in device.results], ["What time is it?", "And tomorrow?"])
        self.assertIn("capture.continued", self.logged)
        self.assertEqual(self.problems, [])

    def test_the_window_after_a_reply_closes_when_nothing_is_said(self):
        self.make(["Thanks."], listen_ms=200)
        s, device = self.session, self.device
        device.press()
        self.say(20)
        self.say(12, QUIET)
        first = self.assistant.turns[0]
        self.assertTrue(wait(first.finished.is_set))
        self.assertTrue(wait(lambda: s.interactive_waiting))
        self.assertTrue(wait(lambda: s.monitor_owner is None and not s.interactive_waiting, 3))
        # Speech now opens nothing: no trigger, no window.
        self.say(20)
        self.assertEqual(len(self.assistant.turns), 1)


if __name__ == "__main__":
    unittest.main()
