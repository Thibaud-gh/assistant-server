"""A rule's line is synthesised while the device carries out its actions, and heard once they
are confirmed: whole turns through the public Assistant and a DeviceSession, with a device
and a voice that each take a while (assistant_server.testing stand-ins otherwise)."""

from pathlib import Path
import tempfile
import threading
import time
import unittest

from assistant_server import Assistant, DeviceSession
from assistant_server.config import Config
from assistant_server.planner.actions import CATALOG, ActionSet
from assistant_server.rules import Decision
from assistant_server.services.music import ACTIONS
from assistant_server.testing import QUIET, Endpoint, Judge, Planner, Recogniser, Rules, speech, wait
from assistant_server.turn.reply import ACTION_FAILED

VOLUME = {"action": "music.volume", "arguments": {"percent": 50}}
PAUSE = {"action": "music.pause", "arguments": {}}
DEVICE_S, VOICE_S = 0.3, 0.2


class Clock:
    """When things happened, in seconds since the test began."""

    def __init__(self):
        self.zero, self.events, self.lock = time.perf_counter(), [], threading.Lock()

    def note(self, event):
        with self.lock:
            self.events.append((event, time.perf_counter() - self.zero))

    def at(self, event):
        return next(t for e, t in self.events if e == event)

    def has(self, event):
        with self.lock:
            return any(e == event for e, _ in self.events)


class Voice:
    """A voice that takes VOICE_S to make the first audio of a line."""

    def __init__(self, clock):
        self.clock, self.said = clock, []

    def chunks(self, text, cancel, on_chunk=None, owner=None, style=None):
        self.said.append(text)
        self.clock.note("synthesis.start:" + text)
        if cancel.wait(VOICE_S):
            return
        if on_chunk:
            on_chunk({"compute_ms": VOICE_S * 1000, "audio_ms": 100.0})
        yield speech(5, 40)


class Speaker:
    def __init__(self, clock):
        self.clock, self.frames = clock, 0

    def write(self, frame):
        if not self.frames:
            self.clock.note("heard")
        self.frames += 1


class Commands:
    """Device rules: "Volume five." sets the volume."""

    def classify(self, text, state):
        return Decision([VOLUME] if text == "Volume five." else [], "rule")


class Device(Assistant):
    """An assistant whose device takes DEVICE_S to confirm each action."""

    immediate_actions = frozenset({"music.volume", "music.pause"})
    status = "completed"

    def perform(self, turn, action, value, identity):
        if action == "skills.state":
            return None
        self.clock.note("action.start")
        time.sleep(DEVICE_S)
        self.clock.note("action.done")
        return {"status": self.status}

    def rule_reply(self, actions, state):
        return "Volume five."

    def lone_stop_actions(self, text, state):
        return ([PAUSE], True) if text == "Stop." else None

    def only_stop(self, text):
        return text == "Stop."


class Acting(Planner):
    """A planner whose answer carries a device action."""

    def ask(self, text, state, cancel=None, progress=None, timeout=50, effort=None, **kw):
        plan, timing = super().ask(text, state, cancel, progress, timeout, effort, **kw)
        return {**plan, "actions": [VOLUME]}, timing


class RuleLineAheadTests(unittest.TestCase):
    def setUp(self):
        before = list(CATALOG.sets)
        self.addCleanup(setattr, CATALOG, "sets", before)
        CATALOG.sets = [s for s in CATALOG.sets if s.name != "device"]
        CATALOG.register(ActionSet("device", {a["name"]: a for a in ACTIONS}))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.clock = Clock()
        self.errors, self.timelines = [], []

    def start(self, heard):
        def log(event, **fields):
            if event == "assistant.error":
                self.errors.append(fields)
            elif event == "assistant.timeline":
                self.timelines.append({row["event"]: row["ms"] for row in fields["events"]})

        self.voice = Voice(self.clock)
        self.assistant = Device(
            planner=Acting({"Louder, please, in a sentence the rules do not know.": ("Done.", False)}),
            rules=[Commands()],
            tts=self.voice,
            config=Config(self.folder),
            log=log,
        )
        self.assistant.clock = self.clock
        self.assistant.judge_factory = self.assistant.barge_judge_factory = lambda: Judge("continue")
        self.addCleanup(self.assistant.close)
        self.session = DeviceSession(
            self.assistant,
            play=Speaker(self.clock).write,
            asr=Recogniser([heard]),
            endpoint=(Endpoint, Rules),
            on_event=lambda event: None,
            log=log,
        )
        self.addCleanup(self.session.close)
        self.session.start_turn("button")
        for frames, level in ((30, 3000), (12, QUIET)):
            self.session.feed(speech(frames, level))
            self.session.idle()
        self.assertTrue(wait(lambda: self.timelines, 10), self.errors)
        self.assertEqual(self.errors, [])
        return self.timelines[0]

    def test_the_line_is_made_while_the_device_carries_the_action_out(self):
        timeline = self.start("Volume five.")
        self.assertEqual(self.voice.said, ["Volume five."])
        # The voice began before the device had confirmed, and was ready meanwhile...
        self.assertLess(self.clock.at("synthesis.start:Volume five."), self.clock.at("action.start") + 0.1)
        self.assertLess(timeline["tts.ahead"], timeline["action.start"])
        # ...but nothing was heard until the device confirmed the action, and then at once.
        self.assertTrue(wait(lambda: self.clock.has("heard"), 2))
        heard_after = self.clock.at("heard") - self.clock.at("action.done")
        self.assertGreaterEqual(heard_after, 0)
        self.assertLess(heard_after, VOICE_S / 2, "the synthesis did not start over")
        self.assertLessEqual(timeline["action.done"], timeline["tts.first_audio"])

    def test_a_failed_action_is_not_claimed(self):
        Device.status = "error"
        self.addCleanup(setattr, Device, "status", "completed")
        self.start("Volume five.")
        self.assertTrue(wait(lambda: self.voice.said[-1:] == [ACTION_FAILED], 2), self.voice.said)
        # The line was being made, then dropped: only the failure was heard.
        self.assertEqual(self.voice.said, ["Volume five.", ACTION_FAILED])
        self.assertTrue(wait(lambda: self.clock.has("synthesis.start:" + ACTION_FAILED), 2))
        self.assertGreater(self.clock.at("heard"), self.clock.at("synthesis.start:" + ACTION_FAILED))
        self.assertGreater(self.clock.at("synthesis.start:" + ACTION_FAILED), self.clock.at("action.done"))

    def test_a_lone_stop_stays_silent(self):
        timeline = self.start("Stop.")
        self.assertIn("action.done", timeline)
        self.assertNotIn("tts.request", timeline)
        self.assertNotIn("tts.ahead", timeline)
        self.assertEqual(self.voice.said, [])
        self.assertFalse(self.clock.has("heard"))

    def test_a_planner_s_reply_still_waits_for_its_actions(self):
        timeline = self.start("Louder, please, in a sentence the rules do not know.")
        self.assertEqual(self.voice.said, ["Done."])
        self.assertGreater(self.clock.at("synthesis.start:Done."), self.clock.at("action.done"))
        self.assertGreater(timeline["tts.request"], timeline["action.done"])
        self.assertNotIn("tts.ahead", timeline)


if __name__ == "__main__":
    unittest.main()
