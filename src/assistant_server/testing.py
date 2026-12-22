"""Stand-ins for testing a device, an assistant or a whole turn without any model.

Loud frames are speech and quiet frames are silence; the recogniser hears the words
scripted for each turn; the planner answers from a script; the voice is a short tone.

    from assistant_server.session import DeviceSession
    from assistant_server.testing import QUIET, Endpoint, Recogniser, Rules, Speaker, speech, wait

    speaker = Speaker()
    session = DeviceSession(assistant, play=speaker.write, asr=Recogniser(["What time is it?"]),
                            endpoint=(Endpoint, Rules))
    session.start_turn()
    session.feed(speech(30))           # 0.6 s of speech
    session.feed(speech(12, QUIET))    # then a pause: the end of speech
"""

from dataclasses import dataclass
import threading
import time

import numpy as np

from .rules import Decision

LOUD, QUIET = 3000, 0


def speech(frames, level=LOUD):
    """`frames` 20 ms frames (320 samples) at a constant level: speech when loud."""
    return np.full(320 * frames, level, dtype=np.int16)


def wait(condition, seconds=5.0):
    """Whether `condition()` became true within `seconds`."""
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


@dataclass(frozen=True)
class Rules:
    """The resume rules' fields the session reads."""

    speaker: float = 0.3
    speaker_precommit: float = 0.3


class Endpoint:
    """A stand-in for the end-of-speech and resume detector: loud frames are speech. While
    a capture is open, 8 quiet frames after speech propose its end; when listening after
    a reply, 5 frames of speech are the same speaker going on."""

    made = []

    def __init__(self, models, callback, trace=None, rules=None, monitor=False, quiet=False, **options):
        self.callback, self.rules, self.monitor, self.quiet = callback, rules or Rules(), monitor, quiet
        self.who = None
        self.samples = self.voiced = self.silent = 0
        self.onset = None
        self.proposed = self.resumed = self.closed = False
        self.signals = []
        Endpoint.made.append(self)

    def feed(self, frame):
        loud = float(np.sqrt(np.mean(np.asarray(frame, dtype=np.float64) ** 2))) > 1000
        if loud:
            if self.onset is None:
                self.onset = self.samples
            self.voiced += 1
            self.silent = 0
        else:
            self.silent += 1
        self.samples += len(frame)
        if self.closed:
            return
        if self.monitor and self.quiet:
            if self.voiced >= 5 and not self.resumed:
                self.resumed = True
                self.callback(
                    "resume",
                    {
                        "start_samples": self.onset,
                        "reason": "verified",
                        "speaker_similarity": 0.9,
                        "confirmation_ms": 1.0,
                    },
                )
        elif self.voiced and self.silent >= 8 and not self.proposed:
            self.proposed = True
            self.callback("endpoint", {"stream_samples": self.samples - self.silent * 320})

    def playback(self, playing):
        self.signals.append("playback.start" if playing else "playback.end")

    def words(self, sample, count):
        self.signals.append("words")

    def device_score(self, sample, probability):
        self.signals.append(("score", sample, probability))

    def committed(self):
        self.signals.append("committed")

    def close(self):
        self.closed = True

    def speaker(self):
        return None

    def speaker_reference(self):
        return np.array([1.0, 0.0], dtype=np.float32)

    def heard(self):
        return self.voiced or None

    def cross_talk(self):
        return False

    def likeness(self, vector):
        return None


class Recogniser:
    """Hears the words scripted for each turn, in order, once its audio is complete."""

    primary = "qwen"

    def __init__(self, texts):
        self.texts = list(texts)
        self.turns = {}

    def begin(self, owner, publish, complete):
        turn = self.turns[owner] = AsrTurn(owner, publish, complete, self.texts.pop(0) if self.texts else "")
        return turn

    def cancel(self, owner):
        if owner in self.turns:
            self.turns[owner].cancelled = True


class AsrTurn:
    def __init__(self, owner, publish, complete, text):
        self.owner, self.publish, self.complete, self.text = owner, publish, complete, text
        self.count = 0
        self.condition = threading.Condition()
        self.cancelled = False
        self.finished = None

    def feed(self, frame):
        with self.condition:
            self.count += len(frame)

    def hypothesis(self, samples, final=False):
        return {"model": "qwen", "text": self.text, "final": final, "error": False, "audio_samples": samples}

    def request_snapshot(self, revision, target, force=False, limit=None):
        data = dict(self.hypothesis(target), endpoint_revision=revision)
        threading.Thread(target=self.publish, args=(data,), daemon=True).start()

    def finish(self, limit=None):
        self.finished = limit

        def final():
            self.publish(self.hypothesis(limit or self.count, final=True))
            self.complete(self.owner)

        threading.Thread(target=final, daemon=True).start()


class ScriptedTurn:
    """A scripted assistant turn: at the end of speech it confirms the words, commits,
    speaks a short reply (offering the window after it) and ends."""

    def __init__(self, assistant, session, owner):
        self.assistant, self.session, self.owner = assistant, session, owner
        self.accepted = None
        self.metrics = {}
        self.finished = threading.Event()
        self.cancelled = threading.Event()
        self.heard = None
        self.revision = 0
        self.calls = []
        # A reply paused at a barge-in (judges.barge.Barge), when this turn is the request
        # heard over it.
        self.barge = None

    def endpoint(self):
        self.revision += 1
        self.calls.append("endpoint")
        threading.Thread(target=self.answer, daemon=True).start()
        return self.revision

    def answer(self):
        try:
            self._answer()
        except (OSError, RuntimeError):
            # The test ended (the session closed) or the turn was superseded.
            self.finished.set()

    def _answer(self):
        session = self.session
        session.refresh_input(self.owner, self.revision)
        deadline = time.monotonic() + 3
        while self.heard is None and time.monotonic() < deadline:
            time.sleep(0.005)
        if self.barge is not None:
            # Heard over a paused reply: nothing is committed before the judge's verdict.
            self.barge.heard(self.heard or "")
            if self.barge.wait(self.cancelled) != "continue":
                self.finished.set()
                return
        session.commit_input(self.owner, self.cancelled)
        listen = self.assistant.listen_ms
        reply = iter([speech(self.assistant.reply_frames, 50)])
        session.stream_speech(reply, self.owner, self.cancelled, listen_ms=listen)
        session.event(
            "assistant.done",
            {"session": self.owner, "heard": self.heard, "listen_ms": listen},
            owner=self.owner,
        )
        self.finished.set()

    def carries(self, reason):
        """Whether this request would go on in the next turn (never, for a scripted one)."""
        return False

    def result(self, data):
        self.heard = data["text"]

    def second_hearing(self, model, text, final=False):
        pass

    def end_audio(self):
        self.calls.append("end_audio")

    def resume(self, reason="speech_resumed", voice=None):
        self.calls.append("resume")

    def signal(self, *args, **kwargs):
        pass

    def cancel(self, reason="cancelled"):
        self.calls.append("cancel:" + reason)
        self.cancelled.set()
        self.finished.set()


class ScriptedAssistant:
    """Stands in for assistant_server.Assistant: every turn is a ScriptedTurn. `turns` and `sources` (how each capture began) record what happened."""

    # The judge of a reply paused at a barge-in: a callable giving a judge (see Judge).
    barge_judge_factory = None

    def __init__(self, listen_ms=3000, reply_frames=10):
        self.listen_ms = listen_ms
        self.reply_frames = reply_frames  # the reply's length in 20 ms frames
        self.turns = []
        self.sources = []

    def begin(self, session, owner):
        self.sources.append(session.capture_source)
        self.turns.append(ScriptedTurn(self, session, owner))
        return self.turns[-1]


class Judge:
    """Stands in for a judge process (Assistant.judge_factory, barge_judge_factory): answers
    every question with `verdict`, once `hold` (a threading.Event, when given) is set."""

    def __init__(self, verdict="ignore", hold=None):
        self.verdict, self.hold = verdict, hold
        self.asked = []
        self.closed = False

    def ask(self, question):
        self.asked.append(question)
        if self.hold is not None:
            self.hold.wait(10)
        return self.verdict, 1.0

    def close(self):
        self.closed = True


class Speaker:
    """A device's speaker that keeps the frames written to it."""

    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)


class Planner:
    """Stands in for a cloud planner: answers each request from its script,
    {text: (speech, follow_up)}."""

    model, effort, label = "stand-in", "medium", "Stand-in"

    def __init__(self, answers):
        self.answers = dict(answers)
        self.asked = []
        self.events = []

    def start(self):
        pass

    def close(self):
        pass

    def invalidate(self):
        pass

    def listening(self, **expected):
        self.events.append("listening")

    def idle(self):
        self.events.append("idle")

    def ask(self, text, state, cancel=None, progress=None, timeout=50, effort=None, **kw):
        self.asked.append(
            (text, state["capture"]["began"], [e["request"] for e in state["recent_interactions"]])
        )
        speech, follow_up = self.answers[text]
        return {"speech": speech, "actions": [], "memory_updates": [], "follow_up": follow_up}, {}


class Voice:
    """Stands in for a voice (tts.TTS): a short tone per sentence."""

    def __init__(self):
        self.said = []

    def chunks(self, text, cancel, on_chunk=None, owner=None, style=None):
        self.said.append(text)
        if on_chunk:
            on_chunk({"compute_ms": 1.0, "audio_ms": 100.0})
        yield np.full(320 * 5, 40, dtype=np.int16)


class Commands:
    """Device rules: none of these requests is a device command."""

    def classify(self, text, state):
        return Decision(duration_ms=0)
