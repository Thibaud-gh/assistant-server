"""The reply paused at a barge-in while a judge decides.

Speech heard while the assistant speaks its answer used to cut the answer at once. About
half of such barge-ins were noise (the request that followed was empty or junk: "um.",
a name called across the room, a hummed tune), and the answer was lost for nothing; real
ones are often short ("Seven", "Yeah. Yes.", "Open the map").

So the reply is paused, not cut: the device pauses its speaker without dropping what it
holds and the session holds the rest of the answer. The new speech is captured and
recognised as a request of its own, and a planner may start on it at its end of speech as
usual, but nothing of it is committed before a verdict. A judge (resume.Judge with its own
wording, PROMPT below) is asked once: at the new request's first end of speech, or AFTER_S
after the pause with none.

- "ignore": the reply resumes where it paused and the new request is dropped.
- "continue": the reply stops for good (as a plain barge-in does) and the new request is
  planned and answered as usual.

A judge that fails, says something else, or is later than resume.TIMEOUT_S counts as
"continue", which is how a barge-in behaves without a judge; and a pause never lasts beyond
CAP_S, after which it is "continue" too. Nothing heard at the end of speech (an empty
transcript) is "ignore" without asking. A device that cannot pause its speaker gets the
plain barge-in (the session decides).
"""

import json
import threading
import time

from . import resume
from .. import wording

# With no end of speech this long after the pause, the words heard so far are judged.
AFTER_S = resume.AFTER_S
# A pause never lasts longer: the judge is asked AFTER_S after it at the latest and
# gives up after resume.TIMEOUT_S; one second more is the margin.
CAP_S = resume.AFTER_S + resume.TIMEOUT_S + 1.0

PROMPT = """You help a voice assistant decide one thing.

The assistant was speaking its answer aloud when its microphones picked up sound, and it paused in the middle of its answer. You get the request it was answering, what it was saying, what the speech recogniser heard over it, and whether that sound has stopped.

The question: does the person want something from the assistant that its answer does not already give?
- "continue": yes. Words meant for the assistant that need a new reply: an answer to a question it asked (even one word, a number, "yes"), a different request, a correction, an addition, "stop", "wait", "no", or anything else said to it that changes what it should do, however short.
- "ignore": no. It should go on with its answer. A noise or a stray sound; nothing recognisable; a filler alone ("um"); other people or a television talking; the person talking to someone else or calling someone; the assistant's own voice coming back; the same request said again; chatter not meant for it.

Two cases are common:
- The assistant's own voice coming back through its microphones. Compare what was heard with what it was saying: words that match part of its answer, most often its first words or the words it was saying at that moment, are its own voice, even when the recogniser garbled them or cut them short (heard "Huh, it's not" while it was saying "Ha, it's not quite..."). That is "ignore".
- The person saying the same request again, often while it is starting to answer, unsure they were heard ("open the map" again, or just "opening", while it says "Here's your map!"). The answer under way already serves that request, so it goes on: "ignore". Only a request that differs in what it asks for (another thing to open, another place, a change) is "continue".

Otherwise, someone who interrupts the assistant is usually reacting to that request or to the answer: correcting it ("no, I meant..."), adding to it, answering its question, or stopping it. Speech connected to the request or the answer points to "continue"; speech unrelated to both is more likely someone talking to someone else.

The recogniser makes many mistakes on short sounds heard over the assistant's own voice; compare meaning, not spelling. A voice check may say whether the sound resembles the person who made the request; it is often wrong for short sounds and for children, so use it as a hint only.

Give your best guess. Answer with one word, "continue" or "ignore", and nothing else."""


def question(reply, spoken_s, heard, seconds, ended=True, voice=None, request=None):
    lines = ["The request it was answering: " + json.dumps(request)] if request else []
    lines.append("What the assistant was saying: " + json.dumps(reply or ""))
    if spoken_s is not None:
        lines.append("It had been speaking for about %.0f seconds when it paused." % max(1, spoken_s))
    lines += [
        "Heard over it, %.0f seconds after the sound started: %s" % (max(1, seconds), json.dumps(heard)),
        "The sound has stopped." if ended else "The sound is still going on.",
    ]
    if voice:
        lines.append("Voice check: the new sound " + voice + ".")
    return "\n".join(lines)


def mark(turn, event, **values):
    """A line in a turn's timeline (AssistantTurn.mark), when it keeps one."""
    method = getattr(turn, "mark", None)
    if callable(method):
        method(event, **values)


def new_judge(assistant):
    """A judge process for a barge-in, started now (it answers fast about 2 s later): the
    assistant's `barge_judge_factory`, or a resume.Judge with this wording."""
    factory = getattr(assistant, "barge_judge_factory", None)
    if factory is not None:
        return factory()
    return resume.Judge(prompt=wording.apply(PROMPT), model=assistant.judge_model)


class Barge:
    """One paused reply. The session calls `start` once the reply is held, `attach` when
    the request heard over it begins, and `abandon` when something else ends the pause;
    that request calls `heard` at its end of speech and `wait` before it commits.
    `settle(barge, verdict, why)` is called exactly once, then `decided` is set."""

    def __init__(
        self,
        owner,
        turn,
        reply,
        settle,
        log,
        judge=None,
        factory=None,
        voice=None,
        spoken_s=None,
        request=None,
    ):
        self.owner, self.turn, self.reply = owner, turn, reply or ""
        self.request = request or ""  # what the reply answers: an interruption is usually about it
        self.settle, self.log = settle, log
        self.judge, self.factory = judge, factory
        self.voice, self.spoken_s = voice, spoken_s
        self.next = self.next_turn = None
        self.words = lambda: ""
        self.lock = threading.Lock()
        # Set when the reply may go on: resumed, or stopped for good.
        self.released = threading.Event()
        # Set once the verdict has been acted on (the session's settle returned).
        self.decided = threading.Event()
        self.verdict = self.why = None
        self.asked = None
        self.at = time.monotonic()
        self.timers = []

    def start(self):
        judge = None
        if self.judge is None and self.factory is not None and self.verdict is None:
            try:
                judge = self.factory()
            except Exception as error:
                self.log(
                    "barge.error", session=self.owner, error=type(error).__name__, detail=str(error)[:200]
                )
        with self.lock:
            decided = self.verdict is not None
            if judge is not None and not decided:
                self.judge = judge
        if decided:
            # Something ended the pause before it had started (a wake word): no question.
            if judge is not None:
                judge.close()
            return
        for seconds, action in ((AFTER_S, self._no_end), (CAP_S, self._cap)):
            timer = threading.Timer(seconds, action)
            timer.daemon = True
            timer.start()
            self.timers.append(timer)

    def paused_ms(self):
        return round((time.monotonic() - self.at) * 1000)

    def attach(self, owner, turn, words):
        """The request heard over the reply: its owner, its turn, and what it has heard so far."""
        with self.lock:
            self.next, self.next_turn, self.words = owner, turn, words

    def heard(self, text, ended=True):
        """The request heard over the reply has an end of speech, with these words."""
        with self.lock:
            if self.verdict is not None or self.asked is not None:
                return
            if not (text or "").strip():
                self.asked = {"text": "", "ended": ended}
                empty = True
            else:
                empty = False
        if empty:
            # Nothing recognisable: no question. Off the caller's thread, which may hold its turn's lock.
            threading.Thread(target=self._decide, args=("ignore", None, "nothing_heard"), daemon=True).start()
            return
        self._ask(text, ended)

    def _no_end(self):
        with self.lock:
            waiting = self.verdict is None and self.asked is None
            attached = self.next is not None
        if not waiting:
            return
        if not attached:
            # The device never began the request heard over the reply: the reply stops.
            self._decide("continue", None, "no_handoff")
            return
        try:
            words = self.words() or ""
        except Exception:
            words = ""
        self.heard(words, ended=False)

    def _cap(self):
        self._decide("continue", None, "cap")

    def _ask(self, text, ended):
        with self.lock:
            if self.verdict is not None or self.asked is not None:
                return
            self.asked = {"text": text, "ended": ended}
            judge, self.judge = self.judge, None
        seconds = time.monotonic() - self.at
        asked = question(self.reply, self.spoken_s, text, seconds, ended, self.voice, self.request)
        mark(self.turn, "barge.asked", ended=ended, heard=text[:200])

        def work():
            try:
                if judge is None:
                    raise RuntimeError("no judge process")
                verdict, took = judge.ask(asked)
                error = None
            except Exception as failure:  # a judge that fails: the reply stops, as without a judge
                verdict, took, error = (
                    "continue",
                    None,
                    "%s: %s" % (type(failure).__name__, str(failure)[:160]),
                )
            self._decide(verdict, took, "judge", error)

        threading.Thread(target=work, name="barge-judge", daemon=True).start()

    def abandon(self, why, verdict="continue"):
        """Something else ends the pause (a new wake word, the request cancelled, the
        connection lost): acted on now, on this thread. False when already decided."""
        return self._decide(verdict, None, why)

    def _decide(self, verdict, took, why, error=None):
        with self.lock:
            if self.verdict is not None:
                late = True
            else:
                late = False
                # Only "ignore" resumes the reply; anything else a judge says stops it.
                self.verdict = "ignore" if verdict == "ignore" else "continue"
                self.why = why
                spare, self.judge = self.judge, None
            asked = self.asked or {}
        if late:
            if why == "judge":
                self.log("barge.verdict", session=self.owner, verdict=verdict, took_ms=took, late=True)
            return False
        for timer in self.timers:
            timer.cancel()
        if spare is not None:
            spare.close()
        self.log(
            "barge.verdict",
            session=self.owner,
            next_session=self.next,
            verdict=self.verdict,
            said=verdict if verdict != self.verdict else None,
            took_ms=took,
            why=why,
            error=error,
            ended=asked.get("ended"),
            heard=(asked.get("text") or "")[:240],
            paused_ms=self.paused_ms(),
        )
        for turn in (self.turn, self.next_turn):
            mark(turn, "barge.verdict", verdict=self.verdict, took_ms=took, why=why)
        try:
            self.settle(self, self.verdict, why)
        finally:
            self.released.set()
            self.decided.set()
        return True

    def wait(self, cancelled):
        """Block until the verdict has been acted on; the verdict, or None when cancelled first."""
        while not self.decided.wait(0.01):
            if cancelled.is_set():
                return None
        return self.verdict
