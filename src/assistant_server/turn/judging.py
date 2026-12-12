"""`ResumeJudging`: whether more sound adds to a request whose plan is already in the making.

When the speaker seems to go on (a resume) after the end of speech was proposed, the plan
in the making is set aside instead of cancelled (`set_aside`), and a judge (an
Assistant.make_judge process, or a rule of Assistant.judge_rules for what code can decide)
is asked whether the new sound adds to the request: at the next end of speech, or after
judge_rules.AFTER_S of sound with no end (up to judge_rules.ROUNDS times). "ignore" takes
the first plan back as the answer (`keep_first`); "continue" lets the longer request be
planned. A plan that becomes ready while the judge decides waits for the verdict (`wait`).
Once the primary recogniser's final has come, no more sound is judged: what is still judged
is settled on the final words (`final`), so that no plan waits for a question never asked.

The judging belongs to one SpeculativeTurn and works under the turn's lock: the methods
said to be "called with the lock held" expect it, the others take it. It reads and
changes the turn's attempts (active, candidate_text, invalidations) as the turn did.

State: `base` is the plan set aside and what was asked about it (None while nothing is
judged); `kept_first` whether a verdict went back to it; `judge_ready` a judge process
started with the first plan, or left unused when a round of judging ended (`park`), so that
the next round's first question finds it warm; `judged_key` the
words the last verdict was about. In `base`, "asked" is the question whose verdict is on its
way (None once that verdict is used) and "ignored" the words its last verdict said to ignore.
"""

import threading
import time

from ..planner.contract import Cancelled
from .text import transcript_key


class ResumeJudging:
    def __init__(self, turn):
        self.turn = turn
        self.base = None
        self.kept_first = False
        self.judge_ready = None
        self.judged_key = None
        # The main recogniser's latest hearing and how likely it found each of its words:
        # (text, [probability or None per word]), the probabilities None when it cannot tell.
        self.latest = None

    def heard(self, text, confidence):
        """A hearing of the main recogniser came (called with the lock held). Its words'
        probabilities come with it, computed while it was written, so the judge is told the
        recogniser's doubt without waiting for anything."""
        self.latest = (text, confidence)

    def confidence(self, text):
        """How likely the recogniser found each word of `text` (text.split()), when `text` is
        its latest hearing; words in front of it that it did not write this time (a carried
        first part) are None. None when not known."""
        if self.latest is None or self.latest[0] != text or self.latest[1] is None:
            return None
        known, count = list(self.latest[1]), len(text.split())
        if len(known) > count or all(p is None for p in known):
            return None
        return [None] * (count - len(known)) + known

    def close(self, reason="superseded"):
        """The turn has its answer or is over: no more judging, and the warm process goes.
        Called with the lock held."""
        self.end(reason)
        self.drop_ready()

    def is_first(self, text):
        """Whether `text` is the words of the plan set aside."""
        return self.base is not None and transcript_key(text) == transcript_key(self.base["text"])

    def awaits(self, text):
        """Whether a plan for `text` is kept and waits for its verdict."""
        return (
            self.base is not None
            and self.base.get("pending") is not None
            and transcript_key(text) == transcript_key(self.base["pending"]["text"])
        )

    def set_aside(self, voice):
        """More sound reopened the request. Keep the plan in the making instead of
        cancelling it, and have a judge say whether the sound adds anything
        (Assistant.judge_rules). Returns whether the active plan was kept."""
        turn = self.turn
        if not self.enabled():
            return False
        kept = False
        if self.base is None:
            child = turn.active
            if (
                child is None
                or child.cancelled.is_set()
                or child.commit.is_set()
                or getattr(child, "early", False)
                or not turn.candidate_text.strip()
            ):
                return False
            self.base = {
                "child": child,
                "text": turn.candidate_text,
                "release": threading.Event(),
                "token": 0,
                "round": 0,
                "timer": None,
                "judge": None,
            }
            # Not cancelled: it goes on being prepared, and waits at its end (`_ready`).
            turn.active = None
            kept = True
            turn.mark("judge.first_plan_kept", text=turn.candidate_text[:200])
        elif turn.active is self.base["child"]:
            # A verdict had gone back to the first plan and more sound came: judged again.
            turn.active = None
            kept = True
        elif (
            turn.active is not None
            and self.base.get("pending") is None
            and (self.base.get("asked") or {}).get("child") is turn.active
        ):
            # The newer plan's verdict is still on its way: the plan is kept until it comes.
            # A "continue" then makes it the plan later words are compared with (a confirmed
            # plan plays the first plan's part). Without this a late "continue" was dropped,
            # the plan with it cancelled, and the same words judged again against the first.
            self.base["pending"] = {
                "child": turn.active,
                "text": turn.candidate_text,
                "token": self.base["asked"]["token"],
            }
            turn.mark("judge.verdict_awaited", text=turn.candidate_text[:200])
            turn.active = None
            kept = True
        base = self.base
        base.update(at=time.perf_counter(), voice=voice, round=0)
        base["token"] += 1  # a verdict still on its way is about older words
        self.kept_first = False
        self.warm(base)
        self.timer(turn.assistant.judge_rules.AFTER_S)
        return kept

    def enabled(self):
        """Whether the judge of resumes is on (Assistant.resume_judge)."""
        turn = self.turn
        return getattr(turn.assistant, "resume_judge", False) in (True, "on")

    def warm(self, base):
        """Start the judge's process ahead of its question."""
        turn = self.turn
        if base.get("judge") is not None:
            return
        if self.judge_ready is not None:
            base["judge"], self.judge_ready = self.judge_ready, None
            return
        try:
            base["judge"] = turn.assistant.make_judge()
        except Exception as error:
            turn.assistant.log(
                "judge.error", session=turn.owner, error=type(error).__name__, detail=str(error)[:200]
            )

    def start_early(self):
        """The first plan starts: a judge process starts with it, so that a resume's first
        question finds one a few seconds old (a fresh one takes about 2 s to answer fast;
        questions on processes 0.2 to 1.8 s old took 1.2 to 4 s)."""
        if self.judge_ready is not None or not self.enabled():
            return
        holder = {}
        self.warm(holder)
        self.judge_ready = holder.get("judge")

    def ask_unheard(self, child):
        """The plan the judge went back to is ready, and words heard since its last verdict
        were never judged: they are judged now, on what is heard so far, instead of waiting
        for an end of speech or the 3 s timer. The plan waits for that verdict
        only; returns whether a question was asked. After the final no word is new: what it
        said was settled then (`final`)."""
        turn = self.turn
        with turn.lock:
            heard = turn.latest_text or ""
            if (
                not self.kept_first
                or turn.active is not child
                or child.commit.is_set()
                or turn.cancelled.is_set()
                or turn.accepted is not None
                or turn.final_received
                or not heard.strip()
                or transcript_key(heard) in (transcript_key(turn.candidate_text), self.judged_key)
                or not self.set_aside(None)
            ):
                return False
            turn.mark("judge.asked_when_ready", now=heard[:200])
            self.ask(heard, ended=turn.waiting)
            return True

    def park(self, base):
        """A round of judging ends (a verdict, or the first plan's words again) but the turn
        listens on: its unused process waits for the next round's first question instead
        of going. Closed here, the next resume started a new one, often asked within a
        second (on 12 Dec 2026 one was asked 8 ms after it started, and timed out). Once
        no sound can reopen the turn, it goes; the turn's end (`close`) or its final
        (`final`) ends one still waiting. Called with the lock held."""
        turn = self.turn
        judge, base["judge"] = base.get("judge"), None
        if judge is None:
            return
        listening = not (
            turn.final_received
            or turn.audio_end is not None
            or turn.accepted is not None
            or turn.cancelled.is_set()
        )
        if listening and self.judge_ready is None:
            self.judge_ready = judge
        else:
            judge.close()

    def drop_ready(self):
        """The turn has its answer or is over: the waiting judge process goes."""
        ready, self.judge_ready = self.judge_ready, None
        if ready is not None:
            ready.close()

    def timer(self, seconds):
        """(Re)start, or with None stop, the wait after which sound with no end is judged."""
        base = self.base
        if base is None:
            return
        if base.get("timer") is not None:
            base["timer"].cancel()
            base["timer"] = None
        if seconds is not None:
            base["timer"] = threading.Timer(seconds, self._no_end, args=(base, base["token"]))
            base["timer"].daemon = True
            base["timer"].start()

    def _no_end(self, base, token):
        turn = self.turn
        with turn.lock:
            if (
                self.base is not base
                or base["token"] != token
                or base.get("pending") is not None
                or turn.waiting
                or turn.cancelled.is_set()
                or turn.accepted is not None
                or turn.audio_end is not None
            ):
                return
            base["round"] += 1
            self.ask(turn.latest_text or base["text"], ended=False)

    def ask(self, text, ended):
        """Ask whether `text` adds to the first plan's request; the verdict comes back in
        `_verdict`. Called with the lock held."""
        turn = self.turn
        judge_rules = turn.assistant.judge_rules
        base = self.base
        base["token"] += 1
        token = base["token"]
        base["asked"] = {
            "token": token,
            "child": turn.active if ended else None,
            "key": transcript_key(text),
            "ended": ended,
        }
        # What code can decide is decided here, the judge not asked (judge_rules.rule): a
        # first hearing of only the wake word or noise.
        verdict, why = judge_rules.rule(base["text"], text)
        if verdict is not None:
            turn.mark("judge.rule", verdict=verdict, why=why, ended=ended, now=text[:200])
            threading.Thread(
                target=self._verdict,
                args=(base, token, verdict, 0, text, ended, None, why),
                name="resume-judge",
                daemon=True,
            ).start()
            return
        self.warm(base)
        judge, base["judge"] = base.get("judge"), None
        # A spare, for the question that may follow (the words change, the sound goes on).
        self.warm(base)
        seconds = time.perf_counter() - base["at"]
        asking = (base["text"], text, seconds, base.get("voice"), ended)
        confidence = self.confidence(text)
        # Unknown doubt: the question exactly as before the recogniser's doubt was told.
        if confidence is None:
            asked = judge_rules.question(*asking)
        else:
            asked = judge_rules.question(*asking, confidence=confidence)
        # How old the process is: one younger than about a second answers later.
        started = getattr(judge, "started", None)
        turn.mark(
            "judge.asked",
            ended=ended,
            round=base["round"],
            now=text[:200],
            doubt=confidence is not None,
            process_ms=None if started is None else round((time.monotonic() - started) * 1000),
        )

        def work():
            try:
                if judge is None:
                    raise RuntimeError("no judge process")
                verdict, took = judge.ask(asked)
                error = None
            except Exception as failure:  # a judge that fails changes nothing: as before it existed
                verdict, took, error = (
                    "continue",
                    None,
                    "%s: %s" % (type(failure).__name__, str(failure)[:160]),
                )
            self._verdict(base, token, verdict, took, text, ended, error)

        threading.Thread(target=work, name="resume-judge", daemon=True).start()

    def _verdict(self, base, token, verdict, took, text, ended, error=None, rule=None):
        turn = self.turn
        judge_rules = turn.assistant.judge_rules
        with turn.lock:
            pending = base.get("pending")
            awaited = (
                pending is not None
                and pending["token"] == token
                and self.base is base
                and not turn.cancelled.is_set()
                and turn.accepted is None
            )
            stale = not awaited and (
                self.base is not base
                or base["token"] != token
                or turn.cancelled.is_set()
                or turn.accepted is not None
            )
            turn.assistant.log(
                "judge.verdict",
                session=turn.owner,
                verdict=verdict,
                took_ms=took,
                ended=ended,
                round=base["round"],
                stale=stale,
                error=error,
                first=base["text"][:160],
                now=text[:240],
                awaited=awaited,
                rule=rule,
            )
            if stale:
                return
            self.judged_key = transcript_key(text)
            base["asked"] = None
            base["ignored"] = transcript_key(text) if verdict == "ignore" else None
            if awaited:
                turn.mark("judge.verdict", verdict=verdict, took_ms=took, ended=ended, awaited=True)
                turn.metrics.setdefault("resume_judge", []).append(
                    {"verdict": verdict, "took_ms": took, "ended": ended, "awaited": True, "rule": rule}
                )
                self._settle_awaited(base, pending, verdict)
                return
            turn.mark("judge.verdict", verdict=verdict, took_ms=took, ended=ended)
            turn.metrics.setdefault("resume_judge", []).append(
                {"verdict": verdict, "took_ms": took, "ended": ended, "rule": rule}
            )
            if verdict == "ignore":
                self.keep_first("judge")
            elif ended:
                # The longer request is the request: the first plan goes, the second is on its way.
                self.end("judge_continued")
                turn.invalidations += 1
            elif base["round"] < judge_rules.ROUNDS:
                # Keep listening, and look again if the sound goes on with no end.
                self.warm(base)
                self.timer(judge_rules.AFTER_S)

    def _settle_awaited(self, base, pending, verdict):
        """The verdict on a plan kept through more sound has come. "continue": that plan
        becomes the one later words are compared with, and the first is dropped;
        "ignore": it goes. Then what is heard now is looked at. Called with the lock held."""
        turn = self.turn
        base["pending"] = None
        if verdict == "ignore":
            pending["child"].cancel("first_plan_kept")
            turn.invalidations += 1
        else:
            old = base["child"]
            base["child"], base["text"] = pending["child"], pending["text"]
            if old is not turn.accepted:
                old.cancel("judge_continued")
                turn.invalidations += 1
            turn.mark("judge.rebased", text=pending["text"][:200])
        if turn.final_received:
            # The final came while this verdict was on its way: its words are settled now.
            self.final(turn.candidate_text)
        elif turn.active is not None and not turn.active.commit.is_set():
            if self.known(turn.candidate_text):
                self.keep_first(self.known(turn.candidate_text))
            else:
                self.ask(turn.candidate_text, ended=True)
        elif turn.waiting and turn.latest_text:
            if self.known(turn.latest_text):
                self.keep_first(self.known(turn.latest_text))
            else:
                turn._start(turn.latest_text)
        else:
            # Before the final (it settles the words then: `final`), or while the sound goes on.
            self.timer(turn.assistant.judge_rules.AFTER_S)

    def known(self, text):
        """Why `text` needs no judge: it is the first plan's words ("same_words"), or the words
        the last verdict said to ignore ("judge"). None when it must be asked about."""
        if self.is_first(text):
            return "same_words"
        if transcript_key(text) == self.base.get("ignored"):
            return "judge"
        return None

    def final(self, text):
        """The primary recogniser's first final committed a plan for `text`, and no more sound
        comes: no timer or end of speech will ask again, so a plan still set aside is settled
        on these words now. Code takes the first plan back when it knows the answer (`known`);
        otherwise the committed plan gets its own verdict, asked as at an end of speech. A
        verdict already awaited for a kept plan is let come (`_settle_awaited` calls this
        again). No sound is judged after it, so a process kept for a next round goes.
        Called with the lock held."""
        if self.base is not None:
            why = self.known(text)
            if why:
                self.keep_first(why)
            elif self.base.get("pending") is None:
                self.attempt(self.turn.active, text, first=False)
        self.drop_ready()

    def end(self, reason="superseded"):
        """No more judging on this plan: its timer and a plan still set aside (unless it is
        the one answering) go, its spare process waits for a next round (`park`). Called
        with the lock held."""
        turn = self.turn
        base, self.base = self.base, None
        if base is None:
            return
        if base.get("timer") is not None:
            base["timer"].cancel()
        self.park(base)
        if base["child"] is not turn.accepted and base["child"] is not turn.active:
            base["child"].cancel(reason)
        pending = base.get("pending")
        if pending and pending["child"] is not turn.accepted and pending["child"] is not turn.active:
            pending["child"].cancel(reason)

    def wait(self, child):
        """A plan is ready while a judge is still deciding. The first plan, set aside,
        waits to be taken back; a later plan waits until the first is dropped (it is
        cancelled itself if the first is kept). The judge answers or gives up within
        its own time limit."""
        turn = self.turn
        base = self.base
        if base is None:
            return
        if base["child"] is child:
            turn.mark("judge.first_plan_ready")
            while not base["release"].wait(0.01):
                if child.cancelled.is_set() or turn.cancelled.is_set():
                    raise Cancelled()
            return
        turn.mark("judge.later_plan_ready")
        while self.base is base:
            if child.cancelled.is_set() or turn.cancelled.is_set():
                raise Cancelled()
            time.sleep(0.01)

    def keep_first(self, why):
        """Nothing new was added: the first plan is the answer again. Called with the lock held."""
        turn = self.turn
        base, self.base = self.base, None
        if base.get("timer") is not None:
            base["timer"].cancel()
        self.park(base)
        child = base["child"]
        if turn.active is not None and turn.active is not child:
            turn._invalidate("first_plan_kept")
        pending = base.get("pending")
        if pending and pending["child"] is not child:
            pending["child"].cancel("first_plan_kept")
        self.kept_first = True
        turn.mark("judge.first_plan_used", why=why)
        if child.cancelled.is_set() or (child.thread is not None and not child.thread.is_alive()):
            # The first plan ended meanwhile (it failed, or was cut): made again from its words.
            turn._start(base["text"])
            return
        turn.active = child
        turn.thread = child.thread
        turn.candidate_text = base["text"]
        turn.metrics["resume_judge_kept_first"] = why
        turn.signal("endpoint", "Nothing new · answering the first request", state="active")
        base["release"].set()

    def holds(self, child):
        """Whether the judge holds this plan, set aside by more speech (`_set_aside`)."""
        base = self.base
        return base is not None and (
            base["child"] is child or (base.get("pending") or {}).get("child") is child
        )

    def attempt(self, child, text, first):
        """A new attempt (not a committed one; the final's plan comes through `final`) starts
        on `text`: on the first, a judge process starts warming; while a plan is set aside,
        the new words are judged. Called with the turn's lock held."""
        if self.base is None and first:
            self.start_early()
        if self.base is not None and self.base.get("pending") is None:
            asked = self.base.get("asked") or {}
            if (
                asked.get("ended")
                and asked.get("token") == self.base["token"]
                and asked.get("key") == transcript_key(text)
            ):
                # The same words again (a better hearing restarted the plan): the question
                # already on its way stands, and its verdict is for this plan (asking again
                # would take a judge process still starting up).
                asked["child"] = child
                self.turn.mark("judge.same_question", text=text[:200])
            else:
                self.ask(text, ended=True)
