"""`SpeculativeTurn`: the turn of a session that decides the end of speech itself.

A plan starts at each end-of-speech proposal, read-only, behind a closed gate, and is
replaced while the speaker goes on; a rule's answer is spoken at once and the request
may still continue (settle, carry); a ready plan is committed when the recogniser
confirms its words.
"""

from __future__ import annotations

import json
import threading
import time

from ..planner.contract import Cancelled
from ..text_norm import hearing_key
from . import limits
from .assistant_turn import AssistantTurn
from .router import Router
from .text import ends_unfinished, join_request, plan_text_key, second_view, transcript_key


class TranscriptUnconfirmed(RuntimeError):
    """A ready plan's words were not confirmed in time, and the last hearing is other words."""


class SpeculativeTurn(AssistantTurn):
    """One audio owner, replaceable read-only plans, one final execution gate."""

    def __init__(self, assistant, session, owner, carry=None):
        super().__init__(assistant, session, owner)
        # The request this turn continues (cut short by more speech, or by the
        # wake word said again): what is heard now is appended to it.
        # The second recogniser's text settles before it counts (limits.SECOND_STABLE_S).
        self.second_changed = 0.0
        self.second_final = False
        self.second_timer = None
        self.second_restart_revision = None
        self.carry = carry
        # What the second recogniser heard in this turn alone.
        self.second_tail = ""
        self.latest_text = carry["text"] if carry else ""
        if carry:
            self.second_text = carry.get("second") or carry["text"]
            self.second_final = True
            self.mark("carry.used", reason=carry.get("reason"), first_part=carry["text"][:200])
            self.signal("endpoint", "Continuing your request", state="active", resumed=True)
        self.mark("listening")
        self.active = None
        self.revision = 0
        self.waiting = False
        self.candidate_text = ""
        self.attempts = 0
        self.invalidations = 0
        self.final_received = False
        self.accepted = None
        self.ready_check = None
        self.doubts_asked = None
        # The first plan, set aside while a judge decides whether more sound adds to
        # the request (Assistant.judge_rules), and whether a verdict went back to it.
        self.base = None
        self.kept_first = False
        # A judge process started at the first plan, so the first question finds it warm,
        # and the words the last verdict was about.
        self.judge_ready = None
        self.judged_key = None
        # Heard over a paused reply: the barge-in this request waits on.
        self.barge = None

    def _invalidate(self, reason):
        previous = self.active
        if previous is not None:
            previous.cancel(reason)
            self.invalidations += 1
            invalidate = getattr(self.assistant.planner, "invalidate", None)
            if invalidate:
                invalidate()
        self.active = None
        return previous

    def endpoint(self):
        with self.lock:
            if self.cancelled.is_set() or self.audio_end is not None or self.accepted is not None:
                return None
            self.revision += 1
            self.waiting = True
            self.endpoint_at = time.perf_counter()
            self._judge_timer(None)
            self.mark("endpoint.proposed", revision=self.revision)
            self.read_state_early()
            self.signal(
                "endpoint", "Possible ending · still listening", state="active", revision=self.revision
            )
            return self.revision

    def resume(self, reason="speech_resumed", voice=None):
        with self.lock:
            if self.cancelled.is_set() or self.audio_end is not None or self.accepted is not None:
                return
            self.revision += 1
            self.waiting = False
            self.mark("endpoint.resumed", reason=reason)
            if not self._set_aside(voice):
                self._invalidate(reason)
            self.signal(
                "endpoint",
                "More speech · updating request",
                state="active",
                revision=self.revision,
                resumed=True,
            )

    def _set_aside(self, voice):
        """More sound reopened the request. Keep the plan in the making instead of
        cancelling it, and have a judge say whether the sound adds anything
        (Assistant.judge_rules). Returns whether the active plan was kept."""
        if not self._judging():
            return False
        kept = False
        if self.base is None:
            child = self.active
            if (
                child is None
                or child.cancelled.is_set()
                or child.commit.is_set()
                or getattr(child, "early", False)
                or not self.candidate_text.strip()
            ):
                return False
            self.base = {
                "child": child,
                "text": self.candidate_text,
                "release": threading.Event(),
                "token": 0,
                "round": 0,
                "timer": None,
                "judge": None,
            }
            # Not cancelled: it goes on being prepared, and waits at its end (`_ready`).
            self.active = None
            kept = True
            self.mark("judge.first_plan_kept", text=self.candidate_text[:200])
        elif self.active is self.base["child"]:
            # A verdict had gone back to the first plan and more sound came: judged again.
            self.active = None
            kept = True
        elif (
            self.active is not None
            and self.base.get("pending") is None
            and (self.base.get("asked") or {}).get("child") is self.active
        ):
            # The newer plan's verdict is still on its way: the plan is kept until it comes.
            # A "continue" then makes it the plan later words are compared with (a confirmed
            # plan plays the first plan's part). Without this a late "continue" was dropped,
            # the plan with it cancelled, and the same words judged again against the first.
            self.base["pending"] = {
                "child": self.active,
                "text": self.candidate_text,
                "token": self.base["asked"]["token"],
            }
            self.mark("judge.verdict_awaited", text=self.candidate_text[:200])
            self.active = None
            kept = True
        base = self.base
        base.update(at=time.perf_counter(), voice=voice, round=0)
        base["token"] += 1  # a verdict still on its way is about older words
        self.kept_first = False
        self._judge_warm(base)
        self._judge_timer(self.assistant.judge_rules.AFTER_S)
        return kept

    def _judging(self):
        """Whether the judge of resumes is on (Assistant.resume_judge)."""
        return getattr(self.assistant, "resume_judge", False) in (True, "on")

    def _judge_warm(self, base):
        """Start the judge's process ahead of its question."""
        if base.get("judge") is not None:
            return
        if self.judge_ready is not None:
            base["judge"], self.judge_ready = self.judge_ready, None
            return
        try:
            base["judge"] = self.assistant.make_judge()
        except Exception as error:
            self.assistant.log(
                "judge.error", session=self.owner, error=type(error).__name__, detail=str(error)[:200]
            )

    def _judge_early(self):
        """The first plan starts: a judge process starts with it, so that a resume's first
        question finds one a few seconds old (a fresh one takes about 2 s to answer fast;
        questions on processes 0.2 to 1.8 s old took 1.2 to 4 s)."""
        if self.judge_ready is not None or not self._judging():
            return
        holder = {}
        self._judge_warm(holder)
        self.judge_ready = holder.get("judge")

    def _judge_unheard(self, child):
        """The plan the judge went back to is ready, and words heard since its last verdict
        were never judged: they are judged now, on what is heard so far, instead of waiting
        for an end of speech or the 3 s timer. The plan waits for that verdict
        only; returns whether a question was asked."""
        with self.lock:
            heard = self.latest_text or ""
            if (
                not self.kept_first
                or self.active is not child
                or child.commit.is_set()
                or self.cancelled.is_set()
                or self.accepted is not None
                or not heard.strip()
                or transcript_key(heard) in (transcript_key(self.candidate_text), self.judged_key)
                or not self._set_aside(None)
            ):
                return False
            self.mark("judge.asked_when_ready", now=heard[:200])
            self._judge(heard, ended=self.waiting)
            return True

    def _judge_drop_ready(self):
        """The turn has its answer or is over: the waiting judge process goes."""
        ready, self.judge_ready = self.judge_ready, None
        if ready is not None:
            ready.close()

    def _judge_timer(self, seconds):
        """(Re)start, or with None stop, the wait after which sound with no end is judged."""
        base = self.base
        if base is None:
            return
        if base.get("timer") is not None:
            base["timer"].cancel()
            base["timer"] = None
        if seconds is not None:
            base["timer"] = threading.Timer(seconds, self._judge_no_end, args=(base, base["token"]))
            base["timer"].daemon = True
            base["timer"].start()

    def _judge_no_end(self, base, token):
        with self.lock:
            if (
                self.base is not base
                or base["token"] != token
                or base.get("pending") is not None
                or self.waiting
                or self.cancelled.is_set()
                or self.accepted is not None
                or self.audio_end is not None
            ):
                return
            base["round"] += 1
            self._judge(self.latest_text or base["text"], ended=False)

    def _judge(self, text, ended):
        """Ask whether `text` adds to the first plan's request; the verdict comes back in
        `_verdict`. Called with the lock held."""
        judge_rules = self.assistant.judge_rules
        base = self.base
        base["token"] += 1
        token = base["token"]
        base["asked"] = {
            "token": token,
            "child": self.active if ended else None,
            "key": transcript_key(text),
            "ended": ended,
        }
        # What code can decide is decided here, the judge not asked (judge_rules.rule): a
        # first hearing of only the wake word or noise.
        verdict, why = judge_rules.rule(base["text"], text)
        if verdict is not None:
            self.mark("judge.rule", verdict=verdict, why=why, ended=ended, now=text[:200])
            threading.Thread(
                target=self._verdict,
                args=(base, token, verdict, 0, text, ended, None, why),
                name="resume-judge",
                daemon=True,
            ).start()
            return
        self._judge_warm(base)
        judge, base["judge"] = base.get("judge"), None
        # A spare, for the question that may follow (the words change, the sound goes on).
        self._judge_warm(base)
        seconds = time.perf_counter() - base["at"]
        asked = judge_rules.question(base["text"], text, seconds, base.get("voice"), ended)
        self.mark("judge.asked", ended=ended, round=base["round"], now=text[:200])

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
        judge_rules = self.assistant.judge_rules
        with self.lock:
            pending = base.get("pending")
            awaited = (
                pending is not None
                and pending["token"] == token
                and self.base is base
                and not self.cancelled.is_set()
                and self.accepted is None
            )
            stale = not awaited and (
                self.base is not base
                or base["token"] != token
                or self.cancelled.is_set()
                or self.accepted is not None
            )
            self.assistant.log(
                "judge.verdict",
                session=self.owner,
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
            if awaited:
                self.mark("judge.verdict", verdict=verdict, took_ms=took, ended=ended, awaited=True)
                self.metrics.setdefault("resume_judge", []).append(
                    {"verdict": verdict, "took_ms": took, "ended": ended, "awaited": True, "rule": rule}
                )
                self._settle_awaited(base, pending, verdict)
                return
            self.mark("judge.verdict", verdict=verdict, took_ms=took, ended=ended)
            self.metrics.setdefault("resume_judge", []).append(
                {"verdict": verdict, "took_ms": took, "ended": ended, "rule": rule}
            )
            if verdict == "ignore":
                self._keep_first("judge")
            elif ended:
                # The longer request is the request: the first plan goes, the second is on its way.
                self._judge_end("judge_continued")
                self.invalidations += 1
            elif base["round"] < judge_rules.ROUNDS:
                # Keep listening, and look again if the sound goes on with no end.
                self._judge_warm(base)
                self._judge_timer(judge_rules.AFTER_S)

    def _settle_awaited(self, base, pending, verdict):
        """The verdict on a plan kept through more sound has come. "continue": that plan
        becomes the one later words are compared with, and the first is dropped;
        "ignore": it goes. Then what is heard now is looked at. Called with the lock held."""
        base["pending"] = None
        dropped = None
        if verdict == "ignore":
            dropped = pending["text"]
            pending["child"].cancel("first_plan_kept")
            self.invalidations += 1
        else:
            old = base["child"]
            base["child"], base["text"] = pending["child"], pending["text"]
            if old is not self.accepted:
                old.cancel("judge_continued")
                self.invalidations += 1
            self.mark("judge.rebased", text=pending["text"][:200])
        same = lambda heard: transcript_key(heard) == transcript_key(base["text"])  # noqa: E731
        repeat = lambda heard: dropped is not None and transcript_key(heard) == transcript_key(
            dropped
        )  # noqa: E731
        if self.active is not None and not self.active.commit.is_set():
            if same(self.candidate_text) or repeat(self.candidate_text):
                self._keep_first("same_words" if same(self.candidate_text) else "judge")
            else:
                self._judge(self.candidate_text, ended=True)
        elif self.waiting and self.latest_text:
            if same(self.latest_text) or repeat(self.latest_text):
                self._keep_first("same_words" if same(self.latest_text) else "judge")
            else:
                self._start(self.latest_text)
        else:
            self._judge_timer(self.assistant.judge_rules.AFTER_S)

    def _judge_end(self, reason="superseded"):
        """No more judging in this turn: its timer, its spare process and a plan still
        set aside (unless it is the one answering) go. Called with the lock held."""
        base, self.base = self.base, None
        if base is None:
            return
        if base.get("timer") is not None:
            base["timer"].cancel()
        if base.get("judge") is not None:
            base["judge"].close()
        if base["child"] is not self.accepted and base["child"] is not self.active:
            base["child"].cancel(reason)
        pending = base.get("pending")
        if pending and pending["child"] is not self.accepted and pending["child"] is not self.active:
            pending["child"].cancel(reason)

    def _wait_verdict(self, child):
        """A plan is ready while a judge is still deciding. The first plan, set aside,
        waits to be taken back; a later plan waits until the first is dropped (it is
        cancelled itself if the first is kept). The judge answers or gives up within
        its own time limit."""
        base = self.base
        if base is None:
            return
        if base["child"] is child:
            self.mark("judge.first_plan_ready")
            while not base["release"].wait(0.01):
                if child.cancelled.is_set() or self.cancelled.is_set():
                    raise Cancelled()
            return
        self.mark("judge.later_plan_ready")
        while self.base is base:
            if child.cancelled.is_set() or self.cancelled.is_set():
                raise Cancelled()
            time.sleep(0.01)

    def _keep_first(self, why):
        """Nothing new was added: the first plan is the answer again. Called with the lock held."""
        base, self.base = self.base, None
        if base.get("timer") is not None:
            base["timer"].cancel()
        if base.get("judge") is not None:
            base["judge"].close()
        child = base["child"]
        if self.active is not None and self.active is not child:
            self._invalidate("first_plan_kept")
        pending = base.get("pending")
        if pending and pending["child"] is not child:
            pending["child"].cancel("first_plan_kept")
        self.kept_first = True
        self.mark("judge.first_plan_used", why=why)
        if child.cancelled.is_set() or (child.thread is not None and not child.thread.is_alive()):
            # The first plan ended meanwhile (it failed, or was cut): made again from its words.
            self._start(base["text"])
            return
        self.active = child
        self.thread = child.thread
        self.candidate_text = base["text"]
        self.metrics["resume_judge_kept_first"] = why
        self.signal("endpoint", "Nothing new · answering the first request", state="active")
        base["release"].set()

    def read_state_early(self):
        """Ask the device for its state now (the end of speech was just proposed), off
        the planning path: the plan that starts on the next transcript finds it ready."""
        slot = {"done": threading.Event(), "at": time.perf_counter(), "state": None}
        self.device_read = slot

        def work():
            try:
                read = self.dispatch("skills.state", {}, "snapshot")
                if read.get("status") == "completed":
                    slot["state"] = read.get("state", {})
                    self.mark("state.read", took_ms=round((time.perf_counter() - slot["at"]) * 1000, 1))
            except Exception:
                pass
            finally:
                slot["done"].set()

        threading.Thread(target=work, name="assistant-state-read", daemon=True).start()

    def early_state(self):
        """A copy of the state read at the latest end-of-speech proposal, or None when
        there is none recent enough (the plan then reads it itself)."""
        slot = getattr(self, "device_read", None)
        if slot is None or time.perf_counter() - slot["at"] > limits.STATE_FRESH_S:
            return None
        # Already under way: waiting for it ends sooner than starting another read.
        slot["done"].wait(0.4)
        return json.loads(json.dumps(slot["state"])) if slot["state"] is not None else None

    def second_hearing(self, model, text, final=False):
        """Latest text of the streaming second recogniser. Once it has settled, a
        plan already with the planner is restarted, at most once per end-of-speech
        proposal, if it differs from what the planner was given."""
        self.record.observe("transcript.second_hearing", model=model, text=text, final=bool(final))
        self.second_tail = text
        if self.carry:
            text = join_request(
                self.carry.get("second") or self.carry["text"], text, self.assistant.wake_word
            )
        with self.lock:
            if text != self.second_text:
                self.second_text = text
                self.second_changed = time.perf_counter()
            self.second_final = bool(final)
            if self.second_timer:
                self.second_timer.cancel()
                self.second_timer = None
            if final:
                self._second_settled()
                return
            self.second_timer = threading.Timer(limits.SECOND_STABLE_S, self._second_settled)
            self.second_timer.daemon = True
            self.second_timer.start()

    def settled_second(self):
        """The second recogniser's text, or None while it is still changing."""
        if self.second_final or time.perf_counter() - self.second_changed >= limits.SECOND_STABLE_S - 0.01:
            return self.second_text
        return None

    def _second_settled(self):
        with self.lock:
            child = self.active
            if (
                child is None
                or self.accepted is not None
                or self.cancelled.is_set()
                or child.cancelled.is_set()
                or not child.cloud_pending
                or self.endpoint_at is None
                or time.perf_counter() - self.endpoint_at > limits.SECOND_WINDOW_S
                or self.second_restart_revision == self.revision
                or self.settled_second() is None
            ):
                return
            view = second_view(self.candidate_text, self.second_text)
            if hearing_key(view or "") == hearing_key(child.second_sent or ""):
                return
            self.second_restart_revision = self.revision
            self.metrics["second_hearing_restarts"] = self.metrics.get("second_hearing_restarts", 0) + 1
            self.mark("second.restart", second_hearing=bool(view))
            self.signal("endpoint", "Heard differently · replanning", state="active", replanning=True)
            # The same words: what the first recogniser doubted about them still holds.
            self._start(self.candidate_text, alternatives=child.asr_alternatives)

    def speech_candidate(self):
        """The detectors hear something that may be the speaker going on. An early
        answer's request stays unsettled a little longer, so a timer is not created
        just before the continuation is confirmed."""
        with self.lock:
            child = self.accepted
            if child is None or not child.early or child.settled.is_set() or child.settle_at is None:
                return
            if time.perf_counter() > child.settle_at:
                # The request has settled: later speech interrupts, it does not continue.
                return
            limit = (self.endpoint_at or time.perf_counter()) + limits.SETTLE_MAX_S
            later = min(limit, time.perf_counter() + limits.CANDIDATE_HOLD_S)
            if later > child.settle_at:
                child.settle_at = later
                self.mark("settle.held")

    def ask_doubts(self, child):
        """This plan goes to the planner in the cloud: ask the recogniser now whether it
        is unsure of what it heard, instead of when the plan is ready. Its other
        hearings then reach the planner a few hundred milliseconds into the plan,
        not after it (a second plan would cost 1.6 to 3.3 s).
        The answer arrives in `result` like any transcript of this capture."""
        refresh = getattr(self.session, "refresh_input", None)
        if not callable(refresh) or self.assistant.primary_asr != "qwen":
            return
        with self.lock:
            if (
                self.cancelled.is_set()
                or child.cancelled.is_set()
                or self.active is not child
                or self.accepted is not None
                or not self.waiting
                or child.commit is None
                or child.commit.is_set()
            ):
                return
            # Once for these words: a plan restarted for another reason (the second
            # recogniser's hearing) waits for the same answer. Asking again would
            # only delay it.
            asked = (self.revision, transcript_key(self.candidate_text))
            if asked == self.doubts_asked:
                return
            try:
                refresh(self.owner, self.revision)
            except Exception:
                return
            self.doubts_asked = asked
            self.mark("doubts.request")

    def _early(self, child):
        """A rule answered: commit the capture now and answer, without waiting for
        the transcript to be confirmed. The final transcript confirms it afterwards
        (`result`), and more speech before limits.SETTLE_S continues the same sentence."""
        if not getattr(self.session, "ready_response", False):
            return
        child.wait_barge()
        self._wait_verdict(child)
        with self.lock:
            if self.cancelled.is_set() or child.cancelled.is_set() or self.active is not child:
                raise Cancelled()
            if child.commit.is_set():
                return
            self.accepted = child
            self.waiting = False
            self._judge_end()
            self._judge_drop_ready()
            child.early = True
            child.settle_at = (self.endpoint_at or time.perf_counter()) + limits.SETTLE_S
            self.signal(
                "commit", "Answering now · still listening for more", state="active", listening_for_more=True
            )
        started = time.perf_counter()
        self.mark("early.commit")
        try:
            self.session.commit_input(self.owner, child.cancelled)
        except Exception:
            self.cancel("capture_commit_failed")
            raise Cancelled()
        with self.lock:
            if self.cancelled.is_set() or child.cancelled.is_set() or self.active is not child:
                raise Cancelled()
            self.mark("capture.closed", took_ms=round((time.perf_counter() - started) * 1000, 1))
            self._hand_over(
                child,
                ready_response=True,
                early_response=True,
                ready_to_capture_end_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            child.commit.set()

    def _ready(self, child):
        if not getattr(self.session, "ready_response", False):
            return
        child.wait_barge()
        refresh = getattr(self.session, "refresh_input", None)
        while True:
            self._wait_verdict(child)
            while self._judge_unheard(child):
                self._wait_verdict(child)
            if self._hold_unfinished(child):
                continue
            check = None
            outcome = "answer"
            # A plan the judge went back to is not confirmed against the longer hearing:
            # the words after it were judged to add nothing.
            if callable(refresh) and self.assistant.primary_asr == "qwen" and not self.kept_first:
                with self.lock:
                    if self.cancelled.is_set() or child.cancelled.is_set():
                        raise Cancelled()
                    if child.commit.is_set():
                        return
                    if self.active is not child:
                        if self._held(child):
                            continue
                        raise Cancelled()
                    check = {"child": child, "done": threading.Event(), "target": None}
                    self.ready_check = check
                    check["target"] = refresh(self.owner, self.revision)
                checked = time.perf_counter()
                self.mark("confirm.request")
                outcome = self._await_check(child, check, checked)
                if outcome == "set_aside":
                    continue
                child.metrics["asr_ready_check_ms"] = round((time.perf_counter() - checked) * 1000, 2)
                if outcome == "answer":
                    self.mark("confirm.answer", took_ms=child.metrics["asr_ready_check_ms"])
                else:
                    child.metrics["asr_ready_check_timeout"] = True
            with self.lock:
                if self.cancelled.is_set() or child.cancelled.is_set():
                    raise Cancelled()
                if child.commit.is_set():
                    return
                if self.active is not child:
                    if self._held(child):
                        # More speech set the plan aside while it was being confirmed: it
                        # waits for the judge's verdict, and an "ignore" takes it back as it
                        # is, instead of planning the same words again.
                        self.mark("confirm.set_aside")
                        continue
                    raise Cancelled()
                data = (check or {}).get("data") or {}
                self.note_asr_confidence(data)
                alternatives = list(data.get("alternatives") or [])
                if alternatives == child.asr_alternatives:
                    # The plan was already made with these other hearings (`ask_doubts`).
                    alternatives = []
                # Readiness is now the commit point. Late ASR/final callbacks may
                # update display/recordings, but cannot replace or execute this turn twice.
                self.accepted = child
                self.final_received = True
                self.waiting = False
                self._judge_end()
                self._judge_drop_ready()
                if outcome == "unconfirmed":
                    self.signal("commit", "Could not confirm what I heard", state="error")
                elif alternatives:
                    self.signal("commit", "Unsure what I heard · rechecking", state="active")
                else:
                    self.signal("commit", "Answer ready · responding now", state="active")
            break
        started = time.perf_counter()
        try:
            self.session.commit_input(self.owner, child.cancelled)
        except Exception:
            self.cancel("capture_commit_failed")
            raise Cancelled()
        with self.lock:
            if self.cancelled.is_set() or child.cancelled.is_set() or self.active is not child:
                raise Cancelled()
            self.mark("capture.closed", took_ms=round((time.perf_counter() - started) * 1000, 1))
            child.confirmed.set()
            if alternatives:
                # Unsure hearing: replan with the alternatives rather than commit
                # the speculative plan made from the top guess alone.
                self.metrics.update(
                    ready_response=True,
                    ready_to_capture_end_ms=round((time.perf_counter() - started) * 1000, 2),
                    asr_ready_replan=True,
                )
                self._start(data.get("full_text", data.get("text", self.candidate_text)), True, alternatives)
                self.accepted = self.active
                raise Cancelled()
            self._hand_over(
                child,
                ready_response=True,
                ready_to_capture_end_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            child.commit.set()
        if outcome == "unconfirmed":
            # The capture is closed and the turn committed: the plan's own error path
            # says the failure notice (AssistantTurn.speak_failure), never silence.
            raise TranscriptUnconfirmed(
                "No transcript confirmation within %.1f s and the last hearing is not the planned words"
                % limits.READY_CHECK_S
            )

    def _hold_unfinished(self, child):
        """A ready plan for words that stop mid-sentence waits until limits.UNFINISHED_HOLD_S after
        the end-of-speech proposal: more speech in that time continues the request instead
        of interrupting its answer ("Also, when the." answered at once, and the speaker going
        on taken for a barge-in). Returns True when
        more speech set the plan aside meanwhile (`_ready` then waits for the judge)."""
        if not ends_unfinished(self.candidate_text) or self.endpoint_at is None or self.audio_end is not None:
            return False
        until = self.endpoint_at + limits.UNFINISHED_HOLD_S
        marked = False
        while time.perf_counter() < until:
            with self.lock:
                if self.cancelled.is_set() or child.cancelled.is_set():
                    raise Cancelled()
                if self.active is not child:
                    if self._held(child):
                        return True
                    raise Cancelled()
                if child.commit.is_set() or self.audio_end is not None:
                    return False
                if not marked:
                    marked = True
                    self.mark("unfinished.hold", text=self.candidate_text[-80:])
            time.sleep(0.01)
        return False

    def _hand_over(self, child, head_start=True, **metrics):
        """The attempt that answers takes the turn's end of audio and its metrics, with these
        and how far ahead of the end of audio it started (head_start)."""
        child.audio_end = self.audio_end
        child.metrics.update(
            self.metrics,
            **metrics,
            speculative_attempts=self.attempts,
            speculative_invalidations=self.invalidations,
            speculative_head_start_ms=(
                round(max(0, (self.audio_end - child.started) * 1000), 2)
                if head_start and self.audio_end
                else 0
            ),
        )

    def _held(self, child):
        """Whether the judge holds this plan, set aside by more speech (`_set_aside`)."""
        base = self.base
        return base is not None and (
            base["child"] is child or (base.get("pending") or {}).get("child") is child
        )

    def _await_check(self, child, check, checked):
        """Wait for the recogniser's confirmation of the words a ready plan was made from.
        "answer": it came. "set_aside": more speech took the plan out of the turn while it
        waited (`_ready` then waits for the judge). After limits.READY_CHECK_S without it:
        "timeout" when the last hearing is the plan's words, so the plan answers, and
        "unconfirmed" when it is other words, so the failure notice is said."""
        while not check["done"].wait(0.01):
            if child.cancelled.is_set() or self.cancelled.is_set():
                raise Cancelled()
            with self.lock:
                if check["done"].is_set():
                    break
                if self.active is not child:
                    self.ready_check = None
                    return "set_aside"
                waited = time.perf_counter() - checked
                if waited <= limits.READY_CHECK_S:
                    continue
                self.ready_check = None
                same = transcript_key(self.latest_text or "") == transcript_key(self.candidate_text)
                self.mark("confirm.timeout", took_ms=round(waited * 1000, 1), same_words=same)
                self.assistant.log(
                    "assistant.ready_check_timeout",
                    session=self.owner,
                    waited_ms=round(waited * 1000, 1),
                    same_words=same,
                )
                return "timeout" if same else "unconfirmed"
        return "answer"

    def _start(self, text, committed=False, alternatives=None):
        previous = self._invalidate("transcript_replaced") if self.active else None
        if self.recording:
            self.recording.pipeline_event(
                {
                    "stage": "speculation.input",
                    "request": text[:1200],
                    "revision": self.revision,
                    "committed": committed,
                }
            )
        gate = threading.Event()
        box = []

        def sink(stage, label, **kwargs):
            with self.lock:
                if not box or self.active is not box[0] or self.cancelled.is_set():
                    return False
                if stage == "gpt" and not gate.is_set():
                    label = label + " · speculative"
                return self.signal(
                    stage, label, speculative=not gate.is_set(), revision=self.revision, **kwargs
                )

        child = AssistantTurn(
            self.assistant,
            self.session,
            self.owner,
            commit=gate,
            signal_sink=sink,
            on_ready=self._ready,
            on_early=self._early,
            root=self,
        )
        child.asr_alternatives = list(alternatives or [])
        child.second_source = self
        child.carry = self.carry
        child.endpoint_at = self.endpoint_at
        self.mark("attempt", number=self.attempts + 1, committed=committed, text=text[:200])
        box.append(child)
        self.active = child
        self.candidate_text = text
        self.attempts += 1
        if self.barge is not None:
            # Heard over a paused reply: the first end of speech is what the judge is asked about.
            self.barge.heard(text, ended=True)
        if self.base is None and not committed and self.attempts == 1:
            self._judge_early()
        if self.base is not None and not committed and self.base.get("pending") is None:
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
                self.mark("judge.same_question", text=text[:200])
            else:
                self._judge(text, ended=True)
        if committed:
            self._hand_over(child, head_start=False)
            child.confirmed.set()
            gate.set()

        def work():
            # ask() also serializes GPT calls; cancellation of a previous plan
            # must settle before a replacement can alter its thread context.
            if previous and previous.thread:
                while previous.thread.is_alive():
                    if child.cancelled.wait(0.02):
                        return
            if child.cancelled.is_set():
                return
            child.run(text)
            with self.lock:
                if self.active is child and gate.is_set() and not child.cancelled.is_set():
                    self.route = child.route
                    self.metrics.update(child.metrics)
                    self.finished.set()

        child.thread = threading.Thread(target=work, name="assistant-speculative", daemon=True)
        self.thread = child.thread
        child.thread.start()

    def end_audio(self):
        with self.lock:
            super().end_audio()
            self.waiting = False

    def result(self, data):
        with self.lock:
            over = self._result(data)
        if over:
            # No usable transcript: no attempt will end the turn, so it ends here (its
            # timeline written, the planner idle).
            self.record.turn_over()

    def _result(self, data):
        """A transcript of this capture; True when it ended the turn. Called with the lock held."""
        if self.cancelled.is_set():
            return
        name = data["model"]
        if self.carry and name == self.assistant.primary_asr and not data["error"]:
            self.drop_carry_on_stop(data)
        if self.carry and name == self.assistant.primary_asr and not data["error"]:
            # This turn continues a cut-short request: what is heard now is its second part.
            head, wake = self.carry["text"], self.assistant.wake_word
            data = dict(
                data,
                text=join_request(head, data["text"], wake),
                full_text=join_request(head, data.get("full_text", data["text"]), wake),
                **(
                    {"alternatives": [join_request(head, alt, wake) for alt in data["alternatives"]]}
                    if data.get("alternatives")
                    else {}
                ),
            )
        text = data.get("full_text", data["text"])
        self.transcript(data)
        if name == self.assistant.primary_asr and not data["error"] and text.strip():
            self.latest_text = text
        check = self.ready_check
        if (
            name == self.assistant.primary_asr
            and check
            and check["child"] is self.active
            and (
                data["final"]
                or (check["target"] is not None and data.get("audio_samples", -1) >= check["target"])
            )
        ):
            check["data"] = data
            check["done"].set()
        if not data["final"]:
            if name != self.assistant.primary_asr or data["error"] or self.audio_end is not None:
                return
            if self.accepted is not None:
                return
            if self.kept_first:
                # The judge went back to the first plan. While that plan is still being
                # made, an end of speech with other words is judged again, with a plan
                # for them: the wait for the first plan is used to decide better. Once it
                # is ready, later words do not replace it.
                if not (
                    self.waiting
                    and data.get("endpoint_revision") == self.revision
                    and self.active is not None
                    and not self.active.commit.is_set()
                    and transcript_key(text) not in (transcript_key(self.candidate_text), self.judged_key)
                    and self._set_aside(None)
                ):
                    return
                self._start(text, alternatives=list(data.get("alternatives") or []))
                return
            if self.waiting and data.get("endpoint_revision") == self.revision:
                alternatives = list(data.get("alternatives") or [])
                base = self.base
                if base is not None and transcript_key(text) == transcript_key(base["text"]):
                    # The sound stopped and no word was added: no judge is needed.
                    self._keep_first("same_words")
                elif (
                    base is not None
                    and base.get("pending") is not None
                    and transcript_key(text) == transcript_key(base["pending"]["text"])
                ):
                    # The plan for these words is kept and waits for its verdict.
                    pass
                elif self.active is None:
                    self._start(text, alternatives=alternatives)
                elif (
                    alternatives
                    and transcript_key(text) == transcript_key(self.candidate_text)
                    and alternatives != self.active.asr_alternatives
                    and not self.active.early
                    and not (check and check["child"] is self.active)
                ):
                    # The recogniser is unsure of these words (`ask_doubts`): start
                    # again now with its other hearings, behind the same closed
                    # gate. When the plan is ready they are confirmed, not news.
                    self.note_asr_confidence(data)
                    self.mark("asr.unsure", alternatives=len(alternatives))
                    self.signal(
                        "endpoint", "Unsure what I heard · replanning", state="active", replanning=True
                    )
                    self.metrics["asr_early_doubts"] = True
                    self._start(text, alternatives=alternatives)
                elif transcript_key(text) != transcript_key(self.candidate_text):
                    # ASR can revise its wording during silence. This is not a
                    # new native speech-onset vote. Keep the current endpoint
                    # revision and restart behind the same closed commit gate,
                    # rather than wait until final audio EOF. A change of
                    # punctuation or case alone is the same request.
                    self.mark("asr.revised")
                    self.signal(
                        "endpoint", "Transcript updated · replanning", state="active", replanning=True
                    )
                    self.metrics["asr_revision_replans"] = self.metrics.get("asr_revision_replans", 0) + 1
                    self._start(text, alternatives=alternatives)
            return
        self.finals[name] = data
        if self.accepted is not None and name == self.assistant.primary_asr:
            self.metrics["post_ready_asr_changed"] = plan_text_key(text) != plan_text_key(self.candidate_text)
        elapsed = (time.perf_counter() - self.audio_end) * 1000 if self.audio_end else None
        self.metrics[name + "_after_eof_ms"] = round(elapsed, 2) if elapsed is not None else None
        self.signal(
            "asr." + name,
            name.title() + " final",
            duration_ms=elapsed,
            state="error" if data["error"] else "complete",
        )
        if name == self.assistant.primary_asr and not self.final_received:
            self.note_asr_confidence(data)
        if self.active:
            self.active.metrics.update(self.metrics)
        if name == self.assistant.primary_asr and not self.final_received:
            self.final_received = True
            alternatives = list(data.get("alternatives") or [])
            if data["error"] or not text.strip():
                self._invalidate("invalid_final")
                self.record.working_sign(False)
                self.signal("error", "No usable " + name.title() + " transcript", state="error")
                self.finished.set()
                if self.barge is not None and self.barge.verdict is None:
                    # Nothing heard over the paused reply: it resumes.
                    self.barge.heard("", ended=True)
                    return True
                self.session.event("assistant.done", {"session": self.owner}, owner=self.owner)
                return True
            child = self.active
            same = (
                child is not None
                and not child.cancelled.is_set()
                and transcript_key(text) == transcript_key(self.candidate_text)
            )
            if same and child.early and (not alternatives or self.same_command(child, alternatives)):
                # The early answer stands: the request may now settle. (It may
                # already have finished; nothing is planned a second time.)
                self.mark("confirmed")
                child.confirmed.set()
            elif (
                same
                and (not alternatives or alternatives == child.asr_alternatives)
                and not child.finished.is_set()
            ):
                self._hand_over(child)
                child.confirmed.set()
                child.commit.set()
            else:
                self.metrics.update(
                    speculative_attempts=self.attempts + 1,
                    speculative_invalidations=self.invalidations,
                    speculative_head_start_ms=0,
                )
                # Unsure final: replan with the alternatives rather than commit
                # a speculative plan made from the top guess alone. An early
                # answer the final transcript does not bear out is cut here.
                self.mark("replan.final", early=bool(child and child.early))
                self._start(text, committed=True, alternatives=alternatives)
                if self.accepted is not None:
                    self.accepted = self.active
        self.compare_finals()

    def same_command(self, child, alternatives):
        """Every other plausible hearing leads to the command the early answer carried out."""
        check = getattr(child, "rule_check", None)
        if not check:
            return False
        actions, state = check
        if child.stopping:
            return all(Router(self.assistant).lone_stop(alt, state) is not None for alt in alternatives)
        if any(self.assistant.classify(alt, state).actions != actions for alt in alternatives):
            return False
        # A quick answer with no action (the time, the weather) is already being
        # spoken and planning again gives the same rule's answer: it stands (cut, it
        # would be said a second time).
        return True

    def drop_carry_on_stop(self, data):
        """The wake word said again and then a lone "stop" ends the unfinished request
        instead of continuing it: the first part is dropped and "stop" is the whole
        request (a speaker who says the wake word and "stop" wants to start afresh, not
        to have "stop" joined to what came before). Not when the first part already
        created something (a timer): the planner is told and corrects it, as for any
        continuation."""
        proposed = self.waiting and data.get("endpoint_revision") == self.revision
        if (
            self.carry.get("reason") != "new_wake"
            or not (proposed or data["final"])
            or not self.assistant.only_stop(data.get("full_text", data["text"]))
            or any(a["action"] not in self.assistant.immediate_actions for a in self.carry.get("done", []))
        ):
            return
        self.mark("carry.dropped", reason="lone_stop", first_part=self.carry["text"][:200])
        self.carry = None
        self.latest_text = ""
        self.second_text = self.second_tail

    def unfinished(self, reason):
        """(text, plan) a cancel for `reason` would hand to the next turn, or None: an
        interruption of a reply being spoken is a new request, not a continuation."""
        if reason not in {"speech_barge_in", "new_wake"} or self.cancelled.is_set() or self.finished.is_set():
            return None
        child = self.active
        if self.accepted is None and self.audio_end is None:
            # Still listening, or waiting to see whether the speaker goes on.
            if reason != "new_wake":
                return None
            text, child = self.latest_text, None
        elif child is not None and not child.cancelled.is_set() and not child.finished.is_set():
            unsettled = child.early and time.perf_counter() < (child.settle_at or 0) + limits.CARRY_GRACE_S
            unanswered = reason == "new_wake" and not child.final_speech_started
            if not (unsettled or unanswered):
                # The reply was being spoken: this is an interruption, a new request.
                return None
            text = self.candidate_text
        else:
            return None
        return (text, child) if text.strip() else None

    def carries(self, reason):
        """Whether a cancel for `reason` would continue this request in the next turn."""
        with self.lock:
            return self.unfinished(reason) is not None

    def keep_unfinished(self, reason):
        """More speech, or the wake word again, cut this request short: hand what was
        heard to the turn that follows, so both parts are planned as one sentence."""
        found = self.unfinished(reason)
        if found is None:
            return
        text, child = found
        done = []
        if child is not None:
            # Including an action sent a moment ago and not yet acknowledged.
            done = self.assistant.history_actions(child.actions_begun)
            child.carried = True
        self.carried = True
        self.mark("carry.saved", reason=reason, done=[a["action"] for a in done])
        self.assistant.keep_unfinished(
            {
                "text": text,
                "second": self.second_text,
                "done": done,
                "reason": reason,
                "owner": self.owner,
                "at": time.monotonic(),
            }
        )

    def cancel(self, reason="cancelled"):
        with self.lock:
            self.keep_unfinished(reason)
            self._judge_end(reason)
            self._judge_drop_ready()
            self._invalidate(reason)
            super().cancel(reason)
