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
from .judging import ResumeJudging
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
        # Whether more sound adds to the request, while a plan is set aside (ResumeJudging).
        self.judging = ResumeJudging(self)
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
            self.judging.timer(None)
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
            if not self.judging.set_aside(voice):
                self._invalidate(reason)
            self.signal(
                "endpoint",
                "More speech · updating request",
                state="active",
                revision=self.revision,
                resumed=True,
            )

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
        self.judging.wait(child)
        with self.lock:
            if self.cancelled.is_set() or child.cancelled.is_set() or self.active is not child:
                raise Cancelled()
            if child.commit.is_set():
                return
            self.accepted = child
            self.waiting = False
            self.judging.close()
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
            self.judging.wait(child)
            while self.judging.ask_unheard(child):
                self.judging.wait(child)
            if self._hold_unfinished(child):
                continue
            check = None
            outcome = "answer"
            # A plan the judge went back to is not confirmed against the longer hearing:
            # the words after it were judged to add nothing.
            if callable(refresh) and self.assistant.primary_asr == "qwen" and not self.judging.kept_first:
                with self.lock:
                    if self.cancelled.is_set() or child.cancelled.is_set():
                        raise Cancelled()
                    if child.commit.is_set():
                        return
                    if self.active is not child:
                        if self.judging.holds(child):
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
                    if self.judging.holds(child):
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
                self.judging.close()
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
            # says the failure notice (Reply.speak_failure), never silence.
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
                    if self.judging.holds(child):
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
        if not committed:
            self.judging.attempt(child, text, first=self.attempts == 1)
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
            if self.judging.kept_first:
                # The judge went back to the first plan. While that plan is still being
                # made, an end of speech with other words is judged again, with a plan
                # for them: the wait for the first plan is used to decide better. Once it
                # is ready, later words do not replace it.
                if not (
                    self.waiting
                    and data.get("endpoint_revision") == self.revision
                    and self.active is not None
                    and not self.active.commit.is_set()
                    and transcript_key(text)
                    not in (transcript_key(self.candidate_text), self.judging.judged_key)
                    and self.judging.set_aside(None)
                ):
                    return
                self._start(text, alternatives=list(data.get("alternatives") or []))
                return
            if self.waiting and data.get("endpoint_revision") == self.revision:
                alternatives = list(data.get("alternatives") or [])
                if self.judging.is_first(text):
                    # The sound stopped and no word was added: no judge is needed.
                    self.judging.keep_first("same_words")
                elif self.judging.awaits(text):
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
            self.judging.close(reason)
            self._invalidate(reason)
            super().cancel(reason)
