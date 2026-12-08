"""`Confirmation`: when a speculative turn's ready plan is committed.

A plan made while the speaker may go on is committed by its turn in one of two ways:
- `early`: a rule's answer is committed at once, before the transcript is confirmed; the
  final transcript confirms it afterwards and more speech within limits.SETTLE_S
  continues the same sentence;
- `ready`: any other plan asks the recogniser to confirm the words up to the end of
  speech (`_await_check`, at most limits.READY_CHECK_S), after any judge's verdict
  (ResumeJudging) and, for words that stop mid-sentence, after limits.UNFINISHED_HOLD_S
  (`hold_unfinished`). An unsure confirmation replans with the other hearings; a missing
  one with other words last heard raises TranscriptUnconfirmed, so the failure notice is
  said.
`ask_doubts` asks the recogniser early, when a plan goes to the planner in the cloud,
whether it is unsure of a word, so that its other hearings reach the planner in time.

Confirmation belongs to one SpeculativeTurn and takes the turn's lock as the turn did.
`check` is the confirmation asked for and not yet answered (the turn's transcripts
answer it); `doubts_asked` the words the doubts were last asked about.
"""

import threading
import time

from ..planner.contract import Cancelled
from . import limits
from .text import ends_unfinished, transcript_key


class TranscriptUnconfirmed(RuntimeError):
    """A ready plan's words were not confirmed in time, and the last hearing is other words."""


class Confirmation:
    def __init__(self, turn):
        self.turn = turn
        self.check = None
        self.doubts_asked = None

    def ask_doubts(self, child):
        """This plan goes to the planner in the cloud: ask the recogniser now whether it
        is unsure of what it heard, instead of when the plan is ready. Its other
        hearings then reach the planner a few hundred milliseconds into the plan,
        not after it (a second plan would cost 1.6 to 3.3 s).
        The answer arrives in `result` like any transcript of this capture."""
        turn = self.turn
        refresh = getattr(turn.session, "refresh_input", None)
        if not callable(refresh) or turn.assistant.primary_asr != "qwen":
            return
        with turn.lock:
            if (
                turn.cancelled.is_set()
                or child.cancelled.is_set()
                or turn.active is not child
                or turn.accepted is not None
                or not turn.waiting
                or child.commit is None
                or child.commit.is_set()
            ):
                return
            # Once for these words: a plan restarted for another reason (the second
            # recogniser's hearing) waits for the same answer. Asking again would
            # only delay it.
            asked = (turn.revision, transcript_key(turn.candidate_text))
            if asked == self.doubts_asked:
                return
            try:
                refresh(turn.owner, turn.revision)
            except Exception:
                return
            self.doubts_asked = asked
            turn.mark("doubts.request")

    def early(self, child):
        """A rule answered: commit the capture now and answer, without waiting for
        the transcript to be confirmed. The final transcript confirms it afterwards
        (`result`), and more speech before limits.SETTLE_S continues the same sentence."""
        turn = self.turn
        if not getattr(turn.session, "ready_response", False):
            return
        child.wait_barge()
        turn.judging.wait(child)
        with turn.lock:
            if turn.cancelled.is_set() or child.cancelled.is_set() or turn.active is not child:
                raise Cancelled()
            if child.commit.is_set():
                return
            turn.accepted = child
            turn.waiting = False
            turn.judging.close()
            child.early = True
            child.settle_at = (turn.endpoint_at or time.perf_counter()) + limits.SETTLE_S
            turn.signal(
                "commit", "Answering now · still listening for more", state="active", listening_for_more=True
            )
        started = time.perf_counter()
        turn.mark("early.commit")
        try:
            turn.session.commit_input(turn.owner, child.cancelled)
        except Exception:
            turn.cancel("capture_commit_failed")
            raise Cancelled()
        with turn.lock:
            if turn.cancelled.is_set() or child.cancelled.is_set() or turn.active is not child:
                raise Cancelled()
            turn.mark("capture.closed", took_ms=round((time.perf_counter() - started) * 1000, 1))
            turn._hand_over(
                child,
                ready_response=True,
                early_response=True,
                ready_to_capture_end_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            child.commit.set()

    def ready(self, child):
        turn = self.turn
        if not getattr(turn.session, "ready_response", False):
            return
        child.wait_barge()
        refresh = getattr(turn.session, "refresh_input", None)
        while True:
            turn.judging.wait(child)
            while turn.judging.ask_unheard(child):
                turn.judging.wait(child)
            if self.hold_unfinished(child):
                continue
            check = None
            outcome = "answer"
            # A plan the judge went back to is not confirmed against the longer hearing:
            # the words after it were judged to add nothing.
            if callable(refresh) and turn.assistant.primary_asr == "qwen" and not turn.judging.kept_first:
                with turn.lock:
                    if turn.cancelled.is_set() or child.cancelled.is_set():
                        raise Cancelled()
                    if child.commit.is_set():
                        return
                    if turn.active is not child:
                        if turn.judging.holds(child):
                            continue
                        raise Cancelled()
                    check = {"child": child, "done": threading.Event(), "target": None}
                    self.check = check
                    check["target"] = refresh(turn.owner, turn.revision)
                checked = time.perf_counter()
                turn.mark("confirm.request")
                outcome = self._await_check(child, check, checked)
                if outcome == "set_aside":
                    continue
                child.metrics["asr_ready_check_ms"] = round((time.perf_counter() - checked) * 1000, 2)
                if outcome == "answer":
                    turn.mark("confirm.answer", took_ms=child.metrics["asr_ready_check_ms"])
                else:
                    child.metrics["asr_ready_check_timeout"] = True
            with turn.lock:
                if turn.cancelled.is_set() or child.cancelled.is_set():
                    raise Cancelled()
                if child.commit.is_set():
                    return
                if turn.active is not child:
                    if turn.judging.holds(child):
                        # More speech set the plan aside while it was being confirmed: it
                        # waits for the judge's verdict, and an "ignore" takes it back as it
                        # is, instead of planning the same words again.
                        turn.mark("confirm.set_aside")
                        continue
                    raise Cancelled()
                data = (check or {}).get("data") or {}
                turn.note_asr_confidence(data)
                alternatives = list(data.get("alternatives") or [])
                if alternatives == child.asr_alternatives:
                    # The plan was already made with these other hearings (`ask_doubts`).
                    alternatives = []
                # Readiness is now the commit point. Late ASR/final callbacks may
                # update display/recordings, but cannot replace or execute this turn twice.
                turn.accepted = child
                turn.final_received = True
                turn.waiting = False
                turn.judging.close()
                if outcome == "unconfirmed":
                    turn.signal("commit", "Could not confirm what I heard", state="error")
                elif alternatives:
                    turn.signal("commit", "Unsure what I heard · rechecking", state="active")
                else:
                    turn.signal("commit", "Answer ready · responding now", state="active")
            break
        started = time.perf_counter()
        try:
            turn.session.commit_input(turn.owner, child.cancelled)
        except Exception:
            turn.cancel("capture_commit_failed")
            raise Cancelled()
        with turn.lock:
            if turn.cancelled.is_set() or child.cancelled.is_set() or turn.active is not child:
                raise Cancelled()
            turn.mark("capture.closed", took_ms=round((time.perf_counter() - started) * 1000, 1))
            child.confirmed.set()
            if alternatives:
                # Unsure hearing: replan with the alternatives rather than commit
                # the speculative plan made from the top guess alone.
                turn.metrics.update(
                    ready_response=True,
                    ready_to_capture_end_ms=round((time.perf_counter() - started) * 1000, 2),
                    asr_ready_replan=True,
                )
                turn._start(data.get("full_text", data.get("text", turn.candidate_text)), True, alternatives)
                turn.accepted = turn.active
                raise Cancelled()
            turn._hand_over(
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

    def hold_unfinished(self, child):
        """A ready plan for words that stop mid-sentence waits until limits.UNFINISHED_HOLD_S after
        the end-of-speech proposal: more speech in that time continues the request instead
        of interrupting its answer ("Also, when the." answered at once, and the speaker going
        on taken for a barge-in). Returns True when
        more speech set the plan aside meanwhile (`_ready` then waits for the judge)."""
        turn = self.turn
        if not ends_unfinished(turn.candidate_text) or turn.endpoint_at is None or turn.audio_end is not None:
            return False
        until = turn.endpoint_at + limits.UNFINISHED_HOLD_S
        marked = False
        while time.perf_counter() < until:
            with turn.lock:
                if turn.cancelled.is_set() or child.cancelled.is_set():
                    raise Cancelled()
                if turn.active is not child:
                    if turn.judging.holds(child):
                        return True
                    raise Cancelled()
                if child.commit.is_set() or turn.audio_end is not None:
                    return False
                if not marked:
                    marked = True
                    turn.mark("unfinished.hold", text=turn.candidate_text[-80:])
            time.sleep(0.01)
        return False

    def _await_check(self, child, check, checked):
        """Wait for the recogniser's confirmation of the words a ready plan was made from.
        "answer": it came. "set_aside": more speech took the plan out of the turn while it
        waited (`_ready` then waits for the judge). After limits.READY_CHECK_S without it:
        "timeout" when the last hearing is the plan's words, so the plan answers, and
        "unconfirmed" when it is other words, so the failure notice is said."""
        turn = self.turn
        while not check["done"].wait(0.01):
            if child.cancelled.is_set() or turn.cancelled.is_set():
                raise Cancelled()
            with turn.lock:
                if check["done"].is_set():
                    break
                if turn.active is not child:
                    self.check = None
                    return "set_aside"
                waited = time.perf_counter() - checked
                if waited <= limits.READY_CHECK_S:
                    continue
                self.check = None
                same = transcript_key(turn.latest_text or "") == transcript_key(turn.candidate_text)
                turn.mark("confirm.timeout", took_ms=round(waited * 1000, 1), same_words=same)
                turn.assistant.log(
                    "assistant.ready_check_timeout",
                    session=turn.owner,
                    waited_ms=round(waited * 1000, 1),
                    same_words=same,
                )
                return "timeout" if same else "unconfirmed"
        return "answer"
