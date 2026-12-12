"""Whether more sound adds to a request (turn.judging.ResumeJudging), with a stand-in turn,
judge rules and judge processes."""

import threading
import time
import unittest

from assistant_server.planner.contract import Cancelled
from assistant_server.turn.judging import ResumeJudging


class Plan:
    """An attempt as the judging sees it."""

    def __init__(self, early=False):
        self.cancelled, self.commit = threading.Event(), threading.Event()
        self.early, self.reasons, self.thread = early, [], None

    def cancel(self, reason):
        self.reasons.append(reason)
        self.cancelled.set()


class Process:
    """A judge process: answers the assistant's verdict of the moment once it may (`go`),
    or raises it when it is an error."""

    def __init__(self, assistant):
        self.assistant, self.closed, self.asked = assistant, False, []

    def ask(self, question):
        self.asked.append(question)
        self.assistant.go.wait(2)
        if isinstance(self.assistant.verdict, Exception):
            raise self.assistant.verdict
        return self.assistant.verdict, 10

    def close(self):
        self.closed = True


class Rules:
    AFTER_S, ROUNDS = 0.05, 2

    def __init__(self, rule=None):
        self.decided = rule

    def rule(self, first, now):
        return self.decided if self.decided else (None, None)

    def question(self, first, now, seconds, voice, ended):
        return f"{first} -> {now} ({'ended' if ended else 'going on'})"


class Assistant:
    def __init__(self, verdict="continue", rule=None, on=True):
        self.resume_judge, self.judge_rules = on, Rules(rule)
        self.made, self.verdict, self.logged = [], verdict, []
        self.go = threading.Event()
        self.go.set()

    def make_judge(self):
        self.made.append(Process(self))
        return self.made[-1]

    def log(self, name, **fields):
        self.logged.append((name, fields))


class Turn:
    def __init__(self, assistant):
        self.assistant, self.owner, self.lock = assistant, "t1", threading.RLock()
        self.cancelled, self.accepted, self.audio_end, self.waiting = threading.Event(), None, None, False
        self.final_received = False
        self.active, self.candidate_text, self.latest_text = Plan(), "Set a timer", ""
        self.invalidations, self.metrics, self.marks, self.signals, self.started = 0, {}, [], [], []
        self.thread = None
        self.judging = ResumeJudging(self)

    def mark(self, event, **values):
        self.marks.append(event)

    def signal(self, stage, label, **kw):
        self.signals.append(label)

    def _invalidate(self, reason):
        if self.active is not None:
            self.active.cancel(reason)
            self.invalidations += 1
        self.active = None

    def _start(self, text):
        self.started.append(text)


def until(check, seconds=2):
    deadline = time.monotonic() + seconds
    while not check() and time.monotonic() < deadline:
        time.sleep(0.005)
    return check()


class SetAsideTests(unittest.TestCase):
    def test_the_plan_in_the_making_is_kept_not_cancelled(self):
        turn = Turn(Assistant())
        first = turn.active
        self.assertTrue(turn.judging.set_aside("sounds like the speaker"))
        self.assertIsNone(turn.active)
        self.assertFalse(first.cancelled.is_set())
        self.assertTrue(turn.judging.holds(first))
        self.assertTrue(turn.judging.is_first("set a timer."))
        self.assertEqual(turn.marks, ["judge.first_plan_kept"])
        self.assertEqual(len(turn.assistant.made), 1, "a judge process warms up at once")
        with turn.lock:
            turn.judging.close()

    def test_not_when_off_or_for_an_early_answer(self):
        self.assertFalse(Turn(Assistant(on=False)).judging.set_aside(None))
        turn = Turn(Assistant())
        turn.active = Plan(early=True)
        self.assertFalse(turn.judging.set_aside(None))
        self.assertIsNone(turn.judging.base)


class VerdictTests(unittest.TestCase):
    def test_ignore_takes_the_first_plan_back(self):
        turn = Turn(Assistant(verdict="ignore"))
        first = turn.active
        with turn.lock:
            turn.judging.set_aside(None)
            turn.active = Plan()
            turn.candidate_text = "Set a timer um"
            turn.judging.ask("Set a timer um", ended=True)
        self.assertTrue(until(lambda: turn.judging.kept_first))
        self.assertIs(turn.active, first)
        self.assertEqual(turn.candidate_text, "Set a timer")
        self.assertEqual(turn.metrics["resume_judge_kept_first"], "judge")
        self.assertIn("judge.first_plan_used", turn.marks)
        self.assertEqual(turn.assistant.logged[0][1]["verdict"], "ignore")

    def test_continue_at_an_end_of_speech_lets_the_longer_request_be_planned(self):
        turn = Turn(Assistant(verdict="continue"))
        first = turn.active
        with turn.lock:
            turn.judging.set_aside(None)
            turn.active = Plan()
            turn.judging.ask("Set a timer for ten minutes", ended=True)
        self.assertTrue(until(lambda: turn.judging.base is None))
        self.assertEqual(first.reasons, ["judge_continued"])
        self.assertEqual(turn.invalidations, 1)
        self.assertFalse(turn.judging.kept_first)

    def test_a_judge_that_cannot_start_lets_the_longer_request_be_planned(self):
        # The default judge is a `claude` process: without the command it cannot start.
        assistant = Assistant(verdict="ignore")
        assistant.make_judge = lambda: (_ for _ in ()).throw(FileNotFoundError("claude"))
        turn = Turn(assistant)
        first = turn.active
        with turn.lock:
            turn.judging.set_aside(None)
            turn.active = Plan()
            turn.judging.ask("Set a timer for ten minutes", ended=True)
        self.assertTrue(until(lambda: turn.judging.base is None))
        self.assertEqual(first.reasons, ["judge_continued"])
        verdicts = [fields for name, fields in assistant.logged if name == "judge.verdict"]
        self.assertEqual(verdicts[0]["verdict"], "continue")
        self.assertIn("no judge process", verdicts[0]["error"])

    def test_what_code_can_decide_asks_no_judge(self):
        turn = Turn(Assistant(rule=("ignore", "wake word only")))
        with turn.lock:
            turn.judging.set_aside(None)
            process = turn.judging.base["judge"]
            turn.judging.ask("Computer", ended=True)
        self.assertTrue(until(lambda: turn.judging.kept_first))
        self.assertEqual(process.asked, [])
        self.assertIn("judge.rule", turn.marks)

    def test_sound_with_no_end_is_judged_after_a_while(self):
        turn = Turn(Assistant(verdict="continue"))
        turn.latest_text = "Set a timer and"
        turn.judging.set_aside(None)
        self.assertTrue(until(lambda: "judge.asked" in turn.marks))
        self.assertTrue(until(lambda: len(turn.metrics.get("resume_judge", [])) >= 1))
        self.assertIsNotNone(turn.judging.base, "not at an end of speech: still judging")
        with turn.lock:
            turn.judging.close()


class WaitTests(unittest.TestCase):
    def test_the_first_plan_waits_to_be_taken_back(self):
        turn = Turn(Assistant(verdict="ignore"))
        first = turn.active
        turn.judging.set_aside(None)
        waited = threading.Thread(target=turn.judging.wait, args=(first,))
        waited.start()
        time.sleep(0.03)
        self.assertTrue(waited.is_alive())
        with turn.lock:
            turn.judging.keep_first("same_words")
        waited.join(1)
        self.assertFalse(waited.is_alive())


LONGER = "Set a timer and the music is loud"


def later_plan_asked(turn, words=LONGER):
    """The first plan is set aside by more sound, and a later plan for `words` is asked
    about at the next end of speech (as SpeculativeTurn._start does)."""
    first = turn.active
    with turn.lock:
        turn.judging.set_aside(None)
        later = Plan()
        turn.active, turn.candidate_text = later, words
        turn.judging.attempt(later, words, first=False)
    return first, later


def audio_ends(turn):
    """The device ends the stream (its length limit), with no end of speech proposed."""
    with turn.lock:
        turn.audio_end, turn.waiting = time.monotonic(), False


def final(turn, words):
    """The primary recogniser's first final, as SpeculativeTurn._first_final takes it: a
    committed plan for `words` (a new one unless the plan in the turn has these words),
    then the judging is told. Returns the committed plan."""
    with turn.lock:
        turn.final_received = True
        if turn.active is None or turn.candidate_text != words:
            turn._invalidate("transcript_replaced")
            turn.active, turn.candidate_text = Plan(), words
        committed = turn.active
        committed.commit.set()
        turn.judging.final(words)
        return committed


def waiting(turn, plan, seconds=0.5):
    """Whether `plan`, ready, still waits on the judge after `seconds` (cancelled counts as
    no longer waiting)."""
    done = threading.Event()

    def work():
        try:
            turn.judging.wait(plan)
        except Cancelled:
            pass
        done.set()

    threading.Thread(target=work, daemon=True).start()
    return not done.wait(seconds)


class AfterTheFinalTests(unittest.TestCase):
    """Once the final has come no more sound will ask the judge: no plan may wait on it
    unless a question that settles it is on its way."""

    def test_an_ignore_after_the_audio_then_the_same_words_at_the_final_answer_with_the_first_plan(self):
        # Seen: the later plan's verdict was awaited across more sound, the stream hit its
        # length limit, "ignore" came, then the final with the same words committed a new
        # plan, which waited for a judge nobody would ask until the device gave up.
        assistant = Assistant(verdict="ignore")
        assistant.go.clear()
        turn = Turn(assistant)
        first, later = later_plan_asked(turn)
        first_waits = threading.Thread(target=turn.judging.wait, args=(first,), daemon=True)
        first_waits.start()
        with turn.lock:
            turn.judging.set_aside("speaker")
        self.assertIn("judge.verdict_awaited", turn.marks)
        audio_ends(turn)
        assistant.go.set()
        self.assertTrue(until(lambda: later.cancelled.is_set()))
        committed = final(turn, LONGER)
        self.assertIsNone(turn.judging.base)
        self.assertIs(turn.active, first)
        self.assertEqual(turn.metrics["resume_judge_kept_first"], "judge")
        self.assertEqual(committed.reasons, ["first_plan_kept"])
        first_waits.join(1)
        self.assertFalse(first_waits.is_alive(), "the first plan answers")
        self.assertFalse(waiting(turn, committed))
        self.assertEqual(len(turn.metrics["resume_judge"]), 1, "no question asked again")

    def test_the_first_plans_words_at_the_final_need_no_judge(self):
        turn = Turn(Assistant())
        first = turn.active
        with turn.lock:
            turn.judging.set_aside(None)
        audio_ends(turn)
        committed = final(turn, "set a timer.")
        self.assertIs(turn.active, first)
        self.assertEqual(turn.metrics["resume_judge_kept_first"], "same_words")
        self.assertEqual(turn.assistant.made[0].asked, [], "no judge asked")
        self.assertFalse(waiting(turn, committed))

    def verdict_awaited_at_the_final(self, verdict, words):
        """A later plan's verdict is awaited across more sound and still on its way when the
        final commits a plan for `words`."""
        assistant = Assistant(verdict=verdict)
        assistant.go.clear()
        turn = Turn(assistant)
        first, later = later_plan_asked(turn)
        with turn.lock:
            turn.judging.set_aside("speaker")
        audio_ends(turn)
        committed = final(turn, words)
        self.assertTrue(waiting(turn, committed, 0.1), "the awaited verdict is on its way")
        assistant.go.set()
        self.assertTrue(until(lambda: turn.judging.base is None))
        return turn, first, later, committed

    def test_an_ignore_awaited_at_the_final_with_its_words_answers_with_the_first_plan(self):
        turn, first, later, committed = self.verdict_awaited_at_the_final("ignore", LONGER)
        self.assertIs(turn.active, first)
        self.assertTrue(later.cancelled.is_set())
        self.assertEqual(committed.reasons, ["first_plan_kept"])
        self.assertFalse(waiting(turn, committed))

    def test_a_continue_awaited_at_the_final_with_its_words_answers_with_the_kept_plan(self):
        turn, first, later, committed = self.verdict_awaited_at_the_final("continue", LONGER)
        self.assertIs(turn.active, later, "the kept plan has the final's words")
        self.assertEqual(first.reasons, ["judge_continued"])
        self.assertEqual(committed.reasons, ["first_plan_kept"])
        self.assertFalse(waiting(turn, later))

    def test_an_ignore_awaited_then_new_words_at_the_final_are_asked_about(self):
        turn, first, later, committed = self.verdict_awaited_at_the_final("ignore", LONGER + " today")
        # The final's words were asked about, ended, and "ignore" again took the first plan.
        self.assertEqual([m["ended"] for m in turn.metrics["resume_judge"]], [True, True])
        self.assertIs(turn.active, first)
        self.assertTrue(committed.cancelled.is_set())

    def test_a_continue_awaited_then_new_words_at_the_final_answer_with_the_committed_plan(self):
        turn, first, later, committed = self.verdict_awaited_at_the_final("continue", LONGER + " today")
        self.assertEqual([m["ended"] for m in turn.metrics["resume_judge"]], [True, True])
        self.assertIs(turn.active, committed)
        self.assertFalse(committed.cancelled.is_set())
        self.assertEqual(later.reasons, ["judge_continued"])
        self.assertFalse(waiting(turn, committed))

    def sound_with_no_end_then_a_final(self, verdict):
        """A not-ended question's "continue" restarted the timer, then the stream ends with no
        end of speech and the final commits a plan for new words."""
        assistant = Assistant(verdict="continue")
        turn = Turn(assistant)
        first = turn.active
        turn.latest_text = "Set a timer and"
        turn.judging.set_aside(None)
        self.assertTrue(until(lambda: len(turn.metrics.get("resume_judge", [])) >= 1))
        self.assertIsNotNone(turn.judging.base)
        audio_ends(turn)
        assistant.verdict = verdict
        committed = final(turn, "Set a timer and call home")
        self.assertTrue(until(lambda: turn.judging.base is None))
        self.assertTrue(turn.metrics["resume_judge"][-1]["ended"], "the final's words, ended")
        self.assertFalse(waiting(turn, committed))
        return turn, first, committed

    def test_sound_with_no_end_then_a_final_with_new_words_is_asked_continue(self):
        turn, first, committed = self.sound_with_no_end_then_a_final("continue")
        self.assertIs(turn.active, committed)
        self.assertFalse(committed.cancelled.is_set())
        self.assertEqual(first.reasons, ["judge_continued"])

    def test_sound_with_no_end_then_a_final_with_new_words_is_asked_ignore(self):
        turn, first, committed = self.sound_with_no_end_then_a_final("ignore")
        self.assertIs(turn.active, first)
        self.assertEqual(committed.reasons, ["first_plan_kept"])

    def test_sound_with_no_end_then_a_judge_that_fails_at_the_final_is_a_continue(self):
        turn, first, committed = self.sound_with_no_end_then_a_final(RuntimeError("judge gone"))
        self.assertIs(turn.active, committed)
        self.assertEqual(first.reasons, ["judge_continued"])
        errors = [f["error"] for name, f in turn.assistant.logged if name == "judge.verdict"]
        self.assertIn("judge gone", errors[-1])


class CloseTests(unittest.TestCase):
    def test_a_plan_still_set_aside_goes_with_the_judge_process(self):
        turn = Turn(Assistant())
        first = turn.active
        turn.judging.set_aside(None)
        process = turn.judging.base["judge"]
        with turn.lock:
            turn.judging.close("speech_barge_in")
        self.assertEqual(first.reasons, ["speech_barge_in"])
        self.assertTrue(process.closed)
        self.assertIsNone(turn.judging.base)

    def test_a_warm_process_started_with_the_first_plan_goes_too(self):
        turn = Turn(Assistant())
        turn.judging.start_early()
        ready = turn.judging.judge_ready
        turn.judging.close()
        self.assertTrue(ready.closed)


if __name__ == "__main__":
    unittest.main()
