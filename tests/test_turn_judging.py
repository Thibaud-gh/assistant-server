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


class RoundsTests(unittest.TestCase):
    """A turn that reopens again and again: each round's first question finds a process
    started before it, and none is left running after the turn."""

    def round(self, turn, words):
        """More sound, then an end of speech on `words`; returns the process asked and the
        processes started meanwhile."""
        made = len(turn.assistant.made)
        with turn.lock:
            turn.judging.set_aside(None)
            turn.active = Plan()
            turn.candidate_text = words
            asked = turn.judging.base["judge"]
            turn.judging.ask(words, ended=True)
        self.assertTrue(until(lambda: turn.judging.base is None), "the verdict ends the round")
        return asked, turn.assistant.made[made:]

    def test_after_an_ignore_the_next_round_asks_the_spare(self):
        turn = Turn(Assistant(verdict="ignore"))
        self.round(turn, "Set a timer um")
        spare = turn.judging.judge_ready
        self.assertIsNotNone(spare, "the unused spare waits for the next round")
        self.assertFalse(spare.closed)
        second, started = self.round(turn, "Set a timer la la")
        self.assertIs(second, spare)
        self.assertNotIn(second, started, "no process started for the question it was asked")
        self.assertEqual(len(turn.assistant.made), 3, "the first, one spare per question")

    def test_after_a_continue_at_an_end_the_next_round_asks_the_spare(self):
        turn = Turn(Assistant(verdict="continue"))
        self.round(turn, "Set a timer for")
        spare = turn.judging.judge_ready
        second, started = self.round(turn, "Set a timer for ten minutes")
        self.assertIs(second, spare)
        self.assertNotIn(second, started)

    def test_ten_rounds_every_question_meets_a_started_process(self):
        turn = Turn(Assistant(verdict="ignore"))
        turn.judging.start_early()
        for number in range(10):
            asked, started = self.round(turn, "Set a timer " + "la " * (number + 1))
            self.assertNotIn(asked, started)
        # One per question and one left over (before: one more per round after the first).
        self.assertEqual(len(turn.assistant.made), 11)
        with turn.lock:
            turn.judging.close()
        # A process asked ends itself after its verdict (judges.resume.Judge.ask).
        unused = [process for process in turn.assistant.made if not process.asked]
        self.assertEqual(len(unused), 1)
        self.assertTrue(unused[0].closed)

    def test_a_spare_left_unused_ends_with_the_turn(self):
        turn = Turn(Assistant(verdict="ignore"))
        self.round(turn, "Set a timer um")
        spare = turn.judging.judge_ready
        with turn.lock:
            turn.judging.close()
        self.assertTrue(spare.closed)
        self.assertIsNone(turn.judging.judge_ready)

    def test_a_spare_left_unused_ends_at_the_final(self):
        turn = Turn(Assistant(verdict="ignore"))
        self.round(turn, "Set a timer um")
        spare = turn.judging.judge_ready
        with turn.lock:
            turn.final_received = True
            turn.judging.final("Set a timer")
        self.assertTrue(spare.closed)
        self.assertIsNone(turn.judging.judge_ready)

    def test_no_spare_is_kept_once_no_sound_can_reopen_the_turn(self):
        turn = Turn(Assistant(verdict="ignore"))
        with turn.lock:
            turn.judging.set_aside(None)
            spare = turn.judging.base["judge"]
            turn.audio_end = time.perf_counter()
            turn.judging.keep_first("same_words")
        self.assertTrue(spare.closed)
        self.assertIsNone(turn.judging.judge_ready)

    def test_a_spare_parked_beside_a_waiting_process_is_closed(self):
        turn = Turn(Assistant(verdict="ignore"))
        turn.judging.set_aside(None)
        waiting = turn.assistant.make_judge()
        turn.judging.judge_ready = waiting
        spare = turn.judging.base["judge"]
        with turn.lock:
            turn.judging.keep_first("same_words")
        self.assertIs(turn.judging.judge_ready, waiting)
        self.assertTrue(spare.closed)


class DoubtRules(Rules):
    """Judge rules whose question can be told the recogniser's doubt (judges.resume.question)."""

    def question(self, first, now, seconds, voice, ended, confidence=None):
        from assistant_server.judges.resume import question

        return question(first, now, seconds, voice, ended, confidence=confidence)


def asked_with(heard, words="Set a timer la la la", rules=None):
    """The question asked at an end of speech on `words`, after the recogniser's hearings
    `heard` ([(text, probabilities)], the last one latest)."""
    assistant = Assistant(verdict="continue")
    assistant.judge_rules = rules or DoubtRules()
    turn = Turn(assistant)
    with turn.lock:
        for text, probabilities in heard:
            turn.judging.heard(text, probabilities)
        turn.judging.set_aside(None)
        process = turn.judging.base["judge"]
        turn.active = Plan()
        turn.judging.ask(words, ended=True)
    until(lambda: process.asked)
    return process.asked[0]


class DoubtTests(unittest.TestCase):
    """The recogniser's doubt about the words heard now reaches the judge with its question."""

    def test_the_unsure_words_are_marked_and_counted(self):
        question = asked_with([("Set a timer la la la", [0.9, 0.9, 0.8, 0.1, 0.2, 0.05])])
        self.assertIn(
            'unsure of 3 of the 6 words it can tell about, in [brackets]: "Set a timer [la] [la] [la]"',
            question,
        )
        self.assertTrue(question.endswith('[la]"'), "the doubt is the question's last line")

    def test_a_sure_hearing_says_so(self):
        question = asked_with([("Set a timer la la la", [0.9] * 6)])
        self.assertTrue(question.endswith("Speech recogniser: sure of all 6 words it can tell about."))

    def test_no_doubt_known_asks_exactly_as_before(self):
        from assistant_server.judges.resume import question as asked_before

        before = asked_before("Set a timer", "Set a timer la la la", 0, None, True)
        self.assertEqual(asked_with([]), before)
        self.assertEqual(asked_with([("Set a timer la la la", None)]), before)
        self.assertEqual(asked_with([("Set a timer la la la", [None] * 6)]), before)
        # The doubt of other words (an older hearing) is not this hearing's.
        self.assertEqual(asked_with([("Set a timer la", [0.1] * 4)]), before)
        # Judge rules that know nothing of doubt are asked as they always were.
        self.assertEqual(asked_with([], rules=Rules()), "Set a timer -> Set a timer la la la (ended)")

    def test_words_in_front_that_this_hearing_did_not_write_are_unknown(self):
        # A carried first part: the recogniser's probabilities are for its own last words.
        question = asked_with([("Set a timer la la la", [0.1, 0.1, 0.1])])
        self.assertIn(
            'unsure of 3 of the 3 words it can tell about, in [brackets]: "Set a timer [la] [la] [la]"',
            question,
        )

    def test_the_question_never_waits_for_the_doubt(self):
        # Asked before the hearing's probabilities are known: asked at once without them,
        # and probabilities that come later do not change the question on its way.
        assistant = Assistant(verdict="continue")
        assistant.go.clear()
        assistant.judge_rules = DoubtRules()
        turn = Turn(assistant)
        with turn.lock:
            turn.judging.set_aside(None)
            process = turn.judging.base["judge"]
            turn.active = Plan()
            started = time.monotonic()
            turn.judging.ask("Set a timer la la la", ended=True)
            self.assertLess(time.monotonic() - started, 0.1)
            turn.judging.heard("Set a timer la la la", [0.1] * 6)
        self.assertTrue(until(lambda: process.asked))
        self.assertNotIn("Speech recogniser", process.asked[0])
        assistant.go.set()
        self.assertTrue(until(lambda: turn.judging.base is None))


class HeardTests(unittest.TestCase):
    def test_the_main_recogniser_s_hearing_brings_its_probabilities_to_the_judging(self):
        from assistant_server.turn.speculative import SpeculativeTurn

        class Assistant:
            primary_asr = "qwen"

        turn = object.__new__(SpeculativeTurn)
        turn.assistant, turn.carry, turn.latest_text = Assistant(), None, ""
        turn.transcript = lambda data: None
        turn.confirmation = type("Confirmation", (), {"check": None})()
        turn.judging = ResumeJudging(turn)
        data = {"model": "qwen", "text": "Set a timer la", "final": False, "error": False}
        turn._heard(dict(data, word_confidence=[0.9, 0.9, 0.9, 0.1]))
        self.assertEqual(turn.judging.confidence("Set a timer la"), [0.9, 0.9, 0.9, 0.1])
        turn._heard(dict(data, text="Set a timer"))
        self.assertIsNone(turn.judging.confidence("Set a timer"), "a hearing without them")
        turn._heard(dict(data, model="nemotron", text="Other words", word_confidence=[0.1, 0.1]))
        self.assertIsNone(turn.judging.confidence("Other words"), "only the main recogniser's")


if __name__ == "__main__":
    unittest.main()
