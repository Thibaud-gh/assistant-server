"""Whether more sound adds to a request (turn.judging.ResumeJudging), with a stand-in turn,
judge rules and judge processes."""

import threading
import time
import unittest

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
    def __init__(self, verdict):
        self.verdict, self.closed, self.asked = verdict, False, []

    def ask(self, question):
        self.asked.append(question)
        return self.verdict, 10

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

    def make_judge(self):
        self.made.append(Process(self.verdict))
        return self.made[-1]

    def log(self, name, **fields):
        self.logged.append((name, fields))


class Turn:
    def __init__(self, assistant):
        self.assistant, self.owner, self.lock = assistant, "t1", threading.RLock()
        self.cancelled, self.accepted, self.audio_end, self.waiting = threading.Event(), None, None, False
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
