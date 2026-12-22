"""The planner's saved sessions and its process pool, through the planner with stand-in
processes (assistant_server.planner.claude_cli; the decisions alone: test_saved_sessions).

Every process is a fork that saves its own session, so that the next request can fork from
it when its answer is used. Each session the planner no longer needs is deleted: unused pool
processes, answers that were not used, killed forks, superseded conversations and cores. At
start, what an earlier run left in the planner's own folder is swept away, nothing else.
"""

import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock


from assistant_server.planner import claude_cli, sessions
from assistant_server.planner.claude_cli import ClaudeCLIPlanner
from assistant_server.planner.contract import Cancelled
from assistant_server.planner.sessions import exchange_key

SESSIONS = None
STARTED = []
ID = "%08x-1111-4111-8111-111111111111"


class FakeWorker:
    """A CLI process: it saves its session (--session-id) as the CLI does, a core answers at
    once, and it is alive until finished."""

    def __init__(self, command, cwd, key):
        self.command_line, self.key, self.started = command, key, time.monotonic()
        self.sent, self.events, self.running = [], queue.Queue(), True
        self.process = mock.Mock(pid=4242)
        if "--session-id" in command:
            (SESSIONS / (command[command.index("--session-id") + 1] + ".jsonl")).write_text("{}\n")
        STARTED.append(self)

    def alive(self):
        return self.running

    def send(self, text):
        self.sent.append(json.loads(text))
        if self.key == ("core",):
            self.events.put({"type": "result", "usage": {}})

    def finish(self, kill=False, then=None):
        self.running = False
        if then is not None:
            then()

    def resumed(self):
        line = self.command_line
        return line[line.index("--resume") + 1] if "--resume" in line else None

    def session(self):
        line = self.command_line
        return line[line.index("--session-id") + 1] if "--session-id" in line else None


class Planner(ClaudeCLIPlanner):
    def _command(self, key, variant=None):
        return ["claude", "-p", "--no-session-persistence", "--key", json.dumps(key)]


class SessionTests(unittest.TestCase):
    def setUp(self):
        global SESSIONS
        STARTED.clear()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        SESSIONS = Path(folder.name) / "sessions"
        SESSIONS.mkdir()
        patch = mock.patch.object(claude_cli, "Worker", FakeWorker)
        patch.start()
        self.addCleanup(patch.stop)
        with mock.patch.dict(os.environ, {"ASSISTANT_SERVER_PLANNER_CWD": str(Path(folder.name) / "cwd")}):
            self.planner = Planner(directory=Path(folder.name) / "planner")
        self.planner.sessions = SESSIONS
        self.planner._started = True
        self.addCleanup(self.planner.close)

    def saved(self):
        return sorted(p.stem for p in SESSIONS.glob("*.jsonl"))

    def wait_core(self):
        deadline = time.time() + 5
        while self.planner.saved.building and time.time() < deadline:
            time.sleep(0.01)
        self.assertFalse(self.planner.saved.building)

    def core(self, stable=None, key=(False, False, False)):
        worker = self.planner._worker(key)
        self.planner._end(worker)
        self.planner._refresh_core(worker.command, stable or {"user_profile": {"memories": {}}})
        self.wait_core()
        return self.planner.saved.cores[sessions.core_fingerprint(worker.command)]

    def answer(self, worker, speech="Hi!", history=()):
        """What _ask records when a request's answer comes back."""
        self.planner.saved.answered(
            worker.session, worker.core, None, list(history), speech, worker.core.stable
        )

    # ---- what is deleted ---------------------------------------------------------------
    def test_a_fork_saves_under_an_id_chosen_by_the_planner(self):
        core = self.core()
        worker = self.planner._worker((False, False, False))
        self.assertEqual(worker.resumed(), core.id)
        self.assertEqual(worker.command_line[-2:], ["--session-id", worker.session])
        self.assertNotIn("--no-session-persistence", worker.command_line)
        self.assertIn(worker.session, self.saved())

    def test_unused_pool_processes_leave_no_session(self):
        core = self.core()
        self.planner.listening()
        pool = list(self.planner.pool)
        self.assertEqual(len(pool), 2)
        self.planner._release()
        self.assertEqual(self.saved(), [core.id])
        self.assertEqual(self.planner.saved.readers, {})

    def test_a_process_that_failed_leaves_no_session(self):
        core = self.core()
        worker = self.planner._worker((False, False, False))
        self.planner._end(worker, kill=True)
        self.assertEqual(self.saved(), [core.id])

    def test_an_answer_that_was_not_used_is_deleted(self):
        core = self.core()
        worker = self.planner._worker((False, False, False))
        self.answer(worker)
        self.planner._end(worker)
        self.assertIn(worker.session, self.saved(), "kept while its answer may still be used")
        self.planner.saved.clock = lambda: time.time() + sessions.SavedSessions.PENDING_S
        self.planner._expire_pending()
        self.assertEqual(self.saved(), [core.id])

    def test_another_speech_used_deletes_the_answer(self):
        core = self.core()
        worker = self.planner._worker((False, False, False))
        self.answer(worker, speech="Hi!")
        self.planner._end(worker)
        self.planner.committed(session=worker.session, at=100, speech="Something else")
        self.assertEqual(self.saved(), [core.id])
        self.assertEqual(self.planner.saved.threads, {})

    def test_a_superseded_conversation_goes_once_nothing_reads_it(self):
        core = self.core()
        first = self.planner._worker((False, False, False))
        self.answer(first)
        self.planner._end(first)
        self.planner.committed(session=first.session, at=100, speech="Hi!")
        second = self.planner._worker((False, False, False))
        self.assertEqual(second.resumed(), first.session)
        reader = self.planner._worker((False, False, False))
        self.answer(second, history=[{"at": 100, "reply": "Hi!"}])
        self.planner._end(second)
        self.planner.committed(session=second.session, at=200, speech="Hi!")
        self.assertIn(first.session, self.saved(), "a live process started from it")
        self.planner._end(reader, kill=True)
        self.assertEqual(self.saved(), sorted([core.id, second.session]))

    def test_a_replaced_core_goes_once_its_forks_have_exited(self):
        old = self.core({"user_profile": {"memories": {}}})
        fork = self.planner._worker((False, False, False))
        new = self.core({"user_profile": {"memories": {"car": "No car."}}})
        self.assertIsNot(new, old)
        self.assertIn(old.id, self.saved())
        self.planner._end(fork)
        self.assertNotIn(old.id, self.saved())
        self.assertIn(new.id, self.saved())

    def test_a_core_made_for_an_older_context_never_replaces_a_newer_one(self):
        worker = self.planner._worker((False, False, False))
        command = worker.command
        older = sessions.Core(command, {"v": 1})
        newer = sessions.Core(command, {"v": 2})
        self.planner._build_core(newer, command)
        self.planner._build_core(older, command)
        self.assertIs(self.planner.saved.cores[newer.fingerprint], newer)
        self.assertNotIn(older.id, self.saved())

    def test_close_deletes_every_session_it_kept(self):
        self.core()
        first = self.planner._worker((False, False, False))
        self.answer(first)
        self.planner._end(first)
        self.planner.committed(session=first.session, at=100, speech="Hi!")
        waiting = self.planner._worker((False, False, False))
        self.answer(waiting, speech="Unused")
        self.planner._end(waiting)
        self.planner.close()
        self.assertEqual(self.saved(), [])
        self.assertEqual(self.planner.timers, set())

    def test_a_core_swept_by_another_planner_is_made_again(self):
        core = self.core()
        (SESSIONS / (core.id + ".jsonl")).unlink()
        worker = self.planner._worker((False, False, False))
        self.assertIsNone(worker.resumed(), "never --resume a session that is gone")
        self.wait_core()
        self.assertNotEqual(self.planner.saved.cores[core.fingerprint].id, core.id)

    def test_a_session_in_use_is_touched_so_no_sweep_takes_it(self):
        core = self.core()
        path = SESSIONS / (core.id + ".jsonl")
        os.utime(path, (time.time() - 7200, time.time() - 7200))
        self.planner._worker((False, False, False))
        self.assertLess(time.time() - path.stat().st_mtime, 60)

    # ---- the sweep at start ------------------------------------------------------------
    def test_the_sweep_takes_old_sessions_of_the_planners_folder_only(self):
        old, fresh = ID % 1, ID % 2
        for name in (old, fresh):
            (SESSIONS / (name + ".jsonl")).write_text("{}")
        (SESSIONS / old).mkdir()
        (SESSIONS / "notes.jsonl").write_text("not a session")
        elsewhere = SESSIONS.parent / "other-project"
        elsewhere.mkdir()
        (elsewhere / (old + ".jsonl")).write_text("{}")
        long_ago = time.time() - 2 * sessions.SWEEP_AGE_S
        for path in (
            SESSIONS / (old + ".jsonl"),
            SESSIONS / old,
            SESSIONS / "notes.jsonl",
            elsewhere / (old + ".jsonl"),
        ):
            os.utime(path, (long_ago, long_ago))
        self.assertEqual(sessions.sweep_sessions(SESSIONS), 2)
        self.assertEqual(
            sorted(p.name for p in SESSIONS.iterdir()), sorted([fresh + ".jsonl", "notes.jsonl"])
        )
        self.assertTrue((elsewhere / (old + ".jsonl")).exists())
        self.assertEqual(sessions.sweep_sessions(SESSIONS.parent / "missing"), 0)

    def test_start_sweeps_its_own_folder(self):
        old = SESSIONS / ((ID % 3) + ".jsonl")
        old.write_text("{}")
        os.utime(old, (time.time() - 2 * sessions.SWEEP_AGE_S,) * 2)
        logged = []
        self.planner.log = lambda name, **values: logged.append((name, values))
        with (
            mock.patch.object(claude_cli, "claude_executable", return_value="/bin/true"),
            mock.patch.object(claude_cli, "list_connectors", return_value=[]),
        ):
            self.planner.start()
        self.assertFalse(old.exists())
        self.assertEqual(dict(logged)["planner.available"]["sessions_swept"], 1)

    def test_the_folder_is_the_one_the_cli_names_after_the_planners_folder(self):
        with mock.patch.dict(os.environ, {"CLAUDE_CONFIG_DIR": "/config"}):
            self.assertEqual(
                sessions.session_folder("/srv/someone/.cache/assistant/planner-cwd"),
                Path("/config/projects/-srv-someone--cache-assistant-planner-cwd"),
            )

    def test_only_session_names_are_ever_deleted(self):
        (SESSIONS / "x.jsonl").write_text("{}")
        sessions.forget_session("x", SESSIONS)
        sessions.forget_session("../sessions/x", SESSIONS)
        self.assertTrue((SESSIONS / "x.jsonl").exists())

    # ---- races and the conversation's bookkeeping ------------------------------------
    def test_a_release_timer_firing_as_listening_starts_again_keeps_the_new_processes(self):
        self.planner.listening()
        self.planner.idle()
        timer = self.planner.release_timer
        timer.cancel()
        self.planner.listening()
        pool = list(self.planner.pool)
        self.planner._release(timer)
        self.assertEqual(self.planner.pool, pool)
        self.assertTrue(all(w.alive() for w in pool))
        self.assertTrue(self.planner.in_turn)

    def test_two_exchanges_of_the_same_second_stay_apart(self):
        self.core()
        first = self.planner._worker((False, False, False))
        self.answer(first)
        self.planner._end(first)
        self.planner.committed(session=first.session, at=100, speech="Hi!")
        thread = self.planner._worker((False, False, False)).thread
        rule = {"request": "thanks", "reply": "You're welcome!", "at": 100}
        history = [{"request": "hello", "reply": "Hi!", "at": 100}, rule]
        covered = {tuple(k) for k in thread["covered"]}
        self.assertEqual([e for e in history if exchange_key(e) not in covered], [rule])

    def test_an_answer_used_without_its_time_is_not_forked_from(self):
        self.core()
        worker = self.planner._worker((False, False, False))
        self.answer(worker)
        self.planner._end(worker)
        self.planner.committed(session=worker.session, at=None, speech="Hi!")
        self.assertEqual(self.planner.saved.threads, {})
        self.assertNotIn(worker.session, self.saved())

    def test_forgetting_replaces_the_waiting_processes_and_deletes_the_sessions(self):
        self.core()
        self.planner.listening()
        waiting = list(self.planner.pool)
        self.assertTrue(all(w.resumed() for w in waiting))
        self.planner.forget()
        self.assertFalse(any(w.alive() for w in waiting))
        self.assertEqual([w.resumed() for w in self.planner.pool], [None] * self.planner.POOL)
        self.assertEqual(self.saved(), [])

    def test_a_request_cancelled_while_the_connectors_attach_ends_its_process(self):
        self.core()
        cancel = threading.Event()

        def stopped(*args):
            cancel.set()
            raise Cancelled()

        with mock.patch.object(self.planner, "_before_send", stopped):
            with self.assertRaises(Cancelled):
                self.planner.ask("What's on today?", {}, cancel=cancel)
        self.assertFalse(any(w.alive() for w in STARTED))
        self.assertEqual(self.planner.saved.readers, {})

    def test_a_core_whose_process_dies_is_logged_and_can_be_made_again(self):
        self.planner.log = mock.Mock()
        with mock.patch.object(FakeWorker, "send", side_effect=BrokenPipeError):
            self.planner._refresh_core(["claude"], {"user_profile": {}})
            self.wait_core()
        self.assertEqual(self.planner.log.call_args.args, ("claude.core_failed",))
        self.assertEqual(self.planner.log.call_args.kwargs["error"], "BrokenPipeError")
        self.assertIsNotNone(self.planner.saved.refresh(["claude"], {"user_profile": {}}))

    def test_connectors_the_cli_could_not_list_are_asked_for_again(self):
        listed = mock.Mock(side_effect=[subprocess.TimeoutExpired("claude", 40), ["Google Calendar"]])
        with mock.patch.object(claude_cli, "list_connectors", listed):
            self.planner._list_connectors()
            self.assertTrue(self.planner.connectors_unknown)
            self.planner.listening()
            deadline = time.time() + 5
            while not self.planner.connectors and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(self.planner.connectors, ["Google Calendar"])
            self.planner.listening()
        self.assertEqual(listed.call_count, 2)

    def test_an_expired_conversation_is_deleted_when_the_next_request_starts_afresh(self):
        core = self.core()
        first = self.planner._worker((False, False, False))
        self.answer(first)
        self.planner._end(first)
        self.planner.committed(session=first.session, at=100, speech="Hi!")
        self.planner.saved.threads[core.fingerprint]["at"] -= sessions.SavedSessions.THREAD_IDLE_S
        worker = self.planner._worker((False, False, False))
        self.assertEqual(worker.resumed(), core.id)
        self.assertNotIn(first.session, self.saved())

    def test_a_used_answer_replaces_only_the_processes_of_its_own_command(self):
        self.core()
        self.core(key=(True, False, False))
        self.planner.listening()
        other = self.planner._worker((True, False, False))
        self.assertIsNotNone(other.core)
        self.planner.pool.append(other)
        first = self.planner._worker((False, False, False))
        self.answer(first)
        self.planner._end(first)
        self.planner.committed(session=first.session, at=100, speech="Hi!")
        self.assertIn(other, self.planner.pool)
        self.assertTrue(other.alive())
        mine = [w for w in self.planner.pool if w is not other]
        self.assertEqual([w.resumed() for w in mine], [first.session, first.session])


if __name__ == "__main__":
    unittest.main()
