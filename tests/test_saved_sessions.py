"""SavedSessions alone: what a new process forks from and which sessions may be deleted when,
as plain calls with no process and no file (assistant_server.planner.sessions). The same
decisions through the planner, with stand-in processes: test_planner_sessions."""

import time
import unittest

from assistant_server.planner.sessions import Core, SavedSessions, core_fingerprint, exchange_key

COMMAND = ["claude", "-p", "--rules", "v1"]
OTHER = ["claude", "-p", "--rules", "v2"]
STABLE = {"user_profile": {"memories": {}}}
CHANGED = {"user_profile": {"memories": {"car": "No car."}}}


class SavedSessionsTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.on_disk = set()
        self.book = SavedSessions(self.on_disk.__contains__, clock=lambda: self.now)

    def ready(self, stable=STABLE, command=COMMAND):
        """A core made and in place for `command`."""
        core = self.book.refresh(command, stable)
        self.assertIsNotNone(core)
        self.on_disk.add(core.id)
        used, gone = self.book.core_made(core, True)
        self.assertTrue(used)
        return core, gone

    def start(self, command=COMMAND):
        fork = self.book.fork(command)
        if fork.session:
            self.on_disk.add(fork.session)
        return fork

    def used(self, fork, at, speech="Hi!", history=()):
        """The fork's answer came back and was used."""
        self.book.answered(fork.session, fork.core, fork.thread, list(history), speech, fork.core.stable)
        return self.book.commit(fork.session, at, speech)

    # ---- which session a new process forks from -------------------------------------
    def test_before_any_core_a_process_forks_from_nothing_and_saves_nothing(self):
        fork = self.start()
        self.assertEqual((fork.core, fork.thread, fork.source, fork.session, fork.build), (None,) * 5)
        self.assertEqual(self.book.exited(fork.source, fork.session), [])

    def test_once_the_stable_context_is_known_a_missing_core_is_made_by_the_next_fork(self):
        self.book.refresh(COMMAND, STABLE)
        self.book.building.clear()
        build = self.start().build
        self.assertEqual((build.fingerprint, build.stable), (core_fingerprint(COMMAND), STABLE))
        self.assertIsNone(self.start().build, "already being made")

    def test_a_fork_of_the_core_is_counted_until_it_exits(self):
        core, _ = self.ready()
        fork = self.start()
        self.assertEqual((fork.core, fork.source, fork.thread), (core, core.id, None))
        self.assertEqual(self.book.readers, {core.id: 1})
        self.assertIn(fork.session, self.book.live)
        self.assertEqual(self.book.exited(fork.source, fork.session), [fork.session])
        self.assertEqual((self.book.readers, self.book.live), ({}, set()))

    def test_a_core_whose_file_is_gone_is_made_again(self):
        core, _ = self.ready()
        self.on_disk.discard(core.id)
        fork = self.start()
        self.assertIsNone(fork.source, "never resumed")
        self.assertEqual(fork.build.stable, STABLE)
        self.assertNotIn(fork.build.fingerprint, self.book.cores)

    def test_after_committed_the_next_fork_is_of_the_conversation(self):
        core, _ = self.ready()
        first = self.start()
        fingerprint, gone = self.used(first, at=100, history=[{"at": 50, "reply": "Hello."}])
        self.assertEqual((fingerprint, gone), (core.fingerprint, []))
        self.assertEqual(self.book.exited(first.source, first.session), [], "kept: the conversation")
        second = self.start()
        self.assertEqual(second.source, first.session)
        self.assertEqual(second.thread["covered"], [(50, "Hello."), (100, "Hi!")])
        self.assertEqual(second.thread["turns"], 1)
        self.assertEqual(self.book.readers, {first.session: 1})

    def test_each_command_has_its_own_conversation(self):
        self.ready()
        self.ready(command=OTHER)
        self.used(self.start(), at=100)
        self.assertEqual(self.start(OTHER).thread, None)

    def test_a_conversation_no_longer_worth_it_goes_and_the_fork_is_of_the_core(self):
        cases = {
            "too many turns": lambda first: self.book.threads[first.core.fingerprint].update(
                turns=SavedSessions.THREAD_TURNS
            ),
            "idle too long": lambda first: setattr(self, "now", self.now + SavedSessions.THREAD_IDLE_S),
            "its file is gone": lambda first: self.on_disk.discard(first.session),
        }
        for name, spoil in cases.items():
            with self.subTest(name):
                self.setUp()
                core, _ = self.ready()
                first = self.start()
                self.used(first, at=100)
                self.book.exited(first.source, first.session)
                spoil(first)
                fork = self.start()
                self.assertEqual(fork.source, core.id)
                self.assertEqual(fork.forget, [first.session])
                self.assertEqual(self.book.threads, {})

    def test_a_conversation_of_a_replaced_core_is_not_forked_from(self):
        self.ready()
        first = self.start()
        self.used(first, at=100)
        self.book.exited(first.source, first.session)
        new, _ = self.ready(CHANGED)
        fork = self.start()
        self.assertEqual((fork.source, fork.forget), (new.id, [first.session]))

    def test_after_forgetting_nothing_said_or_known_before_is_forked_from(self):
        core, _ = self.ready()
        first = self.start()
        self.used(first, at=100)
        self.book.exited(first.source, first.session)
        self.assertEqual(sorted(self.book.forget()), sorted([core.id, first.session]))
        fork = self.start()
        self.assertEqual((fork.source, fork.thread, fork.build), (None, None, None))
        # The next request's own context makes the next core.
        self.ready(stable={"user_profile": {"memories": {}}})
        self.assertIsNotNone(self.start().source)

    def test_an_answer_on_its_way_when_something_is_forgotten_is_not_kept(self):
        """The request that asks to forget is itself a fork of what is forgotten."""
        core, _ = self.ready()
        asking = self.start()
        self.assertEqual(self.book.forget(), [])  # both still held by its process
        self.assertEqual(self.used(asking, at=200), (None, []))
        self.assertEqual(
            sorted(self.book.exited(asking.source, asking.session)), sorted([core.id, asking.session])
        )
        self.assertEqual(self.book.threads, {})

    def test_a_core_being_made_when_something_is_forgotten_is_not_used(self):
        core = self.book.refresh(COMMAND, STABLE)
        self.book.forget()
        self.assertEqual(self.book.core_made(core, True), (False, [core.id]))

    # ---- an answer made, used or not ------------------------------------------------
    def test_an_answer_is_kept_while_it_may_be_used_and_goes_after_pending_s(self):
        self.ready()
        fork = self.start()
        self.book.answered(fork.session, fork.core, None, [], "Hi!", STABLE)
        self.assertEqual(self.book.exited(fork.source, fork.session), [], "its answer may be used")
        self.assertEqual(self.book.expire(), [])
        self.now += SavedSessions.PENDING_S
        self.assertEqual(self.book.expire(), [fork.session])
        self.assertEqual(self.book.pending, {})

    def test_an_answer_used_with_another_speech_or_no_time_is_not_forked_from(self):
        for speech, at in (("Something else", 100), ("Hi!", None)):
            with self.subTest(speech=speech, at=at):
                self.setUp()
                self.ready()
                fork = self.start()
                self.book.exited(fork.source, fork.session)
                self.book.answered(fork.session, fork.core, None, [], "Hi!", STABLE)
                self.assertEqual(self.book.commit(fork.session, at, speech), (None, [fork.session]))
                self.assertEqual(self.book.threads, {})

    def test_an_answer_still_being_written_goes_when_its_process_exits(self):
        self.ready()
        fork = self.start()
        self.book.answered(fork.session, fork.core, None, [], "Hi!", STABLE)
        self.assertEqual(self.book.commit(fork.session, 100, "No."), (None, []))
        self.assertEqual(self.book.exited(fork.source, fork.session), [fork.session])

    def test_committing_an_answer_not_pending_changes_nothing(self):
        self.ready()
        self.assertEqual(self.book.commit("unknown", 100, "Hi!"), (None, []))
        self.assertEqual(self.book.commit(None, 100, "Hi!"), (None, []))

    def test_committing_expires_stale_answers_too(self):
        self.ready()
        stale, fresh = self.start(), self.start()
        for fork in (stale, fresh):
            self.book.exited(fork.source, fork.session)
        self.book.answered(stale.session, stale.core, None, [], "Old", STABLE)
        self.now += SavedSessions.PENDING_S
        self.book.answered(fresh.session, fresh.core, None, [], "Hi!", STABLE)
        self.assertEqual(self.book.commit(fresh.session, 100, "Hi!")[1], [stale.session])

    def test_a_superseded_conversation_goes_once_nothing_reads_it(self):
        self.ready()
        first = self.start()
        self.used(first, at=100)
        self.book.exited(first.source, first.session)
        second, reader = self.start(), self.start()
        self.assertEqual(reader.source, first.session)
        fingerprint, gone = self.used(second, at=200, history=[{"at": 100, "reply": "Hi!"}])
        self.assertEqual(gone, [], "two live processes started from it")
        self.assertEqual(self.book.exited(second.source, second.session), [])
        self.assertEqual(self.book.exited(reader.source, reader.session), [first.session, reader.session])
        self.assertEqual(self.book.threads[fingerprint]["base"], second.session)
        self.assertEqual(self.book.threads[fingerprint]["turns"], 2)

    # ---- cores ---------------------------------------------------------------------
    def test_a_core_is_made_again_only_when_the_stable_context_changes(self):
        core, _ = self.ready()
        self.assertIsNone(self.book.refresh(COMMAND, STABLE))
        new = self.book.refresh(COMMAND, CHANGED)
        self.assertEqual(new.stable, CHANGED)
        self.assertIsNone(self.book.refresh(COMMAND, CHANGED), "already being made")
        self.assertEqual(self.book.core_made(new, True), (True, [core.id]))
        self.assertIs(self.book.cores[core.fingerprint], new)
        self.assertEqual(self.book.building, {})

    def test_another_command_is_another_core(self):
        core, _ = self.ready()
        other = self.book.refresh(OTHER, STABLE)
        self.assertNotEqual(other.fingerprint, core.fingerprint)
        self.assertEqual(self.book.core_made(other, True), (True, []))
        self.assertEqual(len(self.book.cores), 2)

    def test_a_replaced_core_goes_once_its_forks_have_exited(self):
        old, _ = self.ready()
        fork = self.start()
        new, gone = self.ready(CHANGED)
        self.assertEqual(gone, [], "a live process started from it")
        self.assertEqual(self.book.exited(fork.source, fork.session), [old.id, fork.session])
        self.assertIs(self.book.cores[new.fingerprint], new)

    def test_a_core_made_for_an_older_context_never_replaces_a_newer_one(self):
        older, newer = Core(COMMAND, {"v": 1}), Core(COMMAND, {"v": 2})
        self.assertEqual(self.book.core_made(newer, True), (True, []))
        self.assertEqual(self.book.core_made(older, True), (False, [older.id]))
        self.assertIs(self.book.cores[newer.fingerprint], newer)

    def test_a_core_that_failed_is_not_used_and_goes(self):
        core = self.book.refresh(COMMAND, STABLE)
        self.assertEqual(self.book.core_made(core, False), (False, [core.id]))
        self.assertEqual((self.book.cores, self.book.building), ({}, {}))

    # ---- close ---------------------------------------------------------------------
    def test_close_gives_every_session_kept_and_keeps_nothing_after(self):
        core, _ = self.ready()
        first = self.start()
        self.used(first, at=100)
        self.book.exited(first.source, first.session)
        waiting, running = self.start(), self.start()
        self.book.exited(waiting.source, waiting.session)
        self.book.answered(waiting.session, waiting.core, waiting.thread, [], "Unused", STABLE)
        self.assertEqual(sorted(self.book.close()), sorted([core.id, first.session, waiting.session]))
        self.assertEqual(self.book.exited(running.source, running.session), [running.session])
        self.book.answered(running.session, running.core, None, [], "Late", STABLE)
        self.assertEqual(self.book.pending, {})
        self.assertIsNone(self.book.refresh(COMMAND, CHANGED))
        late = Core(COMMAND, CHANGED)
        self.assertEqual(self.book.core_made(late, True), (False, [late.id]))

    def test_exchange_keys_tell_two_exchanges_of_the_same_second_apart(self):
        self.assertNotEqual(exchange_key({"at": 1, "reply": "A"}), exchange_key({"at": 1, "reply": "B"}))
        self.assertEqual(exchange_key({"at": 1, "reply": "x" * 500}), (1, "x" * 400))


if __name__ == "__main__":
    unittest.main()
