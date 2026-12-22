"""The Claude CLI planner's saved sessions: what a new process forks from, and when each goes.

Every request's process is a fork (`claude --resume <source> --fork-session --session-id
<new id>`) that saves its own session, so the next request can fork from it. Three kinds of
saved session are worth keeping:

- a core per planner command (its fingerprint): one saved conversation holding the stable
  context, so that context is read from the prompt cache instead of written again. A fork
  reuses the system prompt recorded in its core, so a core belongs to one exact command and
  is made again whenever that command or the stable context changes;
- the conversation of each command: the session of the last request whose answer was used
  (committed), so earlier turns are read from the cache too. After THREAD_TURNS turns, or
  THREAD_IDLE_S without one, the next request forks from the core again;
- answers made but not yet known to be used (pending), for PENDING_S.

Every other session is deleted, and a kept one once it is replaced, but only when no live
process still writes it or was started from it.

SavedSessions only decides. Its methods are told what happened (a process is about to
start, an answer came back or was used, a process exited, a core is ready) and return the
session ids that may be deleted now; the planner starts the processes and deletes the files
(forget_session). The only thing it asks the outside is whether a session's file is still
there (`on_disk`): another planner's start may have swept it.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import NamedTuple
import uuid

# The CLI's names for saved sessions; nothing else in its folder is ever deleted.
SESSION_NAME = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
# At start, what an earlier run left behind and was not written for this long is swept away.
SWEEP_AGE_S = 3600


def core_fingerprint(command):
    return hashlib.sha256(json.dumps(command).encode()).hexdigest()[:16]


class Core:
    """One saved core session: its id, the command it was made for, its stable context."""

    made = itertools.count()

    def __init__(self, command, stable):
        self.id = str(uuid.uuid4())
        self.fingerprint = core_fingerprint(command)
        self.stable = stable
        # Newer cores replace older ones, whichever finishes first.
        self.generation = next(Core.made)


def exchange_key(entry):
    """What identifies one exchange of the history: when it happened (whole seconds) and
    what was answered, so two exchanges of the same second stay apart."""
    return (entry.get("at"), str(entry.get("reply") or "")[:400])


class Fork(NamedTuple):
    """What a new process starts from (SavedSessions.fork)."""

    core: Core | None  # the core of its command, None while there is none
    thread: dict | None  # the conversation it forks from (a copy), or None
    source: str | None  # the session it resumes: the conversation's, else the core's
    session: str | None  # the id it saves its own session under (None without a source)
    forget: list  # sessions that may be deleted now
    build: Core | None  # a core to make now, in the background


class SavedSessions:
    # Each request is forked from the conversation so far. After this many turns, or this
    # long without one, the next request starts again from the core with the history sent
    # as data.
    THREAD_TURNS = 10
    THREAD_IDLE_S = 600
    # A request's answer not known to be used within this time is not (its session goes).
    PENDING_S = 60

    def __init__(self, on_disk, clock=time.time):
        self.on_disk = on_disk
        self.clock = clock
        self.lock = threading.Lock()
        self.closed = False
        # The stable context of the latest request.
        self.stable = None
        # The core session of each command (by fingerprint), and the cores being made.
        self.cores = {}
        self.building = {}
        # The conversation of each command: {"base": its session, "core": the core's id,
        # "covered": the exchanges it holds, "turns", "stable", "at": when it was used}.
        self.threads = {}
        # Answers not yet known to be used: their session -> what the conversation would be.
        self.pending = {}
        # Sessions processes were started from (id -> how many still run), the sessions of
        # processes still running (they may still write them), and those no longer needed,
        # deleted once neither holds them.
        self.readers = {}
        self.live = set()
        self.retired = set()
        # After forget(): the sessions that were running then, whose answers are not kept,
        # and the generation a core must be newer than to be used.
        self.stale = set()
        self.forgotten = -1

    # ---- what the planner calls ----------------------------------------------------
    def fork(self, command):
        """A process for `command` is about to start: what it forks from. Each fork must be
        reported to exited() once its process has exited, or failed to start."""
        fingerprint = core_fingerprint(command)
        gone = []
        with self.lock:
            core = self.cores.get(fingerprint)
            if core is not None and not self.on_disk(core.id):
                # Swept by another planner's start (unused for an hour): made again.
                del self.cores[fingerprint]
                core = None
            conversation = self._conversation(fingerprint, core, gone) if core is not None else None
            source = conversation["base"] if conversation else core.id if core else None
            session = None
            if source:
                # Counted before the process starts, so it is not deleted under it.
                self.readers[source] = self.readers.get(source, 0) + 1
                # When its answer is used, the next request forks from it.
                session = str(uuid.uuid4())
                self.live.add(session)
            build = self._new_core(command, self.stable) if core is None and self.stable is not None else None
        return Fork(core, conversation, source, session, gone, build)

    def exited(self, source, session):
        """A process started from `source` that saved `session` has exited (either may be
        None). Returns the sessions that may be deleted now."""
        gone = []
        with self.lock:
            if session:
                self.live.discard(session)
                self.stale.discard(session)
                if session not in self.pending and not self._kept(session):
                    self.retired.add(session)
            if source:
                left = self.readers.get(source, 1) - 1
                if left > 0:
                    self.readers[source] = left
                else:
                    self.readers.pop(source, None)
            for done in (source, session):
                if done in self.retired and not self.readers.get(done) and done not in self.live:
                    self.retired.discard(done)
                    gone.append(done)
        return gone

    def answered(self, session, core, thread, history, speech, stable):
        """A fork of `core` (and of the conversation `thread`, or None) that saved `session`
        answered `speech` to a request whose history was `history`: kept for commit()
        until it expires (PENDING_S)."""
        covered = {tuple(key) for key in thread["covered"]} if thread else set()
        held = covered | {exchange_key(e) for e in history if e.get("at") is not None}
        with self.lock:
            if self.closed or session in self.stale:
                return
            self.pending[session] = {
                "fingerprint": core.fingerprint,
                "core": core.id,
                "covered": sorted(held, key=repr),
                "turns": (thread["turns"] if thread else 0) + 1,
                "speech": speech,
                "stable": stable,
                "made": self.clock(),
            }

    def commit(self, session, at, speech):
        """The pipeline used the answer of `session` (when `speech` is the one it made) and
        kept its exchange in the history at `at`: it becomes its command's conversation.
        Returns (that command's fingerprint, or None when the answer is not used; the
        sessions that may be deleted now)."""
        gone = []
        with self.lock:
            done = self.pending.pop(session, None) if session else None
            if done is None:
                return None, gone
            fingerprint = done["fingerprint"]
            if done["speech"] != (speech or "") or at is None or self.closed:
                # Not this answer, or an exchange that cannot be told apart: not used.
                self._retire(session, gone)
                fingerprint = None
            else:
                old = self.threads.get(fingerprint)
                self.threads[fingerprint] = {
                    "base": session,
                    "core": done["core"],
                    "covered": done["covered"] + [exchange_key({"at": at, "reply": speech})],
                    "turns": done["turns"],
                    "stable": done["stable"],
                    "at": self.clock(),
                }
                if old:
                    self._retire(old["base"], gone)
            self._expire(gone)
        return fingerprint, gone

    def expire(self):
        """Answers not used within PENDING_S are not. Returns the sessions that may go now."""
        gone = []
        with self.lock:
            self._expire(gone)
        return gone

    def forget(self):
        """Something was forgotten: nothing said or known until now is forked from again.
        The next request starts afresh, and a core is made from its own context. Returns
        the sessions that may be deleted now."""
        gone = []
        with self.lock:
            held = [c.id for c in self.cores.values()] + [t["base"] for t in self.threads.values()]
            held += list(self.pending)
            self.cores, self.threads, self.pending, self.building = {}, {}, {}, {}
            self.stable = None
            self.stale = set(self.live)
            self.forgotten = next(Core.made)
            for session in held:
                self._retire(session, gone)
        return gone

    def refresh(self, command, stable):
        """A request of `command` had the stable context `stable`. Returns a core to make
        now when the command's core holds another context (or there is none), else None."""
        with self.lock:
            self.stable = stable
            core = self.cores.get(core_fingerprint(command))
            if core is not None and core.stable == stable:
                return None
            return self._new_core(command, stable)

    def core_made(self, core, ok):
        """The process making `core` answered (ok) or failed. Returns (whether the core is
        used; the sessions that may be deleted now). A core made for an older stable context
        than the one in place is not used; the one it replaces goes once nothing reads it.
        A core not used is in the list: delete it once its process has exited."""
        gone = []
        with self.lock:
            if self.building.get(core.fingerprint) is core:
                del self.building[core.fingerprint]
            held = self.cores.get(core.fingerprint)
            newest = max(self.forgotten, held.generation if held is not None else -1)
            used = ok and not self.closed and core.generation > newest
            if used:
                self.cores[core.fingerprint] = core
                if held is not None:
                    self._retire(held.id, gone)
            else:
                gone.append(core.id)
        return used, gone

    def close(self):
        """Nothing is kept from now on. Returns every session that may be deleted now; one
        still written by a live process goes when it exits."""
        with self.lock:
            self.closed = True
            kept = [c.id for c in self.cores.values()] + [t["base"] for t in self.threads.values()]
            kept += list(self.pending) + [s for s in self.retired if s not in self.live]
            self.cores, self.threads, self.pending = {}, {}, {}
            self.retired = {s for s in self.retired if s in self.live}
        return kept

    # ---- under the lock --------------------------------------------------------------
    def _conversation(self, fingerprint, core, gone):
        """The conversation to fork from (a copy), or None; one no longer worth it is retired."""
        thread = self.threads.get(fingerprint)
        if thread is None:
            return None
        if (
            thread["core"] == core.id
            and thread["turns"] < self.THREAD_TURNS
            and self.clock() - thread["at"] < self.THREAD_IDLE_S
            and self.on_disk(thread["base"])
        ):
            return dict(thread)
        del self.threads[fingerprint]
        self._retire(thread["base"], gone)
        return None

    def _new_core(self, command, stable):
        """A core to make for `command`, unless one with this context is being made."""
        fingerprint = core_fingerprint(command)
        making = self.building.get(fingerprint)
        if self.closed or (making is not None and making.stable == stable):
            return None
        core = self.building[fingerprint] = Core(command, stable)
        return core

    def _expire(self, gone):
        now = self.clock()
        stale = [s for s, p in self.pending.items() if now - p["made"] >= self.PENDING_S]
        for session in stale:
            del self.pending[session]
            self._retire(session, gone)

    def _kept(self, session_id):
        """A conversation's or a core's session."""
        return any(t["base"] == session_id for t in self.threads.values()) or any(
            c.id == session_id for c in self.cores.values()
        )

    def _retire(self, session_id, gone):
        """No longer needed: into `gone` now, or once the process writing it and the last
        one started from it have exited."""
        if self.readers.get(session_id) or session_id in self.live:
            self.retired.add(session_id)
        else:
            gone.append(session_id)


# ---- the files ---------------------------------------------------------------------
def session_folder(cwd):
    """The folder where the CLI saves the sessions of processes started in `cwd`."""
    base = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    return base / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(Path(cwd).resolve()))


def forget_session(session_id, folder):
    """Delete one saved session of the planner's folder."""
    if not SESSION_NAME.match(str(session_id)):
        return
    (folder / (session_id + ".jsonl")).unlink(missing_ok=True)
    shutil.rmtree(folder / session_id, ignore_errors=True)


def sweep_sessions(folder, older_than=SWEEP_AGE_S, now=None):
    """Delete the saved sessions of the planner's folder not written for `older_than`
    seconds (a session in use is touched each time a process starts from it). Only that
    folder, and only files named as the CLI names sessions. Returns how many went."""
    now = time.time() if now is None else now
    swept = 0
    try:
        found = list(folder.iterdir())
    except OSError:
        return 0
    for path in found:
        name = path.name[: -len(".jsonl")] if path.name.endswith(".jsonl") else path.name
        if not SESSION_NAME.match(name):
            continue
        try:
            if now - path.stat().st_mtime < older_than:
                continue
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            swept += 1
        except OSError:
            continue
    return swept
