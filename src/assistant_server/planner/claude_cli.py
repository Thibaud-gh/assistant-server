"""The Claude planner (Sonnet by default) through the headless `claude` CLI.

It runs on the user's own Claude subscription login (`claude auth login`), never an API
key: variables that would make the CLI bill an API account (CLAUDE_CODE_*, ANTHROPIC_*)
are stripped from its environment (claude_env). The model returns the constrained JSON
plan (--json-schema); the host validates every action before anything is carried out.

Each request runs in a CLI process started when listening starts (stream-json input keeps
an idle process waiting), so the CLI's start-up and tool connections are paid while the
request is spoken. Each process is a fork of a core session holding the stable context
(Core), and of the conversation so far when its last answer was used (committed), so
both are read from the prompt cache instead of being written again.

An integration subclasses ClaudeCLIPlanner and overrides its plug-in points: the
standing rules and the skills' instructions, the tool servers and account connectors it
offers, the response schema, its own request shape (mode_of) and environment (variant),
what a request reads through its tools (_on_block) and what the plan becomes after
validation (_finish). See notes/public-interface-spec.md, section 6.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid

from ..clock_tool import fast_answer
from ..config import current
from ..skills.store import EditRefused, check_edits
from ..tool_timing import ToolTiming
from .actions import CATALOG, tolerate_mixed_slots
from .contract import (
    Cancelled,
    CloudLimit,
    CloudUnavailable,
    custom_mode_of,
    instructions,
    spoken_text,
    stable_context,
    turn_input,
)

CLAUDE_MODELS = ("sonnet", "haiku", "opus", "fable", "claude")
# A change to a screen is sent as edits, and a find text that is not exactly in the page
# is a likely slip, not a rare one. The process that made the plan is still there
# (stream-json input), so it is told what did not fit and asked once more: the first
# exchange is read from the prompt cache and only the new plan is written (a second
# answer begins about 1.7 s after the note). A second refusal fails the turn.
EDIT_AGAIN = (
    "Your plan was not carried out and nothing was said: %s. Send the whole plan again, with the "
    "same speech and the other actions as they were; write that edit again from the html you were "
    "given, or send the complete html instead of edits; or correct that action's code."
)
USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
LIMIT_TEXT = re.compile(r"usage limit|limit reached|hit your limit|rate limit|out of (extra )?usage", re.I)
SIGNED_OUT = re.compile(r"not logged in|please run /login|invalid api key|authentication", re.I)
MAX_WEB_CALLS = 6


def is_claude_model(model):
    return isinstance(model, str) and model.lower().startswith(CLAUDE_MODELS)


def claude_env():
    # A desktop Claude session's variables (CLAUDE_CODE_SIMPLE, its proxy base URL) would
    # force API-key auth; the CLI must use its own subscription login.
    return {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE", "ANTHROPIC_"))}


def claude_executable():
    return shutil.which("claude") or next(
        (
            str(p)
            for p in (Path.home() / ".local/bin/claude", Path("/usr/local/bin/claude"))
            if p.is_file() and os.access(p, os.X_OK)
        ),
        None,
    )


def connector_tool(server, tool=None):
    """The CLI's name for a claude.ai connector (and one of its tools)."""
    return "mcp__claude_ai_" + re.sub(r"[^A-Za-z0-9]", "_", server) + ("__" + tool if tool else "")


def list_connectors(timeout=40):
    """Names of the claude.ai connectors connected on the CLI's account."""
    executable = claude_executable()
    if not executable:
        return []
    try:
        done = subprocess.run(
            [executable, "mcp", "list"], env=claude_env(), capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [
        match[1].strip() for match in re.finditer(r"^claude\.ai (.+?): \S+ - .*Connected", done.stdout, re.M)
    ]


def answer_shape(answer):
    """Which fields an answer had, never what they held: enough to see in the log why
    the CLI refused it (a field in the wrong place, a call that is not a plan)."""

    def fields(value):
        if not isinstance(value, dict):
            return type(value).__name__
        return sorted(key + ("=null" if item is None else "") for key, item in value.items())

    if not isinstance(answer, dict) or not isinstance(answer.get("actions"), list):
        return {"fields": fields(answer)}
    return {
        "fields": fields(answer),
        "actions": [
            (
                {"action": str(item.get("action"))[:40], "arguments": fields(item.get("arguments"))}
                if isinstance(item, dict)
                else type(item).__name__
            )
            for item in answer["actions"][:4]
        ],
    }


def clock_label(epoch):
    """Reset epoch -> '8:05 PM' (the format retry_epoch understands)."""
    return time.strftime("%I:%M %p", time.localtime(epoch)).lstrip("0")


def limit_error(text, reset=None, reason="usage_limit"):
    retry = clock_label(reset) if reset else None
    if retry is None:
        match = re.search(r"resets?\s+(?:at\s+)?(\d{1,2}(?::\d{2})?)\s*([ap]m)", text or "", re.I)
        retry = f"{match[1]} {match[2].upper()}" if match else None
    return CloudUnavailable("Claude usage limit reached", retry_at=retry, reason=reason)


# Files the CLI reads as project instructions when it finds them in the folder it
# runs in or in any folder above it.
CONTEXT_FILES = ("AGENTS.md", "CLAUDE.md", "CLAUDE.local.md")


def context_files(folder):
    """Instruction files the CLI would pick up when started in `folder`."""
    folder = Path(folder).resolve()
    return [
        str(above / name)
        for above in (folder, *folder.parents)
        for name in CONTEXT_FILES
        if (above / name).exists()
    ]


def planner_cwd(directory, log=lambda *a, **kw: None):
    """An empty folder outside any repository for the CLI to run in.

    Started inside a repository, the CLI adds the repository's AGENTS.md or CLAUDE.md (a
    developer's notes) to every request: thousands of tokens the planner has no use for,
    placed after the cached prompt, so processed again on each turn (measured: about
    6,400 tokens written to the cache per request inside a repository, 940 outside it).
    A folder below one that holds such a file is refused in favour of `directory`/cwd.
    ASSISTANT_SERVER_PLANNER_CWD names the folder; ~/.cache/assistant-server/planner-cwd
    by default.
    """
    wanted = Path(
        os.environ.get("ASSISTANT_SERVER_PLANNER_CWD") or Path.home() / ".cache/assistant-server/planner-cwd"
    )
    try:
        wanted.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError:
        wanted = None
    if wanted is None or context_files(wanted):
        wanted = Path(directory) / "cwd"
        wanted.mkdir(exist_ok=True, mode=0o700)
    found = context_files(wanted)
    if found:
        log("gpt.context_files", cwd=str(wanted), files=found)
    return wanted


class Worker:
    """One CLI process for a single request, usually started before the request is known."""

    def __init__(self, command, cwd, key):
        self.key = key
        self.started = time.monotonic()
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            env=claude_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.events = queue.Queue()
        self.stderr = []
        threading.Thread(target=self._read, daemon=True, name="claude-out").start()
        threading.Thread(target=self._drain, daemon=True, name="claude-err").start()

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if isinstance(message, dict):
                    self.events.put(message)
        finally:
            self.process.stdout.close()
            self.events.put({"type": "transport_closed"})

    def _drain(self):
        try:
            for line in self.process.stderr:
                if len(self.stderr) < 50:
                    self.stderr.append(line.rstrip()[:300])
        finally:
            self.process.stderr.close()

    def alive(self):
        return self.process.poll() is None

    def send(self, text):
        self.process.stdin.write(
            json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n"
        )
        self.process.stdin.flush()

    def finish(self, kill=False, then=None):
        """Close input and reap in the background (the CLI takes ~0.7 s to exit); `then`
        is called once the process has exited (it no longer writes its session)."""
        try:
            self.process.stdin.close()
        except OSError:
            pass
        if kill:
            self.process.terminate()

        def reap():
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            finally:
                if then is not None:
                    then()

        threading.Thread(target=reap, daemon=True).start()


# A core session: one saved conversation per planner command holding the stable context
# (contract.STABLE_KEYS); each request's process is a fork of it (--resume --fork-session),
# so that context is read from the prompt cache instead of written again, and a turn
# carries only what changed (measured: about 0.1 s faster and half the uncached input of
# a fresh process). A fork reuses the system prompt recorded in its core, so a core
# belongs to one exact command (rule book, schema, tools) and is rebuilt by code whenever
# that command or the stable context changes: never by hand.
CORE_NOTE = (
    "Household context for every request in this conversation. Requests below leave out "
    "user_profile, long_term_memory and saved_skills while they are as here, and carry them when they "
    "changed: the newer ones then apply. The earlier requests and answers of this "
    "conversation are the history; a request carries in recent_interactions only exchanges "
    'that are not already here. This is not a request: answer with speech "OK", no actions '
    "and no memory updates."
)


class Core:
    """One saved core session: its id, the command it was made for, its stable context."""

    made = itertools.count()

    def __init__(self, command, stable):
        self.id = str(uuid.uuid4())
        self.fingerprint = core_fingerprint(command)
        self.stable = stable
        # Newer cores replace older ones, whichever finishes first.
        self.generation = next(Core.made)


def core_fingerprint(command):
    return hashlib.sha256(json.dumps(command).encode()).hexdigest()[:16]


def exchange_key(entry):
    """What identifies one exchange of the history: when it happened (whole seconds) and
    what was answered, so two exchanges of the same second stay apart."""
    return (entry.get("at"), str(entry.get("reply") or "")[:400])


# Every request's process saves its session in the CLI's project folder of the planner's
# folder (a fork must be saved for the next request to fork from it). The planner deletes
# each one it no longer needs; at start, what an earlier run left behind is swept away.
SESSION_NAME = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
SWEEP_AGE_S = 3600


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


class ClaudeCLIPlanner(CloudLimit):
    # Processes are started when listening starts and the unused ones are ended
    # shortly after the turn, so nothing runs between conversations. One started
    # 1.5 s before the request answers as fast as one started minutes before.
    POOL = 2
    # After a turn ends the unused processes stay this long: a follow-up or a
    # continued request usually starts listening again within a few seconds.
    IDLE_RELEASE_S = 6
    # A safety net only: a process that somehow outlived its turn is not used.
    WARM_MAX_AGE_S = 600
    # How long a new core waits for the account's connectors before its first request.
    CORE_SETTLE_S = 2.5
    # Each request is forked from the conversation so far (its last answered request's
    # session), so earlier turns are read from the cache too. After this many turns, or
    # this long without one, the next request starts again from the core with the
    # history sent as data.
    THREAD_TURNS = 10
    THREAD_IDLE_S = 600
    # A request's answer not known to be used within this time is not (its session goes).
    PENDING_S = 60

    def __init__(self, model="sonnet", effort="medium", directory=None, log=lambda *a, **kw: None):
        if effort not in {"low", "medium", "high"}:
            effort = "medium"
        self.model = model
        self.effort = effort
        self.log = log
        self.directory = Path(directory if directory is not None else current().planner).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.directory.chmod(0o700)
        self.cwd = planner_cwd(self.directory, log)
        # Where the CLI saves the sessions of the processes started here.
        self.sessions = session_folder(self.cwd)
        self.start_lock = threading.Lock()
        self.warm_lock = threading.Lock()
        self.pool = []
        # The shape the next request most likely has: (the integration's mode, read only,
        # custom skills taking part).
        self.pool_key = (False, False, False)
        self.in_turn = False
        self.release_timer = None
        self.closed = False
        self.mcp_config = self.directory / "mcp.json"
        # Filled at start(): the claude.ai connectors connected on the CLI's account.
        self.connectors = []
        self._started = False
        # The core session of each planner command (core_fingerprint), the stable context
        # of the latest request, and the cores being made.
        self.cores = {}
        self.building = {}
        self.stable = None
        self.core_lock = threading.Lock()
        # The conversation each core's command is in (its last answered request's session),
        # and the sessions of requests answered but not yet known to be used.
        self.threads = {}
        self.pending = {}
        # The saved sessions processes are started from (id -> live processes), and those
        # no longer needed, deleted once no live process reads them.
        self.readers = {}
        self.retired = set()
        # The sessions of processes still running (they may still write them).
        self.live = set()
        self.timers = set()

    @property
    def label(self):
        lowered = self.model.lower()
        return next((name.title() for name in CLAUDE_MODELS[:-1] if name in lowered), "Claude")

    # ---- plug-in points ---------------------------------------------------------------
    @property
    def started(self):
        return self._started

    def prepare(self):
        """Once before the first request: start what the tool servers need."""

    # Names of the local tool servers (MCP) this planner offers: their tools are mcp__<name>__*.
    TOOL_SERVERS = ()

    def tool_servers(self):
        """{name: MCP server config} for TOOL_SERVERS, written for the CLI at start."""
        return {}

    def connector_names(self):
        """The account's connectors this planner uses (for the log)."""
        return []

    def _connector_flags(self, variant=None):
        """(allowed tools, disallowed tools, prompt notes) for the account's connectors.
        By default every connector is switched off."""
        return [], [connector_tool(name) for name in self.connectors], ""

    def base_instructions(self):
        """The standing rules, first in the system prompt."""
        return instructions()

    def active(self, key, variant=None):
        """The optional action sets a request of this shape is offered."""
        return {"custom"} if key[2] else set()

    def skill_instructions(self, key, variant=None):
        return CATALOG.developer_instructions(self.active(key, variant))

    def tool_note(self, key, variant=None):
        """What the system prompt says about the tools, after the skills' instructions."""
        return ""

    def schema(self, key, variant=None):
        """The response schema of a request of this shape."""
        schema = CATALOG.plan_schema(self.active(key, variant))
        if key[1]:
            for name in ["actions", "memory_updates"]:
                schema["properties"][name] = {**schema["properties"][name], "maxItems": 0}
        return tolerate_mixed_slots(schema)

    def variant(self):
        """What a process was started for besides its key (an integration's demo mode): a
        process of another variant is not used."""
        return None

    def mode_of(self, state):
        """The integration's own request shape, the first item of a process's key."""
        return False

    def prepare_state(self, state):
        """The state as this planner reads it (an integration adds its context)."""
        return state

    def validate_plan(self, plan, state):
        """The plan the host may carry out; raises ValueError when it may not."""
        return CATALOG.validate_plan(plan)

    @contextlib.contextmanager
    def _request(self, state, cancel):
        """One request's own context (what it reads through its tools), for the hooks below."""
        yield {}

    def _before_send(self, worker, state, cancel, request):
        """The request's process is chosen; the turn is sent next (it may wait here)."""

    def _claim(self, worker, request):
        """This process prepares this request (its tool calls are this request's)."""

    def _on_block(self, kind, block, tools, open_tools, counts, progress, request):
        """A content block of the stream: an assistant's tool call or a tool's result."""
        if kind == "assistant":
            self._tool_started(block, tools, open_tools, counts, progress)
        self._tool_finished(block, tools, open_tools)

    def _finish(self, plan, state, request):
        """(plan, extra metrics) once the plan is valid and its speech clean."""
        return plan, {}

    # ---- start --------------------------------------------------------------------------
    def start(self):
        self.prepare()
        servers = self.tool_servers()
        if servers:
            self.mcp_config.write_text(json.dumps({"mcpServers": servers}))
            self.mcp_config.chmod(0o600)
        if not claude_executable():
            raise RuntimeError("Claude CLI required; run `claude auth login`")
        if os.environ.get("ASSISTANT_SERVER_CLAUDE_CONNECTORS", "1") != "0":
            self.connectors = list_connectors()
        # Sessions an earlier run left behind (it stopped before deleting them).
        swept = sweep_sessions(self.sessions)
        self._started = True
        self.log(
            "gpt.ready",
            model=self.model,
            effort=self.effort,
            planner="claude-cli",
            connectors=self.connector_names(),
            sessions_swept=swept,
        )

    def _command(self, key, variant=None):
        allowed, blocked, notes = self._connector_flags(variant)
        system = (
            self.base_instructions()
            + "\n"
            + self.skill_instructions(key, variant)
            + self.tool_note(key, variant)
            + notes
        )
        # Without connectors only the local tool servers load; with them, every
        # connector that is not explicitly allowed above is disallowed by name.
        servers = (["--mcp-config", str(self.mcp_config)] if self.TOOL_SERVERS else []) + (
            [] if self.connectors else ["--strict-mcp-config"]
        )
        return [
            claude_executable() or "claude", "-p",
            "--model", self.model,
            "--effort", self.effort,
            "--no-session-persistence",
            "--setting-sources", "project",
            "--disable-slash-commands",
            *servers,
            "--tools", "WebSearch",
            "--allowedTools", "WebSearch", *["mcp__" + name for name in self.TOOL_SERVERS], *allowed,
            *(["--disallowedTools", *blocked] if blocked else []),
            "--system-prompt", system,
            "--json-schema", json.dumps(self.schema(key, variant)),
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
        ]  # fmt: skip

    def _usable(self, worker, key):
        return (
            worker.key == key
            and worker.alive()
            and time.monotonic() - worker.started < self.WARM_MAX_AGE_S
            # A process started for another variant (demo mode switched) is not this one.
            and getattr(worker, "variant", None) == self.variant()
        )

    def _worker(self, key, thread=True):
        """A process for one request of shape `key`: a fork of the conversation so far, else
        of the core session, else (no core yet) a fresh process that saves nothing."""
        variant = self.variant()
        command = self._command(key, variant)
        fingerprint = core_fingerprint(command)
        gone = None
        with self.core_lock:
            core = self.cores.get(fingerprint)
            if core is not None and not self._saved(core.id):
                # Swept by another planner's start (unused for an hour): made again.
                del self.cores[fingerprint]
                core = None
            conversation = None
            if core is not None and thread:
                conversation, gone = self._thread_locked(fingerprint, core)
            source = conversation["base"] if conversation else core.id if core else None
            session = None
            if source:
                # Counted before the process starts, so it is not deleted under it.
                self.readers[source] = self.readers.get(source, 0) + 1
                # Its own session is saved under an id chosen here: when its answer is
                # used, the next request forks from it; otherwise it goes when it exits.
                session = str(uuid.uuid4())
                self.live.add(session)
            stable = self.stable
        self._forget(gone)
        if core is None and stable is not None:
            self._make_core(command, stable)
        line = command
        if source:
            line = [part for part in command if part != "--no-session-persistence"]
            line += ["--resume", source, "--fork-session", "--session-id", session]
            self._touch(source)
        try:
            worker = Worker(line, self.cwd, key)
        except BaseException:
            self._exited(source, session)
            raise
        worker.variant, worker.command, worker.core, worker.thread = variant, command, core, conversation
        worker.source, worker.session = source, session
        return worker

    # ---- saved sessions ------------------------------------------------------------
    def _saved(self, session_id):
        return (self.sessions / (session_id + ".jsonl")).exists()

    def _touch(self, session_id):
        """A session in use is never swept (sweep_sessions goes by the time it was written)."""
        with contextlib.suppress(OSError):
            os.utime(self.sessions / (session_id + ".jsonl"))

    def _forget(self, *session_ids):
        for session_id in session_ids:
            if session_id:
                forget_session(session_id, self.sessions)

    def _end(self, worker, kill=False):
        """End a process; its session goes once it has exited, unless its answer is in use."""
        worker.finish(
            kill=kill,
            then=lambda: self._exited(getattr(worker, "source", None), getattr(worker, "session", None)),
        )

    def _exited(self, source, session):
        """A process started from `source` that saved `session` has exited."""
        gone = []
        with self.core_lock:
            if session:
                self.live.discard(session)
                if session not in self.pending and not self._kept_locked(session):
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
        self._forget(*gone)

    def _kept_locked(self, session_id):
        """A conversation's or a core's session (core_lock held)."""
        return any(t["base"] == session_id for t in self.threads.values()) or any(
            c.id == session_id for c in self.cores.values()
        )

    def _retire_locked(self, session_id):
        """No longer needed: deleted now, or once the process writing it and the last one
        started from it have exited. Returns it when it can go now (core_lock held; delete
        it after releasing the lock)."""
        if self.readers.get(session_id) or session_id in self.live:
            self.retired.add(session_id)
            return None
        return session_id

    def _later(self, delay, action):
        def run():
            self.timers.discard(timer)
            action()

        timer = threading.Timer(delay, run)
        timer.daemon = True
        self.timers.add(timer)
        timer.start()

    def _expire_pending(self):
        """Answers not used within PENDING_S are not: their sessions go."""
        now = time.time()
        with self.core_lock:
            stale = [s for s, p in self.pending.items() if now - p["made"] >= self.PENDING_S]
            for session in stale:
                del self.pending[session]
            gone = [self._retire_locked(s) for s in stale]
        self._forget(*gone)

    # ---- the conversation's session ------------------------------------------------
    def _thread_locked(self, fingerprint, core):
        """(the conversation to fork the next request from, or None; a session to delete
        once core_lock is released). One no longer worth it is retired."""
        thread = self.threads.get(fingerprint)
        if thread is None:
            return None, None
        if (
            thread["core"] == core.id
            and thread["turns"] < self.THREAD_TURNS
            and time.time() - thread["at"] < self.THREAD_IDLE_S
            and self._saved(thread["base"])
        ):
            return dict(thread), None
        del self.threads[fingerprint]
        return None, self._retire_locked(thread["base"])

    def _drop_thread(self, fingerprint, base):
        """The conversation's session `base` must not be used again."""
        with self.core_lock:
            thread = self.threads.get(fingerprint)
            if thread is None or thread["base"] != base:
                return
            del self.threads[fingerprint]
            gone = self._retire_locked(base)
        self._forget(gone)

    @staticmethod
    def removed(thread, history):
        """Whether an exchange the conversation's session holds left the history (a
        forgotten memory takes its exchange with it, an integration may clear it): that
        session must not be used. Exchanges only aged out of the window do not count."""
        held = [tuple(key) for key in thread["covered"]]
        keys = {exchange_key(entry) for entry in history if isinstance(entry, dict)}
        times = [at for at, _ in keys if at is not None]
        if not times:
            return bool(held)
        oldest = min(times)
        return any(key not in keys and key[0] >= oldest for key in held)

    def committed(self, session=None, at=None, speech=None):
        """The pipeline used this request's answer (the same speech) and kept its exchange
        in the history at `at`: the next request forks from its session."""
        gone = []
        with self.core_lock:
            done = self.pending.pop(session, None) if session else None
            if done is None:
                return
            if done["speech"] != (speech or "") or at is None or self.closed:
                # Not this answer, or an exchange that cannot be told apart: not used.
                gone.append(self._retire_locked(session))
                done = None
            else:
                old = self.threads.get(done["fingerprint"])
                self.threads[done["fingerprint"]] = {
                    "base": session,
                    "core": done["core"],
                    "covered": done["covered"] + [exchange_key({"at": at, "reply": speech})],
                    "turns": done["turns"],
                    "stable": done["stable"],
                    "at": time.time(),
                }
                if old:
                    gone.append(self._retire_locked(old["base"]))
        self._forget(*gone)
        self._expire_pending()
        if done is None:
            return
        # The processes waiting for the next request of this command were forked from the
        # conversation before this answer: forks of this one take their place (the next
        # request comes after the user has spoken, by when they have started).
        with self.warm_lock:
            stale_workers = [
                w
                for w in self.pool
                if getattr(w, "core", None)
                and w.core.fingerprint == done["fingerprint"]
                and (w.thread or {}).get("base") != session
            ]
            for worker in stale_workers:
                self.pool.remove(worker)
                if not self.closed:
                    self.pool.append(self._spawn(worker.key))
        for worker in stale_workers:
            self._end(worker, kill=True)

    # ---- core sessions -------------------------------------------------------------
    def _refresh_core(self, command, stable):
        """After a request: when its stable context is not its core's, make the core again."""
        with self.core_lock:
            self.stable = stable
            core = self.cores.get(core_fingerprint(command))
        if core is None or core.stable != stable:
            self._make_core(command, stable)

    def _make_core(self, command, stable):
        """Make a core session in the background; it replaces the one before when ready."""
        fingerprint = core_fingerprint(command)
        with self.core_lock:
            making = self.building.get(fingerprint)
            if self.closed or (making is not None and making.stable == stable):
                return
            core = self.building[fingerprint] = Core(command, stable)
        threading.Thread(
            target=self._build_core, args=(core, command), daemon=True, name="claude-core"
        ).start()

    def _build_core(self, core, command):
        started = time.monotonic()
        made = [part for part in command if part != "--no-session-persistence"] + ["--session-id", core.id]
        worker = Worker(made, self.cwd, ("core",))
        result = None
        try:
            # The account's connectors attach about 0.8 s after start. A core asked before
            # then is cached with fewer tools than the forks have, and the forks then find
            # nothing of it in the cache.
            time.sleep(self.CORE_SETTLE_S if self.connectors else 0)
            worker.send(json.dumps({"household_context": core.stable, "note": CORE_NOTE}))
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                try:
                    event = worker.events.get(timeout=0.5)
                except queue.Empty:
                    continue
                if event.get("type") in ("result", "transport_closed"):
                    result = event
                    break
        finally:
            # A core that did not answer in time is not waited for.
            worker.finish(kill=result is None)
        made_ok = bool(result) and result.get("type") == "result" and not result.get("is_error")
        usage = (result or {}).get("usage") or {}
        gone = []
        with self.core_lock:
            if self.building.get(core.fingerprint) is core:
                del self.building[core.fingerprint]
            held = self.cores.get(core.fingerprint)
            # A core made for an older stable context than the one in place is not used.
            used = made_ok and not self.closed and (held is None or held.generation < core.generation)
            if used:
                self.cores[core.fingerprint] = core
                if held is not None:
                    gone.append(self._retire_locked(held.id))
            else:
                gone.append(core.id)
        self.log(
            "claude.core_ready" if made_ok else "claude.core_failed",
            core=core.fingerprint,
            took_ms=round((time.monotonic() - started) * 1000),
            cache_write=usage.get("cache_creation_input_tokens"),
            cache_read=usage.get("cache_read_input_tokens"),
            error=None if made_ok else str((result or {}).get("result") or (result or {}).get("type"))[:200],
            **({} if used or not made_ok else {"superseded": True}),
        )
        if not used:
            # Deleted once its process no longer writes it.
            with contextlib.suppress(subprocess.SubprocessError, OSError):
                worker.process.wait(timeout=15)
        self._forget(*gone)

    # ---- the process pool ----------------------------------------------------------
    def _spawn(self, key):
        worker = self._worker(key)
        self.log("claude.process_started", pool=len(self.pool) + 1)
        return worker

    def listening(self, custom=None):
        """Listening started: have POOL processes booting while the request is spoken.

        `custom` is whether custom skills will most likely take part in it ("available"
        or False: the skill store knows what is saved and open now). Without it the last
        request's way is assumed, which is wrong whenever a skill or picture opened or
        closed in between: such answers started from a cold process, 1.5 s late, and one
        that was a few milliseconds old had no account connectors yet."""
        if self.closed or not self.started:
            return
        discard = []
        with self.warm_lock:
            if self.release_timer:
                self.release_timer.cancel()
                self.release_timer = None
            self.in_turn = True
            if custom is not None:
                self.pool_key = (self.pool_key[0], False, custom)
            key = self.pool_key
            discard = [w for w in self.pool if not self._usable(w, key)]
            self.pool = [w for w in self.pool if self._usable(w, key)]
            while len(self.pool) < self.POOL:
                self.pool.append(self._spawn(key))
        for worker in discard:
            self._end(worker, kill=True)

    def idle(self):
        """The turn ended: end the unused processes unless listening starts again shortly."""
        with self.warm_lock:
            if self.release_timer:
                self.release_timer.cancel()
            timer = threading.Timer(self.IDLE_RELEASE_S, lambda: self._release(timer))
            timer.daemon = True
            self.release_timer = timer
            timer.start()
        self._expire_pending()

    def _release(self, timer=None):
        """End the unused processes: when the turn's release `timer` fires (unless listening
        started again meanwhile and cancelled it), and at close."""
        with self.warm_lock:
            if timer is not None and self.release_timer is not timer:
                # Listening started again while the timer was firing: its processes stay.
                return
            workers, self.pool = self.pool, []
            self.in_turn = False
            self.release_timer = None
        for worker in workers:
            self._end(worker, kill=True)
        if workers:
            self.log("claude.processes_ended", unused=len(workers))

    def _take(self, key):
        """(process, started beforehand?) for one request. While a turn is on, a
        spare is kept so a restarted plan (more speech, another hearing) finds one."""
        discard = []
        with self.warm_lock:
            ready = [w for w in self.pool if self._usable(w, key)]
            discard = [w for w in self.pool if w not in ready]
            # The oldest has had the longest to connect its tools.
            worker = ready.pop(0) if ready else None
            self.pool = ready
            if self.in_turn and not self.pool and not self.closed:
                self.pool.append(self._spawn(key))
        for stale in discard:
            self._end(stale, kill=True)
        if worker:
            return worker, True
        return self._worker(key), False

    def invalidate(self):
        # Every request is a fresh fork; nothing to retire.
        pass

    def select_effort(self, text):
        return self.effort

    # ---- one request ---------------------------------------------------------------
    def ask(
        self,
        text,
        state,
        cancel=None,
        progress=lambda *a, **kw: None,
        timeout=50,
        effort=None,
        read_only=False,
    ):
        state = self.prepare_state(state)
        cancel = cancel or threading.Event()
        if cancel.is_set():
            raise Cancelled()
        answer = None if state.get("_interaction_request") else fast_answer(text, progress=progress)
        if answer is not None:
            return answer
        if effort is not None and effort not in {"low", "medium", "high"}:
            raise ValueError("Invalid routed effort")
        cached = self.cloud_unavailable_error()
        if cached is not None:
            raise cached
        try:
            return self._ask(text, state, cancel, progress, timeout, read_only)
        except CloudUnavailable as error:
            self._mark_unavailable(error)
            raise

    def _ask(self, text, state, cancel, progress, timeout, read_only):
        with self.start_lock:
            if not self.started:
                self.start()
        # No lock from here on: requests are prepared side by side, each with its own
        # process and its own lookups (a first plan kept while a longer one is made).
        with self._request(state, cancel) as request:
            if cancel.is_set():
                raise Cancelled()
            mode = self.mode_of(state)
            custom = custom_mode_of(state)
            key = (mode, bool(read_only), custom)
            worker, prewarmed = self._take(key)
            self._before_send(worker, state, cancel, request)
            self._claim(worker, request)
            tools = ToolTiming(progress)
            progress("gpt.reasoning", effort=self.effort)
            started = time.perf_counter()
            first = None
            open_tools = {}
            # answers_written: how often the plan was written out. More than once when the
            # CLI refused one that did not fit the schema, or its edits were refused (EDIT_AGAIN).
            counts = {**request.get("counts", {}), "clock_calls": 0, "web_calls": 0, "answers_written": 0}
            limit_info = {}
            finished = False
            # What an earlier answer of this request cost, when its edits were refused
            # and the planner was asked again (EDIT_AGAIN), and why.
            spent, asked_again, refused_shape, written = {}, None, None, None
            process_age = round((time.monotonic() - worker.started) * 1000)
            try:
                stable = stable_context(state)
                history = [e for e in state.get("recent_interactions") or [] if isinstance(e, dict)]
                thread = getattr(worker, "thread", None)
                if thread and self.removed(thread, history):
                    # The conversation's session holds an exchange that is gone: a fork of
                    # the core instead, with the history as data.
                    self._end(worker, kill=True)
                    self._drop_thread(worker.core.fingerprint, thread["base"])
                    worker, prewarmed, thread = self._worker(key, thread=False), False, None
                    self._claim(worker, request)
                core = getattr(worker, "core", None)
                covered = {tuple(k) for k in thread["covered"]} if thread else set()
                sent = [e for e in history if exchange_key(e) not in covered] if thread else None
                known = thread["stable"] if thread else (core.stable if core else None)
                worker.send(json.dumps(turn_input(text, state, read_only, known=known, history=sent)))
                if getattr(worker, "command", None):
                    # The core is made again by code when what it holds changed.
                    self._refresh_core(worker.command, stable)
                deadline = time.monotonic() + timeout
                while True:
                    if cancel.is_set():
                        raise Cancelled()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Claude turn timeout")
                    try:
                        event = worker.events.get(timeout=min(0.05, remaining))
                    except queue.Empty:
                        continue
                    kind = event.get("type")
                    if kind == "transport_closed":
                        detail = " ".join(worker.stderr)[-300:]
                        if SIGNED_OUT.search(detail):
                            raise CloudUnavailable("Claude CLI signed out", reason="signed_out")
                        if LIMIT_TEXT.search(detail):
                            raise limit_error(detail)
                        raise RuntimeError("Claude CLI exited: " + detail)
                    if kind == "rate_limit_event":
                        limit_info = event.get("rate_limit_info") or {}
                        if limit_info.get("status") == "rejected":
                            raise limit_error("", limit_info.get("resetsAt"))
                        continue
                    if kind == "assistant":
                        if first is None:
                            first = (time.perf_counter() - started) * 1000
                            progress("gpt.first_token", duration_ms=round(first, 2))
                        for block in (event.get("message") or {}).get("content") or []:
                            if isinstance(block, dict) and block.get("name") == "StructuredOutput":
                                counts["answers_written"] += 1
                                written = block.get("input")
                            self._on_block("assistant", block, tools, open_tools, counts, progress, request)
                        continue
                    if kind == "user":
                        for block in (event.get("message") or {}).get("content") or []:
                            if isinstance(block, dict):
                                self._on_block("user", block, tools, open_tools, counts, progress, request)
                                if "does not match required schema" in str(block.get("content")):
                                    # The CLI refused the plan as written and has it written
                                    # again: seconds lost, worth knowing why.
                                    refused_shape = str(block.get("content"))[:300]
                                    refused_wrote = answer_shape(written)
                                    self.log(
                                        "claude.answer_refused", detail=refused_shape, wrote=refused_wrote
                                    )
                        continue
                    if kind != "result":
                        continue
                    finished = True
                    for identity in list(open_tools):
                        tools.end(identity)
                    open_tools.clear()
                    message = str(event.get("result") or "")
                    if event.get("is_error") or event.get("subtype") != "success":
                        if SIGNED_OUT.search(message):
                            raise CloudUnavailable("Claude CLI signed out", reason="signed_out")
                        if LIMIT_TEXT.search(message):
                            raise limit_error(message, limit_info.get("resetsAt"))
                        raise RuntimeError("Claude turn failed: " + message[:200])
                    plan = event.get("structured_output")
                    if plan is None:
                        plan = json.loads(message)
                    try:
                        plan = self.validate_plan(plan, state)
                    except Exception as error:
                        # The journal keeps what was refused, for the failure's review.
                        error.rejected_plan = plan
                        raise
                    usage = {
                        k: spent.get(k, 0) + v
                        for k, v in (event.get("usage") or {}).items()
                        if k in USAGE_KEYS and isinstance(v, int)
                    }
                    if custom:
                        try:
                            check_edits(plan["actions"], state.get("custom_skill") or {})
                        except EditRefused as refused:
                            if asked_again:
                                refused.rejected_plan = plan
                                raise
                            asked_again, spent, finished = str(refused), usage, False
                            self.log("claude.edits_asked_again", reason=asked_again[:300])
                            worker.send(json.dumps({"host_notes": [EDIT_AGAIN % asked_again]}))
                            continue
                    if read_only and (plan["actions"] or plan["memory_updates"]):
                        raise ValueError("Information-only lookup proposed an effect")
                    CATALOG.refuse_inactive(
                        plan["actions"], self.active(key, getattr(worker, "variant", None))
                    )
                    plan = {**plan, "speech": spoken_text(plan["speech"])}
                    plan, extra = self._finish(plan, state, request)
                    session_id = event.get("session_id")
                    if core and session_id and session_id == getattr(worker, "session", None):
                        held = covered | {exchange_key(e) for e in history if e.get("at") is not None}
                        with self.core_lock:
                            if not self.closed:
                                self.pending[session_id] = {
                                    "fingerprint": core.fingerprint,
                                    "core": core.id,
                                    "covered": sorted(held, key=repr),
                                    "turns": (thread["turns"] if thread else 0) + 1,
                                    "speech": plan.get("speech", ""),
                                    "stable": stable,
                                    "made": time.time(),
                                }
                        self._later(self.PENDING_S + 1, self._expire_pending)
                    return plan, {
                        **extra,
                        "gpt_first_token_ms": round(first, 2) if first is not None else None,
                        "gpt_total_ms": round((time.perf_counter() - started) * 1000, 2),
                        "reasoning_effort": self.effort,
                        # Of the whole request: both answers when the planner was asked again.
                        "gpt_usage": usage,
                        **(
                            {"edits_asked_again": 1, "edit_refused": asked_again[:300]} if asked_again else {}
                        ),
                        **({"answer_refused": refused_shape} if refused_shape else {}),
                        **({"answer_refused_shape": refused_wrote} if refused_shape else {}),
                        "claude_prewarmed": prewarmed,
                        # Forked from a core session.
                        "claude_core": bool(getattr(worker, "core", None)),
                        # Forked from the conversation so far; its session, for committed().
                        "claude_thread": bool(thread),
                        "claude_session": session_id,
                        "claude_process_age_ms": process_age,
                        "claude_five_hour_utilization": (
                            (limit_info.get("unifiedWindows") or {}).get("five_hour", {}).get("utilization")
                        ),
                        **counts,
                    }
            except BaseException:
                for identity in list(open_tools):
                    tools.end(identity, cancelled=cancel.is_set(), failed=not cancel.is_set())
                raise
            finally:
                self._end(worker, kill=not finished)
                # A skill conversation usually continues; anything else returns to plain.
                self.pool_key = (mode, False, custom) if not read_only else (False, False, False)

    @staticmethod
    def _tool_started(block, tools, open_tools, counts, progress):
        """The live web search; an integration labels its own tools."""
        if not isinstance(block, dict) or block.get("type") not in {"tool_use", "server_tool_use"}:
            return
        identity, name = block.get("id"), str(block.get("name", ""))
        if not identity or identity in open_tools or name not in {"WebSearch", "web_search"}:
            return
        counts["web_calls"] += 1
        if counts["web_calls"] > MAX_WEB_CALLS:
            raise RuntimeError("Too many web lookups in one request")
        open_tools[identity] = "Web lookup"
        tools.begin(identity, "Web lookup")

    @staticmethod
    def _tool_finished(block, tools, open_tools):
        if not isinstance(block, dict) or not str(block.get("type", "")).endswith("tool_result"):
            return
        identity = block.get("tool_use_id")
        if identity in open_tools:
            open_tools.pop(identity)
            tools.end(identity, failed=bool(block.get("is_error")))

    def close(self):
        """End every process and delete every session this planner kept. A request still
        being answered deletes its own when its process exits."""
        self.closed = True
        self._release()
        with self.core_lock:
            kept = [c.id for c in self.cores.values()] + [t["base"] for t in self.threads.values()]
            kept += list(self.pending) + [s for s in self.retired if s not in self.live]
            self.cores, self.threads, self.pending = {}, {}, {}
            self.retired = {s for s in self.retired if s in self.live}
            timers, self.timers = list(self.timers), set()
        for timer in timers:
            timer.cancel()
        self._forget(*kept)
