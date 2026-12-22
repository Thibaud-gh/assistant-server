"""The Claude planner (Sonnet by default) through the headless `claude` CLI.

It runs on the user's own Claude subscription login (`claude auth login`), never an API
key: variables that would make the CLI bill an API account (CLAUDE_CODE_*, ANTHROPIC_*)
are stripped from its environment (claude_env). The model returns the constrained JSON
plan (--json-schema); the host validates every action before anything is carried out.

Each request runs in a CLI process started when listening starts (stream-json input keeps
an idle process waiting), so the CLI's start-up and tool connections are paid while the
request is spoken. Each process is a fork of a core session holding the stable context,
and of the conversation so far when its last answer was used (committed), so both are
read from the prompt cache instead of being written again. Which session a process forks
from, and when each saved session is deleted, is decided by sessions.SavedSessions; this
module starts the processes and runs the requests.

By default it offers the services that are set up (assistant_server.services: the
calendar, travel times, music) and tells the planner which are not, with the sentence to
say. An integration subclasses ClaudeCLIPlanner and overrides its plug-in points: the
standing rules and the skills' instructions, the tool servers and account connectors it
offers, the response schema, its own request shape (mode_of) and environment (variant),
what a request reads through its tools (_on_block) and what the plan becomes after
validation (_finish).
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import NamedTuple

from .. import services
from ..config import current
from ..services import connector_tool
from ..skills.edits import EditRefused, check_edits
from ..tool_timing import ToolTiming
from .actions import CATALOG, tolerate_mixed_slots
from .contract import (
    Cancelled,
    UsageLimitMemory,
    CloudUnavailable,
    custom_mode_of,
    instructions,
    spoken_text,
    stable_context,
    turn_input,
    voice_note,
)
from .sessions import SavedSessions, exchange_key, forget_session, session_folder, sweep_sessions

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
# "Failed to authenticate: this login reached its time limit" is how an expired sign-in reads.
SIGNED_OUT = re.compile(
    r"not logged in|please run /login|invalid api key|authenticat|auth login|setup-token", re.I
)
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


def list_connectors(timeout=40):
    """Names of the claude.ai connectors connected on the CLI's account. Raises OSError or
    SubprocessError when the CLI could not say (no network yet, too slow)."""
    done = subprocess.run(
        [claude_executable(), "mcp", "list"],
        env=claude_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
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
                {
                    "action": str(item.get("action"))[:40],
                    "arguments": fields(item.get("arguments")),
                    # What was written beside them, where no slot belongs.
                    **(
                        {
                            "beside": fields(
                                {k: v for k, v in item.items() if k not in ("action", "arguments")}
                            )
                        }
                        if set(item) - {"action", "arguments"}
                        else {}
                    ),
                }
                if isinstance(item, dict)
                else type(item).__name__
            )
            for item in answer["actions"][:4]
        ],
    }


def clock_label(epoch):
    """Reset epoch -> '8:05 PM' (the format retry_epoch understands), with its day when that
    is more than a day away: 'Thursday 8:05 PM'."""
    clock = time.strftime("%I:%M %p", time.localtime(epoch)).lstrip("0")
    return clock if epoch - time.time() < 86400 else time.strftime("%A ", time.localtime(epoch)) + clock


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
        log("planner.context_files", cwd=str(wanted), files=found)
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


class Key(NamedTuple):
    """The shape of a request, which decides its process's command (and so its core)."""

    mode: object = False  # the integration's own request shape (mode_of)
    read_only: bool = False  # an information-only lookup: no actions, no memory updates
    custom: object = False  # custom skills take part


# The first message of a core session (sessions.py), holding the stable context
# (contract.STABLE_KEYS): each request's process is a fork of it (--resume --fork-session),
# so that context is read from the prompt cache instead of written again, and a turn
# carries only what changed (measured: about 0.1 s faster and half the uncached input of
# a fresh process).
CORE_NOTE = (
    "Household context for every request in this conversation. Requests below leave out "
    "user_profile, long_term_memory and saved_skills while they are as here, and carry them when they "
    "changed: the newer ones then apply. The earlier requests and answers of this "
    "conversation are the history; a request carries in recent_interactions only exchanges "
    'that are not already here. This is not a request: answer with speech "OK", no actions '
    "and no memory updates."
)


class ClaudeCLIPlanner(UsageLimitMemory):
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
    # How old a process must be before a request is sent to it while connectors are in use.
    CONNECTOR_SETTLE_S = 2.0

    def __init__(
        self, model="sonnet", effort="medium", directory=None, log=lambda *a, **kw: None, config=None
    ):
        if effort not in {"low", "medium", "high"}:
            effort = "medium"
        self.model = model
        self.effort = effort
        self.log = log
        # The data folder the services are read from (config.current() when not given).
        self._config = config
        self.directory = Path(directory if directory is not None else self.config.planner).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.directory.chmod(0o700)
        self.cwd = planner_cwd(self.directory, log)
        # Where the CLI saves the sessions of the processes started here.
        self.sessions = session_folder(self.cwd)
        self.start_lock = threading.Lock()
        self.warm_lock = threading.Lock()
        self.pool = []
        # The shape the next request most likely has.
        self.pool_key = Key()
        self.in_turn = False
        self.release_timer = None
        self.closed = False
        self.mcp_config = self.directory / "mcp.json"
        # Filled at start(): the claude.ai connectors connected on the CLI's account, and
        # the services with local tools that are set up (their tool server is started).
        self.connectors = []
        self.connectors_unknown = False
        self.local_services = []
        self._started = False
        # Which saved session each process forks from, and when each may be deleted.
        self.saved = SavedSessions(self._on_disk)
        # The timers that expire answers not used (cancelled at close).
        self.timers = set()

    @property
    def config(self):
        if self._config is None:
            self._config = current()
        return self._config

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

    @property
    def TOOL_SERVERS(self):
        """Names of the local tool servers (MCP) this planner offers: their tools are
        mcp__<name>__*. By default the services' tool server, when a service with local
        tools is set up."""
        return (services.TOOL_SERVER,) if self.local_services else ()

    def tool_servers(self):
        """{name: MCP server config} for TOOL_SERVERS, written for the CLI at start."""
        self.local_services = services.local_ready(self.config)
        if not self.local_services:
            return {}
        return {
            services.TOOL_SERVER: {
                "command": sys.executable,
                "args": ["-m", "assistant_server.services.tools"],
                "env": {"ASSISTANT_SERVER_DATA": str(self.config.data)},
            }
        }

    def services_ready(self):
        """Names of the services set up on this install (services.ready)."""
        return services.ready(self.config, self.connectors, self.local_services)

    def connector_names(self):
        """The account's connectors this planner uses (for the log, and the wait for them)."""
        ready, actions = self.services_ready(), CATALOG.everything()
        used = {s.connector for s in services.services() if s.name in ready and services.offered(s, actions)}
        return [name for name in self.connectors if name in used]

    def _connector_flags(self, variant=None):
        """(allowed tools, disallowed tools, prompt notes) for the account's connectors: the
        services that are set up and apply to the device, and the rule for those that are
        not (services.flags). Every other connector is switched off."""
        return services.flags(self.services_ready(), self.connectors, self.config, CATALOG.everything())

    def base_instructions(self):
        """The standing rules, first in the system prompt (with the voice's styles, when it
        has any)."""
        return instructions() + voice_note()

    def active(self, key, variant=None):
        """The optional action sets a request of this shape is offered."""
        return {"custom"} if key.custom else set()

    def skill_instructions(self, key, variant=None):
        return CATALOG.developer_instructions(self.active(key, variant))

    def tool_note(self, key, variant=None):
        """What the system prompt says about the tools, after the skills' instructions."""
        return ""

    def schema(self, key, variant=None):
        """The response schema of a request of this shape."""
        schema = CATALOG.plan_schema(self.active(key, variant))
        if key.read_only:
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
        """One request's own context (what it reads through its tools), for the hooks below:
        by default the services' tool calls ({id: [service, tool, result]})."""
        yield {"service_calls": {}}

    def _before_send(self, worker, state, cancel, request):
        """The request's process is chosen; the turn is sent next (it may wait here).

        By default, while the account's connectors are in use, a process younger than
        CONNECTOR_SETTLE_S waits: the connectors attach about half a second after the CLI
        starts, and a request sent before then plans without them. A process started when
        listening started is older than that already."""
        if not self.connector_names():
            return
        while time.monotonic() - worker.started < self.CONNECTOR_SETTLE_S:
            if cancel.is_set():
                raise Cancelled()
            time.sleep(0.05)

    def _claim(self, worker, request):
        """This process prepares this request (its tool calls are this request's)."""

    def _on_block(self, kind, block, tools, open_tools, counts, progress, request):
        """A content block of the stream: an assistant's tool call or a tool's result.
        By default: the web search, and the services' tools (labelled, checked, and their
        results kept for the services' checks of the plan)."""
        if kind == "assistant":
            self._tool_started(block, tools, open_tools, counts, progress)
            self._service_started(block, tools, open_tools, request)
        self._service_finished(block, request)
        self._tool_finished(block, tools, open_tools)

    def _service_started(self, block, tools, open_tools, request):
        if not isinstance(block, dict) or block.get("type") != "tool_use":
            return
        identity, name = block.get("id"), str(block.get("name", ""))
        service, tool = services.owner(name)
        if service is None or not identity or identity in open_tools:
            return
        service.check_call(tool, block.get("input") or {}, self.config)
        request.setdefault("service_calls", {})[identity] = [service, tool, None]
        open_tools[identity] = service.label(tool)
        tools.begin(identity, service.label(tool))

    @staticmethod
    def _service_finished(block, request):
        calls = request.get("service_calls") or {}
        if isinstance(block, dict) and str(block.get("type", "")).endswith("tool_result"):
            if block.get("tool_use_id") in calls:
                calls[block["tool_use_id"]][2] = block.get("content")

    def _finish(self, plan, state, request):
        """(plan, extra metrics) once the plan is valid and its speech clean. By default
        each service checks the plan against its own tools' results in this request."""
        calls = list((request.get("service_calls") or {}).values())
        for service in services.services():
            service.check_plan(plan, [(tool, result) for owner, tool, result in calls if owner is service])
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
        self._list_connectors()
        # Sessions an earlier run left behind (it stopped before deleting them).
        swept = sweep_sessions(self.sessions)
        self._started = True
        self.log(
            "planner.available",
            model=self.model,
            effort=self.effort,
            planner="claude-cli",
            connectors=self.connector_names(),
            sessions_swept=swept,
        )

    def _list_connectors(self):
        """The account's connectors. When the CLI cannot say (no network yet), they are asked
        for again when listening next starts: the prompt must not go on saying that a
        connected calendar is not connected."""
        self.connectors_unknown = False
        if os.environ.get("ASSISTANT_SERVER_CLAUDE_CONNECTORS", "1") == "0":
            return
        try:
            self.connectors = list_connectors()
        except (OSError, subprocess.SubprocessError) as error:
            self.connectors_unknown = True
            self.log("planner.connectors_failed", error=type(error).__name__)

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

    def _worker(self, key):
        """A process for one request of shape `key`: a fork of the conversation so far, else
        of the core session, else (no core yet) a fresh process that saves nothing."""
        variant = self.variant()
        command = self._command(key, variant)
        fork = self.saved.fork(command)
        self._forget(*fork.forget)
        if fork.build is not None:
            self._build_in_background(fork.build, command)
        line = command
        if fork.source:
            # Its own session is saved under the id chosen for it: when its answer is used,
            # the next request forks from it; otherwise it goes when it exits.
            line = [part for part in command if part != "--no-session-persistence"]
            line += ["--resume", fork.source, "--fork-session", "--session-id", fork.session]
            self._touch(fork.source)
        try:
            worker = Worker(line, self.cwd, key)
        except BaseException:
            self._exited(fork.source, fork.session)
            raise
        worker.variant, worker.command, worker.core, worker.thread = variant, command, fork.core, fork.thread
        worker.source, worker.session = fork.source, fork.session
        return worker

    # ---- saved sessions (which one each process forks from: SavedSessions) --------
    def _on_disk(self, session_id):
        return (self.sessions / (session_id + ".jsonl")).exists()

    def _touch(self, session_id):
        """A session in use is never swept (sweep_sessions goes by the time it was written)."""
        with contextlib.suppress(OSError):
            os.utime(self.sessions / (session_id + ".jsonl"))

    def _forget(self, *session_ids):
        for session_id in session_ids:
            forget_session(session_id, self.sessions)

    def _end(self, worker, kill=False):
        """End a process; its session goes once it has exited, unless its answer is in use."""
        worker.finish(
            kill=kill,
            then=lambda: self._exited(getattr(worker, "source", None), getattr(worker, "session", None)),
        )

    def _exited(self, source, session):
        """A process started from `source` that saved `session` has exited."""
        self._forget(*self.saved.exited(source, session))

    def _later(self, delay, action):
        def run():
            self.timers.discard(timer)
            action()

        timer = threading.Timer(delay, run)
        timer.daemon = True
        self.timers.add(timer)
        timer.start()

    def _expire_pending(self):
        """Answers not used within SavedSessions.PENDING_S are not: their sessions go."""
        self._forget(*self.saved.expire())

    def committed(self, session=None, at=None, speech=None):
        """The pipeline used this request's answer (the same speech) and kept its exchange
        in the history at `at`: the next request forks from its session."""
        fingerprint, gone = self.saved.commit(session, at, speech)
        self._forget(*gone)
        if fingerprint is None:
            return
        # The processes waiting for the next request of this command were forked from the
        # conversation before this answer: forks of this one take their place (the next
        # request comes after the user has spoken, by when they have started).
        with self.warm_lock:
            stale_workers = [
                w
                for w in self.pool
                if getattr(w, "core", None)
                and w.core.fingerprint == fingerprint
                and (w.thread or {}).get("base") != session
            ]
            for worker in stale_workers:
                self.pool.remove(worker)
                if not self.closed:
                    self.pool.append(self._spawn(worker.key))
        for worker in stale_workers:
            self._end(worker, kill=True)

    def forget(self):
        """Something was forgotten, or the household changed: no saved session made until now
        is used again, and the processes started from one are replaced."""
        gone = self.saved.forget()
        with self.warm_lock:
            stale, self.pool = self.pool, []
            if not self.closed:
                self.pool = [self._spawn(worker.key) for worker in stale]
        for worker in stale:
            self._end(worker, kill=True)
        self._forget(*gone)

    # ---- core sessions -------------------------------------------------------------
    def _refresh_core(self, command, stable):
        """After a request: when its stable context is not its core's, make the core again."""
        core = self.saved.refresh(command, stable)
        if core is not None:
            self._build_in_background(core, command)

    def _build_in_background(self, core, command):
        """Make a core session; it replaces the one before when ready (SavedSessions.core_made)."""
        threading.Thread(
            target=self._build_core, args=(core, command), daemon=True, name="claude-core"
        ).start()

    def _build_core(self, core, command):
        started = time.monotonic()
        made = [part for part in command if part != "--no-session-persistence"] + ["--session-id", core.id]
        worker = result = failed = None
        try:
            worker = Worker(made, self.cwd, ("core",))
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
        except OSError as error:
            # The process did not start, or ended before it was asked.
            failed = type(error).__name__
        finally:
            # A core that did not answer in time is not waited for.
            if worker is not None:
                worker.finish(kill=result is None)
        made_ok = bool(result) and result.get("type") == "result" and not result.get("is_error")
        usage = (result or {}).get("usage") or {}
        used, gone = self.saved.core_made(core, made_ok)
        self.log(
            "claude.core_ready" if made_ok else "claude.core_failed",
            core=core.fingerprint,
            took_ms=round((time.monotonic() - started) * 1000),
            cache_write=usage.get("cache_creation_input_tokens"),
            cache_read=usage.get("cache_read_input_tokens"),
            error=(
                None
                if made_ok
                else failed or str((result or {}).get("result") or (result or {}).get("type"))[:200]
            ),
            **({} if used or not made_ok else {"superseded": True}),
        )
        if not used and worker is not None:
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
        if self.connectors_unknown:
            self.connectors_unknown = False  # asked once at a time; a failure sets it again
            threading.Thread(target=self._list_connectors, daemon=True, name="claude-connectors").start()
        discard = []
        with self.warm_lock:
            if self.release_timer:
                self.release_timer.cancel()
                self.release_timer = None
            self.in_turn = True
            if custom is not None:
                self.pool_key = self.pool_key._replace(read_only=False, custom=custom)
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
            key = Key(mode, bool(read_only), custom)
            worker, prewarmed = self._take(key)
            tools = ToolTiming(progress)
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
            try:
                self._before_send(worker, state, cancel, request)
                self._claim(worker, request)
                progress("planner.reasoning", effort=self.effort)
                started = time.perf_counter()
                process_age = round((time.monotonic() - worker.started) * 1000)
                stable = stable_context(state)
                history = [e for e in state.get("recent_interactions") or [] if isinstance(e, dict)]
                thread = getattr(worker, "thread", None)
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
                            progress("planner.first_token", duration_ms=round(first, 2))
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
                        self.saved.answered(session_id, core, thread, history, plan.get("speech", ""), stable)
                        self._later(self.saved.PENDING_S + 1, self._expire_pending)
                    return plan, {
                        **extra,
                        "planner_first_token_ms": round(first, 2) if first is not None else None,
                        "planner_total_ms": round((time.perf_counter() - started) * 1000, 2),
                        "reasoning_effort": self.effort,
                        # Of the whole request: both answers when the planner was asked again.
                        "planner_usage": usage,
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
                self.pool_key = Key(mode, False, custom) if not read_only else Key()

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
        kept = self.saved.close()
        timers, self.timers = list(self.timers), set()
        for timer in timers:
            timer.cancel()
        self._forget(*kept)
