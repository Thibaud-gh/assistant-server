"""The `claude` command as a process: which one runs, its environment and folder, the account's
connectors, and `Worker`, one headless process that answers on its stream (the planner's, a
judge's)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time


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
