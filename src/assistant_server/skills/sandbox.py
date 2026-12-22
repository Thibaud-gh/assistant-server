"""A custom skill's own actions, run in a sandbox.

While building, the planner writes code; while the skill is used, the planner only picks
one of a few predefined actions, so it does not have to relearn the rules or think a lot
on every turn. Without them, a guessing game took 5 to 10 s per right guess: each one
wrote the whole game data again (every question and answer) to add a point and move on.

While building, the planner gives a skill actions: a name, what it does, the names of its
arguments, an example of them, and Python code defining run(data, args) that returns the
new data. While the skill is used it sends skill.act with a name and arguments, and the
host runs that code on the skill's data.

The code is written by a model from what was said in the room, so it never runs in the
host: each call is a fresh python3 in bubblewrap with no network, no home, no project,
nothing writable, a clean environment, a CPU and memory limit and a timeout. It gets the
data and the arguments on stdin and gives the new data on stdout, checked like any skill
data (skills.store.parse_data).

What keeps it in (SECURITY.md says the same):
- bubblewrap: only /usr, read-only, and an empty /tmp; no /home, /etc, /proc or /dev; new
  namespaces for everything, so no network at all; a new session (it cannot type into the
  terminal); a clean environment; it dies with the host.
- limits set before bwrap starts: 2 s of CPU, 512 MiB of address space, no file written,
  no core dump. The runner then forbids any new process or thread before the code runs
  (RLIMIT_NPROC, counted in the sandbox's own user namespace): a fork bomb ends at its
  first fork.
- the host reads at most OUTPUT_LIMIT bytes of its output and of its errors, and kills it
  past that or past TIMEOUT_S: a flood of output never fills the host's memory.
"""

import json
import os
import re
import resource
import selectors
import subprocess
import time

NAME = re.compile(r"[a-z][a-z0-9_]{1,23}")
CODE_LIMIT = 3000
MAX_ACTIONS = 8
TIMEOUT_S = 3.0
OUTPUT_LIMIT = 64000
SANDBOX = [
    "bwrap",
    "--ro-bind", "/usr", "/usr",
    "--symlink", "usr/lib", "/lib",
    "--symlink", "usr/lib64", "/lib64",
    "--symlink", "usr/bin", "/bin",
    "--tmpfs", "/tmp",
    "--unshare-all",
    "--die-with-parent",
    "--new-session",
    "--clearenv",
    "/usr/bin/python3", "-I", "-S", "-c",
]  # fmt: skip
RUNNER = """
import json, resource, sys
resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
given = json.loads(sys.stdin.read())
scope = {}
exec(compile(given["code"], "action", "exec"), scope)
if not callable(scope.get("run")):
    raise SystemExit("the code defines no run(data, args)")
data = scope["run"](given["data"], given["args"])
sys.stdout.write(json.dumps(data))
"""


class ActionFailed(ValueError):
    """An action that cannot be carried out; the text says why, for the planner."""


def check_actions(actions):
    """The actions a draft asks for, as given; ValueError when one is malformed."""
    if not isinstance(actions, list) or len(actions) > MAX_ACTIONS:
        raise ValueError("A skill has at most %d actions" % MAX_ACTIONS)
    seen = set()
    for action in actions:
        if not isinstance(action, dict) or not NAME.fullmatch(str(action.get("name") or "")):
            raise ValueError("An action name is 2-24 lower-case letters, digits or _")
        if action["name"] in seen:
            raise ValueError("Two actions are called " + action["name"])
        seen.add(action["name"])
        code = action.get("code")
        if not isinstance(code, str) or not 10 <= len(code) <= CODE_LIMIT or "def run(" not in code:
            raise ValueError("Action %s needs code defining run(data, args)" % action["name"])
    return actions


def described(actions):
    """What the planner needs to pick an action while the skill is used: no code."""
    return [{k: a.get(k) for k in ("name", "description", "arguments")} for a in actions or []]


def _limits():
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _exchange(process, payload, deadline):
    """(stdout, stderr) of `process` once it has read `payload` and closed both, never more
    than OUTPUT_LIMIT bytes of either: ActionFailed past that or past `deadline`."""
    kept = {process.stdout: bytearray(), process.stderr: bytearray()}
    left = memoryview(payload)
    os.set_blocking(process.stdin.fileno(), False)
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdin, selectors.EVENT_WRITE)
        for stream in kept:
            selector.register(stream, selectors.EVENT_READ)
        while selector.get_map():
            wait = deadline - time.monotonic()
            if wait <= 0:
                raise ActionFailed("it ran longer than %.0f s" % TIMEOUT_S)
            for key, _ in selector.select(wait):
                stream = key.fileobj
                if stream is process.stdin:
                    try:
                        left = left[os.write(stream.fileno(), left[:65536]) :]
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        left = left[:0]
                    if not left:
                        selector.unregister(stream)
                        stream.close()
                    continue
                chunk = os.read(stream.fileno(), 65536)
                if not chunk:
                    selector.unregister(stream)
                    continue
                kept[stream] += chunk
                if len(kept[stream]) > OUTPUT_LIMIT:
                    raise ActionFailed("it returned too much")
    return bytes(kept[process.stdout]), bytes(kept[process.stderr])


def run(code, data, args):
    """The new data that action code makes from `data` with `args`, run in the sandbox.
    ActionFailed (with what went wrong) when it fails, is too slow, or returns no object."""
    payload = json.dumps({"code": code, "data": data, "args": args or {}}).encode()
    deadline = time.monotonic() + TIMEOUT_S
    process = subprocess.Popen(
        [*SANDBOX, RUNNER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=_limits,
    )
    try:
        stdout, stderr = _exchange(process, payload, deadline)
        try:
            returncode = process.wait(max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise ActionFailed("it ran longer than %.0f s" % TIMEOUT_S) from None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()
    if returncode in (-9, -24, 137, 152):
        raise ActionFailed("it used too much time or memory")
    if returncode != 0:
        lines = [line for line in stderr.decode(errors="replace").strip().splitlines() if line.strip()]
        if lines and lines[-1].startswith("bwrap:"):
            # The sandbox itself, not the action: writing the action again would not help.
            raise RuntimeError("Skill actions cannot run here: " + lines[-1][:300])
        raise ActionFailed(lines[-1][:300] if lines else "it stopped with code %d" % returncode)
    try:
        result = json.loads(stdout)
    except ValueError:
        raise ActionFailed("it returned no JSON") from None
    if not isinstance(result, dict):
        raise ActionFailed("run must return the whole data object")
    return result


def perform(skill, name, args):
    """The skill's data once its action `name` has run with `args` (not yet stored)."""
    from .store import parse_data

    action = next((a for a in skill.get("actions") or [] if a.get("name") == name), None)
    if action is None:
        names = ", ".join(a["name"] for a in skill.get("actions") or []) or "none"
        raise ActionFailed("%s has no action %s (its actions: %s)" % (skill.get("name"), name, names))
    try:
        return parse_data(run(action["code"], skill.get("data") or {}, args))
    except ActionFailed:
        raise
    except ValueError as error:
        raise ActionFailed("its new data is refused: %s" % error) from None


def try_all(actions, data):
    """Run every action once on the draft's data with its example arguments: ActionFailed
    naming the first that fails. Nothing is kept; this only proves the code runs."""
    from .store import parse_data

    for action in actions:
        try:
            parse_data(run(action["code"], data, action.get("example") or {}))
        except ValueError as error:
            raise ActionFailed("action %s failed on the draft's data: %s" % (action["name"], error)) from None
