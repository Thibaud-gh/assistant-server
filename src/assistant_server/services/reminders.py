"""Reminders on the user's phone: "Remind me to call the dentist at six".

A reminder is an event with an alert at its start, on a calendar the user names for it; the
phone signed in to that Google account raises the alert by itself. This is the one service
that writes to an account, so it is off until that calendar is named, in the file that also
chooses the calendars read (services/calendar.py):

    {"reminders": {"id": "<the calendar ID from its Google settings>"}}

The planner only decides (`reminder.set`: what, and when). Its plans are speculative and
replaceable, so nothing is written while one is made, and the planner never has a tool that
writes: the action is carried out when the plan is committed, before the reply is spoken, and
a reminder that was not set makes the assistant say so instead of the reply.

The event's arguments are built and checked here (reminder_guard.check). The calendar connector
is reachable only through the `claude` command, so a one-shot headless process (Haiku) sends
them; its only tool is create_event, and the guard (a PreToolUse hook) lets through exactly
these arguments, once. Set means the guard allowed the call and the connector answered without
an error, within WRITE_TIMEOUT_S.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

from . import connector_tool, reminder_guard
from ..features import Feature
from ..planner.claude_process import claude_env, claude_executable
from .calendar import CALENDAR_ID, CHOICE_FILE, CONNECTOR, READS, WRITES

PREFIX = "Reminder: "
WRITE_TIMEOUT_S = 20
# Connectors attach about half a second after the CLI starts; a prompt sent before then is
# answered without them (the planner waits the same).
CONNECT_WAIT_S = 2.0
SYSTEM = (
    "You create one calendar event. Call mcp__claude_ai_Google_Calendar__create_event once with "
    "exactly the arguments given: copy them as they are, add nothing, change nothing. Then reply "
    "with the word done."
)
OTHER_CALENDAR_TOOLS = [tool for tool in READS + WRITES if tool != "create_event"]


class ReminderNotSet(RuntimeError):
    pass


def arguments(calendar_id, summary, start):
    """The create_event arguments of a reminder (code decides them, not the planner)."""
    text = " ".join(str(summary).split())
    if text.casefold().startswith(PREFIX.strip().casefold()):
        text = text[len(PREFIX.strip()) :].lstrip(" :")
    if not text:
        raise ReminderNotSet("The reminder says nothing to do")
    try:
        moment = datetime.fromisoformat(str(start)).replace(second=0, microsecond=0)
    except ValueError:
        raise ReminderNotSet("The reminder's time is not a time")
    return {
        "calendarId": calendar_id,
        "summary": (PREFIX + text)[: reminder_guard.MAX_SUMMARY],
        "startTime": moment.isoformat(),
        "endTime": (moment + reminder_guard.LENGTH).isoformat(),
        "overrideReminders": reminder_guard.POPUP,
    }


def command(policy, connectors=()):
    """The writer's CLI: its only tool is create_event, checked by the guard before the call."""
    hook = shlex.join([sys.executable, "-I", str(Path(reminder_guard.__file__).resolve()), str(policy)])
    settings = {
        "hooks": {
            "PreToolUse": [{"matcher": reminder_guard.TOOL, "hooks": [{"type": "command", "command": hook}]}]
        }
    }
    blocked = [connector_tool(CONNECTOR, tool) for tool in OTHER_CALENDAR_TOOLS]
    blocked += [connector_tool(name) for name in connectors if name != CONNECTOR]
    return [
        claude_executable() or "claude", "-p",
        "--model", "haiku",
        "--effort", "low",
        "--no-session-persistence",
        "--setting-sources", "project",
        "--settings", json.dumps(settings),
        "--disable-slash-commands",
        "--tools", "",
        "--allowedTools", reminder_guard.TOOL,
        "--disallowedTools", *blocked,
        "--system-prompt", SYSTEM,
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--verbose",
    ]  # fmt: skip


def created(stdout, approved):
    """True when the stream holds a create_event call with the approved arguments whose result
    is not an error."""
    calls = {}
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") not in ("assistant", "user"):
            continue
        for block in (event.get("message") or {}).get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use" and block.get("name") == reminder_guard.TOOL:
                calls[block.get("id")] = {"input": block.get("input") or {}, "ok": None}
            elif block.get("type") == "tool_result" and block.get("tool_use_id") in calls:
                calls[block["tool_use_id"]]["ok"] = not block.get("is_error")
    wanted = reminder_guard.clean(approved)
    return any(c["ok"] and reminder_guard.clean(c["input"]) == wanted for c in calls.values())


def allowed(log, write):
    try:
        lines = log.read_text().splitlines()
    except OSError:
        return False
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("write") == write and entry.get("allowed") is True:
            return True
    return False


def write(calendar_id, summary, start, folder, cwd, connectors=(), log=lambda *a, **kw: None):
    """Create the reminder; returns the seconds it took. Raises ReminderNotSet when it was not
    set (nothing is launched when the reminder itself is refused)."""
    approved = arguments(calendar_id, summary, start)
    reason = reminder_guard.check(reminder_guard.TOOL, approved, calendar_id, datetime.now())
    if reason:
        raise ReminderNotSet(reason)
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    guard_log = folder / "guard.log"
    if not guard_log.exists():
        os.close(os.open(guard_log, os.O_CREAT | os.O_WRONLY, 0o600))
    name = "write-" + uuid.uuid4().hex
    policy = folder / (name + ".json")
    descriptor = os.open(policy, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w") as file:
        json.dump({"calendar_id": calendar_id, "approved": approved}, file)
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            command(policy, connectors),
            cwd=cwd,
            env=claude_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(CONNECT_WAIT_S)
        content = [{"type": "text", "text": json.dumps(approved)}]
        message = {"type": "user", "message": {"role": "user", "content": content}}
        try:
            stdout, _ = process.communicate(
                json.dumps(message) + "\n", timeout=WRITE_TIMEOUT_S - CONNECT_WAIT_S
            )
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            log("reminder.timeout", seconds=WRITE_TIMEOUT_S)
            raise ReminderNotSet("The calendar did not answer in time")
        took = round(time.monotonic() - started, 2)
        if not (allowed(guard_log, name) and created(stdout, approved)):
            log("reminder.not_set", seconds=took, exit=process.returncode)
            raise ReminderNotSet("The calendar did not confirm the reminder")
        log("reminder.set", seconds=took)
        return took
    finally:
        policy.unlink(missing_ok=True)
        policy.with_suffix(".used").unlink(missing_ok=True)


def chosen_reminders(path):
    """The id of the calendar reminders go on, named in the choice file at `path`, or None: no
    reminders when it is missing or not what it should be."""
    try:
        chosen = json.loads(path.read_text())["reminders"]["id"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return chosen if isinstance(chosen, str) and CALENDAR_ID.fullmatch(chosen) else None


def reminder_action(whose="Whoever asks, it goes to the phone of the person whose calendar this is."):
    """The action offered to the planner. `whose`: what it is told about whose phone alerts."""
    return {
        "reminder.set": {
            "description": (
                "Set a reminder on the user's phone: the phone raises an alert at start by itself. "
                "A request to be reminded of something at a time is this (the calendar tools still "
                "cannot add events). summary: what to do, in a few words, without 'Reminder'. start: "
                "the local time asked, YYYY-MM-DDTHH:MM:SS without offset, today's date from "
                "observed_device_state.clock. A missing or unclear time is asked for, never guessed. "
                + whose
                + " A countdown that should ring in the room stays a timer. The reply says "
                "it is set and for when; if it cannot be set, the host says so instead."
            ),
            "arguments_schema": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "minLength": 1, "maxLength": 100},
                    "start": {
                        "type": "string",
                        "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(:[0-9]{2})?$",
                    },
                },
                "required": ["summary", "start"],
                "additionalProperties": False,
            },
        }
    }


class Reminders(Feature):
    name = "reminders"
    title = "Reminders"
    actions = reminder_action()
    order = 25
    refusal = "Reminder without a reminders calendar"

    def calendar_id(self, config):
        """The calendar reminders go on now, or None: they are off."""
        return chosen_reminders(config.planner / CHOICE_FILE)

    def ready(self, setup):
        return CONNECTOR in setup.connectors and self.calendar_id(setup.config) is not None

    def detail(self, setup):
        path = setup.config.planner / CHOICE_FILE
        if self.calendar_id(setup.config) is None:
            return 'off until %s names a calendar for them: {"reminders": {"id": ...}}' % path
        return "added to the reminders calendar named in %s" % path

    def perform(self, turn, action, arguments, identity):
        # Before the reply: one that was not set fails the action, and the reply is replaced
        # by the failure line.
        planner = turn.assistant.planner
        try:
            calendar_id = self.calendar_id(planner.config)
            if calendar_id is None or CONNECTOR not in planner.connectors:
                raise ReminderNotSet("Reminders are off")
            took = write(
                calendar_id,
                arguments["summary"],
                arguments["start"],
                planner.directory / "reminders",
                planner.cwd,
                planner.connectors,
                planner.log,
            )
        except ReminderNotSet as error:
            turn.mark("reminder.not_set", reason=str(error)[:200])
            return {"status": "error", "error": str(error)[:200]}
        turn.mark("reminder.set", seconds=took)
        return {"status": "completed", "state": {"start": arguments["start"]}}


REMINDERS = Reminders()
