"""PreToolUse hook of the reminder writer's CLI: the one approved reminder, once, and nothing else.

A reminder is one event on the user's reminders calendar with a popup alert at its start; the
user's phone raises the alert (docs/services.md). The host builds the event's arguments itself
(services/reminders.py) and a small model sends them; the CLI runs this file, on its own,
before its create_event call, with the call as JSON on stdin:

    python reminder_guard.py <policy.json>

The policy ({"calendar_id": ..., "approved": {...}}) is a private file written for one write;
the id is never on a command line. A call is allowed only when its arguments are the approved
ones, the approved ones are a reminder as `check` allows, and the policy was not used yet.
Exit code 2 refuses the call and the reason on stderr goes back to the model. Every decision
is a line of guard.log next to the policy (no calendar id, no title).
"""

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import sys
import time

TOOL = "mcp__claude_ai_Google_Calendar__create_event"
MAX_SUMMARY = 120
MAX_DESCRIPTION = 300
MAX_AHEAD = timedelta(days=366)
LENGTH = timedelta(minutes=5)
POPUP = [{"method": "popup", "minutes": 0}]
# Never set on a reminder: guests, a meeting link, files, a repeat, a place.
FORBIDDEN = (
    "attendees",
    "attendeeEmails",
    "addGoogleMeetUrl",
    "googleMeetUrl",
    "attachments",
    "recurrenceData",
    "location",
    "timeZone",
)
ALLOWED = {
    "calendarId",
    "summary",
    "startTime",
    "endTime",
    "overrideReminders",
    "description",
    "eventType",
    "allDay",
    "useDefaultReminders",
}
HTML = re.compile(r"<\s*[A-Za-z/!]")


def clean(args):
    """The arguments without false or empty values: leaving one out means the same."""
    return {k: v for k, v in args.items() if v is not False and v not in (None, "", [], {})}


def _local_time(value):
    """The local time a reminder's start or end names, or None (no offset allowed)."""
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return moment if moment.tzinfo is None else None


def check(tool, args, calendar_id, now):
    """None when the call is a reminder as allowed, else the reason it is refused. `now` is
    the local time."""
    if tool != TOOL:
        return "Only a reminder may be created here."
    if not isinstance(args, dict):
        return "The call has no arguments."
    args = clean(args)
    if not calendar_id or args.get("calendarId") != calendar_id:
        return "A reminder goes on the reminders calendar only."
    for name in FORBIDDEN:
        if name in args:
            return "A reminder has no %s." % name
    others = sorted(set(args) - ALLOWED)
    if others:
        return "A reminder sets nothing else; leave out: %s." % ", ".join(others)
    if args.get("eventType", "DEFAULT") != "DEFAULT":
        return "A reminder is a DEFAULT event."
    if "allDay" in args:
        return "A reminder is at a time, not all day."
    if "useDefaultReminders" in args:
        return "A reminder uses overrideReminders, not the default reminders."
    if args.get("overrideReminders") != POPUP:
        return 'overrideReminders must be exactly [{"method": "popup", "minutes": 0}].'
    summary = args.get("summary")
    if not isinstance(summary, str) or not summary.strip() or len(summary) > MAX_SUMMARY:
        return "The summary must be a few words (at most %d characters)." % MAX_SUMMARY
    description = args.get("description", "")
    if not isinstance(description, str) or len(description) > MAX_DESCRIPTION or HTML.search(description):
        return "The description must be plain text of at most %d characters." % MAX_DESCRIPTION
    start, end = _local_time(args.get("startTime")), _local_time(args.get("endTime"))
    if start is None or end is None:
        return "startTime and endTime must be local ISO 8601 times without an offset."
    if start <= now:
        return "That time has passed."
    if start - now > MAX_AHEAD:
        return "A reminder is at most a year ahead."
    if end - start != LENGTH:
        return "endTime must be five minutes after startTime."
    return None


def check_exact(tool, args, policy, now, used):
    """None when the call is exactly the approved reminder and the first one, else the reason."""
    approved = policy.get("approved")
    if not isinstance(approved, dict):
        return "No reminder was approved."
    if used:
        return "The approved reminder was already sent once."
    if not isinstance(args, dict) or clean(args) != clean(approved):
        return "Only the approved reminder, with exactly the given arguments, may be created."
    return check(tool, args, policy.get("calendar_id"), now)


def main():
    import fcntl  # not on Windows: there the guard fails, and so refuses

    policy_path = Path(sys.argv[1])
    policy = json.loads(policy_path.read_text())
    call = json.load(sys.stdin)
    with open(policy_path.with_name("guard.log"), "a") as log:
        # One decision at a time: the first allowed call marks the policy used.
        fcntl.flock(log, fcntl.LOCK_EX)
        used = policy_path.with_suffix(".used")
        tool, args = call.get("tool_name"), call.get("tool_input")
        reason = check_exact(tool, args, policy, datetime.now(), used.exists())
        if reason is None:
            os.close(os.open(used, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "write": policy_path.stem,
            "tool": tool,
            "allowed": reason is None,
            "reason": reason,
        }
        log.write(json.dumps(entry) + "\n")
    if reason:
        print(reason, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Any other exit code lets the call through: a guard that fails refuses.
        print("Reminder guard failed (%s); nothing was created." % type(error).__name__, file=sys.stderr)
        sys.exit(2)
