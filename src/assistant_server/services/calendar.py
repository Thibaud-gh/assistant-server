"""The calendar: the Google Calendar connector of the user's Claude account, read only.

Set up: Google Calendar is connected in the Claude account the `claude` command is signed
in to. Nothing else is needed: the planner then reads that Google account's calendars
(its own calendar by default). The planner may list, get and search events and list the
calendars; creating, changing, deleting and answering events are refused.

Optional: which calendars are read. A file `calendars.json` in the planner's folder of the
data folder (Config.planner) names at most three (a file with a slip in it is an error):

    {"calendars": [{"name": "Family", "id": "<the calendar ID from its Google settings>"}]}

With it, every call must name one of those calendars (a call that reads another is refused
before its answer is spoken), and the two tools that cannot be pointed at one calendar
(search_events searches the primary calendar, list_calendars lists them all) are refused.
The same file names the calendar of the reminders (services/reminders.py).
"""

from __future__ import annotations

import json
import re

from ..features import Feature

CONNECTOR = "Google Calendar"
READS = ("list_events", "get_event", "search_events", "list_calendars")
WRITES = ("create_event", "delete_event", "update_event", "respond_to_event", "suggest_time")
# These two cannot be pointed at a calendar: one searches the primary calendar only, the
# other lists every calendar of the account.
UNSCOPED = ("search_events", "list_calendars")
CHOICE_FILE = "calendars.json"
CALENDAR_ID = re.compile(r"[A-Za-z0-9_.#@+-]{3,200}")
CALENDAR_NAME = re.compile(r"[\w '-]{1,40}")
MOST_CALENDARS = 3


def chosen_calendars(path):
    """[(name, id)] named in the choice file at `path`; empty without one (then every calendar
    the connector reads is read). ValueError when the file is not what it should be: a slip in
    it must not open the calendars it was written to leave out."""
    if not path.exists():
        return []
    try:
        written = json.loads(path.read_text())
        if isinstance(written, dict) and set(written) == {"reminders"}:
            # Only the calendar of the reminders is named (services/reminders.py).
            return []
        chosen = [(entry["name"], entry["id"]) for entry in written["calendars"]]
        good = all(CALENDAR_NAME.fullmatch(name) and CALENDAR_ID.fullmatch(i) for name, i in chosen)
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("%s cannot be read: %s" % (path.name, error)) from None
    if not good or len(chosen) > MOST_CALENDARS:
        raise ValueError(
            '%s: "calendars" is up to %d of {"name", "id"}, with the id as Google Calendar shows it'
            % (path.name, MOST_CALENDARS)
        )
    return chosen


def scope(calendars, tool_prefix):
    """What the planner is told when the calendars are chosen."""
    listed = " and ".join('the %s calendar (calendarId "%s")' % entry for entry in calendars)
    return (
        "Read only "
        + listed
        + ": pass that calendarId in every call to "
        + tool_prefix
        + "list_events and get_event"
        + (", checking each of them" if len(calendars) > 1 else "")
        + "; a call without it reads another calendar and the answer is refused."
    )


class Calendar(Feature):
    name = "calendar"
    title = "Google Calendar"
    needs = "the user's own calendar: what is on, appointments, events, when one starts"
    missing = "The calendar isn't connected yet: connect Google Calendar in your Claude account."
    connector = CONNECTOR
    reads = READS
    writes = WRITES

    def ready(self, setup):
        if not super().ready(setup):
            return False
        setup.calendars = self.choice(setup)
        return True

    def choice(self, setup):
        """[(name, id)] of the calendars that may be read; empty for all of them."""
        return chosen_calendars(setup.config.planner / CHOICE_FILE)

    def allowed(self, setup):
        return [t for t in READS if not (setup.calendars and t in UNSCOPED)]

    def note(self, setup):
        prefix = "mcp__claude_ai_Google_Calendar__"
        chosen = setup.calendars
        tools = (
            "list_events and get_event"
            if chosen
            else "list_events, get_event, search_events and list_calendars"
        )
        return (
            "\nCalendar: the user's Google Calendar is readable with %s%s. " % (prefix, tools)
            + (scope(chosen, prefix) + " " if chosen else "")
            + "Use it only when the request is about the schedule, an appointment or when to leave; "
            "you cannot add or change events. Use observed_device_state.clock for today's date. Say "
            "an event's title and time, never a full street address."
        )

    def check_call(self, tool, arguments, setup):
        chosen = [ident for _, ident in setup.calendars]
        if chosen and (arguments or {}).get("calendarId") not in chosen:
            raise RuntimeError("Calendar outside the chosen calendars")

    def detail(self, setup):
        chosen = self.choice(setup)
        if chosen:
            return "reads only: " + ", ".join(name for name, _ in chosen)
        return "reads the account's calendars (optional choice: %s)" % (setup.config.planner / CHOICE_FILE)


CALENDAR = Calendar()
