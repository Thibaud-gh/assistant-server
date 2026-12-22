"""The guard run before the reminder writer's create_event call: the approved reminder, once."""

from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from assistant_server.services import reminder_guard

CALENDAR = "reminders123.calendar"
NOW = datetime(2026, 12, 15, 17, 30)
TOOL = reminder_guard.TOOL


def reminder(**changes):
    call = {
        "calendarId": CALENDAR,
        "summary": "Reminder: call the dentist",
        "startTime": "2026-12-15T18:00:00",
        "endTime": "2026-12-15T18:05:00",
        "overrideReminders": [{"method": "popup", "minutes": 0}],
    }
    call.update(changes)
    return {k: v for k, v in call.items() if v is not None}


def check(args, tool=TOOL, calendar=CALENDAR):
    return reminder_guard.check(tool, args, calendar, NOW)


class ReminderGuardTests(unittest.TestCase):
    def test_a_reminder_is_allowed(self):
        self.assertIsNone(check(reminder()))
        self.assertIsNone(check(reminder(description="Number on the fridge.", eventType="DEFAULT")))
        # False or empty values count as left out.
        self.assertIsNone(check(reminder(attendees=[], addGoogleMeetUrl=False, allDay=False, location="")))
        self.assertIsNone(check(reminder(startTime="2027-12-15T17:00:00", endTime="2027-12-15T17:05:00")))

    def test_each_refusal(self):
        refused = {
            "other calendar": reminder(calendarId="primary"),
            "no calendar": reminder(calendarId=None),
            "attendees": reminder(attendees=[{"email": "someone"}]),
            "attendee emails": reminder(attendeeEmails=["someone"]),
            "meet": reminder(addGoogleMeetUrl=True),
            "meet url": reminder(googleMeetUrl="abc-defg-hij"),
            "attachments": reminder(attachments=[{"fileUrl": "https://x.invalid"}]),
            "repeat": reminder(recurrenceData=["RRULE:FREQ=DAILY"]),
            "location": reminder(location="Dentist"),
            "time zone": reminder(timeZone="Europe/Paris"),
            "visibility": reminder(visibility="public"),
            "event type": reminder(eventType="OUT_OF_OFFICE"),
            "all day": reminder(allDay=True),
            "default reminders": reminder(useDefaultReminders=True),
            "no popup": reminder(overrideReminders=None),
            "popup early": reminder(overrideReminders=[{"method": "popup", "minutes": 10}]),
            "email": reminder(overrideReminders=[{"method": "email", "minutes": 0}]),
            "two alerts": reminder(overrideReminders=[{"method": "popup", "minutes": 0}] * 2),
            "no summary": reminder(summary=" "),
            "long summary": reminder(summary="x" * 121),
            "long description": reminder(description="x" * 301),
            "html": reminder(description="<a href='x'>call</a>"),
            "bad time": reminder(startTime="six o'clock"),
            "offset": reminder(startTime="2026-12-15T18:00:00Z", endTime="2026-12-15T18:05:00Z"),
            "past": reminder(startTime="2026-12-15T17:00:00", endTime="2026-12-15T17:05:00"),
            "too far": reminder(startTime="2027-12-17T18:00:00", endTime="2027-12-17T18:05:00"),
            "long event": reminder(endTime="2026-12-15T19:00:00"),
        }
        for why, args in refused.items():
            with self.subTest(why):
                self.assertIsInstance(check(args), str)
        self.assertIsInstance(check(reminder(), tool=TOOL.replace("create", "delete")), str)
        self.assertIsInstance(check(reminder(), calendar=None), str)
        self.assertIsInstance(check("not a dict"), str)

    def test_exact_mode_allows_the_approved_arguments_once(self):
        approved = reminder()
        policy = {"calendar_id": CALENDAR, "approved": approved}
        exact = reminder_guard.check_exact
        self.assertIsNone(exact(TOOL, dict(approved), policy, NOW, used=False))
        # The same after the "false or empty is absent" cleaning.
        self.assertIsNone(exact(TOOL, {**approved, "attendees": [], "allDay": False}, policy, NOW, False))
        self.assertIsInstance(exact(TOOL, approved, policy, NOW, used=True), str)
        for different in (
            reminder(summary="Reminder: call the bank"),
            reminder(startTime="2026-12-15T18:01:00", endTime="2026-12-15T18:06:00"),
            reminder(calendarId="primary"),
            reminder(description="Extra"),
            reminder(overrideReminders=None),
        ):
            with self.subTest(different=different):
                self.assertIsInstance(exact(TOOL, different, policy, NOW, False), str)
        # An approved set the rules refuse is refused too (the code cannot approve a bad one).
        late = reminder(startTime="2026-12-15T17:00:00", endTime="2026-12-15T17:05:00")
        self.assertIsInstance(exact(TOOL, late, {**policy, "approved": late}, NOW, False), str)
        self.assertIsInstance(exact(TOOL, approved, {"calendar_id": CALENDAR}, NOW, False), str)

    def test_the_hook_allows_once_refuses_with_exit_code_2_and_logs_no_details(self):
        with tempfile.TemporaryDirectory() as folder:
            start = (datetime.now() + timedelta(days=1)).replace(hour=10, minute=0, second=0, microsecond=0)
            good = reminder(startTime=start.isoformat(), endTime=(start + timedelta(minutes=5)).isoformat())
            policy = Path(folder) / "write-abc.json"
            policy.write_text(json.dumps({"calendar_id": CALENDAR, "approved": good}))

            def hook(args):
                call = {"session_id": "s1", "tool_name": TOOL, "tool_input": args}
                return subprocess.run(
                    [sys.executable, "-I", reminder_guard.__file__, str(policy)],
                    input=json.dumps(call),
                    capture_output=True,
                    text=True,
                )

            refused = hook({**good, "summary": "Reminder: something else"})
            self.assertEqual(refused.returncode, 2)
            self.assertIn("exactly the given arguments", refused.stderr)
            self.assertEqual(hook(good).returncode, 0)
            again = hook(good)
            self.assertEqual(again.returncode, 2)
            self.assertIn("already sent once", again.stderr)
            log = [json.loads(line) for line in (Path(folder) / "guard.log").read_text().splitlines()]
            self.assertEqual([entry["allowed"] for entry in log], [False, True, False])
            self.assertEqual({entry["write"] for entry in log}, {"write-abc"})
            # The log holds decisions, not the calendar or the reminder's text.
            text = json.dumps(log)
            self.assertNotIn(CALENDAR, text)
            self.assertNotIn("dentist", text)
            # A guard that cannot read its policy refuses too.
            policy.unlink()
            broken = hook(good)
            self.assertEqual(broken.returncode, 2)
            self.assertIn("nothing was created", broken.stderr)


if __name__ == "__main__":
    unittest.main()
