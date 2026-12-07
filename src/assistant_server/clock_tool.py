"""Read-only household clock. Uses installed timezone rules, never model memory."""

from datetime import datetime, timezone
import os
import re
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ALIASES = {
    "london": "Europe/London",
    "paris": "Europe/Paris",
    "tokyo": "Asia/Tokyo",
    "new york": "America/New_York",
    "los angeles": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles",
    "sydney": "Australia/Sydney",
    "utc": "UTC",
    "gmt": "Etc/GMT",
}
TOOL = {
    "type": "function",
    "name": "clock_now",
    "description": "Read the real current date, weekday and time, defaulting to the household timezone. Optionally supply an IANA timezone such as Asia/Tokyo. Read-only; no alarms or clock changes.",
    "inputSchema": {
        "type": "object",
        "properties": {"timezone": {"type": "string", "maxLength": 128}},
        "additionalProperties": False,
    },
}


def household_zone():
    """The household's timezone: ASSISTANT_SERVER_TIMEZONE, else this machine's own, else UTC."""
    if os.environ.get("ASSISTANT_SERVER_TIMEZONE"):
        return os.environ["ASSISTANT_SERVER_TIMEZONE"]
    target = os.path.realpath("/etc/localtime")
    return target.split("zoneinfo/", 1)[1] if "zoneinfo/" in target else "UTC"


def read_clock(zone=None, *, now=None):
    key = zone if zone is not None else household_zone()
    if not isinstance(key, str) or not 1 <= len(key) <= 128 or key.startswith("/") or ".." in key:
        raise ValueError("Expected an IANA timezone")
    key = ALIASES.get(key.casefold(), key)
    try:
        tz = ZoneInfo(key)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError("Unknown timezone; use an IANA identifier") from None
    instant = now if now is not None else datetime.now(timezone.utc)
    if instant.tzinfo is None:
        raise ValueError("Clock instant must be timezone-aware")
    local = instant.astimezone(tz)
    return {
        "timezone": key,
        "iso8601": local.isoformat(timespec="seconds"),
        "utc_iso8601": instant.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "unix_seconds": int(instant.timestamp()),
        "date": local.date().isoformat(),
        "time": local.strftime("%H:%M:%S"),
        "weekday": local.strftime("%A"),
        "utc_offset_seconds": int(local.utcoffset().total_seconds()),
        "abbreviation": local.tzname(),
        "is_dst": bool(local.dst()),
    }


def call_clock(arguments):
    if not isinstance(arguments, dict) or set(arguments) - {"timezone"}:
        raise ValueError("Invalid clock arguments")
    if "timezone" in arguments and not isinstance(arguments["timezone"], str):
        raise ValueError("Expected an IANA timezone string")
    return read_clock(arguments.get("timezone"))


def direct_plan(text):
    """Exact whole-request fast path; compounds continue to the normal planner."""
    value = " ".join(text.casefold().replace("’", "'").split()).strip(" .?!")
    kind = None
    zone = None
    m = re.fullmatch(
        r"(?:please )?(?:what time is it|what(?:'s| is) the (?:current )?time"
        r"|(?:(?:can|could) you (?:please )?)?tell me (?:the (?:current )?time|what time (?:it is|is it))"
        r"|do you have the time)(?: (?:right )?now| today)?(?: in (.+?))?(?: please)?",
        value,
    )
    if m:
        kind = "time"
        zone = m.group(1)
    elif re.fullmatch(r"what(?:'s| is) (?:the |today's )?(?:current )?date(?: today)?", value):
        kind = "date"
    elif re.fullmatch(r"what day(?: of the week)? is (?:it|today)(?: today)?", value):
        kind = "day"
    if kind is None:
        return None
    try:
        clock = read_clock(zone)
    except ValueError:
        return None
    local = datetime.fromisoformat(clock["iso8601"])
    if kind == "time":
        stamp = local.strftime("%I:%M %p").lstrip("0")
        speech = ("In " + zone + ", it's " + stamp + ".") if zone else ("It's " + stamp + ".")
    elif kind == "day":
        speech = "Today is " + clock["weekday"] + "."
    else:
        speech = "Today is " + local.strftime("%A, %d %B %Y").replace(", 0", ", ") + "."
    return {"speech": speech, "actions": [], "memory_updates": [], "follow_up": False}, clock


def fast_answer(text, progress=None):
    started = time.perf_counter()
    result = direct_plan(text)
    if result is None:
        return None
    plan, clock = result
    if progress:
        import uuid

        progress(
            "gpt.tool",
            tool_id=str(uuid.uuid4()),
            tool_name="Current time",
            state="complete",
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
        )
    return plan, {
        "planner": "clock.now",
        "clock_calls": 1,
        "clock_timezone": clock["timezone"],
        "clock_observed_at": clock["iso8601"],
        "gpt_total_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def needs_lookup(text):
    return bool(re.search(r"\b(?:time in|time is it in|time ?zones?|clock_now)\b", text, re.I))
