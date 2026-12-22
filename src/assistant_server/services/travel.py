"""Travel times: public transport, car, bicycle and on foot, from Google Maps (the Routes API)
with the user's own Google Maps Platform key.

Set up: the key is one line in `google-maps.key` in the planner's folder of the data folder
(Config.planner), or GOOGLE_MAPS_API_KEY. It is read for each planner command and at each
call, and is never logged, printed or put in an answer.

One tool, travel_options, answers every way in one call: four Routes requests at once, one
per way of travelling. The planner gets times already worked out: when to leave and arrive
for each way. Read-only: the origin and destination text of a request (and its time) go to
routes.googleapis.com and nowhere else; nothing is stored.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import math
import os
import re
import urllib.request
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..features import Feature

KEY_FILE = "google-maps.key"
KEY_VARIABLE = "GOOGLE_MAPS_API_KEY"
MOMENT = re.compile(r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})")
TOOL = {
    "name": "travel_options",
    "description": (
        "Travel between two places: public transport journeys (journeys: when to leave and arrive, "
        "the legs, the fare) and, in other_ways, the time by car, by bicycle and on foot. One call "
        "returns every way that could be worked out; a way that is missing is not available, so do "
        "not estimate it. Give arrive_by to learn when to leave for an appointment: each way then "
        "says when to leave. Places can be a postcode, an address, a station or a venue name with "
        "its area."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "origin": {"type": "string", "minLength": 2, "maxLength": 180},
            "destination": {"type": "string", "minLength": 2, "maxLength": 180},
            "arrive_by": {
                "type": "string",
                "description": "Local time to arrive by, YYYY-MM-DDTHH:MM. Omit to leave now.",
            },
            "depart_at": {"type": "string", "description": "Local time to leave at, YYYY-MM-DDTHH:MM."},
        },
        "required": ["origin", "destination"],
        "additionalProperties": False,
    },
}

# Google Maps Platform, Routes API (computeRoutes). One request per way of travelling.
GOOGLE = "https://routes.googleapis.com/directions/v2:computeRoutes"
WAYS = {"car": "DRIVE", "bicycle": "BICYCLE", "walk": "WALK"}
SIMPLE_FIELDS = "routes.duration,routes.distanceMeters,routes.polyline.encodedPolyline"
TRANSIT_FIELDS = (
    "routes.duration,routes.travelAdvisory.transitFare,routes.legs.steps.travelMode,"
    "routes.legs.steps.staticDuration,routes.legs.steps.transitDetails,routes.polyline.encodedPolyline"
)
# A metro line as people say it where they live: "F train" in New York, "Victoria line" in London.
LINE_WORDS = {
    "SUBWAY": {"us": "train", "gb": "line"},
    "METRO_RAIL": {"us": "train", "gb": "line"},
}


def google_key(config):
    """The user's key (GOOGLE_MAPS_API_KEY, else the key file), or None."""
    value = os.environ.get(KEY_VARIABLE)
    if not value:
        try:
            value = (config.planner / KEY_FILE).read_text()
        except OSError:
            return None
    return value.strip() or None


def local_zone():
    from ..rules.clock import local_zone as name

    try:
        return ZoneInfo(name())
    except (ZoneInfoNotFoundError, ValueError):
        return datetime.timezone.utc


def _moment(text, zone):
    match = MOMENT.match(str(text))
    if not match:
        raise ValueError("Times must look like YYYY-MM-DDTHH:MM")
    return datetime.datetime(*map(int, match.groups()), tzinfo=zone)


def _local(moment, zone):
    return moment.astimezone(zone).strftime("%Y-%m-%dT%H:%M")


def _seconds(value):
    """'1234s' or '3.5s' as seconds."""
    return float(str(value or "0s").rstrip("s") or 0)


def _minutes(seconds):
    return max(1, round(seconds / 60))


def _stamp(moment):
    return moment.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _google(body, fields, key, opener):
    request = urllib.request.Request(
        GOOGLE,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": key,
            "X-Goog-FieldMask": fields,
            "User-Agent": "home-voice-assistant",
        },
        method="POST",
    )
    with opener(request, timeout=10) as response:
        return json.loads(response.read() or b"{}").get("routes") or []


def _transit_journey(route, arrive_by, start, region, zone):
    """One public transport route as leave, arrive, minutes and legs."""
    legs, first_departure, last_arrival, walk_before, walk_after = [], None, None, 0.0, 0.0
    for leg in route.get("legs") or []:
        for step in leg.get("steps") or []:
            seconds = _seconds(step.get("staticDuration"))
            details = step.get("transitDetails")
            if not details:
                # Walking between stops: one leg per stretch, however many turns it has.
                if first_departure is None:
                    walk_before += seconds
                else:
                    walk_after += seconds
                if legs and legs[-1]["mode"] == "walking":
                    legs[-1]["seconds"] += seconds
                else:
                    legs.append({"mode": "walking", "seconds": seconds})
                continue
            stops = details.get("stopDetails") or {}
            line = details.get("transitLine") or {}
            vehicle = line.get("vehicle") or {}
            name = line.get("nameShort") or line.get("name") or ""
            kind = ((vehicle.get("name") or {}).get("text") or vehicle.get("type") or "transit").lower()
            if first_departure is None and stops.get("departureTime"):
                first_departure = datetime.datetime.fromisoformat(
                    stops["departureTime"].replace("Z", "+00:00")
                )
            if stops.get("arrivalTime"):
                last_arrival = datetime.datetime.fromisoformat(stops["arrivalTime"].replace("Z", "+00:00"))
                walk_after = 0.0
            said = LINE_WORDS.get(str(vehicle.get("type") or "").upper(), {}).get(region, kind)
            summary = " ".join(part for part in (name, said if name else kind) if part)
            if (stops.get("departureStop") or {}).get("name"):
                summary += " from " + stops["departureStop"]["name"]
            if (stops.get("arrivalStop") or {}).get("name"):
                summary += " to " + stops["arrivalStop"]["name"]
            legs.append({"mode": kind, "seconds": seconds, "summary": summary})
    total = _seconds(route.get("duration"))
    if first_departure and last_arrival:
        leave = first_departure - datetime.timedelta(seconds=walk_before)
        arrive = last_arrival + datetime.timedelta(seconds=walk_after)
    elif arrive_by:
        arrive = arrive_by
        leave = arrive - datetime.timedelta(seconds=total)
    else:
        leave = start
        arrive = leave + datetime.timedelta(seconds=total)
    journey = {
        "_polyline": (route.get("polyline") or {}).get("encodedPolyline"),
        "leave": _local(leave, zone),
        "arrive": _local(arrive, zone),
        "minutes": _minutes((arrive - leave).total_seconds()),
        "legs": [
            {
                "mode": leg["mode"],
                "minutes": _minutes(leg["seconds"]),
                "summary": leg.get("summary") or "Walk %d min" % _minutes(leg["seconds"]),
            }
            for leg in legs
        ],
    }
    fare = (route.get("travelAdvisory") or {}).get("transitFare") or {}
    if fare.get("currencyCode") == "GBP" and ("units" in fare or "nanos" in fare):
        journey["fare_pence"] = int(fare.get("units") or 0) * 100 + round(int(fare.get("nanos") or 0) / 1e7)
    return journey


def drop_lines(result, origin, destination):
    """The default for what becomes of each route's line: dropped (the planner never reads it)."""
    for way in list(result.get("journeys") or []) + list((result.get("other_ways") or {}).values()):
        way.pop("_polyline", None)
    return result


def options(
    origin,
    destination,
    arrive_by=None,
    depart_at=None,
    *,
    key,
    region=None,
    zone=None,
    opener=urllib.request.urlopen,
    now=None,
    lines=drop_lines,
):
    """Every way of travelling Google can work out, each with when to leave and arrive.

    `region`: the two-letter region of the user ("gb", "us"), for place names and how lines
    are said; None leaves it to Google. `zone`: the times' timezone (the machine's, or
    ASSISTANT_SERVER_TIMEZONE, by default). `lines(result, origin, destination)`: what becomes
    of each route's line (an integration that draws maps keeps them); dropped by default."""
    for value in (origin, destination):
        if not isinstance(value, str) or not 2 <= len(value.strip()) <= 180:
            raise ValueError("origin and destination must be place names")
    if arrive_by and depart_at:
        raise ValueError("Give arrive_by or depart_at, not both")
    zone = zone or local_zone()
    now = now or datetime.datetime.now(datetime.timezone.utc)
    arrive = _moment(arrive_by, zone) if arrive_by else None
    start = _moment(depart_at, zone) if depart_at else now
    base = {
        "origin": {"address": origin.strip()},
        "destination": {"address": destination.strip()},
        "units": "METRIC",
    }
    if region:
        # Names in the user's own English: a New York "Subway", a London "Underground".
        base.update(languageCode="en-US" if region == "us" else "en-GB", regionCode=region)
        base = {k: base[k] for k in ("origin", "destination", "languageCode", "regionCode", "units")}

    def transit():
        body = {**base, "travelMode": "TRANSIT", "computeAlternativeRoutes": True}
        if arrive:
            body["arrivalTime"] = _stamp(arrive)
        elif depart_at:
            body["departureTime"] = _stamp(start)
        found = [
            _transit_journey(route, arrive, start, region, zone)
            for route in _google(body, TRANSIT_FIELDS, key, opener)
        ]
        # Latest departure that still arrives in time first; else the soonest arrival.
        (
            found.sort(key=lambda j: j["leave"], reverse=True)
            if arrive
            else found.sort(key=lambda j: j["arrive"])
        )
        return found[:3]

    def other(mode):
        body = {**base, "travelMode": mode}
        if mode == "DRIVE":
            # Traffic as it is expected about when the drive happens. Google takes an
            # arrival time for public transport only, so half an hour before stands in.
            body["routingPreference"] = "TRAFFIC_AWARE"
            around = arrive - datetime.timedelta(minutes=30) if arrive else start
            if around > now + datetime.timedelta(minutes=1):
                body["departureTime"] = _stamp(around)
        elif depart_at and start > now:
            body["departureTime"] = _stamp(start)
        routes = _google(body, SIMPLE_FIELDS, key, opener)
        if not routes:
            return None
        # Whole minutes, rounded up: leaving a little early is the safe side.
        minutes = max(1, math.ceil(_seconds(routes[0].get("duration")) / 60))
        leave = arrive - datetime.timedelta(minutes=minutes) if arrive else start
        return {
            "_polyline": (routes[0].get("polyline") or {}).get("encodedPolyline"),
            "minutes": minutes,
            "km": round((routes[0].get("distanceMeters") or 0) / 1000, 1),
            "leave": _local(leave, zone),
            "arrive": _local(leave + datetime.timedelta(minutes=minutes), zone),
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {
            "transit": pool.submit(transit),
            **{way: pool.submit(other, mode) for way, mode in WAYS.items()},
        }
    failures = {way: job.exception() for way, job in jobs.items() if job.exception()}
    if len(failures) == len(jobs):
        raise next(iter(failures.values()))
    result = {"source": "Google Maps", "journeys": [] if "transit" in failures else jobs["transit"].result()}
    ways = {way: jobs[way].result() for way in WAYS if way not in failures and jobs[way].result() is not None}
    if ways:
        result["other_ways"] = ways
    if not result["journeys"] and not ways:
        result["problem"] = (
            "Google Maps found no route between those places; give a postcode or fuller address"
        )
    elif not result["journeys"]:
        result["problem"] = "No public transport route found"
    lines(result, origin, destination)
    return result


def arguments_of(arguments):
    """(origin, destination, arrive_by, depart_at) from travel_options' arguments."""
    arguments = arguments or {}
    unknown = set(arguments) - {"origin", "destination", "arrive_by", "depart_at"}
    if unknown or "origin" not in arguments or "destination" not in arguments:
        raise ValueError("travel_options needs origin and destination")
    return (
        arguments["origin"],
        arguments["destination"],
        arguments.get("arrive_by") or None,
        arguments.get("depart_at") or None,
    )


class Travel(Feature):
    name = "travel"
    title = "Google Maps"
    needs = "journeys: how long it takes to get somewhere, when to leave, which way to go"
    missing = "Travel times aren't set up yet: add a Google Maps key to the assistant's data folder."
    tools = (TOOL,)

    def ready(self, setup):
        return google_key(setup.config) is not None

    def note(self, setup):
        return (
            "\nTravel: mcp__services__travel_options gives every way of getting between two places "
            "(public transport, car, bicycle, on foot) with when to leave. For when to leave for an "
            "appointment, give arrive_by a few minutes before it starts. Give the way that fits what "
            "user_profile says about how the user travels, and another only when it is clearly better "
            "or asked for."
        )

    def call(self, tool, arguments, setup, opener=urllib.request.urlopen):
        key = google_key(setup.config)
        if key is None:
            raise ValueError("Travel times are not set up")
        return options(*arguments_of(arguments), key=key, opener=opener)

    def detail(self, setup):
        if os.environ.get(KEY_VARIABLE):
            return "key from %s" % KEY_VARIABLE
        path = setup.config.planner / KEY_FILE
        return ("key file " if path.exists() else "put the key in ") + str(path)

    def label(self, tool):
        return "Travel · route options"


TRAVEL = Travel()
