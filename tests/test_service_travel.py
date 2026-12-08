"""The travel service: Google Routes with the user's own key, against a fake Routes API.
The key here is made up; no request leaves the machine."""

import datetime
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error
from zoneinfo import ZoneInfo

from assistant_server import services
from assistant_server.config import Config
from assistant_server.planner import claude_cli
from assistant_server.services import tools as tool_server
from assistant_server.services import travel
from assistant_server.services.travel import TRAVEL

NOW = datetime.datetime(2026, 11, 17, 7, 0, tzinfo=datetime.timezone.utc)
LONDON = ZoneInfo("Europe/London")
FAKE_KEY = "fake-key-for-tests"


class Response:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def google(routes_by_mode, seen=None, fail=()):
    """A fake Routes API: one canned answer per travel mode."""

    def opener(request, timeout):
        body = json.loads(request.data)
        if seen is not None:
            seen.append((body, dict(request.header_items())))
        if body["travelMode"] in fail:
            raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(b"{}"))
        return Response({"routes": routes_by_mode.get(body["travelMode"], [])})

    return opener


def walk(seconds):
    return {"travelMode": "WALK", "staticDuration": "%ds" % seconds}


def ride(line, kind, start, end, leave, arrive, seconds):
    stops = {"departureStop": {"name": start}, "arrivalStop": {"name": end}}
    stops.update(departureTime=leave, arrivalTime=arrive)
    return {
        "travelMode": "TRANSIT",
        "staticDuration": "%ds" % seconds,
        "transitDetails": {
            "stopDetails": stops,
            "transitLine": {"name": line, "vehicle": {"name": {"text": kind}, "type": "SUBWAY"}},
        },
    }


TUBE = {
    "duration": "1740s",
    "polyline": {"encodedPolyline": "abc"},
    "travelAdvisory": {"transitFare": {"currencyCode": "GBP", "units": "2", "nanos": 800000000}},
    "legs": [
        {
            "steps": [
                walk(300),
                ride(
                    "Victoria",
                    "Underground",
                    "Pimlico",
                    "Oxford Circus",
                    "2026-11-17T08:50:00Z",
                    "2026-11-17T08:58:00Z",
                    480,
                ),
                walk(240),
            ]
        }
    ],
}
ANSWERS = {
    "TRANSIT": [TUBE],
    "DRIVE": [{"duration": "1260s", "distanceMeters": 6400, "polyline": {"encodedPolyline": "car"}}],
    "BICYCLE": [{"duration": "1500.5s", "distanceMeters": 5900}],
    "WALK": [{"duration": "4320s", "distanceMeters": 5600}],
}


class TravelTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = Config(Path(folder.name))
        self.config.planner.mkdir(parents=True)
        patch = mock.patch.dict(os.environ, {"GOOGLE_MAPS_API_KEY": ""})
        patch.start()
        self.addCleanup(patch.stop)

    def options(self, opener, **kw):
        return travel.options(
            "SW1A 1AA", "Oxford Circus", key=FAKE_KEY, opener=opener, now=NOW, zone=LONDON, **kw
        )

    def test_set_up_is_the_key_file_or_the_variable(self):
        self.assertFalse(TRAVEL.set_up(self.config, ()))
        self.assertEqual(services.local_ready(self.config), [])
        (self.config.planner / "google-maps.key").write_text(" %s\n" % FAKE_KEY)
        self.assertTrue(TRAVEL.set_up(self.config, ()))
        self.assertEqual(travel.google_key(self.config), FAKE_KEY)
        self.assertEqual(services.local_ready(self.config), ["travel"])
        (self.config.planner / "google-maps.key").write_text("\n")
        self.assertFalse(TRAVEL.set_up(self.config, ()))
        with mock.patch.dict(os.environ, {"GOOGLE_MAPS_API_KEY": FAKE_KEY}):
            self.assertTrue(TRAVEL.set_up(self.config, ()))
            self.assertNotIn(FAKE_KEY, TRAVEL.detail(self.config))

    def test_the_planner_gets_the_tool_server_or_the_sentence(self):
        planner = claude_cli.ClaudeCLIPlanner(directory=self.config.planner, config=self.config)
        self.assertEqual(planner.tool_servers(), {})
        command = planner._command(claude_cli.Key())
        system = command[command.index("--system-prompt") + 1]
        self.assertIn(TRAVEL.missing, system)
        (self.config.planner / "google-maps.key").write_text(FAKE_KEY)
        servers = planner.tool_servers()
        self.assertNotIn(FAKE_KEY, json.dumps(servers))
        command = planner._command(claude_cli.Key())
        system = command[command.index("--system-prompt") + 1]
        self.assertIn("mcp__services__travel_options", system)
        self.assertNotIn(TRAVEL.missing, system)
        self.assertIn("mcp__services", command[command.index("--allowedTools") :])

    def test_one_call_gives_every_way_with_when_to_leave(self):
        seen = []
        result = self.options(google(ANSWERS, seen), arrive_by="2026-11-17T09:30")
        journey = result["journeys"][0]
        self.assertEqual((journey["leave"], journey["arrive"]), ("2026-11-17T08:45", "2026-11-17T09:02"))
        self.assertEqual(journey["legs"][1]["summary"], "Victoria underground from Pimlico to Oxford Circus")
        self.assertEqual(journey["fare_pence"], 280)
        self.assertEqual(
            result["other_ways"]["car"],
            {"minutes": 21, "km": 6.4, "leave": "2026-11-17T09:09", "arrive": "2026-11-17T09:30"},
        )
        self.assertEqual(result["other_ways"]["bicycle"]["minutes"], 26)
        self.assertNotIn("_polyline", json.dumps(result), "route lines never reach the planner")
        self.assertEqual(len(seen), 4)
        for body, headers in seen:
            self.assertEqual(headers["X-goog-api-key"], FAKE_KEY)
            self.assertNotIn("regionCode", body)

    def test_a_region_names_lines_as_people_say_them_there(self):
        seen = []
        first = self.options(google(ANSWERS, seen), region="gb")["journeys"][0]
        self.assertEqual(first["legs"][1]["summary"], "Victoria line from Pimlico to Oxford Circus")
        self.assertEqual((seen[0][0]["languageCode"], seen[0][0]["regionCode"]), ("en-GB", "gb"))
        first = self.options(google(ANSWERS), region="us")["journeys"][0]
        self.assertEqual(first["legs"][1]["summary"], "Victoria train from Pimlico to Oxford Circus")

    def test_a_way_that_fails_is_left_out_and_all_failing_raises(self):
        result = self.options(google(ANSWERS, fail=("BICYCLE",)))
        self.assertEqual(set(result["other_ways"]), {"car", "walk"})
        self.assertIn("no route", self.options(google({}))["problem"])
        with self.assertRaises(urllib.error.HTTPError):
            self.options(google(ANSWERS, fail=("TRANSIT", "DRIVE", "BICYCLE", "WALK")))
        with self.assertRaises(ValueError):
            self.options(google(ANSWERS), arrive_by="9.30")

    def test_the_tool_server_answers_and_never_shows_the_key(self):
        (self.config.planner / "google-maps.key").write_text(FAKE_KEY)
        failing = google(ANSWERS, fail=("TRANSIT", "DRIVE", "BICYCLE", "WALK"))

        def call(arguments, opener):
            original = TRAVEL.call
            with mock.patch.object(TRAVEL, "call", lambda t, a, c: original(t, a, c, opener=opener)):
                return tool_server.call("travel_options", arguments, self.config)

        good = call({"origin": "SW1A 1AA", "destination": "Oxford Circus"}, google(ANSWERS))
        self.assertEqual(json.loads(good["content"][0]["text"])["source"], "Google Maps")
        broken = call({"origin": "SW1A 1AA", "destination": "Oxford Circus"}, failing)
        self.assertEqual(broken["content"][0]["text"], "Google Maps failed: HTTPError")
        wrong = call({"origin": "SW1A 1AA"}, google(ANSWERS))
        self.assertEqual(wrong["content"][0]["text"], "travel_options needs origin and destination")
        self.assertNotIn(FAKE_KEY, json.dumps([good, broken, wrong]))


if __name__ == "__main__":
    unittest.main()
