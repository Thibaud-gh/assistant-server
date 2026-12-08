"""The public dashboard's data loading (assistant_server.dashboard): a small synthetic event
log and turn records in a temporary data folder, read back for the page."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request


from assistant_server import config
from assistant_server.dashboard import server
from assistant_server.dashboard.__main__ import main

T0 = 1_800_000_000.0


def device(at, name, **data):
    return {"at": at, "event": "device.event", "name": name, "data": data}


def stage(ms, name, **fields):
    return {"stage": name, "elapsed_ms": ms, **fields}


class DataFolder:
    """A data folder with an event log and turn records, as the pipeline writes them."""

    def __init__(self, root):
        self.config = config.Config(Path(root))
        self.config.event_log.parent.mkdir(parents=True, exist_ok=True)
        self.config.recordings.mkdir(parents=True)
        self.sources = server.Sources.from_config(self.config)

    def log(self, *events):
        with open(self.config.event_log, "a") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")

    def record(self, turn, events, source="wakeword", hyps=()):
        folder = self.config.recordings / turn
        folder.mkdir(exist_ok=True)
        (folder / "session.json").write_text(
            json.dumps(
                {
                    "session": turn,
                    "created_at": T0,
                    "device_source": source,
                    "pipeline_events": events,
                    "hypothesis_history": list(hyps),
                }
            )
        )


def one_request(folder, turn="turn-1", at=T0):
    """A request: wake word, a pause, a plan, the answer, its voice, the end of playback."""
    folder.log(
        device(at, "wakeword", session=turn, source="wakeword"),
        {"at": at + 0.5, "event": "audio.received", "session": turn},  # not drawn
        device(at + 2.0, "endpoint.speech.end", session=turn),
        {"at": at + 4.0, "event": "judge.verdict", "session": turn, "verdict": "continue", "took_ms": 900},
        device(at + 6.0, "playback.complete", session=turn, status="ok", private="x"),
    )
    folder.record(
        turn,
        [
            stage(0, "listening", label="Listening", state="active"),
            stage(2000, "endpoint", label="Possible ending · still listening", state="active"),
            {"stage": "speculation.input", "request": "what time is it", "revision": 1},
            {"stage": "context", "user_profile": {"memories": {"a": "a private memory"}}},
            stage(2100, "planner", label="Planner thinking", state="active", revision=1),
            stage(3000, "planner", label="Planner plan ready", state="complete", revision=1),
            stage(3100, "commit", label="Answer ready", state="complete", revision=1),
            stage(3200, "device", label="skill.open · completed", state="complete"),
            stage(3300, "tts", label="Voice speaking", state="complete"),
            {"stage": "timeline", "events": []},
        ],
        hyps=[{"received_after_wake_ms": 1500, "model": "qwen", "text": "what time is it", "final": True}],
    )


class SlimTests(unittest.TestCase):
    def test_device_events_keep_only_what_the_page_draws(self):
        x = server.slim(device(T0, "playback.complete", session="s", status="ok", secret="no"))
        self.assertEqual(x, {"t": T0, "kind": "playback.complete", "session": "s", "status": "ok"})
        self.assertIsNone(server.slim(device(T0, "playback.level", session="s")))
        self.assertIsNone(server.slim({"event": "judge.verdict", "session": "s"}))  # no time
        music = server.slim(device(T0, "skills.state", music={"playing": 1, "title": "A", "artist": "B"}))
        self.assertEqual((music["kind"], music["playing"], music["title"]), ("music", True, "A"))

    def test_judges_and_barge_ins_keep_their_verdicts(self):
        judge = server.slim({"at": T0, "event": "judge.verdict", "session": "s", "verdict": "ignore", "x": 1})
        self.assertEqual(
            (judge["kind"], judge["verdict"], judge["session"]), ("judge.verdict", "ignore", "s")
        )
        self.assertNotIn("x", judge)
        barge = server.slim(
            {"at": T0, "event": "barge.verdict", "session": "s", "verdict": "continue", "why": "judge"}
        )
        self.assertEqual(
            barge, {"t": T0, "kind": "barge.verdict", "session": "s", "verdict": "continue", "why": "judge"}
        )

    def test_observation_events_read_as_the_logs_own(self):
        started = server.slim({"at": T0, "event": "turn.started", "turn_id": "t", "trigger": "follow_up"})
        self.assertEqual(started, {"t": T0, "kind": "wakeword", "session": "t", "source": "followup"})
        ended = server.slim({"at": T0, "event": "reply.ended", "turn_id": "t", "speech_id": 3})
        self.assertEqual(ended, {"t": T0, "kind": "playback.complete", "session": "t"})
        cancelled = server.slim({"at": T0, "event": "turn.cancelled", "turn_id": "t", "reason": "new_wake"})
        self.assertEqual((cancelled["kind"], cancelled["reason"]), ("assistant.cancelled", "new_wake"))
        device_end = server.slim({"at": T0, "event": "endpoint.proposed", "turn_id": "t", "source": "device"})
        self.assertEqual(device_end["kind"], "endpoint.speech.end")
        self.assertIsNone(
            server.slim({"at": T0, "event": "endpoint.proposed", "turn_id": "t", "source": "desktop"})
        )
        verdict = server.slim(
            {"at": T0, "event": "judge.verdict", "turn_id": "t", "session": "dev", "verdict": "x"}
        )
        self.assertEqual(verdict["session"], "t")

    def test_times_are_epoch_seconds_or_iso_utc(self):
        self.assertEqual(server.when("12.5"), 12.5)
        self.assertEqual(server.when("1970-01-01T00:01:00Z"), 60.0)
        self.assertEqual(server.when("1970-01-01T00:01:00"), 60.0)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = DataFolder(self.tmp.name)

    def test_a_stretch_of_the_log_with_its_turn_records(self):
        # enough earlier events that the log is bisected, not read from the start
        self.folder.log(
            *({"at": T0 - 5000 + i, "event": "audio.received", "pad": "x" * 200} for i in range(600))
        )
        one_request(self.folder)
        self.folder.log(device(T0 + 500, "wakeword", session="later"))  # outside the stretch
        data = server.history(self.folder.sources, T0 - 1, T0 + 10)
        self.assertEqual((data["mode"], data["t0"], data["end"]), ("replay", T0 - 1, T0 + 10))
        self.assertEqual([t["session"] for t in data["turns"]], ["turn-1"])
        turn = data["turns"][0]
        self.assertEqual((turn["t"], turn["source"]), (T0, "wakeword"))
        stages = [e["stage"] for e in turn["events"]]
        self.assertNotIn("context", stages)  # memories given to the planner never reach the page
        self.assertNotIn("timeline", stages)
        self.assertNotIn("private memory", json.dumps(data))
        self.assertEqual(
            turn["hyps"], [{"ms": 1500, "model": "qwen", "text": "what time is it", "final": True}]
        )
        kinds = [d["kind"] for d in data["device"]]
        self.assertEqual(kinds, ["wakeword", "endpoint.speech.end", "judge.verdict", "playback.complete"])
        # the skill opened in the turn, as a state for the page's frame
        self.assertEqual([s["status"] for s in data["skills"]], ["open"])
        self.assertAlmostEqual(data["skills"][0]["t"], T0 + 3.2)

    def test_a_turn_started_by_an_observation_event_takes_its_trigger(self):
        self.folder.log({"at": T0, "event": "turn.started", "turn_id": "t2", "trigger": "barge_in"})
        self.folder.record("t2", [stage(0, "listening", label="Listening")], source=None)
        data = server.history(self.folder.sources, T0 - 1, T0 + 1)
        self.assertEqual(data["turns"][0]["source"], "bargein")

    def test_records_written_before_the_rename_read_with_todays_stage_names(self):
        self.folder.log(device(T0, "wakeword", session="old"))
        self.folder.record("old", [stage(100, "gpt", label="Planner thinking", state="active")])
        events = server.history(self.folder.sources, T0 - 1, T0 + 1)["turns"][0]["events"]
        self.assertEqual(
            [(e["stage"], e["label"], e["elapsed_ms"]) for e in events],
            [("planner", "Planner thinking", 100)],
        )

    def test_missing_records_and_strange_turn_ids_are_skipped(self):
        self.folder.log(
            device(T0, "wakeword", session="no-record"), device(T0 + 1, "wakeword", session="../x")
        )
        data = server.history(self.folder.sources, T0 - 1, T0 + 2)
        self.assertEqual(data["turns"], [])
        self.assertEqual(len(data["device"]), 2)

    def test_an_empty_data_folder_replays_nothing(self):
        empty = server.Sources.from_config(config.Config(Path(self.tmp.name) / "empty"))
        self.assertEqual(server.history(empty, T0, T0 + 1)["turns"], [])


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = DataFolder(self.tmp.name)

    def live(self):
        return server.Live(self.folder.sources, start=False, clock=lambda: T0 + 10)

    def test_follows_the_log_and_the_turn_records(self):
        live = self.live()
        self.assertFalse(live.poll())
        one_request(self.folder)
        self.assertTrue(live.poll())
        snap = live.snapshot
        self.assertEqual(snap["mode"], "live")
        self.assertEqual([t["session"] for t in snap["turns"]], ["turn-1"])
        self.assertEqual(len(snap["device"]), 4)
        self.assertFalse(live.poll())  # nothing new
        # a rewritten record is read again
        record = self.folder.config.recordings / "turn-1/session.json"
        data = json.loads(record.read_text())
        data["pipeline_events"].append(stage(6000, "done", label="Done", state="complete"))
        record.write_text(json.dumps(data))
        import os

        os.utime(record, (T0 + 20, T0 + 20))
        self.assertTrue(live.poll())
        self.assertEqual(live.snapshot["turns"][0]["events"][-1]["stage"], "done")

    def test_keeps_the_latest_turns_and_recent_events(self):
        for i in range(server.KEEP_TURNS + 2):
            self.folder.log(device(T0 + i, "wakeword", session=f"t{i}"))
            self.folder.record(f"t{i}", [stage(0, "listening")])
        self.folder.log(device(T0 - server.LIVE_WINDOW - 60, "skill.close"))  # too old to keep
        live = self.live()
        live.poll()
        sessions = [t["session"] for t in live.snapshot["turns"]]
        self.assertEqual(sessions, [f"t{i}" for i in range(2, server.KEEP_TURNS + 2)])
        self.assertNotIn("skill.close", [d["kind"] for d in live.snapshot["device"]])

    def test_a_long_log_is_read_from_its_tail_and_a_rotated_log_from_the_start(self):
        with mock.patch.object(server, "TAIL_BYTES", 500):
            self.folder.log(*({"at": T0 + i / 100, "event": "padding", "x": "y" * 50} for i in range(40)))
            self.folder.log(device(T0 + 1, "wakeword", session="a"))
            live = self.live()
            self.assertTrue(live.poll())
            self.assertEqual([d["session"] for d in live.device], ["a"])
        self.folder.config.event_log.write_text(json.dumps(device(T0 + 2, "wakeword", session="b")) + "\n")
        self.assertTrue(live.poll())
        self.assertEqual([d["session"] for d in live.device], ["a", "b"])

    def test_the_skill_builder_state_comes_from_the_skill_store(self):
        store = self.folder.config.custom_skills / "default"
        (store / "skills").mkdir(parents=True)
        (store / "skills/garden.json").write_text(json.dumps({"name": "Garden", "description": "plants"}))
        (store / "session.json").write_text(json.dumps({"session": {"status": "open", "name": "Garden"}}))
        live = self.live()
        self.assertTrue(live.poll())
        skill = live.snapshot["skills"][0]
        self.assertEqual((skill["status"], skill["name"], skill["description"]), ("open", "Garden", "plants"))


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = DataFolder(self.tmp.name)
        one_request(self.folder)
        self.server = server.make_server(
            "127.0.0.1", 0, self.folder.sources, {"wake_word": "Computer"}, live=False
        )
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as reply:
            return reply.status, reply.headers["Content-Type"], reply.read()

    def test_serves_the_page_its_script_settings_and_history(self):
        status, kind, body = self.get("/?history=1/2")
        self.assertEqual((status, kind.split(";")[0]), (200, "text/html"))
        self.assertIn(b'src="model.js"', body)
        self.assertIn(b"startDash", self.get("/model.js")[2])
        self.assertEqual(self.get("/settings.js")[2], b'window.DASH_SETTINGS = {"wake_word": "Computer"};\n')
        data = json.loads(self.get(f"/history/{T0 - 1}/{T0 + 10}")[2])
        self.assertEqual([t["session"] for t in data["turns"]], ["turn-1"])

    def test_the_page_loads_nothing_from_the_network(self):
        for path in ("/", "/model.js"):
            body = self.get(path)[2].decode()
            self.assertNotIn("http://", body, path)
            self.assertNotIn("https://", body, path)
            self.assertNotIn("//fonts.", body, path)

    def test_bad_requests(self):
        for path, code in (
            ("/history/x/y", 400),
            ("/stream", 404),
            ("/../config.py", 404),
            ("/server.py", 404),
        ):
            with self.assertRaises(urllib.error.HTTPError) as caught:
                self.get(path)
            self.assertEqual(caught.exception.code, code, path)


class ReplayTests(unittest.TestCase):
    """The optional video renderer's parts that need neither Firefox nor ffmpeg."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_programs_come_from_the_option_the_environment_or_path(self):
        from assistant_server.dashboard import replay

        self.assertEqual(replay.program("ffmpeg", "/opt/ffmpeg"), "/opt/ffmpeg")
        with mock.patch.dict("os.environ", {"ASSISTANT_DASHBOARD_FFMPEG": "/env/ffmpeg"}):
            self.assertEqual(replay.program("ffmpeg"), "/env/ffmpeg")
        with mock.patch.dict("os.environ", {"PATH": str(self.root)}), self.assertRaises(SystemExit):
            replay.program("ffmpeg")

    def test_a_snap_firefox_gets_a_folder_in_the_home_folder(self):
        from assistant_server.dashboard import replay

        wrapper, plain = self.root / "firefox", self.root / "plain"
        wrapper.write_text('#!/bin/sh\nexec /snap/bin/firefox "$@"\n')
        plain.write_text("#!/bin/sh\n")
        self.assertEqual(replay.work_root(str(wrapper)), Path.home() / "assistant-dashboard-render")
        self.assertEqual(replay.work_root(str(plain)), Path(tempfile.gettempdir()))
        self.assertEqual(replay.work_root(str(wrapper), str(self.root)), self.root)

    def test_the_soundtrack_places_each_recording_at_its_turn(self):
        import numpy as np
        import soundfile as sf

        from assistant_server.dashboard import replay

        folder = DataFolder(self.root / "data")
        folder.log(device(T0 + 2, "wakeword", session="t"))
        folder.record("t", [stage(0, "listening")])
        record = folder.config.recordings / "t/session.json"
        record.write_text(json.dumps({**json.loads(record.read_text()), "created_at": T0 + 2}))
        sf.write(str(record.parent / "audio.wav"), np.full(replay.RATE, 0.01), replay.RATE)
        placed, gain, again = replay.soundtrack(folder.sources, T0, T0 + 5, self.root / "mic.wav")
        self.assertEqual((placed, again), ([("t", 2.0, 1.0, None)], 0))
        audio, rate = sf.read(str(self.root / "mic.wav"))
        self.assertEqual((rate, len(audio)), (replay.RATE, 5 * replay.RATE))
        self.assertEqual(float(np.abs(audio[: 2 * replay.RATE]).max()), 0.0)
        self.assertGreater(float(np.abs(audio[2 * replay.RATE : 3 * replay.RATE]).min()), 0.05)  # raised


def tone(seconds, level=0.3, rate=16000):
    import numpy as np

    return level * np.sin(2 * np.pi * 440 * np.arange(int(seconds * rate)) / rate)


class VoicesTests(unittest.TestCase):
    """The assistant's voice in a replay: recorded replies, and replies said again."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = DataFolder(self.root / "data")

    def recorded_turn(self, marks, turn="t", at=T0 + 2):
        """A turn whose reply was recorded: 0.2 s sent from 1 s after its start."""
        import soundfile as sf

        self.folder.log(device(at, "wakeword", session=turn))
        self.folder.record(turn, [stage(0, "listening")])
        record = self.folder.config.recordings / turn / "session.json"
        info = {
            **json.loads(record.read_text()),
            "created_at": at,
            "reply_audio": [
                {"file": "reply-1.wav", "speech_id": None, "interim": False}
                | {"segments": [[1000, 0, 3200]], "marks": marks}
            ],
        }
        record.write_text(json.dumps(info))
        sf.write(str(record.parent / "reply-1.wav"), tone(0.2), 16000, subtype="PCM_16")
        return record.parent, info

    def test_a_recorded_reply_plays_where_it_was_sent_later_when_held_never_after_a_cut(self):
        from assistant_server.dashboard import voices

        start = T0 + 2 + 1 + voices.DEVICE_DELAY
        folder, info = self.recorded_turn([[1400, "held"], [2400, "released"], [1500, "end"]])
        times = [round(t - start, 3) for t, _ in voices.recorded(folder, info)]
        # Frames sent before the hold but still in the device play once it is released.
        self.assertEqual(times, [0, 0.02, 0.04] + [round(1.06 + 0.02 * k, 3) for k in range(7)])
        self.assertTrue(all(len(a) == 320 for _, a in voices.recorded(folder, info)))
        folder, info = self.recorded_turn([[1400, "held"], [1500, "cut"]], turn="u")
        self.assertEqual(len(voices.recorded(folder, info)), 3, "what was held when it was cut never plays")

    def test_the_soundtrack_has_the_recorded_reply_at_its_time_over_the_microphone(self):
        import numpy as np
        import soundfile as sf

        from assistant_server.dashboard import replay, voices

        folder, _ = self.recorded_turn([[1500, "end"]])
        sf.write(str(folder / "audio.wav"), np.full(16000, 0.001), 16000)
        placed, gain, again = replay.soundtrack(self.folder.sources, T0, T0 + 5, self.root / "s.wav")
        self.assertEqual((placed[0][3], again), ("recorded", 0))
        audio, _ = sf.read(str(self.root / "s.wav"))
        at = int((2 + 1 + voices.DEVICE_DELAY) * 16000)
        rms = lambda a, b: float(np.sqrt(np.mean(audio[a:b] ** 2)))
        self.assertGreater(rms(at + 160, at + 3000), 0.05, "the reply")
        self.assertLess(rms(at - 2000, at - 400), 0.01, "not before")

    def test_while_the_assistant_speaks_its_echo_is_lowered_and_speech_over_it_kept(self):
        import numpy as np

        from assistant_server.dashboard import replay

        people = np.full(32000, 0.004)  # its echo, quiet
        people[20000:24000] = 0.08  # speech over it
        speaking = np.zeros(32000, dtype=bool)
        speaking[8000:30000] = True
        gain = replay.duck(people, speaking)
        self.assertAlmostEqual(float(gain[2000]), 1.0)
        self.assertLess(float(gain[15000]), 0.2)
        self.assertGreater(float(gain[22000]), 0.95)

    def two_replies(self):
        """A reply held 1.5 s and resumed, played whole; one stopped by speech over it."""
        f = self.folder
        f.log(
            device(T0 + 1, "wakeword", session="one"),
            {"at": T0 + 3, "event": "tts.generated", "voice": "calm"},
            device(T0 + 10, "playback.complete", session="one"),
            device(T0 + 20, "wakeword", session="two"),
            {"at": T0 + 30, "event": "assistant.cancelled", "session": "two", "reason": "speech_barge_in"},
        )
        for turn, at, end in (("one", T0 + 1, "barge.resumed"), ("two", T0 + 20, "barge.stopped")):
            f.record(
                turn,
                [
                    stage(2900, "reply", label="It is sunny (laugh) and warm."),
                    {
                        "stage": "timeline",
                        "events": [
                            {"ms": 2800, "event": "tts.request", "words": 5, "voice": "cheeky"},
                            {"ms": 3000, "event": "tts.first_audio"},
                            {"ms": 5000, "event": "barge.paused", "spoken_ms": 2000},
                            {"ms": 6500, "event": end, "paused_ms": 1500},
                            {"ms": 9000, "event": "speech.end"},
                        ],
                    },
                ],
            )
            record = f.config.recordings / turn / "session.json"
            record.write_text(json.dumps({**json.loads(record.read_text()), "created_at": at}))

    def test_replies_are_listed_with_what_is_needed_to_say_them_again(self):
        from assistant_server.dashboard import voices

        self.two_replies()
        listed = voices.replies(self.folder.sources, T0, T0 + 60)
        self.assertEqual((listed["format"], listed["device_delay"]), (1, voices.DEVICE_DELAY))
        one, two = listed["replies"]
        d = voices.DEVICE_DELAY
        self.assertEqual(
            {k: one[k] for k in ("session", "text", "voice", "style", "wav", "cut", "why")},
            {
                "session": "one",
                "text": "It is sunny (laugh) and warm.",
                "voice": "calm",
                "style": "cheeky",
                "wav": "01-one-1.wav",
                "cut": None,
                "why": "played whole",
            },
        )
        self.assertEqual(one["pauses"], [{"at": round(2 - d, 3), "for": 1.5}])
        self.assertAlmostEqual(one["start"], T0 + 4 + d, places=2)
        self.assertAlmostEqual(one["end"], T0 + 10 + d, places=2)
        self.assertEqual((two["wav"], two["pauses"], two["cut"]), ("02-two-1.wav", [], round(2 - d, 3)))
        self.assertAlmostEqual(two["end"], two["start"] + 2 - d, places=2)

    def test_a_reply_cut_by_a_cancel_and_one_never_spoken(self):
        from assistant_server.dashboard import voices

        f = self.folder
        f.log(
            device(T0 + 1, "wakeword", session="cut"),
            {"at": T0 + 5.5, "event": "assistant.cancelled", "session": "cut", "reason": "new_wake"},
            device(T0 + 6, "wakeword", session="silent"),
        )
        for turn, rows in (
            ("cut", [(2800, "tts.request"), (3000, "tts.first_audio"), (4500, "cancelled")]),
            ("silent", [(2800, "tts.request"), (3100, "cancelled")]),
        ):
            f.record(
                turn,
                [
                    stage(2700, "reply", label="A reply."),
                    {"stage": "timeline", "events": [{"ms": ms, "event": e} for ms, e in rows]},
                ],
            )
            record = f.config.recordings / turn / "session.json"
            at = T0 + (1 if turn == "cut" else 6)
            record.write_text(json.dumps({**json.loads(record.read_text()), "created_at": at}))
        (only,) = voices.replies(f.sources, T0, T0 + 30)["replies"]
        self.assertEqual((only["session"], only["cut"], only["why"]), ("cut", 1.5, "stopped: new_wake"))

    def test_a_reply_said_again_is_placed_with_its_pauses_and_cut(self):
        import numpy as np

        from assistant_server.dashboard import voices

        audio = np.arange(5 * 16000, dtype=np.float64)
        reply = {"start": 100.0, "pauses": [{"at": 1.0, "for": 2.0}], "cut": 3.0}
        placed = voices.resynthesised(reply, audio)
        self.assertEqual([(t, len(a), a[0]) for t, a in placed], [(100.0, 16000, 0), (103.0, 32000, 16000)])
        self.assertEqual(
            len(voices.resynthesised({"start": 0, "pauses": [], "cut": None}, audio)[0][1]), 80000
        )

    def test_the_list_command_and_a_replay_with_replies_said_again(self):
        import numpy as np
        import soundfile as sf

        from assistant_server.dashboard import replay, voices

        self.two_replies()
        said = self.root / "said"
        with mock.patch("sys.stdout"):
            voices.main(
                [str(T0), str(T0 + 60), str(said / "replies.json"), "--data", str(self.root / "data")]
            )
        listed = json.loads((said / "replies.json").read_text())
        sf.write(str(said / listed["replies"][0]["wav"]), tone(3, rate=24000), 24000)  # any rate
        placed, gain, again = replay.soundtrack(self.folder.sources, T0, T0 + 30, self.root / "s.wav", said)
        self.assertEqual((again, [p[3] for p in placed]), (1, ["resynthesised", None]))
        audio, _ = sf.read(str(self.root / "s.wav"))
        at = int((4 + voices.DEVICE_DELAY) * 16000)
        self.assertGreater(float(np.abs(audio[at + 1000 : at + 2000]).max()), 0.05)
        self.assertEqual(float(np.abs(audio[: at - 100]).max()), 0.0)

    def test_aliases(self):
        from assistant_server.dashboard import replay

        parser = mock.Mock(error=mock.Mock(side_effect=SystemExit))
        self.assertEqual(replay.parse_aliases(parser, ["Ada = Mia", "Bo=Max"]), {"Ada": "Mia", "Bo": "Max"})
        with self.assertRaises(SystemExit):
            replay.parse_aliases(parser, ["Ada"])


class CommandLineTests(unittest.TestCase):
    def test_reads_the_configured_data_folder(self):
        with (
            tempfile.TemporaryDirectory() as root,
            mock.patch.dict("os.environ", {"ASSISTANT_SERVER_DATA": root}),
        ):
            self.assertEqual(server.Sources.from_config().events, Path(root) / "events.jsonl")
            made = {}

            class Stub:
                def serve_forever(self):
                    raise KeyboardInterrupt

            def fake(host, port, sources, settings, live):
                made.update(host=host, port=port, sources=sources, settings=settings, live=live)
                return Stub()

            with (
                mock.patch("assistant_server.dashboard.__main__.make_server", fake),
                mock.patch("sys.stdout"),
            ):
                self.assertEqual(
                    main(["--port", "8781", "--data", root + "/other", "--wake-word", "Jarvis"]), 0
                )
            self.assertEqual((made["host"], made["port"], made["live"]), ("127.0.0.1", 8781, True))
            self.assertEqual(made["sources"].turns, Path(root) / "other/recordings")
            self.assertEqual(made["settings"], {"wake_word": "Jarvis"})
            with (
                mock.patch("assistant_server.dashboard.__main__.make_server", fake),
                mock.patch("sys.stdout"),
            ):
                main(["--alias", "Ada=Mia"])
            self.assertEqual(made["settings"], {"aliases": {"Ada": "Mia"}}, "the page replaces the names")


if __name__ == "__main__":
    unittest.main()
