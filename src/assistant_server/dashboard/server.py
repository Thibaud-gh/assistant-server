"""The dashboard's data: what the pipeline already writes, read back for the page.

Read-only. Two inputs, both in the data folder (assistant_server.config):

- the event log (`Config.event_log`): one JSON object per line with an absolute time
  `at` and a name `event`, in time order. The page uses the device events (wake word,
  end of speech, playback, actions; wrapped as `{"event": "device.event", "name": ...,
  "data": {"session": ...}}`), the judges' verdicts, barge-in pauses and cancellations.
  The observation event names of the public interface (`turn.started`, `reply.ended`,
  `turn.cancelled`, ...) are read as their counterparts (ALIASES).
- the turn records (`Config.recordings/<turn>/session.json`): each turn's stage
  updates (`pipeline_events`), what the recognisers heard (`hypothesis_history`) and how
  the turn started (`device_source`). The pipeline rewrites the record on every update.

Skill builder states come from the skill store (`Config.custom_skills/<profile>/session.json`).
README.md in this folder describes both formats and how they map to the observation events.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import socket
import threading
import time

from ..config import Config, current

# Device events the page draws (the name inside a device.event).
DEVICE = {
    "wakeword",
    "speech.end",
    "endpoint.speech.end",
    "playback.complete",
    "skill.result",
    "session.cancel",
    "skill.close",
    "interaction.listening",
    "device.local_command",
    "playback.paused",
    "playback.resumed",
    "playback.stopped",
}
DEVICE_FIELDS = (
    "action",
    "status",
    "reason",
    "quiet_ms",
    "next_session",
    "dropped_session",
    "paused",
    "paused_ms",
)
JUDGE_FIELDS = ("verdict", "took_ms", "ended", "round", "stale", "error", "first", "now")
BARGE = ("barge.paused", "barge.verdict", "barge.resumed", "barge.stopped")
BARGE_FIELDS = (
    "spoken_ms",
    "next_session",
    "dropped_session",
    "verdict",
    "said",
    "took_ms",
    "why",
    "error",
    "ended",
    "heard",
    "paused_ms",
    "late",
)
# Observation events of the public interface (notes: "Observation events") read as the
# log's own names. Their turn is `turn_id`; a trigger becomes the turn's start kind.
ALIASES = {
    "turn.started": "wakeword",
    "reply.ended": "playback.complete",
    "listening": "interaction.listening",
    "turn.cancelled": "assistant.cancelled",
    "turn.ended": "assistant.timeline",
}
# Stage names in turn records written before a rename, read as today's names.
OLD_STAGES = {"gpt": "planner"}
TRIGGERS = {"wake_word": "wakeword", "button": "wakeword", "follow_up": "followup", "barge_in": "bargein"}
KEEP_TURNS = 6  # live: the latest turns kept in view
LIVE_WINDOW = 900  # live: seconds of device events kept
TAIL_BYTES = 3_000_000  # live: how much of an existing log is read at start


@dataclass(frozen=True)
class Sources:
    """Where the dashboard reads."""

    events: Path
    turns: Path
    skills: Path

    @classmethod
    def from_config(cls, config: Config = None):
        config = config or current()
        return cls(config.event_log, config.recordings, config.custom_skills)


def slim(e):
    """One log event, reduced to what the page needs, or None."""
    t, ev = e.get("at"), e.get("event")
    if t is None:
        return None
    if ev in ALIASES or ev == "endpoint.proposed":
        return observed(e)
    if ev == "device.event":
        name = e.get("name")
        d = e.get("data") if isinstance(e.get("data"), dict) else {}
        if name == "skills.state":
            m = d.get("music") or {}
            return {
                "t": t,
                "kind": "music",
                "playing": bool(m.get("playing")),
                "title": m.get("title"),
                "artist": m.get("artist"),
            }
        if name not in DEVICE:
            return None
        out = {"t": t, "kind": name, "session": d.get("session")}
        out.update({key: d[key] for key in DEVICE_FIELDS if key in d})
        return out
    if ev == "judge.verdict":  # the resume judge: continue (newest plan) or ignore (first plan)
        return {"t": t, "kind": ev, "session": turn_of(e), **{k: e.get(k) for k in JUDGE_FIELDS}}
    if ev in BARGE:  # the reply's voice held over speech, and the barge judge
        return {"t": t, "kind": ev, "session": turn_of(e), **{k: e[k] for k in BARGE_FIELDS if k in e}}
    if ev in ("assistant.cancelled", "assistant.timeline"):
        out = {"t": t, "kind": ev, "session": turn_of(e)}
        if ev == "assistant.cancelled":
            out["reason"] = e.get("reason")
        return out
    return None


def turn_of(e):
    """The turn an event belongs to: `session` in the log, `turn_id` in observation events."""
    return e.get("turn_id") or e.get("session")


def observed(e):
    """An observation event of the public interface, as the log's own event."""
    t, ev = e["at"], e["event"]
    if ev == "endpoint.proposed":  # only the device's own proposal is a device event
        if e.get("source") != "device":
            return None
        return {"t": t, "kind": "endpoint.speech.end", "session": turn_of(e)}
    kind = ALIASES[ev]
    out = {"t": t, "kind": kind, "session": turn_of(e)}
    if ev == "turn.started" and e.get("trigger"):
        out["source"] = TRIGGERS.get(e["trigger"], e["trigger"])
    if ev == "turn.cancelled":
        out["reason"] = e.get("reason")
    return out


def turn(path, t_wake=None):
    """One turn record, as the page reads it."""
    d = json.loads(Path(path).read_text())
    events = [
        {**e, "stage": OLD_STAGES[e["stage"]]} if e.get("stage") in OLD_STAGES else e
        for e in d.get("pipeline_events", [])
        if e.get("stage") not in ("context", "timeline")
    ]
    hyps = [
        {
            "ms": h.get("received_after_wake_ms"),
            "model": h.get("model"),
            "text": h.get("text"),
            "final": h.get("final"),
        }
        for h in d.get("hypothesis_history") or []
    ]
    # how it started: wakeword, followup (the window after a reply, or more speech), bargein
    return {
        "session": d.get("session") or Path(path).parent.name,
        "t": t_wake or d.get("created_at"),
        "events": events,
        "hyps": hyps,
        "source": d.get("device_source"),
    }


def dedupe_music(device):
    out, last = [], None
    for x in device:
        if x["kind"] == "music":
            key = (x["playing"], x["title"])
            if key == last:
                continue
            last = key
        out.append(x)
    return out


def wakes_of(device):
    """{turn: wake time} from the wake word events."""
    return {x["session"]: x["t"] for x in device if x["kind"] == "wakeword" and x.get("session")}


def load_turn(sources, session, t_wake, source=None):
    path = sources.turns / session / "session.json"
    if "/" in session or ".." in session or not path.is_file():
        return None
    record = turn(path, t_wake)
    if source and not record["source"]:
        record["source"] = source
    return record


class Live:
    """Follows the pipeline: polls the event log, the latest turns' records and the skill
    store, and keeps a snapshot for the page (`/stream`)."""

    def __init__(self, sources, start=True, clock=time.time):
        self.sources, self.clock = sources, clock
        self.lock = threading.Condition()
        self.version = 0
        self.device = []
        self.wakes = {}  # turn -> wake time
        self.started = {}  # turn -> how it started, from turn.started
        self.turns = {}  # turn -> (mtime, turn)
        events = sources.events
        self.offset = max(0, events.stat().st_size - TAIL_BYTES) if events.exists() else 0
        self.skip_partial = self.offset > 0
        self.snapshot = {"mode": "live", "turns": [], "device": [], "skills": []}
        self.skills, self.skill_mtimes = [], {}
        if start:
            threading.Thread(target=self.run, daemon=True).start()

    def read_skills(self):
        changed = False
        for path in sorted(self.sources.skills.glob("*/session.json")):
            try:
                mtime = path.stat().st_mtime
                if self.skill_mtimes.get(path) == mtime:
                    continue
                first = path not in self.skill_mtimes
                self.skill_mtimes[path] = mtime
                sess = json.loads(path.read_text()).get("session") or {}
            except (OSError, ValueError):
                continue
            draft = sess.get("draft") or {}
            name = sess.get("name") or draft.get("name")
            desc = draft.get("description")
            if name and not desc:
                desc = saved_description(path.parent, name)
            status = {"building": "building", "open": "open"}.get(sess.get("status"), "closed")
            if first and status == "closed":
                continue
            self.skills = (self.skills + [{"t": mtime, "status": status, "name": name, "description": desc}])[
                -50:
            ]
            changed = True
        return changed

    def read_events(self):
        path = self.sources.events
        if not path.exists():
            return False
        size = path.stat().st_size
        if size < self.offset:  # rotated
            self.offset, self.skip_partial = 0, False
        if size == self.offset:
            return False
        with open(path, "rb") as f:
            f.seek(self.offset)
            data = f.read(size - self.offset)
        end = data.rfind(b"\n") + 1
        self.offset += end
        lines = data[:end].splitlines()
        if self.skip_partial and lines:  # started in the middle of a line
            lines, self.skip_partial = lines[1:], False
        changed = False
        for line in lines:
            try:
                x = slim(json.loads(line))
            except (ValueError, AttributeError):
                continue
            if x is None:
                continue
            if x["kind"] == "wakeword" and x.get("session"):
                self.wakes[x["session"]] = x["t"]
                if x.get("source"):
                    self.started[x["session"]] = x["source"]
            self.device.append(x)
            changed = True
        cutoff = self.clock() - LIVE_WINDOW
        self.device = dedupe_music([x for x in self.device if x["t"] > cutoff])[-600:]
        self.wakes = dict(sorted(self.wakes.items(), key=lambda kv: kv[1])[-KEEP_TURNS:])
        return changed

    def read_turns(self):
        changed = False
        for session, t_wake in self.wakes.items():
            path = self.sources.turns / session / "session.json"
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if self.turns.get(session, (None,))[0] != mtime:
                try:
                    self.turns[session] = (
                        mtime,
                        load_turn(self.sources, session, t_wake, self.started.get(session)),
                    )
                    changed = True
                except (OSError, ValueError):
                    pass  # being rewritten; next poll
        for session in list(self.turns):
            if session not in self.wakes:
                del self.turns[session]
        return changed

    def poll(self):
        """Read what changed; True when the snapshot is new."""
        changed = self.read_events()
        changed = self.read_turns() or changed
        changed = self.read_skills() or changed
        if changed:
            with self.lock:
                self.version += 1
                turns = sorted((t for _, t in self.turns.values() if t), key=lambda t: t["t"])
                self.snapshot = {"mode": "live", "turns": turns, "device": self.device, "skills": self.skills}
                self.lock.notify_all()
        return changed

    def run(self):
        while True:
            self.poll()
            time.sleep(0.08)


def saved_description(store, name):
    for f in (store / "skills").glob("*.json"):
        try:
            skill = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if (skill.get("name") or "").lower() == name.lower():
            return skill.get("description")
    return None


def events_between(path, start, end):
    """The slimmed events with start <= at <= end, found by bisecting the (time-ordered) log."""
    if not Path(path).exists():
        return []
    with open(path, "rb") as f:
        f.seek(0, 2)
        lo, hi = 0, f.tell()
        while hi - lo > 65536:
            mid = (lo + hi) // 2
            f.seek(mid)
            f.readline()
            line = f.readline()
            try:
                at = json.loads(line).get("at", 0)
            except ValueError:
                at = 0
            if at < start:
                lo = mid
            else:
                hi = mid
        f.seek(lo)
        if lo:
            f.readline()
        out = []
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            at = e.get("at") or 0
            if at > end:
                break
            if at >= start:
                x = slim(e)
                if x:
                    out.append(x)
        return out


def history(sources, start, end):
    """Any stretch of the log replayed: /history/FROM/TO (epoch seconds or ISO times, UTC),
    for looking back at a turn after the fact."""
    device = events_between(sources.events, start - 30, end + 60)
    started = {x["session"]: x.get("source") for x in device if x["kind"] == "wakeword" and x.get("session")}
    wakes = {s: t for s, t in wakes_of(device).items() if start - 30 <= t <= end}
    turns = [t for t in (load_turn(sources, s, w, started.get(s)) for s, w in wakes.items()) if t]
    turns.sort(key=lambda t: t["t"])
    return {
        "mode": "replay",
        "take": "history",
        "t0": start,
        "end": end,
        "turns": turns,
        "device": dedupe_music(device),
        "skills": skills_from_turns(turns, device),
    }


SKILL_STATUS = {
    "draft": "building",
    "open": "open",
    "gallery": "open",
    "update": "open",
    "save": "saved",
    "close": "closed",
    "delete": "closed",
}


def skills_from_turns(turns, device):
    """[{t, status, name}] for a stretch of the log: each turn's completed skill or picture
    action (draft, open, save, close...) and the device's own closes. Names are not in the
    stage updates, so they stay None."""
    out = []
    blank = {"name": None, "description": None}
    for record in turns:
        for e in record["events"]:
            label = e.get("label") or ""
            if e.get("stage") != "device" or e.get("state") != "complete":
                continue
            if not label.startswith(("skill.", "picture.")):
                continue
            kind = label.split(" ")[0].split(".", 1)[1]
            status = SKILL_STATUS.get(kind)
            if not status:
                continue
            out.append({"t": record["t"] + (e.get("elapsed_ms") or 0) / 1000, "status": status, **blank})
            if kind == "save":  # the saved skill's screen closes once the summary has been spoken
                done = next(
                    (
                        d["t"]
                        for d in device
                        if d["kind"] == "playback.complete" and d.get("session") == record["session"]
                    ),
                    None,
                )
                if done:
                    out.append({"t": done, "status": "closed", **blank})
    out += [{"t": d["t"], "status": "closed", **blank} for d in device if d["kind"] == "skill.close"]
    return sorted(out, key=lambda x: x["t"])


def when(text):
    """Epoch seconds, or an ISO time (UTC unless it says otherwise)."""
    try:
        return float(text)
    except ValueError:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).timestamp()


HERE = Path(__file__).resolve().parent
PAGES = {"/": "lines.html", "/index.html": "lines.html", "/lines.html": "lines.html", "/model.js": "model.js"}


def own_host(header):
    """Whether a request's Host names this computer: an IP address, localhost, or this
    computer's own name. Anything else is a web page that pointed a name of its own at
    this address (DNS rebinding) to read the transcripts, and is refused."""
    host = (header or "").strip().lower()
    if host.startswith("["):
        host = host[1 : host.find("]")] if "]" in host else ""
    elif host.count(":") == 1:
        host = host.split(":")[0]
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    name = socket.gethostname().lower()
    return host in ("localhost", name, name + ".local") or host.endswith(".localhost")


def handler(live, sources, settings=None):
    """The HTTP handler: the page, its script, /settings.js, /stream (live), /history/FROM/TO."""
    settings_js = ("window.DASH_SETTINGS = %s;\n" % json.dumps(settings or {})).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not own_host(self.headers.get("Host")):
                return self.send(403, b"not this computer's address", "text/plain")
            path = self.path.split("?")[0]
            if path in PAGES:
                name = PAGES[path]
                kind = "text/html" if name.endswith(".html") else "text/javascript"
                return self.send(200, (HERE / name).read_bytes(), kind + "; charset=utf-8")
            if path == "/settings.js":
                return self.send(200, settings_js, "text/javascript; charset=utf-8")
            if path.startswith("/history/"):
                try:
                    start, end = (when(x) for x in path[len("/history/") :].split("/"))
                except (ValueError, TypeError):
                    return self.send(
                        400, b"use /history/FROM/TO (epoch seconds or ISO UTC times)", "text/plain"
                    )
                return self.send(200, json.dumps(history(sources, start, end)).encode(), "application/json")
            if path == "/stream" and live is not None:
                return self.stream()
            return self.send(404, b"not found", "text/plain")

        def stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seen = -1
            try:
                while True:
                    with live.lock:
                        if live.version == seen:
                            live.lock.wait(2.0)
                        snap, seen = live.snapshot, live.version
                    payload = json.dumps({**snap, "now": time.time()})
                    self.wfile.write(f"data: {payload}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    return Handler


def make_server(host, port, sources, settings=None, live=True):
    """A threading HTTP server for the dashboard (live=False: history replays only)."""
    follower = Live(sources) if live else None
    server = ThreadingHTTPServer((host, port), handler(follower, sources, settings))
    server.daemon_threads = True
    return server
