"""The assistant's voice in a video replay: its replies placed when the device played them.

A turn recorded with its reply (`reply_audio` in its record, see README.md) has the reply's
audio exactly as sent. Older turns have only its words: this module lists those replies with
everything needed to say them again, and places WAV files synthesised from that list.

    python -m assistant_server.dashboard.voices FROM TO FOLDER/replies.json

writes the list (format in README.md, "Replies said again"). Put one WAV per listed reply
next to it, named as its `wav` says, then render with
`python -m assistant_server.dashboard.replay FROM TO out.mp4 --voices FOLDER`.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from ..config import Config, current
from .server import Sources, events_between, when

RATE = 16000
FRAME = 320
# A smart speaker plays a frame about this long after it was sent: its last frame ends
# 0.37 to 0.42 s after it was sent (median 0.39 s over 151 replies, its playback.complete).
DEVICE_DELAY = 0.35
FORMAT = 1
CANCELS = ("assistant.cancelled", "session.cancel")


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read_pcm(path):
    """A WAV file as float samples in [-1, 1] at RATE, mono."""
    import numpy as np
    import soundfile as sf

    from ..resample import Resampler

    audio, rate = sf.read(str(path), dtype="int16", always_2d=True)
    audio = audio.mean(axis=1).astype(np.int16)
    if rate != RATE:
        audio = Resampler(rate, RATE).process(audio)
    return audio.astype(np.float64) / 32768


def recorded(folder, info):
    """[(when it played, samples)] of a turn's reply as recorded (`reply_audio`): each frame
    at its sending time plus DEVICE_DELAY. A frame still in the device when the reply was
    held plays once it is released; one still there when the reply was cut (or held and
    never released) never plays."""
    out = []
    created = info["created_at"]
    for piece in info.get("reply_audio") or []:
        path = Path(folder) / piece["file"]
        if not path.exists():
            continue
        audio = read_pcm(path)
        holds, cut, held = [], None, None
        for at_ms, event in piece.get("marks") or []:
            at = created + at_ms / 1000
            if event == "held":
                held = at
            elif event == "released" and held is not None:
                holds.append((held, at))
                held = None
            elif event == "cut":
                cut = at
        if held is not None:
            holds.append((held, None))
        for at_ms, first, count in piece.get("segments") or []:
            for k in range(0, count, FRAME):
                sent = created + at_ms / 1000 + k / RATE
                plays = sent + DEVICE_DELAY
                for start, end in holds:
                    if sent < start < plays:
                        plays = None if end is None else plays + end - start
                        break
                if plays is None or (cut is not None and plays > cut):
                    continue
                out.append((plays, audio[first + k : first + min(k + FRAME, count)]))
    return out


def resynthesised(reply, audio):
    """[(when it played, samples)] of a reply said again: from its start, with its pauses,
    and cut where the original was cut (offsets in seconds of its audio)."""
    out, t, offset = [], reply["start"], 0
    cut = len(audio) if reply.get("cut") is None else min(len(audio), int(reply["cut"] * RATE))
    for pause in reply.get("pauses") or []:
        at = min(cut, max(offset, int(pause["at"] * RATE)))
        out.append((t, audio[offset:at]))
        t += (at - offset) / RATE + pause["for"]
        offset = at
    out.append((t, audio[offset:cut]))
    return [(when_, a) for when_, a in out if len(a)]


def timeline_of(info):
    """The turn's timeline rows ({"ms", "event", ...}), or []."""
    for e in info.get("pipeline_events") or []:
        if e.get("stage") == "timeline":
            return e.get("events") or []
    return []


def voice_before(events, t):
    """The voice named by the last `tts.*` log event with a `voice` field up to t, or None."""
    voice = None
    for e in events:
        if e.get("at", 0) > t:
            break
        if str(e.get("event", "")).startswith("tts.") and e.get("voice"):
            voice = e["voice"]
    return voice


def raw_events(path, start, end):
    """The log's events between start and end, unreduced (the voice's name is in them)."""
    out = []
    if not Path(path).exists():
        return out
    with open(path, "rb") as f:
        for line in f:
            if b'"tts.' not in line:
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if start <= (e.get("at") or 0) <= end:
                out.append(e)
    return out


def replies(sources, start, end):
    """Each reply of the turns that began between start and end, with what is needed to say
    it again: its words (as given to the voice), the voice and style, when it played, its
    pauses and where it was cut."""
    device = events_between(sources.events, start - 30, end + 120)
    wakes = {x["session"]: x["t"] for x in device if x["kind"] == "wakeword" and x.get("session")}
    tts = raw_events(sources.events, start - 600, end + 120)
    out = []
    for session, t_wake in sorted(wakes.items(), key=lambda kv: kv[1]):
        if not start - 30 <= t_wake <= end or "/" in session or ".." in session:
            continue
        path = sources.turns / session / "session.json"
        if not path.is_file():
            continue
        info = json.loads(path.read_text())
        created = info.get("created_at") or t_wake
        texts = [e.get("label") or "" for e in info.get("pipeline_events") or [] if e.get("stage") == "reply"]
        rows = timeline_of(info)
        requests = [r for r in rows if r.get("event") == "tts.request"]  # one per reply text
        mine = [x for x in device if x.get("session") == session]
        whole = any(x["kind"] == "playback.complete" for x in mine)
        for n, text in enumerate(texts[: len(requests)]):
            after = requests[n]["ms"]
            until = requests[n + 1]["ms"] if n + 1 < len(requests) else float("inf")
            first = next(
                (r["ms"] for r in rows if r.get("event") == "tts.first_audio" and after <= r["ms"] < until),
                None,
            )
            if first is None:
                continue  # never spoken
            # Its last frame was sent at the end of its speech, or when the turn was cancelled.
            ending = [
                r["ms"] for r in rows if r.get("event") in ("speech.end", "cancelled") and r["ms"] >= first
            ]
            if not ending:
                continue
            sent = created + first / 1000
            plays = sent + DEVICE_DELAY
            pauses, cut, why, paused = [], None, "played whole", None
            last = n == len(requests) - 1
            for r in rows if last else ():
                event = r.get("event")
                if event == "barge.paused":  # spoken_ms: since its first frame was sent
                    paused = round(max(0.0, (r.get("spoken_ms") or 0) / 1000 - DEVICE_DELAY), 3)
                elif event == "barge.resumed" and paused is not None:
                    pauses.append({"at": paused, "for": round((r.get("paused_ms") or 0) / 1000, 3)})
                    paused = None
                elif event == "barge.stopped" and paused is not None:
                    cut, why, paused = paused, "stopped by speech over it (a new request)", None
            held = sum(p["for"] for p in pauses)
            stopped = created + ending[0] / 1000 + DEVICE_DELAY  # its last frame sent, playing
            if cut is None and last and not whole:
                reasons = [x.get("reason") for x in mine if x["kind"] in CANCELS and x.get("reason")]
                cut = round(max(0.0, stopped - plays - held), 3)
                why = "stopped: " + (reasons[0] if reasons else "no end of playback")
            ended = stopped if cut is None else plays + held + cut
            if ended < start or plays > end:
                continue  # not heard in this stretch
            style = requests[n].get("voice")
            entry = {
                "session": session,
                "piece": n + 1,
                "text": text,
                "text_complete": len(text) < 800,
                "streamed": "whole",
                "voice": voice_before(tts, stopped + 5),
                "style": style,
                "start": round(plays, 3),
                "start_iso": iso(plays),
                "end": round(ended, 3),
                "end_iso": iso(ended),
                "pauses": pauses,
                "cut": cut,
                "why": why,
            }
            if info.get("reply_audio"):
                entry["recorded"] = True
            else:
                entry["wav"] = f"{len(out) + 1:02d}-{session[:8]}-{n + 1}.wav"
            out.append(entry)
    return {
        "format": FORMAT,
        "from": iso(start),
        "to": iso(end),
        "device_delay": DEVICE_DELAY,
        "replies": out,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m assistant_server.dashboard.voices",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("start", help="epoch seconds or ISO UTC time")
    parser.add_argument("end", help="epoch seconds or ISO UTC time")
    parser.add_argument("out", type=Path, help="the list to write (replies.json, in the folder of the WAVs)")
    parser.add_argument(
        "--data", type=Path, help="the data folder (default: ASSISTANT_SERVER_DATA, else ./build)"
    )
    args = parser.parse_args(argv)
    sources = Sources.from_config(Config(args.data) if args.data else current())
    listed = replies(sources, when(args.start), when(args.end))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(listed, indent=1, ensure_ascii=False) + "\n")
    wanted = [r["wav"] for r in listed["replies"] if "wav" in r]
    print(json.dumps({"out": str(args.out), "replies": len(listed["replies"]), "to_synthesise": len(wanted)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
