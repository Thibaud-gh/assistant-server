"""Household voice profile for the resume check: one averaged speaker embedding.

A continuation is compared with the words just spoken (often one or two, too
short to match reliably) and with this profile, and the better score counts.
It is coarse voice consistency, not identification of a person. The profile is
a local file built from the household's own recordings; it never leaves the
desktop.
"""

import json
import math
from pathlib import Path
import time

import numpy as np

RATE = 16000
MINIMUM_TURN = int(0.8 * RATE)  # voiced audio a turn needs to contribute
MODEL = "wespeaker-resnet34"
# Named voices: up to three people of the household, each a
# profile built from requests a human or the nightly review assigned to them.
# A request is given a name only when it is long enough, close
# enough to one profile and clearly closer to it than to the next; otherwise the
# speaker is unknown and everything behaves as with one household voice.
PEOPLE_LIMIT = 3
IDENTIFY_FLOOR = 0.45
IDENTIFY_MARGIN = 0.10


# Speech for telling voices apart: what the CPU speech detector calls speech, and
# also any 32 ms chunk clearly louder than the quiet of the same request. The
# detector can miss a quiet child's voice entirely (a request at -36 dBFS peaked at
# 0.04 while the transcript was perfect), and such requests then had no voice to name.
LOUD_FACTOR = 4.0
LOUD_MINIMUM = 30.0  # int16 RMS under which a chunk is never speech
QUIET_PERCENTILE = 20
LOUD_HISTORY = 10  # chunks of the request needed before loudness counts


def chunk_level(chunk):
    chunk = np.asarray(chunk, dtype=np.float32)
    return float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0


def loud(level, levels):
    """Whether a chunk at `level` is speech by loudness, given the request's chunk levels so far."""
    if len(levels) < LOUD_HISTORY:
        return False
    quiet = max(float(np.percentile(levels, QUIET_PERCENTILE)), 1.0)
    return level >= LOUD_MINIMUM and level >= LOUD_FACTOR * quiet


# A detector row is logged when audio is fed (320-sample steps, not its 512-sample
# chunks), less than one step past the end of the chunk it scored.
FEED_LAG = 320


def chunk_ends(rows):
    """Where each detector row's 512-sample chunk ends in the recording.

    Live, the speaker model gets the detector's own chunks, contiguous: audio[model_samples
    - 512 : model_samples] on the endpoint's count. A row's `samples` is the recording's
    feed count when it was logged, up to 256 samples past that chunk. The endpoint's count
    starts again when the detector restarts inside a recording (model_samples falls), and
    each such run starts at `endpoint_origin_samples` in the recording, unless that noted
    origin is left over from an earlier start: then the run's offset is the least
    `samples - model_samples` over the run, exact once a row was logged with no lag (the
    lag cycles 0, 64, ... 256). Traces without model_samples keep the feed count."""
    if not rows or any("model_samples" not in row for row in rows):
        return [row["samples"] for row in rows]
    runs = []
    for row in rows:
        if not runs or row["model_samples"] <= runs[-1][-1]["model_samples"]:
            runs.append([])
        runs[-1].append(row)
    ends = []
    for run in runs:
        offset = run[0].get("endpoint_origin_samples") or 0
        if not all(0 <= row["samples"] - offset - row["model_samples"] < FEED_LAG for row in run):
            offset = min(row["samples"] - row["model_samples"] for row in run)
        ends += [offset + row["model_samples"] for row in run]
    return ends


def voiced_before_endpoint(folder, whole=False):
    """The voiced audio of one recorded turn up to its end-of-speech proposal (with
    `whole`, all of the request as committed): chunks the CPU detector called speech,
    or louder than the request's quiet (loud), cut where the detector scored them
    (chunk_ends), so they are contiguous as live."""
    import wave

    with wave.open(str(Path(folder) / "audio.wav")) as source:
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").copy()
    rows, end = [], None
    for line in (Path(folder) / "turn-decisions.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["kind"] == "end" and end is None:
            end = row["endpoint_samples"]
        elif row["kind"] == "cpu_vad":
            rows.append(row)
    if whole:
        end = json.loads((Path(folder) / "session.json").read_text()).get("recorded_samples")
    chunks = [
        (stop, row)
        for stop, row in zip(chunk_ends(rows), rows)
        if 512 <= stop <= len(pcm) and (end is None or stop <= end)
    ]
    levels = [chunk_level(pcm[stop - 512 : stop]) for stop, _ in chunks]
    pieces = [
        pcm[stop - 512 : stop]
        for (stop, row), level in zip(chunks, levels)
        if row["probability"] >= 0.6 or loud(level, levels)
    ]
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int16)


def build(models, folders, limit=200):
    """(unit vector, turns used) from the most recent recorded turns with enough speech."""
    vectors = []
    for folder in sorted(folders, key=lambda p: (Path(p) / "session.json").stat().st_mtime, reverse=True):
        try:
            voiced = voiced_before_endpoint(folder)
        except (OSError, ValueError, KeyError):
            continue
        if len(voiced) >= MINIMUM_TURN:
            vectors.append(models.speaker(voiced[: 2 * RATE])[0])
            if len(vectors) >= limit:
                break
    if len(vectors) < 10:
        raise ValueError("Not enough recorded speech for a voice profile")
    mean = np.mean(vectors, axis=0)
    return mean / np.linalg.norm(mean), len(vectors)


def save(path, vector, turns):
    path = Path(path)
    temporary = path.with_suffix(".new")
    temporary.write_text(
        json.dumps(
            {"model": MODEL, "turns": turns, "created_at": time.time(), "vector": [float(v) for v in vector]}
        )
        + "\n"
    )
    temporary.chmod(0o600)
    temporary.replace(path)


def load(path, log=lambda *a, **kw: None):
    """The stored profile as a unit vector, or None (missing or invalid file: no profile)."""
    try:
        value = json.loads(Path(path).read_text())
        vector = np.asarray(value["vector"], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if (
            value.get("model") != MODEL
            or vector.ndim != 1
            or len(vector) < 64
            or not math.isfinite(norm)
            or norm < 1e-6
        ):
            raise ValueError("Invalid voice profile")
        return vector / norm
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        log("endpoint.voice_profile_error", reason="ignoring_invalid_profile")
        return None


def load_people(path, log=lambda *a, **kw: None):
    """The household's people: [{"id", "name", "vector" (unit, or None: no voice yet), "turns"}]."""
    try:
        value = json.loads(Path(path).read_text())
        if value.get("model") != MODEL or not isinstance(value.get("people"), list):
            raise ValueError("Invalid voice profiles")
        people = []
        for row in value["people"][:PEOPLE_LIMIT]:
            vector = row.get("vector")
            if vector is not None:
                vector = np.asarray(vector, dtype=np.float32)
                norm = float(np.linalg.norm(vector))
                if vector.ndim != 1 or len(vector) < 64 or not math.isfinite(norm) or norm < 1e-6:
                    raise ValueError("Invalid voice profile")
                vector = vector / norm
            if not isinstance(row.get("id"), str) or not isinstance(row.get("name"), str) or not row["name"]:
                raise ValueError("Invalid person")
            people.append(
                {"id": row["id"], "name": row["name"], "vector": vector, "turns": int(row.get("turns") or 0)}
            )
        return people
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        log("endpoint.voice_profile_error", reason="ignoring_invalid_people")
        return []


def save_people(path, people):
    path = Path(path)
    if len(people) > PEOPLE_LIMIT:
        raise ValueError("At most %d named voices" % PEOPLE_LIMIT)
    rows = [
        {
            "id": person["id"],
            "name": person["name"],
            "turns": int(person.get("turns") or 0),
            "vector": None if person.get("vector") is None else [float(v) for v in person["vector"]],
        }
        for person in people
    ]
    temporary = path.with_suffix(".new")
    temporary.write_text(json.dumps({"model": MODEL, "updated_at": time.time(), "people": rows}) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)


def identify(vector, people, voiced_samples=None):
    """(person or None, best score, next best score) for one request's voice.

    None means unknown: too little speech, no profile close enough, or two
    profiles too close to call. A wrong name has visible effects (someone else's
    preferences), an unknown has none, so the rule errs towards unknown.
    """
    scored = sorted(
        (
            (float(np.dot(person["vector"], vector)), person)
            for person in people
            if person["vector"] is not None
        ),
        key=lambda row: -row[0],
    )
    if not scored:
        return None, None, None
    best, person = scored[0]
    second = scored[1][0] if len(scored) > 1 else None
    known = (
        (voiced_samples is None or voiced_samples >= MINIMUM_TURN)
        and best >= IDENTIFY_FLOOR
        and (second is None or best - second >= IDENTIFY_MARGIN)
    )
    return (person if known else None), best, second


# Cross-talk (two people talking to each other in the window after a reply must
# not be answered). The speech of a request is cut into windows, each
# named like a request but with a lower bar (a second of speech scores lower);
# a request whose named windows change person twice or more is a conversation
# between people, not a request.
WINDOW = RATE
WINDOW_FLOOR = 0.35
WINDOW_MARGIN = 0.10
CROSS_TALK_SWITCHES = 2


def window_names(vectors, people):
    """The person id each window's voice is, or None when no profile is clear."""
    names = []
    for vector in vectors:
        scored = sorted(
            ((float(np.dot(p["vector"], vector)), p["id"]) for p in people if p["vector"] is not None),
            reverse=True,
        )
        if not scored:
            names.append(None)
            continue
        best, who = scored[0]
        second = scored[1][0] if len(scored) > 1 else None
        names.append(
            who if best >= WINDOW_FLOOR and (second is None or best - second >= WINDOW_MARGIN) else None
        )
    return names


def switches(names):
    """How often the named windows change person (unnamed windows are skipped)."""
    named = [name for name in names if name is not None]
    return sum(1 for a, b in zip(named, named[1:]) if a != b)


# A request too short to name (under MINIMUM_TURN of speech, at least CARRY_TURN)
# keeps the name of the request just before when that person is clearly its
# closest profile.
CARRY_TURN = int(0.4 * RATE)
CARRY_FLOOR = 0.25
# Cross-talk: twice a change of person, or once in a long stretch of speech.
CROSS_TALK_LONG = 6 * RATE


def carry(vector, people, recent):
    """(recent person or None, its score, the next best) for a short request."""
    if recent is None:
        return None, None, None
    scored = sorted(
        ((float(np.dot(p["vector"], vector)), p) for p in people if p["vector"] is not None),
        key=lambda row: -row[0],
    )
    if not scored:
        return None, None, None
    best, person = scored[0]
    second = scored[1][0] if len(scored) > 1 else None
    known = (
        person["id"] == recent["id"]
        and best >= CARRY_FLOOR
        and (second is None or best - second >= IDENTIFY_MARGIN)
    )
    return (person if known else None), best, second


def cross_talk(names, voiced_samples):
    """Whether one capture is people talking to each other, from its window names."""
    changes = switches(names)
    return changes >= CROSS_TALK_SWITCHES or (changes >= 1 and voiced_samples >= CROSS_TALK_LONG)


class People:
    """The people file, read again when it changes (the nightly review rewrites it)."""

    def __init__(self, path, log=lambda *a, **kw: None):
        self.path, self.log = Path(path), log
        self.stamp, self.current = None, []

    def snapshot(self):
        try:
            stamp = self.path.stat().st_mtime_ns
        except OSError:
            stamp = None
        if stamp != self.stamp:
            self.stamp = stamp
            self.current = load_people(self.path, self.log) if stamp is not None else []
        return self.current
