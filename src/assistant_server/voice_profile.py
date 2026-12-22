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

# Vectors of one speaker model never compare with another's. Every stored profile names the
# model it was made with (model_tag), and one made with another model counts as no profile.
# The pinned model is STOCK_MODEL; a replacement (config.speaker_model) is STOCK_MODEL, "+"
# and the first 12 hex digits of its SHA-256, unless it is the pinned file itself.
STOCK_MODEL = "wespeaker-resnet34"
# The bars below, and the voice bars of endpoint.rules.ResumeRules and endpoint.speech, were
# fitted on the pinned model. A replacement may bring its own in a JSON file beside it, with
# the same name and .json ({"identify_floor": 0.47, ...}): any of BARS, each a number; a bar
# the file does not give keeps the package's value.
BARS = (
    "score_slope",
    "pair_slope",
    "identify_floor",
    "identify_margin",
    "window_floor",
    "window_margin",
    "carry_floor",
    "speaker",
    "speaker_precommit",
    "relative_floor",
    "relative_lead",
    "first_words_floor",
    "assistant_voice",
    "assistant_heard",
)
_replacements = {}  # path -> (tag, bars), read once per process


def _replacement(file):
    """(tag, bars) of a replacement speaker model file. A missing file raises."""
    key = str(file)
    if key not in _replacements:
        from .models import MODELS, digest

        found = digest(file)
        tag = STOCK_MODEL if found == MODELS["speaker"].files[0].sha256 else STOCK_MODEL + "+" + found[:12]
        bars = {}
        beside = Path(file).with_suffix(".json")
        if beside.exists():
            bars = json.loads(beside.read_text())
            if not isinstance(bars, dict) or set(bars) - set(BARS):
                raise ValueError("%s: give only voice bars, from %s" % (beside, ", ".join(BARS)))
            if not all(type(v) in (int, float) and math.isfinite(v) for v in bars.values()):
                raise ValueError("%s: every bar is a number" % beside)
        _replacements[key] = (tag, bars)
    return _replacements[key]


def model_tag():
    """The tag of the speaker model in use, which profiles made with it carry."""
    from .config import speaker_model

    file = speaker_model()
    return STOCK_MODEL if file is None else _replacement(file)[0]


def bar(name, value):
    """The voice bar `name` (one of BARS) for the speaker model in use: `value`, the package's,
    unless a replacement model's bars file gives another."""
    from .config import speaker_model

    if name not in BARS:
        raise KeyError(name)
    file = speaker_model()
    return value if file is None else _replacement(file)[1].get(name, value)


# Speaker scores depend on how much speech they were made from: the same voice scores
# lower on half a second than on three, and so does a stranger. So every decision
# compares an adjusted score with its threshold: the raw cosine minus
# slope * ln(seconds / SCORE_REFERENCE_S), the seconds (of audio given to the speaker
# model) clipped to [SCORE_SHORTEST_S, SCORE_LONGEST_S]. At SCORE_REFERENCE_S nothing
# changes; shorter speech gains, longer speech loses. Fitted on public read speech so
# that strangers pass a threshold equally often at every length.
SCORE_SLOPE = 0.0699  # speech against a profile
PAIR_SLOPE = 0.0494  # speech against speech: the shorter side decides
SCORE_REFERENCE_S = 1.5
SCORE_SHORTEST_S = 0.4  # nothing shorter was measured
SCORE_LONGEST_S = 3.0  # past it scores rise less
# A speaker is named from the first seconds of speech only: past SCORE_LONGEST_S the
# correction stops, so longer speech would name strangers more often.
NAMING_SAMPLES = int(SCORE_LONGEST_S * RATE)


def _log_length(voiced_samples):
    seconds = min(max(voiced_samples / RATE, SCORE_SHORTEST_S), SCORE_LONGEST_S)
    return math.log(seconds / SCORE_REFERENCE_S)


def adjusted(score, voiced_samples):
    """A speech-against-profile score (a profile is many requests' mean), made comparable
    across lengths of speech. None stays None."""
    return None if score is None else score - bar("score_slope", SCORE_SLOPE) * _log_length(voiced_samples)


def adjusted_pair(score, samples_a, samples_b):
    """A speech-against-speech score (both sides short), made comparable across lengths:
    how far strangers reach depends on the shorter side. None stays None."""
    if score is None:
        return None
    return score - bar("pair_slope", PAIR_SLOPE) * _log_length(min(samples_a, samples_b))


# Named voices: up to three people of the household, each a
# profile built from requests a human or the nightly review assigned to them.
# A request is given a name only when it is long enough and its adjusted score
# against the closest profile reaches the floor, with a margin over the next
# profile (the margin is the same on raw and adjusted scores); otherwise the speaker
# is unknown and everything behaves as with one household voice.
PEOPLE_LIMIT = 3
# Replaces 0.45 on raw scores. Not a conversion of it: the floor at which public read
# speech named 0.5 % of strangers, households of three, pooled over 0.8 to 3 s (the same
# as raw 0.3879 at 0.8 s, 0.4318 at 1.5 s, 0.4803 at 3 s); 0.015 higher since the model
# is given whole speech, pauses kept: public read speech scored strangers that much
# higher at the same voiced length (0.75 % of them named at 0.4318, 0.50 % at 0.4468).
IDENTIFY_FLOOR = 0.4468
IDENTIFY_MARGIN = 0.10
# The shortest speech a request is named from as it is heard (identify's `shortest`).
# Down to half a second the same floor and margin hold: on public read speech the
# first 0.5 s named strangers 0.67 % of the time and a member as another member
# 0.14 %, as 0.8 s did (0.65 % and 0.10 %). What feeds a profile still needs
# MINIMUM_TURN.
NAMING_TURN = int(0.5 * RATE)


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


# What the speaker model is given. Which chunks count as speech, and how many, is chosen
# on voiced samples (the first 3 s of a request's speech, the last 2 s of a candidate's,
# each second for cross-talk ...), and every decision of when a check may run counts voiced
# samples too. The audio scored is the recording from the start of the first chosen chunk
# to the end of the last one, pauses inside included (speech_span): a voice was told apart
# better from its speech with the pauses between its words kept than from the same speech
# with its pauses cut out. A gap longer than LONGEST_GAP samples (None: no limit) is not
# kept: with GAP_PARTS "join" the parts on either side are joined, each whole; with "most"
# only the part with the most speech is kept. One second, joined (12 Dec 2026): as good as
# no limit on the household's recordings (resume, speaker and naming checks), keeping the
# part with the most speech was worse, and a request that waited in silence is not given
# to the model as up to a minute of room noise.
LONGEST_GAP = RATE
GAP_PARTS = "join"
# The audio given is at most SPAN_LIMIT times the speech chosen: past it, the longest
# pauses are left out first (the earliest of equal ones), the parts on either side joined
# as for LONGEST_GAP. The model's time grows with the audio it is given, and a few voiced
# chunks scattered through music or noise would otherwise make a 2 s check half a minute
# of audio; real speech is far below the limit (99th percentile 1.76 on replayed resume
# candidates).
SPAN_LIMIT = 2


def speech_span(audio, chunks, joined=False, longest_gap=None, gap_parts=None):
    """The audio the speaker model is given for chosen chunks of a recording.

    `audio`: the recording (1-D int16). `chunks`: [(start, stop, stretch)], the sample
    positions in `audio` of the chosen chunks, in time order (a chunk may be cut short
    where the choice ended inside it). The chunks of one stretch are kept whole: the audio
    from the first one's start to the last one's stop, pauses included, nothing before or
    after. Consecutive chunks of different stretches (speech that is not contiguous by
    nature, such as a request and its continuation after an accepted pause) are kept each
    whole and joined, without the audio between them. `joined`: the chunks alone, joined
    (the cut used before 12 Dec 2026, for comparisons). `longest_gap`, `gap_parts`: see
    LONGEST_GAP (None: the module's values)."""
    audio = np.asarray(audio)
    if not len(chunks):
        return np.empty(0, dtype=audio.dtype)
    if joined:
        return np.concatenate([audio[start:stop] for start, stop, _ in chunks])
    longest_gap = LONGEST_GAP if longest_gap is None else longest_gap
    gap_parts = GAP_PARTS if gap_parts is None else gap_parts
    if gap_parts not in ("join", "most"):
        raise ValueError("gap_parts is 'join' or 'most'")
    # Where a new part starts: a new stretch, a gap over longest_gap, and then the longest
    # pauses until the span is within SPAN_LIMIT times the voiced samples.
    cuts, pauses, reach = set(), [], chunks[0][1]
    for index, chunk in enumerate(chunks[1:], 1):
        gap = chunk[0] - reach
        if chunk[2] != chunks[index - 1][2] or (longest_gap is not None and gap > longest_gap):
            cuts.add(index)
        elif gap > 0:
            pauses.append((gap, index))
        reach = chunk[1] if index in cuts else max(reach, chunk[1])
    voiced = sum(stop - start for start, stop, _ in chunks)
    span = voiced + sum(gap for gap, _ in pauses)
    for gap, index in sorted(pauses, key=lambda pause: (-pause[0], pause[1])):
        if span <= SPAN_LIMIT * voiced:
            break
        cuts.add(index)
        span -= gap
    parts = []
    for index, chunk in enumerate(chunks):
        if index == 0 or index in cuts:
            parts.append([chunk])
        else:
            parts[-1].append(chunk)
    if gap_parts == "most" and len(parts) > 1:
        parts = [max(parts, key=lambda part: sum(stop - start for start, stop, _ in part))]
    return np.concatenate([audio[part[0][0] : max(stop for _, stop, _ in part)] for part in parts])


class Speech:
    """Chosen speech of one recording: the positions of its chunks in `audio` (speech_span's
    `chunks`). len() is its voiced samples; [a:b] chooses by voiced samples, as slicing the
    joined chunks did (a chunk is cut short where the choice ends inside it); span() is the
    audio for the speaker model (speech_span). `audio` is held by reference, not copied."""

    def __init__(self, audio, chunks=()):
        self.audio = audio
        self.chunks = [(int(start), int(stop), stretch) for start, stop, stretch in chunks]

    @classmethod
    def whole(cls, pcm):
        """All of `pcm` as speech, one stretch."""
        pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
        return cls(pcm, [(0, len(pcm), 0)] if len(pcm) else [])

    def __len__(self):
        return sum(stop - start for start, stop, _ in self.chunks)

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("Speech is chosen with a slice of voiced samples")
        low, high, _ = key.indices(len(self))
        chosen, at = [], 0
        for start, stop, stretch in self.chunks:
            if at >= high:
                break
            a, b = max(low - at, 0), min(high - at, stop - start)
            if a < b:
                chosen.append((start + a, start + b, stretch))
            at += stop - start
        return Speech(self.audio, chosen)

    def span(self, **options):
        """The audio for the speaker model (speech_span; joined=True: the chunks joined)."""
        return speech_span(self.audio, self.chunks, **options)

    def compact(self, tag, to_end=False, from_start=False):
        """The same speech in an audio of its own, so spans are unchanged: each stretch from
        its first chunk's start to its last chunk's stop (the last one to the end of `audio`
        with `to_end`, the first one from its start with `from_start`); stretches renamed
        (tag, n)."""
        groups = []
        for chunk in self.chunks:
            if groups and groups[-1][-1][2] == chunk[2]:
                groups[-1].append(chunk)
            else:
                groups.append([chunk])
        pieces, chunks, offset = [], [], 0
        for number, group in enumerate(groups):
            low = 0 if from_start and number == 0 else group[0][0]
            high = len(self.audio) if to_end and number == len(groups) - 1 else max(b for _, b, _ in group)
            pieces.append(np.asarray(self.audio[low:high]).copy())
            chunks += [(offset + a - low, offset + b - low, (tag, number)) for a, b, _ in group]
            offset += high - low
        return Speech(np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int16), chunks)

    def then(self, other, contiguous=False):
        """This speech, then `other`'s (from another recording), in an audio of their own.
        `contiguous`: `other`'s recording starts where this one's ends (a wake word's clip,
        then the capture it opened), so the audio from this speech's last chunk to `other`'s
        first one is kept, as a pause; otherwise they are separate stretches."""
        first = self.compact("a", to_end=contiguous)
        second = other.compact("b", from_start=contiguous)
        if contiguous and first.chunks and second.chunks:
            joint, opening = first.chunks[-1][2], second.chunks[0][2]
            second.chunks = [(a, b, joint if s == opening else s) for a, b, s in second.chunks]
        shift = len(first.audio)
        return Speech(
            np.concatenate([np.asarray(first.audio), np.asarray(second.audio)]),
            first.chunks + [(a + shift, b + shift, s) for a, b, s in second.chunks],
        )


# Rows the endpoint writes at its first end-of-speech proposal (SpeechEndpoint._endpoint).
PROPOSAL_ROWS = ("speaker_reference", "speaker_reference_unknown", "speaker_named", "speaker_windows")


def turn_speech(folder, whole=False):
    """The chosen speech (Speech of audio.wav) of one recorded turn up to its end-of-speech
    proposal (with `whole`, all of the request as committed): chunks the CPU detector
    called speech, or louder than the request's quiet (loud), cut where the detector scored
    them (chunk_ends), so they are contiguous as live. A trace with no `end` row (the device
    ended the capture, or it was cancelled) ends at its first row of PROPOSAL_ROWS when it
    has one: at the last chunk the detector had been fed when that row was written (its
    `samples` is the feed count). Otherwise it is read to the recording's end."""
    import wave

    with wave.open(str(Path(folder) / "audio.wav")) as source:
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").copy()
    rows, end, proposal = [], None, None
    for line in (Path(folder) / "turn-decisions.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["kind"] == "end" and end is None:
            end = row["endpoint_samples"]
        elif row["kind"] == "cpu_vad":
            rows.append(row)
        elif row["kind"] in PROPOSAL_ROWS and proposal is None:
            proposal = row["samples"]
    stops = chunk_ends(rows)
    if whole:
        end = json.loads((Path(folder) / "session.json").read_text()).get("recorded_samples")
    elif end is None and proposal is not None:
        end = max((stop for stop, row in zip(stops, rows) if row["samples"] <= proposal), default=0)
    chunks = [
        (stop, row)
        for stop, row in zip(stops, rows)
        if 512 <= stop <= len(pcm) and (end is None or stop <= end)
    ]
    levels = [chunk_level(pcm[stop - 512 : stop]) for stop, _ in chunks]
    return Speech(
        pcm,
        [
            (stop - 512, stop, 0)
            for (stop, row), level in zip(chunks, levels)
            if row["probability"] >= 0.6 or loud(level, levels)
        ],
    )


def voiced_before_endpoint(folder, whole=False, joined=False):
    """The audio the speaker model is given for one recorded turn: the span of its chosen
    speech (turn_speech), pauses kept. `joined`: its chunks joined, as before 12 Dec 2026
    (for comparisons and tests only)."""
    return turn_speech(folder, whole).span(joined=joined)


def build(models, folders, limit=200):
    """(unit vector, turns used) from the most recent recorded turns with enough speech."""
    vectors = []
    for folder in sorted(folders, key=lambda p: (Path(p) / "session.json").stat().st_mtime, reverse=True):
        try:
            speech = turn_speech(folder)
        except (OSError, ValueError, KeyError):
            continue
        if len(speech) >= MINIMUM_TURN:
            vectors.append(models.speaker(speech[: 2 * RATE].span())[0])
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
            {
                "model": model_tag(),
                "turns": turns,
                "created_at": time.time(),
                "vector": [float(v) for v in vector],
            }
        )
        + "\n"
    )
    temporary.chmod(0o600)
    temporary.replace(path)


def load(path, log=lambda *a, **kw: None):
    """The stored profile as a unit vector, or None (missing or invalid file, or made with
    another speaker model: no profile)."""
    tag = model_tag()
    try:
        value = json.loads(Path(path).read_text())
        if value.get("model") != tag:
            log(
                "endpoint.voice_profile_error",
                reason="other_speaker_model",
                model=value.get("model"),
                using=tag,
            )
            return None
        vector = np.asarray(value["vector"], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if vector.ndim != 1 or len(vector) < 64 or not math.isfinite(norm) or norm < 1e-6:
            raise ValueError("Invalid voice profile")
        return vector / norm
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        log("endpoint.voice_profile_error", reason="ignoring_invalid_profile")
        return None


def read_people(path):
    """(people, model tag) as the people file holds them (load_people's rows). A file that
    cannot be read raises: whoever writes it back would erase the voices in it."""
    try:
        value = json.loads(Path(path).read_text())
        if not isinstance(value.get("people"), list):
            raise ValueError("Invalid voice profiles")
        people = []
        for row in value["people"]:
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
                {
                    "id": row["id"],
                    "name": row["name"],
                    "vector": vector,
                    "turns": int(row.get("turns") or 0),
                }
            )
        return people, value.get("model")
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError("%s is not a valid people file: %s" % (path, error)) from error


def without_voices(people):
    """The same people with no voice yet."""
    return [{**person, "vector": None, "turns": 0} for person in people]


def load_people(path, log=lambda *a, **kw: None):
    """The household's people: [{"id", "name", "vector" (unit, or None: no voice yet), "turns"}].
    A file made with another speaker model keeps its people, with no voice yet. To listen
    with, not to write back (read_people)."""
    tag = model_tag()
    try:
        people, model = read_people(path)
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        log("endpoint.voice_profile_error", reason="ignoring_invalid_people")
        return []
    if model != tag:
        log("endpoint.voice_profile_error", reason="other_speaker_model", model=model, using=tag)
        people = without_voices(people)
    return people[:PEOPLE_LIMIT]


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
    temporary.write_text(json.dumps({"model": model_tag(), "updated_at": time.time(), "people": rows}) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)


def ranked(vector, people):
    """[(raw score, person)] for every person with a voice, closest first."""
    return sorted(
        (
            (float(np.dot(person["vector"], vector)), person)
            for person in people
            if person["vector"] is not None
        ),
        key=lambda row: -row[0],
    )


def identify(vector, people, voiced_samples, shortest=MINIMUM_TURN):
    """(person or None, best raw score, next best raw score) for one request's voice,
    made from `voiced_samples` of speech (unknown under `shortest`).

    None means unknown: too little speech, no profile close enough, or two
    profiles too close to call. A wrong name has visible effects (someone else's
    preferences), an unknown has none, so the rule errs towards unknown.
    """
    scored = ranked(vector, people)
    if not scored:
        return None, None, None
    best, person = scored[0]
    second = scored[1][0] if len(scored) > 1 else None
    known = (
        voiced_samples >= shortest
        and adjusted(best, voiced_samples) >= bar("identify_floor", IDENTIFY_FLOOR)
        and (second is None or best - second >= bar("identify_margin", IDENTIFY_MARGIN))
    )
    return (person if known else None), best, second


# Cross-talk (two people talking to each other in the window after a reply must
# not be answered). The speech of a request is cut into windows, each
# named like a request (adjusted score) but with a lower bar and a margin over
# the next profile, as a wrong window name makes a request into cross-talk; a
# request whose named windows change person twice or more is a conversation
# between people, not a request.
WINDOW = RATE
# Raw 0.35 converted exactly: every window is one second (0.35 - SCORE_SLOPE ln(1 / 1.5)),
# plus the same 0.015 as IDENTIFY_FLOOR for whole speech.
WINDOW_FLOOR = 0.3933
WINDOW_MARGIN = 0.10
CROSS_TALK_SWITCHES = 2


def window_names(vectors, people):
    """The person id each window's voice (WINDOW of speech each) is, or None when no
    profile is clear."""
    names = []
    for vector in vectors:
        scored = ranked(vector, people)
        if not scored:
            names.append(None)
            continue
        best, person = scored[0]
        second = scored[1][0] if len(scored) > 1 else None
        clear = adjusted(best, WINDOW) >= bar("window_floor", WINDOW_FLOOR) and (
            second is None or best - second >= bar("window_margin", WINDOW_MARGIN)
        )
        names.append(person["id"] if clear else None)
    return names


def switches(names):
    """How often the named windows change person (unnamed windows are skipped)."""
    named = [name for name in names if name is not None]
    return sum(1 for a, b in zip(named, named[1:]) if a != b)


# A request under MINIMUM_TURN of speech (at least CARRY_TURN) that identify leaves
# unnamed keeps the name of the request just before when that person is clearly its
# closest profile (adjusted score, and IDENTIFY_MARGIN over the next profile).
CARRY_TURN = int(0.4 * RATE)
# Replaces raw 0.25 (adjusted 0.3424 at 0.4 s, 0.2939 at 0.8 s): the value that lets
# strangers through as often as raw 0.25 did, pooled over 0.4 to 0.8 s of read speech;
# plus the same 0.015 as IDENTIFY_FLOOR for whole speech.
CARRY_FLOOR = 0.3414
# Cross-talk: twice a change of person, or once in a long stretch of speech.
CROSS_TALK_LONG = 6 * RATE


def carry(vector, people, recent, voiced_samples):
    """(recent person or None, best raw score, next best raw score) for a short request
    made from `voiced_samples` of speech."""
    if recent is None:
        return None, None, None
    scored = ranked(vector, people)
    if not scored:
        return None, None, None
    best, person = scored[0]
    second = scored[1][0] if len(scored) > 1 else None
    known = (
        person["id"] == recent["id"]
        and adjusted(best, voiced_samples) >= bar("carry_floor", CARRY_FLOOR)
        and (second is None or best - second >= bar("identify_margin", IDENTIFY_MARGIN))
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
