"""Enrol a person's voice, so the pipeline can name them when they speak.

  python -m assistant_server.enrol "Name" CLIP...      from recordings: WAV files (any rate,
                                                       mono or stereo) or the pipeline's own
                                                       recording folders
  python -m assistant_server.enrol "Name" --record 6   a short guided recording from the
                                                       microphone (needs the optional
                                                       `sounddevice` package)

Each clip should hold one person speaking, a few seconds long; at least three clips with
half a second of speech each are needed. A clip's speech is kept as the pipeline keeps it
when it names a speaker (voice_profile): the 32 ms chunks the speech detector calls speech,
or clearly louder than the clip's quiet, chosen as the pipeline chooses them, and the speaker
model is given the audio from the first chosen chunk to the last, pauses included
(voice_profile.speech_span). Recording folders use the pipeline's own decisions.

The signature is the unit mean of the clips' speaker vectors (WeSpeaker ResNet34, the
pipeline's speaker model, from the first SECONDS of each clip's speech). It is saved with
the person's name in the data folder's people file (Config.people), the file the pipeline
reads to name speakers (voice_profile.load_people, voice_profile.identify). Enrolling the
same name again replaces that person's signature and nobody else's. At most
voice_profile.PEOPLE_LIMIT people. Signatures made with another speaker model cannot be
used with this one: the file that holds them is kept beside the new one.

Needs the pipeline's CPU models (Config.turn_models, or --models) and its speech detector
(TEN VAD, endpoint.turn_models).
"""

import argparse
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np

from . import voice_profile
from .config import Config, current
from .defaults import prepare

RATE = 16000
# Speech embedded per clip for the signature. 4 s, though a request is named from at
# most its first 3 s (voice_profile.NAMING_SAMPLES): a profile is the mean of several
# clips, and one made from 4 s per clip named its person more often on read speech than
# one from 3 s, while past 3 s a request's own score would name strangers more often.
SECONDS = 4
MIN_SPEECH = RATE // 2
MIN_CLIPS = 3
CHUNK = 512  # the speech detector's block (32 ms)
SPEECH = 0.6  # a block is speech at this probability, as in voice_profile.voiced_before_endpoint
PROMPTS = (
    "What's the weather like tomorrow morning?",
    "Play some relaxing music in the kitchen.",
    "Set a timer for twelve minutes, please.",
    "Remind me to call the dentist on Friday.",
    "How long does it take to get to the station?",
    "Turn it down a little, thanks.",
    "What's on my calendar this afternoon?",
    "Tell me something interesting about octopuses.",
)


def read_wav(path):
    """16 kHz mono int16 audio from a WAV file at any rate."""
    import soundfile
    from scipy.signal import resample_poly

    audio, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE:
        from math import gcd

        step = gcd(int(rate), RATE)
        audio = resample_poly(audio, RATE // step, int(rate) // step)
    return np.clip(np.round(audio * 32767), -32768, 32767).astype(np.int16)


def speech(pcm, vad=None):
    """The speech of one clip (voice_profile.Speech): its 32 ms blocks that the speech
    detector (a fresh stream from `vad`, with feed(pcm) -> [(samples, probability)]) calls
    speech, or that are clearly louder than the clip's quiet (voice_profile.loud)."""
    pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
    starts = range(0, len(pcm) - CHUNK + 1, CHUNK)
    probabilities = [p for _, p in vad().feed(pcm)] if vad else []
    probabilities += [0.0] * (len(starts) - len(probabilities))
    levels = [voice_profile.chunk_level(pcm[i : i + CHUNK]) for i in starts]
    return voice_profile.Speech(
        pcm,
        [
            (i, i + CHUNK, 0)
            for i, probability, level in zip(starts, probabilities, levels)
            if probability >= SPEECH or voice_profile.loud(level, levels)
        ],
    )


def voiced(pcm, vad=None):
    """The audio of one clip's speech (speech) the speaker model is given: from its first
    block of speech to its last, pauses included (voice_profile.speech_span)."""
    return speech(pcm, vad).span()


def read_clip(path, vad=None):
    """The speech (voice_profile.Speech) of a WAV file (speech) or of a recording folder of
    the pipeline (its speech before the end of speech, voice_profile.turn_speech)."""
    path = Path(path)
    if path.is_dir():
        return voice_profile.turn_speech(path)
    return speech(read_wav(path), vad)


def as_speech(clip):
    """A clip as voice_profile.Speech: one already, or int16 PCM that is all speech."""
    return clip if isinstance(clip, voice_profile.Speech) else voice_profile.Speech.whole(clip)


def record(count, say=print):
    """Guided recording from the desktop microphone: one prompt per clip."""
    try:
        import sounddevice
    except ImportError:
        raise SystemExit(
            "--record needs the sounddevice package (pip install sounddevice), or pass recordings"
        )
    clips = []
    for number, prompt in enumerate(PROMPTS[:count], 1):
        input(f'{number}/{count}  Press Enter, then say: "{prompt}"')
        audio = sounddevice.rec(int(4.5 * RATE), samplerate=RATE, channels=1, dtype="int16")
        sounddevice.wait()
        clips.append(audio.reshape(-1))
        say("   recorded")
    return clips


def vectors(clips, speaker):
    """The speaker vectors of the clips with enough speech, each from the span of its first
    SECONDS of speech. clips: voice_profile.Speech or int16 PCM that is all speech
    (as_speech). speaker: int16 PCM -> vector."""
    found = []
    for clip in map(as_speech, clips):
        if len(clip) >= MIN_SPEECH:
            found.append(np.asarray(speaker(clip[: SECONDS * RATE].span()), dtype=np.float32))
    return found


def profile(clips, speaker):
    """(unit mean vector, clips used). clips: as for vectors. speaker: int16 PCM -> speaker
    vector."""
    found = vectors(clips, speaker)
    if len(found) < MIN_CLIPS:
        raise ValueError(
            f"{len(found)} usable clips; at least {MIN_CLIPS} with half a second of speech are needed"
        )
    mean = np.mean(found, axis=0)
    return mean / np.linalg.norm(mean), len(found)


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "person"


def new_id(name, people):
    """An id for `name` that nobody has: names in other scripts all come out as "person"."""
    first, taken = slug(name), {p["id"] for p in people}
    return next(i for i in [first, *("%s-%d" % (first, n) for n in range(2, 99))] if i not in taken)


class Models:
    """The pipeline's speaker model and speech detector (endpoint.turn_models.TurnModels)."""

    def __init__(self, directory):
        from .endpoint.turn_models import TurnModels

        self.models = TurnModels(directory)

    def speaker(self, pcm):
        return self.models.speaker(pcm)[0]

    def vad(self):
        return self.models.vad_stream()


def enrol(name, clips, person_id=None, config=None, speaker=None, say=print):
    """Save `name`'s signature from clips of their speech (int16 PCM arrays); returns the
    person row. The person is the one with this name, or with `person_id` when it is given
    (which renames them). speaker: int16 PCM -> speaker vector (default: the pipeline's
    model). say: told when the person had another name, or when voices were set aside."""
    config = config or current()
    prepare(config)
    if speaker is None:
        speaker = Models(config.turn_models).speaker
    vector, used = profile(clips, speaker)
    people, model = voice_profile.read_people(config.people)
    if model != voice_profile.model_tag():
        if any(p["vector"] is not None for p in people):
            made = "%s.%s" % (model or "unknown", time.strftime("%Y%m%d-%H%M%S"))
            aside = config.people.with_name("%s.%s.json" % (config.people.stem, made))
            shutil.copy2(config.people, aside)
            say(f"The voices enrolled with another speaker model are kept in {aside}: enrol everyone again")
        people = voice_profile.without_voices(people)
    name = name.strip()
    if person_id is None:
        found = next((p for p in people if p["name"].casefold() == name.casefold()), None)
    else:
        found = next((p for p in people if p["id"] == person_id), None)
    if found is None:
        found = {"id": person_id or new_id(name, people)}
        people.append(found)
    elif found["name"].casefold() != name.casefold():
        say(f"{found['name']} ({found['id']}) becomes {name}, with the new voice")
    found.update(name=name, vector=vector, turns=used)
    voice_profile.save_people(config.people, people)
    return found


def check(clips, speaker, people):
    """How many clips the pipeline's naming rule gives each name (None: unknown), as a
    check that the signature is usable: {name: count}."""
    named = {}
    for clip in map(as_speech, clips):
        if len(clip) < MIN_SPEECH:
            continue
        first = clip[: voice_profile.NAMING_SAMPLES]  # as a request is named
        who, _, _ = voice_profile.identify(np.asarray(speaker(first.span())), people, len(first))
        key = who["name"] if who else None
        named[key] = named.get(key, 0) + 1
    return named


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m assistant_server.enrol",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("name", help="the person's name, as the assistant should say it")
    parser.add_argument("clips", nargs="*", help="WAV files or recording folders of this person speaking")
    parser.add_argument(
        "--record", type=int, metavar="N", help="record N short prompts from the microphone instead"
    )
    parser.add_argument("--id", help="a fixed id for the person (default: from the name)")
    parser.add_argument(
        "--data", type=Path, help="the data folder (default: ASSISTANT_SERVER_DATA, else ./build)"
    )
    parser.add_argument("--models", type=Path, help="the CPU models' folder (default: the data folder's)")
    args = parser.parse_args(argv)
    if bool(args.clips) == bool(args.record):
        parser.error("give recordings or --record N, not both")
    config = Config(args.data) if args.data else current()
    models = Models(args.models or config.turn_models)
    if args.record:
        clips = [speech(pcm, models.vad) for pcm in record(min(args.record, len(PROMPTS)))]
    else:
        clips = [read_clip(path, models.vad) for path in args.clips]
    try:
        person = enrol(args.name, clips, person_id=args.id, config=config, speaker=models.speaker)
    except ValueError as error:
        raise SystemExit(str(error))
    named = check(clips, models.speaker, voice_profile.load_people(config.people))
    print(
        f"{person['name']} ({person['id']}): signature from {person['turns']} clips, saved to {config.people}"
    )
    print(
        f"  the clips are named {person['name']} {named.get(person['name'], 0)} times of {sum(named.values())}"
        + "".join(f", {who or 'unknown'} {n}" for who, n in named.items() if who != person["name"])
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
