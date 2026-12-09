"""The voice on its own (it needs the GPU, and room on it beside whatever else is there).

    python -m assistant_server.tts.breeze say "Hello there. (laugh) How are you?" --style cheeky --out hello.wav
    python -m assistant_server.tts.breeze design NAME "A description of the voice."

say: speaks one text with a voice (default Young Velvet) into a WAV file at 16 kHz (speech.wav
in the current folder unless --out names another; it plays nothing) and prints where it wrote
it, and how long the model took to load and to make the first sound.

design: makes a voice from a description, the way Young Velvet was made: the model speaks a
fixed reference sentence from the description alone (seed 42, guidance 4), and that clip,
with its words, keeps the voice the same person in every style afterwards. The voice is
written to the data folder's voices/NAME/ (voice.json, reference.wav, reference.json); use it
with Assistant(tts=BreezeVoice(voice=config.current().voices / NAME)). Describe a voice, not
a real person: the model's licence forbids imitating one without their consent.
"""

import argparse
from pathlib import Path
import sys
import threading
import time
import wave

from .. import styles

# The sentence a designed voice speaks for its reference clip (Young Velvet's).
REFERENCE_TEXT = (
    "Good evening. The kitchen timer has two minutes left, the weather tomorrow looks bright and "
    "breezy, and I've added oat milk and fresh ginger to your shopping list. Just say the word if "
    "you need anything else."
)


def say(args):
    import numpy as np

    from . import BreezeVoice, loading_line

    voice = BreezeVoice(voice=args.voice, resident=True)
    try:
        started = time.perf_counter()
        print(loading_line(voice.config), flush=True)
        voice.prepare()
        loaded = time.perf_counter() - started
        begun = time.perf_counter()
        first = None
        pieces = []
        # normal is the voice as described: no style.
        style = None if args.style == "normal" else args.style
        for audio in voice.chunks(args.text, threading.Event(), style=style):
            if first is None:
                first = time.perf_counter() - begun
            pieces.append(audio)
        took = time.perf_counter() - begun
    finally:
        voice.close()
    audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int16)
    with wave.open(str(args.out), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(audio.astype("<i2").tobytes())
    seconds = len(audio) / 16000
    print(
        "load %.1f s, first sound %.0f ms, %.2f s of audio in %.2f s (real-time factor %.2f)"
        % (loaded, (first or 0) * 1000, seconds, took, took / seconds if seconds else 0)
    )
    print("wrote %s: play it with any audio player (aplay %s)" % (args.out.resolve(), args.out))
    return 0


def design(args):
    from ... import models
    from ...config import current
    from .engine import BreezeEngine, design as make

    config = current()
    folder = config.voices / args.name
    if folder.exists():
        print("%s exists: choose another name or remove it first" % folder, file=sys.stderr)
        return 1
    model = models.require("voice", config, hash_files=False)
    started = time.perf_counter()
    engine = BreezeEngine(
        model,
        {"name": args.name, "description": args.description, "reference": None, "gain_db": 0.0},
        resident=True,
    )
    seconds = make(engine, folder, args.description, REFERENCE_TEXT)
    print("%s: a %.1f s reference clip made in %.0f s" % (folder, seconds, time.perf_counter() - started))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m assistant_server.tts.breeze",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    speak = commands.add_parser("say", help="speak one text into a WAV file")
    speak.add_argument("text")
    speak.add_argument("--style", choices=styles.VOICES, help="how it is delivered (default: normal)")
    speak.add_argument("--voice", type=Path, help="a voice folder (default: Young Velvet)")
    speak.add_argument(
        "--out", type=Path, default=Path("speech.wav"), help="the WAV file (default: speech.wav)"
    )
    made = commands.add_parser("design", help="make a voice from a description")
    made.add_argument("name", help="the voice's folder name in the data folder's voices/")
    made.add_argument("description", help="who is speaking and how, in a few sentences")
    args = parser.parse_args(argv)
    if args.command == "design" and not args.name.replace("-", "").isalnum():
        parser.error("the name may hold letters, digits and hyphens only")
    from ...models import MissingModel

    try:
        return say(args) if args.command == "say" else design(args)
    except MissingModel as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
