"""The voices: which one speaks, new ones, and one text spoken into a file.

    python -m assistant_server.tts.breeze list
    python -m assistant_server.tts.breeze use NAME
    python -m assistant_server.tts.breeze design NAME "A description of the voice."
    python -m assistant_server.tts.breeze add NAME clip.wav "The exact words of the clip."
    python -m assistant_server.tts.breeze say "Hello there. (laugh) How are you?" --style cheeky --out hello.wav

list: the voices, the one in use marked with *.

use: this voice speaks from the next reply on, in a running assistant too.

design: makes a voice from a description, the way Young Velvet was made: the model speaks a
fixed reference sentence from the description alone (seed 42, guidance 4), and that clip,
with its words, keeps the voice the same person in every style afterwards.

add: makes a voice from a clip you have (a WAV file, about ten seconds of one person speaking).

say: speaks one text with the voice in use (or --voice) into a WAV file at 16 kHz (speech.wav
in the current folder unless --out names another; it plays nothing) and prints where it wrote
it, and how long the model took to load and to make the first sound.

A voice is a folder in the data folder's voices/ (assistant_server.tts.voices). Only design
and say need the GPU, and room on it beside whatever else is there. The model's licence
forbids imitating a real person without their consent.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import threading
import time
import wave

from .. import styles
from ..voices import VoiceError, Voices, load_voice, valid_name
from ...config import current

# The sentence a designed voice speaks for its reference clip (Young Velvet's).
REFERENCE_TEXT = (
    "Good evening. The kitchen timer has two minutes left, the weather tomorrow looks bright and "
    "breezy, and I've added oat milk and fresh ginger to your shopping list. Just say the word if "
    "you need anything else."
)


def show(args):
    voices = Voices(current().voices)
    for name in voices.names():
        try:
            voice = voices.load(name)
            about = voice["description"] or "a clip"
            about += " (%+g dB)" % voice["gain_db"] if voice["gain_db"] else ""
        except VoiceError as error:
            about = "cannot be used: %s" % error
        print("%s %-16s %s" % ("*" if name == voices.chosen() else " ", name, about))
    return 0


def use(args):
    Voices(current().voices).use(args.name)
    print("%s speaks from the next reply on" % args.name)
    return 0


def new_folder(name):
    """The folder of a voice about to be made; VoiceError when there is one already."""
    folder = current().voices / name
    if folder.exists():
        raise VoiceError("%s exists: choose another name or remove it first" % folder)
    return folder


def add(args):
    with wave.open(str(args.clip)):
        pass  # a WAV file, or wave.Error says what it is
    folder = new_folder(args.name)
    folder.mkdir(parents=True)
    shutil.copyfile(args.clip, folder / "reference.wav")
    (folder / "reference.json").write_text(json.dumps({"text": args.words}, indent=1) + "\n")
    settings = {"description": args.description, "gain_db": args.gain}
    settings = {name: value for name, value in settings.items() if value is not None}
    (folder / "voice.json").write_text(json.dumps(settings, indent=1) + "\n")
    try:
        load_voice(folder)
    except VoiceError:
        shutil.rmtree(folder)
        raise
    print("%s: python -m assistant_server.tts.breeze use %s" % (folder, args.name))
    return 0


def say(args):
    import numpy as np

    from . import BreezeVoice, loading_line

    folder = Voices(current().voices).path(args.voice) if args.voice else None
    voice = BreezeVoice(voice=folder, resident=True)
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
    from .engine import BreezeEngine, design as make

    folder = new_folder(args.name)
    model = models.require("voice", current(), hash_files=False)
    started = time.perf_counter()
    engine = BreezeEngine(model, resident=True)
    seconds = make(engine, folder, args.description, REFERENCE_TEXT)
    print("%s: a %.1f s reference clip made in %.0f s" % (folder, seconds, time.perf_counter() - started))
    print("listen to its reference.wav, then: python -m assistant_server.tts.breeze use %s" % args.name)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m assistant_server.tts.breeze",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="the voices, and which one is in use").set_defaults(run=show)
    chosen = commands.add_parser("use", help="choose the voice that speaks")
    chosen.set_defaults(run=use)
    chosen.add_argument("name", help="a voice of the list")
    made = commands.add_parser("design", help="make a voice from a description")
    made.set_defaults(run=design)
    made.add_argument("name", help="a name for the voice")
    made.add_argument("description", help="who is speaking and how, in a few sentences")
    added = commands.add_parser("add", help="make a voice from a clip")
    added.set_defaults(run=add)
    added.add_argument("name", help="a name for the voice")
    added.add_argument("clip", type=Path, help="a WAV file of the voice; it is copied")
    added.add_argument("words", help="the exact words spoken in the clip")
    added.add_argument("--description", help="who is speaking and how (without it: the clip alone)")
    added.add_argument("--gain", type=float, help="decibels, for a voice that comes out quiet")
    speak = commands.add_parser("say", help="speak one text into a WAV file")
    speak.set_defaults(run=say)
    speak.add_argument("text")
    speak.add_argument("--style", choices=styles.VOICES, help="how it is delivered (default: normal)")
    speak.add_argument("--voice", help="a voice's name (default: the voice in use)")
    speak.add_argument(
        "--out", type=Path, default=Path("speech.wav"), help="the WAV file (default: speech.wav)"
    )
    args = parser.parse_args(argv)
    if not valid_name(getattr(args, "name", "a")):
        parser.error("the name may hold letters, digits and hyphens only")
    try:
        return args.run(args)
    except (VoiceError, FileNotFoundError, wave.Error) as error:  # a missing model is a missing file
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
