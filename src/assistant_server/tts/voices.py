"""The voices: each is a folder, and a small file says which one speaks.

In the data folder's `voices/` (Config.voices):

    active.json             {"voice": "aurora"}: the voice in use, read before every reply, so a
                            change needs no restart; without it, Young Velvet
    aurora/voice.json       {"description": text, "gain_db": number}, both optional
    aurora/reference.wav    a clip of the voice, with its exact words in
    aurora/reference.json   {"text": words}
    spoken-spellings.json   optional, {"Siobhan": "Shivawn"}: names the voices say wrongly

The clip keeps the voice the same person in every style and from one sentence to the next. A
voice needs a description or a clip. `voice.json` may name a clip kept elsewhere instead:
{"reference": its path, "text": its words} (a relative path is taken from the folder the
assistant runs in).

`python -m assistant_server.tts.breeze list | use | add | design` does all this from the
command line. Young Velvet comes with the package.
"""

import json
import math
from pathlib import Path
import re
import sys

# The voices that come with the package.
PACKAGE = Path(__file__).with_name("breeze") / "voices"
DEFAULT = "young-velvet"
# One gain for all of a quiet voice's styles is at most this much (voice.json "gain_db").
MAX_GAIN_DB = 18.0


class VoiceError(ValueError):
    """A voice that cannot be used; the message says what is wrong with its files."""


def valid_name(name):
    """A voice's name is its folder's: letters, digits and hyphens."""
    return isinstance(name, str) and name.replace("-", "").isalnum()


def load_reference(folder):
    """(clip path, its exact words) for a voice folder's reference clip, or None when there is
    none. With a reference the voice is the same person in every style and from one sentence
    to the next; a description alone drifts with the style and even with the text."""
    folder = Path(folder)
    clip, words = folder / "reference.wav", folder / "reference.json"
    try:
        text = json.loads(words.read_text())["text"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not clip.is_file() or not isinstance(text, str) or not text.strip():
        return None
    return str(clip), text.strip()


def load_voice(folder):
    """The voice in `folder`: {"name", "description", "reference", "gain_db"}; VoiceError when
    it cannot be used (no description and no clip, a clip that is not there, or an unusable
    gain)."""
    folder = Path(folder)
    try:
        saved = json.loads((folder / "voice.json").read_text())
    except (OSError, ValueError) as error:
        raise VoiceError("%s has no readable voice.json" % folder) from error
    description = saved.get("description") if isinstance(saved, dict) else None
    gain = saved.get("gain_db", 0.0) if isinstance(saved, dict) else None
    if description is not None and (not isinstance(description, str) or not description.strip()):
        raise VoiceError("%s: the description must be text" % folder)
    if type(gain) not in (int, float) or not math.isfinite(gain) or not -MAX_GAIN_DB <= gain <= MAX_GAIN_DB:
        raise VoiceError("%s: gain_db must be a number within ±%g" % (folder, MAX_GAIN_DB))
    if "reference" in saved:
        clip, words = Path(str(saved["reference"])).absolute(), saved.get("text")
        if not clip.is_file() or not isinstance(words, str) or not words.strip():
            raise VoiceError('%s: its clip %s must exist, with its words in "text"' % (folder, clip))
        reference = str(clip), words.strip()
    else:
        reference = load_reference(folder)
    if not description and not reference:
        raise VoiceError("%s needs a description or a reference clip with its words" % folder)
    return {
        "name": folder.name,
        "description": " ".join(description.split()) if description else None,
        "reference": reference,
        "gain_db": float(gain),
    }


class Voices:
    """The voices of one install: those in `folder` (Config.voices) and the package's own."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.problem = None

    def path(self, name):
        """The voice's folder: yours, or the package's when you have none of that name."""
        own, shipped = self.folder / name, PACKAGE / name
        return shipped if shipped.is_dir() and not (own / "voice.json").is_file() else own

    def names(self):
        return sorted({p.parent.name for root in (PACKAGE, self.folder) for p in root.glob("*/voice.json")})

    def load(self, name):
        return load_voice(self.path(name))

    def chosen(self):
        """The name in active.json, else Young Velvet's."""
        try:
            name = json.loads((self.folder / "active.json").read_text())["voice"]
        except (OSError, ValueError, KeyError, TypeError):
            return DEFAULT
        return name if valid_name(name) else DEFAULT

    def use(self, name):
        """Speak as this voice from the next reply on; VoiceError when it cannot be used."""
        self.load(name)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "active.json").write_text(json.dumps({"voice": name}) + "\n")

    def current(self):
        """The voice in use now. A slip in a file must not silence the assistant: a voice that
        cannot be used is said on stderr, once, and Young Velvet speaks."""
        try:
            voice, problem = self.load(self.chosen()), None
        except VoiceError as error:
            voice, problem = load_voice(PACKAGE / DEFAULT), str(error)
        if problem and problem != self.problem:
            print("voice: %s; using %s" % (problem, DEFAULT), file=sys.stderr, flush=True)
        self.problem = problem
        return voice

    def spoken(self, text):
        """`text` as the voices are to say it: whole words of spoken-spellings.json replaced, case
        as written. Only what is heard changes; a screen keeps the written form."""
        try:
            spellings = json.loads((self.folder / "spoken-spellings.json").read_text())
        except (OSError, ValueError):
            return text
        for written, said in spellings.items() if isinstance(spellings, dict) else ():
            text = re.sub(r"\b" + re.escape(written) + r"\b", lambda match: str(said), text)
        return text
