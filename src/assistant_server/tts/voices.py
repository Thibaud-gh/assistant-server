"""The voices: each is a folder.

A voice folder holds `voice.json` ({"description": text, optional "gain_db"}) and, once the
voice has been made, `reference.wav` with `reference.json` ({"text": the clip's exact
words}): a clip of the voice that keeps it the same person in every style and from one
sentence to the next.
"""

import json
import math
from pathlib import Path

# One gain for all of a quiet voice's styles is at most this much (voice.json "gain_db").
MAX_GAIN_DB = 18.0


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
    """The voice in `folder`: {"name", "description", "reference", "gain_db"}; ValueError when
    it cannot be used (no description and no clip, or an unusable gain)."""
    folder = Path(folder)
    try:
        saved = json.loads((folder / "voice.json").read_text())
    except (OSError, ValueError) as error:
        raise ValueError("%s has no readable voice.json" % folder) from error
    description = saved.get("description") if isinstance(saved, dict) else None
    gain = saved.get("gain_db", 0.0) if isinstance(saved, dict) else None
    if description is not None and (not isinstance(description, str) or not description.strip()):
        raise ValueError("%s: the description must be text" % folder)
    if type(gain) not in (int, float) or not math.isfinite(gain) or not -MAX_GAIN_DB <= gain <= MAX_GAIN_DB:
        raise ValueError("%s: gain_db must be a number within ±%g" % (folder, MAX_GAIN_DB))
    reference = load_reference(folder)
    if not description and not reference:
        raise ValueError("%s needs a description or a reference clip with its words" % folder)
    return {
        "name": folder.name,
        "description": " ".join(description.split()) if description else None,
        "reference": reference,
        "gain_db": float(gain),
    }
