"""How a reply can be delivered: the styles the planner chooses from, and the voice folders.

A voice that can perform styles (one with `styles = True`, such as the expressive voice
tts.breeze.BreezeVoice) lets the planner choose one per reply: plan["voice"] is "normal" or
one of STYLES, and the speech may hold vocal events (VOCAL_EVENTS) where they would
naturally happen. The voice is designed from a text description: a reply in a style keeps
the description's first sentence (who is speaking) and replaces the rest (how she speaks)
with the style's words, so the voice stays the same person.

A voice folder holds `voice.json` ({"description": text, optional "gain_db"}) and, once the
voice has been made, `reference.wav` with `reference.json` ({"text": the clip's exact
words}): a clip of the voice that keeps it the same person in every style and from one
sentence to the next.
"""

import json
import math
from pathlib import Path

# What the planner may put in plan["voice"] besides "normal" (the voice as described).
STYLES = {
    "excited": (
        "She is thrilled and bursting with energy: a fast, bright, high-spirited delivery with wide "
        "pitch movement, a big smile in the voice and lively emphasis. Clear complete words."
    ),
    "cheeky": (
        "Playful and teasing: a mischievous grin in the voice, bouncy rhythm, light sing-song "
        "inflection and a knowing, amused tone. Clear complete words."
    ),
    "sarcastic": (
        "Dry, deadpan sarcasm: slow, flat and unimpressed, drawing words out with exaggerated mock "
        "sincerity and a weary eye-roll in the voice. Clear complete words."
    ),
    "whisper": (
        "She whispers: very quiet, breathy and secretive, close to the microphone, slow and hushed. "
        "Clear complete words."
    ),
    "sad": (
        "Sad and sympathetic: soft, slow and low, with a gentle sigh in the voice and falling "
        "intonation. Clear complete words."
    ),
    "serious": (
        "Calm, serious and reassuring: steady, measured and plain, with no playfulness. Clear "
        "complete words."
    ),
    "dramatic": (
        "A theatrical storyteller: suspenseful and expressive, with dramatic pauses, strong contrasts "
        "of loud and soft and relish for every word. Clear complete words."
    ),
}
VOICES = ("normal", *STYLES)
# Sounds the expressive voice performs when they are written in the text (its model card).
VOCAL_EVENTS = ("(laugh)", "(sigh)", "(clears throat)", "(cough)")
# One gain for all of a quiet voice's styles is at most this much (voice.json "gain_db").
MAX_GAIN_DB = 18.0


def strip_vocal_events(text):
    """The text for a voice that cannot perform them, and for anything that is read."""
    for event in VOCAL_EVENTS:
        text = text.replace(event, "")
    return " ".join(text.split())


def planner_note(voices):
    """What the planner is told about choosing a voice from `voices` and writing vocal events."""
    return (
        "\nYour words are spoken by an expressive voice, and you choose how. Set voice to the delivery "
        "of the whole reply: " + ", ".join(voices) + ". normal is your usual warm voice; pick another when "
        'it suits the moment or when asked ("say it sarcastically", "be excited", "whisper it"). '
        "You can perform all of them, so never say you cannot change your voice or tone. A manner you "
        "are asked for goes into the words as well as the voice: a gloomy or sarcastic answer is "
        "written the way a gloomy or sarcastic person would say it, your usual cheer set aside. Asked "
        'ahead ("answer the next one sarcastically"), agree briefly and give your next answer that '
        "way; asked without saying for how long, keep it up until the subject changes. "
        "recent_interactions show the voice each earlier reply was spoken in (none means normal). In the speech "
        "text you may also write a vocal sound where it would naturally happen, exactly as "
        + ", ".join(VOCAL_EVENTS)
        + ": at most two per reply, and no other stage directions, emoji or markup."
    )


def instruction(base, style):
    """The voice-design instruction for a reply in this style."""
    if style not in STYLES:
        return base
    # The first sentence says who speaks; the rest of the base says how.
    identity = base.split(". ", 1)[0].rstrip(".") + "."
    return identity + " " + STYLES[style]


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


def request_fields(base, style, reference):
    """What the voice model is given besides the text: the instruction and, when there is one,
    the reference. A voice that is only a clip (base None) has no description to keep: a style
    is then the style's own words, and the normal voice is the clip alone."""
    if base:
        fields = {"instruction": instruction(base, style)}
    else:
        fields = {"instruction": STYLES[style]} if style in STYLES else {}
    if reference:
        fields["ref_audio_path"], fields["ref_text"] = reference
    return fields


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
