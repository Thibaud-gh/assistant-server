"""Shared request normalisation for the routing heuristics (one copy, not four).

A transcript often holds the assistant's spoken name (its wake word, said again or kept by
the recogniser): the rules ignore it like a filler word. Which words those are is the
integration's setting (set_wake_words); there are none by default.
"""

import re

POLITE = ("please", "so", "can you", "could you", "would you", "will you")
FILLERS_BASE = frozenset("uh um up oh ah er erm hmm mm so well okay ok".split())

WAKE_WORDS = frozenset()
POLITE_PREFIX = None
FILLERS = FILLERS_BASE


def set_wake_words(words):
    """The assistant's spoken names (lower case single words, "computer" say), ignored by the
    rules wherever a transcript holds them."""
    global WAKE_WORDS, POLITE_PREFIX, FILLERS
    WAKE_WORDS = frozenset(str(word).lower() for word in words)
    leading = sorted(WAKE_WORDS) + list(POLITE)
    POLITE_PREFIX = re.compile(r"^(?:(?:%s)\s*[, ]\s*)+" % "|".join(map(re.escape, leading)), re.I)
    FILLERS = FILLERS_BASE | WAKE_WORDS


set_wake_words(())


def strip_polite(text):
    """'<wake word>, could you please play X' -> 'play X'. Only leading politeness."""
    return POLITE_PREFIX.sub("", text)


def hearing_key(text):
    """Words of a transcript for comparing two recognisers: case, punctuation and fillers ignored."""
    words = re.sub(r"[^a-z0-9' ]", " ", str(text).lower().replace("’", "'")).split()
    return tuple(word for word in words if word not in FILLERS)
