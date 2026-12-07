"""An integration's own words in the texts the planner reads.

Every text the planner reads (its standing rules, the notes added to a turn, the skill
builder's rules) is written generically in this package. An integration that wants its
own phrases (the assistant's name, its timezone, its music service, its example names)
rewords them once at start with reword([(generic, own), ...]): every text is then read
through apply(). A phrase is replaced wherever it occurs, so pairs should be specific
(a whole sentence or clause, not a single common word).
"""

_PAIRS = []


def reword(pairs):
    """Use `own` wherever a text says `generic`, for each (generic, own) pair, in order."""
    for generic, own in pairs:
        if not isinstance(generic, str) or not isinstance(own, str) or not generic:
            raise ValueError("A rewording pair is two strings, the first not empty")
        _PAIRS.append((generic, own))


def apply(text):
    """The text with the integration's own phrases."""
    for generic, own in _PAIRS:
        text = text.replace(generic, own)
    return text


def pairs():
    """The pairs in force, in order."""
    return list(_PAIRS)
