"""A hand-written skill's listener: what is said to its page, taken while the person speaks.

While a saved skill is open on a device that takes heard values (its session has
`skill_hearing` and `skill_heard`), every hearing of the request goes to the skill's
listener as it comes: the streaming hearings of both recognisers, then the words planned.
The listener is a plain function:

    def hear(hearing):
        return None      # not mine: the request goes on as usual (rules, the planner)
        return value     # take it: `value` (a number, a string, a small JSON value) goes
                         # to the page now (Assistant.onHeard(value, words)), the request
                         # ends in silence and the device listens on

`hearing` (Hearing) has `text` (what this recogniser has heard of the request so far),
`model`, `primary` (the main recogniser), `final`, `at_end` (heard at a proposed end of
speech: the main recogniser's hearing of the audio up to there, or a final), `ms` (how far
into the request's audio the hearing reaches, or None), `data` (the skill's data as last
saved, its page's state) and `speaker` (the name of the person recognised, or None). It
is called on a recogniser's thread, so it must be quick and must not block.

The first value taken is the request's only one. Judging it is the page's job.

Two kinds of listener:
- built in: a skill with `"hears": ["numbers"]` (skills.hearing) gets `numbers` below;
- the skill's own: a file with a `hear` function, put beside the saved skills by the owner
  only (python -m assistant_server.skills install FILE --listener LISTENER.py). It is
  trusted code, run in the assistant's process: the voice builder and the planner can
  never write one.

`numbers`, measured on 44 one-number answers of a sums game played by a child and an adult
(two recognisers streaming, 47 other requests said meanwhile): a number is taken from the
main recogniser's hearing at a proposed end of speech (its hearings between ends are
remade from the whole audio every second, and a word cut at that second's edge is misheard:
"Fifty." for "fifteen"), or from the second recogniser's streaming hearing once the number
cannot grow any more ("six" may become "sixteen", "twenty" "twenty-three"; "six." or "six
please" cannot), and only when it is among the first two words ("Nine.", "But nine.", "So
thirteen."; not "... you haven't done for two."). On those answers: none wrong, none
refused, the number taken a median 0.26 s after the word ended (0.9 of them within 0.55 s)
against 0.39 s when it waited for the first plan.
"""

import importlib.util
import re

from .hearing import TENS, UNITS, first_number

# A number among the first two words of a hearing is an answer; later, it is talk.
ANSWER_WORDS = 2
# Number words another can grow from as more is heard: "six" -> "sixteen", "twenty" -> "twenty-three".
GROWS = {"four", "six", "seven", "eight", "nine"} | set(TENS)
_UNIT_WORDS = [w for w, v in UNITS.items() if 1 <= v <= 9]
_TOKEN = re.compile(r"\d+|[a-z]+")


class Hearing:
    """One hearing of the request, as a listener sees it (the module's doc)."""

    def __init__(self, text, model, primary, final, at_end, ms=None, data=None, speaker=None):
        self.text, self.model, self.primary, self.final = text, model, primary, final
        self.at_end, self.ms, self.data = at_end, ms, data if data is not None else {}
        self._speaker = speaker

    @property
    def speaker(self):
        """The name of the person recognised (asked only when a listener reads it), or None."""
        if callable(self._speaker):
            try:
                self._speaker = self._speaker()
            except Exception:
                self._speaker = None
        return self._speaker


def answer_number(text):
    """The number of a short answer: the first number when it begins within the first
    ANSWER_WORDS words of `text`, else None."""
    tokens = _TOKEN.findall(str(text).lower())
    for index, token in enumerate(tokens[:ANSWER_WORDS]):
        if token.isdigit() or token in UNITS or token in TENS:
            return first_number(" ".join(tokens[index:]))
    if len(tokens) == 1:
        # A number said alone, written as a word that sounds the same ("For.").
        return first_number(text)
    return None


def settled(text):
    """True when the first number in a streaming hearing can no longer change as more is
    heard: something follows it, or its word grows into no other number ("five", "twelve").
    "Twenty th" is not settled (it may be "twenty three")."""
    low = str(text).lower()
    tokens = list(_TOKEN.finditer(low))
    for index, match in enumerate(tokens):
        word = match.group()
        if not (word.isdigit() or word in UNITS or word in TENS):
            continue
        last = index
        if word in TENS and index + 1 < len(tokens) and tokens[index + 1].group() in _UNIT_WORDS:
            last = index + 1
        after = low[tokens[last].end() :]
        if not after.strip():
            return not word.isdigit() and tokens[last].group() not in GROWS
        if last == index and word in TENS and last + 1 == len(tokens) - 1:
            following = tokens[last + 1]
            if not low[following.end() :].strip() and any(
                u.startswith(following.group()) for u in _UNIT_WORDS
            ):
                return False
        return True
    return False


def numbers(hearing):
    """The built-in listener of a skill that hears numbers (the module's doc)."""
    number = answer_number(hearing.text)
    if number is None:
        return None
    if hearing.final or hearing.at_end:
        return number
    if not hearing.primary and settled(hearing.text):
        return number
    return None


BUILT_IN = {"numbers": numbers}


def load(path):
    """The `hear` function of a listener file (ValueError when it has none)."""
    spec = importlib.util.spec_from_file_location("skill_listener_%d" % abs(hash(str(path))), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hear = getattr(module, "hear", None)
    if not callable(hear):
        raise ValueError("A listener file needs a function hear(hearing)")
    return hear
