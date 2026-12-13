"""What a hand-written skill may ask of the device beyond its screen: heard numbers and lines.

A saved skill may carry two fields the voice builder never writes:

- `hears`: ["numbers"]. The skill gets the built-in numbers listener (skills.listeners):
  while it is open on a device that takes heard values, a short spoken answer's number
  goes to the skill's page at once, often before the person has finished, by code alone
  (`first_number`): no planner, nothing said, and the device listens on. A request it
  does not take goes the ordinary way, so "new game" or "close it" still reach the
  planner. A game that asks for sums is the example: three seconds of planning per
  answer is too slow for a ball that falls in nine.
- `lines`: {name: words}. Short lines the page plays by name (`Assistant.say(name)`),
  made ahead in the assistant's voice by the integration and kept on the device, so a
  cheer costs no synthesis and no network.

`check` refuses anything else in those fields; `install` (python -m assistant_server.skills
install) puts such a skill in place.
"""

import re

HEARS = ("numbers",)
LINE_NAME = re.compile(r"[a-z0-9_]{1,32}")
LINE_WORDS = 120
LINES_MAX = 64

UNITS = {
    word: value
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen".split()
    )
}
TENS = {
    word: 10 * value
    for value, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)
}
# A recogniser writes a number said alone as a word that sounds the same ("For.", "To.").
# Only when it is the whole hearing: "talk to me" holds no two.
ALONE = {"for": 4, "fore": 4, "to": 2, "too": 2, "won": 1, "ate": 8}
TOKEN = re.compile(r"\d+|[a-z]+")


def first_number(text):
    """The first number in `text`, in digits or in words (whole: "twenty one" is 21,
    "fourteen" is not four), or None when it holds none."""
    tokens = TOKEN.findall(str(text).lower())
    if len(tokens) == 1 and tokens[0] in ALONE:
        return ALONE[tokens[0]]
    for index, token in enumerate(tokens):
        if token.isdigit():
            return int(token)
        if token in UNITS or token in TENS or token == "hundred":
            return _words_value(tokens[index:])
    return None


def _words_value(tokens):
    """The value of the number words at the start of `tokens` (up to the hundreds)."""
    value, rest = _below_hundred(tokens)
    if value is None:
        # "hundred" alone ("a hundred").
        value, rest = 1, tokens
    if rest and rest[0] == "hundred":
        rest = rest[1:]
        if rest and rest[0] == "and":
            rest = rest[1:]
        more, _ = _below_hundred(rest)
        return value * 100 + (more or 0)
    return value


def _below_hundred(tokens):
    """(value, the tokens after it) for "seven", "twenty", "twenty one"; (None, tokens)."""
    if not tokens:
        return None, tokens
    if tokens[0] in TENS:
        value = TENS[tokens[0]]
        if len(tokens) > 1 and 1 <= UNITS.get(tokens[1], 0) <= 9:
            return value + UNITS[tokens[1]], tokens[2:]
        return value, tokens[1:]
    if tokens[0] in UNITS:
        return UNITS[tokens[0]], tokens[1:]
    return None, tokens


def check(skill):
    """The skill's `hears` and `lines`, refused when they are anything but what this module
    knows. Returns the skill."""
    hears = skill.get("hears", [])
    if not isinstance(hears, list) or any(h not in HEARS for h in hears):
        raise ValueError("A skill hears only %s" % ", ".join(HEARS))
    lines = skill.get("lines", {})
    if not isinstance(lines, dict) or len(lines) > LINES_MAX:
        raise ValueError("A skill's lines are at most %d names and their words" % LINES_MAX)
    for name, words in lines.items():
        if not LINE_NAME.fullmatch(name):
            raise ValueError("A line's name is 1 to 32 of a-z, 0-9 and _: %r" % (name,))
        if not isinstance(words, str) or not 0 < len(words.strip()) <= LINE_WORDS:
            raise ValueError("A line's words are 1 to %d characters: %r" % (LINE_WORDS, name))
    return skill
