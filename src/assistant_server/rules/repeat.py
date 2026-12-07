""""Say that again": the last reply is said again at once, by a rule.

Asking an assistant to repeat itself is common and needs no planner: the reply is
known. Only a whole utterance that asks for a repeat matches ("Say that again",
"What did you say?", "Come again?", "Sorry, could you repeat that?"), and only right
after a reply (RECENT_S); anything else, or no recent reply, goes to the planner.
Nothing is done again: the words only (the actions already happened).
"""

import re
import time

from .. import text_norm

ASK = (
    r"(?:(?:can|could|would|will) you |please )?"
    r"(?:say (?:that|it|this) (?:again|one more time)|repeat (?:that|it|this|yourself|what you said)"
    r"|repeat|say again|say it again)"
    r"(?: (?:again|for me))?(?: please)?"
)
WHOLE = re.compile(
    r"(?:sorry |pardon |excuse me |what )?"
    r"(?:" + ASK + r"|what did you (?:just )?say|what was that again|come again|pardon(?: me)?"
    r"|(?:sorry )?i (?:didn't|did not|couldn't|could not) (?:catch|hear|get) (?:that|it|what you said)"
    r"(?: can you (?:say it again|repeat (?:that|it)))?)"
)
# Words around the request that leave it one (the assistant's name too, text_norm.WAKE_WORDS).
FILLERS = frozenset({"oh", "uh", "um", "hey", "okay", "ok", "sorry"})
# A repeat asked this long after the reply still means that reply.
RECENT_S = 120


def asks(text):
    """Whether the whole utterance asks for the last reply again."""
    words = re.sub(r"[^a-z' ]", " ", str(text).lower().replace("’", "'")).split()
    # "Sorry" leads many of these; keep it once at the start, drop other fillers.
    lead = ["sorry"] if words[:1] == ["sorry"] else []
    rest = [w for w in words if w not in FILLERS and w not in text_norm.WAKE_WORDS]
    spoken = " ".join(lead + rest)
    return bool(rest) and bool(WHOLE.fullmatch(spoken) or WHOLE.fullmatch(" ".join(rest)))


def last_reply(state, now=None):
    """(the last reply in full, its voice) when it was said within RECENT_S, else None."""
    recent = list((state or {}).get("recent_interactions") or [])
    if not recent:
        return None
    last = recent[-1]
    reply = str(last.get("reply") or "").strip()
    at = last.get("at")
    if not reply or at is None or (now or time.time()) - float(at) > RECENT_S:
        return None
    full = str((state or {}).get("_last_reply_full") or "")
    # History keeps 400 characters; the whole reply comes with the state when it matches.
    if full.startswith(reply.rstrip(".… ")[:300]):
        reply = full.strip()
    return reply, last.get("voice")


def direct_plan(text, state=None, now=None):
    """The plan that says the last reply again, or None (not a repeat, or nothing recent)."""
    if not asks(text):
        return None
    found = last_reply(state, now)
    if found is None:
        return None
    reply, voice = found
    plan = {"speech": reply, "actions": [], "memory_updates": [], "follow_up": reply.rstrip().endswith("?")}
    if voice:
        plan["voice"] = voice
    return plan
