"""Thanks and compliments answered at once by a rule.

A thanks ("Thank you, that was awesome!") needs no planner: a short, warm reply right
away, with a bit of personality. Only a whole utterance of thanks and praise matches (the
assistant's name, text_norm.WAKE_WORDS, may come anywhere in it);
"Thanks, and can you also..." or "Thanks, but..." go to the planner as before, and so
does any thanks when the previous reply asked something: it may be an acceptance.
"""

import random
import re

from .. import text_norm

# Words around a thanks that leave it a thanks (the assistant's name too).
FILLERS = frozenset({"oh", "wow", "aw", "ah", "hey", "okay", "ok"})

THANKS = (
    r"(?:thank you|thanks|thank you so much|thanks so much|thank you very much|thanks a lot|thanks a million|cheers|ta)"
    r"(?: for (?:that|this|the help|your help|everything|all that))?"
)
PRAISE = (
    r"(?:(?:that was|that's|that is|this was|this is|it was|you were|you're|you are)(?: (?:so|really|just|truly|absolutely))? "
    r"(?:awesome|amazing|great|brilliant|fantastic|perfect|wonderful|incredible|excellent|cool|fun|lovely|the best|super)"
    r"|(?:good|great|nice) (?:job|one|work)|well done|you rock|love it|i love it|you're the best|you are the best)"
)
WHOLE = re.compile(r"(?:{t}(?: (?:{p}))?|{p}(?: {t})?)(?: (?:{p}))?".format(t=THANKS, p=PRAISE))
REPLIES = {
    # A plain thanks.
    "thanks": ("Anytime!", "You're welcome!", "My pleasure!", "Happy to help!"),
    # A plain thanks right after an exchange: it closes the conversation.
    "closing": ("Anytime! Glad I could help.", "You're welcome, anytime!", "Happy to help, anytime!"),
    # Thanks with praise, or praise alone.
    "praise": (
        "Anytime! That was fun.",
        "Aw, thank you! That was fun.",
        "Glad you liked it! Anytime.",
        "Thanks! I had fun too.",
    ),
}


def kind(text):
    """ "thanks", "praise" or None: whether the whole utterance is thanks or praise."""
    words = re.sub(r"[^a-z' ]", " ", str(text).lower().replace("’", "'")).split()
    words = [w for w in words if w not in FILLERS and w not in text_norm.WAKE_WORDS]
    spoken = " ".join(words)
    if not spoken or not WHOLE.fullmatch(spoken):
        return None
    return "praise" if re.search(PRAISE, spoken) else "thanks"


# A thanks this soon after an exchange closes that conversation: it gets a warmer reply.
RECENT_S = 180


def last_exchange(state):
    """The previous exchange (recent_interactions' last entry), or {}."""
    return (list((state or {}).get("recent_interactions") or []) or [{}])[-1]


def asked(state):
    """Whether the previous reply asked something ("Want me to play the live version?").
    Then "Perfect, thanks" may be the answer, so the planner has it, whatever its age."""
    return "?" in str(last_exchange(state).get("reply") or "")


def direct_plan(text, choose=random.choice, state=None):
    """The plan for a thanks or a compliment, or None for anything else. state: the turn
    state (recent_interactions, custom_skill), if any."""
    import time

    found = kind(text)
    if found is None:
        return None
    at = last_exchange(state).get("at")
    if found == "thanks" and at is not None and time.time() - float(at) <= RECENT_S:
        # Closing a conversation. "That was fun." only beside an open skill's screen
        # (a game, a household-made screen); after a lookup ("your train is cancelled")
        # a warm, neutral line.
        found = "praise" if ((state or {}).get("custom_skill") or {}).get("status") == "open" else "closing"
    return {"speech": choose(REPLIES[found]), "actions": [], "memory_updates": [], "follow_up": False}
