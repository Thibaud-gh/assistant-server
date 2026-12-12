"""What the turn reads from transcripts: joining, comparing and checking words."""

import unicodedata

from ..text_norm import hearing_key

# A transcript that stops on one of these words stops mid-sentence ("Also, when the."): a
# ready plan for it is not committed until limits.UNFINISHED_HOLD_S after the end-of-speech
# proposal. A question mark ends a request whatever its last word ("What are you up to?").
UNFINISHED_WORDS = frozenset("the a an and or but when to of for with if because than whether while".split())


def join_request(head, tail, wake_word=None):
    """One sentence from a cut-short request and what was said after it."""
    head = " ".join(str(head or "").split())
    tail = " ".join(str(tail or "").split())
    # The wake word that ended the first part is not part of the request.
    if wake_word:
        word = wake_word.lower()
        while head.lower().rstrip(" .,!?…").endswith(word):
            head = head.rstrip(" .,!?…")[: -len(word)]
    head = head.rstrip(" .,!?…")
    if not head or not tail:
        return head or tail
    return head + " " + tail


def second_view(primary, second):
    """The second recogniser's text when it materially differs from `primary`, else None.

    A hearing that is only shorter (the same words, not all of them yet) is the
    streaming recogniser being behind, not a different hearing.
    """
    first, other = hearing_key(primary), hearing_key(second or "")
    if not other or first[: len(other)] == other:
        return None
    # A streaming hearing often ends in half a word ("...call the den").
    if (
        len(other) <= len(first)
        and first[: len(other) - 1] == other[:-1]
        and first[len(other) - 1].startswith(other[-1])
    ):
        return None
    return second


def echo_of(heard, reply, opening=15, close=False, start_by=None):
    """Whether a transcript is the reply's own words coming back (case, punctuation and fillers
    ignored). Exact: two to eight words found as a run among the reply's first `opening` words
    (with `start_by`, starting within its first `start_by` words). close: four or more words
    matching a stretch anywhere in the reply, at most one in four misheard ("after sixteen" for
    "after three"); only with a voice that sounds like the assistant's (Commit.own_echo).
    One word is never enough ("Stop." over "Playing Don't Stop Me Now" is a request)."""
    words, said = hearing_key(heard), hearing_key(reply)
    if not words or len(words) > 12:
        return False
    if not close:
        if not 2 <= len(words) <= 8:
            return False
        start = said[:opening]
        last = len(start) - len(words) + 1 if start_by is None else min(start_by, len(start) - len(words) + 1)
        return any(start[i : i + len(words)] == words for i in range(max(0, last)))
    if len(words) < 4 or len(said) < len(words):
        return False
    best = max(
        sum(a == b for a, b in zip(words, said[i : i + len(words)]))
        for i in range(len(said) - len(words) + 1)
    )
    return best >= 0.75 * len(words)


def transcript_key(text):
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in text).split())


def only_no(text):
    """Whether the words are nothing but "no", once or more ("No.", "No. No.")."""
    words = transcript_key(text).split()
    return bool(words) and set(words) == {"no"}


def ends_unfinished(text):
    """Whether a transcript stops on a word no request ends with (UNFINISHED_WORDS)."""
    text = (text or "").rstrip()
    if text.endswith("?"):
        return False
    words = transcript_key(text).split()
    return bool(words) and words[-1] in UNFINISHED_WORDS


def plan_text_key(text):
    # Preserve meaningful symbols, negation and question marks. ASR display
    # normalization is deliberately looser than the execution-cache check.
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("’", "'").split()).rstrip(".")
