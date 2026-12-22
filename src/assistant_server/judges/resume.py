"""A judge for sound that makes the assistant listen again after a request seemed finished.

The plan made at the first end of speech is kept. When more sound reopens the request, a
small separate model call is given the request as first heard and everything as heard
now, and answers one question: is there new information that makes the plan being
prepared wrong or incomplete? "ignore" goes back to the first plan at once, so a wrong
resume (background talk, the same request said again, "please") costs neither the answer
nor seconds; "continue" lets the longer request be planned as before. An answer that is
spoken never comes from this call.

The judge is also told which words of the hearing the recogniser itself was unsure of, when
it can tell (`doubt`): singing, a television or noise is written down as many unsure words
that make no sense together, while doubt about a sensible request is no reason to ignore it.

The judge is also told which words the recogniser itself was unsure of, when it knows
(`question(confidence=)`, `doubt`): singing or a television that reopens a request is
written down as many unsure words that make no sense, which the words alone do not show.
On recorded resumes this turned most such hearings into "ignore" and changed no verdict on
a real request; the doubt alone decides nothing.

A verdict takes about 0.7 s from a process started ahead (`Judge`). The turn uses this
module through `Assistant.judge_rules` (AFTER_S, ROUNDS, rule(first, now), question(...))
and `Assistant.make_judge()`. An integration rewords the prompt like the planner's texts
(assistant_server.wording) and sets NAMES to its wake word as the recogniser writes it.
"""

import json
import queue
import re
import time

from .. import wording

MODEL, EFFORT = "sonnet", "low"
# How long after a resume, with no end of speech, the words heard so far are judged.
AFTER_S = 3.0
# A verdict later than this is not waited for: the longer request is planned as before.
TIMEOUT_S = 4.0
# How often one stretch of sound without an end is judged before it is left alone.
ROUNDS = 4

# The rule it applies: "is there any new information that would make the ongoing plan
# invalid"; fillers like "please" keep the request valid. A first hearing that is only a
# fragment ("So.") or only the assistant's name, which the later hearing turns into a whole
# request, is the start of a sentence. A fact that changes the answer being prepared is new
# information even when it is not said to the assistant ("They are taking a taxi." after
# "When do we leave for our next appointment?").
PROMPT = """You help a voice assistant decide one thing.

A person spoke to the assistant and stopped. The assistant took what it had heard as the request and is preparing its answer to it. Then its microphones picked up more sound, and the speech recogniser was run again on everything heard so far. You get the request as first heard, everything as heard now, and whether the sound has stopped again.

The question: does what is heard now hold new information that makes the answer being prepared wrong or incomplete?
- "continue": yes. The new words add to the request or change it: more detail, the rest of an unfinished sentence, a correction, another instruction to the assistant. Also a fact the answer depends on (how they travel, who is coming, a time, a place, a number or quantity), even when it is not said to the assistant: an answer that left it out would be wrong or incomplete. Also when the first hearing was no request by itself (a fragment, a filler, only the assistant's name) and what is heard now is the whole sentence it was the start of. Also when the first hearing plainly stops in the middle of a sentence and the sound is still going on: the rest is coming.
- "ignore": no. The answer being prepared is still the right one. The same request said again, in the same or in other words; polite or filler words added to it ("please", "okay", the assistant's name); a stray word or noise; other people or a television talking, or the person talking to someone else, about something that does not change the answer.

The recogniser makes mistakes, and with more sound it may rewrite earlier words; compare meaning, not spelling. You may be told which words the recogniser itself was unsure of. Singing, a television, noise or talk across the room is often written down as unsure words that make no sense together. When many of the new words are unsure and they make no sense as something said to the assistant, they are most likely not speech to it: the answer being prepared stands, "ignore". Doubt alone is no reason to ignore: new words that make sense as part of the request still count, however unsure the recogniser was. A voice check may say whether the new sound resembles the person who made the request; it is often wrong for short sounds and for children, so use it as a hint only.

Give your best guess. Answer with one word, "continue" or "ignore", and nothing else."""


def words(text):
    return re.sub(r"[^a-z0-9' ]+", " ", (text or "").lower()).split()


def voice_hint(similarity, needed):
    """What the voice check said about the new sound, in words, or None."""
    if similarity is None or not needed:
        return None
    if similarity >= needed + 0.1:
        return "resembles the person who made the request"
    if similarity >= needed:
        return "resembles the person who made the request, weakly"
    if similarity >= needed - 0.1:
        return "does not quite resemble the person who made the request"
    return "does not resemble the person who made the request"


def question(first, now, seconds, voice, ended=True, confidence=None):
    """The judge's question. `confidence`: how likely the recogniser found each word of `now`
    (now.split(); None for a word it cannot tell), when known; without it the question is
    the same as before the recogniser's doubt was told."""
    lines = [
        "Request as first heard: " + json.dumps(first),
        "Everything as heard now, %.0f seconds after the new sound started: %s"
        % (max(1, seconds), json.dumps(now)),
        "The speaker has stopped again." if ended else "The sound is still going on.",
    ]
    if voice:
        lines.append("Voice check: the new sound " + voice + ".")
    if confidence is not None:
        lines.append(doubt(now, confidence))
    return "\n".join(lines)


# A word the recogniser found less likely than this is told to the judge as unsure.
UNSURE = 0.5


def doubt(now, confidence):
    """The recogniser's doubt about `now`, in words: how many of its words it was unsure of,
    and the hearing with each of them marked."""
    said = now.split()
    unsure = [p is not None and p < UNSURE for p in confidence]
    known = sum(p is not None for p in confidence)
    if len(confidence) != len(said) or not known:
        raise ValueError("one probability or None per word")
    if not any(unsure):
        return "Speech recogniser: sure of all %d words it can tell about." % known
    marked = " ".join("[%s]" % word if flag else word for word, flag in zip(said, unsure))
    return "Speech recogniser: unsure of %d of the %d words it can tell about, in [brackets]: %s" % (
        sum(unsure),
        known,
        json.dumps(marked),
    )


# What code decides before the judge is asked ("deterministic first"): a first hearing that
# is only the assistant's name, a hesitation or no English word ("Um.", "的。") is no
# request, so whatever comes next is: "continue" without asking. Yes and no are not
# hesitations: they answer the assistant's questions.
# The assistant's name as the recogniser writes it (its wake word and its mishearings):
# set by the integration.
NAMES = frozenset()
HESITATIONS = frozenset("um umm uh uhh uhm er erm hmm hm mm mmm mhm ah ahh oh ooh eh huh so well hey".split())


def nothing_said(text):
    """Only the assistant's name, hesitations, or no English word at all."""
    return all(word in NAMES or word in HESITATIONS for word in words(text))


def rule(first, now):
    """What code decides before the judge: (verdict or None, why). A verdict from here is
    final; with None the judge is asked."""
    if nothing_said(first):
        return "continue", "first_heard_nothing"
    return None, None


def command(model=MODEL, effort=EFFORT, prompt=None):
    from ..planner.claude_process import claude_executable

    return [
        claude_executable() or "claude", "-p",
        "--model", model,
        "--effort", effort,
        "--no-session-persistence",
        "--setting-sources", "project",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--tools", "",
        "--system-prompt", prompt or wording.apply(PROMPT),
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--verbose",
    ]  # fmt: skip


def verdict_of(text):
    said = words(text)
    return said[0] if said and said[0] in ("continue", "ignore") else "unclear"


class Judge:
    """One question to one fresh process. Start it ahead of its question: asked as it starts,
    a process answered 0.6 to 0.8 s later than one 1.5 s old (12 Dec 2026, a busy desktop),
    and TIMEOUT_S counts from the question. `directory`: its working
    folder (Config.judge by default); `prompt`: another than PROMPT (the barge-in judge's own)."""

    def __init__(self, directory=None, effort=EFFORT, prompt=None, model=MODEL):
        from ..planner.claude_process import Worker, planner_cwd

        if directory is None:
            from ..config import current

            directory = current().judge
        self.worker = Worker(command(model, effort, prompt), planner_cwd(directory), ("judge",))
        self.started = time.monotonic()
        # The CLI's last "result" event (its own and the API's durations, the tokens): tests read it.
        self.result = None

    def ask(self, text, timeout=TIMEOUT_S):
        """(verdict, milliseconds). Raises TimeoutError or RuntimeError; always ends the process."""
        started = time.perf_counter()
        try:
            self.worker.send(text)
            deadline = time.monotonic() + timeout
            while True:
                try:
                    event = self.worker.events.get(timeout=max(0.01, deadline - time.monotonic()))
                except queue.Empty:
                    raise TimeoutError("no verdict in %.1f s" % timeout)
                kind = event.get("type")
                if kind == "transport_closed":
                    raise RuntimeError("Claude CLI exited: " + " ".join(self.worker.stderr)[-200:])
                if kind == "result":
                    self.result = event
                    if event.get("is_error") or event.get("subtype") != "success":
                        raise RuntimeError("Judge failed: " + str(event.get("result"))[:200])
                    return verdict_of(event.get("result")), round((time.perf_counter() - started) * 1000)
                if time.monotonic() > deadline:
                    raise TimeoutError("no verdict in %.1f s" % timeout)
        finally:
            self.close()

    def close(self):
        self.worker.finish(kill=True)
