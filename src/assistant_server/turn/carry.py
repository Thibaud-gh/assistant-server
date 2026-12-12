"""`Carry`: a request cut short, continued as one sentence.

When more speech, or the wake word said again, cuts a request short (its answer not yet
settled or not yet spoken), what was heard is handed to the turn that follows (`keep`,
through Assistant.keep_unfinished, with the actions already begun for it). That turn
joins what it hears to the first part (`join`, `join_second`) so that both are planned
as one sentence, unless the wake word and a lone "stop" start afresh, or a lone "no"
takes the request back (`drop_on_stop`).
An interruption of a reply being spoken is a new request, not a continuation
(`unfinished` says which).

Carry belongs to one SpeculativeTurn; the first part itself is the turn's `carry`
({"text", "second", "done", "reason", "owner", "at"}).
"""

import time

from . import limits
from .text import join_request, only_no


class Carry:
    def __init__(self, turn):
        self.turn = turn

    def join(self, data):
        """A recogniser's result with the first part in front of its words."""
        turn = self.turn
        head, wake = turn.carry["text"], turn.assistant.wake_word
        return dict(
            data,
            text=join_request(head, data["text"], wake),
            full_text=join_request(head, data.get("full_text", data["text"]), wake),
            **(
                {"alternatives": [join_request(head, alt, wake) for alt in data["alternatives"]]}
                if data.get("alternatives")
                else {}
            ),
        )

    def join_second(self, text):
        """The second recogniser's text with its hearing of the first part in front."""
        turn = self.turn
        return join_request(turn.carry.get("second") or turn.carry["text"], text, turn.assistant.wake_word)

    def drop_on_stop(self, data):
        """The wake word said again and then a lone "stop" ends the unfinished request
        instead of continuing it: the first part is dropped and "stop" is the whole
        request (a speaker who says the wake word and "stop" wants to start afresh, not
        to have "stop" joined to what came before). A lone "no" ("No. No.") takes the
        request back: the first part is dropped and the turn ends in silence, as after a
        "stop" with nothing to stop (`taken_back`, Router.route). Not when the first part
        already created something (a timer): the planner is told and corrects it, as for
        any continuation."""
        turn = self.turn
        proposed = turn.waiting and data.get("endpoint_revision") == turn.revision
        text = data.get("full_text", data["text"])
        if (
            turn.carry.get("reason") != "new_wake"
            or not (proposed or data["final"])
            or any(a["action"] not in turn.assistant.immediate_actions for a in turn.carry.get("done", []))
        ):
            return
        if turn.assistant.only_stop(text):
            reason = "lone_stop"
        elif only_no(text):
            reason = "lone_no"
            turn.taken_back = True
        else:
            return
        turn.mark("carry.dropped", reason=reason, first_part=turn.carry["text"][:200])
        turn.carry = None
        turn.latest_text = ""
        turn.second_text = turn.second_tail

    def unfinished(self, reason):
        """(text, plan) a cancel for `reason` would hand to the next turn, or None: an
        interruption of a reply being spoken is a new request, not a continuation."""
        turn = self.turn
        if reason not in {"speech_barge_in", "new_wake"} or turn.cancelled.is_set() or turn.finished.is_set():
            return None
        child = turn.active
        if turn.accepted is None and turn.audio_end is None:
            # Still listening, or waiting to see whether the speaker goes on.
            if reason != "new_wake":
                return None
            text, child = turn.latest_text, None
        elif child is not None and not child.cancelled.is_set() and not child.finished.is_set():
            unsettled = child.early and time.perf_counter() < (child.settle_at or 0) + limits.CARRY_GRACE_S
            unanswered = reason == "new_wake" and not child.final_speech_started
            if not (unsettled or unanswered):
                # The reply was being spoken: this is an interruption, a new request.
                return None
            text = turn.candidate_text
        else:
            return None
        return (text, child) if text.strip() else None

    def keep(self, reason):
        """More speech, or the wake word again, cut this request short: hand what was
        heard to the turn that follows, so both parts are planned as one sentence."""
        turn = self.turn
        found = self.unfinished(reason)
        if found is None:
            return
        text, child = found
        done = []
        if child is not None:
            # Including an action sent a moment ago and not yet acknowledged.
            done = turn.assistant.history_actions(child.actions_begun)
            child.carried = True
        turn.carried = True
        turn.mark("carry.saved", reason=reason, done=[a["action"] for a in done])
        turn.assistant.keep_unfinished(
            {
                "text": text,
                "second": turn.second_text,
                "done": done,
                "reason": reason,
                "owner": turn.owner,
                "at": time.monotonic(),
            }
        )
