"""`Router`: where a request goes, before anything is planned.

Given the words, the device's state and what the integration claimed (`Lane`), the router
says whether a rule answers (its decision's actions) or the planner does (its decision's
reason), and what a lone "stop" does. It reads only the assistant's rules and its
settings (`lone_stop_actions`, `classify`, `commands_beside_skills`, `immediate_actions`):
nothing is sent, said or recorded, so the same request in the same state always goes
the same way.

In order: a lone "no" that took back the request it continued ends the turn in silence; a
lone "stop" is a rule everywhere; a request for a saved skill, or one an
integration claims, goes to the planner, except a device command said in full beside an
open skill; an unsure hearing keeps a rule only when every other hearing leads to the
same command; and the second part of a sentence whose first part already created
something goes to the planner, which is told what was done.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..rules import Decision
from .text import only_no


@dataclass
class Lane:
    """A feature's claim on a request before the rules see it (Feature.lane).

    reason: the request goes straight to the planner and the rules are skipped; the
    reason is recorded as the rules' decision. label: the progress label for it ("X ·
    direct to <planner>"). stop, fixed_tools: whether a lone "stop" and the
    rules' own answers (the time, say) still apply. plan: a plan made without the planner
    (planner: its name in the metrics, note: a progress label).
    """

    reason: str | None = None
    label: str | None = None
    stop: bool = True
    fixed_tools: bool = True
    plan: dict | None = None
    planner: str | None = None
    note: str | None = None

    def join(self, other):
        """This claim and a later feature's (or None): the first reason, label and plan stand,
        and a "stop" or the rules' own answers apply only when neither excludes them."""
        if other is None:
            return self
        made = self if self.plan is not None else other
        return Lane(
            reason=self.reason or other.reason,
            label=self.label or other.label,
            stop=self.stop and other.stop,
            fixed_tools=self.fixed_tools and other.fixed_tools,
            plan=made.plan,
            planner=made.planner,
            note=made.note,
        )


@dataclass
class Route:
    """Where a request goes. decision: the rules' (actions: a rule answers; reason: the
    planner does). stop: what a lone "stop" does (a list of actions, empty while a skill
    is built), or None when the request is not one. lane and custom: what it was routed
    with (the integration's claim; whether it is a request for a saved skill)."""

    decision: Decision
    stop: list | None
    lane: Lane
    custom: bool


class Router:
    def __init__(self, assistant):
        self.assistant = assistant

    def route(self, text, state, lane, custom, alternatives=(), carry=None, taken_back=False):
        """Where `text` goes. alternatives: other plausible hearings of it; carry: the
        first part of the sentence when the request continues one (its `done` actions);
        taken_back: the wake word and a lone "no" dropped that first part (Carry.drop_on_stop)."""
        assistant = self.assistant
        if taken_back and only_no(text):
            # Nothing is done or said, as after a "stop" with nothing to stop.
            return Route(Decision(reason="taken_back", duration_ms=0), [], Lane(), False)
        # A lone "stop" is a rule everywhere, a skill's screen included.
        stop = self.lone_stop(text, state) if lane.stop else None
        reason = "custom_skill" if custom else lane.reason
        decision = (
            Decision(stop, "complete_bare_stop", duration_ms=0)
            if stop is not None
            else (Decision(reason=reason, duration_ms=0) if reason else assistant.classify(text, state))
        )
        if stop is None and custom and (state.get("custom_skill") or {}).get("status") == "open":
            # A device command said in full ("Stop the music.", a volume, a timer) stays a
            # rule while a saved skill is open (Assistant.commands_beside_skills): planned,
            # it took 2-3 s with a game on screen. Not while one is built: the builder
            # reads every request.
            plain = {k: v for k, v in state.items() if k != "_custom_skill_request"}
            command = assistant.classify(text, plain)
            beside = tuple(assistant.commands_beside_skills)
            if (
                beside
                and command.actions
                and all(str(a.get("action", "")).startswith(beside) for a in command.actions)
            ):
                decision = command
        # Unsure transcript: keep the instant fast route only when every
        # alternative hearing leads to the same command ("Stop. Stop." vs
        # "Stop."). Otherwise ("fifteen" vs "fifty minutes") the planner decides.
        if stop is not None and alternatives:
            if any(self.lone_stop(alt, state) is None for alt in alternatives):
                decision = Decision(reason="asr_uncertain", duration_ms=0)
                stop = None
        elif decision.actions and alternatives:
            others = [assistant.classify(alt, state) for alt in alternatives]
            if any(other.actions != decision.actions for other in others):
                decision = Decision(reason="asr_uncertain", duration_ms=decision.duration_ms)
        immediate = assistant.immediate_actions
        if decision.actions and any(a["action"] not in immediate for a in (carry or {}).get("done", [])):
            # The first part of this sentence already created something (a
            # timer): a rule would create a second one. The planner is told
            # what was done and corrects it.
            decision = Decision(reason="continued_after_action", duration_ms=decision.duration_ms)
        return Route(decision, stop, lane, custom)

    def lone_stop(self, text, state):
        """What a lone "stop" does, or None when the request is anything else (it is also
        how the assistant is silenced when it woke up by mistake).

        What the device is doing is stopped (Assistant.lone_stop_actions: a ringing timer
        dismissed, playing music paused). Otherwise a saved skill on screen is closed, and
        while a skill is being built nothing happens beyond the assistant falling silent
        (an empty list). Whatever it did, it does not go on listening afterwards, except
        in the builder (`Reply.listen_after`).
        """
        found = self.assistant.lone_stop_actions(text, state)
        if found is None:
            return None
        actions, busy = found
        skill = state.get("custom_skill") or {}
        status = skill.get("status", "closed")
        if busy or status == "closed":
            return actions
        if status == "building":
            return []
        return [{"action": "skill.close", "arguments": {"expected_revision": skill["revision"]}}]
