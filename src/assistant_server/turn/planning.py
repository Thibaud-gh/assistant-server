"""`Planning`: from a transcript to a plan ready to be committed (`Answer`).

In order: the device's state is read (AssistantTurn.read_context) and the request's own
notes added for the planner (other hearings, the first part of a continued sentence, how
the capture began); the request is routed (`Router`); the plan is made by the first of
- the integration's own plan (Lane.plan), or "close" said to an open saved skill;
- a lone "stop" in the builder or a lone "no" taking a request back (silence), or the
  assistant's own reply heard back;
- a rule's actions with its short confirmation;
- what the open hand-written skill's listener took (`heard`): to its page, silently;
- the planner (Assistant.ask), or one of its fixed tools (clock, weather, thanks,
  repeat), with an effort chosen for it and the second recogniser's hearing when it
  differs;
then checked (a saved skill's actions against its revision, one screen per plan, the
integration's check_plan) and kept as the last reply planned.

Planning reads and writes the turn it is made with: its metrics, its route (fast or the
planner's) and what the speculative turn watches while the plan is made (cloud_pending,
second_sent).
"""

from __future__ import annotations

from dataclasses import dataclass
import time

from ..planner.contract import Cancelled, capture_state
from ..skills.routing import close_request, is_action as custom_action
from .commit import DONE, Commit
from .listening import SkillListening
from .router import Router
from .text import second_view


@dataclass
class Answer:
    """A plan on its way to being said: the request, the state it was planned in, whether it
    was a saved skill's, the plan, and when it was ready and committed (perf_counter).
    rule_answer: a rule's (it may be committed before the transcript is confirmed).
    failed: an action was not confirmed; held: actions waiting for the request to settle;
    line: its words' audio, made while its actions run (Reply.prepare)."""

    text: str
    state: dict
    custom: bool
    plan: dict
    ready_at: float
    rule_answer: bool
    committed_at: float | None = None
    failed: bool = False
    held: dict | None = None
    line: object = None


class Planning:
    def __init__(self, turn):
        self.turn = turn

    def make(self, text):
        """The plan for `text`, checked and ready (raises Cancelled when the turn is cut)."""
        turn = self.turn
        turn.mark("plan.start", text=text[:200])
        if getattr(turn, "taken_ending", False):
            return self.taken(text)
        state = turn.read_context()
        turn.mark("context.ready", prefetched=bool(turn.metrics.get("context_prefetched")))
        self.notes(state)
        routing = self.route(text, state)
        if turn.cancelled.is_set():
            raise Cancelled()
        plan = self.plan(text, state, routing)
        plan = self.check(plan, text, state, routing.custom)
        return self.ready(plan, text, state, routing.custom)

    def notes(self, state):
        """What the planner is told about the request itself."""
        turn = self.turn
        if turn.asr_alternatives:
            state["asr_alternatives"] = list(turn.asr_alternatives)
        if turn.carry:
            # The planner sees one sentence, and what was already done for its first part.
            state["request_continued"] = {
                "first_part": turn.carry["text"][:600],
                "how": (
                    "the wake word was said again mid-request"
                    if turn.carry.get("reason") == "new_wake"
                    else "the user kept talking after a pause"
                ),
                **({"already_done": turn.carry["done"]} if turn.carry.get("done") else {}),
            }
        done = self.done_for_mishearing()
        if done:
            state["request_corrected"] = {
                "first_heard": turn.corrects.request_text[:600],
                "already_done": done,
            }
        # How the capture began and whether the device's capture limit ended it.
        whole = turn.root or turn
        state["capture"] = capture_state(
            whole.capture_source,
            whole.audio_end - whole.started if whole.audio_end else None,
            turn.assistant.capture_limit_s,
        )

    def done_for_mishearing(self):
        """What the device did for the early answer this attempt corrects (AssistantTurn.corrects):
        that attempt has ended when this one plans, so its results are known."""
        corrects = getattr(self.turn, "corrects", None)
        return [
            {"action": a["action"], "arguments": a["arguments"]}
            for a in (corrects.action_records if corrects is not None else [])
            if a["status"] in DONE
        ]

    def route(self, text, state):
        """Where the request goes (Router), with the integration's claim on it, reported."""
        turn, assistant = self.turn, self.turn.assistant
        custom = bool(state.get("_custom_skill_request"))
        lane = assistant.lane(turn, text, state, custom)
        label = "Custom skill" if custom else lane.label
        turn.signal(
            "nlu",
            (
                label + " · direct to " + getattr(assistant.planner, "fallback_label", assistant.label)
                if label
                else "Fast intent check"
            ),
            state="active",
        )
        routing = Router(assistant).route(
            text,
            state,
            lane,
            custom,
            alternatives=turn.asr_alternatives,
            carry=turn.carry,
            taken_back=turn.taken_back,
        )
        decision = routing.decision
        turn.stopping = routing.stop is not None
        turn.metrics["fast_nlu_ms"] = decision.duration_ms
        turn.signal(
            "nlu",
            "Direct command" if decision.actions else "Needs " + assistant.label,
            duration_ms=decision.duration_ms,
        )
        return routing

    def plan(self, text, state, routing):
        """The plan for a routed request (not yet checked)."""
        turn, assistant = self.turn, self.turn.assistant
        lane, custom, stop, decision = routing.lane, routing.custom, routing.stop, routing.decision
        if lane.plan is not None:
            # Made by the integration without the planner (closing its screen, say).
            turn.route = assistant.planner_route
            turn.metrics["planner"] = lane.planner
            if lane.note:
                turn.signal("planner", lane.note, duration_ms=0)
            return lane.plan
        if custom and state["custom_skill"]["status"] != "closed" and close_request(text):
            turn.route = assistant.planner_route
            plan = {
                "speech": "Okay, closed.",
                "actions": [
                    {
                        "action": "skill.close",
                        "arguments": {"expected_revision": state["custom_skill"]["revision"]},
                    }
                ],
            }
            turn.metrics["planner"] = "custom_skill.close"
            return plan
        if stop is not None and not stop:
            # "Stop" while a skill is being built, or a lone "no" that took a request back
            # (Router.route): the assistant stops talking, nothing else.
            turn.route = "fast"
            turn.mark("rule.match", actions=[])
            turn.rule_check = ([], state)
            turn.metrics["planner"] = "stop.quiet"
            return {"speech": "", "actions": []}
        echo = Commit(turn).own_echo(text)
        if echo is not None:
            # The assistant's own reply coming back: known now, so nothing waits for a
            # planner. The check at commit decides what is said and done.
            turn.route = "fast"
            turn.metrics["planner"] = "echo.early"
            return {"speech": echo[0] if echo[1] else "", "actions": [], "memory_updates": []}
        if decision.actions:
            return self.rule_plan(decision.actions, state, text)
        heard = self.heard(text, state)
        if heard is not None:
            return heard
        return self.ask(text, state, lane, custom)

    def heard(self, text, state):
        """What the open hand-written skill's listener took (turn.listening, skills.listeners):
        the first value taken in the request, from a streaming hearing or from these words,
        has gone to the skill's page; the turn ends in silence and the device listens on.
        Every later attempt of the same request is silent too: the page has its answer.
        None when the listener took nothing, and the request is planned as usual."""
        turn = self.turn
        whole = turn.root or turn
        listening = getattr(whole, "listening", None)
        if listening is None:
            listening = whole.listening = SkillListening(whole)
        if listening.taken() is None:
            if (state.get("custom_skill") or {}).get("status") != "open":
                return None
            if (
                listening.hear(text, getattr(turn.assistant, "primary_asr", None), True, True, ends=False)
                is None
            ):
                return None
        turn.route = "fast"
        # No settling (Reply.speak): what is said next is the next answer, never more of this one.
        turn.heard_only = True
        turn.rule_check = ([], state)
        turn.metrics["planner"] = "skill.heard"
        return {"speech": "", "actions": []}

    def taken(self, text):
        """The silent ending of a request whose value the skill's listener took
        (SpeculativeTurn.value_taken): no state read, no rule, no planner; nothing is said."""
        turn = self.turn
        turn.route = "fast"
        turn.heard_only = True
        turn.rule_check = ([], {})
        turn.metrics["planner"] = "skill.heard"
        return self.ready({"speech": "", "actions": []}, text, {}, False)

    def rule_plan(self, actions, state, text):
        """A rule's actions and its short confirmation of `text`."""
        turn = self.turn
        turn.route = "fast"
        turn.mark("rule.match", actions=[a["action"] for a in actions])
        turn.rule_check = (actions, state)
        # After a lone "stop" nothing is said (and the assistant does not listen on).
        speech = "" if turn.stopping else turn.assistant.rule_reply(actions, state, text)
        done = [
            {"action": a["action"], "arguments": a.get("arguments", {})}
            for a in (turn.carry or {}).get("done", [])
        ]
        repeated = [{"action": a["action"], "arguments": a.get("arguments", {})} for a in actions] in [
            d for d in (done, self.done_for_mishearing()) if d
        ]
        # Already carried out for the first part of this sentence, or for other words heard
        # for the same request: confirm, do not repeat.
        return {"actions": [] if repeated else actions, "speech": speech}

    def ask(self, text, state, lane, custom):
        """The planner's plan, or a fixed tool's answer (Assistant.ask decides which)."""
        turn, assistant = self.turn, self.turn.assistant
        effort = None
        fixed_tool = assistant.rule_route(text, state) if lane.fixed_tools else None
        if fixed_tool not in ("weather", "clock", "thanks", "repeat"):
            fixed_tool = None
        if fixed_tool is None and turn.root is not None and not turn.asr_alternatives:
            # The planner in the cloud will take a second or more: ask the
            # recogniser now, beside it, whether it is unsure of a word.
            turn.root.confirmation.ask_doubts(turn)
        if fixed_tool:
            turn.metrics.update(
                effort_router_skipped="fixed_tool_route",
                fixed_tool_route=fixed_tool,
                effort_router_ms=0,
            )
        if lane.effort_routing and not fixed_tool:
            effort = assistant.choose_effort(turn, text, state)
        turn.route = assistant.planner_route
        turn.signal(
            "planner",
            (fixed_tool.title() + " · direct tool" if fixed_tool else assistant.label + " thinking"),
            state="active",
        )
        if not fixed_tool:
            with (turn.root or turn).lock:
                if turn.cancelled.is_set():
                    raise Cancelled()
                other = self.second_opinion(text)
                # From here a different second hearing restarts the plan.
                turn.second_sent = other
                turn.cloud_pending = True
            if other:
                # Two recognisers disagreed: the planner weighs both hearings.
                state["asr_second_hearing"] = other
                turn.metrics["asr_second_hearing"] = other[:300]
            turn.mark("planner.start", second_hearing=bool(other))
            # Understood, and it will take seconds: a draft or picture on screen says so.
            turn.record.working_sign(True)
        else:
            turn.mark("rule.match", tool=fixed_tool)
            if fixed_tool in ("clock", "weather"):
                # Nothing to carry out: the answer given at once stands when the
                # final transcript is the same, unless another hearing is a command.
                turn.rule_check = ([], state)
        try:
            plan, timing = assistant.ask(
                text,
                state,
                turn.cancelled,
                progress=self.progress,
                effort=effort,
                # Writing a skill's screen is a long answer.
                **({"timeout": 120} if custom else {}),
            )
        finally:
            turn.cloud_pending = False
        turn.mark(
            "planner.ready",
            planner=timing.get("planner"),
            took_ms=timing.get("planner_total_ms"),
            first_token_ms=timing.get("planner_first_token_ms"),
            prestarted=timing.get("claude_prewarmed"),
            process_age_ms=timing.get("claude_process_age_ms"),
        )
        if turn.progress_voice:
            turn.progress_voice.final_ready.set()
        turn.metrics.update(assistant.planner_data(turn, timing))
        planner = timing.get("planner", "")
        planner_label = assistant.planner_label(planner) or assistant.label
        turn.signal("planner", planner_label + " plan ready", duration_ms=timing["planner_total_ms"])
        # What to save is the planner's judgement (a fact mentioned inside another
        # request, "from now on ..."): no keyword in the request is required.
        return assistant.validate_plan(plan)

    def second_opinion(self, text):
        """What the second ASR has heard so far, when it materially differs from `text` (else None).

        No waiting: the streaming recogniser trails speech by up to ~0.4 s, so
        the plan starts on what is known now and the turn restarts it if a
        different hearing arrives shortly after (SpeculativeTurn.second_hearing).
        """
        turn = self.turn
        source = turn.second_source or turn
        if len(turn.assistant.asr_models) < 2:
            return None
        settled = getattr(source, "settled_second", None)
        return second_view(text, settled() if callable(settled) else source.second_text)

    def progress(self, event, **kw):
        """The planner's progress (its tools, effort, first token) as the turn's progress lines."""
        turn, assistant = self.turn, self.turn.assistant
        if event == "planner.tool":
            state = kw.pop("state", "active")
            name = kw.get("tool_name", "Tool")
            if state != "active":
                turn.tool_uses.append(dict(kw, state=state))
            turn.signal("tool", name, state=state, **kw)
            return
        if event == "planner.commentary":
            if turn.progress_voice:
                turn.progress_voice.submit(kw.get("text", ""))
            return
        label = kw.pop("planner_label", assistant.label)
        if kw.get("effort") == "none":
            kw.pop("effort")
            turn.signal("planner", label + " · local planning", state="active", **kw)
            return
        turn.signal(
            "planner",
            (
                label + " · " + assistant.catalog_label
                if kw.pop("catalog", False)
                else (
                    label + " · " + kw.pop("effort") + " reasoning"
                    if "effort" in kw
                    else label + " first token"
                )
            ),
            state="active",
            **kw,
        )

    def check(self, plan, text, state, custom):
        """A plan the device can carry out: a saved skill's actions only with saved skills and
        against the revision planned from, one screen at most, and the integration's check."""
        turn = self.turn
        skill_actions = [a for a in plan["actions"] if custom_action(a["action"])]
        if skill_actions and not (custom or state.get("_custom_skills_available")):
            raise ValueError("Custom skill action without any saved skill")
        if any(
            a["arguments"]["expected_revision"] != state["custom_skill"]["revision"] for a in skill_actions
        ):
            raise ValueError("Stale custom skill plan")
        from ..skills.routing import one_screen

        plan = one_screen(plan, state.get("custom_skill"))
        if skill_actions:
            turn.metrics["custom_skill_actions"] = [a["action"] for a in skill_actions]
        return turn.assistant.check_plan(turn, plan, text, state)

    def ready(self, plan, text, state, custom):
        """The checked plan, kept as the last reply planned and reported ready."""
        turn, assistant = self.turn, self.turn.assistant
        turn.planned_speech = plan.get("speech", "")
        # The whole reply as planned (history keeps 400 characters): its own echo may
        # need it said again in full, in the same voice (own_echo).
        with assistant.history_lock:
            said = [r for r in assistant.said if r["owner"] != turn.owner]
            assistant.said = said[-1:] + [
                {
                    "owner": turn.owner,
                    "speech": turn.planned_speech,
                    "voice": plan.get("voice"),
                    "follow_up": bool(plan.get("follow_up")),
                }
            ]
        ready_at = time.perf_counter()
        turn.mark(
            "plan.ready",
            route=turn.route,
            planner=turn.metrics.get("planner"),
            observed={
                "speech": plan.get("speech", ""),
                "actions": [{"action": a["action"], "arguments": a["arguments"]} for a in plan["actions"]],
                "follow_up": bool(plan.get("follow_up")),
                "voice": plan.get("voice"),
                "memory_updates": len(plan.get("memory_updates") or []),
            },
        )
        # A rule's answer does not wait for the transcript to be confirmed:
        # the capture is committed and the answer spoken at once.
        rule_answer = turn.route == "fast" or turn.metrics.get("planner") in assistant.rule_planners
        if rule_answer and plan.get("speech") and not plan.get("voice"):
            # A saved preference can give rule answers a delivery.
            styled = assistant.rule_voice(state)
            if styled:
                plan = {**plan, "voice": styled}
        return Answer(text, state, custom, plan, ready_at, rule_answer)
