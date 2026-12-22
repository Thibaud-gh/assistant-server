"""`Commit`: from a ready plan to carried out.

In order: the plan waits at the turn's gate (a speculative attempt is committed by its
turn: at once for a rule's answer, `on_early`, or once its words are confirmed,
`on_ready`) and for a barge-in judge's verdict; then a capture that is two people talking
to each other, or the assistant's finished reply coming back, is ignored; a reply cut by
its own echo is said again; the actions are carried out (with an early answer, those
that create something wait for the request to settle, beside the spoken confirmation; a
rule's line is synthesised while they run);
the saved skills are told how the exchange went; and the memory updates are applied.

Commit reads and writes the turn it is made with; what it decides about the answer
(the plan as it will be said, whether an action failed, the held actions) goes on the
`Answer`.
"""

import threading
import time

from ..memory.lists import MemoryFull
from ..planner.contract import Cancelled
from ..skills.routing import building_request
from .reply import Reply
from .text import echo_of

# Below this likeness the voice is not the assistant's: measured, the users' follow-ups
# and interruptions scored at most 0.21 against its voice, its own echo 0.23 to 0.46.
OWN_VOICE = 0.22
# What a device says of an action it has carried out or begun.
DONE = frozenset({"accepted", "requested", "completed"})


class Commit:
    def __init__(self, turn):
        self.turn = turn

    def carry_out(self, answer):
        """Commit `answer` and carry it out. False when the capture is not a request after
        all (people talking to each other, the assistant's own voice): nothing is said."""
        turn = self.turn
        self.wait_for_gate(answer)
        answer.committed_at = time.perf_counter()
        turn.mark("commit", early=turn.early)
        if turn.cancelled.is_set():
            raise Cancelled()
        if self.ignored():
            return False
        self.repeat_after_echo(answer)
        for feature in turn.assistant.features:
            feature.committed(turn, answer.plan)
        turn.metrics["plan_ready_to_commit_ms"] = round((answer.committed_at - answer.ready_at) * 1000, 2)
        # With an early answer, actions that create something wait until the
        # request has settled; they run beside the spoken confirmation.
        if turn.early and any(
            a["action"] not in turn.assistant.immediate_actions for a in answer.plan["actions"]
        ):
            answer.held = self.hold(answer)
        else:
            # A rule's line does not wait for the device: it is synthesised meanwhile and
            # played once the actions are confirmed (Reply.prepare).
            answer.line = Reply(turn).prepare(answer)
            try:
                answer.failed = not self.apply_actions(answer.plan["actions"])
            except BaseException:
                if answer.line is not None:
                    answer.line.drop()
                raise
        self.note_skills(answer)
        if not answer.failed and answer.plan.get("memory_updates"):
            self.save_memories(answer)
        return True

    def wait_for_gate(self, answer):
        """Until the turn commits this plan (at once without a gate)."""
        turn = self.turn
        if (
            answer.rule_answer
            and turn.on_early
            and turn.commit is not None
            and not turn.commit.is_set()
            and not turn.asr_alternatives
        ):
            turn.on_early(turn)
        elif turn.on_ready:
            turn.on_ready(turn)
        if turn.commit is None:
            return
        if not turn.commit.is_set():
            turn.signal("commit", "Answer ready · waiting for speech to finish", state="active")
        while not turn.commit.wait(0.05):
            if turn.cancelled.is_set():
                raise Cancelled()
        if turn.cancelled.is_set():
            raise Cancelled()
        turn.wait_barge()
        turn.signal(
            "commit",
            (
                "Answering now · still listening for more"
                if turn.early
                else (
                    "Answer ready · responding now"
                    if turn.metrics.get("ready_response")
                    else "Speech finished · applying reply"
                )
            ),
            # The device shows "still listening" until the request settles.
            **({"listening_for_more": True} if turn.early else {}),
        )

    def ignored(self):
        """Whether the capture is not a request: reported, and the turn ends in silence."""
        turn = self.turn
        if getattr(turn, "taken_ending", False):
            # The skill's page already has the value: nothing more to decide about the words.
            self.echo = None
            return False
        if self.cross_talk():
            # Said without the wake word, and two people talking to each other:
            # not a request. Nothing is done or said and listening ends (such talk
            # is not supported, so it is left alone).
            turn.mark("cross_talk.ignored")
            turn.signal("done", "Two people talking · ignored", route=turn.route, metrics=turn.metrics)
            # The device may show a moment that it heard, but took it as people talking.
            show = getattr(turn.session, "show_ignored", None)
            if callable(show):
                show(turn.owner, "cross_talk")
            turn.review_outcome("interrupted", ignored="cross_talk")
            return True
        self.echo = self.own_echo(turn.request_text)
        if self.echo and not self.echo[1]:
            # The finished reply came back in the window after it: not a request;
            # nothing is done or said.
            turn.mark("echo.ignored", heard=turn.request_text[:80], repeated=False)
            turn.signal("done", "Own voice · ignored", route=turn.route, metrics=turn.metrics)
            turn.review_outcome("interrupted", ignored="own_echo")
            return True
        return False

    def repeat_after_echo(self, answer):
        """Heard over the reply, and only the reply's own words: the assistant's own voice
        came back through the microphone and cut it off (a "Your next." once skipped a
        song). Nothing is done; the reply is said again, and what the integration wants
        carried out again is (Assistant.redo_after_echo)."""
        turn, echo = self.turn, self.echo
        if not echo:
            return
        redo = [{"action": a["action"], "arguments": a["arguments"]} for a in echo[2]]
        turn.mark(
            "echo.ignored",
            heard=turn.request_text[:80],
            repeated=True,
            redone=[a["action"] for a in redo],
        )
        turn.metrics["planner"] = "echo.repeat"
        plan = {**answer.plan, "speech": echo[0], "actions": redo, "memory_updates": []}
        # Said again as it was planned: in full, same voice, same follow-up.
        with turn.assistant.history_lock:
            before = [r for r in turn.assistant.said if r["owner"] != turn.owner]
        if before and before[-1]["speech"].startswith(echo[0].rstrip(".… ")[:300]):
            plan["speech"] = before[-1]["speech"]
            plan["follow_up"] = before[-1]["follow_up"]
            plan.pop("voice", None)
            if before[-1]["voice"]:
                plan["voice"] = before[-1]["voice"]
        turn.planned_speech = plan["speech"]
        answer.plan = plan

    def hold(self, answer):
        """Carry the actions out once the request has settled, beside the reply. Returns the
        holder the reply waits on: ok, cancelled, error, thread."""
        turn, actions = self.turn, answer.plan["actions"]
        held = {"ok": True}

        def later():
            try:
                turn.wait_settled()
                held["ok"] = self.apply_actions(actions)
            except Cancelled:
                held["cancelled"] = True
            except Exception as error:
                held["ok"] = False
                held["error"] = type(error).__name__

        held["thread"] = threading.Thread(target=later, name="assistant-held-actions", daemon=True)
        held["thread"].start()
        return held

    def apply_actions(self, actions):
        """Carry the plan's actions out in order. False when the device did not confirm one."""
        turn = self.turn
        started = time.perf_counter()
        okay = True
        for index, action in enumerate(actions):
            turn.signal("device", "Applying " + action["action"], state="active")
            turn.mark("action.start", action=action["action"])
            turn.actions_begun.append({"action": action["action"], "arguments": action["arguments"]})
            result = turn.dispatch(action["action"], action["arguments"], index)
            result = turn.assistant.retry_action(turn, action, index, result)
            turn.mark("action.done", action=action["action"], status=result.get("status"))
            if result.get("status") not in DONE:
                okay = False
                break
            feature = turn.assistant.feature_of(action["action"])
            if feature:
                feature.applied(turn, action["action"], action["arguments"], result)
        turn.metrics["device_actions_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return okay

    def note_skills(self, answer):
        """What the saved skills keep from this exchange (when nothing failed)."""
        turn, plan = self.turn, answer.plan
        if answer.failed:
            return
        skills = turn.assistant.custom_skills
        if not answer.custom:
            # "Your chart is saved" -> the next "open" / "yes" means that skill.
            skills.note_reply(plan.get("speech", ""))
            return
        # A question keeps the next reply in the lane even before a draft
        # exists; an open or building skill is engaged by its own state.
        # Leaving the builder for another request ends it: what is said next
        # is not about a skill.
        left = any(a["action"] == "skill.close" for a in plan["actions"])
        skills.note_turn(
            not left and (bool(plan.get("follow_up")) or plan.get("speech", "").rstrip().endswith("?")),
            building=building_request(answer.text, answer.state),
        )

    def save_memories(self, answer):
        """Apply the plan's memory updates. A full list replaces the reply (it said "saving
        ..."); what was saved, changed or removed is reported and kept for the history."""
        turn, assistant = self.turn, self.turn.assistant
        if turn.cancelled.is_set():
            raise Cancelled()
        if not assistant.memory:
            raise RuntimeError("Preference storage unavailable")
        updates = answer.plan["memory_updates"]
        try:
            people = turn.people()
            if people:
                assistant.memory.apply(updates, people=people)
            else:
                assistant.memory.apply(updates)
        except MemoryFull as full:
            # The reply says "saving ...": it must not be spoken.
            plan = {
                **answer.plan,
                "speech": "I couldn't save that: my list of "
                + ("memories" if full.kind == "memory" else "preferences")
                + " is full. Ask me to forget one first.",
            }
            plan.pop("voice", None)
            answer.plan = plan
            turn.mark("memory.full", kind=full.kind)
            return
        changes = list(getattr(assistant.memory, "last_changes", []))
        # What this turn saved, changed or removed, for the history entry.
        turn.memory_changes = [{k: c[k] for k in ("change", "kind", "key")} for c in changes]
        assistant.forgotten(changes)
        turn.mark(
            "memory.saved",
            changes=[c["change"] + ":" + c["kind"] + ":" + c["key"] for c in changes],
            # Set when the voice of quick answers changed ("normal": back to usual).
            quick_voice=getattr(assistant.memory, "last_quick_voice", None),
        )
        turn.signal("memory", "Memory saved")
        # The device names exactly what was stored, whatever the reply says.
        notify = getattr(turn.session, "memory_changed", None)
        if callable(notify) and changes:
            notify(changes, turn.owner)

    def own_echo(self, text):
        """(the reply, interrupted, actions to redo) when this capture, without the wake word, is only the
        assistant's own reply coming back through the microphone; otherwise None.

        Over a reply that it cut short: the reply's first words, or a close match with the
        assistant's voice. In the window after a reply: a close match with its voice."""
        turn, assistant = self.turn, self.turn.assistant
        if turn.capture_source not in ("bargein", "followup", "interactive"):
            return None
        with assistant.history_lock:
            last = assistant.history[-1] if assistant.history else None
        if not last or time.time() - float(last.get("at") or 0) > 60:
            return None
        reply = str(last.get("reply") or "")
        interrupted = "interrupted" in str(last.get("reply_status", ""))
        if turn.capture_source == "bargein" and not interrupted:
            return None
        # Over a reply it cut: what the integration has carried out again (redo_after_echo).
        redo = [a for a in last.get("actions") or [] if interrupted and assistant.redo_after_echo(a)]
        # The reply's own first words, as it began them: no voice check needed ("Your next."
        # over "Your next appointment ..."). The same words further in, or a close match,
        # also need a voice like the assistant's: a request may share a word or two with it.
        if interrupted and echo_of(text, reply, start_by=3):
            return reply, True, redo
        if (interrupted and echo_of(text, reply)) or echo_of(text, reply, close=True):
            likeness = getattr(turn.session, "assistant_likeness", None)
            score = likeness() if callable(likeness) else None
            turn.metrics["assistant_likeness"] = None if score is None else round(score, 3)
            if score is not None and score >= OWN_VOICE:
                return reply, interrupted, redo
        return None

    def cross_talk(self):
        """A capture without the wake word whose voice changed person (SpeechEndpoint.cross_talk)."""
        turn = self.turn
        if turn.capture_source not in ("followup", "bargein"):
            return False
        check = getattr(turn.session, "cross_talk", None)
        try:
            return bool(callable(check) and check())
        except Exception:
            return False
