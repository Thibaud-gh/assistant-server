"""`TurnRecord`: what a turn reports, and where.

Four outlets, each with its own reader:
- `signal`: a progress line for the device (`assistant.event`) and the log (`assistant.stage`);
- `mark`: a line in the turn's timeline (written once, as `assistant.timeline`, by
  `turn_over`), which the observers also get as an event (Assistant.observe);
- `working_sign`: the "working on it" sign on a draft or picture on screen;
- the history entry the planner reads back next time (`remember`, `remember_interrupted`).

The record belongs to one turn and reads the turn's own state (its lock, whether it is
cancelled, its session, its root) when it reports, so it says what the turn is at that
moment. A speculative attempt's timeline lines and sign go to its root turn's record.
"""

import time

# Observation (Assistant.observe): every line of a turn's timeline (`TurnRecord.mark`)
# is also an event for the observers, under its own name or under the public name below.
# The events with public names are the stable ones.
EVENT_NAMES = {
    "listening": "turn.listening",
    "endpoint.resumed": "resume.accepted",
    "rule.match": "rule.matched",
    "planner.start": "planner.started",
    "commit": "turn.committed",
    "action.start": "action.started",
    "memory.saved": "memory.changed",
    "tts.first_audio": "reply.started",
    "speech.end": "reply.ended",
    "unfinished.hold": "endpoint.held",
    "attempt": "attempt.started",
}


class TurnRecord:
    def __init__(self, turn):
        self.turn = turn
        # Every asynchronous step of the turn, with its time since listening started.
        # A speculative attempt writes into its root turn's timeline.
        self.timeline = []
        self.timeline_written = False
        # Progress lines sent so far (an attempt's lines go through its root's sink).
        self.sequence = 0
        # Whether the "working on it" sign is up (kept on the root turn's record).
        self.sign_shown = False
        # The exchange as the history keeps it, once added (by the answer or a cancel).
        self.history_entry = None

    @property
    def root(self):
        """The record of the whole turn: the root turn's for a speculative attempt."""
        return self.turn.root.record if self.turn.root is not None else self

    def signal(self, stage, label, state="complete", duration_ms=None, **extra):
        """A progress line: sent to the device and logged as `assistant.stage`. False when it
        was not sent (the turn is cancelled, or the device is gone)."""
        turn = self.turn
        with turn.lock:
            if turn.cancelled.is_set():
                return False
            if turn.signal_sink:
                return turn.signal_sink(stage, label, state=state, duration_ms=duration_ms, **extra)
            event = {
                "session": turn.owner,
                "sequence": self.sequence,
                "stage": stage,
                "label": label[: 800 if stage == "reply" else 160],
                "state": state,
                "elapsed_ms": round((time.perf_counter() - turn.started) * 1000, 2),
                **extra,
            }
            if duration_ms is not None:
                event["duration_ms"] = round(duration_ms, 2)
            self.sequence += 1
            try:
                sent = turn.session.event("assistant.event", event, owner=turn.owner, scope="asr")
                if sent and turn.recording:
                    turn.recording.pipeline_event(event)
            except OSError:
                turn.cancelled.set()
                return False
            turn.assistant.log(
                "assistant.stage",
                session=turn.owner,
                stage=stage,
                state=state,
                elapsed_ms=event["elapsed_ms"],
                duration_ms=event.get("duration_ms"),
            )
            return sent

    def mark(self, event, observed=None, name=None, **values):
        """One line in the turn's timeline: what happened and when (ms since listening started).
        Observers get it as an event named `name` or by EVENT_NAMES, with `observed`'s fields
        added: what the timeline leaves out (the words of a plan or a reply)."""
        root = self.root
        ms = round((time.perf_counter() - root.turn.started) * 1000, 1)
        root.timeline.append({"ms": ms, "event": event, **values})
        self.observe(name or EVENT_NAMES.get(event, event), ms=ms, **values, **(observed or {}))

    def observe(self, event, **fields):
        """An event for the assistant's observers only (Assistant.observe); nothing is logged."""
        emit = getattr(self.turn.assistant, "emit", None)
        if emit is not None:
            emit(event, turn_id=self.turn.owner, **fields)

    def working_sign(self, on):
        """Show or take away the "working on it" sign on the draft or picture on screen
        (skills.pages). It belongs to the whole turn: an attempt restarted while
        the speaker goes on leaves it up, so it does not flicker, and it goes when the
        reply starts, the turn fails or it is cancelled. Sent without an owner: after
        the wake word cut the turn, the device's capture is already the next one's."""
        turn, root = self.turn, self.root
        publish = getattr(turn.session, "skill_update", None)
        with root.turn.lock:
            if bool(on) == root.sign_shown or not publish:
                return
            if on and (turn.cancelled.is_set() or root.turn.cancelled.is_set()):
                return  # an attempt dropped a moment ago must not put it up after the turn ended
            root.sign_shown = False
            if any(feature.covers_screen for feature in turn.assistant.features):
                # Another screen covers it (or has just taken its place): sending the draft
                # again would put it back over that screen.
                return
            screen = turn.assistant.custom_skills.working_screen(on)
            root.sign_shown = bool(on) and screen is not None
            if screen is not None:
                self.mark("sign.on" if on else "sign.off")
                try:
                    publish(screen)
                except OSError:
                    pass

    def turn_over(self):
        """The whole turn has ended: write its timeline once and let the planner go idle."""
        turn, root = self.turn, self.root
        self.working_sign(False)
        with root.turn.lock:
            if root.timeline_written:
                return
            root.timeline_written = True
        events = list(root.timeline)
        turn.assistant.log("assistant.timeline", session=turn.owner, events=events)
        # The route of the turn that ends it: for a speculative turn, the attempt that answered
        # (its root learns the route only once that attempt's run has returned).
        self.observe("turn.ended", route=turn.route, listen_ms=turn.listen_ms or None, timeline=events)
        if turn.recording:
            turn.recording.pipeline_event({"stage": "timeline", "events": events})
        turn.assistant.planner_hook("idle")

    def remember(self, request, plan, failed):
        """The answered exchange into the history, unless a cancel already put it there.
        Returns the entry and whether it was added."""
        turn = self.turn
        entry = {
            "request": request[:600],
            "reply": plan["speech"][:400],
            "actions": turn.assistant.history_actions(plan["actions"]),
            "action_status": "failed_or_unknown" if failed else "acknowledged",
            "route": turn.route,
            # When it happened: the planner is told how long ago (contract.with_ages).
            "at": round(time.time()),
        }
        if plan.get("voice"):
            # So the planner knows how each earlier reply was spoken.
            entry["voice"] = plan["voice"]
        if turn.memory_changes:
            # Which saved entries this exchange made or changed: if the user
            # removes one later, this exchange leaves the history with it.
            entry["memory_changes"] = turn.memory_changes
        if getattr(turn, "speaker_name", None):
            # And who asked, when the voice was recognised.
            entry["speaker"] = turn.speaker_name
        with turn.assistant.history_lock:
            kept = self.history_entry is None
            if kept:
                self.history_entry = entry
                turn.assistant.history.append(entry)
        return entry, kept

    def remember_interrupted(self):
        """The reply was cut: the exchange is in the history marked as perhaps partly heard
        (added here when the answer had not added it yet)."""
        turn = self.turn
        with turn.assistant.history_lock:
            if self.history_entry is None:
                self.history_entry = {
                    "request": turn.request_text[:600],
                    "reply": turn.planned_speech[:400],
                    "actions": turn.assistant.history_actions(turn.action_records),
                    "action_status": "check_current_state",
                    "route": turn.route,
                    "at": round(time.time()),
                }
                turn.assistant.history.append(self.history_entry)
            self.history_entry["reply_status"] = "interrupted; reply may only have been partly heard"
            if turn.assistant.memory:
                turn.assistant.memory.save_recent(turn.assistant.history)

    def save_history(self):
        """The history as it is now, kept for the next start (when there is a memory)."""
        assistant = self.turn.assistant
        if assistant.memory:
            with assistant.history_lock:
                assistant.memory.save_recent(assistant.history)
