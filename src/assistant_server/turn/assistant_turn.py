"""`AssistantTurn`: one request planned and answered, from its transcript to its reply."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
import uuid

from ..memory.lists import MemoryFull
from ..planner.actions import CATALOG
from ..planner.contract import Cancelled, capture_state
from ..progress_speech import ProgressSpeech
from ..rules import Decision
from ..skills.routing import building_request, close_request, is_action as custom_action
from . import limits
from .text import echo_of, second_view, transcript_key

# Below this likeness the voice is not the assistant's: measured, the users' follow-ups
# and interruptions scored at most 0.21 against its voice, its own echo 0.23 to 0.46.
OWN_VOICE = 0.22


# Observation (Assistant.observe): every line of a turn's timeline (`AssistantTurn.mark`)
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


@dataclass
class Lane:
    """An integration's claim on a request before the rules see it (Assistant.lane).

    reason: the request goes straight to the planner and the rules are skipped; the
    reason is recorded as the rules' decision. label: the progress label for it ("X ·
    direct to <planner>"). stop, fixed_tools, effort_routing: whether a lone "stop", the
    planner's fixed tool routes and the effort classifier still apply. plan: a plan made
    without the planner (planner: its name in the metrics, note: a progress label).
    """

    reason: str | None = None
    label: str | None = None
    stop: bool = True
    fixed_tools: bool = True
    effort_routing: bool = True
    plan: dict | None = None
    planner: str | None = None
    note: str | None = None


class AssistantTurn:
    def __init__(
        self,
        assistant,
        session,
        owner,
        commit=None,
        signal_sink=None,
        on_ready=None,
        on_early=None,
        root=None,
    ):
        self.assistant = assistant
        self.session = session
        self.owner = owner
        self.cancelled = threading.Event()
        self.started = time.perf_counter()
        # Every asynchronous step of the turn, with its time since listening
        # started. A speculative attempt writes into its turn's timeline.
        self.root = root
        self.timeline = []
        # Early answer (spoken before the request has settled): see limits.SETTLE_S.
        self.on_early = on_early
        self.early = False
        self.settle_at = None
        self.confirmed = threading.Event()
        self.settled = threading.Event()
        self.carry = None
        self.carried = False
        self.cloud_pending = False
        self.second_sent = None
        self.speech_over = threading.Event()
        # Actions sent to the device, including one not yet acknowledged.
        self.actions_begun = []
        # How long the device listens on after this turn's reply (0: not at all).
        self.listen_ms = 0
        # This request was a lone "stop" (lone_stop).
        self.stopping = False
        self.audio_end = None
        self.lock = threading.RLock()
        self.thread = None
        self.finals = {}
        # Other plausible hearings when ASR was unsure; the planner decides.
        self.asr_alternatives = []
        self.recording = session.recording
        self.sequence = 0
        if self.recording:
            self.recording.data["assistant_profile"] = (
                assistant.memory.profile if assistant.memory else "default"
            )
        self.metrics = {}
        self.route = None
        self.finished = threading.Event()
        self.commit = commit
        self.signal_sink = signal_sink
        self.on_ready = on_ready
        self.request_text = ""
        self.planned_speech = ""
        self.action_records = []
        self.skill_actions = 0
        # What an integration keeps for this turn (Assistant hooks: planner_data, perform).
        self.extras = {}
        self.memory_changes = []
        # Latest text from the second (streaming) ASR, and for a speculative
        # child the turn that keeps receiving it.
        self.second_text = ""
        self.second_source = None
        self.endpoint_at = None
        self.history_entry = None
        self.capture_source = getattr(session, "capture_source", "wakeword")
        self.tool_uses = []
        self.progress_voice = ProgressSpeech(self) if getattr(session, "progress_speech", False) else None
        self.final_speech_started = False
        self.signal("listening", "Listening", state="active")
        if root is None:
            self.observe("turn.started", trigger=self.capture_source)

    def signal(self, stage, label, state="complete", duration_ms=None, **extra):
        with self.lock:
            if self.cancelled.is_set():
                return False
            if self.signal_sink:
                return self.signal_sink(stage, label, state=state, duration_ms=duration_ms, **extra)
            event = {
                "session": self.owner,
                "sequence": self.sequence,
                "stage": stage,
                "label": label[: 800 if stage == "reply" else 160],
                "state": state,
                "elapsed_ms": round((time.perf_counter() - self.started) * 1000, 2),
                **extra,
            }
            if duration_ms is not None:
                event["duration_ms"] = round(duration_ms, 2)
            self.sequence += 1
            try:
                sent = self.session.event("assistant.event", event, owner=self.owner, scope="asr")
                if sent and self.recording:
                    self.recording.pipeline_event(event)
            except OSError:
                self.cancelled.set()
                return False
            self.assistant.log(
                "assistant.stage",
                session=self.owner,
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
        root = self.root or self
        ms = round((time.perf_counter() - root.started) * 1000, 1)
        root.timeline.append({"ms": ms, "event": event, **values})
        self.observe(name or EVENT_NAMES.get(event, event), ms=ms, **values, **(observed or {}))

    def observe(self, event, **fields):
        """An event for the assistant's observers only (Assistant.observe); nothing is logged."""
        emit = getattr(self.assistant, "emit", None)
        if emit is not None:
            emit(event, turn_id=self.owner, **fields)

    def working_sign(self, on):
        """Show or take away the "working on it" sign on the draft or picture on screen
        (skills.pages). It belongs to the whole turn: an attempt restarted while
        the speaker goes on leaves it up, so it does not flicker, and it goes when the
        reply starts, the turn fails or it is cancelled. Sent without an owner: after
        the wake word cut the turn, the device's capture is already the next one's."""
        root = self.root or self
        publish = getattr(self.session, "skill_update", None)
        with root.lock:
            if bool(on) == getattr(root, "sign_shown", False) or not publish:
                return
            if on and (self.cancelled.is_set() or root.cancelled.is_set()):
                return  # an attempt dropped a moment ago must not put it up after the turn ended
            root.sign_shown = False
            if self.assistant.screen_covered():
                # Another screen covers it (or has just taken its place): sending the draft
                # again would put it back over that screen.
                return
            screen = self.assistant.custom_skills.working_screen(on)
            root.sign_shown = bool(on) and screen is not None
            if screen is not None:
                self.mark("sign.on" if on else "sign.off")
                try:
                    publish(screen)
                except OSError:
                    pass

    def turn_over(self):
        """The whole turn has ended: write its timeline once and let the planner go idle."""
        self.working_sign(False)
        root = self.root or self
        with root.lock:
            if getattr(root, "timeline_written", False):
                return
            root.timeline_written = True
        events = list(root.timeline)
        self.assistant.log("assistant.timeline", session=self.owner, events=events)
        self.observe("turn.ended", route=root.route, listen_ms=self.listen_ms or None, timeline=events)
        if self.recording:
            self.recording.pipeline_event({"stage": "timeline", "events": events})
        self.assistant.planner_hook("idle")

    def second_hearing(self, model, text, final=False):
        """Latest text of the streaming second recogniser (the session passes `final`)."""
        self.observe("transcript.second_hearing", model=model, text=text, final=bool(final))
        self.second_text = text

    def second_opinion(self, text):
        """What the second ASR has heard so far, when it materially differs from `text` (else None).

        No waiting: the streaming recogniser trails speech by up to ~0.4 s, so
        the plan starts on what is known now and the turn restarts it if a
        different hearing arrives shortly after (SpeculativeTurn.second_hearing).
        """
        source = self.second_source or self
        if len(self.assistant.asr_models) < 2:
            return None
        settled = getattr(source, "settled_second", None)
        return second_view(text, settled() if callable(settled) else source.second_text)

    def end_audio(self):
        self.audio_end = time.perf_counter()
        self.signal("asr", "Finishing recognition", state="active")

    def transcript(self, data):
        """The `transcript.partial` / `transcript.final` event of a recogniser's result."""
        self.observe(
            "transcript.final" if data["final"] else "transcript.partial",
            model=data["model"],
            text=data.get("full_text", data["text"]),
            error=bool(data["error"]),
            alternatives=list(data.get("alternatives") or []),
            revision=data.get("endpoint_revision"),
        )

    def result(self, data):
        if self.cancelled.is_set():
            return
        self.transcript(data)
        if not data["final"]:
            return
        name = data["model"]
        with self.lock:
            self.finals[name] = data
            since_end = (time.perf_counter() - self.audio_end) * 1000 if self.audio_end else None
            self.metrics[name + "_after_eof_ms"] = round(since_end, 2) if since_end is not None else None
            self.signal(
                "asr." + name,
                name.title() + " final",
                duration_ms=since_end,
                state="error" if data["error"] else "complete",
            )
            if name == self.assistant.primary_asr and not self.thread:
                text = data.get("full_text", data["text"])
                self.note_asr_confidence(data)
                self.asr_alternatives = list(data.get("alternatives") or [])
                self.thread = threading.Thread(
                    target=self.run, args=(text, data["error"]), name="assistant-turn", daemon=True
                )
                self.thread.start()
            self.compare_finals()

    def compare_finals(self):
        """Once every recogniser has given its final transcript: whether they agree."""
        if len(self.finals) != len(self.assistant.asr_models) or len(self.finals) < 2:
            return
        heard = {
            transcript_key(v.get("full_text", v["text"])) for v in self.finals.values() if not v["error"]
        }
        disagreement = len(heard) > 1
        self.signal(
            "comparison",
            "ASR disagreement" if disagreement else "ASR models agree",
            state="warning" if disagreement else "complete",
        )

    def dispatch(self, action, arguments, index):
        if self.cancelled.is_set():
            raise Cancelled()
        value = (
            CATALOG.validate_action(action, arguments)
            if action != "skills.state"
            else {"action": action, "arguments": {}}
        )
        identity = (
            uuid.uuid4()
            if action == "skills.state"
            else uuid.uuid5(uuid.UUID(self.owner), "assistant:" + str(index))
        )
        request = {
            "version": 1,
            "request_id": str(identity),
            **value,
            "expires_at_ms": int(time.time() * 1000) + 10000,
            "turn_id": self.owner,
        }
        started = time.perf_counter()
        result = self.assistant.perform(self, action, value, identity)
        if result is None and custom_action(action):
            # A skill's or a picture's screen replaces the integration's screens.
            self.assistant.close_screens()
            store = self.assistant.custom_skills
            arguments = dict(value["arguments"])
            if self.skill_actions:
                # Later skill actions of one plan (open, then update) were made
                # from the same observed revision; the first one is the guard.
                arguments["expected_revision"] = store.revision()
            self.skill_actions += 1
            screen = store.apply(action, arguments, str(identity))
            publish = getattr(self.session, "skill_update", None)
            if publish:
                publish(screen, self.owner)
                # The new screen carries no "working on it" sign.
                (self.root or self).sign_shown = False
            result = {
                "status": "completed",
                "state": {k: screen.get(k) for k in ("status", "revision", "name")},
            }
        elif result is None:
            result = self.session.gateway.dispatch(request)
        if action != "skills.state":
            self.action_records.append({**value, "status": result.get("status", "unknown")})
        elapsed = (time.perf_counter() - started) * 1000
        if self.cancelled.is_set():
            raise Cancelled()
        if action != "skills.state":
            self.signal(
                "device",
                action + " · " + result.get("status", "unknown"),
                duration_ms=elapsed,
                state="error" if result.get("status") in {"error", "unknown", "unavailable"} else "complete",
            )
        return result

    def gpt_progress(self, event, **kw):
        if event == "gpt.tool":
            state = kw.pop("state", "active")
            name = kw.get("tool_name", "Tool")
            if state != "active":
                self.tool_uses.append(dict(kw, state=state))
            self.signal("tool", name, state=state, **kw)
            return
        if event == "gpt.clock":
            self.signal("tool", "Checking current time", state="active")
            return
        if event == "gpt.commentary":
            if self.progress_voice:
                self.progress_voice.submit(kw.get("text", ""))
            return
        label = kw.pop("planner_label", self.assistant.label)
        if kw.get("effort") == "none":
            kw.pop("effort")
            self.signal("gpt", label + " · local planning", state="active", **kw)
            return
        self.signal(
            "gpt",
            (
                label + " · " + self.assistant.catalog_label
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

    def note_asr_confidence(self, data):
        for key in (
            "asr_confidence",
            "alternatives",
            "asr_uncertain_words",
            "asr_hypotheses_ms",
            "asr_named_hearing",
        ):
            if data.get(key) is not None:
                self.metrics["asr_alternatives" if key == "alternatives" else key] = data[key]

    def speaker(self):
        """The person this request's voice was recognised as ({"id", "name"}), or None."""
        ask = getattr(self.session, "speaker", None)
        try:
            who = ask() if callable(ask) else None
        except Exception:
            return None
        return self.assistant.speaker_heard(self, who)

    def people(self):
        """The people as the session knows them ([{"id", "name"}])."""
        ask = self.assistant.people_source(self.session)
        try:
            return list(ask()) if callable(ask) else []
        except Exception:
            return []

    def read_context(self, record=True):
        started = time.perf_counter()
        # The turn asks the device for its state as soon as the end of speech is
        # proposed, so the answer is usually here before the transcript is.
        state = self.root.early_state() if self.root is not None else None
        if state is None:
            read = self.dispatch("skills.state", {}, "snapshot")
            if read.get("status") != "completed":
                raise RuntimeError("Device state unavailable")
            state = read.get("state", {})
        else:
            self.metrics["context_prefetched"] = True
        self.assistant.observe_state(self, state)
        from ..rules.clock import read_clock

        state["clock"] = read_clock()
        # Who is speaking, when the voice was recognised: the planner is told, and that
        # person's own entries and quick-answer voice apply.
        who, people = self.speaker(), self.people()
        if who:
            self.metrics["speaker"] = who["id"]
            self.speaker_name = who["name"]
        state["user_profile"] = (
            # Without named voices the store is asked as it always was.
            (
                self.assistant.memory.load(speaker=who, people=people)
                if people
                else self.assistant.memory.load()
            )
            if self.assistant.memory
            else {"profile": "default", "preferences": {}}
        )
        self.assistant.memory_context(self, state)
        if not self.assistant.claims_request(self, state):
            # Saved skills: the builder, an open skill, or a request that names a saved
            # one goes to the planner with its lane.
            from ..skills.routing import offers_actions

            state["custom_skill"], wanted = self.assistant.custom_skills.context(
                self.request_text, getattr(self, "asr_alternatives", ())
            )
            if getattr(self.session, "page_libraries", False) and (
                wanted or (state["custom_skill"] or {}).get("status") in ("open", "building")
            ):
                # The device serves page libraries: their notes go to this skill turn
                # (planner.contract.turn_notes).
                state["_page_libraries"] = True
            if wanted:
                state["_custom_skill_request"] = True
            else:
                if offers_actions(state["custom_skill"]):
                    # Not certain enough for the lane: the planner decides from context
                    # whether to open or change a saved skill, or bring back an unsaved draft.
                    state["_custom_skills_available"] = True
                self.assistant.add_context(self, state)
        with self.assistant.history_lock:
            state["recent_interactions"] = list(self.assistant.history)
            # The last reply in full, for "say that again" (history keeps 400 characters).
            before = [r for r in self.assistant.said if r["owner"] != self.owner]
            if before:
                state["_last_reply_full"] = before[-1]["speech"]
        state = self.assistant.finish_context(self, state)
        if record:
            self.metrics["context_read_ms"] = round((time.perf_counter() - started) * 1000, 2)
            if self.recording:
                self.recording.pipeline_event(
                    {
                        "stage": "context",
                        "user_profile": state["user_profile"],
                        "recent_interactions": state["recent_interactions"],
                    }
                )
        return state

    def run(self, text, error=False):
        self.request_text = text
        try:
            if error or not text.strip():
                self.signal(
                    "error", "No usable " + self.assistant.primary_asr.title() + " transcript", state="error"
                )
                return
            self.mark("plan.start", text=text[:200])
            state = self.read_context()
            self.mark("context.ready", prefetched=bool(self.metrics.get("context_prefetched")))
            if self.asr_alternatives:
                state["asr_alternatives"] = list(self.asr_alternatives)
            if self.carry:
                # The planner sees one sentence, and what was already done for its first part.
                state["request_continued"] = {
                    "first_part": self.carry["text"][:600],
                    "how": (
                        "the wake word was said again mid-request"
                        if self.carry.get("reason") == "new_wake"
                        else "the user kept talking after a pause"
                    ),
                    **({"already_done": self.carry["done"]} if self.carry.get("done") else {}),
                }
            # How the capture began and whether the device's capture limit ended it.
            whole = self.root or self
            state["capture"] = capture_state(
                whole.capture_source,
                whole.audio_end - whole.started if whole.audio_end else None,
                self.assistant.capture_limit_s,
            )
            custom = bool(state.get("_custom_skill_request"))
            lane = self.assistant.lane(self, text, state, custom)
            label = "Custom skill" if custom else lane.label
            self.signal(
                "nlu",
                (
                    label
                    + " · direct to "
                    + getattr(self.assistant.planner, "fallback_label", self.assistant.label)
                    if label
                    else "Fast intent check"
                ),
                state="active",
            )
            # A lone "stop" is a rule everywhere, a skill's screen included.
            stop = self.lone_stop(text, state) if lane.stop else None
            reason = "custom_skill" if custom else lane.reason
            decision = (
                Decision(stop, "complete_bare_stop", duration_ms=0)
                if stop is not None
                else (
                    Decision(reason=reason, duration_ms=0) if reason else self.assistant.classify(text, state)
                )
            )
            if stop is None and custom and (state.get("custom_skill") or {}).get("status") == "open":
                # A device command said in full ("Stop the music.", a volume, a timer) stays a
                # rule while a saved skill is open (Assistant.commands_beside_skills): planned,
                # it took 2-3 s with a game on screen. Not while one is built: the builder
                # reads every request.
                plain = {k: v for k, v in state.items() if k != "_custom_skill_request"}
                command = self.assistant.classify(text, plain)
                beside = tuple(self.assistant.commands_beside_skills)
                if (
                    beside
                    and command.actions
                    and all(str(a.get("action", "")).startswith(beside) for a in command.actions)
                ):
                    decision = command
            # Unsure transcript: keep the instant fast route only when every
            # alternative hearing leads to the same command ("Stop. Stop." vs
            # "Stop."). Otherwise ("fifteen" vs "fifty minutes") the planner decides.
            if stop is not None and self.asr_alternatives:
                if any(self.lone_stop(alt, state) is None for alt in self.asr_alternatives):
                    decision = Decision(reason="asr_uncertain", duration_ms=0)
                    stop = None
            elif decision.actions and self.asr_alternatives:
                others = [self.assistant.classify(alt, state) for alt in self.asr_alternatives]
                if any(other.actions != decision.actions for other in others):
                    decision = Decision(reason="asr_uncertain", duration_ms=decision.duration_ms)
            self.stopping = stop is not None
            immediate = self.assistant.immediate_actions
            if decision.actions and any(
                a["action"] not in immediate for a in (self.carry or {}).get("done", [])
            ):
                # The first part of this sentence already created something (a
                # timer): a rule would create a second one. The planner is told
                # what was done and corrects it.
                decision = Decision(reason="continued_after_action", duration_ms=decision.duration_ms)
            self.metrics["fast_nlu_ms"] = decision.duration_ms
            self.signal(
                "nlu",
                "Direct command" if decision.actions else "Needs " + self.assistant.label,
                duration_ms=decision.duration_ms,
            )
            if self.cancelled.is_set():
                raise Cancelled()
            if lane.plan is not None:
                # Made by the integration without the planner (closing its screen, say).
                self.route = self.assistant.planner_route
                plan = lane.plan
                self.metrics["planner"] = lane.planner
                if lane.note:
                    self.signal("gpt", lane.note, duration_ms=0)
            elif custom and state["custom_skill"]["status"] != "closed" and close_request(text):
                self.route = self.assistant.planner_route
                plan = {
                    "speech": "Okay, closed.",
                    "actions": [
                        {
                            "action": "skill.close",
                            "arguments": {"expected_revision": state["custom_skill"]["revision"]},
                        }
                    ],
                }
                self.metrics["planner"] = "custom_skill.close"
            elif stop is not None and not stop:
                # "Stop" while a skill is being built: the assistant stops talking, nothing else.
                self.route = "fast"
                self.mark("rule.match", actions=[])
                self.rule_check = ([], state)
                plan = {"speech": "", "actions": []}
                self.metrics["planner"] = "stop.quiet"
            elif (echo := self.own_echo(text)) is not None:
                # The assistant's own reply coming back: known now, so nothing waits for a
                # planner. The check at commit decides what is said and done.
                self.route = "fast"
                plan = {"speech": echo[0] if echo[1] else "", "actions": [], "memory_updates": []}
                self.metrics["planner"] = "echo.early"
            elif decision.actions:
                self.route = "fast"
                self.mark("rule.match", actions=[a["action"] for a in decision.actions])
                self.rule_check = (decision.actions, state)
                # After a lone "stop" nothing is said (and the assistant does not listen on).
                speech = "" if self.stopping else self.assistant.rule_reply(decision.actions, state)
                done = [
                    {"action": a["action"], "arguments": a.get("arguments", {})}
                    for a in (self.carry or {}).get("done", [])
                ]
                repeated = bool(done) and done == [
                    {"action": a["action"], "arguments": a.get("arguments", {})} for a in decision.actions
                ]
                # Already carried out for the first part of this sentence: confirm, do not repeat.
                plan = {"actions": [] if repeated else decision.actions, "speech": speech}
            else:
                effort = None
                fixed_tool = self.assistant.rule_route(text, state) if lane.fixed_tools else None
                if fixed_tool not in ("weather", "clock", "thanks", "repeat"):
                    fixed_tool = None
                if fixed_tool is None and self.root is not None and not self.asr_alternatives:
                    # The planner in the cloud will take a second or more: ask the
                    # recogniser now, beside it, whether it is unsure of a word.
                    self.root.ask_doubts(self)
                if fixed_tool:
                    self.metrics.update(
                        effort_router_skipped="fixed_tool_route",
                        fixed_tool_route=fixed_tool,
                        effort_router_ms=0,
                    )
                if lane.effort_routing and not fixed_tool:
                    effort = self.assistant.choose_effort(self, text, state)
                self.route = self.assistant.planner_route
                self.signal(
                    "gpt",
                    (
                        fixed_tool.title() + " · direct tool"
                        if fixed_tool
                        else self.assistant.label + " thinking"
                    ),
                    state="active",
                )
                if not fixed_tool:
                    with (self.root or self).lock:
                        if self.cancelled.is_set():
                            raise Cancelled()
                        other = self.second_opinion(text)
                        # From here a different second hearing restarts the plan.
                        self.second_sent = other
                        self.cloud_pending = True
                    if other:
                        # Two recognisers disagreed: the planner weighs both hearings.
                        state["asr_second_hearing"] = other
                        self.metrics["asr_second_hearing"] = other[:300]
                    self.mark("planner.start", second_hearing=bool(other))
                    # Understood, and it will take seconds: a draft or picture on screen says so.
                    self.working_sign(True)
                else:
                    self.mark("rule.match", tool=fixed_tool)
                    if fixed_tool in ("clock", "weather"):
                        # Nothing to carry out: the answer given at once stands when the
                        # final transcript is the same, unless another hearing is a command.
                        self.rule_check = ([], state)
                try:
                    plan, timing = self.assistant.ask(
                        text,
                        state,
                        self.cancelled,
                        progress=self.gpt_progress,
                        effort=effort,
                        # Writing a skill's screen is a long answer.
                        **({"timeout": 120} if custom else {}),
                    )
                finally:
                    self.cloud_pending = False
                self.mark(
                    "planner.ready",
                    planner=timing.get("planner"),
                    took_ms=timing.get("gpt_total_ms"),
                    first_token_ms=timing.get("gpt_first_token_ms"),
                    prestarted=timing.get("claude_prewarmed"),
                    process_age_ms=timing.get("claude_process_age_ms"),
                )
                if self.progress_voice:
                    self.progress_voice.final_ready.set()
                self.metrics.update(self.assistant.planner_data(self, timing))
                planner = timing.get("planner", "")
                planner_label = self.assistant.planner_label(planner) or self.assistant.label
                self.signal("gpt", planner_label + " plan ready", duration_ms=timing["gpt_total_ms"])
                # What to save is the planner's judgement (a fact mentioned inside another
                # request, "from now on ..."): no keyword in the request is required.
                plan = self.assistant.validate_plan(plan)
            skill_actions = [a for a in plan["actions"] if custom_action(a["action"])]
            if skill_actions and not (custom or state.get("_custom_skills_available")):
                raise ValueError("Custom skill action without any saved skill")
            if any(
                a["arguments"]["expected_revision"] != state["custom_skill"]["revision"]
                for a in skill_actions
            ):
                raise ValueError("Stale custom skill plan")
            from ..skills.routing import one_screen

            plan = one_screen(plan, state.get("custom_skill"))
            if skill_actions:
                self.metrics["custom_skill_actions"] = [a["action"] for a in skill_actions]
            plan = self.assistant.check_plan(self, plan, text, state)
            self.planned_speech = plan.get("speech", "")
            # The whole reply as planned (history keeps 400 characters): its own echo may
            # need it said again in full, in the same voice (own_echo).
            with self.assistant.history_lock:
                said = [r for r in self.assistant.said if r["owner"] != self.owner]
                self.assistant.said = said[-1:] + [
                    {
                        "owner": self.owner,
                        "speech": self.planned_speech,
                        "voice": plan.get("voice"),
                        "follow_up": bool(plan.get("follow_up")),
                    }
                ]
            failed = False
            plan_ready = time.perf_counter()
            self.mark(
                "plan.ready",
                route=self.route,
                planner=self.metrics.get("planner"),
                observed={
                    "speech": plan.get("speech", ""),
                    "actions": [
                        {"action": a["action"], "arguments": a["arguments"]} for a in plan["actions"]
                    ],
                    "follow_up": bool(plan.get("follow_up")),
                    "voice": plan.get("voice"),
                    "memory_updates": len(plan.get("memory_updates") or []),
                },
            )
            # A rule's answer does not wait for the transcript to be confirmed:
            # the capture is committed and the answer spoken at once.
            rule_answer = self.route == "fast" or self.metrics.get("planner") in self.assistant.rule_planners
            if rule_answer and plan.get("speech") and not plan.get("voice"):
                # A saved preference can give rule answers a delivery.
                styled = self.assistant.rule_voice(state)
                if styled:
                    plan = {**plan, "voice": styled}
            if (
                rule_answer
                and self.on_early
                and self.commit is not None
                and not self.commit.is_set()
                and not self.asr_alternatives
            ):
                self.on_early(self)
            elif self.on_ready:
                self.on_ready(self)
            if self.commit is not None:
                if not self.commit.is_set():
                    self.signal("commit", "Answer ready · waiting for speech to finish", state="active")
                while not self.commit.wait(0.05):
                    if self.cancelled.is_set():
                        raise Cancelled()
                if self.cancelled.is_set():
                    raise Cancelled()
                self.wait_barge()
                self.signal(
                    "commit",
                    (
                        "Answering now · still listening for more"
                        if self.early
                        else (
                            "Answer ready · responding now"
                            if self.metrics.get("ready_response")
                            else "Speech finished · applying reply"
                        )
                    ),
                    # The device shows "still listening" until the request settles.
                    **({"listening_for_more": True} if self.early else {}),
                )
            committed = time.perf_counter()
            self.mark("commit", early=self.early)
            if self.cancelled.is_set():
                raise Cancelled()
            if self.cross_talk():
                # Said without the wake word, and two people talking to each other:
                # not a request. Nothing is done or said and listening ends (such talk
                # is not supported, so it is left alone).
                self.mark("cross_talk.ignored")
                self.signal("done", "Two people talking · ignored", route=self.route, metrics=self.metrics)
                # The device may show a moment that it heard, but took it as people talking.
                show = getattr(self.session, "show_ignored", None)
                if callable(show):
                    show(self.owner, "cross_talk")
                self.review_outcome("interrupted", ignored="cross_talk")
                return
            echo = self.own_echo(self.request_text)
            if echo and not echo[1]:
                # The finished reply came back in the window after it: not a request;
                # nothing is done or said.
                self.mark("echo.ignored", heard=self.request_text[:80], repeated=False)
                self.signal("done", "Own voice · ignored", route=self.route, metrics=self.metrics)
                self.review_outcome("interrupted", ignored="own_echo")
                return
            if echo:
                # Heard over the reply, and only the reply's own words: the assistant's own
                # voice came back through the microphone and cut it off (a "Your next." once
                # skipped a song). Nothing is done; the reply is said again, and what the
                # integration wants carried out again is (Assistant.redo_after_echo).
                redo = [{"action": a["action"], "arguments": a["arguments"]} for a in echo[2]]
                self.mark(
                    "echo.ignored",
                    heard=self.request_text[:80],
                    repeated=True,
                    redone=[a["action"] for a in redo],
                )
                self.metrics["planner"] = "echo.repeat"
                plan = {**plan, "speech": echo[0], "actions": redo, "memory_updates": []}
                # Said again as it was planned: in full, same voice, same follow-up.
                with self.assistant.history_lock:
                    before = [r for r in self.assistant.said if r["owner"] != self.owner]
                if before and before[-1]["speech"].startswith(echo[0].rstrip(".… ")[:300]):
                    plan["speech"] = before[-1]["speech"]
                    plan["follow_up"] = before[-1]["follow_up"]
                    plan.pop("voice", None)
                    if before[-1]["voice"]:
                        plan["voice"] = before[-1]["voice"]
                self.planned_speech = plan["speech"]
            self.assistant.on_commit(self, plan)
            self.metrics["plan_ready_to_commit_ms"] = round((committed - plan_ready) * 1000, 2)
            # With an early answer, actions that create something wait until the
            # request has settled; they run beside the spoken confirmation.
            held = None
            if self.early and any(
                a["action"] not in self.assistant.immediate_actions for a in plan["actions"]
            ):
                held = {"ok": True}

                def later():
                    try:
                        self.wait_settled()
                        held["ok"] = self.apply_actions(plan["actions"])
                    except Cancelled:
                        held["cancelled"] = True
                    except Exception as error:
                        held["ok"] = False
                        held["error"] = type(error).__name__

                held["thread"] = threading.Thread(target=later, name="assistant-held-actions", daemon=True)
                held["thread"].start()
            else:
                failed = not self.apply_actions(plan["actions"])
            if not custom and not failed:
                # "Your chart is saved" -> the next "open" / "yes" means that skill.
                self.assistant.custom_skills.note_reply(plan.get("speech", ""))
            if custom and not failed:
                # A question keeps the next reply in the lane even before a draft
                # exists; an open or building skill is engaged by its own state.
                # Leaving the builder for another request ends it: what is said next
                # is not about a skill.
                left = any(a["action"] == "skill.close" for a in plan["actions"])
                self.assistant.custom_skills.note_turn(
                    not left
                    and (bool(plan.get("follow_up")) or plan.get("speech", "").rstrip().endswith("?")),
                    building=building_request(text, state),
                )
            if not failed and plan.get("memory_updates"):
                if self.cancelled.is_set():
                    raise Cancelled()
                if not self.assistant.memory:
                    raise RuntimeError("Preference storage unavailable")
                try:
                    people = self.people()
                    if people:
                        self.assistant.memory.apply(plan["memory_updates"], people=people)
                    else:
                        self.assistant.memory.apply(plan["memory_updates"])
                except MemoryFull as full:
                    # The reply says "saving ...": it must not be spoken.
                    plan = {
                        **plan,
                        "speech": "I couldn't save that: my list of "
                        + ("memories" if full.kind == "memory" else "preferences")
                        + " is full. Ask me to forget one first.",
                    }
                    plan.pop("voice", None)
                    self.mark("memory.full", kind=full.kind)
                else:
                    changes = list(getattr(self.assistant.memory, "last_changes", []))
                    # What this turn saved, changed or removed, for the history entry.
                    self.memory_changes = [{k: c[k] for k in ("change", "kind", "key")} for c in changes]
                    self.assistant.forgotten(changes)
                    self.mark(
                        "memory.saved",
                        changes=[c["change"] + ":" + c["kind"] + ":" + c["key"] for c in changes],
                        # Set when the voice of quick answers changed ("normal": back to usual).
                        quick_voice=getattr(self.assistant.memory, "last_quick_voice", None),
                    )
                    self.signal("memory", "Memory saved")
                    # The device names exactly what was stored, whatever the reply says.
                    notify = getattr(self.session, "memory_changed", None)
                    if callable(notify) and changes:
                        notify(changes, self.owner)
            self.working_sign(False)
            # The fast route now speaks too: a brief confirmation, or the failure line.
            if self.route in (self.assistant.planner_route, "fast"):
                ack_wait = time.perf_counter()
                if self.progress_voice:
                    self.progress_voice.finish()
                self.metrics["ack_drain_wait_ms"] = round((time.perf_counter() - ack_wait) * 1000, 2)
                speech = (
                    "I couldn't confirm that action on the device. Please check before trying again."
                    if failed
                    else plan["speech"]
                )
                # The notice that something went wrong is said plainly, not in the excited
                # or sarcastic voice chosen for the reply it replaces.
                style = None if failed else plan.get("voice")
                # After the turn (spoken or silent) the device keeps listening for a
                # moment: what is said then is a new request and needs no wake word.
                self.listen_ms = 0 if failed else self.listen_after()
                if speech:
                    self.final_speech_started = True
                    self.signal("reply", speech)
                    voice = self.assistant.voice_label()
                    started = time.perf_counter()
                    self.signal("tts", "Preparing " + voice, state="active")
                    self.metrics["plan_ready_to_tts_ms"] = round((started - plan_ready) * 1000, 2)
                    self.metrics["commit_to_tts_ms"] = round((started - committed) * 1000, 2)
                    synthesis = {"compute_ms": 0.0, "audio_ms": 0.0}

                    def synthesized(stats):
                        with self.lock:
                            synthesis["compute_ms"] += stats["compute_ms"]
                            synthesis["audio_ms"] += stats["audio_ms"]

                    def chunks():
                        first = True
                        options = {"on_chunk": synthesized, **self.tts_options()}
                        spoken = speech
                        if getattr(self.assistant.tts, "styles", False):
                            if style:
                                options["style"] = style
                        else:
                            # A voice that cannot laugh or sigh would read the words out.
                            spoken = self.assistant.unstyled(speech)
                        for audio in self.assistant.tts.chunks(spoken, self.cancelled, **options):
                            if first:
                                first = False
                                self.metrics["tts_first_audio_ms"] = round(
                                    (time.perf_counter() - started) * 1000, 2
                                )
                                if self.audio_end:
                                    self.metrics["first_audio_after_eof_ms"] = round(
                                        (time.perf_counter() - self.audio_end) * 1000, 2
                                    )
                                self.mark(
                                    "tts.first_audio",
                                    took_ms=self.metrics["tts_first_audio_ms"],
                                    observed={"text": speech, "voice": style},
                                )
                                self.signal(
                                    "tts", voice + " speaking", duration_ms=self.metrics["tts_first_audio_ms"]
                                )
                            yield audio

                    follow_up = bool(plan.get("follow_up", False)) and not failed
                    listen = {"listen_ms": self.listen_ms} if self.listen_ms else {}
                    self.mark("tts.request", words=len(speech.split()), voice=style)
                    if follow_up and self.listen_ms <= limits.FOLLOW_UP_MS:
                        # A question: the device opens an ordinary capture for the answer.
                        self.listen_ms = 0
                        self.session.stream_speech(chunks(), self.owner, self.cancelled, follow_up=True)
                    elif self.early and getattr(self.session, "progress_speech", False):
                        # Not the last word of the turn: the device keeps listening
                        # for a continuation until the request has settled.
                        self.session.stream_speech(chunks(), self.owner, self.cancelled, intermediate=True)
                    else:
                        self.session.stream_speech(chunks(), self.owner, self.cancelled, **listen)
                        self.speech_over.set()
                    self.mark("speech.end")
                    self.metrics.update(
                        tts_compute_ms=round(synthesis["compute_ms"], 2),
                        speech_audio_ms=round(synthesis["audio_ms"], 2),
                    )
                    self.signal("tts", "Speech generated", duration_ms=self.metrics["tts_compute_ms"])
            if not failed and any(a["action"] in ("skill.save", "picture.save") for a in plan["actions"]):
                self.close_saved_skill(plan.get("speech", ""))
            if self.early:
                if self.cancelled.is_set():
                    raise Cancelled()
                if not getattr(self.session, "progress_speech", False):
                    self.speech_over.set()
                self.wait_settled()
                if held:
                    held["thread"].join(15)
                    if held.get("cancelled"):
                        raise Cancelled()
                    if not held["ok"]:
                        failed = True
                        self.speak_line(
                            "I couldn't confirm that action on the device. Please check before trying again."
                        )
            if self.audio_end:
                self.metrics["pipeline_after_eof_ms"] = round(
                    (time.perf_counter() - self.audio_end) * 1000, 2
                )
            summary_planner = self.assistant.planner_label(
                self.metrics.get("planner", ""), summary=True
            ) or self.metrics.get("fallback_label", self.assistant.label)
            summary = (
                "Action unavailable"
                if failed
                else (
                    "Fast route · "
                    + str(round(self.metrics.get("pipeline_after_eof_ms", 0)))
                    + " ms after speech"
                    if self.route == "fast"
                    else summary_planner
                    + " · first speech +"
                    + str(
                        round(
                            self.metrics.get(
                                "first_audio_after_eof_ms", self.metrics.get("pipeline_after_eof_ms", 0)
                            )
                        )
                    )
                    + " ms"
                )
            )
            self.signal(
                "done",
                summary,
                state="error" if failed else "complete",
                route=self.route,
                metrics=self.metrics,
            )
            if not self.cancelled.is_set():
                entry = {
                    "request": text[:600],
                    "reply": plan["speech"][:400],
                    "actions": self.assistant.history_actions(plan["actions"]),
                    "action_status": "failed_or_unknown" if failed else "acknowledged",
                    "route": self.route,
                    # When it happened: the planner is told how long ago (contract.with_ages).
                    "at": round(time.time()),
                }
                if plan.get("voice"):
                    # So the planner knows how each earlier reply was spoken.
                    entry["voice"] = plan["voice"]
                if self.memory_changes:
                    # Which saved entries this exchange made or changed: if the user
                    # removes one later, this exchange leaves the history with it.
                    entry["memory_changes"] = self.memory_changes
                if getattr(self, "speaker_name", None):
                    # And who asked, when the voice was recognised.
                    entry["speaker"] = self.speaker_name
                with self.assistant.history_lock:
                    kept = self.history_entry is None
                    if kept:
                        self.history_entry = entry
                        self.assistant.history.append(entry)
                if kept and not failed:
                    # The planner's next request forks from the session that made this
                    # answer, when it is the one used (ClaudeCLIPlanner.committed). Not
                    # when its actions failed: the failure notice was said instead.
                    self.assistant.planner_hook(
                        "committed",
                        session=self.metrics.get("claude_session"),
                        at=entry["at"],
                        speech=plan["speech"],
                    )
                if self.assistant.memory:
                    with self.assistant.history_lock:
                        self.assistant.memory.save_recent(self.assistant.history)
                self.review_outcome("failed" if failed else "completed")
        except Cancelled:
            pass
        except Exception as error:
            detail = str(error)[:300]
            self.assistant.log(
                "assistant.error", session=self.owner, error=type(error).__name__, detail=detail
            )
            if self.recording:
                self.recording.pipeline_event(
                    {"stage": "exception", "error_type": type(error).__name__, "detail": str(error)[:800]}
                )
            self.mark("error", error=type(error).__name__)
            self.signal("error", "Assistant unavailable · try again", state="error")
            if self.commit is not None and not self.commit.is_set() and self.on_ready:
                # A failed plan still ends the turn: close the capture so the
                # apology can be spoken instead of waiting silently for a commit.
                try:
                    self.on_ready(self)
                except Cancelled:
                    pass
                except Exception as nested:
                    self.assistant.log(
                        "assistant.failure_commit_error", session=self.owner, error=type(nested).__name__
                    )
            self.speak_failure()
            rejected = getattr(error, "rejected_plan", None)
            self.review_outcome(
                "failed",
                error=type(error).__name__,
                error_detail=detail,
                **({"rejected_plan": rejected} if rejected is not None else {}),
            )
        finally:
            if self.progress_voice:
                self.progress_voice.finish()
            self.settled.set()
            self.finished.set()
            ended = not self.cancelled.is_set() and (self.commit is None or self.commit.is_set())
            if ended:
                self.mark("done", route=self.route, listen_ms=self.listen_ms or None)
                done = {"session": self.owner}
                if self.listen_ms:
                    # An answer given at once ends here, not at its last audio frame.
                    self.session.offer_listening(self.owner, self.listen_ms)
                    done["listen_ms"] = self.listen_ms
                try:
                    self.session.event("assistant.done", done, owner=self.owner)
                except OSError:
                    pass
                self.turn_over()

    def apply_actions(self, actions):
        """Carry the plan's actions out in order. False when the device did not confirm one."""
        started = time.perf_counter()
        okay = True
        for index, action in enumerate(actions):
            self.signal("device", "Applying " + action["action"], state="active")
            self.mark("action.start", action=action["action"])
            self.actions_begun.append({"action": action["action"], "arguments": action["arguments"]})
            result = self.dispatch(action["action"], action["arguments"], index)
            result = self.assistant.retry_action(self, action, index, result)
            self.mark("action.done", action=action["action"], status=result.get("status"))
            if result.get("status") not in {"accepted", "requested", "completed"}:
                okay = False
                break
            self.assistant.action_applied(self, action, result)
        self.metrics["device_actions_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return okay

    def wait_settled(self):
        """Block until an early answer's request can no longer continue.

        That is: the final transcript agreed with what was answered, and either
        limits.SETTLE_S passed since the end-of-speech proposal or (on a device that stops
        listening when the reply ends) the reply has been spoken.
        """
        if self.settled.is_set():
            return
        committed = time.perf_counter()
        while True:
            if self.cancelled.is_set():
                raise Cancelled()
            now = time.perf_counter()
            # A missing final transcript must not hold a timer back for ever.
            sure = self.confirmed.is_set() or now - committed > 2.5
            if sure and (now >= (self.settle_at or 0) or self.speech_over.is_set()):
                break
            time.sleep(0.01)
        with (self.root or self).lock:
            if self.cancelled.is_set():
                raise Cancelled()
            self.settled.set()
        self.mark("settled", confirmed=self.confirmed.is_set())

    def close_saved_skill(self, speech):
        """Saving ends the building: once the summary has been spoken the screen goes.
        Interrupted, it stays for the request that interrupted."""
        if self.cancelled.is_set():
            return
        store = self.assistant.custom_skills
        screen = store.close_saved()
        if screen is None:
            return
        # "The chart is saved" -> a following "open it" means that skill.
        store.note_reply(speech)
        publish = getattr(self.session, "skill_update", None)
        if publish:
            publish(screen, self.owner)
        self.mark("skill.closed", reason="saved")

    def own_echo(self, text):
        """(the reply, interrupted, actions to redo) when this capture, without the wake word, is only the
        assistant's own reply coming back through the microphone; otherwise None.

        Over a reply that it cut short: the reply's first words, or a close match with the
        assistant's voice. In the window after a reply: a close match with its voice."""
        if self.capture_source not in ("bargein", "followup", "interactive"):
            return None
        with self.assistant.history_lock:
            last = self.assistant.history[-1] if self.assistant.history else None
        if not last or time.time() - float(last.get("at") or 0) > 60:
            return None
        reply = str(last.get("reply") or "")
        interrupted = "interrupted" in str(last.get("reply_status", ""))
        if self.capture_source == "bargein" and not interrupted:
            return None
        # Over a reply it cut: what the integration has carried out again (redo_after_echo).
        redo = [a for a in last.get("actions") or [] if interrupted and self.assistant.redo_after_echo(a)]
        # The reply's own first words, as it began them: no voice check needed ("Your next."
        # over "Your next appointment ..."). The same words further in, or a close match,
        # also need a voice like the assistant's: a request may share a word or two with it.
        if interrupted and echo_of(text, reply, start_by=3):
            return reply, True, redo
        if (interrupted and echo_of(text, reply)) or echo_of(text, reply, close=True):
            likeness = getattr(self.session, "assistant_likeness", None)
            score = likeness() if callable(likeness) else None
            self.metrics["assistant_likeness"] = None if score is None else round(score, 3)
            if score is not None and score >= OWN_VOICE:
                return reply, interrupted, redo
        return None

    def cross_talk(self):
        """A capture without the wake word whose voice changed person (SpeechEndpoint.cross_talk)."""
        if self.capture_source not in ("followup", "bargein"):
            return False
        check = getattr(self.session, "cross_talk", None)
        try:
            return bool(callable(check) and check())
        except Exception:
            return False

    def lone_stop(self, text, state):
        """What a lone "stop" does, or None when the request is anything else (it is also
        how the assistant is silenced when it woke up by mistake).

        What the device is doing is stopped (Assistant.lone_stop_actions: a ringing timer
        dismissed, playing music paused). Otherwise a saved skill on screen is closed, and
        while a skill is being built nothing happens beyond the assistant falling silent
        (an empty list). Whatever it did, it does not go on listening afterwards, except
        in the builder (`listen_after`).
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

    def listen_after(self):
        """Milliseconds the device keeps listening once this reply has been spoken."""
        if not getattr(self.session, "listens_after_reply", False):
            return 0
        if self.assistant.custom_skills.conversing():
            return limits.BUILDER_QUIET_MS
        # After "stop" the assistant is quiet and deaf until the wake word: what is said
        # next in the room is not for it.
        return 0 if getattr(self, "stopping", False) else limits.FOLLOW_UP_MS

    def wait_barge(self):
        """A request heard over a paused reply is committed only once the barge-in judge
        has said it was meant for the assistant; "ignore" drops it."""
        barge = getattr(self.root or self, "barge", None)
        if barge is None or barge.verdict == "continue":
            return
        self.mark("barge.awaited")
        if barge.wait(self.cancelled) != "continue":
            raise Cancelled()

    def tts_options(self):
        """What every request to the voice carries: the turn, for a voice that needs it."""
        return {"owner": self.owner} if getattr(self.assistant.tts, "needs_owner", False) else {}

    def speak_line(self, text):
        self.signal("reply", text, state="error")
        self.session.stream_speech(
            self.assistant.tts.chunks(text, self.cancelled, **self.tts_options()), self.owner, self.cancelled
        )

    def cancel(self, reason="cancelled"):
        # A request that continues in the next turn is one sentence there, not an
        # interrupted exchange of its own.
        interrupted = reason == "speech_barge_in" or (
            # The wake word over a reply being spoken cuts it just the same (otherwise
            # such an exchange would be in neither the history nor the journal).
            reason == "new_wake"
            and self.final_speech_started
            and not self.finished.is_set()
            and not self.cancelled.is_set()
        )
        if interrupted and self.request_text and not self.carried:
            with self.assistant.history_lock:
                if self.history_entry is None:
                    self.history_entry = {
                        "request": self.request_text[:600],
                        "reply": self.planned_speech[:400],
                        "actions": self.assistant.history_actions(self.action_records),
                        "action_status": "check_current_state",
                        "route": self.route,
                        "at": round(time.time()),
                    }
                    self.assistant.history.append(self.history_entry)
                self.history_entry["reply_status"] = "interrupted; reply may only have been partly heard"
                if self.assistant.memory:
                    self.assistant.memory.save_recent(self.assistant.history)
            if self.commit is None or self.commit.is_set():
                self.review_outcome("interrupted")
        if self.finished.is_set() or self.cancelled.is_set():
            return
        speculative = self.commit is not None and not self.commit.is_set()
        if self.recording:
            self.recording.pipeline_event(
                {
                    "stage": "speculation.cancelled" if speculative else "cancelled",
                    "reason": reason,
                    "elapsed_ms": round((time.perf_counter() - self.started) * 1000, 2),
                }
            )
        self.mark(
            "cancelled",
            name="attempt.cancelled" if self.root is not None else "turn.cancelled",
            reason=reason,
            speculative=speculative,
        )
        self.cancelled.set()
        if self.progress_voice:
            self.progress_voice.cancel()
        self.assistant.log(
            "assistant.speculation_cancelled" if speculative else "assistant.cancelled",
            session=self.owner,
            reason=reason,
        )
        if self.root is None:
            self.turn_over()

    FAILURE_REPLY = "Sorry, something went wrong with that one. Please try again."

    def speak_failure(self):
        """A committed turn must never end in silence. Speculative attempts wait
        for their commit (as normal replies do); a cancelled one stays quiet."""
        if self.final_speech_started:
            return False
        if self.commit is not None:
            while not self.commit.wait(0.05):
                if self.cancelled.is_set():
                    return False
        if self.cancelled.is_set():
            return False
        if self.progress_voice:
            self.progress_voice.finish()
        self.working_sign(False)
        self.planned_speech = self.FAILURE_REPLY
        try:
            self.signal("reply", self.FAILURE_REPLY, state="error")
            self.session.stream_speech(
                self.assistant.tts.chunks(self.FAILURE_REPLY, self.cancelled, **self.tts_options()),
                self.owner,
                self.cancelled,
            )
            self.final_speech_started = True
            return True
        except Exception as error:
            self.assistant.log(
                "assistant.failure_reply_error",
                session=self.owner,
                error=type(error).__name__,
                detail=str(error)[:200],
            )
            return False

    def review_outcome(self, status, **extra):
        if self.commit is not None and not self.commit.is_set():
            return
        self.assistant.record_outcome(self, status, extra)
