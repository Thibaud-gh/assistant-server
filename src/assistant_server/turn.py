"""One request from the moment listening starts: hearing, rules, planner, actions, speech.

`AssistantTurn` plans and answers one transcript. `SpeculativeTurn` is the turn of a
session that decides end of speech itself: a plan starts at each end-of-speech
proposal, read-only, behind a closed gate, and is replaced while the speaker goes on;
a rule's answer is spoken at once and the request may still continue (settle, carry);
a ready plan is committed when the recogniser confirms its words. Integration
features plug in through the Assistant's hooks (assistant_server.assistant).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import threading
import time
import unicodedata
import uuid

from .memory.lists import MemoryFull
from .planner.actions import CATALOG
from .planner.contract import Cancelled, capture_state
from .progress_speech import ProgressSpeech
from .rules import Decision
from .skills.store import building_request, close_request, is_action as custom_action
from .text_norm import hearing_key

# An answer a rule gives is spoken at once. For this long after the end-of-speech
# proposal the request may still continue: more speech cuts the answer and the
# whole sentence is planned again, and actions that create something wait.
# (In a replayed recording the speaker went on 0.5 s after the proposal and the
# playback-time rule noticed it 1.2 s later, 1.53 s after the proposal.)
SETTLE_S = 2.0
# While the detectors are weighing something that may be the speaker going on,
# the request stays unsettled this much longer, up to SETTLE_MAX_S in all.
CANDIDATE_HOLD_S = 1.0
SETTLE_MAX_S = 4.0
# The device's state is read when the end of speech is proposed; a plan started
# within this time uses that reading instead of asking again (about 65 ms).
STATE_FRESH_S = 2.0
# The streaming second recogniser trails speech by up to ~0.4 s. A plan starts
# without waiting for it and is restarted if, within this window after the
# end-of-speech proposal, it turns out to have heard something else.
SECOND_WINDOW_S = 1.5
# The streaming recogniser's text counts once it has stopped changing for this
# long (or is final). While it is still catching up, each partial text differs
# from the last: counted at once, that restarted the plan two or three times per
# request and answers took 4 to 7 s.
SECOND_STABLE_S = 0.25
# A ready plan asks the recogniser to confirm the words up to the end of speech
# (`SpeculativeTurn._ready`); its answer usually takes 0.1 to 0.6 s. When it takes
# longer the turn goes on without it: the plan answers if the last hearing is its
# words, otherwise the failure notice is said (on a computer short of memory it
# once took about 3 s, and without this limit the turn ended in silence).
READY_CHECK_S = 2.0
# More speech is noticed some time after it began (longer while the reply is
# playing), so speech noticed up to this long after the request settled still
# continues the same sentence. Later than that it interrupts the reply.
CARRY_GRACE_S = 1.0
# How long a cut-short request stays available to the turn that continues it.
CARRY_MAX_AGE_S = 4.0
# After a reply the device keeps listening this long: speech from the same voice
# starts a new request without the wake word.
FOLLOW_UP_MS = 3000
# The skill builder is a back-and-forth: until it ends or this much silence. So is an
# interactive skill while it is open (a quiz). Any other saved skill that is open or
# was talked about keeps the ordinary window.
BUILDER_QUIET_MS = 15000
# A transcript that stops on one of these words stops mid-sentence ("Also, when the."): a
# ready plan for it is not committed until this long after the end-of-speech proposal, so
# a speaker who goes on is heard as going on, not as interrupting the answer. A question
# mark ends a request whatever its last word ("What are you up to?").
UNFINISHED_WORDS = frozenset("the a an and or but when to of for with if because than whether while".split())
UNFINISHED_HOLD_S = 2.0
# Below this likeness the voice is not the assistant's: measured, the users' follow-ups
# and interruptions scored at most 0.21 against its voice, its own echo 0.23 to 0.46.
OWN_VOICE = 0.22


# Observation (Assistant.observe): every line of a turn's timeline (`AssistantTurn.mark`)
# is also an event for the observers, under its own name or under the public name below.
# The events with public names are the stable ones (notes/public-interface-spec.md, 5).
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


class TranscriptUnconfirmed(RuntimeError):
    """A ready plan's words were not confirmed in time, and the last hearing is other words."""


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
    "after three"); only with a voice that sounds like the assistant's (AssistantTurn.own_echo).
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
        # Early answer (spoken before the request has settled): see SETTLE_S.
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
        (skills.store WORKING). It belongs to the whole turn: an attempt restarted while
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
        from .clock_tool import read_clock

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
            from .skills.store import offers_actions

            state["custom_skill"], wanted = self.assistant.custom_skills.context(
                self.request_text, getattr(self, "asr_alternatives", ())
            )
            if getattr(self.session, "three_js", False) and (
                wanted or (state["custom_skill"] or {}).get("status") in ("open", "building")
            ):
                # App 75+ carries three.js for skill screens (skills.store.THREE_JS_NOTE).
                state["_three_js"] = True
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
                recognize_tool = getattr(self.assistant.planner, "fixed_tool_route", None)
                fixed_tool = (
                    recognize_tool(text, state) if lane.fixed_tools and callable(recognize_tool) else None
                )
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
                    plan, timing = self.assistant.planner.ask(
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
            from .skills.store import one_screen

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
                    if follow_up and self.listen_ms <= FOLLOW_UP_MS:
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
        SETTLE_S passed since the end-of-speech proposal or (on a device that stops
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
        """A capture without the wake word whose voice changed person (DesktopEndpoint.cross_talk)."""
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
            return BUILDER_QUIET_MS
        # After "stop" the assistant is quiet and deaf until the wake word: what is said
        # next in the room is not for it.
        return 0 if getattr(self, "stopping", False) else FOLLOW_UP_MS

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


class SpeculativeTurn(AssistantTurn):
    """One audio owner, replaceable read-only plans, one final execution gate."""

    def __init__(self, assistant, session, owner, carry=None):
        super().__init__(assistant, session, owner)
        # The request this turn continues (cut short by more speech, or by the
        # wake word said again): what is heard now is appended to it.
        # The second recogniser's text settles before it counts (SECOND_STABLE_S).
        self.second_changed = 0.0
        self.second_final = False
        self.second_timer = None
        self.second_restart_revision = None
        self.carry = carry
        # What the second recogniser heard in this turn alone.
        self.second_tail = ""
        self.latest_text = carry["text"] if carry else ""
        if carry:
            self.second_text = carry.get("second") or carry["text"]
            self.second_final = True
            self.mark("carry.used", reason=carry.get("reason"), first_part=carry["text"][:200])
            self.signal("endpoint", "Continuing your request", state="active", resumed=True)
        self.mark("listening")
        self.active = None
        self.revision = 0
        self.waiting = False
        self.candidate_text = ""
        self.attempts = 0
        self.invalidations = 0
        self.final_received = False
        self.accepted = None
        self.ready_check = None
        self.doubts_asked = None
        # The first plan, set aside while a judge decides whether more sound adds to
        # the request (Assistant.judge_rules), and whether a verdict went back to it.
        self.base = None
        self.kept_first = False
        # A judge process started at the first plan, so the first question finds it warm,
        # and the words the last verdict was about.
        self.judge_ready = None
        self.judged_key = None
        # Heard over a paused reply: the barge-in this request waits on.
        self.barge = None

    def _invalidate(self, reason):
        previous = self.active
        if previous is not None:
            previous.cancel(reason)
            self.invalidations += 1
            invalidate = getattr(self.assistant.planner, "invalidate", None)
            if invalidate:
                invalidate()
        self.active = None
        return previous

    def endpoint(self):
        with self.lock:
            if self.cancelled.is_set() or self.audio_end is not None or self.accepted is not None:
                return None
            self.revision += 1
            self.waiting = True
            self.endpoint_at = time.perf_counter()
            self._judge_timer(None)
            self.mark("endpoint.proposed", revision=self.revision)
            self.read_state_early()
            self.signal(
                "endpoint", "Possible ending · still listening", state="active", revision=self.revision
            )
            return self.revision

    def resume(self, reason="speech_resumed", voice=None):
        with self.lock:
            if self.cancelled.is_set() or self.audio_end is not None or self.accepted is not None:
                return
            self.revision += 1
            self.waiting = False
            self.mark("endpoint.resumed", reason=reason)
            if not self._set_aside(voice):
                self._invalidate(reason)
            self.signal(
                "endpoint",
                "More speech · updating request",
                state="active",
                revision=self.revision,
                resumed=True,
            )

    def _set_aside(self, voice):
        """More sound reopened the request. Keep the plan in the making instead of
        cancelling it, and have a judge say whether the sound adds anything
        (Assistant.judge_rules). Returns whether the active plan was kept."""
        if not self._judging():
            return False
        kept = False
        if self.base is None:
            child = self.active
            if (
                child is None
                or child.cancelled.is_set()
                or child.commit.is_set()
                or getattr(child, "early", False)
                or not self.candidate_text.strip()
            ):
                return False
            self.base = {
                "child": child,
                "text": self.candidate_text,
                "release": threading.Event(),
                "token": 0,
                "round": 0,
                "timer": None,
                "judge": None,
            }
            # Not cancelled: it goes on being prepared, and waits at its end (`_ready`).
            self.active = None
            kept = True
            self.mark("judge.first_plan_kept", text=self.candidate_text[:200])
        elif self.active is self.base["child"]:
            # A verdict had gone back to the first plan and more sound came: judged again.
            self.active = None
            kept = True
        elif (
            self.active is not None
            and self.base.get("pending") is None
            and (self.base.get("asked") or {}).get("child") is self.active
        ):
            # The newer plan's verdict is still on its way: the plan is kept until it comes.
            # A "continue" then makes it the plan later words are compared with (a confirmed
            # plan plays the first plan's part). Without this a late "continue" was dropped,
            # the plan with it cancelled, and the same words judged again against the first.
            self.base["pending"] = {
                "child": self.active,
                "text": self.candidate_text,
                "token": self.base["asked"]["token"],
            }
            self.mark("judge.verdict_awaited", text=self.candidate_text[:200])
            self.active = None
            kept = True
        base = self.base
        base.update(at=time.perf_counter(), voice=voice, round=0)
        base["token"] += 1  # a verdict still on its way is about older words
        self.kept_first = False
        self._judge_warm(base)
        self._judge_timer(self.assistant.judge_rules.AFTER_S)
        return kept

    def _judging(self):
        """Whether the judge of resumes is on (Assistant.resume_judge)."""
        return getattr(self.assistant, "resume_judge", False) in (True, "on")

    def _judge_warm(self, base):
        """Start the judge's process ahead of its question."""
        if base.get("judge") is not None:
            return
        if self.judge_ready is not None:
            base["judge"], self.judge_ready = self.judge_ready, None
            return
        try:
            base["judge"] = self.assistant.make_judge()
        except Exception as error:
            self.assistant.log(
                "judge.error", session=self.owner, error=type(error).__name__, detail=str(error)[:200]
            )

    def _judge_early(self):
        """The first plan starts: a judge process starts with it, so that a resume's first
        question finds one a few seconds old (a fresh one takes about 2 s to answer fast;
        questions on processes 0.2 to 1.8 s old took 1.2 to 4 s)."""
        if self.judge_ready is not None or not self._judging():
            return
        holder = {}
        self._judge_warm(holder)
        self.judge_ready = holder.get("judge")

    def _judge_unheard(self, child):
        """The plan the judge went back to is ready, and words heard since its last verdict
        were never judged: they are judged now, on what is heard so far, instead of waiting
        for an end of speech or the 3 s timer. The plan waits for that verdict
        only; returns whether a question was asked."""
        with self.lock:
            heard = self.latest_text or ""
            if (
                not self.kept_first
                or self.active is not child
                or child.commit.is_set()
                or self.cancelled.is_set()
                or self.accepted is not None
                or not heard.strip()
                or transcript_key(heard) in (transcript_key(self.candidate_text), self.judged_key)
                or not self._set_aside(None)
            ):
                return False
            self.mark("judge.asked_when_ready", now=heard[:200])
            self._judge(heard, ended=self.waiting)
            return True

    def _judge_drop_ready(self):
        """The turn has its answer or is over: the waiting judge process goes."""
        ready, self.judge_ready = self.judge_ready, None
        if ready is not None:
            ready.close()

    def _judge_timer(self, seconds):
        """(Re)start, or with None stop, the wait after which sound with no end is judged."""
        base = self.base
        if base is None:
            return
        if base.get("timer") is not None:
            base["timer"].cancel()
            base["timer"] = None
        if seconds is not None:
            base["timer"] = threading.Timer(seconds, self._judge_no_end, args=(base, base["token"]))
            base["timer"].daemon = True
            base["timer"].start()

    def _judge_no_end(self, base, token):
        with self.lock:
            if (
                self.base is not base
                or base["token"] != token
                or base.get("pending") is not None
                or self.waiting
                or self.cancelled.is_set()
                or self.accepted is not None
                or self.audio_end is not None
            ):
                return
            base["round"] += 1
            self._judge(self.latest_text or base["text"], ended=False)

    def _judge(self, text, ended):
        """Ask whether `text` adds to the first plan's request; the verdict comes back in
        `_verdict`. Called with the lock held."""
        judge_rules = self.assistant.judge_rules
        base = self.base
        base["token"] += 1
        token = base["token"]
        base["asked"] = {
            "token": token,
            "child": self.active if ended else None,
            "key": transcript_key(text),
            "ended": ended,
        }
        # What code can decide is decided here, the judge not asked (judge_rules.rule): a
        # first hearing of only the wake word or noise.
        verdict, why = judge_rules.rule(base["text"], text)
        if verdict is not None:
            self.mark("judge.rule", verdict=verdict, why=why, ended=ended, now=text[:200])
            threading.Thread(
                target=self._verdict,
                args=(base, token, verdict, 0, text, ended, None, why),
                name="resume-judge",
                daemon=True,
            ).start()
            return
        self._judge_warm(base)
        judge, base["judge"] = base.get("judge"), None
        # A spare, for the question that may follow (the words change, the sound goes on).
        self._judge_warm(base)
        seconds = time.perf_counter() - base["at"]
        asked = judge_rules.question(base["text"], text, seconds, base.get("voice"), ended)
        self.mark("judge.asked", ended=ended, round=base["round"], now=text[:200])

        def work():
            try:
                if judge is None:
                    raise RuntimeError("no judge process")
                verdict, took = judge.ask(asked)
                error = None
            except Exception as failure:  # a judge that fails changes nothing: as before it existed
                verdict, took, error = (
                    "continue",
                    None,
                    "%s: %s" % (type(failure).__name__, str(failure)[:160]),
                )
            self._verdict(base, token, verdict, took, text, ended, error)

        threading.Thread(target=work, name="resume-judge", daemon=True).start()

    def _verdict(self, base, token, verdict, took, text, ended, error=None, rule=None):
        judge_rules = self.assistant.judge_rules
        with self.lock:
            pending = base.get("pending")
            awaited = (
                pending is not None
                and pending["token"] == token
                and self.base is base
                and not self.cancelled.is_set()
                and self.accepted is None
            )
            stale = not awaited and (
                self.base is not base
                or base["token"] != token
                or self.cancelled.is_set()
                or self.accepted is not None
            )
            self.assistant.log(
                "judge.verdict",
                session=self.owner,
                verdict=verdict,
                took_ms=took,
                ended=ended,
                round=base["round"],
                stale=stale,
                error=error,
                first=base["text"][:160],
                now=text[:240],
                awaited=awaited,
                rule=rule,
            )
            if stale:
                return
            self.judged_key = transcript_key(text)
            if awaited:
                self.mark("judge.verdict", verdict=verdict, took_ms=took, ended=ended, awaited=True)
                self.metrics.setdefault("resume_judge", []).append(
                    {"verdict": verdict, "took_ms": took, "ended": ended, "awaited": True, "rule": rule}
                )
                self._settle_awaited(base, pending, verdict)
                return
            self.mark("judge.verdict", verdict=verdict, took_ms=took, ended=ended)
            self.metrics.setdefault("resume_judge", []).append(
                {"verdict": verdict, "took_ms": took, "ended": ended, "rule": rule}
            )
            if verdict == "ignore":
                self._keep_first("judge")
            elif ended:
                # The longer request is the request: the first plan goes, the second is on its way.
                self._judge_end("judge_continued")
                self.invalidations += 1
            elif base["round"] < judge_rules.ROUNDS:
                # Keep listening, and look again if the sound goes on with no end.
                self._judge_warm(base)
                self._judge_timer(judge_rules.AFTER_S)

    def _settle_awaited(self, base, pending, verdict):
        """The verdict on a plan kept through more sound has come. "continue": that plan
        becomes the one later words are compared with, and the first is dropped;
        "ignore": it goes. Then what is heard now is looked at. Called with the lock held."""
        base["pending"] = None
        dropped = None
        if verdict == "ignore":
            dropped = pending["text"]
            pending["child"].cancel("first_plan_kept")
            self.invalidations += 1
        else:
            old = base["child"]
            base["child"], base["text"] = pending["child"], pending["text"]
            if old is not self.accepted:
                old.cancel("judge_continued")
                self.invalidations += 1
            self.mark("judge.rebased", text=pending["text"][:200])
        same = lambda heard: transcript_key(heard) == transcript_key(base["text"])  # noqa: E731
        repeat = lambda heard: dropped is not None and transcript_key(heard) == transcript_key(
            dropped
        )  # noqa: E731
        if self.active is not None and not self.active.commit.is_set():
            if same(self.candidate_text) or repeat(self.candidate_text):
                self._keep_first("same_words" if same(self.candidate_text) else "judge")
            else:
                self._judge(self.candidate_text, ended=True)
        elif self.waiting and self.latest_text:
            if same(self.latest_text) or repeat(self.latest_text):
                self._keep_first("same_words" if same(self.latest_text) else "judge")
            else:
                self._start(self.latest_text)
        else:
            self._judge_timer(self.assistant.judge_rules.AFTER_S)

    def _judge_end(self, reason="superseded"):
        """No more judging in this turn: its timer, its spare process and a plan still
        set aside (unless it is the one answering) go. Called with the lock held."""
        base, self.base = self.base, None
        if base is None:
            return
        if base.get("timer") is not None:
            base["timer"].cancel()
        if base.get("judge") is not None:
            base["judge"].close()
        if base["child"] is not self.accepted and base["child"] is not self.active:
            base["child"].cancel(reason)
        pending = base.get("pending")
        if pending and pending["child"] is not self.accepted and pending["child"] is not self.active:
            pending["child"].cancel(reason)

    def _wait_verdict(self, child):
        """A plan is ready while a judge is still deciding. The first plan, set aside,
        waits to be taken back; a later plan waits until the first is dropped (it is
        cancelled itself if the first is kept). The judge answers or gives up within
        its own time limit."""
        base = self.base
        if base is None:
            return
        if base["child"] is child:
            self.mark("judge.first_plan_ready")
            while not base["release"].wait(0.01):
                if child.cancelled.is_set() or self.cancelled.is_set():
                    raise Cancelled()
            return
        self.mark("judge.later_plan_ready")
        while self.base is base:
            if child.cancelled.is_set() or self.cancelled.is_set():
                raise Cancelled()
            time.sleep(0.01)

    def _keep_first(self, why):
        """Nothing new was added: the first plan is the answer again. Called with the lock held."""
        base, self.base = self.base, None
        if base.get("timer") is not None:
            base["timer"].cancel()
        if base.get("judge") is not None:
            base["judge"].close()
        child = base["child"]
        if self.active is not None and self.active is not child:
            self._invalidate("first_plan_kept")
        pending = base.get("pending")
        if pending and pending["child"] is not child:
            pending["child"].cancel("first_plan_kept")
        self.kept_first = True
        self.mark("judge.first_plan_used", why=why)
        if child.cancelled.is_set() or (child.thread is not None and not child.thread.is_alive()):
            # The first plan ended meanwhile (it failed, or was cut): made again from its words.
            self._start(base["text"])
            return
        self.active = child
        self.thread = child.thread
        self.candidate_text = base["text"]
        self.metrics["resume_judge_kept_first"] = why
        self.signal("endpoint", "Nothing new · answering the first request", state="active")
        base["release"].set()

    def read_state_early(self):
        """Ask the device for its state now (the end of speech was just proposed), off
        the planning path: the plan that starts on the next transcript finds it ready."""
        slot = {"done": threading.Event(), "at": time.perf_counter(), "state": None}
        self.device_read = slot

        def work():
            try:
                read = self.dispatch("skills.state", {}, "snapshot")
                if read.get("status") == "completed":
                    slot["state"] = read.get("state", {})
                    self.mark("state.read", took_ms=round((time.perf_counter() - slot["at"]) * 1000, 1))
            except Exception:
                pass
            finally:
                slot["done"].set()

        threading.Thread(target=work, name="assistant-state-read", daemon=True).start()

    def early_state(self):
        """A copy of the state read at the latest end-of-speech proposal, or None when
        there is none recent enough (the plan then reads it itself)."""
        slot = getattr(self, "device_read", None)
        if slot is None or time.perf_counter() - slot["at"] > STATE_FRESH_S:
            return None
        # Already under way: waiting for it ends sooner than starting another read.
        slot["done"].wait(0.4)
        return json.loads(json.dumps(slot["state"])) if slot["state"] is not None else None

    def second_hearing(self, model, text, final=False):
        """Latest text of the streaming second recogniser. Once it has settled, a
        plan already with the planner is restarted, at most once per end-of-speech
        proposal, if it differs from what the planner was given."""
        self.observe("transcript.second_hearing", model=model, text=text, final=bool(final))
        self.second_tail = text
        if self.carry:
            text = join_request(
                self.carry.get("second") or self.carry["text"], text, self.assistant.wake_word
            )
        with self.lock:
            if text != self.second_text:
                self.second_text = text
                self.second_changed = time.perf_counter()
            self.second_final = bool(final)
            if self.second_timer:
                self.second_timer.cancel()
                self.second_timer = None
            if final:
                self._second_settled()
                return
            self.second_timer = threading.Timer(SECOND_STABLE_S, self._second_settled)
            self.second_timer.daemon = True
            self.second_timer.start()

    def settled_second(self):
        """The second recogniser's text, or None while it is still changing."""
        if self.second_final or time.perf_counter() - self.second_changed >= SECOND_STABLE_S - 0.01:
            return self.second_text
        return None

    def _second_settled(self):
        with self.lock:
            child = self.active
            if (
                child is None
                or self.accepted is not None
                or self.cancelled.is_set()
                or child.cancelled.is_set()
                or not child.cloud_pending
                or self.endpoint_at is None
                or time.perf_counter() - self.endpoint_at > SECOND_WINDOW_S
                or self.second_restart_revision == self.revision
                or self.settled_second() is None
            ):
                return
            view = second_view(self.candidate_text, self.second_text)
            if hearing_key(view or "") == hearing_key(child.second_sent or ""):
                return
            self.second_restart_revision = self.revision
            self.metrics["second_hearing_restarts"] = self.metrics.get("second_hearing_restarts", 0) + 1
            self.mark("second.restart", second_hearing=bool(view))
            self.signal("endpoint", "Heard differently · replanning", state="active", replanning=True)
            # The same words: what the first recogniser doubted about them still holds.
            self._start(self.candidate_text, alternatives=child.asr_alternatives)

    def speech_candidate(self):
        """The detectors hear something that may be the speaker going on. An early
        answer's request stays unsettled a little longer, so a timer is not created
        just before the continuation is confirmed."""
        with self.lock:
            child = self.accepted
            if child is None or not child.early or child.settled.is_set() or child.settle_at is None:
                return
            if time.perf_counter() > child.settle_at:
                # The request has settled: later speech interrupts, it does not continue.
                return
            limit = (self.endpoint_at or time.perf_counter()) + SETTLE_MAX_S
            later = min(limit, time.perf_counter() + CANDIDATE_HOLD_S)
            if later > child.settle_at:
                child.settle_at = later
                self.mark("settle.held")

    def ask_doubts(self, child):
        """This plan goes to the planner in the cloud: ask the recogniser now whether it
        is unsure of what it heard, instead of when the plan is ready. Its other
        hearings then reach the planner a few hundred milliseconds into the plan,
        not after it (a second plan would cost 1.6 to 3.3 s).
        The answer arrives in `result` like any transcript of this capture."""
        refresh = getattr(self.session, "refresh_input", None)
        if not callable(refresh) or self.assistant.primary_asr != "qwen":
            return
        with self.lock:
            if (
                self.cancelled.is_set()
                or child.cancelled.is_set()
                or self.active is not child
                or self.accepted is not None
                or not self.waiting
                or child.commit is None
                or child.commit.is_set()
            ):
                return
            # Once for these words: a plan restarted for another reason (the second
            # recogniser's hearing) waits for the same answer. Asking again would
            # only delay it.
            asked = (self.revision, transcript_key(self.candidate_text))
            if asked == self.doubts_asked:
                return
            try:
                refresh(self.owner, self.revision)
            except Exception:
                return
            self.doubts_asked = asked
            self.mark("doubts.request")

    def _early(self, child):
        """A rule answered: commit the capture now and answer, without waiting for
        the transcript to be confirmed. The final transcript confirms it afterwards
        (`result`), and more speech before SETTLE_S continues the same sentence."""
        if not getattr(self.session, "ready_response", False):
            return
        child.wait_barge()
        self._wait_verdict(child)
        with self.lock:
            if self.cancelled.is_set() or child.cancelled.is_set() or self.active is not child:
                raise Cancelled()
            if child.commit.is_set():
                return
            self.accepted = child
            self.waiting = False
            self._judge_end()
            self._judge_drop_ready()
            child.early = True
            child.settle_at = (self.endpoint_at or time.perf_counter()) + SETTLE_S
            self.signal(
                "commit", "Answering now · still listening for more", state="active", listening_for_more=True
            )
        started = time.perf_counter()
        self.mark("early.commit")
        try:
            self.session.commit_input(self.owner, child.cancelled)
        except Exception:
            self.cancel("capture_commit_failed")
            raise Cancelled()
        with self.lock:
            if self.cancelled.is_set() or child.cancelled.is_set() or self.active is not child:
                raise Cancelled()
            self.mark("capture.closed", took_ms=round((time.perf_counter() - started) * 1000, 1))
            self._hand_over(
                child,
                ready_response=True,
                early_response=True,
                ready_to_capture_end_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            child.commit.set()

    def _ready(self, child):
        if not getattr(self.session, "ready_response", False):
            return
        child.wait_barge()
        refresh = getattr(self.session, "refresh_input", None)
        while True:
            self._wait_verdict(child)
            while self._judge_unheard(child):
                self._wait_verdict(child)
            if self._hold_unfinished(child):
                continue
            check = None
            outcome = "answer"
            # A plan the judge went back to is not confirmed against the longer hearing:
            # the words after it were judged to add nothing.
            if callable(refresh) and self.assistant.primary_asr == "qwen" and not self.kept_first:
                with self.lock:
                    if self.cancelled.is_set() or child.cancelled.is_set():
                        raise Cancelled()
                    if child.commit.is_set():
                        return
                    if self.active is not child:
                        if self._held(child):
                            continue
                        raise Cancelled()
                    check = {"child": child, "done": threading.Event(), "target": None}
                    self.ready_check = check
                    check["target"] = refresh(self.owner, self.revision)
                checked = time.perf_counter()
                self.mark("confirm.request")
                outcome = self._await_check(child, check, checked)
                if outcome == "set_aside":
                    continue
                child.metrics["asr_ready_check_ms"] = round((time.perf_counter() - checked) * 1000, 2)
                if outcome == "answer":
                    self.mark("confirm.answer", took_ms=child.metrics["asr_ready_check_ms"])
                else:
                    child.metrics["asr_ready_check_timeout"] = True
            with self.lock:
                if self.cancelled.is_set() or child.cancelled.is_set():
                    raise Cancelled()
                if child.commit.is_set():
                    return
                if self.active is not child:
                    if self._held(child):
                        # More speech set the plan aside while it was being confirmed: it
                        # waits for the judge's verdict, and an "ignore" takes it back as it
                        # is, instead of planning the same words again.
                        self.mark("confirm.set_aside")
                        continue
                    raise Cancelled()
                data = (check or {}).get("data") or {}
                self.note_asr_confidence(data)
                alternatives = list(data.get("alternatives") or [])
                if alternatives == child.asr_alternatives:
                    # The plan was already made with these other hearings (`ask_doubts`).
                    alternatives = []
                # Readiness is now the commit point. Late ASR/final callbacks may
                # update display/recordings, but cannot replace or execute this turn twice.
                self.accepted = child
                self.final_received = True
                self.waiting = False
                self._judge_end()
                self._judge_drop_ready()
                if outcome == "unconfirmed":
                    self.signal("commit", "Could not confirm what I heard", state="error")
                elif alternatives:
                    self.signal("commit", "Unsure what I heard · rechecking", state="active")
                else:
                    self.signal("commit", "Answer ready · responding now", state="active")
            break
        started = time.perf_counter()
        try:
            self.session.commit_input(self.owner, child.cancelled)
        except Exception:
            self.cancel("capture_commit_failed")
            raise Cancelled()
        with self.lock:
            if self.cancelled.is_set() or child.cancelled.is_set() or self.active is not child:
                raise Cancelled()
            self.mark("capture.closed", took_ms=round((time.perf_counter() - started) * 1000, 1))
            child.confirmed.set()
            if alternatives:
                # Unsure hearing: replan with the alternatives rather than commit
                # the speculative plan made from the top guess alone.
                self.metrics.update(
                    ready_response=True,
                    ready_to_capture_end_ms=round((time.perf_counter() - started) * 1000, 2),
                    asr_ready_replan=True,
                )
                self._start(data.get("full_text", data.get("text", self.candidate_text)), True, alternatives)
                self.accepted = self.active
                raise Cancelled()
            self._hand_over(
                child,
                ready_response=True,
                ready_to_capture_end_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            child.commit.set()
        if outcome == "unconfirmed":
            # The capture is closed and the turn committed: the plan's own error path
            # says the failure notice (AssistantTurn.speak_failure), never silence.
            raise TranscriptUnconfirmed(
                "No transcript confirmation within %.1f s and the last hearing is not the planned words"
                % READY_CHECK_S
            )

    def _hold_unfinished(self, child):
        """A ready plan for words that stop mid-sentence waits until UNFINISHED_HOLD_S after
        the end-of-speech proposal: more speech in that time continues the request instead
        of interrupting its answer ("Also, when the." answered at once, and the speaker going
        on taken for a barge-in). Returns True when
        more speech set the plan aside meanwhile (`_ready` then waits for the judge)."""
        if not ends_unfinished(self.candidate_text) or self.endpoint_at is None or self.audio_end is not None:
            return False
        until = self.endpoint_at + UNFINISHED_HOLD_S
        marked = False
        while time.perf_counter() < until:
            with self.lock:
                if self.cancelled.is_set() or child.cancelled.is_set():
                    raise Cancelled()
                if self.active is not child:
                    if self._held(child):
                        return True
                    raise Cancelled()
                if child.commit.is_set() or self.audio_end is not None:
                    return False
                if not marked:
                    marked = True
                    self.mark("unfinished.hold", text=self.candidate_text[-80:])
            time.sleep(0.01)
        return False

    def _hand_over(self, child, head_start=True, **metrics):
        """The attempt that answers takes the turn's end of audio and its metrics, with these
        and how far ahead of the end of audio it started (head_start)."""
        child.audio_end = self.audio_end
        child.metrics.update(
            self.metrics,
            **metrics,
            speculative_attempts=self.attempts,
            speculative_invalidations=self.invalidations,
            speculative_head_start_ms=(
                round(max(0, (self.audio_end - child.started) * 1000), 2)
                if head_start and self.audio_end
                else 0
            ),
        )

    def _held(self, child):
        """Whether the judge holds this plan, set aside by more speech (`_set_aside`)."""
        base = self.base
        return base is not None and (
            base["child"] is child or (base.get("pending") or {}).get("child") is child
        )

    def _await_check(self, child, check, checked):
        """Wait for the recogniser's confirmation of the words a ready plan was made from.
        "answer": it came. "set_aside": more speech took the plan out of the turn while it
        waited (`_ready` then waits for the judge). After READY_CHECK_S without it:
        "timeout" when the last hearing is the plan's words, so the plan answers, and
        "unconfirmed" when it is other words, so the failure notice is said."""
        while not check["done"].wait(0.01):
            if child.cancelled.is_set() or self.cancelled.is_set():
                raise Cancelled()
            with self.lock:
                if check["done"].is_set():
                    break
                if self.active is not child:
                    self.ready_check = None
                    return "set_aside"
                waited = time.perf_counter() - checked
                if waited <= READY_CHECK_S:
                    continue
                self.ready_check = None
                same = transcript_key(self.latest_text or "") == transcript_key(self.candidate_text)
                self.mark("confirm.timeout", took_ms=round(waited * 1000, 1), same_words=same)
                self.assistant.log(
                    "assistant.ready_check_timeout",
                    session=self.owner,
                    waited_ms=round(waited * 1000, 1),
                    same_words=same,
                )
                return "timeout" if same else "unconfirmed"
        return "answer"

    def _start(self, text, committed=False, alternatives=None):
        previous = self._invalidate("transcript_replaced") if self.active else None
        if self.recording:
            self.recording.pipeline_event(
                {
                    "stage": "speculation.input",
                    "request": text[:1200],
                    "revision": self.revision,
                    "committed": committed,
                }
            )
        gate = threading.Event()
        box = []

        def sink(stage, label, **kwargs):
            with self.lock:
                if not box or self.active is not box[0] or self.cancelled.is_set():
                    return False
                if stage == "gpt" and not gate.is_set():
                    label = label + " · speculative"
                return self.signal(
                    stage, label, speculative=not gate.is_set(), revision=self.revision, **kwargs
                )

        child = AssistantTurn(
            self.assistant,
            self.session,
            self.owner,
            commit=gate,
            signal_sink=sink,
            on_ready=self._ready,
            on_early=self._early,
            root=self,
        )
        child.asr_alternatives = list(alternatives or [])
        child.second_source = self
        child.carry = self.carry
        child.endpoint_at = self.endpoint_at
        self.mark("attempt", number=self.attempts + 1, committed=committed, text=text[:200])
        box.append(child)
        self.active = child
        self.candidate_text = text
        self.attempts += 1
        if self.barge is not None:
            # Heard over a paused reply: the first end of speech is what the judge is asked about.
            self.barge.heard(text, ended=True)
        if self.base is None and not committed and self.attempts == 1:
            self._judge_early()
        if self.base is not None and not committed and self.base.get("pending") is None:
            asked = self.base.get("asked") or {}
            if (
                asked.get("ended")
                and asked.get("token") == self.base["token"]
                and asked.get("key") == transcript_key(text)
            ):
                # The same words again (a better hearing restarted the plan): the question
                # already on its way stands, and its verdict is for this plan (asking again
                # would take a judge process still starting up).
                asked["child"] = child
                self.mark("judge.same_question", text=text[:200])
            else:
                self._judge(text, ended=True)
        if committed:
            self._hand_over(child, head_start=False)
            child.confirmed.set()
            gate.set()

        def work():
            # ask() also serializes GPT calls; cancellation of a previous plan
            # must settle before a replacement can alter its thread context.
            if previous and previous.thread:
                while previous.thread.is_alive():
                    if child.cancelled.wait(0.02):
                        return
            if child.cancelled.is_set():
                return
            child.run(text)
            with self.lock:
                if self.active is child and gate.is_set() and not child.cancelled.is_set():
                    self.route = child.route
                    self.metrics.update(child.metrics)
                    self.finished.set()

        child.thread = threading.Thread(target=work, name="assistant-speculative", daemon=True)
        self.thread = child.thread
        child.thread.start()

    def end_audio(self):
        with self.lock:
            super().end_audio()
            self.waiting = False

    def result(self, data):
        with self.lock:
            over = self._result(data)
        if over:
            # No usable transcript: no attempt will end the turn, so it ends here (its
            # timeline written, the planner idle).
            self.turn_over()

    def _result(self, data):
        """A transcript of this capture; True when it ended the turn. Called with the lock held."""
        if self.cancelled.is_set():
            return
        name = data["model"]
        if self.carry and name == self.assistant.primary_asr and not data["error"]:
            self.drop_carry_on_stop(data)
        if self.carry and name == self.assistant.primary_asr and not data["error"]:
            # This turn continues a cut-short request: what is heard now is its second part.
            head, wake = self.carry["text"], self.assistant.wake_word
            data = dict(
                data,
                text=join_request(head, data["text"], wake),
                full_text=join_request(head, data.get("full_text", data["text"]), wake),
                **(
                    {"alternatives": [join_request(head, alt, wake) for alt in data["alternatives"]]}
                    if data.get("alternatives")
                    else {}
                ),
            )
        text = data.get("full_text", data["text"])
        self.transcript(data)
        if name == self.assistant.primary_asr and not data["error"] and text.strip():
            self.latest_text = text
        check = self.ready_check
        if (
            name == self.assistant.primary_asr
            and check
            and check["child"] is self.active
            and (
                data["final"]
                or (check["target"] is not None and data.get("audio_samples", -1) >= check["target"])
            )
        ):
            check["data"] = data
            check["done"].set()
        if not data["final"]:
            if name != self.assistant.primary_asr or data["error"] or self.audio_end is not None:
                return
            if self.accepted is not None:
                return
            if self.kept_first:
                # The judge went back to the first plan. While that plan is still being
                # made, an end of speech with other words is judged again, with a plan
                # for them: the wait for the first plan is used to decide better. Once it
                # is ready, later words do not replace it.
                if not (
                    self.waiting
                    and data.get("endpoint_revision") == self.revision
                    and self.active is not None
                    and not self.active.commit.is_set()
                    and transcript_key(text) not in (transcript_key(self.candidate_text), self.judged_key)
                    and self._set_aside(None)
                ):
                    return
                self._start(text, alternatives=list(data.get("alternatives") or []))
                return
            if self.waiting and data.get("endpoint_revision") == self.revision:
                alternatives = list(data.get("alternatives") or [])
                base = self.base
                if base is not None and transcript_key(text) == transcript_key(base["text"]):
                    # The sound stopped and no word was added: no judge is needed.
                    self._keep_first("same_words")
                elif (
                    base is not None
                    and base.get("pending") is not None
                    and transcript_key(text) == transcript_key(base["pending"]["text"])
                ):
                    # The plan for these words is kept and waits for its verdict.
                    pass
                elif self.active is None:
                    self._start(text, alternatives=alternatives)
                elif (
                    alternatives
                    and transcript_key(text) == transcript_key(self.candidate_text)
                    and alternatives != self.active.asr_alternatives
                    and not self.active.early
                    and not (check and check["child"] is self.active)
                ):
                    # The recogniser is unsure of these words (`ask_doubts`): start
                    # again now with its other hearings, behind the same closed
                    # gate. When the plan is ready they are confirmed, not news.
                    self.note_asr_confidence(data)
                    self.mark("asr.unsure", alternatives=len(alternatives))
                    self.signal(
                        "endpoint", "Unsure what I heard · replanning", state="active", replanning=True
                    )
                    self.metrics["asr_early_doubts"] = True
                    self._start(text, alternatives=alternatives)
                elif transcript_key(text) != transcript_key(self.candidate_text):
                    # ASR can revise its wording during silence. This is not a
                    # new native speech-onset vote. Keep the current endpoint
                    # revision and restart behind the same closed commit gate,
                    # rather than wait until final audio EOF. A change of
                    # punctuation or case alone is the same request.
                    self.mark("asr.revised")
                    self.signal(
                        "endpoint", "Transcript updated · replanning", state="active", replanning=True
                    )
                    self.metrics["asr_revision_replans"] = self.metrics.get("asr_revision_replans", 0) + 1
                    self._start(text, alternatives=alternatives)
            return
        self.finals[name] = data
        if self.accepted is not None and name == self.assistant.primary_asr:
            self.metrics["post_ready_asr_changed"] = plan_text_key(text) != plan_text_key(self.candidate_text)
        elapsed = (time.perf_counter() - self.audio_end) * 1000 if self.audio_end else None
        self.metrics[name + "_after_eof_ms"] = round(elapsed, 2) if elapsed is not None else None
        self.signal(
            "asr." + name,
            name.title() + " final",
            duration_ms=elapsed,
            state="error" if data["error"] else "complete",
        )
        if name == self.assistant.primary_asr and not self.final_received:
            self.note_asr_confidence(data)
        if self.active:
            self.active.metrics.update(self.metrics)
        if name == self.assistant.primary_asr and not self.final_received:
            self.final_received = True
            alternatives = list(data.get("alternatives") or [])
            if data["error"] or not text.strip():
                self._invalidate("invalid_final")
                self.working_sign(False)
                self.signal("error", "No usable " + name.title() + " transcript", state="error")
                self.finished.set()
                if self.barge is not None and self.barge.verdict is None:
                    # Nothing heard over the paused reply: it resumes.
                    self.barge.heard("", ended=True)
                    return True
                self.session.event("assistant.done", {"session": self.owner}, owner=self.owner)
                return True
            child = self.active
            same = (
                child is not None
                and not child.cancelled.is_set()
                and transcript_key(text) == transcript_key(self.candidate_text)
            )
            if same and child.early and (not alternatives or self.same_command(child, alternatives)):
                # The early answer stands: the request may now settle. (It may
                # already have finished; nothing is planned a second time.)
                self.mark("confirmed")
                child.confirmed.set()
            elif (
                same
                and (not alternatives or alternatives == child.asr_alternatives)
                and not child.finished.is_set()
            ):
                self._hand_over(child)
                child.confirmed.set()
                child.commit.set()
            else:
                self.metrics.update(
                    speculative_attempts=self.attempts + 1,
                    speculative_invalidations=self.invalidations,
                    speculative_head_start_ms=0,
                )
                # Unsure final: replan with the alternatives rather than commit
                # a speculative plan made from the top guess alone. An early
                # answer the final transcript does not bear out is cut here.
                self.mark("replan.final", early=bool(child and child.early))
                self._start(text, committed=True, alternatives=alternatives)
                if self.accepted is not None:
                    self.accepted = self.active
        self.compare_finals()

    def same_command(self, child, alternatives):
        """Every other plausible hearing leads to the command the early answer carried out."""
        check = getattr(child, "rule_check", None)
        if not check:
            return False
        actions, state = check
        if child.stopping:
            return all(child.lone_stop(alt, state) is not None for alt in alternatives)
        if any(self.assistant.classify(alt, state).actions != actions for alt in alternatives):
            return False
        # A quick answer with no action (the time, the weather) is already being
        # spoken and planning again gives the same rule's answer: it stands (cut, it
        # would be said a second time).
        return True

    def drop_carry_on_stop(self, data):
        """The wake word said again and then a lone "stop" ends the unfinished request
        instead of continuing it: the first part is dropped and "stop" is the whole
        request (a speaker who says the wake word and "stop" wants to start afresh, not
        to have "stop" joined to what came before). Not when the first part already
        created something (a timer): the planner is told and corrects it, as for any
        continuation."""
        proposed = self.waiting and data.get("endpoint_revision") == self.revision
        if (
            self.carry.get("reason") != "new_wake"
            or not (proposed or data["final"])
            or not self.assistant.only_stop(data.get("full_text", data["text"]))
            or any(a["action"] not in self.assistant.immediate_actions for a in self.carry.get("done", []))
        ):
            return
        self.mark("carry.dropped", reason="lone_stop", first_part=self.carry["text"][:200])
        self.carry = None
        self.latest_text = ""
        self.second_text = self.second_tail

    def unfinished(self, reason):
        """(text, plan) a cancel for `reason` would hand to the next turn, or None: an
        interruption of a reply being spoken is a new request, not a continuation."""
        if reason not in {"speech_barge_in", "new_wake"} or self.cancelled.is_set() or self.finished.is_set():
            return None
        child = self.active
        if self.accepted is None and self.audio_end is None:
            # Still listening, or waiting to see whether the speaker goes on.
            if reason != "new_wake":
                return None
            text, child = self.latest_text, None
        elif child is not None and not child.cancelled.is_set() and not child.finished.is_set():
            unsettled = child.early and time.perf_counter() < (child.settle_at or 0) + CARRY_GRACE_S
            unanswered = reason == "new_wake" and not child.final_speech_started
            if not (unsettled or unanswered):
                # The reply was being spoken: this is an interruption, a new request.
                return None
            text = self.candidate_text
        else:
            return None
        return (text, child) if text.strip() else None

    def carries(self, reason):
        """Whether a cancel for `reason` would continue this request in the next turn."""
        with self.lock:
            return self.unfinished(reason) is not None

    def keep_unfinished(self, reason):
        """More speech, or the wake word again, cut this request short: hand what was
        heard to the turn that follows, so both parts are planned as one sentence."""
        found = self.unfinished(reason)
        if found is None:
            return
        text, child = found
        done = []
        if child is not None:
            # Including an action sent a moment ago and not yet acknowledged.
            done = self.assistant.history_actions(child.actions_begun)
            child.carried = True
        self.carried = True
        self.mark("carry.saved", reason=reason, done=[a["action"] for a in done])
        self.assistant.keep_unfinished(
            {
                "text": text,
                "second": self.second_text,
                "done": done,
                "reason": reason,
                "owner": self.owner,
                "at": time.monotonic(),
            }
        )

    def cancel(self, reason="cancelled"):
        with self.lock:
            self.keep_unfinished(reason)
            self._judge_end(reason)
            self._judge_drop_ready()
            self._invalidate(reason)
            super().cancel(reason)
