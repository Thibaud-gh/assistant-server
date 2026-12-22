"""`AssistantTurn`: one request planned and answered, from its transcript to its reply."""

from __future__ import annotations

import json
import threading
import time
import uuid

from ..planner.actions import CATALOG
from ..planner.contract import Cancelled
from ..progress_speech import ProgressSpeech
from ..skills.routing import is_action as custom_action
from .record import TurnRecord
from .commit import Commit
from .listening import SkillListening
from .planning import Planning
from .reply import Reply
from .text import transcript_key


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
        # A speculative attempt's turn (SpeculativeTurn), or None.
        self.root = root
        # Early answer (spoken before the request has settled): see limits.SETTLE_S.
        self.on_early = on_early
        self.early = False
        self.settle_at = None
        self.confirmed = threading.Event()
        self.settled = threading.Event()
        self.carry = None
        self.carried = False
        # The wake word again and a lone "no" took back the request this turn continued
        # (Carry.drop_on_stop): it ends in silence.
        self.taken_back = False
        self.cloud_pending = False
        self.second_sent = None
        self.speech_over = threading.Event()
        # The attempt whose early answer the final transcript did not bear out, when this one
        # replaces it (SpeculativeTurn._start).
        self.corrects = None
        # Actions sent to the device, including one not yet acknowledged.
        self.actions_begun = []
        # How long the device listens on after this turn's reply (0: not at all).
        self.listen_ms = 0
        # This request was a lone "stop" (lone_stop).
        self.stopping = False
        self.audio_end = None
        self.lock = threading.RLock()
        # The open hand-written skill's listener, offered each hearing (a request's own turn only).
        self.listening = SkillListening(self) if root is None else None
        self.thread = None
        self.finals = {}
        # Other plausible hearings when ASR was unsure; the planner decides.
        self.asr_alternatives = []
        self.recording = session.recording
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
        # What the features keep for this turn (Feature.finish, for check and perform).
        self.extras = {}
        self.memory_changes = []
        # Latest text from the second (streaming) ASR, and for a speculative
        # child the turn that keeps receiving it.
        self.second_text = ""
        self.second_source = None
        self.endpoint_at = None
        self.capture_source = getattr(session, "capture_source", "wakeword")
        self.tool_uses = []
        self.progress_voice = ProgressSpeech(self) if getattr(session, "progress_speech", False) else None
        self.final_speech_started = False
        # What the turn reports: progress lines, its timeline, the sign, its history entry.
        self.record = TurnRecord(self)
        self.signal("listening", "Listening", state="active")
        if root is None:
            self.record.observe("turn.started", trigger=self.capture_source)

    def signal(self, stage, label, state="complete", duration_ms=None, **extra):
        """A progress line for the device and the log (TurnRecord.signal): how the session,
        the features and the progress voice report through the turn."""
        return self.record.signal(stage, label, state=state, duration_ms=duration_ms, **extra)

    def mark(self, event, observed=None, name=None, **values):
        """A line in the turn's timeline (TurnRecord.mark): how the session and the judges
        note what happened through the turn."""
        self.record.mark(event, observed=observed, name=name, **values)

    def second_hearing(self, model, text, final=False):
        """Latest text of the streaming second recogniser (the session passes `final`)."""
        self.record.observe("transcript.second_hearing", model=model, text=text, final=bool(final))
        self.second_text = text

    def end_audio(self):
        self.audio_end = time.perf_counter()
        self.signal("asr", "Finishing recognition", state="active")

    def transcript(self, data):
        """The `transcript.partial` / `transcript.final` event of a recogniser's result."""
        self.record.observe(
            "transcript.final" if data["final"] else "transcript.partial",
            model=data["model"],
            text=data.get("full_text", data["text"]),
            error=bool(data["error"]),
            alternatives=list(data.get("alternatives") or []),
            revision=data.get("endpoint_revision"),
        )

    def listen(self, data):
        """Offer a recogniser's hearing to the open skill's listener (SkillListening)."""
        if self.listening is not None and not data["error"]:
            self.listening.hear(
                data["text"],
                data["model"],
                data["final"],
                bool(data.get("endpoint_revision")) and data["model"] == self.assistant.primary_asr,
                data.get("audio_samples"),
            )

    def result(self, data):
        if self.cancelled.is_set():
            return
        self.listen(data)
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
            self.report_agreement()

    def report_agreement(self):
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
            # The same action of the same turn keeps its id, so a device that is sent it twice
            # carries it out once; a corrected one (another attempt of this turn) has its own.
            else uuid.uuid5(
                uuid.UUID(self.owner), "assistant:%s:%s" % (index, json.dumps(value, sort_keys=True))
            )
        )
        request = {
            "version": 1,
            "request_id": str(identity),
            **value,
            "expires_at_ms": int(time.time() * 1000) + 10000,
            "turn_id": self.owner,
        }
        started = time.perf_counter()
        feature = self.assistant.feature_of(action)
        result = feature.perform(self, action, value["arguments"], identity) if feature else None
        if result is None and custom_action(action):
            # A skill's or a picture's screen replaces the features' screens.
            self.assistant.close_screens()
            store = self.assistant.custom_skills
            arguments = dict(value["arguments"])
            if self.skill_actions:
                # Later skill actions of one plan (open, then update) were made
                # from the same observed revision; the first one is the guard.
                arguments["expected_revision"] = store.revision()
            self.skill_actions += 1
            result = self.show_screen(store.apply(action, arguments, str(identity)))
            # The new screen carries no "working on it" sign.
            (self.root or self).record.sign_shown = False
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

    def show_screen(self, screen):
        """Put a screen on the device, when it has one ({"status", "revision", "name", "page",
        "data"}, as the skill store gives them); returns the result of the action that did."""
        publish = getattr(self.session, "skill_update", None)
        if publish:
            publish(screen, self.owner)
        return {"status": "completed", "state": {k: screen.get(k) for k in ("status", "revision", "name")}}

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
        for feature in self.assistant.features:
            feature.observe(self, state)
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
                for feature in self.assistant.features:
                    feature.context(self, state)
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
        """Plan and answer `text`: Planning, Commit, Reply, then the turn's record of it."""
        self.request_text = text
        try:
            if error or not text.strip():
                self.signal(
                    "error", "No usable " + self.assistant.primary_asr.title() + " transcript", state="error"
                )
                return
            answer = Planning(self).make(text)
            if not Commit(self).carry_out(answer):
                return
            Reply(self).speak(answer)
            self._finish(answer)
        except Cancelled:
            pass
        except Exception as error:
            self._fail(error)
        finally:
            self._end()

    def _finish(self, answer):
        """The answer has been said: the summary line, the history entry and the outcome."""
        plan, failed = answer.plan, answer.failed
        if self.audio_end:
            self.metrics["pipeline_after_eof_ms"] = round((time.perf_counter() - self.audio_end) * 1000, 2)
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
            entry, kept = self.record.remember(answer.text, plan, failed)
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
            self.record.save_history()
            self.review_outcome("failed" if failed else "completed")

    def _fail(self, error):
        """The turn failed: logged, and the failure notice said once it is committed."""
        detail = str(error)[:300]
        self.assistant.log("assistant.error", session=self.owner, error=type(error).__name__, detail=detail)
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
        Reply(self).speak_failure()
        rejected = getattr(error, "rejected_plan", None)
        self.review_outcome(
            "failed",
            error=type(error).__name__,
            error_detail=detail,
            **({"rejected_plan": rejected} if rejected is not None else {}),
        )

    def _end(self):
        """Whatever happened: the turn is finished, and a committed one tells the device."""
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
            self.record.turn_over()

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

    def wait_barge(self):
        """A request heard over a paused reply is committed only once the barge-in judge
        has said it was meant for the assistant; "ignore" drops it."""
        barge = getattr(self.root or self, "barge", None)
        if barge is None or barge.verdict == "continue":
            return
        self.mark("barge.awaited")
        if barge.wait(self.cancelled) != "continue":
            raise Cancelled()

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
            self.record.remember_interrupted()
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
            self.record.turn_over()

    def review_outcome(self, status, **extra):
        if self.commit is not None and not self.commit.is_set():
            return
        self.assistant.record_outcome(self, status, extra)
