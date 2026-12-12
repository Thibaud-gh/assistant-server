"""`Reply`: saying the answer, or the line that says something went wrong.

`speak` says a carried-out answer: its words in its voice style (the failure line,
plainly, when an action was not confirmed), as a question the device opens a capture
for, as an early answer the request may still continue past, or as the last word of the
turn, after which the device listens on a moment (`listen_after`). Then a saved skill's
screen closes, and an early answer waits for its request to settle and for its held
actions. A rule's line is synthesised ahead, while its actions run (`prepare`, `Line`),
and played once they are confirmed. `speak_failure` says the failure notice when the turn
failed, so that a committed turn never ends in silence.

Reply reads and writes the turn it is made with (its metrics, listen_ms, whether the
final speech started) and speaks through the turn's session and the assistant's voice.
"""

import queue
import threading
import time

from ..planner.contract import Cancelled
from . import limits

FAILURE_REPLY = "Sorry, something went wrong with that one. Please try again."
# Said instead of the reply when the device did not confirm an action.
ACTION_FAILED = "I couldn't confirm that action on the device. Please check before trying again."


class Reply:
    def __init__(self, turn):
        self.turn = turn

    def speak(self, answer):
        """Say a carried-out answer (Commit.carry_out) and see its turn through to the end
        of what it said. answer.failed is set when held actions were not confirmed."""
        turn = self.turn
        plan = answer.plan
        turn.record.working_sign(False)
        # The fast route now speaks too: a brief confirmation, or the failure line.
        if turn.route in (turn.assistant.planner_route, "fast"):
            ack_wait = time.perf_counter()
            if turn.progress_voice:
                turn.progress_voice.finish()
            turn.metrics["ack_drain_wait_ms"] = round((time.perf_counter() - ack_wait) * 1000, 2)
            speech = ACTION_FAILED if answer.failed else plan["speech"]
            # The notice that something went wrong is said plainly, not in the excited
            # or sarcastic voice chosen for the reply it replaces.
            style = None if answer.failed else plan.get("voice")
            # After the turn (spoken or silent) the device keeps listening for a
            # moment: what is said then is a new request and needs no wake word.
            turn.listen_ms = 0 if answer.failed else self.listen_after()
            if answer.line is not None and answer.failed:
                # Made while the actions ran: it would claim what the device did not do.
                answer.line.drop()
                answer.line = None
            if speech:
                self.say(answer, speech, style)
        if not answer.failed and any(a["action"] in ("skill.save", "picture.save") for a in plan["actions"]):
            self.close_saved_skill(plan.get("speech", ""))
        if turn.early and not getattr(turn, "heard_only", False):
            # A number handed to a skill's page (Planning.heard) does not settle: the turn
            # ends now, so the next answer is a request of its own, never joined to this one.
            self.settle(answer)

    def prepare(self, answer):
        """A rule's line, known before its actions run and saying nothing of their result,
        starts to be synthesised now, while the device carries them out (`Line`). None for
        any other answer: a planner's reply, silence, a line a memory update may replace."""
        turn, plan = self.turn, answer.plan
        if not (
            answer.rule_answer
            and plan["actions"]
            and plan.get("speech")
            and not plan.get("memory_updates")
            and turn.route in (turn.assistant.planner_route, "fast")
        ):
            return None
        # Its own mark: `tts.request` stays one per line said, when it is sent to be heard.
        turn.mark("tts.ahead", words=len(plan["speech"].split()))
        turn.signal("tts", "Preparing " + turn.assistant.voice_label(), state="active")
        return Line(self, plan["speech"], plan.get("voice")).start()

    def say(self, answer, speech, style):
        """The reply's words to the voice and the device, timed."""
        turn, assistant = self.turn, self.turn.assistant
        turn.final_speech_started = True
        turn.signal("reply", speech)
        voice = assistant.voice_label()
        line = answer.line
        if line is not None and line.speech != speech:
            line.drop()
            line = None
        if line is None:
            line = Line(self, speech, style)
            turn.signal("tts", "Preparing " + voice, state="active")
        started = line.started
        turn.metrics["plan_ready_to_tts_ms"] = round((started - answer.ready_at) * 1000, 2)
        turn.metrics["commit_to_tts_ms"] = round((started - answer.committed_at) * 1000, 2)
        synthesis = line.synthesis

        def chunks():
            first = True
            for audio in line.chunks():
                if first:
                    first = False
                    turn.metrics["tts_first_audio_ms"] = round((time.perf_counter() - started) * 1000, 2)
                    if turn.audio_end:
                        turn.metrics["first_audio_after_eof_ms"] = round(
                            (time.perf_counter() - turn.audio_end) * 1000, 2
                        )
                    turn.mark(
                        "tts.first_audio",
                        took_ms=turn.metrics["tts_first_audio_ms"],
                        observed={"text": speech, "voice": style},
                    )
                    turn.signal("tts", voice + " speaking", duration_ms=turn.metrics["tts_first_audio_ms"])
                yield audio

        follow_up = bool(answer.plan.get("follow_up", False)) and not answer.failed
        listen = {"listen_ms": turn.listen_ms} if turn.listen_ms else {}
        turn.mark(
            "tts.request",
            words=len(speech.split()),
            voice=style,
            **({"ahead": True} if line.ahead is not None else {}),
        )
        if follow_up and turn.listen_ms <= limits.FOLLOW_UP_MS:
            # A question: the device opens an ordinary capture for the answer.
            turn.listen_ms = 0
            turn.session.stream_speech(chunks(), turn.owner, turn.cancelled, follow_up=True)
        elif turn.early and getattr(turn.session, "progress_speech", False):
            # Not the last word of the turn: the device keeps listening
            # for a continuation until the request has settled.
            turn.session.stream_speech(chunks(), turn.owner, turn.cancelled, intermediate=True)
        else:
            turn.session.stream_speech(chunks(), turn.owner, turn.cancelled, **listen)
            turn.speech_over.set()
        turn.mark("speech.end")
        turn.metrics.update(
            tts_compute_ms=round(synthesis["compute_ms"], 2),
            speech_audio_ms=round(synthesis["audio_ms"], 2),
        )
        turn.signal("tts", "Speech generated", duration_ms=turn.metrics["tts_compute_ms"])

    def synthesis(self, speech, style, on_chunk):
        """The voice's audio for `speech` in `style`, as it is made."""
        turn, assistant = self.turn, self.turn.assistant
        options = {"on_chunk": on_chunk, **self.tts_options()}
        spoken = speech
        if getattr(assistant.tts, "styles", False):
            if style:
                options["style"] = style
        else:
            # A voice that cannot laugh or sigh would read the words out.
            spoken = assistant.unstyled(speech)
        return assistant.tts.chunks(spoken, turn.cancelled, **options)

    def settle(self, answer):
        """An early answer: wait until its request can no longer continue, then for the
        actions it held; the failure line when they were not confirmed."""
        turn, held = self.turn, answer.held
        if turn.cancelled.is_set():
            raise Cancelled()
        if not getattr(turn.session, "progress_speech", False):
            turn.speech_over.set()
        turn.wait_settled()
        if held:
            held["thread"].join(15)
            if held.get("cancelled"):
                raise Cancelled()
            if not held["ok"]:
                answer.failed = True
                self.speak_line(ACTION_FAILED)

    def listen_after(self):
        """Milliseconds the device keeps listening once this reply has been spoken."""
        turn = self.turn
        if not getattr(turn.session, "listens_after_reply", False):
            return 0
        if turn.assistant.custom_skills.conversing():
            return limits.BUILDER_QUIET_MS
        # After "stop" the assistant is quiet and deaf until the wake word: what is said
        # next in the room is not for it.
        return 0 if getattr(turn, "stopping", False) else limits.FOLLOW_UP_MS

    def close_saved_skill(self, speech):
        """Saving ends the building: once the summary has been spoken the screen goes.
        Interrupted, it stays for the request that interrupted."""
        turn = self.turn
        if turn.cancelled.is_set():
            return
        store = turn.assistant.custom_skills
        screen = store.close_saved()
        if screen is None:
            return
        # "The chart is saved" -> a following "open it" means that skill.
        store.note_reply(speech)
        publish = getattr(turn.session, "skill_update", None)
        if publish:
            publish(screen, turn.owner)
        turn.mark("skill.closed", reason="saved")

    def tts_options(self):
        """What every request to the voice carries: the turn, for a voice that needs it."""
        turn = self.turn
        return {"owner": turn.owner} if getattr(turn.assistant.tts, "needs_owner", False) else {}

    def speak_line(self, text):
        """A line said plainly, as an error (the failure of held actions)."""
        turn = self.turn
        turn.signal("reply", text, state="error")
        turn.session.stream_speech(
            turn.assistant.tts.chunks(text, turn.cancelled, **self.tts_options()), turn.owner, turn.cancelled
        )

    def speak_failure(self):
        """A committed turn must never end in silence. Speculative attempts wait
        for their commit (as normal replies do); a cancelled one stays quiet."""
        turn = self.turn
        if turn.final_speech_started:
            return False
        if turn.commit is not None:
            while not turn.commit.wait(0.05):
                if turn.cancelled.is_set():
                    return False
        if turn.cancelled.is_set():
            return False
        if turn.progress_voice:
            turn.progress_voice.finish()
        turn.record.working_sign(False)
        turn.planned_speech = FAILURE_REPLY
        try:
            turn.signal("reply", FAILURE_REPLY, state="error")
            turn.session.stream_speech(
                turn.assistant.tts.chunks(FAILURE_REPLY, turn.cancelled, **self.tts_options()),
                turn.owner,
                turn.cancelled,
            )
            turn.final_speech_started = True
            return True
        except Exception as error:
            turn.assistant.log(
                "assistant.failure_reply_error",
                session=turn.owner,
                error=type(error).__name__,
                detail=str(error)[:200],
            )
            return False


class Line:
    """A line's audio. Made as it is played; or made ahead (`start`), in a thread of its own,
    while the device carries out the actions it confirms, and held until it is played: the
    device has confirmed them by then, so the line never claims what failed. `drop` stops
    the making when it is not to be said."""

    def __init__(self, reply, speech, style):
        self.reply, self.speech, self.style = reply, speech, style
        self.synthesis = {"compute_ms": 0.0, "audio_ms": 0.0}
        self.started = time.perf_counter()
        self.ahead = None
        self.dropped = threading.Event()

    def synthesized(self, stats):
        with self.reply.turn.lock:
            self.synthesis["compute_ms"] += stats["compute_ms"]
            self.synthesis["audio_ms"] += stats["audio_ms"]

    def start(self):
        self.ahead = queue.Queue()
        threading.Thread(target=self._make, name="assistant-line-ahead", daemon=True).start()
        return self

    def _make(self):
        try:
            source = self.reply.synthesis(self.speech, self.style, self.synthesized)
            try:
                for audio in source:
                    if self.dropped.is_set():
                        break
                    self.ahead.put(audio)
            finally:
                close = getattr(source, "close", None)
                if close:
                    close()
        except Exception as error:
            self.ahead.put(error)
        finally:
            self.ahead.put(None)

    def chunks(self):
        if self.ahead is None:
            yield from self.reply.synthesis(self.speech, self.style, self.synthesized)
            return
        while True:
            value = self.ahead.get()
            if value is None:
                return
            if isinstance(value, Exception):
                raise value
            yield value

    def drop(self):
        self.dropped.set()
