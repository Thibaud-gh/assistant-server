"""DeviceSession: one device's turns, from its microphone to its speaker.

    session = DeviceSession(assistant, play=speaker.write)
    session.start_turn()        # your wake word fired, or a button was pressed once
    session.feed(pcm)           # microphone audio, 16 kHz mono int16, all the time

The session decides when the request ends, answers through `play` and listens for a
follow-up. Everything else a device can do is a keyword option (see the class docstring).

Inside, it is the turn engine (engine.TurnEngine) with one built-in adapter: the engine's
callbacks only queue work, done in order on the session's own thread, so none of your
callables is ever called with the engine's lock held; playback goes through a second
thread, so a slow speaker never holds up the microphone.
"""

from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import queue
import sys
import threading
import time
import uuid

import numpy as np

from .adapter import RATE, Trigger
from .engine import TurnEngine

_TRIGGERS = {"wake_word": Trigger.WAKE_WORD, "wakeword": Trigger.WAKE_WORD, "button": Trigger.BUTTON}
_MISSING = object()
# The open sessions whose actions= the planner offers. The planner's prompt and schema are
# the process's (planner.actions.CATALOG, one "device" set), so sessions open together
# must declare the same actions.
_DECLARING = set()
_DECLARING_LOCK = threading.Lock()


class DeviceSession:
    """A device's turns. Only `assistant` and `play` are needed; each option adds one thing.

    | Option | Default | What it adds |
    | --- | --- | --- |
    | `stop=` | None | a callable that cuts playback now (a new turn, a barge-in, a cancel) |
    | `echo_cancelled=` | False | the microphone is echo-cancelled: speech over a reply may interrupt it |
    | `pause=` / `resume=` | None | callables: hold a reply while a judge decides about speech over it |
    | `device_score_weight=` | 0.0 | weight of the device's end-of-speech score (`session.device_score`) |
    | `screen=` | None | a callable that shows the assistant's pages; taps come back with `session.tap` |
    | `page_libraries=` | None | scripts the device serves to those pages (three.js, say): pages may load them |
    | `heard=` | None | a callable given what an open hand-written skill's listener took |
    | `actions=` / `perform=` | None | the device's own actions (JSON schemas) and what carries one out |
    | `state=` | None | a callable giving the device's state (a dict) to the rules and the planner |
    | `on_event=` | None | a callable given observation events (state, transcripts, plan, reply) |
    | `output_rate=` | 16000 | the sample rate `play` receives |
    | `output_latency_s=` | 0.6 | how long after the last sample given to `play` the reply may be heard |
    | `gate=` | None | a callable that may refuse a new turn (several devices on one recogniser) |

    Advanced: `asr=` (the speech recogniser; default `assistant.asr`), `endpoint=` (your own
    end-of-speech detector: (Endpoint class, ResumeRules class)), `models=` (the CPU models
    of the package's end of speech; default those of the data folder), `log=` (a callable
    `log(event, **fields)` for the engine's log lines) and `tuning=` (a dict of the
    engine's tuned settings, see engine.TurnEngine).

    Calls in: `start_turn()`, `feed(pcm)`, `wake_audio(turn, pcm)`, `device_score(sample, p)`,
    `tap(name, data)`, `close_screen()`, `cancel()`, `close()`. Your callables are called from the session's
    own threads; `perform` and `state` from the assistant's, and must return quickly.
    """

    def __init__(
        self,
        assistant,
        play,
        *,
        stop=None,
        echo_cancelled=False,
        pause=None,
        resume=None,
        device_score_weight=0.0,
        screen=None,
        page_libraries=None,
        heard=None,
        actions=None,
        perform=None,
        state=None,
        on_event=None,
        output_rate=RATE,
        output_latency_s=0.6,
        gate=None,
        asr=None,
        endpoint=None,
        models=None,
        log=None,
        tuning=None,
    ):
        """`assistant`: the assistant_server.Assistant that hears and answers.

        `play(pcm)`: plays reply audio, int16 mono at `output_rate`, in 20 ms pieces paced
        at real time. It may block briefly (a speaker's write).

        `stop()`: drops what the device is still playing. Called when a new turn starts,
        when speech over a reply interrupts it, and on `cancel`. Without it, audio already
        given to `play` plays out.

        `echo_cancelled`: True when the microphone stream no longer contains the device's
        own reply (a hardware or software echo canceller). The session then listens over
        its replies, and speech over one may interrupt it. When False (the default) the
        microphone reaches nothing while a reply may be audible, and only a new
        `start_turn` interrupts a reply; the window after a reply still opens once it has
        played. It can change during the session (`session.echo_cancelled = True` once a
        canceller has settled).

        `pause()` / `resume()`: pause and resume playback without dropping it. Speech over
        a reply then holds the reply while a judge (the assistant's barge-in judge, a
        planner process) decides whether it was meant for the assistant: "ignore" resumes
        it, anything else stops it and answers the new request. Needs `echo_cancelled`;
        both are given together.

        `device_score_weight`: for a device with its own end-of-speech detector. Send its
        score with `session.device_score(sample, p)`; 1 counts it as tuned, 0 (the default)
        ignores it and the session decides alone.

        `screen(page)`: shows a page of the assistant's (a saved skill, a picture, a card):
        a dict with "status" and, while open, "name", "page" (the whole HTML document) and
        "data". Touches on it come
        back with `session.tap(name, data)`, its close button with `session.close_screen()`.
        Without it nothing is drawn.

        `page_libraries`: the scripts the device serves to the pages `screen` shows, each
        a skills.pages.PageLibrary(name, url, note) or a dict with those keys:
        `page_libraries=[PageLibrary("three.js", "https://my.device/three.min.js", "A skill
        screen can draw in 3D: ...")]`. A page may then load one with exactly
        <script src="URL"></script> (nothing else external), and the planner reads its
        note on a skill turn. Without it a page loads no external script.

        `heard(name, value, words)`: while a saved skill with a listener is open
        (skills.listeners: one that hears numbers, or its own), the first value its listener
        takes from a request, often while the person is still speaking, is given here at
        once for the page `screen` shows, and the request ends in silence with the device
        listening on. Without it such a skill's requests go to the planner like any other.

        `actions`: what the device can do besides speaking, as JSON action declarations
        ([{"name", "description", "arguments_schema"}], or the path of a JSON file with
        {"actions": [...]}); they are offered to the planner. `perform(action, arguments)`
        carries one out, its arguments already checked against the schema, and returns a
        status ("completed", "error", ...) or a dict {"status", "state"}. The planner offers
        one set of device actions per process: sessions open at the same time declare the
        same actions, and one with other actions raises ValueError.

        `state()`: the device's state as a dict (what is playing, its timers, ...), read
        when a turn needs it.

        `on_event(event)`: a dict {"event": name, ...}: "state" (state: listening, thinking,
        speaking or idle), "refused" (reason: the gate said no), "cancelled" (turn_id,
        reason), and the assistant's events for this session's turns (transcript.partial,
        transcript.final, endpoint.proposed, plan.ready, reply.started, turn.ended, ...;
        Assistant.observe lists them).

        `output_rate`: the rate `play` receives (resampled from the voice's 16 kHz).

        `output_latency_s`: how long the device's speaker may still be playing after the
        last sample was given to `play` (its buffer). The window after a reply starts, and
        a microphone without echo cancellation is heard again, only after it.

        `gate(trigger)`: asked before every new turn ("button", "wakeword", "followup",
        "bargein"): None to go ahead, or a sentence why not ("refused" event).
        """
        if assistant is None:
            raise TypeError(
                "DeviceSession needs an assistant: DeviceSession(Assistant(), play=speaker.write)"
            )
        if not callable(play):
            raise TypeError("play must be a callable that plays int16 audio, such as a speaker's write")
        asr = asr if asr is not None else getattr(assistant, "asr", None)
        if asr is None:
            raise ValueError(
                "DeviceSession needs a speech recogniser: pass asr=..., or use an Assistant that has one"
                " (assistant.asr)"
            )
        if (pause is None) != (resume is None):
            raise ValueError("pause= and resume= go together")
        if perform is not None and not actions:
            raise ValueError("perform= carries out the device's actions: declare them with actions=")
        if actions and perform is None:
            raise ValueError("actions= needs perform=, the callable that carries one out")
        if int(output_rate) <= 0:
            raise ValueError("output_rate must be a positive sample rate")
        tuning = dict(tuning or {})
        config = getattr(assistant, "config", None)
        if config is not None and "voice_people" not in tuning:
            # Who may be speaking: the people enrolled in the assistant's data folder.
            from ..voice_profile import People

            tuning["voice_people"] = People(config.people, log or (lambda *a, **kw: None))
        if endpoint is None and models is None:
            models = _shared_models(tuning.get("data"))

        self.assistant = assistant
        self.output_rate = int(output_rate)
        self._play, self._stop, self._pause, self._resume = play, stop, pause, resume
        self._screen, self._on_event, self._gate = screen, on_event, gate
        self._log = log
        self._work = queue.Queue()
        self._output = queue.Queue()
        self._generation = 0  # playback cut so far: pieces queued before a cut are dropped
        self._timers = []
        self._closed = threading.Event()
        self._turns = OrderedDict()  # this session's turn ids, newest last
        self._state = None
        # Per turn: its last reply handed to play and not yet heard to the end; replies that
        # open the window after them; replies that asked something; ended turns; replies
        # heard to the end, waiting for their turn's end to be reported.
        self._unplayed, self._windows, self._questions, self._ended = set(), set(), set(), set()
        self._drains = {}
        self._interim = 0  # interim speech (an answer given at once) still being heard

        self.engine = _Engine(
            _Adapter(self),
            log,
            assistant=assistant,
            asr=asr,
            endpoint=endpoint,
            models=models,
            echo_cancellation=echo_cancelled,
            device_score_weight=device_score_weight,
            can_pause_playback=pause is not None,
            **tuning,
        )
        self.engine.session_owner = self
        self.engine.output_latency_s = float(output_latency_s)
        self.engine.gateway = _Actions(_declared(actions), perform, state)
        if actions:
            _declare(self, self.engine.gateway.actions)
        if screen is not None:
            # The assistant's turns draw only on a session that has this.
            self.engine.skill_update = self._skill_update
        if page_libraries:
            from ..skills.pages import declare_libraries

            declare_libraries(*page_libraries)
            # The turn adds the libraries' notes to a skill turn on a session marked so.
            self.engine.page_libraries = True
        if heard is not None:
            # A skill's listener (turn.listening) hands values only to a session marked so.
            self.engine.skill_hearing = True
            self.engine.skill_heard = lambda name, number, words, owner=None, ms=None: self._queue(
                self._call, heard, name, number, words
            )
        observe = getattr(assistant, "observe", None)
        self._observer = observe(self._observed) if callable(observe) and on_event is not None else None
        self._threads = [
            threading.Thread(target=self._run, name="device-session", daemon=True),
            threading.Thread(target=self._play_out, name="device-session-playback", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    # Calls in. Each is queued and done in order on the session's thread.

    def start_turn(self, trigger="button"):
        """A turn starts: your wake word fired ("wake_word"), or a button was pressed once
        ("button"). Returns the turn's id. A turn already open, or a reply playing, is cut."""
        trigger = _TRIGGERS.get(trigger, trigger)
        turn = str(uuid.uuid4())
        self._queue(self._begin, Trigger(trigger), turn)
        return turn

    def feed(self, pcm):
        """Microphone audio: int16 mono at 16 kHz, any length, all the time."""
        self._queue(self.engine.feed, np.array(pcm, dtype=np.int16).reshape(-1))

    def wake_audio(self, turn, pcm, speech_from=None):
        """Optional: the audio of the wake word that started `turn` (start_turn's id), 16 kHz
        mono int16, from a moment before the word up to where the turn's audio begins (what
        you fed just before start_turn). It helps name a short request's speaker
        (engine.TurnEngine.wake_audio). `speech_from`: the sample of `pcm`
        where your wake word detector located the word, when it knows."""
        self._queue(self.engine.wake_audio, turn, np.array(pcm, dtype=np.int16).reshape(-1), speech_from)

    def device_score(self, sample, probability):
        """The device's own estimate at `sample` (samples fed since the session began) that
        the person has finished speaking (near 1) or is speaking (near 0). Counted with
        `device_score_weight`."""
        self._queue(self.engine.device_score, int(sample), float(probability))

    def tap(self, name, data=None, state=_MISSING):
        """A touch on the page `screen` shows: the page `name` with its new data, and its own
        saved state when it gives one."""
        self._queue(self._tapped, name, data, state)

    def close_screen(self):
        """The person closed the page `screen` shows."""
        self._queue(self._screen_closed)

    def cancel(self, reason="device"):
        """End the open turn now (its capture, its plan, its reply and the listening after it)."""
        self._queue(self._cancel, str(reason))

    @property
    def echo_cancelled(self):
        """Whether the microphone is echo-cancelled now (see __init__); may be set at any time."""
        return self.engine.echo_cancellation

    @echo_cancelled.setter
    def echo_cancelled(self, value):
        self.engine.echo_cancellation = bool(value)

    @property
    def pending(self):
        """Calls queued and not yet done (audio falling behind shows here)."""
        return self._work.qsize()

    def idle(self, timeout=5.0):
        """Wait until everything queued so far is done (for tests and scripts)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._work.unfinished_tasks == 0 and self._output.unfinished_tasks == 0:
                return True
            time.sleep(0.005)
        return False

    def close(self):
        """End every turn and stop the session's threads."""
        if self._closed.is_set():
            return
        self._closed.set()
        _undeclare(self)
        for timer in self._timers:
            timer.cancel()
        if self._observer is not None:
            self.assistant.unobserve(self._observer)
        self.engine.close_turns()
        self._work.put(None)
        self._output.put(None)
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=2)

    # The session's thread.

    def _queue(self, call, *args):
        if not self._closed.is_set():
            self._work.put((call, args))

    def _later(self, seconds, call, *args):
        timer = threading.Timer(seconds, self._queue, (call,) + args)
        timer.daemon = True
        self._timers = [t for t in self._timers if t.is_alive()] + [timer]
        timer.start()

    def _run(self):
        while True:
            item = self._work.get()
            if item is None:
                self._work.task_done()
                return
            call, args = item
            try:
                if not self._closed.is_set():
                    call(*args)
            except Exception as error:  # one bad call must not stop the session
                self._problem("session", error)
            finally:
                self._work.task_done()

    def _problem(self, where, error):
        if self._log is not None:
            self._log("session.error", where=where, error=type(error).__name__, detail=str(error)[:300])
        else:
            print(f"DeviceSession {where}: {type(error).__name__}: {error}", file=sys.stderr)

    def _call(self, callback, *args):
        """One of your callables, its failure reported, never raised into the session."""
        if callback is None:
            return None
        try:
            return callback(*args)
        except Exception as error:
            self._problem(getattr(callback, "__name__", "callback"), error)
            return None

    # Playback, on its own thread.

    def _out(self, kind, payload=None):
        if kind == "stop":
            self._generation += 1
        self._output.put((kind, self._generation, payload))

    def _play_out(self):
        while True:
            item = self._output.get()
            try:
                if item is None:
                    return
                kind, generation, payload = item
                if kind == "play":
                    if generation == self._generation:
                        self._call(self._play, payload)
                else:
                    self._call({"stop": self._stop, "pause": self._pause, "resume": self._resume}[kind])
            finally:
                self._output.task_done()

    # Events.

    def _emit(self, event, **fields):
        if self._on_event is not None:
            self._call(self._on_event, {"event": event, **fields})

    def _set_state(self, state):
        if state != self._state:
            self._state = state
            self._emit("state", state=state)

    def _observed(self, message):
        # The assistant's turn threads, sometimes with a turn's lock held: only queue.
        if message.get("turn_id") in self._turns:
            self._queue(self._call, self._on_event, message)

    def _own(self, turn):
        self._turns[turn] = None
        while len(self._turns) > 64:
            self._turns.popitem(last=False)

    def _settle(self):
        """The state after a reply, a window or a turn ended."""
        engine = self.engine
        brain = engine.brain_turn
        thinking = _working(brain) and getattr(brain, "owner", None) not in self._ended
        if engine.session is not None:
            self._set_state("listening")
        elif self._unplayed or self._interim:
            self._set_state("speaking")
        elif engine.monitor_owner is not None and engine.interactive_waiting:
            self._set_state("listening")
        elif thinking:
            self._set_state("thinking")
        else:
            self._set_state("idle")

    # Turns.

    def _refused(self, source):
        reason = self._call(self._gate, source) if self._gate is not None else None
        if reason:
            self._emit("refused", reason=str(reason), trigger=source)
        return reason

    def _begin(self, trigger, turn):
        if self._refused(trigger.value) or self._closed.is_set():
            return
        self._own(turn)
        try:
            self.engine.begin(trigger, turn)
        finally:
            # A new turn cuts the reply (the engine sends no more of it): what is still
            # playing is dropped at once.
            self._out("stop")
            self._settle()

    def _hand_over(self, turn, next_turn, source, pause):
        """The engine heard more speech on the stream: a barge-in or a request in the window
        after a reply, handed over to a new turn on the same stream."""
        if self._refused(source):
            with self.engine.packet_lock:
                self.engine.handoff_rejected(turn)
            return
        self._out("pause" if pause else "stop")
        self._own(next_turn)
        if self.engine.hand_over(source) is not None:
            self._set_state("listening")

    def _mic_closed(self, turn, monitoring):
        with self.engine.packet_lock:
            self.engine.capture_ended(
                turn, {"session": turn, "reason": "assistant_ready", "monitoring": monitoring}
            )
        if self._state != "speaking":
            self._set_state("thinking")

    def _stopped(self, turn):
        with self.engine.packet_lock:
            self.engine.turn_cancelled(turn, {"session": turn, "reason": "stopped"})
        self._settle()

    def _cancel(self, reason):
        engine = self.engine
        owner, brain = engine.asr_owner, engine.brain_turn
        active = (
            engine.session is not None
            or _working(brain)
            # The end of the reply is still being heard, or the window after it is open.
            or owner in self._unplayed
            or (engine.interactive_waiting and engine.monitor_owner == owner)
        )
        if not active or owner is None:
            return
        self._unplayed.discard(owner)
        with engine.packet_lock:
            engine.turn_cancelled(owner, {"session": owner, "reason": reason})
        self._out("stop")
        self._settle()
        self._emit("cancelled", turn_id=owner, reason=reason)

    # A reply: handed to play, then heard to the end output_latency_s after its last frame.

    def _speaking(self):
        self._set_state("speaking")

    def _interim_sent(self, delay):
        self._interim += 1
        self._later(delay, self._interim_played)

    def _interim_played(self):
        self._interim -= 1
        self._settle()

    def _reply_sent(self, turn, follow_up, listen_ms, delay):
        self._unplayed.add(turn)
        if listen_ms:
            self._windows.add(turn)
        if follow_up:
            self._questions.add(turn)
        self._later(delay, self._reply_played, turn, listen_ms)

    def _reply_played(self, turn, listen_ms):
        self._unplayed.discard(turn)
        data = {"session": turn, "interactive_listening": bool(listen_ms)}
        if listen_ms:
            # The window after the reply opens (the engine closes it after its quiet time).
            with self.engine.packet_lock:
                self.engine.playback_done(turn, data)
        else:
            # Reported once the turn has ended (or 2 s on): its end must still reach here.
            self._drains[turn] = data
            self._later(2.0, self._finish, turn, True)
        self._finish(turn)

    def _turn_ended(self, turn, result):
        self._ended.add(turn)
        listen_ms = result.get("listen_ms")
        if listen_ms and turn not in self._windows:
            # An answer given at once was spoken as interim speech and the turn ends here:
            # the window after it opens now, as after a last reply.
            self._windows.add(turn)
            with self.engine.packet_lock:
                self.engine.playback_done(turn, {"session": turn, "interactive_listening": True})
        self._finish(turn)

    def _finish(self, turn, late=False):
        if turn not in self._unplayed and (late or turn in self._ended):
            data = self._drains.pop(turn, None)
            if data is not None:
                with self.engine.packet_lock:
                    self.engine.playback_done(turn, data)
            if turn in self._questions:
                # The reply asked something: listen again, as for a new turn (unless it was
                # cancelled, or the person has started one meanwhile).
                self._questions.discard(turn)
                if turn == self.engine.asr_owner:
                    self._begin(Trigger.FOLLOW_UP, str(uuid.uuid4()))
                    return
        self._settle()

    # The screen.

    def _skill_update(self, page, owner=None):
        self._queue(self._call, self._screen, dict(page))
        return True

    def _tapped(self, name, data, state):
        store = self.engine.custom_skill_store()
        if store is None:
            return
        try:
            page = store.navigate(name, data)
            if page is None:
                store.tap(
                    name, data, state=None if state is _MISSING else state, has_state=state is not _MISSING
                )
                return
        except ValueError as error:
            self.engine.log("skill.screen_rejected", name=name, error=str(error)[:120])
            page = store.screen()
        self._call(self._screen, dict(page))

    def _screen_closed(self):
        store = self.engine.custom_skill_store()
        self._call(
            self._screen, dict(store.close()) if store is not None else {"status": "closed", "revision": 0}
        )


class _Engine(TurnEngine):
    """The engine as DeviceSession runs it."""

    session_owner = None

    def barge_ready(self):
        # Only with echo cancellation: the session listens over a held reply.
        return bool(
            self.can_pause_playback
            and getattr(self.assistant, "barge_pause", True)
            and self.echo_cancellation
            and self.capture_continuity
            and self.capture_source != "replay"
        )

    def monitor_ended(self, turn):
        super().monitor_ended(turn)
        owner = self.session_owner
        if owner is not None:
            owner._queue(owner._settle)


class _Adapter:
    """The engine's callbacks (adapter.DeviceAdapter). Most are made with the engine's lock
    held, so each only queues work for the session's thread or its playback."""

    def __init__(self, session):
        self.session = session

    def open_reply(self, speech):
        rate = self.session.output_rate
        if rate != RATE:
            from ..resample import Resampler

            speech.state = Resampler(RATE, rate)

    def begin_reply(self, speech):
        self.session._queue(self.session._speaking)
        return True

    def encode_reply_frame(self, speech, sequence, frame):
        frame = np.asarray(frame, dtype=np.int16).reshape(-1)
        return speech.state.process(frame) if speech.state is not None else frame.copy()

    def send_reply_frame(self, speech, pcm):
        if len(pcm):
            self.session._out("play", pcm)
        return True

    def end_reply(self, speech, follow_up=False, listen_ms=None):
        session, turn = self.session, speech.turn_id
        if speech.interim:
            # Interim speech is followed at once by more: reported played now.
            data = {"session": turn, "intermediate": True, "speech_id": speech.speech_id}
            session._queue(session.engine.playback_done, turn, data)
        delay = max(0.0, session.engine.audible_until - time.monotonic())
        if speech.interim:
            session._queue(session._interim_sent, delay)
            return True
        session._queue(session._reply_sent, turn, bool(follow_up), int(listen_ms or 0), delay)
        return True

    def release_reply(self, speech):
        self.session._queue(self.session._settle)

    def resume_reply(self, turn_id, dropped_turn_id):
        if self.session._resume is None:
            return False
        self.session._out("resume")
        self.session._queue(self.session._speaking)
        return True

    def stop_reply(self, turn_id, reason):
        self.session._out("stop")
        return True

    def close_mic(self, turn_id, barge_in, keep_monitoring):
        # The request is over. The microphone goes on streaming; the engine decides what
        # that audio is (a follow-up, a barge-in, or nothing).
        self.session._queue(self.session._mic_closed, turn_id, bool(keep_monitoring))
        return True

    def stop_turn(self, turn_id):
        self.session._queue(self.session._stopped, turn_id)
        return True

    def continue_turn(
        self, turn_id, start_sample, reason, interactive, pause_playback=False, next_turn_id=None
    ):
        if next_turn_id is None:
            return False
        source = "followup" if interactive else "bargein"
        self.session._queue(self.session._hand_over, turn_id, next_turn_id, source, bool(pause_playback))
        return True

    def show_transcript(self, turn_id, result):
        return True

    def transcript_done(self, turn_id):
        return True

    def name_speaker(self, turn_id, speaker_id, name):
        return True

    def ignore_voice(self, turn_id, reason):
        return True

    def recording_enabled(self, turn_id, enabled):
        return True

    def show_progress(self, turn_id, event):
        return True

    def end_turn(self, turn_id, result):
        self.session._queue(self.session._turn_ended, turn_id, dict(result))
        return True


class _Actions:
    """The device's state and declared actions, as the assistant's turns ask for them."""

    def __init__(self, actions, perform, state):
        self.actions, self.perform, self.state = actions, perform, state

    def dispatch(self, request):
        action = request.get("action")
        if action == "skills.state":
            return {"status": "completed", "state": dict(self.state() or {}) if self.state else {}}
        declared = self.actions.get(action)
        if declared is None or self.perform is None:
            return {"status": "unavailable"}
        arguments = dict(request.get("arguments") or {})
        import jsonschema

        try:
            jsonschema.validate(arguments, declared.get("arguments_schema") or {"type": "object"})
        except jsonschema.ValidationError as error:
            return {"status": "error", "error": error.message[:200]}
        result = self.perform(action, arguments)
        if result is None:
            return {"status": "completed"}
        return dict(result) if isinstance(result, dict) else {"status": str(result)}


def _working(turn):
    """Whether an assistant turn is still under way (neither finished nor cancelled)."""
    if turn is None:
        return False
    return not any(
        getattr(getattr(turn, name, None), "is_set", lambda: False)() for name in ("finished", "cancelled")
    )


def _declare(session, actions):
    """Offer the session's actions to the planner; another open session with other actions
    is an error (the planner has one set of device actions per process)."""
    from ..planner.actions import CATALOG, ActionSet

    with _DECLARING_LOCK:
        if _DECLARING and CATALOG.named("device").actions != actions:
            raise ValueError(
                "Another DeviceSession of this process declared other actions=: the planner offers "
                "one set of device actions per process. Close that session first, or declare the same."
            )
        CATALOG.register(ActionSet("device", actions))
        _DECLARING.add(session)


def _undeclare(session):
    """The session closed: its actions go once no open session declares them."""
    from ..planner.actions import CATALOG

    with _DECLARING_LOCK:
        if session in _DECLARING:
            _DECLARING.discard(session)
            if not _DECLARING:
                CATALOG.unregister("device")


def _declared(actions):
    """{name: declaration} from a list of declarations, a dict, or a JSON action file."""
    if not actions:
        return {}
    if isinstance(actions, (str, Path)):
        actions = json.loads(Path(actions).read_text())["actions"]
    if isinstance(actions, dict):
        actions = list(actions.values())
    declared = {}
    for action in actions:
        if not isinstance(action, dict) or not action.get("name") or not action.get("description"):
            raise ValueError("each action needs a name and a description (and an arguments_schema)")
        declared[action["name"]] = dict(action)
    return declared


def _shared_models(data):
    """The data folder's end-of-speech models, loaded now so a missing file says so at once."""
    from ..endpoint.models import shared

    try:
        return shared(data)
    except Exception as error:
        raise RuntimeError(
            "the end-of-speech models could not be loaded from the data folder "
            f"({type(error).__name__}: {error}). Download them first "
            "(python -m assistant_server.models download), or pass endpoint=..."
        ) from error
