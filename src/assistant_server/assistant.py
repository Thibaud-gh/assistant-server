"""The shared assistant: rules, planner, recogniser, voice, memory, skills, and the history.

One `Assistant` per install. Built with no arguments, everything comes from defaults and
the data folder (assistant_server.config):

    from assistant_server import Assistant, DeviceSession

    assistant = Assistant()
    session = DeviceSession(assistant, play=speaker.write)

A device session (assistant_server.session) asks it for a turn when listening starts
(`begin(session, turn_id)`); the turn hears, plans, carries out and speaks
(assistant_server.turn). What it can do beyond talking is its features
(assistant_server.features): `Assistant(features=[...])`. The hooks below are the
integration's policy and wording (which action waits, what a rule's reply says, a journal);
it subclasses to change them.
"""

from __future__ import annotations

from collections import deque
import threading
import time

from . import defaults, services
from .asr.limits import MAX_CAPTURE_SECONDS
from .config import current
from .features import register
from .judges import resume as resume_rules
from .memory.lists import RECENT_INTERACTION_LIMIT
from .planner.contract import Cancelled, CloudUnavailable
from .rules import Decision, default_rules, first_answer_rule, unavailable_reply
from .turn import AssistantTurn, Lane, SpeculativeTurn, limits as turn_limits

# A name said or answered this recently is in use: the recogniser favours it more.
RECENT_NAME_S = 300


def recent_words(entry):
    """The words of an exchange (request and reply), lower case, for finding a name in it."""
    text = str(entry.get("request") or "") + " " + str(entry.get("reply") or "")
    return " ".join("".join(c.lower() if c.isalnum() or c == "'" else " " for c in text).split())


class Assistant:
    """The shared assistant. Every argument is optional; what is not given is built from
    the data folder the first time it is used, so `Assistant()` itself is cheap.

    planner: answers what the rules do not: `ask(text, state, cancel, progress=, timeout=)
        -> (plan, metrics)`, with the optional hooks `start()` (with
        `started`, called by prepare()), `listening(custom=)`, `idle()`,
        `committed(session=, at=, speech=)` and `close()`.
        Default: the Claude CLI planner (planner.claude_cli.ClaudeCLIPlanner: Sonnet, on
        the `claude` command's own sign-in).
    rules: one list of rules tried before the planner (assistant_server.rules): answer
        rules (`Rule`) and command rules (`classify(text, state) -> Decision`). Default:
        `default_rules()`: thanks, "say that again" and the time. `[]`: every request goes
        to the planner.
    asr: the recogniser the device sessions share: `begin(turn, publish, complete)` returns
        the turn's audio sink (asr.recognisers.Recognisers). Default: Qwen and the streaming
        second hearing (Nemotron) on the GPU (defaults.RECOGNISERS).
    tts: the voice (assistant_server.tts.TTS: `chunks(text, cancel, ...)` yielding int16
        audio at 16 kHz). Default: Breeze TTS 2 on the GPU, speaking as Young Velvet
        (tts.breeze.BreezeVoice): the planner chooses a style for each reply (the voice's
        `styles = True`), and the voice takes turns on the GPU with the default recognisers (its
        `share_gpu`, before the first capture: prepare() does it, and loads the voice).
    memory: memories and preferences (memory.lists.MemoryLists). Default: in the data
        folder.
    skills: the saved skills (skills.store.SkillStore; `assistant.custom_skills`).
        Default: in the data folder.
    features: what it can do beyond talking (features.Feature), in the order they are asked.
        Default: the services of the user's own accounts (services.services(): the calendar,
        travel times, music). `[*services(), MyFeature()]` adds one.
    config: the data folder (config.Config). Default: `config.current()`.
    log: `log(event, **fields)` for the pipeline's events. Default: none.

    A part given as False is left out (None): `memory=False` keeps no memories. When a
    default cannot be built (a model not downloaded, the `claude` command missing, no GPU),
    the error says what to run.
    """

    # The route of a plan the planner made, as the history the planner reads back names it.
    planner_route = "planner"
    # The rules' name in the planner's metrics ("<name>-to-<planner>") and the log.
    rules_name = "rules"
    # A request whose state carries one of these is the planner's, not an answer rule's
    # (an unsure hearing: a rule would act on the top guess alone).
    hold_rules = ("asr_alternatives",)
    # While these are set, a planner's tool call is not announced ("Let me check.").
    quiet_tools = ("_custom_skill_request",)
    # Actions that are harmless or trivially repeated: carried out at once with an early
    # answer. Every other action waits until the request has settled (turn.limits.SETTLE_S).
    immediate_actions = frozenset()
    # Prefixes of device actions that a rule still carries out while a saved skill is open
    # ("music." for "Stop the music."); others go to the planner with the skill. None by
    # default: every request beside an open skill is planned.
    commands_beside_skills = ()
    # Whether the recognisers are told the names the users chose (expected_words).
    favour_names = True
    # The capture limit in seconds (the session's, or the device's own when it is shorter): a
    # capture this long ran into it, and the planner is told.
    capture_limit_s = MAX_CAPTURE_SECONDS
    # The wake word, left out when a request it cut short is joined to what follows.
    wake_word = None
    # The progress label of the planner's catalog lookups.
    catalog_label = "catalog search"
    # The judge of resumes (assistant_server.judges.resume): whether it acts, the
    # module-like object that holds its rules (AFTER_S, ROUNDS, rule(first, now),
    # question(...)) and a factory of judge processes (make_judge). Each question is a
    # `claude` process of its own; one that cannot start, fails or is late changes nothing
    # (the longer request is planned). False: a resume drops the plan in the making.
    resume_judge = True
    judge_rules = resume_rules
    judge_factory = None
    # The barge-in pause: on a device that can pause its speaker (pause=, resume= and
    # echo_cancelled=True), speech over the reply holds it while a judge decides; a failed
    # or late judge counts as "continue". False: speech over the reply cuts it.
    barge_pause = True
    barge_judge_factory = None

    def __init__(
        self,
        planner=None,
        rules=None,
        asr=None,
        tts=None,
        memory=None,
        skills=None,
        config=None,
        log=None,
        features=None,
    ):
        self.config = config or current()
        self.log = log or (lambda *a, **kw: None)
        self.rules = default_rules() if rules is None else list(rules)
        self.features = list(services.services() if features is None else features)
        register(self.features)
        self.planner = planner
        self._asr = asr
        self._own_asr = False
        self._tts = tts
        self._offer_styles(tts)
        self._memory = memory
        self._custom_skills = skills
        self._label = None
        self._primary_asr = None
        self._asr_models = None
        # Given memory: its recent exchanges now; the default memory's on first use.
        self._history = (
            deque(memory.load_recent() if memory else [], maxlen=RECENT_INTERACTION_LIMIT)
            if memory is not None
            else None
        )
        self.history_lock = threading.Lock()
        # The last two replies as planned, in full (turn.commit.Commit.own_echo repeats one).
        self.said = []
        # Callbacks that observe the turns (observe).
        self.observers = []
        # A request cut short by more speech or by the wake word said again;
        # the turn that follows continues the same sentence (see `Carry`).
        self.unfinished = None
        self.unfinished_lock = threading.Lock()

    # The parts, built from the data folder on first use when not given.

    @property
    def planner(self):
        if self._planner is None:
            self.planner = defaults.planner(self.config, self.log)
        return self._planner or None

    @planner.setter
    def planner(self, value):
        self._planner = value
        if hasattr(value, "features"):
            # The planner offers what this assistant can carry out.
            value.features = self.features

    @property
    def asr(self):
        if self._asr is None:
            self._asr = defaults.recogniser(self.config, self.log)
            self._own_asr = True
            self._share_gpu()
        return self._asr or None

    @property
    def tts(self):
        if self._tts is None:
            self._tts = defaults.voice(self.config, self.log)
            self._offer_styles(self._tts)
        return self._tts or None

    @tts.setter
    def tts(self, value):
        self._tts = value
        self._offer_styles(value)

    def _offer_styles(self, voice):
        """A voice that performs the delivery styles (`styles = True`) lets the planner choose
        one per reply, from tts.styles.VOICES (plan["voice"], planner.actions.CATALOG.voices),
        and the planner is told how. An integration that set its own choices keeps them."""
        if voice and getattr(voice, "styles", False) is True:
            from .planner.actions import CATALOG
            from .tts.styles import VOICES

            if CATALOG.voices == ("normal",):
                CATALOG.voices = VOICES

    def _share_gpu(self):
        """A voice on the GPU takes turns with the recognisers this Assistant built (its
        `share_gpu`). Only before the first capture, so only from prepare() and when the
        recognisers are built: a voice given or built later runs alone on the GPU."""
        voice, asr = self._tts, self._asr
        share = getattr(voice, "share_gpu", None) if voice else None
        if callable(share) and asr and self._own_asr and getattr(voice, "gpu", None) is None:
            share(asr)

    @property
    def memory(self):
        if self._memory is None:
            self._memory = defaults.memory(self.config)
        return self._memory or None

    @memory.setter
    def memory(self, value):
        self._memory = value

    @property
    def history(self):
        if self._history is None:
            memory = self.memory
            self._history = deque(memory.load_recent() if memory else [], maxlen=RECENT_INTERACTION_LIMIT)
        return self._history

    @property
    def custom_skills(self):
        if self._custom_skills is None:
            self._custom_skills = defaults.skills(self.config)
        return self._custom_skills

    @custom_skills.setter
    def custom_skills(self, value):
        self._custom_skills = value

    @property
    def label(self):
        """The planner's name in the progress labels."""
        return self._label or getattr(self.planner, "label", None) or "Planner"

    @label.setter
    def label(self, value):
        self._label = value

    @property
    def asr_models(self):
        """Every recogniser the sessions run (with two, the second hearing is weighed)."""
        if self._asr_models is not None:
            return self._asr_models
        if self._asr is None:
            return defaults.RECOGNISERS
        return tuple(getattr(self._asr or None, "models", None) or ("qwen",))

    @asr_models.setter
    def asr_models(self, value):
        self._asr_models = tuple(value)

    @property
    def primary_asr(self):
        """The recogniser whose transcripts are planned ("qwen" can also be asked to confirm
        the words up to an end of speech)."""
        if self._primary_asr is not None:
            return self._primary_asr
        return getattr(self._asr, "primary", None) or self.asr_models[0]

    @primary_asr.setter
    def primary_asr(self, value):
        self._primary_asr = value

    def prepare(self):
        """Build every part now (the planner, the recogniser, the voice, the stores), so the
        first request waits for none of them and a missing one fails at once, and start the
        planner (its `start()`, unless it says it has `started`): the default lists the
        account's connectors there, and starts its processes when listening starts only
        once it has. Returns self."""
        self.planner, self.asr, self.tts, self.memory, self.custom_skills, self.history
        self._share_gpu()
        # A voice that loads a model (Breeze TTS 2) loads it now.
        load = getattr(self.tts, "prepare", None)
        if callable(load):
            load()
        start = getattr(self.planner, "start", None)
        if callable(start) and not getattr(self.planner, "started", False):
            start()
        return self

    # The rules, then the planner.

    @property
    def rule_planners(self):
        """Plans these planners give come from rules: committed at once, like device commands."""
        return frozenset(name for rule in self.rules for name in getattr(rule, "planners", ()))

    @property
    def command_rules(self):
        return [rule for rule in self.rules if callable(getattr(rule, "classify", None))]

    def answer_rule(self, text, state):
        """The answer rule that answers this request, or None for the planner."""
        return first_answer_rule(self.rules, text, state, self.hold_rules)

    def rule_route(self, text, state):
        """The name of the answer rule that answers this request ("clock"), or None."""
        rule = self.answer_rule(text, state)
        return rule.name if rule is not None else None

    def ask(self, text, state, cancel=None, progress=lambda *a, **kw: None, timeout=50):
        """The plan for a request no command rule took: an answer rule's, else the planner's.
        Returns (plan, metrics); the turn validates the plan."""
        cancel = cancel or threading.Event()
        if cancel.is_set():
            raise Cancelled()
        started = time.perf_counter()
        rule = self.answer_rule(text, state)
        if rule is not None:
            answer = rule.answer(text, state, cancel, progress)
            if answer is not None:
                plan, metrics = answer
                if "planner_total_ms" not in metrics:
                    metrics = {
                        **metrics,
                        "planner_total_ms": round((time.perf_counter() - started) * 1000, 2),
                    }
                return plan, metrics
        planner = self.planner
        label = getattr(planner, "label", "Cloud")
        unavailable = getattr(planner, "cloud_unavailable_error", None)
        down = unavailable() if callable(unavailable) else None
        if isinstance(down, CloudUnavailable):
            return self._unavailable(down, started)
        acknowledged = []

        def planner_progress(event, **values):
            # A lookup or a screen being drawn takes seconds: say so once. Plain
            # answers arrive in about two seconds and need no acknowledgement.
            if (
                event == "planner.tool"
                and values.get("state") == "active"
                and not acknowledged
                and not any(state.get(key) for key in self.quiet_tools)
            ):
                acknowledged.append(True)
                progress("planner.commentary", text="Let me check.")
            progress(event, **{**values, "planner_label": label})

        if state.get("_custom_skill_request"):
            from .skills.routing import building_request

            if building_request(text, state):
                progress("planner.commentary", text="One moment, I'm working on the screen.")
        try:
            plan, timing = planner.ask(text, dict(state), cancel, progress=planner_progress, timeout=timeout)
        except CloudUnavailable as error:
            return self._unavailable(error, started)
        return plan, {
            **timing,
            "planner": self.rules_name + "-to-" + label.lower(),
            "fallback_model": getattr(planner, "model", None),
            "fallback_label": label,
            "fallback_effort": getattr(planner, "effort", None),
            "planner_total_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    def _unavailable(self, error, started):
        self.log(
            self.rules_name + ".cloud_unavailable",
            reason=getattr(error, "reason", None),
            retry_at=getattr(error, "retry_at", None),
        )
        return unavailable_reply(error, self.validate_plan), {
            "planner": self.rules_name + ".cloud_unavailable",
            "cloud_retry_at": getattr(error, "retry_at", None),
            "planner_total_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    def observe(self, callback):
        """Call `callback(event)` for every event of every turn: a dict with "event" (its
        name), "at" (epoch seconds), "turn_id" and the event's fields. Returns `callback`
        (for unobserve). Observation only: nothing a callback does changes a turn. It is
        called on the turn's own threads, sometimes with the turn's lock held, so it must be
        quick and must not call into the turn; one that raises is logged and skipped.

        Events (turn.EVENT_NAMES maps the timeline's names to these): turn.started (trigger),
        transcript.partial / transcript.final (model, text, alternatives, error, revision),
        transcript.second_hearing (model, text, final), endpoint.proposed (revision),
        endpoint.held (text: words that stop mid-sentence), resume.accepted (reason),
        attempt.started (number, text), judge.asked / judge.rule / judge.verdict (verdict,
        took_ms, ended, why), judge.first_plan_used (why), rule.matched (actions),
        planner.started (second_hearing), planner.ready (planner, took_ms, first_token_ms),
        plan.ready (route, planner, speech, actions, follow_up, voice, memory_updates),
        turn.committed (early), action.started / action.done (action, status),
        memory.changed (changes), reply.started (text, voice, took_ms), reply.ended,
        barge.asked / barge.verdict (verdict, why), settled, attempt.cancelled /
        turn.cancelled (reason), error (error), turn.ended (route, listen_ms, timeline).
        Every other line of a turn's timeline arrives under its own name; each event of the
        timeline also has "ms", its time since listening started."""
        self.observers.append(callback)
        return callback

    def unobserve(self, callback):
        if callback in self.observers:
            self.observers.remove(callback)

    def emit(self, event, **fields):
        """Give one event to the observers (TurnRecord.observe calls it)."""
        observers = list(getattr(self, "observers", ()))
        if not observers:
            return
        message = {"event": event, "at": time.time(), **fields}
        for callback in observers:
            try:
                callback(message)
            except Exception as error:
                self.log("assistant.observer_error", observed=event, error=type(error).__name__)

    def keep_unfinished(self, carry):
        with self.unfinished_lock:
            self.unfinished = carry

    def take_unfinished(self):
        with self.unfinished_lock:
            carry, self.unfinished = self.unfinished, None
        if carry and time.monotonic() - carry["at"] <= turn_limits.CARRY_MAX_AGE_S:
            return carry
        return None

    def expected_words(self, session=None):
        """Names the users chose themselves, for the recogniser to favour: the saved skills
        (and the draft being built), then the session's people."""
        if not self.favour_names:
            return []
        words = list(self.custom_skills.names())
        people = self.people_source(session)
        if callable(people):
            try:
                words += [person["name"] for person in people() if person.get("name")]
            except Exception:
                pass
        return words

    def active_names(self, words, now=None):
        """Those of `words` in use now, favoured more: the skill on screen, and any name
        said or answered in the last minutes (RECENT_NAME_S)."""
        subject = self.custom_skills.subject()
        active = [subject] if subject else []
        now = time.time() if now is None else now
        with self.history_lock:
            recent = [
                entry
                for entry in self.history
                if isinstance(entry, dict) and now - (entry.get("at") or 0) <= RECENT_NAME_S
            ]
        said = " " + " ".join(recent_words(entry) for entry in recent) + " "
        for word in words:
            name = " ".join(recent_words({"request": word}).split())
            if name and " " + name + " " in said and word not in active:
                active.append(word)
        return [word for word in words if word in active]

    def expect_words(self, session):
        """Tell the recognisers, before the request is transcribed."""
        expect = getattr(getattr(session, "recognisers", None), "expect", None)
        if not callable(expect):
            return
        words = self.expected_words(session)
        active = self.active_names(words)
        expect(words, active=active)
        if (words, active) != getattr(self, "expected", None):
            self.expected = (words, active)
            self.log("asr.context", words=words, active=active)

    def forget(self, key):
        """An entry deleted by hand (a menu): no model. The history is tidied as when asked by voice."""
        if not self.memory:
            return []
        self.memory.apply([{"key": key, "value": None}])
        changes = list(self.memory.last_changes)
        self.forgotten(changes)
        return changes

    def forgotten(self, changes):
        """The user removed entries: the planner sees nothing of them any more.

        The lists it is given no longer hold them. In the history, the exchanges
        that saved or changed a removed entry leave, and when it was a
        preference, the replies given while it was in force lose their voice
        tag, so a manner it set is not copied from them (removed, not announced
        as removed). Everything else stays.
        """
        removed = [c for c in changes if c.get("change") == "forgotten"]
        if not removed or not self.memory:
            return
        gone = {c["key"] for c in removed}
        preferences = {c["key"] for c in removed if c.get("kind") == "preference"}

        def made(entry, keys):
            return any(
                change.get("key") in keys and change.get("change") in ("saved", "updated")
                for change in entry.get("memory_changes") or ()
            )

        with self.history_lock:
            entries = list(self.history)
            # A preference saved before the oldest exchange shaped all of them.
            since = next((index for index, entry in enumerate(entries) if made(entry, preferences)), 0)
            kept = []
            for index, entry in enumerate(entries):
                if made(entry, gone):
                    continue
                if preferences and index >= since and "voice" in entry:
                    entry = {k: v for k, v in entry.items() if k != "voice"}
                kept.append(entry)
            self.history.clear()
            self.history.extend(kept)
            self.memory.save_recent(self.history)
        self.planner_hook("forget")

    def expected_custom(self):
        """How saved skills will most likely take part in the request now being spoken, as
        custom_mode_of will say once it is heard (the skill store's expectation)."""
        return self.custom_skills.expected_mode()

    def planner_hook(self, name, **arguments):
        hook = getattr(self.planner, name, None)
        if callable(hook):
            try:
                hook(**arguments)
            except Exception as error:
                self.log("assistant.planner_hook_error", hook=name, error=type(error).__name__)

    def begin(self, session, owner):
        """A turn starts on `session` (a DeviceSession): the turn that will hear and answer it."""
        for feature in self.features:
            feature.begin(session)
        return self.new_turn(session, owner)

    def new_turn(self, session, owner):
        """The turn itself, once every feature knows that a request begins."""
        self.expect_words(session)
        # Planner processes are started when listening starts, not kept idle between turns,
        # for the kind of request the device's state makes likely (expected_custom).
        self.planner_hook("listening", custom=self.expected_custom())
        carry = self.take_unfinished()
        if getattr(session, "speculative_eou", False):
            return SpeculativeTurn(self, session, owner, carry=carry)
        return AssistantTurn(self, session, owner)

    def close(self):
        """Close the planner and the voice, and the recogniser if it was built here."""
        parts = [self._planner, self._tts] + ([self._asr] if self._own_asr else [])
        for part in parts:
            if callable(getattr(part, "close", None)):
                part.close()

    # Hooks: who is speaking.

    def people_source(self, session):
        """The callable that lists the people the session knows ([{"id", "name"}]), or None."""
        return getattr(session, "people", None)

    def speaker_heard(self, turn, who):
        """The person the request's voice was recognised as ({"id", "name"}), or None."""
        return who

    # Hooks: what the planner is given (AssistantTurn.read_context, in this order).

    def observe_state(self, turn, state):
        """The device's state as read, before the clock is added: change it in place."""
        for feature in self.features:
            feature.observe(turn, state)

    def memory_context(self, turn, state):
        """After the user's profile: more of what is remembered."""

    def claims_request(self, turn, state):
        """True when an integration's own mode holds this request: the saved skills are not
        offered and add_context is not called."""
        return False

    def add_context(self, turn, state):
        """Beside the saved skills: what else is on the device (a screen) and request flags."""
        for feature in self.features:
            feature.context(turn, state)

    def finish_context(self, turn, state):
        """The last word on the state (a location, say): returns the state to use."""
        return state

    # Hooks: where a request goes.

    def lane(self, turn, text, state, custom):
        """The features' claims on the request before the rules, as one (`Lane.join`). `custom`:
        the request belongs to the saved skills (they claim it themselves)."""
        lane = Lane()
        for feature in self.features:
            lane = lane.join(feature.lane(turn, text, state, custom))
        return lane

    def classify(self, text, state):
        """The command rules' decision on a request (a device command said in full): the
        first with actions, else no decision."""
        decision = None
        for rule in self.command_rules:
            decision = rule.classify(text, state)
            if decision.actions:
                return decision
        return decision or Decision()

    def lone_stop_actions(self, text, state):
        """(actions, busy) for a lone "stop": the device actions it takes and whether
        something it stops is going on (a sound playing, a timer ringing). None when the
        request is anything else. Default: the first command rule's `stop(text, state)`."""
        stop = next((r.stop for r in self.command_rules if callable(getattr(r, "stop", None))), None)
        return stop(text, state) if stop else None

    def only_stop(self, text):
        """True when the words are nothing but "stop" (said again for emphasis)."""
        check = next(
            (r.only_stop for r in self.command_rules if callable(getattr(r, "only_stop", None))), None
        )
        return bool(check and check(text))

    def rule_reply(self, actions, state, text):
        """The short spoken confirmation of a device command the rules carried out for the
        request `text` (it may say a value the way the request said it)."""
        return "Okay."

    def rule_voice(self, state):
        """A voice style for rule answers (a saved preference may give one), or None."""
        return None

    def planner_label(self, planner, summary=False):
        """The progress label of a plan from `planner` (summary: the label of the turn's
        summary line), or None for the planner's own label."""
        if summary:
            return None
        return next((rule.label for rule in self.rules if planner in getattr(rule, "planners", ())), None)

    # Hooks: the plan.

    def planner_data(self, turn, timing):
        """The planner's metrics for this turn: an integration takes its own data out of
        them (screens to draw) and keeps it in turn.extras."""
        turn.extras.update(timing.get("extras") or {})
        return {k: v for k, v in timing.items() if k != "extras"}

    def validate_plan(self, plan):
        from .planner.actions import CATALOG

        return CATALOG.validate_plan(plan)

    def check_plan(self, turn, plan, text, state):
        """The features' checks of a validated plan: returns the plan to carry out
        (raise ValueError to refuse it)."""
        for feature in self.features:
            plan = feature.check(turn, plan, text, state)
        return plan

    def redo_after_echo(self, action):
        """Whether an action of a reply cut short by its own echo is carried out again."""
        return False

    def on_commit(self, turn, plan):
        """The plan is committed and about to be carried out and spoken."""
        for feature in self.features:
            feature.committed(turn, plan)

    # Hooks: actions.

    def feature_of(self, action):
        """The feature whose action it is, or None (a saved skill's, or the device's)."""
        return next((feature for feature in self.features if action in feature.actions), None)

    def perform(self, turn, action, value, identity):
        """Carry out a feature's action ({"status", "state"}), or None to leave it to the
        saved skills or the device."""
        feature = self.feature_of(action)
        return feature.perform(turn, action, value["arguments"], identity) if feature else None

    def screen_covered(self):
        """True when a feature's screen covers the saved skill's (no "working" sign)."""
        return any(feature.covers_screen for feature in self.features)

    def close_screens(self, keep=None):
        """Another screen is about to be shown: the features' screens close (but `keep`'s)."""
        for feature in self.features:
            if feature is not keep:
                feature.close_screen()

    def retry_action(self, turn, action, index, result):
        """A device result: an integration may try again (returns the result to use)."""
        return result

    def action_applied(self, turn, action, result):
        """An action was accepted."""
        feature = self.feature_of(action["action"])
        if feature:
            feature.applied(turn, action["action"], action["arguments"], result)

    def history_actions(self, actions):
        """The actions as the history keeps them (a skill's screen is not repeated)."""
        from .skills.routing import history_arguments, is_action

        return [
            (
                {**action, "arguments": history_arguments(action["arguments"])}
                if is_action(action["action"])
                else action
            )
            for action in actions
        ]

    # Hooks: speech and records.

    def voice_label(self):
        """The voice's name in the progress labels."""
        return getattr(self.tts, "voice_label", "speech")

    def unstyled(self, text):
        """The words to say with a voice that has no styles (no laughs or sighs to read out)."""
        from .tts.styles import strip_vocal_events

        return strip_vocal_events(text)

    def record_outcome(self, turn, status, extra):
        """A committed turn ended: "completed", "failed" or "interrupted" (a journal)."""

    def make_judge(self):
        """A process of the judge of resumes, started now: judge_factory's, or the public
        judge with its own wording (its working folder: Config.judge)."""
        if self.judge_factory is not None:
            return self.judge_factory()
        return resume_rules.Judge()
