"""The shared assistant: rules, planner, voice, memory, skills, and the history.

One `Assistant` per install. A DeviceSession (assistant_server.session) asks it for a
turn when listening starts (`begin(session, turn_id)`); the turn hears, plans, carries
out and speaks (assistant_server.turn).

    from assistant_server import config
    from assistant_server.assistant import Assistant
    from assistant_server.planner.claude_cli import ClaudeCLIPlanner
    from assistant_server.rules import QuickRules

    assistant = Assistant.from_config(
        config.current(), QuickRules(ClaudeCLIPlanner(...)), tts=my_voice, rules=my_rules
    )
    session = DeviceSession(device, log, assistant=assistant, asr=recogniser, endpoint=...)

What it is given:

- planner: `ask(text, state, cancel, progress=, effort=, timeout=) -> (plan, metrics)`, with
  the optional hooks `listening(custom=)`, `idle()`, `committed(session=, at=, speech=)`,
  `invalidate()`, `fixed_tool_route(text, state)` and `close()` (ClaudeCLIPlanner has them;
  QuickRules puts the clock, thanks and "say that again" rules in front of one).
- tts: `chunks(text, cancel, **options)` yielding int16 audio at 16 kHz (assistant_server.tts).
- rules: `classify(text, state) -> Decision` for device commands (assistant_server.rules), or
  None: every request goes to the planner.
- memory: a MemoryLists (assistant_server.memory.lists), or None; custom_skills: a
  CustomSkillStore (assistant_server.skills.store; an empty one in memory by default).

An integration adds its own features by subclassing and overriding the hooks below
(its screens, its own action sets, a journal, its wording); each default is what an
assistant without that feature does.
"""

from __future__ import annotations

from collections import deque
import threading
import time

from .judges import resume as resume_rules
from .memory.lists import RECENT_INTERACTION_LIMIT
from .turn import CARRY_MAX_AGE_S, AssistantTurn, Lane, SpeculativeTurn

# A name said or answered this recently is in use: the recogniser favours it more.
RECENT_NAME_S = 300


def recent_words(entry):
    """The words of an exchange (request and reply), lower case, for finding a name in it."""
    text = str(entry.get("request") or "") + " " + str(entry.get("reply") or "")
    return " ".join("".join(c.lower() if c.isalnum() or c == "'" else " " for c in text).split())


class Assistant:
    """The shared assistant: the rules, the planner, the voice, the memory and the skill
    store, and the history of exchanges. One per install; each device connection's turns
    are made by `begin(session, owner)`. See the module docstring."""

    # The route of a plan the planner made, as the history the planner reads back names it.
    planner_route = "planner"
    # Plans these planners give come from rules: committed at once, like device commands.
    rule_planners = frozenset({"clock.now", "chat.thanks", "chat.repeat"})
    # Actions that are harmless or trivially repeated: carried out at once with an early
    # answer. Every other action waits until the request has settled (turn.SETTLE_S).
    immediate_actions = frozenset()
    # Prefixes of device actions that a rule still carries out while a saved skill is open
    # ("music." for "Stop the music."); others go to the planner with the skill. None by
    # default: every request beside an open skill is planned.
    commands_beside_skills = ()
    # Whether the recognisers are told the names the users chose (expected_words).
    favour_names = True
    # The device's own capture limit in seconds: a capture this long ran into it.
    capture_limit_s = None
    # The wake word, left out when a request it cut short is joined to what follows.
    wake_word = None
    # The progress label of the planner's catalog lookups.
    catalog_label = "catalog search"
    # The judge of resumes (assistant_server.judges.resume): whether it acts, the
    # module-like object that holds its rules (AFTER_S, ROUNDS, rule(first, now),
    # question(...)) and a factory of judge processes (make_judge). Off unless the host
    # turns it on, so tests and replays start no process.
    resume_judge = False
    judge_rules = resume_rules
    judge_factory = None
    # The barge-in pause: the reply paused while a judge decides (off unless the host says).
    barge_pause = False
    barge_judge_factory = None

    def __init__(
        self,
        planner,
        tts,
        rules=None,
        *,
        log=None,
        memory=None,
        custom_skills=None,
        primary_asr="qwen",
        asr_models=("qwen",),
    ):
        """primary_asr: the recogniser whose transcripts are planned ("qwen" can also be
        asked to confirm the words up to an end of speech); asr_models: every recogniser
        the session runs (with two, the second hearing is weighed)."""
        self.rules = rules
        self.planner = planner
        self.tts = tts
        self.log = log or (lambda *a, **kw: None)
        self.label = getattr(planner, "label", None) or "Planner"
        self.primary_asr = primary_asr
        self.asr_models = tuple(asr_models)
        self.memory = memory
        self.history = deque(memory.load_recent() if memory else [], maxlen=RECENT_INTERACTION_LIMIT)
        self.history_lock = threading.Lock()
        # The last two replies as planned, in full (AssistantTurn.own_echo repeats one).
        self.said = []
        from .skills.store import CustomSkillStore

        self.custom_skills = custom_skills or CustomSkillStore()
        # Callbacks that observe the turns (observe).
        self.observers = []
        # A request cut short by more speech or by the wake word said again;
        # the turn that follows continues the same sentence (see `Carry`).
        self.unfinished = None
        self.unfinished_lock = threading.Lock()

    @classmethod
    def from_config(cls, settings, planner, tts, rules=None, **options):
        """An assistant whose memories and saved skills live in the data folder of `settings`
        (assistant_server.config.Config; the folders are created when missing)."""
        from .memory.lists import MemoryLists
        from .skills.store import CustomSkillStore

        settings.memory.mkdir(parents=True, exist_ok=True)
        return cls(
            planner,
            tts,
            rules,
            memory=MemoryLists(settings.memory),
            custom_skills=CustomSkillStore(settings.custom_skills),
            **options,
        )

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
        """Give one event to the observers (AssistantTurn.observe calls it)."""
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
        if carry and time.monotonic() - carry["at"] <= CARRY_MAX_AGE_S:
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
        expect = getattr(getattr(session, "comparison", None), "expect", None)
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
        self.expect_words(session)
        # Planner processes are started when listening starts, not kept idle between turns,
        # for the kind of request the device's state makes likely (expected_custom).
        self.planner_hook("listening", custom=self.expected_custom())
        carry = self.take_unfinished()
        if getattr(session, "speculative_eou", False):
            return SpeculativeTurn(self, session, owner, carry=carry)
        return AssistantTurn(self, session, owner)

    def close(self):
        self.planner.close()
        if callable(getattr(self.tts, "close", None)):
            self.tts.close()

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

    def memory_context(self, turn, state):
        """After the user's profile: more of what is remembered."""

    def claims_request(self, turn, state):
        """True when an integration's own mode holds this request: the saved skills are not
        offered and add_context is not called."""
        return False

    def add_context(self, turn, state):
        """Beside the saved skills: what else is on the device (a screen) and request flags."""

    def finish_context(self, turn, state):
        """The last word on the state (a location, say): returns the state to use."""
        return state

    # Hooks: where a request goes.

    def lane(self, turn, text, state, custom):
        """An integration's claim on the request before the rules (`Lane`). `custom`: the
        request belongs to the saved skills (they claim it themselves)."""
        return Lane()

    def classify(self, text, state):
        """The rules' decision on a request (a device command said in full), or no decision
        without rules."""
        if self.rules is None:
            from .rules import Decision

            return Decision()
        return self.rules.classify(text, state)

    def lone_stop_actions(self, text, state):
        """(actions, busy) for a lone "stop": the device actions it takes and whether
        something it stops is going on (a sound playing, a timer ringing). None when the
        request is anything else. Default: the rules' `stop(text, state)`, if they have one."""
        stop = getattr(self.rules, "stop", None)
        return stop(text, state) if callable(stop) else None

    def only_stop(self, text):
        """True when the words are nothing but "stop" (said again for emphasis)."""
        check = getattr(self.rules, "only_stop", None)
        return bool(callable(check) and check(text))

    def rule_reply(self, actions, state):
        """The short spoken confirmation of a device command the rules carried out."""
        return "Okay."

    def rule_voice(self, state):
        """A voice style for rule answers (a saved preference may give one), or None."""
        return None

    def choose_effort(self, turn, text, state):
        """The planner's effort for this request, or None for its own."""
        return None

    def planner_label(self, planner, summary=False):
        """The progress label of a plan from `planner` (summary: the label of the turn's
        summary line), or None for the planner's own label."""
        if summary:
            return None
        return {"clock.now": "Clock", "chat.thanks": "Thanks", "chat.repeat": "Repeat"}.get(planner)

    # Hooks: the plan.

    def planner_data(self, turn, timing):
        """The planner's metrics for this turn: an integration takes its own data out of
        them (screens to draw) and keeps it in turn.extras."""
        return timing

    def validate_plan(self, plan):
        from .planner.actions import CATALOG

        return CATALOG.validate_plan(plan)

    def check_plan(self, turn, plan, text, state):
        """The integration's checks of a validated plan: returns the plan to carry out
        (raise ValueError to refuse it)."""
        return plan

    def redo_after_echo(self, action):
        """Whether an action of a reply cut short by its own echo is carried out again."""
        return False

    def on_commit(self, turn, plan):
        """The plan is committed and about to be carried out and spoken."""

    # Hooks: actions.

    def perform(self, turn, action, value, identity):
        """Carry out an integration's own action ({"status", "state"}), or None to leave it
        to the saved skills or the device."""
        return None

    def screen_covered(self):
        """True when an integration's screen covers the saved skill's (no "working" sign)."""
        return False

    def close_screens(self):
        """A saved skill's screen is about to be shown: an integration's screens close."""

    def retry_action(self, turn, action, index, result):
        """A device result: an integration may try again (returns the result to use)."""
        return result

    def action_applied(self, turn, action, result):
        """The device accepted an action."""

    def history_actions(self, actions):
        """The actions as the history keeps them (a skill's screen is not repeated)."""
        from .skills.store import history_arguments, is_action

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
        return text

    def record_outcome(self, turn, status, extra):
        """A committed turn ended: "completed", "failed" or "interrupted" (a journal)."""

    def make_judge(self):
        """A process of the judge of resumes, started now: judge_factory's, or the public
        judge with its own wording (its working folder: Config.judge)."""
        if self.judge_factory is not None:
            return self.judge_factory()
        return resume_rules.Judge()
