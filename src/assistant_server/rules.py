"""Rules: what a request meets before the planner.

A rule answers what code can know for certain, with no model. The Assistant is given one
list of rules (`Assistant(rules=[...])`, `default_rules()` when not given) and one planner
behind them. A rule is one of two kinds:

- An answer rule (`Rule`): `matches(text, state)` says whether it answers the request, and
  `answer(text, state, cancel, progress)` gives `(plan, metrics)`, or None to leave the
  request to the planner after all. The first rule in the list that matches answers.
  The built-in ones: thanks and compliments, "say that again", and the time.
- A command rule: any object with `classify(text, state) -> Decision`, for device commands
  said in full ("pause the music", "set a timer for five minutes"). Its decision's actions
  are carried out at once; with none, the request goes on (to the answer rules, then the
  planner). Command rules are asked before the answer rules, wherever they are in the list.
  Optional, for a lone "stop": `stop(text, state)` returns (actions, busy), the device
  actions a lone "stop" takes and whether something it stops is going on, or None;
  `only_stop(text)` says whether the words are nothing but "stop".

When the planner is out of its usage limit or signed out, the rules keep working and other
requests get a short spoken explanation (`unavailable_reply`).
"""

from dataclasses import dataclass, field


@dataclass
class Decision:
    actions: list = field(default_factory=list)
    reason: str = "outside_fast_subset"
    score: float | None = None
    model_label: str | None = None
    duration_ms: float = 0


class Rule:
    """An answer rule. Subclass it and set the class attributes."""

    # Its name: the route the turn reports ("clock").
    name = "rule"
    # The "planner" names its answers carry in their metrics ("clock.now"): such a plan is
    # committed at once, like a device command.
    planners = ()
    # The progress label of its answers ("Clock").
    label = None
    # Whether it also answers while a saved skill holds the request.
    beside_skills = False

    def matches(self, text, state):
        return False

    def answer(self, text, state, cancel, progress):
        """(plan, metrics) with metrics["planner"] one of `planners`, or None for the planner."""
        return None


class ThanksRule(Rule):
    """Thanks and compliments, answered warmly at once (thanks_rule)."""

    name = "thanks"
    planners = ("chat.thanks",)
    label = "Thanks"
    beside_skills = True

    def matches(self, text, state):
        from .thanks_rule import asked, kind

        # Not while a skill is built, nor when the previous reply asked something ("Want me
        # to...?" -> "Perfect, thanks" may accept it: the planner decides).
        return bool(kind(text)) and not building(state) and not asked(state)

    def answer(self, text, state, cancel, progress):
        from .thanks_rule import direct_plan

        return direct_plan(text, state=state), {"planner": "chat.thanks"}


class RepeatRule(Rule):
    """ "Say that again": the last reply, at once, when there is one (repeat_rule)."""

    name = "repeat"
    planners = ("chat.repeat",)
    label = "Repeat"
    beside_skills = True

    def matches(self, text, state):
        from .repeat_rule import asks, last_reply

        # Not while a skill is built (the builder may be asking its own question).
        return asks(text) and not building(state) and bool(last_reply(state))

    def answer(self, text, state, cancel, progress):
        from .repeat_rule import direct_plan

        return direct_plan(text, state), {"planner": "chat.repeat"}


class ClockRule(Rule):
    """The time, the day and the date, from this computer's clock (clock_tool)."""

    name = "clock"
    planners = ("clock.now",)
    label = "Clock"

    def matches(self, text, state):
        from .clock_tool import direct_plan

        return direct_plan(text) is not None

    def answer(self, text, state, cancel, progress):
        from .clock_tool import fast_answer

        return fast_answer(text, progress=progress)


def default_rules():
    """The built-in rules, in order: thanks, "say that again", the time."""
    return [ThanksRule(), RepeatRule(), ClockRule()]


def building(state):
    return (state.get("custom_skill") or {}).get("status") == "building"


def first_answer_rule(rules, text, state, hold=("asr_alternatives",)):
    """The first answer rule of `rules` that answers this request, or None. A request whose
    state carries one of `hold` is the planner's (an unsure hearing: a rule would act on
    the top guess alone)."""
    if any(state.get(key) for key in hold):
        return None
    skill = bool(state.get("_custom_skill_request"))
    for rule in rules:
        if callable(getattr(rule, "matches", None)) and (rule.beside_skills or not skill):
            if rule.matches(text, state):
                return rule
    return None


def unavailable_reply(error, validate=None):
    """Spoken explanation when the cloud planner cannot run (usage limit, signed out)."""
    retry_at = getattr(error, "retry_at", None)
    if getattr(error, "reason", "usage_limit") == "signed_out":
        speech = "I can't reach my cloud helper right now because it is signed out on the computer."
    else:
        when = "after " + retry_at if retry_at else "a little later"
        speech = (
            "My cloud helper has reached its usage limit, so I can't do that right now. Please try again "
            + when
            + "."
        )
    return (validate or _validate)({"speech": speech, "actions": []})


def _validate(plan):
    from .planner.actions import CATALOG

    return CATALOG.validate_plan(plan)
