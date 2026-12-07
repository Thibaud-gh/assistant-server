"""The rules a request meets before the planner.

Rules answer what code can know for certain, with no model. There are two kinds:

- Device commands said in full ("pause the music", "set a timer for five minutes"): a
  rules object passed to the Assistant as `rules`. The Assistant asks it with
  `classify(text, state)` and gets a `Decision`: the device actions to carry out at
  once, or none (the request goes to the planner) with the reason. Optional, for a lone
  "stop": `stop(text, state)` returns (actions, busy), the device actions a lone "stop"
  takes and whether something it stops is going on, or None when the request is anything
  else; `only_stop(text)` says whether the words are nothing but "stop".
- Answers that need no model: thanks and compliments, "say that again", the time.
  `QuickRules` puts them in front of a planner and is itself the Assistant's planner:

      planner = QuickRules(ClaudeCLIPlanner(...))
      assistant = Assistant(planner, tts, rules)

  Everything else goes to the planner. When the planner is out of its usage limit or
  signed out, the rules keep working and other requests get a short spoken explanation.
"""

from dataclasses import dataclass, field
import threading
import time

from .planner.contract import Cancelled, CloudUnavailable


@dataclass
class Decision:
    actions: list = field(default_factory=list)
    reason: str = "outside_fast_subset"
    score: float | None = None
    model_label: str | None = None
    duration_ms: float = 0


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


class QuickRules:
    """A planner with the answers that need no model in front of it (see the module
    docstring). It has the planner hooks the Assistant calls and passes them on."""

    # Its name in the metrics ("<name>-to-<planner>") and the log.
    name = "rules"
    # A request whose state carries one of these is the planner's (an unsure hearing:
    # a rule would act on the top guess alone).
    HOLD = ("asr_alternatives",)
    # While these are set, a tool call is not announced ("Let me check.").
    QUIET = ("_custom_skill_request",)

    def __init__(self, cloud, log=lambda *a, **kw: None):
        self.cloud = cloud
        self.log = log
        self.trace_sink = None
        self.fallback_model = cloud.model
        self.fallback_effort = cloud.effort
        self.fallback_label = getattr(cloud, "label", "Cloud")
        self.label = self.fallback_label
        # A fixed effort: the pipeline's effort classifier is not consulted.
        self.effort = cloud.effort
        self.catalog = getattr(cloud, "catalog", None)

    @property
    def model(self):
        return self.name + "-router"

    def validate_plan(self, plan):
        return _validate(plan)

    def start(self):
        self.cloud.start()
        self.log(
            self.name + ".router.ready", cloud_model=self.fallback_model, cloud_effort=self.fallback_effort
        )

    def invalidate(self):
        self.cloud.invalidate()

    def listening(self, **expected):
        """Listening started: the cloud planner gets its processes ready."""
        hook = getattr(self.cloud, "listening", None)
        if callable(hook):
            hook(**expected)

    def idle(self):
        hook = getattr(self.cloud, "idle", None)
        if callable(hook):
            hook()

    def committed(self, **used):
        """An answer was used: the cloud planner's next request forks from its session."""
        hook = getattr(self.cloud, "committed", None)
        if callable(hook):
            hook(**used)

    def select_effort(self, text):
        return self.effort

    def cloud_unavailable_error(self):
        return getattr(self.cloud, "cloud_unavailable_error", lambda: None)()

    @classmethod
    def rule_route(cls, text, state):
        """Which rule answers this request ("thanks", "repeat", "clock", ...), or None for
        the cloud planner."""
        from .thanks_rule import asked, kind as thanks

        if any(state.get(key) for key in cls.HOLD):
            return None
        # Thanks and compliments: at once, also beside an open skill's screen; not while a
        # skill is built, nor when the previous reply asked something ("Want me to...?" ->
        # "Perfect, thanks" may accept it: the planner decides).
        if (
            thanks(text)
            and (state.get("custom_skill") or {}).get("status") != "building"
            and not asked(state)
        ):
            return "thanks"
        # "Say that again": the last reply, at once, when there is one (repeat_rule); not
        # while a skill is built (the builder may be asking its own question).
        from .repeat_rule import asks, last_reply

        if asks(text) and (state.get("custom_skill") or {}).get("status") != "building" and last_reply(state):
            return "repeat"
        if state.get("_custom_skill_request"):
            return None
        from .clock_tool import direct_plan

        if direct_plan(text) is not None:
            return "clock"
        return cls.more_routes(text, state)

    @classmethod
    def more_routes(cls, text, state):
        """An integration's own rules, after the clock: a route name, or None."""
        return None

    def fixed_tool_route(self, text, state):
        return self.rule_route(text, state)

    def answer_route(self, route, text, state, cancel, progress, started):
        """The answer of an integration's own route (more_routes), or None for the planner."""
        return None

    def ask(self, text, state, cancel=None, progress=lambda *a, **kw: None, timeout=50, effort=None):
        cancel = cancel or threading.Event()
        if cancel.is_set():
            raise Cancelled()
        started = time.perf_counter()
        route = self.rule_route(text, state)
        if route == "thanks":
            from .thanks_rule import direct_plan as thanks_plan

            return self.validate_plan(thanks_plan(text, state=state)), {
                "planner": "chat.thanks",
                "gpt_total_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        if route == "repeat":
            from .repeat_rule import direct_plan as repeat_plan

            return self.validate_plan(repeat_plan(text, state)), {
                "planner": "chat.repeat",
                "gpt_total_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        if route == "clock":
            from .clock_tool import fast_answer

            answer = fast_answer(text, progress=progress)
            if answer is not None:
                return answer
        answer = self.answer_route(route, text, state, cancel, progress, started)
        if answer is not None:
            return answer
        down = self.cloud_unavailable_error()
        if isinstance(down, CloudUnavailable):
            return self._unavailable(down, started)
        acknowledged = []

        def cloud_progress(event, **values):
            # A lookup or a screen being drawn takes seconds: say so once. Plain
            # answers arrive in about two seconds and need no acknowledgement.
            if (
                event == "gpt.tool"
                and values.get("state") == "active"
                and not acknowledged
                and not any(state.get(key) for key in self.QUIET)
            ):
                acknowledged.append(True)
                progress("gpt.commentary", text="Let me check.")
            progress(event, **{**values, "planner_label": self.fallback_label})

        if state.get("_custom_skill_request"):
            from .skills.store import building_request

            if building_request(text, state):
                progress("gpt.commentary", text="One moment, I'm working on the screen.")
        try:
            plan, timing = self.cloud.ask(
                text,
                dict(state),
                cancel,
                progress=cloud_progress,
                timeout=timeout,
                effort=None,
            )
        except CloudUnavailable as error:
            return self._unavailable(error, started)
        return plan, {
            **timing,
            "planner": self.name + "-to-" + self.fallback_label.lower(),
            "fallback_model": self.fallback_model,
            "fallback_label": self.fallback_label,
            "fallback_effort": self.fallback_effort,
            "gpt_total_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    def _unavailable(self, error, started):
        self.log(
            self.name + ".cloud_unavailable",
            reason=getattr(error, "reason", None),
            retry_at=getattr(error, "retry_at", None),
        )
        return unavailable_reply(error, self.validate_plan), {
            "planner": self.name + ".cloud_unavailable",
            "cloud_retry_at": getattr(error, "retry_at", None),
            "gpt_total_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    def close(self):
        self.cloud.close()
