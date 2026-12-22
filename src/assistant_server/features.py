"""A feature: one thing the assistant can do, in one class. `Assistant(features=[...])`.

    class Lamp(Feature):
        name = "lamp"
        actions = {
            "lamp.set": {
                "description": "Turn the desk lamp on or off",
                "arguments_schema": {
                    "type": "object",
                    "properties": {"on": {"type": "boolean"}},
                    "required": ["on"],
                    "additionalProperties": False,
                },
            }
        }
        on = False

        def context(self, turn, state):
            state["lamp"] = "on" if self.on else "off"

        def perform(self, turn, action, arguments, identity):
            self.on = arguments["on"]  # switch the real lamp here
            return {"status": "completed"}

The planner is offered the feature's actions and proposes them; `perform` carries one out
when the plan is committed, never before (a plan is often made while the request is still
being spoken, and dropped when it goes on). Every method below does nothing by default, so
a feature writes only those it needs. The features are asked in the order of the list, and
an action goes to the one that lists it.

A feature may also read through a connector of the user's Claude account or through local
tools: the calendar, travel times and music do (assistant_server.services).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Setup:
    """What one planner command is made from. `ready` may keep on it what it read (the
    chosen calendars, say), for the other methods given the same setup."""

    config: object
    # The connectors connected in the user's Claude account.
    connectors: list = field(default_factory=list)
    # What the integration's planner says of the process and of the request
    # (ClaudeCLIPlanner.variant, mode_of), and whether saved skills take part.
    variant: object = None
    mode: object = False
    custom: object = False
    # The features this device can use, and those of them found ready.
    features: list = field(default_factory=list)
    ready: list = field(default_factory=list)

    def of(self, features, device_actions):
        """This setup, with those of `features` a device with `device_actions` can use."""
        self.features = [f for f in features if f.device_action is None or f.device_action in device_actions]
        self.ready = [f for f in self.features if f.ready(self)]
        return self

    @property
    def active(self):
        """The names of the catalog's sets offered to these requests: the ready features', and
        the saved skills'."""
        return {f.name for f in self.ready} | ({"custom"} if self.custom else set())


class Feature:
    # One word, its own among the features.
    name = ""
    # The actions the planner may propose: {name: {"description", "arguments_schema"}}.
    actions = {}
    # Where they go among the other features', and whether each has its own branch of the
    # response schema instead of sharing the slots (for actions with many arguments).
    order = 50
    typed = False
    # The error when the planner proposes one of them although the feature was not ready.
    refusal = None
    # (title, order) of `instructions` among the skills' in the standing prompt.
    section = None

    # What a person sees: "Google Calendar".
    title = ""
    # Not ready, the planner is told which requests need the feature and the one sentence to
    # say to them. Without `missing` it is not mentioned.
    needs = ""
    missing = ""
    # An action of the device the feature cannot do without: on another device the feature is
    # neither offered nor missing.
    device_action = None
    # A connector of the user's Claude account, its tools the planner may call and those that
    # change something (refused).
    connector = None
    reads = ()
    writes = ()
    # Local tools (MCP declarations), carried out by `call` in the services' tool server.
    tools = ()

    # Is it there? Decided by code, once per planner command.

    def ready(self, setup):
        """Whether the feature can be used now (its key is there, its connector connected)."""
        return self.connector is None or self.connector in setup.connectors

    def detail(self, setup):
        """How it is set up, or what to do: a line of `python -m assistant_server.services`."""
        return ""

    # What the planner is told and may call.

    def instructions(self):
        """The text of `section`."""
        return ""

    def note(self, setup):
        """What the standing prompt says about its tools."""
        return ""

    def allowed(self, setup):
        """Its connector's tools the planner may call now; with none, the whole connector is
        refused."""
        return list(self.reads)

    def label(self, tool):
        """The progress label of a call to one of its tools."""
        return (self.title or self.name) + " · " + tool.replace("_", " ")

    def check_call(self, tool, arguments, setup):
        """Raise when the planner calls one of its tools in a way it may not."""

    def call(self, tool, arguments, setup):
        """Carry out one of its local tools; returns what the planner reads (JSON-able). Runs
        in the tool server's process, not in the assistant's."""
        raise ValueError("Unknown tool " + str(tool))

    def check_arguments(self, action, arguments):
        """Raise ValueError for arguments the action's schema cannot refuse."""

    def finish(self, plan, state, results, extras):
        """The planner's plan, refused (ValueError) or completed from what this request read.
        `results`: the calls to its tools, [{"tool", "input", "result", "failed"}]. What is put
        in `extras` is in `turn.extras` when the plan is carried out."""
        return plan

    # One request, in the order it happens. `turn`: turn.AssistantTurn.

    def begin(self, session):
        """A request begins on this device."""

    def observe(self, turn, state):
        """The device's state as it was read, before anything is added: change it in place."""

    def context(self, turn, state):
        """Put in `state` what the planner should know now. Not called for a request about a
        saved skill."""

    def lane(self, turn, text, state, custom):
        """A claim on the request before the rules see it (turn.Lane), or None. `custom`: it is
        about a saved skill."""

    def check(self, turn, plan, text, state):
        """The validated plan as it will be carried out: refuse it (ValueError) or complete it."""
        return plan

    def committed(self, turn, plan):
        """The plan is about to be carried out and spoken."""

    def perform(self, turn, action, arguments, identity):
        """Carry out one of its actions: {"status": "completed" (or "error"), "state"}. None
        leaves it to the device. `identity` is the same when the same action comes twice."""

    def applied(self, turn, action, arguments, result):
        """One of its actions was accepted."""

    # Its screen, if it has one (put up in `perform` with turn.show_screen): whether it covers
    # a saved skill's now, and taking it down.

    covers_screen = False

    def close_screen(self):
        """Another screen takes its place."""


def register(features):
    """Offer the features to the planner: the one place that puts them in the process's
    catalog (planner.actions.CATALOG)."""
    from .planner.actions import CATALOG, ActionSet, Section

    for feature in features:
        if feature.actions:
            CATALOG.register(
                ActionSet(
                    feature.name,
                    feature.actions,
                    order=feature.order,
                    optional=True,
                    typed=feature.typed,
                    check=feature.check_arguments,
                    refusal=feature.refusal,
                )
            )
        if feature.section:
            title, order = feature.section
            CATALOG.register_section(
                Section(title, feature.instructions, order, name=feature.name, optional=True)
            )
