"""Services a person connects with their own account: the calendar, travel times, music.

Each service is one object (a `Service`) that says, in one place:

- whether it is set up for this install (`set_up`), and when it is not, `missing`: one
  spoken sentence that says what to do;
- what it gives the planner when it is: the tools of its claude.ai connector the planner
  may call (`allowed`; every other tool of that connector is refused), the local tools the
  package's own tool server carries out (`tools`, `call`), and its instruction text (`note`);
- `action`: a device action it needs (music needs a device that plays). On a device without
  it the service is not offered at all, and not reported as missing either.

What code can know is decided by code. A connector is set up when the signed-in `claude`
command lists it as connected (`claude mcp list`, about 1.5 s, run once when the planner
starts); the travel key when its file, or GOOGLE_MAPS_API_KEY, is there (read when the
planner starts). Whether a request needs a service is the planner's judgment: its standing
prompt names each service that is not set up, with the sentence to say (`flags`).

`python -m assistant_server.services` prints each service as set up or not. The guide is
docs/services.md.
"""

from __future__ import annotations

import re


class Service:
    """One service. A subclass sets the attributes and overrides what differs."""

    # Its name in the planner's prompt and the services command.
    name = ""
    # What a person sees: "Google Calendar".
    title = ""
    # Which requests need it, as the planner reads it (judged from context, never by words).
    needs = ""
    # The sentence said when a request needs it and it is not set up.
    missing = ""
    # The claude.ai connector it reads through, its tools the planner may call, and its
    # tools that change something (refused by name).
    connector = None
    reads = ()
    writes = ()
    # Local tools (MCP declarations) the package's tool server carries out with `call`.
    tools = ()
    # A device action the service needs; None when every device can use it.
    action = None

    def set_up(self, config, connectors):
        """Whether this install has it: its connector is connected (or its key is there)."""
        return self.connector is not None and self.connector in connectors

    def allowed(self, config):
        """Its connector's tools the planner may call."""
        return list(self.reads)

    def refused(self, config):
        """Its connector's tools refused by name (the rest of the connector stays offered)."""
        return list(self.writes)

    def note(self, config):
        """What the planner's standing prompt says about it when it is set up."""
        return ""

    def call(self, tool, arguments, config):
        """Carry out one of its local tools; returns what the planner reads (JSON-able)."""
        raise ValueError("Unknown tool " + str(tool))

    def check_call(self, tool, arguments, config):
        """Raise when the planner calls one of its connector's tools in a way it may not."""

    def check_plan(self, plan, results):
        """Raise when the plan uses it wrongly. `results`: [(tool, result)] of its tools in
        this request."""

    def detail(self, config):
        """One line for the services command: how it is set up, or what to do."""
        return ""

    def label(self, tool):
        """The progress label of a call to one of its tools."""
        return self.title + " · " + tool.replace("_", " ")


def connector_tool(server, tool=None):
    """The CLI's name for a claude.ai connector (and one of its tools)."""
    return "mcp__claude_ai_" + re.sub(r"[^A-Za-z0-9]", "_", server) + ("__" + tool if tool else "")


# The local tool server's name: its tools are mcp__services__<tool>.
TOOL_SERVER = "services"


def services():
    """Every service, in the order the prompt and the services command list them."""
    from .calendar import CALENDAR
    from .music import MUSIC
    from .travel import TRAVEL

    return (CALENDAR, TRAVEL, MUSIC)


def named(name):
    return next(service for service in services() if service.name == name)


def offered(service, actions):
    """Whether the service applies to a planner whose device declared `actions` (names)."""
    return service.action is None or service.action in actions


def local_ready(config):
    """Names of the services with local tools that are set up now (the tool server's)."""
    return [s.name for s in services() if s.tools and s.set_up(config, ())]


def ready(config, connectors, local=None):
    """Names of the services set up: those with a connector by `connectors` (the connected
    claude.ai connectors), those with local tools by `local` (local_ready when not given)."""
    local = local_ready(config) if local is None else local
    return [
        s.name
        for s in services()
        if (s.tools and s.name in local) or (not s.tools and s.set_up(config, connectors))
    ]


NOT_SET_UP = (
    "\nNot set up on this install: %s. When a request needs one of these, the speech is that "
    "sentence alone, with no actions and follow_up false: never an answer from memory, the web or "
    "a guess, and never silence. Requests that do not need them are answered as usual."
)


def not_set_up_note(missing):
    """The planner's rule for the services that are not set up ("" when none)."""
    if not missing:
        return ""
    return NOT_SET_UP % "; ".join('%s (%s): say "%s"' % (s.name, s.needs, s.missing) for s in missing)


def flags(ready_names, connectors, config, actions):
    """(allowed tools, refused tools, prompt text) for the planner's command.

    `ready_names`: the services set up (ready); `connectors`: every claude.ai connector
    connected on the account; `actions`: the action names the device declared. Every
    connector no service uses is refused by name, and so are the tools of a service's
    connector that it does not allow."""
    allowed, refused, notes, missing, used = [], [], [], [], set()
    for service in services():
        if not offered(service, actions):
            continue
        if service.name not in ready_names:
            missing.append(service)
            continue
        if service.connector:
            used.add(service.connector)
            allowed += [connector_tool(service.connector, t) for t in service.allowed(config)]
            refused += [connector_tool(service.connector, t) for t in service.refused(config)]
        notes.append(service.note(config))
    refused += [connector_tool(name) for name in connectors if name not in used]
    return allowed, refused, "".join(notes) + not_set_up_note(missing)


def owner(tool):
    """(service, its own tool name) for a tool name as the CLI gives it, or (None, None)."""
    for service in services():
        if service.connector and tool.startswith(connector_tool(service.connector) + "__"):
            return service, tool.rsplit("__", 1)[1]
        prefix = "mcp__%s__" % TOOL_SERVER
        if tool.startswith(prefix) and tool[len(prefix) :] in {t["name"] for t in service.tools}:
            return service, tool[len(prefix) :]
    return None, None


def status(config, connectors):
    """[(service, set up, detail)] for the services command."""
    return [(s, s.name in ready(config, connectors), s.detail(config)) for s in services()]
