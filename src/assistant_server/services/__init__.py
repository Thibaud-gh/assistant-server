"""Services a person connects with their own account: the calendar, reminders, travel times, music.

Each is a feature (assistant_server.features.Feature) that reads for the planner:

- `ready` says whether it is set up for this install, and when it is not, `missing` is the
  one spoken sentence that says what to do;
- when it is, it gives the planner the tools of its claude.ai connector it may call
  (`allowed`; every other tool of that connector is refused) or the local tools the package's
  own tool server carries out (`tools`, `call`), and its instruction text (`note`);
- `device_action`: a device action it needs (music needs a device that plays). On a device
  without it the service is not offered at all, and not reported as missing either.

What code can know is decided by code. A connector is set up when the signed-in `claude`
command lists it as connected (`claude mcp list`, about 1.5 s, run once when the planner
starts); the travel key when its file, or GOOGLE_MAPS_API_KEY, is there. Whether a request
needs a service is the planner's judgment: its standing prompt names each service that is
not set up, with the sentence to say (`flags`).

`python -m assistant_server.services` prints each service as set up or not. The guide is
docs/services.md.
"""

from __future__ import annotations

import re

from ..features import Setup


def connector_tool(server, tool=None):
    """The CLI's name for a claude.ai connector (and one of its tools)."""
    return "mcp__claude_ai_" + re.sub(r"[^A-Za-z0-9]", "_", server) + ("__" + tool if tool else "")


# The local tool server's name: its tools are mcp__services__<tool>.
TOOL_SERVER = "services"


def services():
    """The features every assistant has unless it is given others, in the order the prompt
    and the services command list them."""
    from .calendar import CALENDAR
    from .music import MUSIC
    from .reminders import REMINDERS
    from .travel import TRAVEL

    return (CALENDAR, REMINDERS, TRAVEL, MUSIC)


NOT_SET_UP = (
    "\nNot set up on this install: %s. When a request needs one of these, the speech is that "
    "sentence alone, with no actions and follow_up false: never an answer from memory, the web or "
    "a guess, and never silence. Requests that do not need them are answered as usual."
)


def not_set_up_note(missing):
    """The planner's rule for the features that are not set up ("" when none)."""
    if not missing:
        return ""
    return NOT_SET_UP % "; ".join('%s (%s): say "%s"' % (f.name, f.needs, f.missing) for f in missing)


def flags(setup):
    """(allowed tools, refused tools, prompt text) for the planner's command.

    Of the account's connectors, those of the features that are ready are read through the
    tools each allows; its other tools are refused by name, and so is every other connector."""
    allowed, refused = [], []
    readers = {f.connector: f for f in setup.ready if f.connector}
    for name in setup.connectors:
        feature = readers.get(name)
        tools = feature.allowed(setup) if feature else []
        allowed += [connector_tool(name, tool) for tool in tools]
        if tools:
            others = [*feature.writes, *(tool for tool in feature.reads if tool not in tools)]
            refused += [connector_tool(name, tool) for tool in others]
        else:
            refused.append(connector_tool(name))
    missing = [f for f in setup.features if f.missing and f not in setup.ready]
    return allowed, refused, "".join(f.note(setup) for f in setup.ready) + not_set_up_note(missing)


def owner(features, tool, server=TOOL_SERVER):
    """(feature, its own tool name) for a tool name as the CLI gives it, or (None, None)."""
    local = "mcp__%s__" % server
    for feature in features:
        if feature.connector and tool.startswith(connector_tool(feature.connector) + "__"):
            return feature, tool.rsplit("__", 1)[1]
        if tool.startswith(local) and tool[len(local) :] in {t["name"] for t in feature.tools}:
            return feature, tool[len(local) :]
    return None, None


def status(config, connectors):
    """[(service, set up, detail)] for the services command."""
    setup = Setup(config, connectors)
    return [(s, s.ready(setup), s.detail(setup)) for s in services()]
