"""The features' local tool server: a minimal stdio MCP server the `claude` command starts.

It serves the local tools of the features that are ready (Feature.tools: the travel times)
and carries each call out with its feature (Feature.call). The planner says in the
environment which features those are ("module:Class", each built here without arguments;
ASSISTANT_SERVER_FEATURES) and where the data folder is (ASSISTANT_SERVER_DATA). A key or
token is never part of an answer or an error.

    python -m assistant_server.services.tools      # started by the planner, not by hand
"""

from importlib import import_module
import json
import os
import sys

from ..config import current
from ..features import Setup


def features(names):
    """The features named "module:Class", separated by spaces."""
    found = [name.split(":") for name in names.split()]
    return [getattr(import_module(module), name)() for module, name in found]


def offered(setup):
    """{tool name: (feature, tool)} of the local tools of the features that are ready now."""
    return {tool["name"]: (f, tool) for f in setup.features if f.ready(setup) for tool in f.tools}


def call(name, arguments, setup):
    feature, _ = offered(setup).get(name, (None, None))
    if feature is None:
        return {"content": [{"type": "text", "text": "Unknown tool"}], "isError": True}
    try:
        result = feature.call(name, arguments, setup)
    except ValueError as error:
        return {"content": [{"type": "text", "text": str(error)}], "isError": True}
    except Exception as error:
        # Only the kind of failure: a request's URL and headers may carry a key.
        return {
            "content": [
                {
                    "type": "text",
                    "text": "%s failed: %s" % (feature.title or feature.name, type(error).__name__),
                }
            ],
            "isError": True,
        }
    return {"content": [{"type": "text", "text": json.dumps(result)}]}


def handle(message, setup):
    """The answer to one JSON-RPC message, or None for a notification."""
    method, identity = message.get("method"), message.get("id")
    if identity is None:
        return None
    if method == "initialize":
        result = {
            "protocolVersion": (message.get("params") or {}).get("protocolVersion", "2025-06-18"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "assistant-server-services", "version": "1"},
        }
    elif method == "tools/list":
        result = {"tools": [tool for _, tool in offered(setup).values()]}
    elif method == "tools/call":
        params = message.get("params") or {}
        result = call(params.get("name"), params.get("arguments") or {}, setup)
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": identity, "error": {"code": -32601, "message": "Method not found"}}
    return {"jsonrpc": "2.0", "id": identity, "result": result}


def main(lines=sys.stdin, out=sys.stdout):
    setup = Setup(current(), features=features(os.environ["ASSISTANT_SERVER_FEATURES"]))
    for line in lines:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict):
            continue
        answer = handle(message, setup)
        if answer is not None:
            out.write(json.dumps(answer) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
