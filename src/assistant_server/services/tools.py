"""The services' local tool server: a minimal stdio MCP server the `claude` command starts.

It serves the local tools of the services that are set up (assistant_server.services: the
travel times) and carries each call out with its service. The data folder comes from
ASSISTANT_SERVER_DATA, which the planner sets when it starts the server. A key or token is
never part of an answer or an error.

    python -m assistant_server.services.tools      # started by the planner, not by hand
"""

import json
import sys

from ..config import current
from .. import services as registry


def offered(config):
    """{tool name: service} of the set-up services' local tools."""
    return {
        tool["name"]: service
        for service in registry.services()
        if service.tools and service.set_up(config, ())
        for tool in service.tools
    }


def call(name, arguments, config):
    service = offered(config).get(name)
    if service is None:
        return {"content": [{"type": "text", "text": "Unknown tool"}], "isError": True}
    try:
        result = service.call(name, arguments, config)
    except ValueError as error:
        return {"content": [{"type": "text", "text": str(error)}], "isError": True}
    except Exception as error:
        # Only the kind of failure: a request's URL and headers may carry a key.
        return {
            "content": [{"type": "text", "text": "%s failed: %s" % (service.title, type(error).__name__)}],
            "isError": True,
        }
    return {"content": [{"type": "text", "text": json.dumps(result)}]}


def handle(message, config):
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
        result = {
            "tools": [
                tool for s in registry.services() if s.tools and s.set_up(config, ()) for tool in s.tools
            ]
        }
    elif method == "tools/call":
        params = message.get("params") or {}
        result = call(params.get("name"), params.get("arguments") or {}, config)
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": identity, "error": {"code": -32601, "message": "Method not found"}}
    return {"jsonrpc": "2.0", "id": identity, "result": result}


def main(lines=sys.stdin, out=sys.stdout):
    config = current()
    for line in lines:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict):
            continue
        answer = handle(message, config)
        if answer is not None:
            out.write(json.dumps(answer) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
