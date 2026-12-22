"""Which services are set up on this install, and what to do for the others.

    python -m assistant_server.services

It asks the signed-in `claude` command which claude.ai connectors are connected (`claude mcp
list`, a second or two) and looks for the travel key in the data folder. docs/services.md
is the guide.
"""

import sys

from ..config import current
from ..planner.claude_process import claude_executable, list_connectors
from . import status


def main():
    config, connectors = current(), []
    if not claude_executable():
        print("The `claude` command is not installed: the calendar and music cannot be checked.")
    else:
        connectors = list_connectors()
    print("Data folder: %s" % config.data)
    for service, ready, detail in status(config, connectors):
        line = "%-9s %-11s %s" % (service.name, "set up" if ready else "not set up", service.title)
        print(line)
        if ready:
            if detail:
                print("          " + detail)
        else:
            print('          says: "%s"' % service.missing)
            if detail:
                print("          " + detail)
        if service.device_action:
            print("          offered on devices that declare the %s action" % service.device_action)
    print("Setup and limits: docs/services.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
