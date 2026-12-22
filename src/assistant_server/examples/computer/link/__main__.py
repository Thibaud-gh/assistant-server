"""The computer device on one machine, the assistant on another.

On the machine that runs the assistant (192.0.2.10 stands for its address on your network):

    python -m assistant_server.examples.computer.link prepare 192.0.2.10
    python -m assistant_server.examples.computer.link serve [--assistant my_setup:build]

`prepare` makes the link file once. Copy it to the computer with the microphone, then there:

    python -m assistant_server.examples.computer.link connect --link ~/computer-link.json
"""

import argparse
from pathlib import Path
import signal
import sys
import threading
import time

from . import client, wire
from ....defaults import SetupError, hide_harmless_warnings
from ....models import MissingModel


def report(event, **fields):
    """The link's own events, and what went wrong in the session, one line each."""
    if event.startswith("computer.") or event == "session.error":
        print(time.strftime("%H:%M:%S"), event, *(f"{k}={v}" for k, v in fields.items()), flush=True)


def prepare(args):
    from .server import link_folder

    path = wire.prepare(args.folder or link_folder(), args.address, args.port)
    print(f"Link file: {path}")
    print("Copy it to the computer with the microphone. It is a key to your assistant: keep it private.")
    return 0


def serve(args):
    from ..run import load_assistant
    from .server import ComputerLink, link_file, link_folder

    folder = args.folder or link_folder()
    hide_harmless_warnings()
    try:
        link_file(folder)  # before the models load
        assistant = load_assistant(args.assistant)
        try:
            return listen(ComputerLink(assistant, folder, log=report))
        finally:
            assistant.close()
    except (SetupError, MissingModel, wire.LinkError) as error:
        print(error, file=sys.stderr)
        return 1


def listen(link):
    done = threading.Event()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *a: done.set())
    link.start()
    try:
        if not link.listeners:
            return 1
        print("ready for the other computer; Ctrl-C to stop", flush=True)
        done.wait()
        return 0
    finally:
        link.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m assistant_server.examples.computer.link",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    make = commands.add_parser("prepare", help="make the link file (again: with other addresses)")
    make.add_argument("address", nargs="+", help="this machine's address on your network, the best first")
    make.add_argument("--port", type=int, default=wire.PORT)
    make.set_defaults(run=prepare)

    run = commands.add_parser("serve", help="run the assistant for the other computer")
    run.add_argument("--assistant", help="module:function returning your Assistant (default: Assistant())")
    run.set_defaults(run=serve)
    for command in (make, run):
        command.add_argument(
            "--folder", type=Path, help="where the link file is (default: in the data folder)"
        )

    connect = commands.add_parser("connect", help="run the device's parts here")
    client.add_arguments(connect)
    connect.set_defaults(run=client.connect)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
