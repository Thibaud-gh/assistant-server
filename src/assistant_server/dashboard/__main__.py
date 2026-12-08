"""python -m assistant_server.dashboard: serve the lines page.

    http://HOST:PORT/                                  live: follows the running pipeline
    http://HOST:PORT/?history=FROM/TO                  replays a past stretch of the log
    http://HOST:PORT/?history=FROM/TO&t=SECONDS        one frozen moment of it

FROM/TO are epoch seconds or ISO UTC times (2026-01-31T09:44:40Z). --alias "Name=Other"
shows Other wherever the page would show Name.
"""

import argparse
from pathlib import Path
import sys

from ..config import Config, current
from .replay import parse_aliases
from .server import Sources, make_server


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m assistant_server.dashboard",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Transcripts and replies are personal: local only unless asked.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument(
        "--data", type=Path, help="the data folder to read (default: ASSISTANT_SERVER_DATA, else ./build)"
    )
    parser.add_argument(
        "--wake-word", help='the wake word, as the page should name it (default: "wake word")'
    )
    parser.add_argument("--no-live", action="store_true", help="serve history replays only")
    parser.add_argument(
        "--alias",
        action="append",
        default=[],
        metavar="NAME=SHOWN",
        help="show SHOWN instead of NAME on the page (repeat for more names)",
    )
    args = parser.parse_args(argv)
    config = Config(args.data) if args.data else current()
    sources = Sources.from_config(config)
    settings = {"wake_word": args.wake_word} if args.wake_word else {}
    aliases = parse_aliases(parser, args.alias)
    if aliases:
        settings["aliases"] = aliases
    server = make_server(args.host, args.port, sources, settings, live=not args.no_live)
    print(f"dashboard on http://{args.host}:{args.port}/ reading {config.data}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
