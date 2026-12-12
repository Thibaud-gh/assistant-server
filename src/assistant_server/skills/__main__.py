"""Commands for an install's saved skills and pictures.

    python -m assistant_server.skills migrate-bridge [--data FOLDER] [--dry-run]
    python -m assistant_server.skills install FILE [--data FOLDER] [--profile NAME] [--keep KEY ...]

migrate-bridge: saved pages written before the page bridge was renamed, brought to
today's names (skills/migrate.py).
install: a skill written by hand, checked and put among the saved skills (skills/install.py).
"""

import sys

COMMANDS = ("migrate-bridge", "install")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    if argv[0] == "install":
        from .install import main as install

        return install(argv[1:])
    from .migrate import main as migrate_bridge

    return migrate_bridge(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
