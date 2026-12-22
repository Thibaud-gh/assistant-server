"""Commands for an install's saved skills.

    python -m assistant_server.skills install FILE [--data FOLDER] [--profile NAME] [--keep KEY ...]

install: a skill written by hand, checked and put among the saved skills (skills/install.py).
"""

import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["install"]:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    from .install import main as install

    return install(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
