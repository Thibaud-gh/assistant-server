"""Talk to the assistant on this computer's microphone and speakers.

Press Enter, then speak; the assistant decides when you have finished and answers. Within a
few seconds of its reply you can go on without pressing Enter. q then Enter quits.

Needs sounddevice (pip install sounddevice). For a wake word, echo cancellation and a
screen, run the computer example: python -m assistant_server.examples.computer
"""

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m assistant_server",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", help="microphone: index or name (see --list-devices)")
    parser.add_argument("--output", help="speakers: index or name (see --list-devices)")
    parser.add_argument("--list-devices", action="store_true", help="show the audio devices and stop")
    args = parser.parse_args(argv)
    if args.list_devices:
        import sounddevice

        print(sounddevice.query_devices())
        return 0
    from .assistant import Assistant
    from .devices.local import LocalDevice

    device = lambda value: int(value) if value is not None and value.isdigit() else value  # noqa: E731
    # prepare(): the models load before the first request, and a missing one says so now.
    LocalDevice(Assistant().prepare(), input=device(args.input), output=device(args.output)).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
