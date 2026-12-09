"""Talk to the assistant on this computer's microphone and speakers.

Press Enter, then speak; the assistant decides when you have finished and answers. Within a
few seconds of its reply you can go on without pressing Enter. q then Enter quits.

On speakers there is no echo cancellation: the assistant does not listen while it speaks,
and only Enter interrupts a reply. With headphones (--headphones) the microphone does not
hear the reply, so it listens all the time and speech over a reply may interrupt it.

For a wake word, echo cancellation and a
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
    parser.add_argument(
        "--headphones",
        action="store_true",
        help="the reply plays in headphones: listen while it speaks (DeviceSession echo_cancelled=True)",
    )
    args = parser.parse_args(argv)
    if args.list_devices:
        import sounddevice

        print(sounddevice.query_devices())
        return 0
    from .assistant import Assistant
    from .defaults import SetupError, hide_harmless_warnings
    from .devices.local import EventPrinter, LocalDevice
    from .models import MissingModel
    from .services.music import PLAY_ACTION, play_on_this_computer
    from .tts.breeze import loading_line

    device = lambda value: int(value) if value is not None and value.isdigit() else value  # noqa: E731
    hide_harmless_warnings()
    assistant = Assistant()
    try:
        # prepare()'s order, with a line before each long step: the planner (its sign-in is
        # checked first), the recognisers, then the voice, the stores and the planner's start.
        assistant.planner
        print("Loading the speech recognisers...", flush=True)
        assistant.asr
        print(loading_line(assistant.config), flush=True)
        # prepare(): the models load before the first request, and a missing one says so now.
        assistant.prepare()
    except (SetupError, MissingModel) as error:
        print(error, file=sys.stderr)
        return 1
    LocalDevice(
        assistant,
        input=device(args.input),
        output=device(args.output),
        echo_cancelled=args.headphones,
        on_event=EventPrinter(recogniser=assistant.primary_asr),
        # Music found by the planner opens in this computer's Spotify app.
        actions=[PLAY_ACTION],
        perform=play_on_this_computer,
    ).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
