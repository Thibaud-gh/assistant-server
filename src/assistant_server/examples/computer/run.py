"""Run the computer device on one computer, with your assistant in the same process.

    python -m assistant_server.examples.computer --assistant my_setup:build

`my_setup.build()` (any importable module) returns the keyword arguments of the
DeviceSession: at least `assistant` (an assistant_server.Assistant) and `asr` (the speech
recogniser), and whatever else your setup passes (`endpoint`, `turn_models`, ...). See
README.md for an example. `--list-devices` shows the audio devices to choose from.

`build_front_end()` is what a program that carries the device's parts to another computer
uses too: it opens the microphone, the speaker, the wake word, the echo canceller and the
screen, with a clear message for each optional part that cannot run.
"""

from __future__ import annotations

import argparse
import importlib
import signal
import sys
import threading

from . import wakeword
from .audio import AudioUnavailable, SoundDeviceMicrophone, SoundDeviceSpeaker, list_devices
from .frontend import DeviceFrontEnd, make_canceller


def add_arguments(parser):
    """The command-line options of the device's parts (shared with a remote client)."""
    parser.add_argument("--input", help="microphone: index or part of its name (--list-devices)")
    parser.add_argument("--output", help="speaker: index or part of its name (--list-devices)")
    parser.add_argument("--list-devices", action="store_true", help="show the audio devices and stop")
    parser.add_argument(
        "--wake-word",
        default="hey_jarvis",
        help="openWakeWord model name or path ('none' to use only Enter and the Talk button)",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="wake word score that fires (0-1)")
    parser.add_argument(
        "--echo",
        default="auto",
        choices=["auto", "webrtc", "speex", "nlms", "off"],
        help="echo cancellation backend ('off' with headphones)",
    )
    parser.add_argument("--no-screen", action="store_true", help="no web page")
    parser.add_argument("--screen-port", type=int, default=0, help="the page's port (0: any free one)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")


def build_front_end(args, log=print, title="Computer device"):
    """The device's parts from the options of add_arguments. Raises AudioUnavailable without
    a usable microphone and speaker; the wake word, the canceller and the screen are optional."""
    microphone = SoundDeviceMicrophone(args.input)
    speaker = SoundDeviceSpeaker(args.output)
    log(f"microphone: {microphone.name} ({microphone.rate} Hz) · speaker: {speaker.name} ({speaker.rate} Hz)")
    echo = make_canceller(args.echo, log=log)
    if echo is None:
        log("echo cancellation: off (use headphones; replies are not interrupted by voice)")
    elif echo.backend_name == "webrtc":
        log("echo cancellation: webrtc (talking over a reply works once it has learned the room)")
    detector = wakeword.load(args.wake_word, threshold=args.threshold, log=log)
    if detector is not None:
        log(f"wake word: {detector.name!r} · or press Enter")
    screen = None
    if not args.no_screen:
        from .screen import Screen

        screen = Screen(port=args.screen_port, title=title)
    return DeviceFrontEnd(microphone, speaker, wake_word=detector, echo=echo, screen=screen, log=log)


def open_screen(front, args, log=print):
    if front.screen is None:
        return
    log(f"screen: {front.screen.url}")
    if not args.no_browser and not front.screen.open():
        log("open that address in a browser to see the screen")


def wait_for_quit(front, log=print):
    """Enter starts a turn; q then Enter, Ctrl-C or Ctrl-D stops."""
    done = threading.Event()
    wakeword.KeyPresses(lambda: front.press("button"), quit=done.set).start()
    signal.signal(signal.SIGINT, lambda *a: done.set())
    log("ready: say the wake word or press Enter to talk; q then Enter to quit")
    done.wait()


def run_local(session_options, args, log=print):
    from .device import ComputerDevice, ComputerSession

    front = build_front_end(args, log=log)
    device = ComputerDevice(front, log=log)

    def events(event, **fields):
        if event.endswith("error") or event.endswith("failed"):
            log(f"{event} {fields}")

    session = ComputerSession(device, events, **session_options)
    device.attach(session)
    front.start()
    open_screen(front, args, log)
    try:
        wait_for_quit(front, log)
    finally:
        session.close_turns()
        device.close()
        front.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--assistant", help="module:function returning the DeviceSession's keyword arguments")
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        if args.list_devices:
            print(list_devices())
            return 0
        if not args.assistant or ":" not in args.assistant:
            parser.error("--assistant module:function is needed (see README.md)")
        module, function = args.assistant.split(":", 1)
        options = getattr(importlib.import_module(module), function)()
        run_local(dict(options), args)
    except AudioUnavailable as error:
        print(f"audio unavailable: {error}", file=sys.stderr)
        return 2
    return 0
