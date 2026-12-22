"""The voice's worker process: the model on the GPU, commands on stdin, audio on stdout.

    python -m assistant_server.tts.breeze.worker --model FOLDER --voices FOLDER [--voice FOLDER] [--resident]

Started by tts.breeze.BreezeVoice with the same interpreter, so the model's GPU memory is the
worker's own and is freed when it ends. One JSON object per line each way; every line the
worker writes starts with PREFIX, and everything libraries print goes to stderr (the
backend's worker log). Commands: {"op": "activate" | "park" | "close" | "cancel", "id"} and
{"op": "speak", "id", "text", optional "style"}. Answers: {"event": "boot"} once, then per
command {"id", "event": "done", "stats"} or {"id", "event": "error", "error"}, and for speak
{"id", "event": "audio", "pcm": base64 int16 at 16 kHz, "compute_ms", "audio_ms"} first.
"""

import base64
import json
import queue
import sys
import threading
import time
import traceback

PREFIX = "@TTS@"
# Bounds of the protocol: a command line, and the text of one reply.
MAX_COMMAND = 65536
MAX_TEXT = 1600
# Speech is scaled into 16-bit PCM by this much and never louder than half of full scale.
LEVEL = 0.45
CEILING = 16384


def serve(make_engine, voices, wire=None, voice=None):
    """Answer the backend on stdin. `make_engine()` builds the engine at the first activate.
    `voices` (tts.voices.Voices) says before each reply which voice speaks, unless one `voice`
    (tts.voices.load_voice) always does."""
    import numpy as np

    from ...streaming_pcm import StreamingPCM16, soft_limit

    wire = wire or sys.stdout

    def emit(value):
        wire.write(PREFIX + json.dumps(value, separators=(",", ":")) + "\n")
        wire.flush()

    pending = queue.Queue(maxsize=8)
    active = {}
    guard = threading.Lock()

    def read():
        try:
            while True:
                line = sys.stdin.buffer.readline(MAX_COMMAND + 1)
                if not line:
                    break
                if len(line) > MAX_COMMAND:
                    raise ValueError("Oversized worker command")
                request = json.loads(line)
                op = request.get("op")
                if op == "cancel":
                    with guard:
                        event = active.get(request.get("id"))
                        if event:
                            event.set()
                    continue
                if not isinstance(request.get("id"), str):
                    raise ValueError("Missing command id")
                event = threading.Event()
                with guard:
                    active[request["id"]] = event
                pending.put((request, event))
        except Exception:
            traceback.print_exc(file=sys.stderr)
        finally:
            with guard:
                for event in active.values():
                    event.set()
            pending.put((None, None))

    threading.Thread(target=read, name="tts-control", daemon=True).start()
    engine = None
    emit({"event": "boot"})
    while True:
        request, cancel = pending.get()
        if request is None:
            return
        identity = request["id"]
        op = request.get("op")
        try:
            if op == "close":
                emit({"id": identity, "event": "done"})
                return
            if op == "activate":
                if engine is None:
                    engine = make_engine()
                    # Real warmup and graph capture are paid once at startup.
                    for _ in engine.audio(
                        "Hello, I am ready to help you.", cancel, voice or voices.current()
                    ):
                        pass
                stats = engine.activate()
                emit({"id": identity, "event": "done", "stats": stats})
            elif op == "park":
                emit({"id": identity, "event": "done", "stats": engine.park() if engine else {}})
            elif op == "speak":
                text = request.get("text")
                if not isinstance(text, str) or not 0 < len(text) <= MAX_TEXT:
                    raise ValueError("Invalid speech text")
                if engine is None or not engine.active:
                    raise RuntimeError("Worker is not active")
                # A quiet voice has one gain of its own for all its styles; its loud
                # moments are then rounded off instead of cut flat.
                speaking = voice or voices.current()
                boosted = speaking["gain_db"] != 0
                converter = StreamingPCM16(gain=LEVEL * 10 ** (speaking["gain_db"] / 20))
                limit = soft_limit if boosted else (lambda pcm: pcm)
                samples = 0
                compute = 0.0
                first = None
                started = time.perf_counter()
                style = request.get("style")
                if style is not None and not isinstance(style, str):
                    raise ValueError("Invalid speech style")
                generator = engine.audio(voices.spoken(text), cancel, speaking, style)
                try:
                    while not cancel.is_set():
                        before = time.perf_counter()
                        try:
                            audio = next(generator)
                        except StopIteration:
                            break
                        pcm = converter.feed(audio)
                        elapsed = (time.perf_counter() - before) * 1000
                        compute += elapsed
                        if len(pcm):
                            pcm = np.clip(limit(pcm), -CEILING, CEILING).astype("<i2", copy=False)
                            if first is None:
                                first = (time.perf_counter() - started) * 1000
                            samples += len(pcm)
                            emit(
                                {
                                    "id": identity,
                                    "event": "audio",
                                    "pcm": base64.b64encode(pcm.tobytes()).decode(),
                                    "compute_ms": elapsed,
                                    "audio_ms": len(pcm) / 16,
                                }
                            )
                    if not cancel.is_set():
                        pcm = np.clip(limit(converter.finish()), -CEILING, CEILING).astype("<i2", copy=False)
                        if len(pcm):
                            samples += len(pcm)
                            emit(
                                {
                                    "id": identity,
                                    "event": "audio",
                                    "pcm": base64.b64encode(pcm.tobytes()).decode(),
                                    "compute_ms": 0.0,
                                    "audio_ms": len(pcm) / 16,
                                }
                            )
                finally:
                    generator.close()
                emit(
                    {
                        "id": identity,
                        "event": "done",
                        "cancelled": cancel.is_set(),
                        "stats": {
                            "first_audio_ms": first,
                            "compute_ms": compute,
                            "audio_ms": samples / 16,
                            "voice": speaking["name"],
                            "reference": bool(speaking["reference"]),
                            **engine.memory(),
                        },
                    }
                )
            else:
                raise ValueError("Unknown worker command")
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            emit({"id": identity, "event": "error", "error": type(error).__name__})
            # Never continue with a partially moved model or a failed CUDA allocator.
            return
        finally:
            with guard:
                active.pop(identity, None)


def main(argv=None):
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(prog="python -m assistant_server.tts.breeze.worker", description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="the downloaded Breeze TTS 2")
    parser.add_argument("--voices", type=Path, required=True, help="the voices' folder (tts.voices.Voices)")
    parser.add_argument("--voice", type=Path, help="one voice folder that always speaks")
    parser.add_argument("--resident", action="store_true", help="keep the weights on the GPU between replies")
    args = parser.parse_args(argv)
    # The protocol owns stdout; anything else printed goes to stderr.
    wire, sys.stdout = sys.stdout, sys.stderr
    from ..voices import Voices, load_voice

    def make_engine():
        from .engine import BreezeEngine

        return BreezeEngine(args.model, resident=args.resident)

    serve(make_engine, Voices(args.voices), wire, voice=load_voice(args.voice) if args.voice else None)


if __name__ == "__main__":
    main()
