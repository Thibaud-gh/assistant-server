"""The voice: Breeze TTS 2 on the GPU, speaking as Young Velvet unless you choose another.

    python -m assistant_server.models download --only voice

It delivers each reply in the style the planner chose (tts.styles) and performs the vocal
events written in it, such as "(laugh)". The model runs in a worker process of its own
(tts.breeze.worker, started with this interpreter), so its GPU memory is freed when it ends;
beside the recognisers it takes turns on the GPU through their handoff (share_gpu, which the
Assistant calls). The weights and the audio they make are for research and non-commercial
use only (the model's licence, printed by the download command).

A voice is a folder (tts.voices). Design one from a description, or add one from a clip, then
choose it; it speaks from the next reply on:

    python -m assistant_server.tts.breeze design NAME "A description of the voice."
    python -m assistant_server.tts.breeze use NAME
"""

from contextlib import contextmanager
from pathlib import Path
import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid

import numpy as np

from ... import models
from ...config import current
from ...gpu_handoff import HandoffCancelled
from ..voices import load_voice
from .worker import MAX_TEXT, PREFIX

# Bounds of one worker answer and one PCM chunk (the worker's are smaller).
MAX_LINE = 131072
MAX_CHUNK = 65536
# The first load's deadline: on a 16 GB desktop it took about 4 minutes (measured: 244 s).
FIRST_LOAD_S = 600


def work_folder(config):
    """The worker's own folder in the data folder: its log and the compile caches (TorchInductor,
    Triton) that make starts after the first shorter."""
    return config.tts_models / "breeze-work"


def loading_line(config):
    """What a command prints while the voice loads (the times measured on a 16 GB desktop)."""
    return (
        "Loading the voice: about 4 minutes the first time, while it compiles parts of itself\n"
        "(kept for later starts in %s), under 3 minutes after..." % work_folder(config)
    )


class _Cancellation:
    """One speech request's cancel: the caller's (`outer`, a turn's own), or this request's
    alone (`stop`), which set() sets: losing the GPU does not cancel the turn."""

    def __init__(self, outer, stop):
        self.outer = outer
        self.stop = stop

    def is_set(self):
        return self.outer.is_set() or self.stop.is_set()

    def set(self):
        self.stop.set()


class BreezeVoice:
    """The TTS protocol (assistant_server.tts) over Breeze TTS 2 in a worker process.

    voice: a voice folder that always speaks (default: the voice in use, tts.voices.Voices: the
    one named in the data folder's voices/active.json, else Young Velvet). resident: keep the
    weights on the GPU between replies (measured: 3,941 MiB of the card, 3,540 MiB of it
    PyTorch's); False moves what can move to the CPU while the recognisers work, and back
    before each reply (about 0.3 s more before the first sound). work: the folder of the compile
    caches (default: work_folder()). worker_log: the worker's log file (default: worker.log
    there)."""

    voice_label = "Breeze TTS 2"
    needs_owner = True
    # It performs the delivery styles of tts.styles (the Assistant offers them to the planner).
    styles = True

    def __init__(self, voice=None, resident=True, config=None, log=None, work=None, worker_log=None):
        self.config = config or current()
        self.voice = voice
        if voice is not None:
            load_voice(voice)  # refuses a voice that cannot be used, now
        self.resident = resident
        self.work = Path(work or work_folder(self.config))
        self.worker_log = Path(worker_log or self.work / "worker.log")
        self.log = log or (lambda *a, **kw: None)
        # The recognisers' GPU handoff (share_gpu), or None for a voice alone on the GPU.
        self.gpu = None
        self.process = None
        self.messages = None
        self.reader = None
        self.stderr = None
        self.rpc_lock = threading.RLock()
        self.write_lock = threading.Lock()
        self.closed = False
        self.loaded = False
        # The id of the activate command that is loading the model, until it is answered.
        self.loading = None
        self.lifecycle_lock = threading.Lock()
        self.process_lock = threading.RLock()
        self.closing = False
        self.close_done = threading.Event()
        self.active = {}
        self.reader_failed = threading.Event()
        self.last_stats = {}

    # ---- the worker process ------------------------------------------------------------

    def worker(self):
        """(command, environment) of the worker process."""
        folder = models.require("voice", self.config, hash_files=False)
        command = [sys.executable, "-m", "assistant_server.tts.breeze.worker", "--model", str(folder)]
        command += ["--voices", str(self.config.voices)]
        command += ["--voice", str(self.voice)] if self.voice else []
        command += ["--resident"] if self.resident else []
        environment = dict(
            self.environment(),
            TORCHINDUCTOR_COMPILE_THREADS="1",
            TORCHINDUCTOR_CACHE_DIR=str(self.work / "inductor-cache"),
            TRITON_CACHE_DIR=str(self.work / "triton-cache"),
        )
        return command, environment

    @staticmethod
    def environment():
        """This process's environment, with this package found first wherever the worker starts."""
        package = str(Path(__file__).resolve().parents[3])
        paths = [package] + [
            str(Path(p).resolve()) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p
        ]
        return dict(os.environ, PYTHONPATH=os.pathsep.join(paths))

    def start(self):
        with self.rpc_lock:
            if self.closed:
                raise RuntimeError("TTS backend is closed")
            if self.process is not None:
                if self.process.poll() is None:
                    return
                self._terminate()
            if self.closing:
                raise RuntimeError("TTS backend is closing")
            command, env = self.worker()
            self.worker_log.parent.mkdir(parents=True, exist_ok=True)
            self.stderr = self.worker_log.open("ab")
            os.chmod(self.worker_log, 0o600)
            self.process = subprocess.Popen(
                command,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.stderr,
                bufsize=65536,
            )
            self.messages = queue.Queue(maxsize=8)
            self.reader_failed = threading.Event()
            messages = self.messages
            process = self.process
            failed = self.reader_failed

            def receive():
                try:
                    while True:
                        line = process.stdout.readline(MAX_LINE + 1)
                        if not line:
                            break
                        if len(line) > MAX_LINE:
                            raise ValueError("Oversized worker response")
                        if not line.startswith(PREFIX.encode()):
                            continue
                        value = json.loads(line[len(PREFIX) :])
                        if not isinstance(value, dict):
                            raise ValueError("Worker response must be an object")
                        while process.poll() is None:
                            try:
                                messages.put(value, timeout=0.1)
                                break
                            except queue.Full:
                                pass
                except Exception as error:
                    failed.set()
                    # Do not leave a live CUDA worker with no protocol reader.
                    # The RPC owner reaps it and closes streams outside this thread.
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass
                    self.log("tts.worker.protocol_error", error=type(error).__name__, detail=str(error)[:200])
                finally:
                    # Nonblocking insertion isn't required: every live RPC polls
                    # the process as well, so a full queue cannot hide its death.
                    try:
                        messages.put_nowait({"event": "eof"})
                    except queue.Full:
                        pass

            self.reader = threading.Thread(target=receive, name="breeze-replies", daemon=True)
            self.reader.start()

    def _send(self, value):
        with self.write_lock:
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError("Breeze worker unavailable")
            self.process.stdin.write((json.dumps(value, separators=(",", ":")) + "\n").encode())
            self.process.stdin.flush()

    def _poll(self, deadline):
        if self.reader_failed.is_set():
            raise RuntimeError("Breeze protocol reader failed")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Breeze worker deadline exceeded")
        try:
            value = self.messages.get(timeout=min(0.1, remaining))
        except queue.Empty:
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError("Breeze worker exited")
            return None
        if value.get("event") == "eof":
            raise RuntimeError("Breeze worker output closed")
        return value

    def _next(self, deadline):
        while True:
            value = self._poll(deadline)
            if value is not None:
                return value

    def _terminate(self):
        with self.process_lock:
            process = self.process
            if process is None:
                return
            if process.poll() is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            for stream in [process.stdin, process.stdout, self.stderr]:
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass
            self.process = None
            self.loaded = False
            self.loading = None

    @staticmethod
    def _done(response, identity):
        """The stats of the worker's answer to command `identity`; None while it has not come."""
        if response is None or response.get("event") == "boot":
            return None
        if response.get("id") != identity:
            raise RuntimeError("Unexpected worker response")
        if response.get("event") == "error":
            raise RuntimeError("Breeze " + response.get("error", "error"))
        return response.get("stats", {}) if response.get("event") == "done" else None

    def _rpc(self, op, cancel=None, timeout=30):
        with self.rpc_lock:
            if self.closing and op not in {"park", "close"}:
                raise RuntimeError("TTS backend is closing")
            self.start()
            identity = uuid.uuid4().hex
            self._send({"op": op, "id": identity})
            deadline = time.monotonic() + timeout
            sent_cancel = False
            try:
                while True:
                    if cancel is not None and cancel.is_set() and not sent_cancel:
                        self._send({"op": "cancel", "id": identity})
                        sent_cancel = True
                        deadline = min(deadline, time.monotonic() + 10)
                    stats = self._done(self._poll(deadline), identity)
                    if stats is not None:
                        return stats
            except Exception:
                self._terminate()
                raise

    def _load(self, cancel):
        """The first activate of a worker, which loads the model: minutes. A reply cancelled
        meanwhile stops waiting, not the load: the next one waits for the same load."""
        with self.rpc_lock:
            if self.closing:
                raise RuntimeError("TTS backend is closing")
            self.start()
            if self.loading is None:
                identity = uuid.uuid4().hex
                self._send({"op": "activate", "id": identity})
                self.loading = identity
            deadline = time.monotonic() + FIRST_LOAD_S
            try:
                while not cancel.is_set():
                    stats = self._done(self._poll(deadline), self.loading)
                    if stats is not None:
                        self.loading = None
                        return stats
            except Exception:
                self._terminate()
                raise
        raise HandoffCancelled("Reply cancelled while the voice loads")

    # ---- the GPU -----------------------------------------------------------------------

    def share_gpu(self, recognisers):
        """Take turns on the GPU with `recognisers` (asr.recognisers.Recognisers): they park
        this voice while they work, and it activates before each reply. Before any capture."""
        recognisers.set_speech_backend(self, overlap=self.resident)
        self.gpu = recognisers

    def prepare(self):
        """Load the model now, not at the first reply: about 4 minutes the first time (it
        compiles parts of itself into work_folder()), under 3 minutes after."""
        with self._lease(None, threading.Event()):
            pass

    @contextmanager
    def _lease(self, owner, cancel):
        if self.gpu is not None:
            with self.gpu.speech_lease(owner, cancel):
                yield
        else:
            # Alone on the GPU: it activates once and stays, for as long as its worker lives.
            if not self.ready():
                self.activate(cancel)
            yield

    def ready(self):
        """Whether the worker is running with the model loaded."""
        process = self.process
        return self.loaded and process is not None and process.poll() is None

    def activate(self, cancel):
        stats = self._rpc("activate", cancel) if self.ready() else self._load(cancel)
        self.loaded = True
        self.log("tts.breeze.active", **stats)
        return stats

    def park(self):
        with self.rpc_lock:
            if self.process is None:
                return {}
            if self.process.poll() is not None:
                self._terminate()
                return {"worker_reset": True}
            if self.loading is not None:
                # A reply was cancelled during the load. A voice that stays on the GPU goes on
                # loading; one that must leave it to the recognisers starts again later.
                if self.resident:
                    return {}
                self._terminate()
                return {"worker_reset": True}
            try:
                stats = self._rpc("park")
            except Exception as error:
                # _rpc reaps a failed worker. Its CUDA allocations are then
                # gone, so auxiliary ASRs may safely return to the GPU.
                if self.process is not None:
                    raise
                self.log("tts.breeze.worker_reset", error=type(error).__name__, detail=str(error)[:200])
                return {"worker_reset": True}
            self.log("tts.breeze.parked", **stats)
            return stats

    # ---- speech ------------------------------------------------------------------------

    def _audio(self, text, cancel, on_chunk, style=None):
        with self.rpc_lock:
            identity = uuid.uuid4().hex
            self._send({"op": "speak", "id": identity, "text": text, **({"style": style} if style else {})})
            sent_cancel = False
            done = False
            deadline = time.monotonic() + 180
            started = time.perf_counter()
            cursor = None
            gaps = 0.0
            try:
                while True:
                    if cancel.is_set() and not sent_cancel:
                        self._send({"op": "cancel", "id": identity})
                        sent_cancel = True
                        deadline = min(deadline, time.monotonic() + 10)
                    message = self._poll(deadline)
                    if message is None:
                        continue
                    if message.get("id") != identity:
                        raise RuntimeError("Stale worker message")
                    event = message.get("event")
                    if event == "done":
                        done = True
                        self.last_stats = dict(message.get("stats", {}), prefetch_gap_ms=round(gaps, 3))
                        self.log(
                            "tts.breeze.generated",
                            cancelled=message.get("cancelled", False),
                            **self.last_stats,
                        )
                        return
                    if event == "error":
                        raise RuntimeError("Breeze " + message.get("error", "error"))
                    if event != "audio":
                        raise RuntimeError("Invalid worker message")
                    raw = base64.b64decode(message["pcm"], validate=True)
                    if not raw or len(raw) > MAX_CHUNK or len(raw) % 2:
                        raise RuntimeError("Invalid PCM chunk")
                    audio = np.frombuffer(raw, dtype="<i2").copy()
                    if np.abs(audio.astype(np.int32)).max() > 16384:
                        raise RuntimeError("TTS headroom exceeded")
                    if not cancel.is_set():
                        ready = (time.perf_counter() - started) * 1000
                        if cursor is None:
                            cursor = ready
                        gaps += max(0, ready - cursor)
                        cursor = max(cursor, ready) + len(audio) / 16
                        if on_chunk:
                            on_chunk(
                                {"compute_ms": float(message["compute_ms"]), "audio_ms": len(audio) / 16}
                            )
                        yield audio
            finally:
                if not done:
                    # Drain a cancelled request so park never consumes its audio.
                    try:
                        if self.reader_failed.is_set():
                            raise RuntimeError("Breeze protocol reader failed")
                        self._send({"op": "cancel", "id": identity})
                        until = time.monotonic() + 10
                        while True:
                            value = self._next(until)
                            if value.get("id") != identity:
                                raise RuntimeError("Stale worker message while draining")
                            if value.get("id") == identity and value.get("event") in {"done", "error"}:
                                break
                    except Exception:
                        self._terminate()

    def chunks(self, text, cancel, on_chunk=None, owner=None, style=None):
        """int16 audio at 16 kHz for `text` in `style` (tts.styles.STYLES, or None for the
        voice as described), made ahead of playback in a thread of its own."""
        if not 0 < len(text) <= MAX_TEXT:
            raise ValueError("Speech is 1 to %d characters at a time, not %d" % (MAX_TEXT, len(text)))
        ready = queue.Queue(maxsize=32)
        stop = threading.Event()
        finished = threading.Event()
        combined = _Cancellation(cancel, stop)
        with self.lifecycle_lock:
            if self.closed or self.closing:
                raise RuntimeError("TTS backend is closing")
            self.active[combined] = finished

        def put(value):
            while not combined.is_set():
                try:
                    ready.put(value, timeout=0.05)
                    return True
                except queue.Full:
                    pass
            return False

        def produce():
            try:
                with self._lease(owner, combined):
                    generator = self._audio(text, combined, on_chunk, style)
                    try:
                        for audio in generator:
                            if not put(audio):
                                break
                    finally:
                        generator.close()
            except Exception as error:
                put(error)
            finally:
                finished.set()
                put(None)
                with self.lifecycle_lock:
                    self.active.pop(combined, None)

        worker = threading.Thread(target=produce, name="breeze-prefetch", daemon=True)
        worker.start()
        try:
            while not cancel.is_set():
                if stop.is_set():
                    raise RuntimeError("The voice was stopped: a newer capture has the GPU, or it is closing")
                try:
                    value = ready.get(timeout=0.1)
                except queue.Empty:
                    if finished.is_set():
                        return
                    continue
                if value is None:
                    return
                if isinstance(value, Exception):
                    raise value
                yield value
        finally:
            stop.set()
            # A new recognition pass also waits for the GPU lease; do not release
            # that lease until the worker has acknowledged cancellation.
            worker.join(timeout=12)
            if worker.is_alive():
                self._terminate()
                worker.join(timeout=2)

    def close(self):
        with self.lifecycle_lock:
            if self.closed:
                return
            if self.closing:
                owner = False
                active = []
            else:
                self.closing = True
                owner = True
                active = list(self.active.items())
        if not owner:
            self.close_done.wait(20)
            return
        try:
            # Signal before acquiring RPC ownership: a producer can be holding
            # that lock while waiting on its full PCM prefetch queue.
            for cancel, finished in active:
                cancel.set()
            deadline = time.monotonic() + 12
            for cancel, finished in active:
                finished.wait(max(0, deadline - time.monotonic()))
            if any(not finished.is_set() for cancel, finished in active):
                self._terminate()
                for cancel, finished in active:
                    finished.wait(2)
            acquired = self.rpc_lock.acquire(timeout=2)
            if not acquired:
                self._terminate()
                return
            try:
                try:
                    if self.ready():
                        self._rpc("close", timeout=5)
                except Exception:
                    pass
                self._terminate()
            finally:
                self.rpc_lock.release()
        finally:
            with self.lifecycle_lock:
                self.closed = True
            self.close_done.set()
