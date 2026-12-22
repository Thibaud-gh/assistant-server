"""Turn-owned GPU phases; model copies and worker callbacks never hold a condition lock."""

from __future__ import annotations
from contextlib import contextmanager
import threading
import time


class HandoffCancelled(RuntimeError):
    """A newer capture, shutdown or the caller cancelled a GPU request."""


class GpuHandoff:
    def __init__(self, models, log=lambda *a, **kw: None):
        self.models = models
        self.log = log
        self.backend = None
        self.offload_aux = True
        self.condition = threading.Condition()
        # Speech may start while the turn's own recognition pass is still running
        # (set_backend(overlap=True)): with every model resident nothing moves, and
        # the wait cost each spoken rule answer 150 to 190 ms (measured).
        self.overlap = False
        self.generation = 0
        self.owner = None
        self.asr_token = None
        self.speech_token = None
        self.speech_owner = None
        self.speech_cancel = None
        # The turn whose speech goes on beside the next capture (keep_speech), then beside
        # the one that has begun.
        self.keep_next = None
        self.kept = None
        self.closed = False
        self.fault = None

    @property
    def phase(self):
        """What holds the GPU: speech (possibly beside recognition), recognition, or None."""
        if self.speech_token is not None:
            return ("speech", self.speech_token)
        if self.asr_token is not None:
            return ("asr", self.asr_token)
        return None

    def set_backend(self, backend, offload_aux=True, overlap=False):
        if type(offload_aux) is not bool or type(overlap) is not bool:
            raise ValueError("offload_aux and overlap must be booleans")
        if overlap and offload_aux:
            raise ValueError("Speech can only overlap recognition when no model is moved")
        with self.condition:
            if self.phase is not None:
                raise RuntimeError("Cannot change speech backend during GPU work")
            if self.generation:
                raise RuntimeError("Set speech backend before capture begins")
            if self.backend is not None and self.backend is not backend:
                raise RuntimeError("Speech backend is already configured")
            self.backend = backend
            self.offload_aux = offload_aux
            self.overlap = overlap

    def keep_speech(self, owner):
        """The reply of turn `owner` is paused for the capture about to begin: that capture
        does not end its speech, which goes on being made beside the recognition, so that the
        reply can resume. False when that cannot be: it is still being made, and speech and
        recognition cannot share the GPU (no overlap). Holds for the next capture only."""
        with self.condition:
            if self.speech_token is not None and not self.overlap:
                return False
            self.keep_next = owner
            return True

    def new_turn(self, owner):
        with self.condition:
            self.generation += 1
            self.owner = owner
            self.kept, self.keep_next = self.keep_next, None
            if self.speech_cancel is not None and not self._speech_kept():
                self.speech_cancel.set()
            self.condition.notify_all()
            return self.generation

    def _speech_kept(self):
        return self.overlap and self.kept is not None and self.speech_owner == self.kept

    def _check(self, cancel, generation=None, owner=None, startup=False):
        if self.closed or cancel.is_set():
            raise HandoffCancelled("GPU request cancelled")
        if self.fault is not None:
            raise RuntimeError("GPU handoff recovery failed") from self.fault
        if generation is not None and generation != self.generation:
            raise HandoffCancelled("ASR turn superseded")
        if owner is not None and owner not in (self.owner, self.kept):
            raise HandoffCancelled("Speech turn superseded")
        if startup and self.generation:
            raise HandoffCancelled("Startup speech lease cannot follow a capture")

    def _aux(self, device):
        if not self.offload_aux:
            return
        # Every recogniser but the main one (Nemotron live) may be parked.
        for name, model in self.models.items():
            if name != "qwen":
                model.move_to(device)

    def _release_cuda_cache(self):
        # The resident path keeps all weights in place. Only unused allocator
        # blocks left by completed ASR turns are returned before worker activation.
        # No import or CUDA initialization is needed for model-free test adapters.
        torch = getattr(self.models.get("qwen", next(iter(self.models.values()))), "torch", None)
        if torch is not None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @contextmanager
    def asr_lease(self, generation, cancel):
        token = object()
        with self.condition:
            while True:
                self._check(cancel, generation=generation)
                if self.asr_token is None and (self.speech_token is None or self._speech_kept()):
                    break
                self.condition.wait(0.05)
            self.asr_token = token
            beside_speech = self.speech_token is not None
        try:
            # A speech exit normally already does this. Repeating it is cheap
            # and idempotent, and also covers the first capture after startup.
            # Not beside a paused reply still being made: it parks when it has ended.
            if self.backend is not None and not beside_speech:
                self.backend.park()
                self._aux("cuda:0")
            with self.condition:
                self._check(cancel, generation=generation)
            yield
        finally:
            with self.condition:
                if self.asr_token is token:
                    self.asr_token = None
                self.condition.notify_all()

    @contextmanager
    def speech_lease(self, owner, cancel):
        if self.backend is None:
            raise RuntimeError("Speech backend is not configured")
        token = object()
        startup = owner is None
        with self.condition:
            generation = self.generation
            while True:
                self._check(cancel, generation=generation, owner=owner, startup=startup)
                if self.speech_token is None and (self.overlap or self.asr_token is None):
                    break
                self.condition.wait(0.05)
            self.speech_token = token
            self.speech_owner = owner
            self.speech_cancel = cancel
            beside_asr = self.asr_token is not None
        started = time.perf_counter()
        try:
            # Include even a partly moved model in recovery if a transfer fails.
            self._aux("cpu")
            # Not while recognition runs: synchronize would wait for its kernels.
            if not self.offload_aux and not beside_asr:
                self._release_cuda_cache()
            with self.condition:
                self._check(cancel, generation=generation, owner=owner, startup=startup)
            self.backend.activate(cancel)
            with self.condition:
                self._check(cancel, generation=generation, owner=owner, startup=startup)
            self.log(
                "gpu.speech.ready",
                session=owner,
                prepare_ms=round((time.perf_counter() - started) * 1000, 2),
                offload_aux=self.offload_aux,
                beside_asr=beside_asr,
            )
            yield
        finally:
            recovery_error = None
            # The voice parks (backend.park: what can leave the GPU leaves) before the
            # auxiliary recognisers come back to it, so they never overlap on a card too small
            # to hold both at once.
            try:
                self.backend.park()
            except Exception as error:
                recovery_error = error
            if recovery_error is None:
                try:
                    self._aux("cuda:0")
                except Exception as error:
                    recovery_error = error
            with self.condition:
                if recovery_error is not None:
                    self.fault = recovery_error
                if self.speech_token is token:
                    self.speech_token = None
                    self.speech_owner = None
                    self.speech_cancel = None
                self.condition.notify_all()
            if recovery_error is not None:
                self.log(
                    "gpu.recovery.failed",
                    error=type(recovery_error).__name__,
                    detail=str(recovery_error)[:200],
                )
                raise RuntimeError("GPU handoff recovery failed") from recovery_error

    def close(self):
        with self.condition:
            self.closed = True
            if self.speech_cancel is not None:
                self.speech_cancel.set()
            self.condition.notify_all()
