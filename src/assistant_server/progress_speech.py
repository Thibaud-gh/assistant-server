"""One short post-commit acknowledgement, independent of the planner's event reader."""

import re
import threading
import time


class ProgressSpeech:
    def __init__(self, turn):
        self.turn = turn
        self.lock = threading.Lock()
        self.thread = None
        self.final_ready = threading.Event()
        self.cancelled = threading.Event()

    def submit(self, text):
        text = " ".join(str(text).split())
        if not text or len(text) > 180 or len(text.split()) > 22 or re.search(r"https?://|spotify:", text):
            return
        with self.lock:
            if self.thread or self.final_ready.is_set() or self.turn.cancelled.is_set():
                return
            self.turn.metrics["ack_text_ready_ms"] = round(
                (time.perf_counter() - self.turn.started) * 1000, 2
            )
            self.thread = threading.Thread(
                target=self._run, args=(text,), name="assistant-progress-speech", daemon=True
            )
            self.thread.start()

    def _run(self, text):
        t = self.turn
        try:
            while t.commit is not None and not t.commit.wait(0.025):
                if self.cancelled.is_set() or t.cancelled.is_set() or self.final_ready.is_set():
                    return
            if self.cancelled.is_set() or t.cancelled.is_set() or self.final_ready.is_set():
                return
            t.signal("ack", "Preparing acknowledgement", state="active")
            voice = t.assistant.tts
            options = {"owner": t.owner} if getattr(voice, "needs_owner", False) else {}

            def chunks():
                first = True
                for pcm in voice.chunks(text, self.cancelled, **options):
                    if first:
                        first = False
                        t.metrics["ack_spoken"] = True
                        t.metrics["ack_first_audio_after_eof_ms"] = (
                            round((time.perf_counter() - t.audio_end) * 1000, 2) if t.audio_end else None
                        )
                        t.signal("ack", text, state="active")
                    yield pcm

            t.session.stream_speech(chunks(), t.owner, self.cancelled, intermediate=True)
            t.signal("ack", "Acknowledgement finished", state="complete")
        except Exception as error:
            if not t.cancelled.is_set():
                t.assistant.log("assistant.ack_failed", session=t.owner, error=type(error).__name__)

    def finish(self):
        self.final_ready.set()
        thread = self.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(10)
        if thread is not None and thread.is_alive():
            self.cancelled.set()
            thread.join(3)

    def cancel(self):
        self.cancelled.set()
        self.final_ready.set()
