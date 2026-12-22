"""Bounded decoded PCM history on a physical stream spanning logical requests."""

from collections import deque
import threading
import numpy as np


class CaptureContinuity:
    # How long after a handoff is asked for the next turn may still begin (at most: the
    # session gives the device 3 s to answer), while the stream goes on.
    HANDOFF = 48000

    def __init__(self, stream, maximum_samples=160000):
        self.stream = stream
        self.count = 0
        self.maximum_samples = maximum_samples
        self.frames = deque()
        self.retained = 0
        self.lock = threading.RLock()

    def feed(self, pcm):
        frame = np.asarray(pcm, dtype=np.int16).reshape(-1).copy()
        with self.lock:
            self.frames.append(frame)
            self.count += len(frame)
            self.retained += len(frame)
            while self.frames and self.retained - len(self.frames[0]) >= self.maximum_samples:
                self.retained -= len(self.frames.popleft())

    def earliest(self, start):
        """`start`, or the first sample after it that is sure to be kept until the next turn
        begins: speech that began too long ago is handed over without its first words."""
        with self.lock:
            return max(start, self.count - (self.maximum_samples - self.HANDOFF))

    def prefix(self, start):
        with self.lock:
            if type(start) is not int or start < self.count - self.retained or not 0 <= start <= self.count:
                raise ValueError("Continuation prefix is outside retained audio")
            pcm = np.concatenate(self.frames) if self.frames else np.empty(0, dtype=np.int16)
            return pcm[start - (self.count - self.retained) :].copy()
