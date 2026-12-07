"""Bounded decoded PCM history on a physical stream spanning logical requests."""

from collections import deque
import threading
import numpy as np


class CaptureContinuity:
    def __init__(self, stream, maximum_samples=64000):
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

    def prefix(self, start):
        with self.lock:
            if type(start) is not int or start < self.count - self.retained or not 0 <= start <= self.count:
                raise ValueError("Continuation prefix is outside retained audio")
            pcm = np.concatenate(self.frames) if self.frames else np.empty(0, dtype=np.int16)
            return pcm[start - (self.count - self.retained) :].copy()
