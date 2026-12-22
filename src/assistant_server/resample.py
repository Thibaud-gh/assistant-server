"""Streaming sample-rate conversion of int16 mono audio (the session's playback, devices)."""

import math

import numpy as np


class Resampler:
    """Streaming sample-rate conversion of int16 mono audio, any length per call.

    Going down, a windowed-sinc low-pass filter removes what the lower rate cannot hold;
    then samples are interpolated at the output positions, carrying the fractional position
    from one call to the next. Plenty for speech; adds well under 1 ms of delay."""

    def __init__(self, rate_in, rate_out, taps=63):
        self.rate_in, self.rate_out = int(rate_in), int(rate_out)
        self.step = self.rate_in / self.rate_out  # input samples per output sample
        self.position = 0.0  # where the next output sample falls in self.pending
        self.pending = np.zeros(0, dtype=np.float64)
        self.filter = None
        if self.rate_out < self.rate_in:
            cutoff = 0.45 * self.rate_out / self.rate_in  # cycles per input sample
            n = np.arange(taps) - (taps - 1) / 2
            h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
            self.filter = h / h.sum()
            self.history = np.zeros(taps - 1, dtype=np.float64)

    def process(self, pcm):
        audio = np.asarray(pcm, dtype=np.int16).reshape(-1)
        if self.rate_in == self.rate_out:
            return audio.copy()
        x = audio.astype(np.float64)
        if self.filter is not None:
            joined = np.concatenate([self.history, x])
            x = np.convolve(joined, self.filter, mode="valid")
            self.history = joined[len(joined) - len(self.history) :]
        buffer = np.concatenate([self.pending, x])
        last = len(buffer) - 1  # interpolation needs the sample after each position
        if last <= self.position:
            self.pending = buffer
            return np.zeros(0, dtype=np.int16)
        count = int(math.floor((last - self.position) / self.step)) + 1
        if self.position + (count - 1) * self.step >= last:
            count -= 1
        where = self.position + self.step * np.arange(count)
        index = np.floor(where).astype(np.int64)
        frac = where - index
        out = buffer[index] * (1 - frac) + buffer[index + 1] * frac
        following = self.position + self.step * count
        # Going down, the next position may lie past what has come: what is left to skip stays.
        drop = min(int(math.floor(following)), len(buffer))
        self.pending = buffer[drop:]
        self.position = following - drop
        return np.clip(np.round(out), -32768, 32767).astype(np.int16)
