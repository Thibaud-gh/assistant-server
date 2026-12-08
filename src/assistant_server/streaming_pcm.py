"""Bounded-history, zero-phase streaming PCM conversion for local TTS audio."""

from __future__ import annotations

import math
import numpy as np
from scipy.signal import firwin


def soft_limit(pcm, knee=11585, ceiling=16384):
    """Round off what would pass the ceiling instead of cutting it flat.

    For a voice with its own gain: samples under the knee (-9 dB) are untouched,
    louder ones are bent smoothly towards the ceiling (-6 dB, where the worker
    cuts everything). One sample at a time, so it works on any chunk.
    """
    samples = np.asarray(pcm, dtype=np.float64)
    size = np.abs(samples)
    room = float(ceiling - knee)
    bent = knee + room * np.tanh((size - knee) / room)
    return np.rint(np.where(size > knee, np.sign(samples) * bent, samples)).astype(np.int16)


class StreamingPCM16:
    """Convert mono float audio to continuous PCM16 without chunk resets.

    The filter matches scipy's default ``resample_poly`` Kaiser FIR, including
    zero padding at the utterance boundaries. Output is held until its required
    future input is available (16 input samples for24kHz ->16kHz). ``finish``
    emits the remaining tail and fixes the total length to ceil(N*out/in).
    Gain is fixed for the entire utterance; no per-chunk normalization is used.
    Instances belong to one utterance and are not thread safe.
    """

    def __init__(self, input_rate=24000, output_rate=16000, gain=0.45):
        if (
            not isinstance(input_rate, int)
            or isinstance(input_rate, bool)
            or not isinstance(output_rate, int)
            or isinstance(output_rate, bool)
            or input_rate <= 0
            or output_rate <= 0
        ):
            raise ValueError("Sample rates must be positive integers")
        # Above 1 only for a quiet voice with its own gain (a voice folder's gain_db, tts.styles).
        if not math.isfinite(gain) or not 0 <= gain <= 4:
            raise ValueError("Gain must be finite and in[0,4]")
        factor = math.gcd(input_rate, output_rate)
        self._up = output_rate // factor
        self._down = input_rate // factor
        # Avoid unexpectedly huge rational filters for an erroneous rate.
        if max(self._up, self._down) > 512:
            raise ValueError("Reduced sample-rate ratio is too large")
        self.input_rate = input_rate
        self.output_rate = output_rate
        self.gain = float(gain)
        self._half = 10 * max(self._up, self._down) if self._up != self._down else 0
        self._filter = (
            firwin(2 * self._half + 1, 1 / max(self._up, self._down), window=("kaiser", 5.0)) * self._up
            if self._half
            else np.ones(1, dtype=np.float64)
        )
        self._keep = (len(self._filter) - 1 + self._up - 1) // self._up + 1
        self._history = np.empty(0, dtype=np.float64)
        self._total = 0
        self._next = 0
        self._finished = False

    @staticmethod
    def _empty():
        return np.empty(0, dtype=np.int16)

    def _pcm(self, audio):
        if not np.isfinite(audio).all():
            raise ValueError("Nonfinite filtered audio")
        # Clip before integer conversion: an oversized sample must saturate,
        # never wrap. The fixed gain also preserves relative chunk loudness.
        scaled = np.clip(audio * self.gain, -1.0, 1.0)
        return np.clip(np.rint(scaled * 32768.0), -32768, 32767).astype(np.int16)

    def _render(self, buffer, start, end):
        if end <= self._next:
            return self._empty()
        # Each emitted output j is convolution[half + j*down]. Anchoring this
        # in absolute input coordinates preserves phase across arbitrary splits.
        expanded = np.zeros((len(buffer) - 1) * self._up + 1, dtype=np.float64)
        expanded[:: self._up] = buffer
        filtered = np.convolve(expanded, self._filter)
        first = self._half + self._next * self._down - start * self._up
        count = end - self._next
        output = filtered[first : first + count * self._down : self._down]
        if len(output) != count:
            raise RuntimeError("Resampler output alignment failed")
        result = self._pcm(output)
        self._next = end
        return result

    def feed(self, audio):
        if self._finished:
            raise RuntimeError("Resampler already finished")
        value = np.asarray(audio)
        if value.ndim != 1 or not np.issubdtype(value.dtype, np.number) or np.iscomplexobj(value):
            raise ValueError("Expected real mono audio")
        value = value.astype(np.float64, copy=False)
        if not np.isfinite(value).all():
            raise ValueError("Expected finite audio")
        if not len(value):
            return self._empty()
        start = self._total - len(self._history)
        buffer = np.concatenate((self._history, value))
        self._total += len(value)
        # Only emit j when floor((half+j*down)/up) is a known input sample.
        end = max(0, (self._total * self._up - self._half + self._down - 1) // self._down)
        result = self._render(buffer, start, end)
        self._history = buffer[-self._keep :].copy()
        return result

    def finish(self):
        if self._finished:
            return self._empty()
        self._finished = True
        if not self._total:
            return self._empty()
        end = (self._total * self._up + self._down - 1) // self._down
        result = self._render(self._history, self._total - len(self._history), end)
        self._history = np.empty(0, dtype=np.float64)
        return result
