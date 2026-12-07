"""Acoustic echo cancellation in the device: the computer device plays the reply through its own
speaker and hears it again at its microphone, so it removes it before the microphone audio
leaves the device. (The assistant itself does no echo cancellation: a device either cancels
its own echo and says so, `DeviceSession(echo_cancelled=True)`, or the session does not
listen over its replies.)

The device knows exactly what went to its speaker. Pass every piece of audio the speaker
takes to `reference()`, and every microphone block through `process_pair()`:

    canceller = EchoCanceller()
    canceller.reference(played, at_sample=mic_samples)    # as the speaker takes it
    cleaned, speech = canceller.process_pair(mic_block)   # every microphone block, in order
    # cleaned: the main backend's output (what the computer device sends); speech: a linear
    # canceller's output beside WebRTC's, kept for a device that wants it for a recogniser.
    # `process()` returns `cleaned` alone.

All audio is 16 kHz mono int16. `process()` takes any multiple of 10 ms (160 samples) and
returns as many samples, about 10 ms later than it came in. Positions count microphone
samples processed since the canceller was made (the device's capture clock).

The delay between the speaker taking a sample and the microphone hearing it (output and
input buffers, plus the air) is not known and differs per computer. It is estimated from
the audio by cross-correlation (GCC-PHAT) 0.5 s into the first reply, and re-checked every
second while one plays; a consistent change (a clock drift, a buffer that grew) is followed.
A known delay can be given as `delay_ms`; it is then the starting point, still checked.
`calibration_chirp()` gives a short quiet sweep a device may play once at start, so the
delay is known before the first reply.

The canceller still has to learn the room: `settled` turns True after 2.5 s of reply, and
`barge_in_ready` tells the device when speech over the reply may count as a barge-in.

Backends, best first; `backend="auto"` takes the first that loads:

- `"webrtc"`: WebRTC's AEC3 (BSD-3-Clause code), through the optional `livekit` package
  (Apache-2.0). Removes nearly all of the echo, distortion of a small speaker included, and
  follows small delay changes itself. Its suppressor also holds the near end back while the
  reply plays, so a linear canceller runs beside it for the `speech` output (SpeexDSP's,
  or the numpy one).
- `"speex"`: SpeexDSP's echo canceller with its residual echo suppressor (BSD-3-Clause), from
  the system library (`libspeexdsp`) through ctypes; no Python package needed. Leaves
  enough echo to fire a voice detector: no barge-in with it.
- `"nlms"`: a frequency-domain adaptive filter with residual echo suppression, in numpy
  alone. Always available; weaker than SpeexDSP, no barge-in with it either.

Measured on 30 simulated rooms when this was written: AEC3 about 35 dB of echo removed once
warm and 1 false barge-in in 30 replies, against 17 to 23 in 30 for SpeexDSP and numpy.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import math

import numpy as np

RATE = 16000
BLOCK = 160  # 10 ms: every backend works in 10 ms blocks
FRAME = 320  # 20 ms: what devices usually send


def _as_int16(pcm):
    audio = np.asarray(pcm).reshape(-1)
    if audio.dtype != np.int16:
        audio = np.clip(np.round(audio), -32768, 32767).astype(np.int16)
    return audio


# ---------------------------------------------------------------------------------------------
# Delay estimation
# ---------------------------------------------------------------------------------------------


class DelayEstimator:
    """GCC-PHAT between the reference (as sent) and the microphone: the lag in samples at which
    the microphone best matches the reference, with a confidence (the peak over the mean
    absolute correlation of the other lags). Only 300 Hz to 4 kHz is used: small speakers play
    little below, and speech carries the timing there."""

    def __init__(self, max_delay=8000, window=24000, low_hz=300, high_hz=4000):
        self.max_delay = int(max_delay)
        self.window = int(window)  # the longest microphone window used
        self.low_hz, self.high_hz = low_hz, high_hz

    def estimate(self, reference, mic):
        """`reference` holds `max_delay` samples more than `mic`, before it: reference[i +
        max_delay] was sent at the same position as mic[i]. Returns (lag, confidence)."""
        ref = np.asarray(reference, dtype=np.float64)
        near = np.asarray(mic, dtype=np.float64)
        if len(ref) != len(near) + self.max_delay:
            raise ValueError("The reference must be max_delay samples longer than the microphone")
        size = 1 << math.ceil(math.log2(len(ref) + len(near)))
        freqs = np.fft.rfftfreq(size, 1 / RATE)
        R = np.fft.rfft(ref, size)
        M = np.fft.rfft(near, size)
        cross = M * np.conj(R)
        cross[(freqs < self.low_hz) | (freqs > self.high_hz)] = 0
        cross /= np.abs(cross) + 1e-9 * (np.abs(cross).max() + 1e-12)
        corr = np.fft.irfft(cross, size)
        # mic[i] = ref[i + max_delay - lag]: correlation at shift (lag - max_delay), modulo size.
        lags = np.arange(self.max_delay + 1)
        values = corr[(lags - self.max_delay) % size]
        peak = int(np.argmax(values))
        others = np.abs(np.delete(values, np.arange(max(0, peak - 16), min(len(values), peak + 17))))
        confidence = float(values[peak] / (others.mean() + 1e-12)) if len(others) else 0.0
        return peak, confidence


# ---------------------------------------------------------------------------------------------
# Backends: each takes aligned 10 ms blocks of reference and microphone, returns the cleaned block
# ---------------------------------------------------------------------------------------------


class NlmsBackend:
    """Partitioned-block frequency-domain adaptive filter (10 ms blocks, 20 ms FFT), with the
    step size set per bin from the estimated residual echo (Valin's MDF idea), so near-end
    speech slows adaptation by itself, and a residual echo suppressor on a 20 ms STFT. Adds
    10 ms of delay to its output (the suppressor's overlap-add)."""

    name = "nlms"
    own_delay = 0
    barge_in = False  # leaves enough echo for the VAD to fire (see EchoCanceller.barge_in_ready)

    def __init__(self, filter_ms=150, suppress=True, mu=1.0, floor_db=-30.0, over=2.0):
        self.options = dict(filter_ms=filter_ms, suppress=suppress, mu=mu, floor_db=floor_db, over=over)
        self.B = BLOCK
        self.N = 2 * BLOCK
        self.P = max(1, int(round(filter_ms * RATE / 1000 / self.B)))
        bins = self.N // 2 + 1
        self.W = np.zeros((self.P, bins), dtype=np.complex128)
        self.X = np.zeros((self.P, bins), dtype=np.complex128)
        self.prev_ref = np.zeros(self.B)
        self.mu = mu
        self.power = np.full(bins, 1e2)
        self.leak = 0.5
        self.Pey = 0.0
        self.Pyy = 1e-6
        self.See = np.full(bins, 1e2)
        self.Syy = np.zeros(bins)
        self.constrain_next = 0
        self.adapted = False
        self.sum_adapt = 0.0
        self.suppress = suppress
        self.floor = 10 ** (floor_db / 20)
        self.over = over
        # Suppressor STFT: sqrt-Hann, 20 ms window, 10 ms hop.
        self.window = np.sqrt(np.hanning(self.N + 1)[: self.N])
        self.e_prev = np.zeros(self.B)
        self.y_prev = np.zeros(self.B)
        self.ola = np.zeros(self.B)
        self.gain = np.ones(bins)
        self.Se = np.full(bins, 1e2)
        self.Sy = np.zeros(bins)

    def reset(self):
        self.__init__(**self.options)

    def shift(self, samples):
        """The bulk delay moved by `samples` (positive: the echo now comes later)."""
        if abs(samples) >= self.B:
            self.reset()

    def process(self, ref, mic):
        B, N = self.B, self.N
        ref = ref.astype(np.float64)
        mic = mic.astype(np.float64)
        self.X = np.roll(self.X, 1, axis=0)
        self.X[0] = np.fft.rfft(np.concatenate((self.prev_ref, ref)))
        self.prev_ref = ref
        Y = np.einsum("pk,pk->k", self.W, self.X)
        y = np.fft.irfft(Y, N)[B:]
        e = mic - y
        E = np.fft.rfft(np.concatenate((np.zeros(B), e)))
        Yf = np.fft.rfft(np.concatenate((np.zeros(B), y)))

        # Leakage: how much of the echo estimate's power fluctuation shows up in the error.
        ee, yy = np.abs(E) ** 2, np.abs(Yf) ** 2
        self.See = 0.9 * self.See + 0.1 * ee
        self.Syy = 0.9 * self.Syy + 0.1 * yy
        de, dy = ee - self.See, yy - self.Syy
        alpha = 0.05 * min(1.0, float(np.sum(self.Syy)) / (float(np.sum(self.See)) + 1e-9))
        self.Pey = (1 - alpha) * self.Pey + alpha * float(np.sum(de * dy))
        self.Pyy = (1 - alpha) * self.Pyy + alpha * float(np.sum(dy * dy))
        if self.Pyy > 1e-6:
            self.leak = min(1.0, max(0.005, self.Pey / self.Pyy))

        # Step per bin: the residual echo's share of the error (near speech -> small step).
        # Until the filter has adapted, a fixed rate from the reference/error powers (as MDF).
        self.power = 0.8 * self.power + 0.2 * np.abs(self.X[0]) ** 2
        Sxx, See = float(np.sum(self.power)), float(np.sum(ee)) + 1.0
        if not self.adapted:
            rate = min(0.5 * Sxx, 0.5 * See) / See if Sxx > 1e3 * len(ee) else 0.0
            step = np.full(len(ee), rate)
            self.sum_adapt += rate
            self.adapted = self.sum_adapt > self.P and self.Pey > 0.1 * self.Pyy
        else:
            rer = min(0.5, (1e-4 * Sxx + 3 * self.leak * float(np.sum(yy))) / See)
            step = np.minimum(1.0, (0.7 * self.leak * yy + 0.3 * rer * (ee + 1.0)) / (ee + 1.0))
        # Proportionate NLMS in each bin: partitions share the step in proportion to their
        # weight (the direct path learns fastest), normalised by the reference power they
        # see with those shares, which keeps the whole update stable for any signal.
        norms = np.sqrt(np.sum(np.abs(self.W) ** 2, axis=1))
        prop = 0.5 * (norms.mean() + 1e-3) + norms
        prop = self.P * prop / prop.sum()
        span = np.einsum("p,pk->k", prop, np.abs(self.X) ** 2) + 1e4 * self.N
        self.W += (prop[:, None] * (self.mu * step / span)[None, :]) * np.conj(self.X) * E[None, :]
        w = np.fft.irfft(self.W, N, axis=1)
        w[:, B:] = 0
        self.W = np.fft.rfft(w, axis=1)

        if not self.suppress:
            return e
        frame_e = np.concatenate((self.e_prev, e)) * self.window
        frame_y = np.concatenate((self.y_prev, y)) * self.window
        self.e_prev, self.y_prev = e, y
        Es = np.fft.rfft(frame_e)
        Ys = np.fft.rfft(frame_y)
        pe, py = np.abs(Es) ** 2, np.abs(Ys) ** 2
        self.Se = 0.6 * self.Se + 0.4 * pe
        self.Sy = 0.6 * self.Sy + 0.4 * py
        echo = self.over * max(self.leak, 0.05) * self.Sy
        target = np.maximum(self.floor, 1 - echo / (self.Se + 1e-3))
        # Fast to suppress, slower to let go.
        self.gain = np.where(target < self.gain, target, 0.7 * self.gain + 0.3 * target)
        out = np.fft.irfft(Es * self.gain, N) * self.window
        result = self.ola + out[:B]
        self.ola = out[B:]
        return result


class SpeexBackend:
    """SpeexDSP's MDF echo canceller and its preprocessor's residual echo suppression, from the
    system library through ctypes (no headers or Python package needed). The suppression only
    acts with the preprocessor's noise suppression on, so `denoise` stays on by default.
    `suppress=False` keeps the linear canceller alone (the speech output, see EchoCanceller)."""

    name = "speex"
    own_delay = 0
    barge_in = False
    _SET_SAMPLING_RATE = 24
    _PRE_SET_DENOISE = 0
    _PRE_SET_ECHO_SUPPRESS = 20
    _PRE_SET_ECHO_SUPPRESS_ACTIVE = 22
    _PRE_SET_ECHO_STATE = 24

    def __init__(self, filter_ms=150, suppress_db=-40, suppress_active_db=-15, denoise=True, suppress=True):
        path = ctypes.util.find_library("speexdsp") or "libspeexdsp.so.1"
        self.lib = lib = ctypes.CDLL(path)
        lib.speex_echo_state_init.restype = ctypes.c_void_p
        lib.speex_echo_state_init.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.speex_echo_cancellation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.speex_echo_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.speex_echo_state_reset.argtypes = [ctypes.c_void_p]
        lib.speex_echo_state_destroy.argtypes = [ctypes.c_void_p]
        lib.speex_preprocess_state_init.restype = ctypes.c_void_p
        lib.speex_preprocess_state_init.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.speex_preprocess_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.speex_preprocess_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.speex_preprocess_state_destroy.argtypes = [ctypes.c_void_p]
        self.taps = int(filter_ms * RATE / 1000)
        self.echo = lib.speex_echo_state_init(BLOCK, self.taps)
        rate = ctypes.c_int(RATE)
        lib.speex_echo_ctl(self.echo, self._SET_SAMPLING_RATE, ctypes.byref(rate))
        self.pre = None
        if suppress:
            self.pre = lib.speex_preprocess_state_init(BLOCK, RATE)
            lib.speex_preprocess_ctl(self.pre, self._PRE_SET_ECHO_STATE, ctypes.c_void_p(self.echo))
            for request, value in (
                (self._PRE_SET_DENOISE, int(denoise)),
                (self._PRE_SET_ECHO_SUPPRESS, suppress_db),
                (self._PRE_SET_ECHO_SUPPRESS_ACTIVE, suppress_active_db),
            ):
                number = ctypes.c_int(value)
                lib.speex_preprocess_ctl(self.pre, request, ctypes.byref(number))

    def reset(self):
        self.lib.speex_echo_state_reset(self.echo)

    def shift(self, samples):
        if abs(samples) >= BLOCK:
            self.reset()

    def process(self, ref, mic):
        ref = np.ascontiguousarray(ref, dtype=np.int16)
        mic = np.ascontiguousarray(mic, dtype=np.int16)
        out = np.empty(BLOCK, dtype=np.int16)
        self.lib.speex_echo_cancellation(self.echo, mic.ctypes.data, ref.ctypes.data, out.ctypes.data)
        if self.pre is not None:
            self.lib.speex_preprocess_run(self.pre, out.ctypes.data)
        return out

    def __del__(self):
        try:
            if self.pre is not None:
                self.lib.speex_preprocess_state_destroy(self.pre)
            self.lib.speex_echo_state_destroy(self.echo)
        except Exception:
            pass


class WebRtcBackend:
    """WebRTC's audio processing module with AEC3 (echo canceller and its suppressor), noise
    suppression, gain control and high-pass off, through `livekit.rtc.AudioProcessingModule`."""

    name = "webrtc"
    barge_in = True
    own_delay = 4000  # AEC3 finds delays up to about 500 ms itself; it is left 250 ms of them

    def __init__(self, filter_ms=None):
        from livekit import rtc

        self.rtc = rtc
        self.apm = rtc.AudioProcessingModule(echo_cancellation=True)

    def reset(self):
        self.apm = self.rtc.AudioProcessingModule(echo_cancellation=True)

    def shift(self, samples):
        pass  # AEC3 finds small delay changes itself; the bulk delay only keeps it in range.

    def process(self, ref, mic):
        far = self.rtc.AudioFrame(np.ascontiguousarray(ref, dtype=np.int16).tobytes(), RATE, 1, BLOCK)
        near = self.rtc.AudioFrame(np.ascontiguousarray(mic, dtype=np.int16).tobytes(), RATE, 1, BLOCK)
        self.apm.process_reverse_stream(far)
        self.apm.set_stream_delay_ms(0)
        self.apm.process_stream(near)
        return np.frombuffer(bytes(near.data.cast("B")), dtype=np.int16).copy()


BACKENDS = {"webrtc": WebRtcBackend, "speex": SpeexBackend, "nlms": NlmsBackend}


def available_backends():
    """The backends that load here, best first."""
    names = []
    for name, cls in BACKENDS.items():
        try:
            cls()
        except (ImportError, OSError, AttributeError):
            continue
        names.append(name)
    return names


def make_backend(name="auto", **options):
    if name != "auto":
        return BACKENDS[name](**options)
    for cls in BACKENDS.values():
        try:
            return cls(**options)
        except (ImportError, OSError, AttributeError):
            continue
    raise RuntimeError("No echo cancellation backend loads")  # unreachable: nlms needs numpy only


# ---------------------------------------------------------------------------------------------
# The streaming canceller
# ---------------------------------------------------------------------------------------------


class EchoCanceller:
    """Streaming echo canceller. `reference()` takes what was sent to the speaker, `process()`
    the microphone; see the module docstring.

    - `backend`: "auto" (default), "webrtc", "speex" or "nlms".
    - `delay_ms`: the device's playback-to-microphone delay if known; the starting point of
      the estimate (and the only value when `estimate=False`).
    - `max_delay_ms`: the longest delay looked for (500 ms).
    - `filter_ms`: the echo tail the adaptive filter covers after the bulk delay (speex, nlms).
    - `margin_ms`: how far before the estimated delay the filter starts, for estimation error.
    - `settle_s`: how much reply the canceller must hear before `settled` is True.
    - `speech`: a second, linear-only canceller whose output is for the recognisers and the
      speaker model (`process_pair`). "auto" (default) adds one when the main backend is
      WebRTC's: AEC3's suppressor holds the near end back while the reply plays, and in
      simulated rooms the request's words came through clearly better from a linear filter
      once the reply had stopped at the barge-in (WER 36 % with SpeexDSP's, the same as
      with no echo at all, against 50 % from AEC3). None: no second canceller.
    """

    FIRST_WINDOW = RATE // 2  # the first delay check, 0.5 s into the first reply

    def __init__(
        self,
        backend="auto",
        *,
        delay_ms=None,
        estimate=True,
        max_delay_ms=500,
        filter_ms=150,
        margin_ms=10,
        history_s=8.0,
        min_confidence=8.0,
        sure_confidence=16.0,
        settle_s=2.5,
        speech="auto",
    ):
        self.backend = make_backend(backend, filter_ms=filter_ms)
        self.speech = None
        if speech == "auto" and self.backend.barge_in:
            try:
                self.speech = SpeexBackend(filter_ms=filter_ms, suppress=False)
            except OSError:
                self.speech = NlmsBackend(filter_ms=filter_ms, suppress=False)
        elif speech not in {None, "auto"}:
            self.speech = speech if not isinstance(speech, str) else make_backend(speech, filter_ms=filter_ms)
        self.estimate_delay = estimate
        self.max_delay = int(max_delay_ms * RATE / 1000)
        self.margin = int(margin_ms * RATE / 1000)
        self.delay = None if delay_ms is None else int(delay_ms * RATE / 1000)
        self.min_confidence = min_confidence
        self.sure_confidence = sure_confidence
        self.size = int(history_s * RATE)
        self.ref = np.zeros(self.size, dtype=np.int16)
        self.mic = np.zeros(self.size, dtype=np.int16)
        self.position = 0  # microphone samples processed
        self.ref_end = 0  # first position after the last reference sample
        self.ref_active_until = -1  # last position with reference energy
        self.estimator = DelayEstimator(max_delay=self.max_delay, window=24000)
        self.reply_start = 0
        # History kept for the estimator; reference may be written at most `ahead` in advance.
        self.keep_back = self.estimator.window + self.max_delay + BLOCK
        self.ahead = self.size - self.keep_back - BLOCK
        if self.ahead < RATE:
            raise ValueError("history_s too short for max_delay_ms")
        self.next_estimate = None
        self.candidate = None
        self.estimates = []  # (position, lag, confidence) of every accepted check, for logs
        self.bulk = self._bulk(self.backend)
        self.speech_bulk = None if self.speech is None else self._bulk(self.speech)
        self.settle = int(settle_s * RATE)
        self.learned = 0  # samples of reply heard with the delay known

    @property
    def backend_name(self):
        return self.backend.name

    @property
    def delay_ms(self):
        """The delay in use, in ms (None until known)."""
        return None if self.delay is None else self.delay * 1000 / RATE

    @property
    def speech_backend_name(self):
        return None if self.speech is None else self.speech.name

    def _bulk(self, backend):
        """How far back the reference is read: the delay less the margin, less what the
        backend finds by itself (AEC3 searches its own delay up to about 500 ms)."""
        return max(0, (self.delay or 0) - self.margin - backend.own_delay)

    def reference(self, pcm, at_sample=None):
        """What was sent to the speaker. `at_sample`: the microphone position when it was sent
        (the microphone samples captured by then). Without it the audio follows the
        previous reference, or starts at the current position if that is already past."""
        audio = _as_int16(pcm)
        start = max(self.ref_end, self.position) if at_sample is None else int(at_sample)
        end = start + len(audio)
        if end - self.position > self.ahead:
            raise ValueError("Reference too far ahead of the microphone")
        if start < self.position - self.keep_back:
            cut = self.position - self.keep_back - start
            audio, start = audio[cut:], start + cut  # the part that is too old no longer matters
        self.ref[(start + np.arange(len(audio))) % self.size] = audio
        if np.any(np.abs(audio) > 64):
            self.ref_active_until = max(self.ref_active_until, end)
            if self.next_estimate is None:
                self.reply_start = start
                self.next_estimate = start + self.FIRST_WINDOW
        self.ref_end = max(self.ref_end, end)

    def _read(self, buffer, start, count):
        return buffer[(start + np.arange(count)) % self.size]

    def process(self, mic_pcm):
        """The microphone audio with the echo removed, as many samples as given (a multiple of 160)."""
        return self.process_pair(mic_pcm)[0]

    def process_pair(self, mic_pcm):
        """(cleaned, speech): the main backend's output, for the VAD, barge-in and follow-up
        decisions, and the speech canceller's, for the recognisers and the speaker model.
        Without a speech canceller both are the same array."""
        mic = _as_int16(mic_pcm)
        if len(mic) % BLOCK:
            raise ValueError("process() takes multiples of 10 ms (160 samples)")
        out = np.empty(len(mic), dtype=np.int16)
        speech = out if self.speech is None else np.empty(len(mic), dtype=np.int16)
        for offset in range(0, len(mic), BLOCK):
            block = mic[offset : offset + BLOCK]
            pos = self.position
            self.mic[(pos + np.arange(BLOCK)) % self.size] = block
            # Clear history no longer needed, so a position never written reads as silence.
            self.ref[(pos - self.keep_back - BLOCK + np.arange(BLOCK)) % self.size] = 0
            ref = self._read(self.ref, pos - self.bulk, BLOCK)
            cleaned = self.backend.process(ref, block)
            out[offset : offset + BLOCK] = np.clip(np.round(cleaned), -32768, 32767)
            if self.speech is not None:
                linear = self.speech.process(self._read(self.ref, pos - self.speech_bulk, BLOCK), block)
                speech[offset : offset + BLOCK] = np.clip(np.round(linear), -32768, 32767)
            if self.delay is not None and np.mean(np.abs(ref.astype(np.int32))) > 64:
                self.learned += BLOCK
            self.position = pos + BLOCK
            self._maybe_estimate()
        return out, speech

    def _maybe_estimate(self):
        if not self.estimate_delay or self.next_estimate is None or self.position < self.next_estimate:
            return
        # The first check comes 0.5 s into a reply, and every 0.5 s until the delay is known;
        # then once a second while a reply plays, over the last 1.5 s.
        window = min(self.estimator.window, self.position - self.reply_start)
        start = self.position - window
        self.next_estimate = self.position + (RATE if self.delay is not None else self.FIRST_WINDOW)
        if window < self.FIRST_WINDOW:
            return
        if self.ref_active_until < start:
            self.next_estimate = None  # no reply in the window: wait for the next reference
            return
        ref = self._read(self.ref, start - self.max_delay, window + self.max_delay)
        if np.mean(np.abs(ref[self.max_delay :].astype(np.float64))) < 100:
            return  # mostly silence: not enough to time
        lag, confidence = self.estimator.estimate(ref, self._read(self.mic, start, window))
        if confidence < self.min_confidence:
            return
        self.estimates.append((self.position, lag, round(confidence, 1)))
        if self.delay is not None and abs(lag - self.delay) <= 16:  # within 1 ms: confirmed
            self.candidate = None
            return
        # A new delay is taken at once when the peak is clear, else when two checks in a row
        # agree within 1 ms (a chance peak does not repeat).
        if confidence >= self.sure_confidence or (
            self.candidate is not None and abs(lag - self.candidate) <= 16
        ):
            self._set_delay(lag)
            self.candidate = None
        else:
            self.candidate = lag

    def _set_delay(self, lag):
        self.delay = int(lag)
        if self.speech is not None:
            bulk = self._bulk(self.speech)
            if bulk != self.speech_bulk:
                self.speech.shift(bulk - self.speech_bulk)
                self.speech_bulk = bulk
        bulk = self._bulk(self.backend)
        if bulk != self.bulk:
            self.backend.shift(bulk - self.bulk)
            if abs(bulk - self.bulk) >= BLOCK and self.backend.own_delay == 0:
                self.learned = 0  # the adaptive filter starts again
            self.bulk = bulk

    @property
    def settled(self):
        """True once the canceller has heard `settle_s` of reply with the delay known. Before
        that, much of the first reply's echo still comes through (in simulated rooms, nearly
        all false barge-ins with WebRTC fell in the first 2 s of the first reply): a device
        should not take speech over the reply as a barge-in until then."""
        return self.learned >= self.settle

    @property
    def barge_in_ready(self):
        """Whether speech heard over the reply may be taken as a barge-in: the canceller has
        settled and its backend removes enough echo. Only WebRTC's does: in simulated rooms,
        speech-like echo left by SpeexDSP and the numpy filter still fired the VAD's barge-in
        evidence in most replies. With those, the cleaned audio is still better for the
        recogniser and for the follow-up window, but barge-in should stay off."""
        return self.backend.barge_in and self.settled

    def reset(self):
        """Forget the room (the device moved, the volume changed a lot): keeps the delay."""
        self.backend.reset()
        if self.speech is not None:
            self.speech.reset()
        self.learned = 0


def calibration_chirp(seconds=0.4, level_dbfs=-20.0):
    """A short logarithmic sweep (300 Hz to 6 kHz, faded in and out) a device may play once
    at start, passing it to `reference()` like any reply, so the delay is known before the
    first reply."""
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    f0, f1 = 300.0, 6000.0
    k = math.log(f1 / f0)
    phase = 2 * math.pi * f0 * seconds / k * (np.exp(t / seconds * k) - 1)
    fade = np.minimum(1.0, np.minimum(t, seconds - t) / 0.02)
    amplitude = 32767 * 10 ** (level_dbfs / 20)
    return np.round(amplitude * fade * np.sin(phase)).astype(np.int16)
