"""Audio in and out for the computer device: microphones, speakers, a resampler and the
playback buffer.

Inside the device everything is 16 kHz mono int16, in 20 ms frames of 320 samples. The
hardware runs at its own rate (44.1 or 48 kHz on most computers): the microphone is opened
at its default rate and resampled down, and the speaker is fed through a resampler up to
its rate. Opening the hardware at its own rate works the same on every system.

- `SoundDeviceMicrophone`, `SoundDeviceSpeaker`: the computer's audio through the optional
  `sounddevice` package (pip install sounddevice; it brings PortAudio with it on macOS and
  Windows, on Linux it needs the system's libportaudio2).
- `WavMicrophone`, `NullSpeaker`: a WAV file (or samples) for a microphone and a speaker
  that plays into a list, both paced at real time or faster: for tests and replays.
- `PlaybackBuffer`: the reply audio between the network (or the session) and the speaker:
  a small jitter buffer that starts playing once it holds `prebuffer_s`, drops audio to
  catch up when it holds more than `max_s`, reports each piece of speech drained once its
  last sample has been played, and gives every played sample to the echo canceller.
"""

from __future__ import annotations

from collections import deque
import math
import threading
import time
import wave

import numpy as np

RATE = 16000
FRAME = 320  # 20 ms at 16 kHz


class AudioUnavailable(RuntimeError):
    """The computer's audio cannot be used (sounddevice or PortAudio missing, no device)."""


def sounddevice():
    """The sounddevice module, or AudioUnavailable with what to install."""
    try:
        import sounddevice as sd
    except ImportError:
        raise AudioUnavailable("audio needs the sounddevice package: pip install sounddevice") from None
    except OSError as error:  # PortAudio itself is missing (Linux without libportaudio2)
        raise AudioUnavailable(
            f"sounddevice could not load PortAudio ({error}); on Linux: apt install libportaudio2"
        ) from None
    return sd


def list_devices():
    """The audio devices sounddevice sees, as text (input and output channel counts)."""
    sd = sounddevice()
    lines = []
    default_in, default_out = sd.default.device
    for index, info in enumerate(sd.query_devices()):
        marks = ("<" if index == default_in else " ") + (">" if index == default_out else " ")
        lines.append(
            f"{marks} {index:>2} {info['name']}  (in {info['max_input_channels']}, "
            f"out {info['max_output_channels']}, {int(info['default_samplerate'])} Hz)"
        )
    lines.append("< default input, > default output")
    return "\n".join(lines)


def as_device(value):
    """A device given on a command line: an index ("3") or part of its name ("MacBook")."""
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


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
        drop = int(math.floor(following))
        self.pending = buffer[drop:]
        self.position = following - drop
        return np.clip(np.round(out), -32768, 32767).astype(np.int16)


class PlaybackBuffer:
    """Reply audio waiting for the speaker (16 kHz int16), by piece of speech.

    `push(play_id, frame)` as frames arrive, `end(play_id)` after the last one, `stop()` to
    drop everything (a new trigger, a barge-in). The speaker calls `pull(count)` from its
    audio thread: it always gets `count` samples, silence where there is nothing to play.
    `drained(play_id)` is called once the last sample of an ended piece has been pulled and
    `latency_s` more has passed (the output buffer); it must be quick (put it on a queue)."""

    def __init__(self, drained=None, prebuffer_s=0.06, max_s=0.5, resync_s=0.12, latency_s=0.0):
        self.drained = drained or (lambda play_id: None)
        self.prebuffer = int(prebuffer_s * RATE)
        self.max = int(max_s * RATE)
        self.resync = int(resync_s * RATE)
        self.latency_s = latency_s
        self.lock = threading.Lock()
        self.chunks = deque()  # [play_id, samples]
        self.buffered = 0
        self.ended = set()
        self.cut = set()  # pieces dropped by stop(): frames still arriving for them are ignored
        self.known = set()
        self.primed = False
        self.due = []  # (monotonic time, play_id): drained once the output buffer has played it
        self.dropped = 0  # samples dropped to catch up (the sender ran ahead of the speaker)
        self.underruns = 0
        self.playing_id = None

    def push(self, play_id, frame):
        frame = np.asarray(frame, dtype=np.int16).reshape(-1)
        with self.lock:
            if play_id in self.cut or play_id in self.ended or not len(frame):
                return
            self.known.add(play_id)
            self.chunks.append([play_id, frame.copy()])
            self.buffered += len(frame)
            if self.buffered > self.max:
                # Fallen behind (a burst after a network stall, or a speaker clock slower than
                # the sender's): drop the oldest audio so the reply stays prompt.
                self._drop(self.buffered - self.resync)

    def _drop(self, count):
        while count > 0 and self.chunks:
            chunk = self.chunks[0]
            take = min(count, len(chunk[1]))
            chunk[1] = chunk[1][take:]
            self.buffered -= take
            self.dropped += take
            count -= take
            if not len(chunk[1]):
                self.chunks.popleft()

    def end(self, play_id):
        with self.lock:
            if play_id in self.ended:
                return
            self.ended.add(play_id)
            if not any(chunk[0] == play_id for chunk in self.chunks):
                self.due.append((time.monotonic() + self.latency_s, play_id))
        self.fire()

    def stop(self):
        """Drop everything buffered; pieces already ended are reported drained at once."""
        with self.lock:
            ids = {chunk[0] for chunk in self.chunks}
            self.cut |= self.known - self.ended
            self.chunks.clear()
            self.buffered = 0
            self.primed = False
            self.playing_id = None
            now = time.monotonic()
            self.due = [(now, play_id) for _, play_id in self.due]
            self.due += [(now, play_id) for play_id in ids if play_id in self.ended]
        self.fire()

    @property
    def active(self):
        """Whether anything is buffered or still to be reported drained."""
        with self.lock:
            return bool(self.chunks or self.due)

    def pull(self, count):
        out = np.zeros(count, dtype=np.int16)
        with self.lock:
            if not self.primed:
                ready = self.buffered >= self.prebuffer or (
                    self.chunks and all(chunk[0] in self.ended for chunk in self.chunks)
                )
                if ready:
                    self.primed = True
            filled = 0
            while self.primed and filled < count and self.chunks:
                play_id, samples = self.chunks[0]
                take = min(count - filled, len(samples))
                out[filled : filled + take] = samples[:take]
                self.playing_id = play_id
                filled += take
                self.buffered -= take
                if take == len(samples):
                    self.chunks.popleft()
                    if play_id in self.ended and not any(c[0] == play_id for c in self.chunks):
                        self.due.append((time.monotonic() + self.latency_s, play_id))
                else:
                    self.chunks[0][1] = samples[take:]
            if self.primed and not self.chunks:
                if filled < count and not self.ended >= self.known:
                    self.underruns += 1
                self.primed = False
                self.playing_id = None
        self.fire()
        return out

    def fire(self):
        now = time.monotonic()
        with self.lock:
            ready = [play_id for at, play_id in self.due if at <= now]
            self.due = [(at, play_id) for at, play_id in self.due if at > now]
        for play_id in ready:
            self.drained(play_id)


class _Paced(threading.Thread):
    """A thread that runs `step()` every `period` seconds of audio, at `speed` times real time
    (0: as fast as possible)."""

    def __init__(self, period, speed, name):
        super().__init__(name=name, daemon=True)
        self.period, self.speed = period, speed
        self.stopped = threading.Event()

    def run(self):
        began = time.monotonic()
        steps = 0
        while not self.stopped.is_set():
            if not self.step():
                return
            steps += 1
            if self.speed:
                delay = began + steps * self.period / self.speed - time.monotonic()
                if delay > 0:
                    self.stopped.wait(delay)

    def stop(self):
        self.stopped.set()


def read_wav(path):
    """(samples, rate) of a mono 16-bit WAV file."""
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError(f"a microphone file must be mono 16-bit PCM: {path}")
        rate = source.getframerate()
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.int16), rate


class WavMicrophone:
    """A file (or int16 samples) for a microphone: 20 ms pieces at real time (`speed` 1) or
    faster, then silence (`then="silence"`) or the end of the stream (`then="stop"`)."""

    def __init__(self, audio, rate=RATE, speed=1.0, then="silence"):
        if isinstance(audio, np.ndarray):
            self.audio, self.rate = np.asarray(audio, dtype=np.int16).reshape(-1), int(rate)
        else:
            self.audio, self.rate = read_wav(audio)
        self.speed, self.then = speed, then
        self.position = 0
        self.thread = None
        self.finished = threading.Event()  # the file has been played

    def start(self, callback):
        piece = self.rate // 50

        def step():
            chunk = self.audio[self.position : self.position + piece]
            if len(chunk) < piece:
                self.finished.set()
                if self.then == "stop":
                    return False
                chunk = np.concatenate([chunk, np.zeros(piece - len(chunk), dtype=np.int16)])
            self.position += piece
            callback(chunk)
            return True

        self.thread = _Paced(0.02, self.speed, "wav-microphone")
        self.thread.step = step
        self.thread.start()

    def stop(self):
        if self.thread is not None:
            self.thread.stop()
            self.thread.join(timeout=2)


class NullSpeaker:
    """A speaker that plays into `frames` (16 kHz int16, 20 ms each), paced like a real one."""

    rate = RATE
    latency_s = 0.0

    def __init__(self, speed=1.0, keep=True):
        self.speed, self.keep = speed, keep
        self.frames = []
        self.thread = None

    def start(self, pull):
        """`pull(count)` gives the next `count` samples at 16 kHz."""

        def step():
            frame = pull(FRAME)
            if self.keep:
                self.frames.append(frame)
            return True

        self.thread = _Paced(0.02, self.speed, "null-speaker")
        self.thread.step = step
        self.thread.start()

    @property
    def heard(self):
        """Everything played that was not silence."""
        return [frame for frame in self.frames if np.any(frame)]

    def stop(self):
        if self.thread is not None:
            self.thread.stop()
            self.thread.join(timeout=2)


class SoundDeviceMicrophone:
    """The computer's microphone at its own rate, in 20 ms pieces (one channel)."""

    def __init__(self, device=None):
        sd = sounddevice()
        self.sd = sd
        self.device = as_device(device)
        info = sd.query_devices(self.device, "input")
        self.name = info["name"]
        self.rate = int(info["default_samplerate"])
        self.stream = None
        self.overflows = 0

    def start(self, callback):
        def audio(data, frames, at, status):
            if status and status.input_overflow:
                self.overflows += 1
            callback(data[:, 0].copy())

        self.stream = self.sd.InputStream(
            samplerate=self.rate,
            channels=1,
            dtype="int16",
            blocksize=self.rate // 50,
            device=self.device,
            latency="low",
            callback=audio,
        )
        self.stream.start()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()


class SoundDeviceSpeaker:
    """The computer's speaker at its own rate, fed from 16 kHz audio through a resampler. The
    same sound goes to every channel (up to two), so a stereo output plays it on both sides."""

    def __init__(self, device=None):
        sd = sounddevice()
        self.sd = sd
        self.device = as_device(device)
        info = sd.query_devices(self.device, "output")
        self.name = info["name"]
        self.rate = int(info["default_samplerate"])
        self.channels = max(1, min(2, int(info["max_output_channels"])))
        self.stream = None
        self.latency_s = 0.0
        self.underflows = 0

    def start(self, pull):
        resampler = Resampler(RATE, self.rate)
        waiting = np.zeros(0, dtype=np.int16)

        def audio(out, frames, at, status):
            nonlocal waiting
            if status and status.output_underflow:
                self.underflows += 1
            parts = [waiting]
            have = len(waiting)
            while have < frames:
                more = resampler.process(pull(160))
                parts.append(more)
                have += len(more)
            joined = np.concatenate(parts)
            out[:] = joined[:frames].reshape(-1, 1)
            waiting = joined[frames:]

        self.stream = self.sd.OutputStream(
            samplerate=self.rate,
            channels=self.channels,
            dtype="int16",
            blocksize=self.rate // 100,
            device=self.device,
            latency="low",
            callback=audio,
        )
        self.latency_s = float(self.stream.latency or 0.0)
        self.stream.start()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
