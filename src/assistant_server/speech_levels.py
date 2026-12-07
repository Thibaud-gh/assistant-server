"""Speech-only fixed gain, with per-reply settings and peaks rounded off under a ceiling."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import numpy as np


@dataclass(frozen=True)
class Level:
    gain_db: float = 0.0
    peak_dbfs: float = -1.0

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict) or set(data) != {"gain_db", "peak_dbfs"}:
            raise ValueError("Expected gain_db and peak_dbfs")
        for key, low, high in [("gain_db", -12, 12), ("peak_dbfs", -12, 0)]:
            value = data[key]
            if type(value) not in {int, float} or not math.isfinite(value) or not low <= value <= high:
                raise ValueError("Invalid " + key)
        return cls(float(data["gain_db"]), float(data["peak_dbfs"]))


class SpeechLevels:
    """Reload between spoken segments; malformed settings retain the last good level."""

    def __init__(self, path, log=lambda *a, **kw: None):
        self.path = Path(path)
        self.log = log
        self.current = Level()
        self.lock = threading.Lock()

    def snapshot(self):
        with self.lock:
            try:
                with self.path.open("rb") as file:
                    raw = file.read(4097)
                if len(raw) > 4096:
                    raise ValueError("Oversized speech settings")
                value = Level.parse(json.loads(raw))
                if value != self.current:
                    self.current = value
                    self.log("tts.balance.config", gain_db=value.gain_db, peak_dbfs=value.peak_dbfs)
            except FileNotFoundError:
                # Removing the optional file explicitly restores baseline gain.
                self.current = Level()
            except (OSError, ValueError, TypeError):
                self.log("tts.balance.config_error", reason="keeping_last_valid_level")
            return self.current


class SpeechGain:
    def __init__(self, level):
        self.level = level
        self.gain = 10 ** (level.gain_db / 20)
        self.ceiling = min(32767, int(32768 * 10 ** (level.peak_dbfs / 20)))
        # Soft knee: linear up to KNEE_DB under the ceiling, then rounded off towards it, so
        # a louder voice does not crackle on its peaks (a voice too quiet beside music
        # was raised by +12 dB, and most replies' peaks then went past the ceiling, which
        # was a hard clip).
        # With no boost the voice passes untouched up to the ceiling, as before (review).
        self.knee = self.ceiling * 10 ** (-self.KNEE_DB / 20) if self.gain > 1 else float(self.ceiling)
        self.samples = 0
        self.limited = 0
        self.input_peak = 0
        self.output_peak = 0
        self.input_square = 0.0
        self.output_square = 0.0

    KNEE_DB = 6.0

    def apply(self, pcm):
        source = np.asarray(pcm, dtype=np.int16).astype(np.float64)
        scaled = source * self.gain
        size = np.abs(scaled)
        over = size > self.knee
        self.limited += int(np.count_nonzero(over))
        room = self.ceiling - self.knee
        if room > 0:
            size = np.where(over, self.knee + room * np.tanh((size - self.knee) / room), size)
        result = np.clip(np.rint(np.sign(scaled) * size), -self.ceiling, self.ceiling).astype(np.int16)
        self.samples += source.size
        if source.size:
            self.input_peak = max(self.input_peak, float(np.max(np.abs(source))))
            self.output_peak = max(self.output_peak, int(np.max(np.abs(result.astype(np.int32)))))
            self.input_square += float(np.sum(source**2))
            self.output_square += float(np.sum(result.astype(np.float64) ** 2))
        return result

    def stats(self):
        db = lambda value: round(20 * math.log10(max(value, 1e-8) / 32768), 2)
        return {
            "gain_db": self.level.gain_db,
            "ceiling_dbfs": self.level.peak_dbfs,
            "samples": self.samples,
            "limited_samples": self.limited,
            "input_peak_dbfs": db(self.input_peak),
            "output_peak_dbfs": db(self.output_peak),
            "input_rms_dbfs": db(math.sqrt(self.input_square / max(1, self.samples))),
            "output_rms_dbfs": db(math.sqrt(self.output_square / max(1, self.samples))),
        }
