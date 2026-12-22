"""A recording's voiced audio is cut where the detector scored it.

The trace's `samples` is the audio fed when a detector row was logged, up to 256 samples
past the chunk it scored, so chunks cut there repeated or dropped audio at every step;
live, the speaker model gets contiguous chunks ending at the detector's own position.
"""

import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from assistant_server import voice_profile

RATE = 16000
LAGS = (0, 128, 256, 64, 192)  # how far past its chunk a row is logged, as recorded


def recording(folder, pcm, rows):
    folder = Path(folder)
    with wave.open(str(folder / "audio.wav"), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(RATE)
        target.writeframes(pcm.astype("<i2").tobytes())
    (folder / "turn-decisions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (folder / "session.json").write_text(json.dumps({"recorded_samples": len(pcm)}))


def run(chunks, start, origin=None):
    """Detector rows of a detector run that starts at recording sample `start`, noting
    `origin` (default: `start`, as it should) as its origin."""
    return [
        {
            "kind": "cpu_vad",
            "model_samples": 512 * (i + 1),
            "samples": start + 512 * (i + 1) + LAGS[i % len(LAGS)],
            "probability": 0.9,
            "endpoint_origin_samples": start if origin is None else origin,
        }
        for i in range(chunks)
    ]


class VoicedChunkTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        # Every sample holds its own index (mod 30000), so a repeat or a gap shows.
        self.pcm = (np.arange(30 * 512) % 30000).astype(np.int16)

    def voiced(self, rows):
        recording(self.folder.name, self.pcm, rows)
        speech = voice_profile.turn_speech(self.folder.name)
        return np.concatenate([speech.audio[start:stop] for start, stop, _ in speech.chunks])

    def test_chunks_are_contiguous_at_the_detector_position(self):
        np.testing.assert_array_equal(self.voiced(run(10, 0)), self.pcm[: 10 * 512])

    def test_a_detector_restarted_inside_the_recording(self):
        # The second run starts 100 samples after the first ends (not on a chunk boundary).
        start = 6 * 512 + 100
        voiced = self.voiced(run(6, 0) + run(6, start))
        np.testing.assert_array_equal(
            voiced, np.concatenate([self.pcm[: 6 * 512], self.pcm[start : start + 6 * 512]])
        )

    def test_an_origin_left_from_an_earlier_start(self):
        start = 6 * 512 + 100
        voiced = self.voiced(run(6, 0) + run(6, start, origin=0))
        np.testing.assert_array_equal(
            voiced, np.concatenate([self.pcm[: 6 * 512], self.pcm[start : start + 6 * 512]])
        )

    def test_a_recording_that_starts_after_the_count_did(self):
        # The noted origin is on the endpoint's clock, the recording began later.
        rows = run(10, 0, origin=219520)
        np.testing.assert_array_equal(self.voiced(rows), self.pcm[: 10 * 512])

    def test_an_old_trace_without_the_detector_position_keeps_the_feed_count(self):
        rows = [{key: value for key, value in row.items() if key != "model_samples"} for row in run(4, 0)]
        expected = np.concatenate([self.pcm[row["samples"] - 512 : row["samples"]] for row in rows])
        np.testing.assert_array_equal(self.voiced(rows), expected)


if __name__ == "__main__":
    unittest.main()
