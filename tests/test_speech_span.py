"""The speaker model is given whole speech: the pauses between the chosen chunks are kept.

Which chunks count as speech, and how many, is chosen on voiced samples as before; the audio
scored runs from the first chosen chunk's start to the last one's end
(voice_profile.speech_span). A request and its continuation after an accepted pause are
each kept whole and joined, without the pause between them.
"""

import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from assistant_server import enrol
from assistant_server import voice_profile as vp
from assistant_server.endpoint import SpeechEndpoint
from assistant_server.endpoint.device import ScoreStream
from placed_speech import heard as handed_on, place

RATE = 16000
ANN = {"id": "a", "name": "Ann", "vector": np.array([1.0, 0.0], dtype=np.float32)}
BEA = {"id": "b", "name": "Bea", "vector": np.array([0.0, 1.0], dtype=np.float32)}


def pieces(seconds, level=1000):
    return [np.full(512, level, dtype=np.int16) for _ in range(int(seconds * RATE / 512))]


class Vad:
    def feed(self, pcm):
        return []


class Models:
    """Positive audio is Ann's voice, negative Bea's; every input is kept."""

    def __init__(self):
        self.inputs = []

    def vad_stream(self):
        return Vad()

    def end(self, pcm):
        return 0.9, 1.0

    def speaker(self, pcm):
        self.inputs.append(np.asarray(pcm).copy())
        return (ANN if float(np.mean(pcm)) > 0 else BEA)["vector"].copy(), 1.0


class SpanTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.arange(10000, dtype=np.int16)

    def test_the_pauses_between_chunks_are_kept_and_nothing_around_them(self):
        chunks = [(100, 400, 0), (500, 800, 0), (900, 950, 0)]
        np.testing.assert_array_equal(vp.speech_span(self.audio, chunks), self.audio[100:950])

    def test_the_cut_before_joined_the_chunks(self):
        chunks = [(100, 200, 0), (500, 600, 0)]
        np.testing.assert_array_equal(
            vp.speech_span(self.audio, chunks, joined=True),
            np.concatenate([self.audio[100:200], self.audio[500:600]]),
        )

    def test_stretches_are_each_whole_and_joined_without_the_audio_between(self):
        chunks = [(100, 200, 0), (300, 400, 0), (5000, 5100, 1), (5200, 5300, 1)]
        np.testing.assert_array_equal(
            vp.speech_span(self.audio, chunks),
            np.concatenate([self.audio[100:400], self.audio[5000:5300]]),
        )

    def test_a_gap_longer_than_the_limit_is_not_kept(self):
        chunks = [(0, 100, 0), (150, 250, 0), (2000, 2050, 0)]
        np.testing.assert_array_equal(
            vp.speech_span(self.audio, chunks, longest_gap=1000),
            np.concatenate([self.audio[0:250], self.audio[2000:2050]]),
        )
        np.testing.assert_array_equal(
            vp.speech_span(self.audio, chunks, longest_gap=1000, gap_parts="most"), self.audio[0:250]
        )
        # Under the limit a gap is kept (here within twice the speech).
        np.testing.assert_array_equal(
            vp.speech_span(self.audio, [(0, 1000, 0), (1500, 2500, 0)]), self.audio[0:2500]
        )

    def test_a_silence_over_a_second_is_left_out_and_the_parts_joined(self):
        audio = np.arange(50000, dtype=np.int16)
        chunks = [(0, 512, 0), (800, 1312, 0), (20000, 20512, 0), (38000, 38512, 0)]
        np.testing.assert_array_equal(
            vp.speech_span(audio, chunks),
            np.concatenate([audio[0:1312], audio[20000:20512], audio[38000:38512]]),
        )
        np.testing.assert_array_equal(vp.speech_span(audio, chunks[:2]), audio[0:1312])

    def test_scattered_speech_is_given_at_most_twice_its_length(self):
        audio = np.arange(520000).astype(np.int16)
        # One voiced chunk in sixteen: 2 s of speech over 32 s, every pause under a second.
        chunks = [(16 * 512 * k, 16 * 512 * k + 512, 0) for k in range(63)]
        span = vp.speech_span(audio, chunks)
        self.assertLessEqual(len(span), 2 * 63 * 512)
        self.assertGreaterEqual(len(span), 63 * 512)

    def test_speech_with_short_pauses_is_given_whole(self):
        chunks = [(0, 512, 0), (700, 1212, 0), (1500, 2012, 0), (2300, 2812, 0)]
        np.testing.assert_array_equal(vp.speech_span(self.audio, chunks), self.audio[0:2812])

    def test_the_longest_pause_is_left_out_first_and_the_earliest_of_equal_ones(self):
        chunks = [(0, 100, 0), (300, 400, 0), (1000, 1100, 0), (1200, 1300, 0)]
        # Voiced 400, pauses 200, 600, 100: span 1300; leaving out the 600 gives 700.
        np.testing.assert_array_equal(
            vp.speech_span(self.audio, chunks), np.concatenate([self.audio[0:400], self.audio[1000:1300]])
        )
        equal = [(0, 100, 0), (400, 500, 0), (800, 900, 0)]
        # Voiced 300, two pauses of 300: span 900; the first is left out, span 600.
        np.testing.assert_array_equal(
            vp.speech_span(self.audio, equal), np.concatenate([self.audio[0:100], self.audio[400:900]])
        )

    def test_speech_is_chosen_on_voiced_samples_as_the_joined_cut_was(self):
        speech = vp.Speech(self.audio, [(0, 512, 0), (1024, 1536, 0), (2048, 2560, 0)])
        self.assertEqual(len(speech), 3 * 512)
        joined = speech.span(joined=True)
        for key in (slice(None, 700), slice(-700, None), slice(300, 1200), slice(0, 0)):
            chosen = speech[key]
            np.testing.assert_array_equal(chosen.span(joined=True), joined[key])
            self.assertEqual(len(chosen), len(joined[key]))
        # The first 700 voiced samples end 188 samples into the second chunk.
        np.testing.assert_array_equal(speech[:700].span(), self.audio[0:1212])
        # The last 700 start 188 samples before the end of the second chunk.
        np.testing.assert_array_equal(speech[-700:].span(), self.audio[1348:2560])

    def test_a_contiguous_recording_keeps_the_gap_between_two_recordings(self):
        clip = np.arange(1000, dtype=np.int16)
        turn = np.arange(1000, 3000, dtype=np.int16)
        word = vp.Speech(clip, [(400, 900, 0)])
        request = vp.Speech(turn, [(300, 800, 0), (1500, 1600, 1)])
        together = word.then(request, contiguous=True)
        self.assertEqual(len(together), 500 + 600)
        np.testing.assert_array_equal(
            together.span(), np.concatenate([clip[400:], turn[:800], turn[1500:1600]])
        )
        apart = word.then(request)
        np.testing.assert_array_equal(
            apart.span(), np.concatenate([clip[400:900], turn[300:800], turn[1500:1600]])
        )


def recording(folder, pcm, rows, extra=()):
    folder = Path(folder)
    with wave.open(str(folder / "audio.wav"), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(RATE)
        target.writeframes(pcm.astype("<i2").tobytes())
    (folder / "turn-decisions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [*rows, *extra]))
    (folder / "session.json").write_text(json.dumps({"recorded_samples": len(pcm)}))


class RecordingTests(unittest.TestCase):
    def test_a_recorded_turn_keeps_its_pauses(self):
        pcm = np.zeros(20 * 512, dtype=np.int16)
        speech = [1, 2, 3, 7, 8]  # chunks the detector called speech
        rows = [
            {"kind": "cpu_vad", "model_samples": 512 * (i + 1), "samples": 512 * (i + 1), "probability": p}
            for i, p in enumerate(0.9 if i in speech else 0.1 for i in range(20))
        ]
        pcm[:] = np.arange(len(pcm)) % 30000
        with tempfile.TemporaryDirectory() as folder:
            recording(folder, pcm, rows, [{"kind": "end", "endpoint_samples": 9 * 512}])
            turn = vp.turn_speech(folder)
            self.assertEqual(len(turn), 5 * 512)
            np.testing.assert_array_equal(vp.voiced_before_endpoint(folder), pcm[512 : 9 * 512])
            np.testing.assert_array_equal(
                vp.voiced_before_endpoint(folder, joined=True),
                np.concatenate([pcm[512 : 4 * 512], pcm[7 * 512 : 9 * 512]]),
            )

    def test_a_turn_with_no_end_row_ends_where_the_first_proposal_was_noted(self):
        pcm = (np.arange(20 * 512) % 30000).astype(np.int16)
        rows = [
            {
                "kind": "cpu_vad",
                "model_samples": 512 * (i + 1),
                "samples": 512 * (i + 1) + 64,
                "probability": 0.9,
            }
            for i in range(20)
        ]
        # Noted when 7 chunks and 100 samples had been fed: the 7th chunk was the last fed.
        marked = rows[:7] + [{"kind": "speaker_named", "samples": 7 * 512 + 100}] + rows[7:]
        with tempfile.TemporaryDirectory() as folder:
            recording(folder, pcm, marked)
            np.testing.assert_array_equal(vp.voiced_before_endpoint(folder), pcm[: 7 * 512])
            # With none of those rows it is read to the end of the recording, as before.
            recording(folder, pcm, rows)
            np.testing.assert_array_equal(vp.voiced_before_endpoint(folder), pcm)
            # Its whole request is still all of it.
            recording(folder, pcm, marked)
            np.testing.assert_array_equal(vp.voiced_before_endpoint(folder, whole=True), pcm)


class EndpointTests(unittest.TestCase):
    def endpoint(self, **options):
        models, rows = Models(), []
        endpoint = SpeechEndpoint(
            models, lambda kind, data: None, trace=rows.append, detector=ScoreStream(), **options
        )
        self.addCleanup(endpoint.close)
        return endpoint, models, rows

    def test_a_name_is_made_from_the_speech_with_its_pauses(self):
        endpoint, models, rows = self.endpoint(people=[ANN, BEA])
        placed = place(endpoint, pieces(0.4)) + place(endpoint, pieces(0.4), gap=4000)
        endpoint.request_voice += placed
        endpoint.own_voice += placed
        endpoint._name_speaker()
        named = [row for row in rows if row["kind"] == "speaker_named"][-1]
        voiced = len(placed) * 512
        self.assertEqual(named["voice_samples"], voiced)
        self.assertEqual(named["span_samples"], voiced + 4000)
        self.assertEqual(len(models.inputs[-1]), voiced + 4000)

    def test_the_wake_word_and_the_request_are_one_stretch(self):
        endpoint, models, rows = self.endpoint(people=[ANN, BEA])
        clip = np.concatenate([np.zeros(3200, np.int16), np.full(8000, 1000, np.int16)])
        endpoint._wake(clip, 3200)
        # The request starts 0.2 s into the capture.
        placed = place(endpoint, pieces(0.3), gap=3200)
        endpoint.request_voice += placed
        endpoint.own_voice += placed
        endpoint._name_speaker()
        named = [row for row in rows if row["kind"] == "speaker_named"][-1]
        self.assertEqual(named["voice_samples"], 8000 + 9 * 512)
        self.assertEqual(named["span_samples"], 8000 + 3200 + 9 * 512)
        np.testing.assert_array_equal(models.inputs[-1][:8000], clip[3200:])
        self.assertTrue(np.all(models.inputs[-1][8000:11200] == 0), "the gap before the request")

    def test_a_reference_keeps_its_pauses(self):
        endpoint, models, rows = self.endpoint()
        endpoint.initial_voice = place(endpoint, pieces(0.3)) + place(endpoint, pieces(0.3), gap=1000)
        endpoint._endpoint(endpoint.count, "desktop")
        made = [row for row in rows if row["kind"] == "speaker_reference"][-1]
        self.assertEqual(made["voice_samples"], 18 * 512)
        self.assertEqual(made["span_samples"], 18 * 512 + 1000)
        self.assertEqual(endpoint.reference_samples, 18 * 512, "adjusted on voiced samples")

    def test_the_voice_check_scores_the_candidate_with_its_pauses(self):
        endpoint, models, rows = self.endpoint(people=[ANN], reference=ANN["vector"], reference_samples=RATE)
        endpoint.candidate_voice = place(endpoint, pieces(0.3)) + place(endpoint, pieces(0.3), gap=1000)
        best, in_turn, profile, _ = endpoint._similarity(endpoint._chosen(endpoint.candidate_voice))
        self.assertEqual(len(models.inputs[-1]), 18 * 512 + 1000)
        self.assertEqual(endpoint.voice_samples_scored, 18 * 512)
        self.assertEqual(endpoint.voice_span_scored, 18 * 512 + 1000)
        self.assertAlmostEqual(profile, vp.adjusted(1.0, 18 * 512), places=5)

    def test_a_continuation_after_an_accepted_pause_is_joined_without_the_pause(self):
        endpoint, models, rows = self.endpoint(people=[ANN, BEA])
        first = place(endpoint, pieces(1.0))
        endpoint.own_voice = endpoint.request_voice = first
        endpoint.stretch += 1
        later = place(endpoint, pieces(1.0), gap=3 * RATE)
        endpoint.own_voice = endpoint.own_voice + later
        endpoint.request_voice = endpoint.request_voice + later
        span = endpoint._own().span()
        self.assertEqual(len(span), 2 * 31 * 512)
        np.testing.assert_array_equal(endpoint.heard().span(), span)
        self.assertEqual(len(endpoint.heard()), 2 * 31 * 512)

    def test_speech_handed_on_is_heard_by_the_next_capture(self):
        endpoint, models, rows = self.endpoint()
        placed = place(endpoint, pieces(0.5)) + place(endpoint, pieces(0.5), gap=2000)
        endpoint.own_voice = endpoint.request_voice = placed
        given = endpoint.heard()
        nxt, models, rows = self.endpoint(heard=given)
        self.assertTrue(nxt.inherited)
        self.assertAlmostEqual(nxt.likeness(ANN["vector"]), 1.0)
        self.assertEqual(len(models.inputs[-1]), len(placed) * 512 + 2000)
        self.assertEqual(len(handed_on(pieces(1.0))), 31 * 512)


class EnrolTests(unittest.TestCase):
    def test_a_clip_is_embedded_with_its_pauses(self):
        inputs = []
        clip = vp.Speech(np.ones(4 * RATE, np.int16), [(0, RATE // 2, 0), (RATE, 2 * RATE, 0)])
        enrol.vectors([clip], lambda pcm: inputs.append(len(pcm)) or np.ones(2))
        self.assertEqual(inputs, [2 * RATE])
        # PCM given as it is counts as all speech.
        enrol.vectors([np.ones(RATE, np.int16)], lambda pcm: inputs.append(len(pcm)) or np.ones(2))
        self.assertEqual(inputs[-1], RATE)


if __name__ == "__main__":
    unittest.main()
