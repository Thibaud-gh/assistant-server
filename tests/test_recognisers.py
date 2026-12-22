"""ASR turn ownership, bounded audio and silent transport, without model weights."""

import threading
import time
import unittest

import numpy as np
from assistant_server import testing
from assistant_server.asr import CaptureTurn, Recogniser
from assistant_server.asr.recognisers import AudioTurn, Recognisers, MAX_SAMPLES, MODELS
from assistant_server.devices import ScriptedRecogniser
from assistant_server.gpu_handoff import HandoffCancelled

OLD = "00112233-4455-4677-8899-aabbccddeeff"
NEW = "11223344-5566-4788-99aa-bbccddeeff00"


class Model:
    def __init__(self, name, fail=False):
        self.name = name
        self.fail = fail

    def transcribe(self, audio):
        if self.fail:
            raise RuntimeError("fixture failure")
        return {"text": self.name + " words"}

    def transcribe_prefix(self, audio, *args):
        return self.transcribe(audio)


class TestRecognisers(Recognisers):
    @staticmethod
    def _native(turn, model, publish):
        audio = turn.feature_chunk(0, MAX_SAMPLES)  # waits for the end
        return None if audio is None else model.transcribe(audio[: turn.count])["text"]


class ComparisonTests(unittest.TestCase):
    def test_speech_waits_for_all_workers_and_new_capture_buffers_through_cancellation(self):
        slow = threading.Event()
        release = threading.Event()
        qwen_final = threading.Event()
        movements = []
        seen = []
        entered = threading.Event()
        new_done = threading.Event()
        speech_finished = threading.Event()

        class Slow(Model):
            first = True

            def transcribe(self, audio):
                seen.append((self.name, len(audio)))
                if self.name == "nemotron" and self.first:
                    self.first = False
                    slow.set()
                    release.wait(3)
                return super().transcribe(audio)

        class Backend:
            def activate(self, cancel):
                movements.append(("speech", "active"))

            def park(self):
                movements.append(("speech", "parked"))

        service = TestRecognisers({name: Slow(name) for name in MODELS})
        service.set_speech_backend(Backend())
        rows = []

        def publish(row):
            rows.append(row)
            if row["model"] == "qwen" and row["final"]:
                qwen_final.set()

        first = service.begin(OLD, publish, lambda owner: None)
        first.feed(np.zeros(320, dtype=np.int16))
        first.finish()
        self.assertTrue(slow.wait(1))
        self.assertTrue(qwen_final.wait(1))
        cancel = threading.Event()

        def speech():
            with service.speech_lease(OLD, cancel):
                entered.set()
                cancel.wait(3)
            speech_finished.set()

        thread = threading.Thread(target=speech)
        thread.start()
        self.assertFalse(entered.wait(0.05))
        self.assertNotIn(("speech", "active"), movements)
        release.set()
        self.assertTrue(entered.wait(1))
        boundary = len(rows)
        started = time.monotonic()
        second = service.begin(NEW, rows.append, lambda owner: new_done.set())
        self.assertLess(time.monotonic() - started, 0.2)
        second.feed(np.ones(640, dtype=np.int16))
        second.finish()
        self.assertEqual(second.count, 640)
        self.assertTrue(cancel.is_set())
        self.assertTrue(speech_finished.wait(1))
        self.assertTrue(new_done.wait(1))
        service.close()
        thread.join()
        self.assertEqual({row["model"] for row in rows[boundary:] if row["final"]}, set(MODELS))
        self.assertEqual({name for name, count in seen if count == 640}, set(MODELS))
        activate = movements.index(("speech", "active"))
        self.assertEqual(movements[activate + 1], ("speech", "parked"))

    def test_superseded_pending_speech_never_activates_backend(self):
        blocked = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        cancelled = threading.Event()
        moves = []

        class Slow(Model):
            first = True

            def transcribe(self, audio):
                if self.name == "qwen" and self.first:
                    self.first = False
                    blocked.set()
                    release.wait(3)
                return super().transcribe(audio)

        class Backend:
            def activate(self, cancel):
                moves.append(("speech", "active"))

            def park(self):
                moves.append(("speech", "parked"))

        service = TestRecognisers({name: Slow(name) for name in MODELS})
        service.set_speech_backend(Backend())
        first = service.begin(OLD, lambda row: None, lambda owner: None)
        first.feed(np.zeros(16000, dtype=np.int16))
        self.assertTrue(blocked.wait(1))

        def request_speech():
            try:
                with service.speech_lease(OLD, threading.Event()):
                    self.fail("superseded speech entered")
            except HandoffCancelled:
                cancelled.set()

        thread = threading.Thread(target=request_speech)
        thread.start()
        second = service.begin(NEW, lambda row: None, lambda owner: finished.set())
        second.feed(np.zeros(320, dtype=np.int16))
        second.finish()
        self.assertTrue(cancelled.wait(1))
        release.set()
        self.assertTrue(finished.wait(2))
        service.close()
        thread.join()
        self.assertNotIn(("speech", "active"), moves)

    def test_every_recogniser_of_the_package_is_what_a_session_needs(self):
        nothing = lambda *args: None
        for recogniser in (
            TestRecognisers({name: Model(name) for name in MODELS}),
            testing.Recogniser(["Hi."]),
            ScriptedRecogniser([[]]),
        ):
            self.assertIsInstance(recogniser, Recogniser)
            self.assertIsInstance(recogniser.begin(OLD, nothing, nothing), CaptureTurn)
            recogniser.cancel(OLD)

    def test_eof_silence_flush_is_virtual_bounded_and_cancelable(self):
        turn = AudioTurn(OLD)
        turn.feed(np.full(320, 16384, dtype=np.int16))
        turn.finish()
        np.testing.assert_array_equal(
            turn.feature_chunk(-160, 640, 5120), np.r_[np.zeros(160), np.full(320, 0.5), np.zeros(160)]
        )
        self.assertEqual(turn.count, 320)
        self.assertEqual(len(turn.feature_chunk(500, 2560, 5120)), 2560)
        self.assertFalse(turn.feature_chunk(500, 2560, 5120).any())
        self.assertIsNone(turn.feature_chunk(5440, 2560, 5120))
        turn.cancel()
        self.assertIsNone(turn.feature_chunk(0, 2560, 5120))

    def test_one_final_row_per_model_and_one_completion_even_when_one_model_fails(self):
        rows = []
        done = threading.Event()
        completions = []
        service = TestRecognisers({n: Model(n, n == "nemotron") for n in MODELS})
        turn = service.begin(OLD, rows.append, lambda owner: (completions.append(owner), done.set()))
        turn.feed(np.zeros(320, dtype=np.int16))
        turn.finish()
        self.assertTrue(done.wait(2))
        service.close()
        finals = [r for r in rows if r["final"]]
        self.assertEqual({r["model"] for r in finals}, set(MODELS))
        self.assertEqual([r["model"] for r in finals if r["error"]], ["nemotron"])
        self.assertEqual(completions, [OLD])

    def test_streaming_words_carry_their_stream_position_through_the_live_wrapper(self):
        # The live wrapper once did not accept audio_samples, so the second
        # recogniser failed at its first word in every turn (no word evidence, no second hearing).
        class Streaming(TestRecognisers):
            @staticmethod
            def _native(turn, model, publish):
                turn.feature_chunk(0, MAX_SAMPLES)  # waits for the end
                publish("first words", audio_samples=turn.count)
                return "first words here"

        rows = []
        done = threading.Event()
        service = Streaming({n: Model(n) for n in MODELS})
        turn = service.begin(NEW, rows.append, lambda owner: done.set())
        turn.feed(np.zeros(16000, dtype=np.int16))
        turn.finish()
        self.assertTrue(done.wait(2))
        service.close()
        second = [r for r in rows if r["model"] == "nemotron"]
        self.assertFalse(any(r["error"] for r in second), second)
        self.assertEqual([r["text"] for r in second], ["first words", "first words here"])
        self.assertEqual(second[0]["audio_samples"], 16000)

    def test_new_turn_invalidates_inflight_old_results_and_unblocks_native_wait(self):
        entered = threading.Event()
        release = threading.Event()

        class Slow(Model):
            first = True

            def transcribe(self, audio):
                if self.first:
                    self.first = False
                    entered.set()
                    release.wait(2)
                return super().transcribe(audio)

        rows = []
        done = threading.Event()
        completed = []
        service = TestRecognisers({n: Slow(n) if n == "qwen" else Model(n) for n in MODELS})
        first = service.begin(OLD, rows.append, lambda owner: completed.append(owner))
        first.feed(np.zeros(16000, dtype=np.int16))
        self.assertTrue(entered.wait(1))
        second = service.begin(NEW, rows.append, lambda owner: (completed.append(owner), done.set()))
        boundary = len(rows)
        release.set()
        second.feed(np.zeros(320, dtype=np.int16))
        second.finish()
        self.assertTrue(done.wait(2))
        service.close()
        self.assertTrue(all(r["session"] == NEW for r in rows[boundary:]))
        self.assertEqual(completed, [NEW])

    def test_cancel_releases_waiter_and_audio_cannot_exceed_bound(self):
        turn = AudioTurn(OLD)
        returned = threading.Event()
        thread = threading.Thread(
            target=lambda: (self.assertEqual(turn.qwen_snapshot(16000)[:2], (None, False)), returned.set())
        )
        thread.start()
        turn.cancel()
        self.assertTrue(returned.wait(1))
        thread.join()
        turn = AudioTurn(NEW)
        turn.feed(np.zeros(MAX_SAMPLES, dtype=np.int16))
        with self.assertRaises(ValueError):
            turn.feed(np.zeros(320, dtype=np.int16))


if __name__ == "__main__":
    unittest.main()
