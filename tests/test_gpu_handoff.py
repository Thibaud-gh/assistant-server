"""Model-free checks for GPU phase ownership, cancellation and failed restoration."""

import threading
import unittest

from assistant_server.gpu_handoff import GpuHandoff, HandoffCancelled


class Model:
    def __init__(self, name, events):
        self.name = name
        self.events = events
        self.device = "cuda:0"
        self.fail_cpu = False

    def move_to(self, device):
        self.events.append((self.name, device))
        self.device = device
        if device == "cpu" and self.fail_cpu:
            raise RuntimeError("partly moved fixture")


class Backend:
    def __init__(self, events):
        self.events = events
        self.fail_park = False

    def activate(self, cancel):
        self.events.append(("speech", "active"))

    def park(self):
        self.events.append(("speech", "parked"))
        if self.fail_park:
            raise RuntimeError("park failed")


class GpuHandoffTests(unittest.TestCase):
    def create(self, offload_aux=True):
        events = []
        models = {name: Model(name, events) for name in ("qwen", "other", "nemotron")}
        handoff = GpuHandoff(models)
        backend = Backend(events)
        handoff.set_backend(backend, offload_aux=offload_aux)
        return handoff, models, backend, events

    def test_resident_mode_keeps_all_model_weights_in_place_for_speech_and_asr(self):
        handoff, models, backend, events = self.create(offload_aux=False)

        class Cuda:
            def synchronize(self):
                events.append(("cache", "synchronize"))

            def empty_cache(self):
                events.append(("cache", "release"))

        models["qwen"].torch = type("Torch", (), {"cuda": Cuda()})()
        with handoff.speech_lease(None, threading.Event()):
            self.assertTrue(all(model.device == "cuda:0" for model in models.values()))
        generation = handoff.new_turn("capture")
        with handoff.asr_lease(generation, threading.Event()):
            pass
        self.assertEqual(
            events,
            [
                ("cache", "synchronize"),
                ("cache", "release"),
                ("speech", "active"),
                ("speech", "parked"),
                ("speech", "parked"),
            ],
        )

    def test_resident_mode_new_capture_cancels_speech_but_waits_for_backend_park(self):
        handoff, models, backend, events = self.create(offload_aux=False)
        active = threading.Event()
        release = threading.Event()
        asr = threading.Event()
        cancel = threading.Event()

        def speak():
            with handoff.speech_lease(None, cancel):
                active.set()
                release.wait(2)

        speaker = threading.Thread(target=speak)
        speaker.start()
        self.assertTrue(active.wait(1))
        generation = handoff.new_turn("capture")
        self.assertTrue(cancel.is_set())

        def recognize():
            with handoff.asr_lease(generation, threading.Event()):
                asr.set()

        recognizer = threading.Thread(target=recognize)
        recognizer.start()
        self.assertFalse(asr.wait(0.05))
        release.set()
        self.assertTrue(asr.wait(1))
        speaker.join()
        recognizer.join()
        self.assertFalse(any(name in models for name, device in events))
        self.assertEqual(events, [("speech", "active"), ("speech", "parked"), ("speech", "parked")])

    def test_overlap_lets_speech_start_beside_the_turns_last_recognition_pass(self):
        events = []
        models = {name: Model(name, events) for name in ("qwen", "nemotron")}
        handoff = GpuHandoff(models)
        handoff.set_backend(Backend(events), offload_aux=False, overlap=True)

        class Cuda:
            def synchronize(self):
                events.append(("cache", "synchronize"))

            def empty_cache(self):
                events.append(("cache", "release"))

        models["qwen"].torch = type("Torch", (), {"cuda": Cuda()})()
        generation = handoff.new_turn("turn")
        spoke = threading.Event()
        release = threading.Event()

        def speak():
            with handoff.speech_lease("turn", threading.Event()):
                spoke.set()
                release.wait(2)

        with handoff.asr_lease(generation, threading.Event()):
            speaker = threading.Thread(target=speak)
            speaker.start()
            # Recognition is still running: speech starts anyway, without touching its cache.
            self.assertTrue(spoke.wait(1))
            self.assertEqual(handoff.phase[0], "speech")
        self.assertNotIn(("cache", "synchronize"), events)
        # A new capture cancels that speech and recognises only after it has stopped.
        cancel = handoff.speech_cancel
        generation = handoff.new_turn("next")
        self.assertTrue(cancel.is_set())
        heard = threading.Event()

        def recognize():
            with handoff.asr_lease(generation, threading.Event()):
                heard.set()

        recognizer = threading.Thread(target=recognize)
        recognizer.start()
        self.assertFalse(heard.wait(0.05))
        release.set()
        self.assertTrue(heard.wait(1))
        speaker.join()
        recognizer.join()
        self.assertIsNone(handoff.phase)

    def test_a_paused_reply_goes_on_being_made_beside_the_next_capture_only(self):
        handoff, events = GpuHandoff({"qwen": Model("qwen", [])}), []
        handoff.set_backend(Backend(events), offload_aux=False, overlap=True)
        handoff.new_turn("reply")
        cancel = threading.Event()
        with handoff.speech_lease("reply", cancel):
            self.assertTrue(handoff.keep_speech("reply"))
            generation = handoff.new_turn("heard over it")
            self.assertFalse(cancel.is_set())
            before = list(events)
            with handoff.asr_lease(generation, threading.Event()):
                self.assertEqual(events, before, "the voice is not parked while it is still in use")
            # The paused turn may speak again once it goes on, and only until the next capture.
            handoff._check(cancel, owner="reply")
            handoff.new_turn("wake word")
            self.assertTrue(cancel.is_set())
            with self.assertRaises(HandoffCancelled):
                handoff._check(threading.Event(), owner="reply")
        self.assertIsNone(handoff.phase)

    def test_without_overlap_a_reply_still_being_made_cannot_be_kept(self):
        handoff, models, backend, events = self.create(offload_aux=False)
        handoff.new_turn("reply")
        with handoff.speech_lease("reply", threading.Event()):
            self.assertFalse(handoff.keep_speech("reply"))
        self.assertTrue(handoff.keep_speech("reply"), "made whole: nothing of it needs the GPU")

    def test_without_overlap_speech_waits_for_recognition(self):
        handoff, models, backend, events = self.create(offload_aux=False)
        generation = handoff.new_turn("turn")
        spoke = threading.Event()

        def speak():
            with handoff.speech_lease("turn", threading.Event()):
                spoke.set()

        with handoff.asr_lease(generation, threading.Event()):
            speaker = threading.Thread(target=speak)
            speaker.start()
            self.assertFalse(spoke.wait(0.1))
        self.assertTrue(spoke.wait(1))
        speaker.join()

    def test_overlap_is_refused_when_models_are_moved(self):
        handoff = GpuHandoff({"qwen": Model("qwen", [])})
        with self.assertRaises(ValueError):
            handoff.set_backend(Backend([]), offload_aux=True, overlap=True)

    def test_startup_parks_aux_and_restores_only_after_speech_park(self):
        handoff, models, backend, events = self.create()
        with handoff.speech_lease(None, threading.Event()):
            self.assertEqual(models["other"].device, "cpu")
            self.assertEqual(models["nemotron"].device, "cpu")
            self.assertEqual(models["qwen"].device, "cuda:0")
        self.assertEqual(
            events,
            [
                ("other", "cpu"),
                ("nemotron", "cpu"),
                ("speech", "active"),
                ("speech", "parked"),
                ("other", "cuda:0"),
                ("nemotron", "cuda:0"),
            ],
        )
        handoff.new_turn("capture")
        with self.assertRaises(HandoffCancelled):
            with handoff.speech_lease(None, threading.Event()):
                self.fail("stale startup entered")

    def test_partial_offload_failure_recovers_both_auxiliary_models(self):
        handoff, models, backend, events = self.create()
        models["nemotron"].fail_cpu = True
        with self.assertRaisesRegex(RuntimeError, "partly moved"):
            with handoff.speech_lease(None, threading.Event()):
                self.fail("failed transfer entered")
        self.assertTrue(all(model.device == "cuda:0" for model in models.values()))
        self.assertNotIn(("speech", "active"), events)
        self.assertEqual(events[-3:], [("speech", "parked"), ("other", "cuda:0"), ("nemotron", "cuda:0")])

    def test_failed_speech_parking_does_not_restore_asrs_into_unknown_gpu_budget(self):
        handoff, models, backend, events = self.create()
        backend.fail_park = True
        with self.assertRaisesRegex(RuntimeError, "recovery failed"):
            with handoff.speech_lease(None, threading.Event()):
                pass
        self.assertEqual(models["other"].device, "cpu")
        generation = handoff.new_turn("capture")
        with self.assertRaisesRegex(RuntimeError, "recovery failed"):
            with handoff.asr_lease(generation, threading.Event()):
                self.fail("unsafe inference entered")

    def test_close_cancels_an_active_speech_and_unblocks_pending_asr(self):
        handoff, models, backend, events = self.create()
        cancel = threading.Event()
        active = threading.Event()
        finished = threading.Event()

        def speak():
            with handoff.speech_lease(None, cancel):
                active.set()
                cancel.wait(2)
            finished.set()

        thread = threading.Thread(target=speak)
        thread.start()
        self.assertTrue(active.wait(1))
        handoff.close()
        self.assertTrue(cancel.is_set())
        self.assertTrue(finished.wait(1))
        thread.join()
        self.assertTrue(all(model.device == "cuda:0" for model in models.values()))


if __name__ == "__main__":
    unittest.main()
