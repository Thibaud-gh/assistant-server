"""The voice's engine without its model (tts/breeze/engine.py): where the weights stay between
replies, and the text that comes back on every reply encoded once."""

from types import SimpleNamespace
import unittest

from assistant_server.tts.breeze.engine import BreezeEngine, SegmentCache


class ResidencyTests(unittest.TestCase):
    def engine(self, resident):
        engine = BreezeEngine.__new__(BreezeEngine)
        calls = []
        engine.resident = resident
        engine.active = True
        engine._move = lambda device: calls.append(("weights", device))
        engine.codec = SimpleNamespace(model=SimpleNamespace(to=lambda d: calls.append(("codec", d))))
        engine.torch = SimpleNamespace(
            cuda=SimpleNamespace(
                synchronize=lambda: calls.append(("synchronize",)),
                empty_cache=lambda: calls.append(("empty_cache",)),
            )
        )
        engine.runtime = SimpleNamespace(
            _backbone_graph=object(),
            _backbone_graphs={1: object()},
            _backbone_prefill_graph=object(),
            _backbone_prefill_graphs={1: object()},
        )
        engine.memory = lambda: {"active": engine.active, "resident": engine.resident}
        return engine, calls

    def test_resident_handoff_never_moves_weights_or_invalidates_warm_caches(self):
        engine, calls = self.engine(True)
        cache = engine.runtime._backbone_graph
        prefill = engine.runtime._backbone_prefill_graph
        for _ in range(3):
            self.assertTrue(engine.park()["active"])
            self.assertTrue(engine.activate()["active"])
        self.assertFalse(calls)
        self.assertIs(engine.runtime._backbone_graph, cache)
        self.assertIs(engine.runtime._backbone_prefill_graph, prefill)
        self.assertEqual(len(engine.runtime._backbone_graphs), 1)

    def test_a_voice_that_parks_releases_weights_and_uncaptured_caches(self):
        engine, calls = self.engine(False)
        self.assertFalse(engine.park()["active"])
        self.assertIsNone(engine.runtime._backbone_graph)
        self.assertFalse(engine.runtime._backbone_graphs)
        self.assertIsNone(engine.runtime._backbone_prefill_graph)
        self.assertFalse(engine.runtime._backbone_prefill_graphs)
        self.assertIn(("weights", "cpu"), calls)
        self.assertIn(("codec", "cpu"), calls)
        self.assertIn(("empty_cache",), calls)
        self.assertTrue(engine.activate()["active"])
        self.assertIn(("weights", "cuda:0"), calls)
        self.assertIn(("codec", "cuda:0"), calls)


class Value:
    """Stands in for a tensor: list of ids in, a tagged result out."""

    def __init__(self, ids, copy=False):
        self.ids, self.copy = list(ids), copy

    def tolist(self):
        return self.ids

    def clone(self):
        return Value(self.ids, copy=True)


class SegmentCacheTests(unittest.TestCase):
    def make(self, layers=False):
        calls = []

        def forward(segments, output_hidden_states=False):
            calls.append([segment.tolist() for segment in segments])
            hidden = [Value(segment.tolist()) for segment in segments]
            return hidden, ([[Value(segment.tolist())] for segment in segments] if layers else None)

        return SegmentCache(forward), calls

    def test_a_segment_seen_twice_is_not_encoded_a_third_time(self):
        cache, calls = self.make()
        clip_words, first, second, third = Value([1, 2, 3]), Value([7]), Value([8]), Value([9])
        cache([clip_words, first])
        cache([clip_words, second])
        hidden, layers = cache([clip_words, third])
        self.assertEqual(calls, [[[1, 2, 3], [7]], [[1, 2, 3], [8]], [[9]]])
        self.assertEqual([value.ids for value in hidden], [[1, 2, 3], [9]], "results stay in the order asked")
        self.assertIsNone(layers)
        self.assertEqual((cache.hits, cache.misses), (1, 5))

    def test_one_off_sentences_are_never_stored(self):
        cache, calls = self.make()
        for number in range(40):
            cache([Value([number])])
        self.assertEqual(len(cache.store), 0)
        self.assertEqual(len(calls), 40)

    def test_layer_outputs_are_kept_with_the_segment(self):
        cache, calls = self.make(layers=True)
        for _ in range(2):
            cache([Value([4, 5])], True)
        hidden, layers = cache([Value([4, 5]), Value([6])], True)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[-1], [[6]])
        self.assertEqual([[item.ids for item in row] for row in layers], [[[4, 5]], [[6]]])
        # With and without layer outputs are different requests.
        cache([Value([4, 5])], False)
        self.assertEqual(calls[-1], [[4, 5]])

    def test_the_store_is_bounded(self):
        cache, _ = self.make()
        for number in range(100):
            cache([Value([number])])
            cache([Value([number])])
        self.assertLessEqual(len(cache.store), cache.limit)


if __name__ == "__main__":
    unittest.main()
