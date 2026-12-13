"""Your own speaker weights: ASSISTANT_SERVER_SPEAKER_MODEL names a replacement for the pinned
speaker model. Profiles carry the tag of the model they were made with, a profile of another
model counts as none (nobody is named, nobody's voice is lost), and a replacement may bring
its own voice bars in a JSON file beside it."""

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from assistant_server import config, models, voice_profile as vp
from assistant_server.endpoint import ResumeRules
from assistant_server.endpoint.turn_models import TurnModels

VARIABLE = "ASSISTANT_SERVER_SPEAKER_MODEL"


class SpeakerModelFileTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.weights = self.folder / "tuned.onnx"
        self.weights.write_bytes(b"tuned weights")
        vp._replacements.clear()
        self.addCleanup(vp._replacements.clear)
        patcher = mock.patch.dict("os.environ", {VARIABLE: ""})
        patcher.start()
        self.addCleanup(patcher.stop)

    def use(self, path):
        patcher = mock.patch.dict("os.environ", {VARIABLE: str(path)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_unset_or_empty_is_the_pinned_model(self):
        self.assertIsNone(config.speaker_model())
        self.assertIsNone(config.current().speaker_model)
        self.assertEqual(vp.model_tag(), "wespeaker-resnet34")
        self.assertEqual(vp.bar("identify_floor", vp.IDENTIFY_FLOOR), vp.IDENTIFY_FLOOR)

    def test_a_replacement_is_tagged_from_its_content(self):
        self.use(self.weights)
        self.assertEqual(config.current().speaker_model, self.weights)
        tag = vp.model_tag()
        self.assertEqual(tag, "wespeaker-resnet34+" + models.digest(self.weights)[:12])
        other = self.folder / "other.onnx"
        other.write_bytes(b"other weights")
        self.use(other)
        self.assertNotEqual(vp.model_tag(), tag)

    def test_the_pinned_file_named_as_a_replacement_keeps_the_stock_tag(self):
        self.use(self.weights)
        with mock.patch.object(models, "digest", return_value=models.MODELS["speaker"].files[0].sha256):
            self.assertEqual(vp.model_tag(), "wespeaker-resnet34")

    def test_a_missing_replacement_raises(self):
        self.use(self.folder / "missing.onnx")
        with self.assertRaises(FileNotFoundError):
            vp.model_tag()
        with self.assertRaises(FileNotFoundError):
            vp.load(self.folder / "profile.json")

    def test_profiles_of_another_model_count_as_none(self):
        vector = np.ones(128, dtype=np.float32) / np.sqrt(128)
        people = self.folder / "people.json"
        household = self.folder / "household.json"
        vp.save_people(people, [{"id": "ann", "name": "Ann", "vector": vector, "turns": 9}])
        vp.save(household, vector, 12)
        self.assertEqual(json.loads(people.read_text())["model"], "wespeaker-resnet34")
        self.use(self.weights)
        logged = []
        found = vp.load_people(people, lambda event, **fields: logged.append(fields))
        # The person stays, with no voice yet: nobody is named, and enrolling again keeps the others.
        self.assertEqual(found, [{"id": "ann", "name": "Ann", "vector": None, "turns": 0}])
        self.assertEqual(vp.identify(vector, found, 3 * vp.RATE)[0], None)
        self.assertIsNone(vp.load(household, lambda event, **fields: logged.append(fields)))
        self.assertEqual([row["reason"] for row in logged], ["other_speaker_model"] * 2)
        self.assertEqual(logged[0]["using"], vp.model_tag())
        # Saved again with the replacement, they carry its tag and load with it.
        vp.save_people(people, [{"id": "ann", "name": "Ann", "vector": vector, "turns": 9}])
        vp.save(household, vector, 12)
        self.assertEqual(json.loads(people.read_text())["model"], vp.model_tag())
        self.assertIsNotNone(vp.load_people(people)[0]["vector"])
        self.assertIsNotNone(vp.load(household))

    def test_a_bars_file_beside_the_replacement_moves_only_its_bars(self):
        stock = ResumeRules()
        (self.folder / "tuned.json").write_text(json.dumps({"identify_floor": 0.6, "speaker_precommit": 0.4}))
        self.use(self.weights)
        rules = ResumeRules()
        self.assertEqual(rules.speaker_precommit, 0.4)
        self.assertEqual(rules.speaker, stock.speaker)
        self.assertEqual(vp.bar("identify_floor", vp.IDENTIFY_FLOOR), 0.6)
        self.assertEqual(vp.bar("carry_floor", vp.CARRY_FLOOR), vp.CARRY_FLOOR)
        ann = {"id": "a", "name": "Ann", "vector": np.array([1.0, 0.0], dtype=np.float32)}
        # Named at the stock floor, not at the replacement's.
        cosine = vp.IDENTIFY_FLOOR + 0.05
        probe = np.array([cosine, np.sqrt(1 - cosine * cosine)], dtype=np.float32)
        self.assertIsNone(vp.identify(probe, [ann], int(vp.SCORE_REFERENCE_S * vp.RATE))[0])

    def test_a_bars_file_gives_only_known_bars(self):
        (self.folder / "tuned.json").write_text(json.dumps({"identify_flor": 0.6}))
        self.use(self.weights)
        with self.assertRaises(ValueError):
            vp.model_tag()

    def test_turn_models_open_the_replacement_without_the_pinned_speaker_file(self):
        opened = []

        class Session:
            def __init__(self, path, **_):
                opened.append(path)

            def get_inputs(self):
                return [types.SimpleNamespace(name="feats")]

            def get_outputs(self):
                return [types.SimpleNamespace(name="embs")]

        runtime = types.SimpleNamespace(
            SessionOptions=lambda: types.SimpleNamespace(),
            ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL=0),
            InferenceSession=Session,
        )
        features = types.SimpleNamespace(WhisperFeatureExtractor=lambda **_: None)

        def require(name, folder=None, **_):
            if name == "speaker":
                raise models.MissingModel("the pinned speaker model is not needed")
            return Path(folder)

        self.use(self.weights)
        with (
            mock.patch.dict(sys.modules, {"onnxruntime": runtime, "transformers": features}),
            mock.patch("assistant_server.endpoint.turn_models.require", require),
        ):
            loaded = TurnModels(self.folder)
            self.assertEqual(opened, [str(self.weights), str(self.folder / "smart-turn-3.2-cpu.onnx")])
            self.assertEqual(loaded.tag, vp.model_tag())
            self.use(self.folder / "missing.onnx")
            with self.assertRaises(FileNotFoundError):
                TurnModels(self.folder)


if __name__ == "__main__":
    unittest.main()
