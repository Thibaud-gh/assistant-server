"""Enrolling a voice into an empty install (assistant_server.enrol: the one helper; names and
everything else are filled by using the pipeline), and the signature it writes naming that
person through the pipeline's own rule (voice_profile).

The end-to-end test uses the real CPU models of the data folder (ASSISTANT_SERVER_DATA) and
is skipped when they are not downloaded."""

import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from assistant_server import Assistant, config, enrol, voice_profile
from assistant_server.session import DeviceSession
from assistant_server.testing import Endpoint, Recogniser, Rules

RATE = 16000
MODELS = config.current().turn_models
TEN_VAD = config.current().ten_vad
HAVE_RUNTIME = all(
    importlib.util.find_spec(name) for name in ("onnxruntime", "torch", "torchaudio", "transformers")
)


def ten_loads():
    """Whether the ten-vad package loads here (it needs the system's libc++)."""
    try:
        from assistant_server.endpoint.turn_models import TenVadStream

        TenVadStream()
        return True
    except Exception:
        return False


HAVE_TEN = ten_loads()


def fake_speaker(pcm):
    """A speaker vector that depends on the clip's loudness only."""
    level = float(np.abs(pcm.astype(np.float32)).mean())
    vector = np.zeros(256, dtype=np.float32)
    vector[0], vector[1] = 1.0, level / 10000
    return vector


class LoudVad:
    """A speech detector stream that calls a block speech when it is loud."""

    def feed(self, pcm):
        pcm = np.asarray(pcm, dtype=np.float32)
        return [
            (i + 512, float(np.abs(pcm[i : i + 512]).mean() > 500)) for i in range(0, len(pcm) - 511, 512)
        ]


def synthetic_voice(f0, formants, seed, seconds=2.5, pad=0.0):
    """A crude voice: a glottal pulse train at f0 (jittered, with a slow pitch contour)
    through formant resonators, in syllable-like bursts, with `pad` seconds of quiet
    before and after."""
    from scipy.signal import lfilter

    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    pitch = f0 * (1 + 0.08 * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t + rng.uniform(0, 6)))
    pulses = np.diff(np.floor(np.cumsum(pitch / RATE)), prepend=0).astype(float)
    out = lfilter([1], [1, -0.95], pulses) + 0.02 * rng.standard_normal(n)
    for f, bandwidth in formants:
        r = np.exp(-np.pi * bandwidth / RATE)
        f = f * rng.uniform(0.95, 1.05)
        out = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / RATE), r * r], out)
    out *= np.clip(np.sin(2 * np.pi * rng.uniform(3, 5) * t), 0, None) ** 0.5
    out = out / np.abs(out).max() * 0.5
    quiet = 0.002 * rng.standard_normal(int(pad * RATE))
    return np.round(np.concatenate([quiet, out, quiet]) * 32767).astype(np.int16)


LOW = (110, [(700, 90), (1200, 110), (2500, 160)])
HIGH = (210, [(400, 80), (2300, 120), (3000, 180)])


class EnrolTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        patcher = mock.patch.dict("os.environ", {"ASSISTANT_SERVER_DATA": self.folder.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.folder.cleanup)

    def clip(self, seconds=2.0, level=3000):
        return (np.sin(np.arange(int(seconds * 16000)) / 7) * level).astype(np.int16)

    def test_a_fresh_install_gets_a_named_profile(self):
        person = enrol.enrol("Sam Smith", [self.clip() for _ in range(3)], speaker=fake_speaker)
        self.assertEqual((person["id"], person["name"], person["turns"]), ("sam-smith", "Sam Smith", 3))
        people = voice_profile.load_people(config.current().people)
        self.assertEqual([p["name"] for p in people], ["Sam Smith"])
        self.assertAlmostEqual(float(np.linalg.norm(people[0]["vector"])), 1.0, places=5)

    def test_a_session_knows_who_is_enrolled_from_the_next_request_on(self):
        given = []

        class Detector(Endpoint):
            def __init__(self, *args, people=None, **options):
                given.append([person["name"] for person in people or []])
                super().__init__(*args, **options)

        assistant = Assistant(planner=False, tts=False, memory=False)
        session = DeviceSession(
            assistant, play=lambda pcm: None, asr=Recogniser([]), endpoint=(Detector, Rules)
        )
        self.addCleanup(session.close)
        session.start_turn()
        session.idle()
        enrol.enrol("Sam", [self.clip() for _ in range(3)], speaker=fake_speaker)
        session.start_turn()
        session.idle()
        self.assertEqual(given, [[], ["Sam"]])
        self.assertEqual(session.engine.people(), [{"id": "sam", "name": "Sam"}])

    def test_enrolling_again_replaces_the_profile_and_short_clips_do_not_count(self):
        enrol.enrol("Sam", [self.clip() for _ in range(3)], speaker=fake_speaker)
        person = enrol.enrol(
            "Sam", [self.clip(level=9000) for _ in range(4)] + [self.clip(0.2)], speaker=fake_speaker
        )
        self.assertEqual(person["turns"], 4)
        self.assertEqual(len(voice_profile.load_people(config.current().people)), 1)
        with self.assertRaises(ValueError):
            enrol.enrol("Alex", [self.clip(0.3)] * 5, speaker=fake_speaker)
        for name in ("B", "C"):
            enrol.enrol(name, [self.clip()] * 3, speaker=fake_speaker)
        with self.assertRaises(ValueError):  # voice_profile.PEOPLE_LIMIT
            enrol.enrol("D", [self.clip()] * 3, speaker=fake_speaker)

    def test_two_people_never_share_an_id(self):
        # Names in other scripts have no letter a-z: both were "person", and the second took
        # the first one's place.
        clips = [self.clip()] * 3
        ids = [
            enrol.enrol(name, clips, speaker=fake_speaker)["id"]
            for name in ("\u0130pek \u0130", "\u4e00", "\u4e8c")
        ]
        self.assertEqual(len(set(ids)), 3, ids)
        self.assertEqual(ids[1:], ["person", "person-2"])
        enrol.enrol("\u4e8c", clips * 2, speaker=fake_speaker)
        people = voice_profile.load_people(config.current().people)
        self.assertEqual([p["turns"] for p in people], [3, 3, 6], "the same name: the same person")

    def test_an_id_given_with_another_name_renames_and_says_so(self):
        clips, told = [self.clip()] * 3, []
        enrol.enrol("Sam", clips, speaker=fake_speaker, say=told.append)
        enrol.enrol("Samuel", clips, person_id="sam", speaker=fake_speaker, say=told.append)
        self.assertEqual(told, ["Sam (sam) becomes Samuel, with the new voice"])
        people = voice_profile.load_people(config.current().people)
        self.assertEqual([(p["id"], p["name"]) for p in people], [("sam", "Samuel")])

    def test_a_people_file_that_cannot_be_read_is_left_as_it_is(self):
        enrol.enrol("Sam", [self.clip()] * 3, speaker=fake_speaker)
        path = config.current().people
        broken = path.read_text()[:-20]
        path.write_text(broken)
        with self.assertRaisesRegex(ValueError, "not a valid people file"):
            enrol.enrol("Alex", [self.clip()] * 3, speaker=fake_speaker)
        self.assertEqual(path.read_text(), broken)

    def test_voices_made_with_another_speaker_model_are_set_aside(self):
        enrol.enrol("Sam", [self.clip()] * 3, speaker=fake_speaker)
        path, told = config.current().people, []
        before = path.read_text()
        with mock.patch.object(voice_profile, "model_tag", return_value="another"):
            enrol.enrol("Alex", [self.clip()] * 3, speaker=fake_speaker, say=told.append)
            people = voice_profile.load_people(path)
        self.assertEqual(
            [(p["name"], p["vector"] is not None) for p in people], [("Sam", False), ("Alex", True)]
        )
        (aside,) = path.parent.glob("people.wespeaker-resnet34.*.json")
        self.assertEqual(aside.read_text(), before)
        self.assertEqual(aside.stat().st_mode & 0o777, 0o600)
        self.assertIn(str(aside), told[0])

    def test_wav_files_at_any_rate_become_16_khz_mono(self):
        import soundfile

        path = Path(self.folder.name) / "clip.wav"
        stereo = np.stack([np.sin(np.arange(44100) / 9)] * 2, axis=1) * 0.3
        soundfile.write(str(path), stereo, 44100)
        pcm = enrol.read_wav(path)
        self.assertEqual(pcm.dtype, np.int16)
        self.assertAlmostEqual(len(pcm), 16000, delta=2)

    def test_only_the_speech_of_a_clip_is_kept(self):
        quiet = np.zeros(RATE, dtype=np.int16)
        clip = np.concatenate([quiet, self.clip(1.0), quiet])
        speech = enrol.voiced(clip, LoudVad)
        self.assertEqual(len(speech) % 512, 0)
        self.assertAlmostEqual(len(speech), RATE, delta=1024)
        self.assertGreater(float(np.abs(speech.astype(np.float32)).mean()), 1500)
        # without a detector, blocks clearly louder than the clip's quiet still count
        self.assertAlmostEqual(len(enrol.voiced(clip + 20, None)), RATE, delta=1024)
        self.assertEqual(len(enrol.voiced(quiet, LoudVad)), 0)

    def test_the_command_line_needs_recordings_or_a_recording_count(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            enrol.main(["Sam"])

    def test_the_command_line_enrols_into_the_given_data_folder(self):
        import soundfile

        data = Path(self.folder.name) / "elsewhere"
        clips = []
        for n in range(3):
            path = Path(self.folder.name) / f"sam-{n}.wav"
            soundfile.write(
                str(path), np.concatenate([np.zeros(8000), np.sin(np.arange(24000) / 7) * 0.2]), RATE
            )
            clips.append(str(path))

        class FakeModels:
            def __init__(self, directory):
                self.directory = directory

            speaker = staticmethod(fake_speaker)
            vad = LoudVad

        out = io.StringIO()
        with mock.patch.object(enrol, "Models", FakeModels), mock.patch("sys.stdout", out):
            self.assertEqual(enrol.main(["Sam", *clips, "--data", str(data), "--id", "me"]), 0)
        people = voice_profile.load_people(config.Config(data).people)
        self.assertEqual([(p["id"], p["name"], p["turns"]) for p in people], [("me", "Sam", 3)])
        self.assertFalse(config.current().people.exists())  # not the environment's data folder
        self.assertIn("named Sam 3 times of 3", out.getvalue())


@unittest.skipUnless(
    HAVE_RUNTIME and HAVE_TEN and (MODELS / "wespeaker-resnet34.onnx").exists(),
    "the pipeline's CPU models are not installed",
)
class RealModelTests(unittest.TestCase):
    """End to end with the pipeline's speaker model on CPU: enrol two synthetic voices from
    WAV files through the command line, then name new clips the way the pipeline does."""

    def test_an_enrolled_voice_is_named_by_the_pipelines_rule(self):
        import soundfile

        environment = {"ASSISTANT_SERVER_DATA": "", "ASSISTANT_SERVER_TEN_VAD_DIR": str(TEN_VAD)}
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict("os.environ", environment):
            folder = Path(folder)
            data = folder / "data"
            for name, voice, seeds in (("Low", LOW, (0, 1, 2)), ("High", HIGH, (10, 11, 12))):
                paths = []
                for seed in seeds:
                    path = folder / f"{name}-{seed}.wav"
                    soundfile.write(
                        str(path), synthetic_voice(*voice, seed, pad=1.0), 22050 if seed % 2 else RATE
                    )
                    paths.append(str(path))
                with mock.patch("sys.stdout", io.StringIO()):
                    enrol.main([name, *paths, "--data", str(data), "--models", str(MODELS)])
            # what the pipeline reads (voice_profile.People) and how it names a request
            people = voice_profile.People(config.Config(data).people).snapshot()
            self.assertEqual([p["name"] for p in people], ["Low", "High"])
            self.assertEqual(len(people[0]["vector"]), 256)
            models = enrol.Models(MODELS)
            for name, voice, seeds in (("Low", LOW, (20, 21, 22)), ("High", HIGH, (30, 31, 32))):
                for seed in seeds:
                    speech = enrol.voiced(synthetic_voice(*voice, seed, pad=0.5), models.vad)
                    who, best, second = voice_profile.identify(models.speaker(speech), people, len(speech))
                    self.assertIsNotNone(who, f"{name} {seed}: {best:.2f} vs {second:.2f}")
                    self.assertEqual(who["name"], name)


if __name__ == "__main__":
    unittest.main()
