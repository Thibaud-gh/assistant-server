"""The voices (tts/voices.py): their folders, the one in use, what the model is asked for each
of them, and the commands that list, add and choose them. No model is loaded: Breeze's request
functions are recorders."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock
import wave

from assistant_server.config import Config
from assistant_server.tts import styles
from assistant_server.tts.breeze import BreezeVoice, __main__ as command, engine as breeze, worker
from assistant_server.tts.voices import DEFAULT, PACKAGE, VoiceError, Voices, load_voice

BREEZE_INFER = "assistant_server.tts.breeze.third_party.breeze_tts.breeze_infer"
WORDS = "Good evening. The kitchen timer has two minutes left."


class VoicesCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name)
        self.folder = self.data / "voices"
        self.voices = Voices(self.folder)

    def make(self, name, **settings):
        folder = self.folder / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "voice.json").write_text(json.dumps(settings))
        return folder

    def choose(self, text):
        self.folder.mkdir(exist_ok=True)
        (self.folder / "active.json").write_text(text)

    def current(self):
        """(the voice in use, what was said on stderr)"""
        said = io.StringIO()
        with redirect_stderr(said):
            return self.voices.current(), said.getvalue()


class VoicesTests(VoicesCase):
    def test_without_a_choice_the_packages_voice_speaks(self):
        voice, said = self.current()
        self.assertEqual((voice["name"], said), (DEFAULT, ""))
        self.assertEqual(voice["reference"][0], str(PACKAGE / DEFAULT / "reference.wav"))
        for unusable in ("not json", "[]", '{"voice": 3}', '{"voice": "../../etc"}'):
            self.choose(unusable)
            self.assertEqual(self.current()[0]["name"], DEFAULT)

    def test_the_choice_and_its_files_are_read_again_each_time(self):
        self.make("calm", description="A calm voice.")
        self.voices.use("calm")
        self.assertEqual(self.current()[0]["gain_db"], 0.0)
        self.make("calm", description="A calm voice.", gain_db=6)
        self.assertEqual(self.current()[0]["gain_db"], 6.0)
        self.voices.use(DEFAULT)
        self.assertEqual(self.current()[0]["name"], DEFAULT)

    def test_a_voice_that_cannot_be_used_is_said_once_and_the_packages_speaks(self):
        self.choose('{"voice": "nobody"}')
        voice, said = self.current()
        self.assertEqual(voice["name"], DEFAULT)
        self.assertIn("nobody has no readable voice.json; using young-velvet", said)
        self.assertEqual(self.current()[1], "")
        # Even when the broken one has the package's voice's own name.
        self.make(DEFAULT)
        self.choose("{}")
        voice, said = self.current()
        self.assertEqual(voice["reference"][0], str(PACKAGE / DEFAULT / "reference.wav"))
        self.assertIn("needs a description or a reference clip", said)

    def test_a_folder_without_voice_json_does_not_hide_the_packages_voice(self):
        (self.folder / DEFAULT).mkdir(parents=True)
        self.assertEqual(self.voices.path(DEFAULT), PACKAGE / DEFAULT)
        self.make(DEFAULT, description="My own.")
        self.assertEqual(self.voices.load(DEFAULT)["description"], "My own.")

    def test_a_voice_may_name_a_clip_kept_elsewhere(self):
        clip = self.data / "clip.wav"
        self.make("robot", reference=str(clip), text=" %s " % WORDS, gain_db=11)
        with self.assertRaisesRegex(VoiceError, "clip.wav must exist"):
            self.voices.load("robot")
        clip.write_bytes(b"RIFF")
        robot = {"name": "robot", "description": None, "reference": (str(clip), WORDS), "gain_db": 11.0}
        self.assertEqual(self.voices.load("robot"), robot)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.data)
        self.make("robot", reference="clip.wav", text=WORDS, gain_db=11)
        self.assertEqual(self.voices.load("robot"), robot, "from the folder the assistant runs in")
        self.make("robot", reference="clip.wav", text="")
        with self.assertRaises(VoiceError):
            self.voices.load("robot")

    def test_spellings_change_whole_words_for_the_voice_only(self):
        self.assertEqual(self.voices.spoken("Ana it is!"), "Ana it is!")
        self.folder.mkdir()
        path = self.folder / "spoken-spellings.json"
        path.write_text('{"Ana": "Ahna"}')
        self.assertEqual(
            self.voices.spoken("Ana it is! Points for Ana's team, not Anabel."),
            "Ahna it is! Points for Ahna's team, not Anabel.",
        )
        for unusable in ("not json", "[1]"):
            path.write_text(unusable)
            self.assertEqual(self.voices.spoken("Ana."), "Ana.")


class RequestTests(VoicesCase):
    """What Breeze TTS 2 is asked for each reply."""

    def requests(self, text, voice, style=None):
        calls = []
        runtime = SimpleNamespace(set_all_seeds=lambda seed: calls.append(("seed", seed)))
        templates = SimpleNamespace(
            select_template_name=lambda request: "template",
            get_template=lambda name: name,
            prepare_inputs=lambda *a, **kw: calls.append(("request", a[3][0], kw["guidance_scale"])),
        )
        modules = {
            BREEZE_INFER: SimpleNamespace(runtime=runtime, templates=templates),
            BREEZE_INFER + ".runtime": runtime,
            BREEZE_INFER + ".templates": templates,
        }
        engine = breeze.BreezeEngine.__new__(breeze.BreezeEngine)
        engine.active = engine._reference_cached = True
        engine.tokenizer = engine.codec = None
        engine.model = SimpleNamespace(depth_decoder=SimpleNamespace(parameters=lambda: []))
        engine.runtime = SimpleNamespace(iter_audio_chunks=lambda inputs, **kw: (chunk for chunk in ()))
        with mock.patch.dict(sys.modules, modules):
            list(engine.audio(text, threading.Event(), voice, style))
        return calls

    def test_a_described_voice_keeps_its_first_sentence_and_its_clip_in_a_style(self):
        voice = self.voices.load(DEFAULT)
        seed, (_, request, guidance) = self.requests("Hello there.", voice, "cheeky")
        self.assertEqual((seed, guidance), (("seed", 42), 4.0))
        self.assertEqual(request["instruction"], styles.instruction(voice["description"], "cheeky"))
        self.assertEqual((request["ref_audio_path"], request["ref_text"]), voice["reference"])

    def test_a_voice_that_is_a_clip_is_the_clip_alone_or_with_the_styles_words(self):
        voice = {"name": "robot", "description": None, "reference": ("clip.wav", WORDS), "gain_db": 11.0}
        _, (_, request, guidance) = self.requests("Beep.", voice)
        self.assertNotIn("instruction", request)
        self.assertEqual((request["ref_audio_path"], guidance), ("clip.wav", 1.0))
        _, (_, request, guidance) = self.requests("Beep.", voice, "whisper")
        self.assertEqual((request["instruction"], guidance), (styles.STYLES["whisper"], 4.0))

    def test_a_long_reply_is_split_shorter_beside_a_clip(self):
        text = " ".join(["The museum opens at ten and closes at six in the evening."] * 9)
        calls = self.requests(text, self.voices.load(DEFAULT))
        parts = [call[1]["text"] for call in calls if call[0] == "request"]
        self.assertEqual(parts, breeze.speech_parts(text, breeze.PART_CHARS_WITH_REFERENCE))
        self.assertGreater(len(parts), 1)
        self.assertEqual(" ".join(parts), text)


class WorkerTests(VoicesCase):
    def spoken(self, texts, voice=None):
        """What the worker's loop asks its engine for, and the statistics it answers with."""
        asked = []

        class Engine:
            active = True

            def activate(self):
                return {}

            def memory(self):
                return {}

            def audio(self, text, cancel, voice, style=None):
                asked.append((text, voice["name"], style))
                return (piece for piece in ())

        lines = [{"op": "activate", "id": "a"}]
        lines += [{"op": "speak", "id": "s", "text": text, "style": "sad"} for text in texts]
        commands = b"".join(json.dumps(line).encode() + b"\n" for line in lines)
        wire = io.StringIO()
        with mock.patch.object(worker.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(commands))):
            worker.serve(Engine, self.voices, wire, voice=voice)
        answers = [json.loads(line[len(worker.PREFIX) :]) for line in wire.getvalue().splitlines()]
        return asked[1:], [a["stats"]["voice"] for a in answers if "voice" in a.get("stats", ())]

    def test_the_voice_in_use_speaks_with_the_spellings(self):
        self.make("calm", description="A calm voice.")
        self.voices.use("calm")
        (self.folder / "spoken-spellings.json").write_text('{"Ana": "Ahna"}')
        self.assertEqual(self.spoken(["Hi Ana."]), ([("Hi Ahna.", "calm", "sad")], ["calm"]))

    def test_one_voice_given_always_speaks(self):
        self.make("calm", description="A calm voice.")
        self.voices.use("calm")
        given = load_voice(PACKAGE / DEFAULT)
        self.assertEqual(self.spoken(["Hi."], given), ([("Hi.", DEFAULT, "sad")], [DEFAULT]))

    def test_the_backend_starts_it_with_its_folders(self):
        config = Config(self.data)
        with mock.patch("assistant_server.models.require", return_value=Path("model")):
            command, environment = BreezeVoice(config=config).worker()
            fixed, _ = BreezeVoice(voice=PACKAGE / DEFAULT, resident=False, config=config).worker()
        start = ["-m", "assistant_server.tts.breeze.worker", "--model", "model", "--voices", str(self.folder)]
        self.assertEqual(command[1:], start + ["--resident"])
        self.assertEqual(fixed[1:], start + ["--voice", str(PACKAGE / DEFAULT)])
        work = self.data / "models/tts/breeze-work"
        self.assertEqual(environment["TORCHINDUCTOR_CACHE_DIR"], str(work / "inductor-cache"))
        with self.assertRaises(VoiceError):
            BreezeVoice(voice=self.folder / "nobody", config=config)
        moved = BreezeVoice(config=config, work=self.data / "caches", worker_log=self.data / "voice.log")
        self.assertEqual((moved.work, moved.worker_log), (self.data / "caches", self.data / "voice.log"))
        self.assertEqual(BreezeVoice(config=config).worker_log, work / "worker.log")


class CommandTests(VoicesCase):
    def run_command(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.dict(os.environ, ASSISTANT_SERVER_DATA=str(self.data)),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = command.main([str(arg) for arg in args])
        return code, out.getvalue(), err.getvalue()

    def clip(self):
        path = self.data / "clip.wav"
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(24000)
            out.writeframes(b"\1\0" * 2400)
        return path

    def test_add_a_voice_choose_it_and_list_them(self):
        clip = self.clip()
        self.assertEqual(self.run_command("add", "robot", clip, WORDS, "--gain", 11)[0], 0)
        voice = self.voices.load("robot")
        self.assertEqual((voice["description"], voice["gain_db"]), (None, 11.0))
        self.assertEqual(voice["reference"], (str(self.folder / "robot/reference.wav"), WORDS))
        self.assertIn("* young-velvet", self.run_command("list")[1])
        self.assertEqual(self.run_command("use", "robot")[0], 0)
        self.assertEqual(self.voices.current()["name"], "robot")
        self.make("broken", gain_db=40)
        listed = self.run_command("list")[1].splitlines()
        self.assertEqual([line.split()[0] for line in listed], ["broken", "*", "young-velvet"])
        self.assertIn("cannot be used", listed[0])
        self.assertIn("a clip (+11 dB)", listed[1])

    def test_a_voice_that_could_not_speak_is_not_added_nor_chosen(self):
        clip = self.clip()
        for args, said in (
            (("add", "robot", clip, " "), "needs a description or a reference clip"),
            (("add", "robot", clip, WORDS, "--gain", 40), "gain_db must be"),
            (("add", "robot", self.data / "none.wav", WORDS), "none.wav"),
            (("use", "nobody"), "nobody has no readable voice.json"),
        ):
            code, _, err = self.run_command(*args)
            self.assertEqual(code, 1, args)
            self.assertIn(said, err)
        self.assertFalse((self.folder / "robot").exists())
        self.assertFalse((self.folder / "active.json").exists())
        self.make("robot", description="Mine.")
        self.assertIn("exists: choose another name", self.run_command("add", "robot", clip, WORDS)[2])


if __name__ == "__main__":
    unittest.main()
