"""The expressive voice without its model: the styles, the voice that ships, the worker
protocol (a stand-in engine in a real worker process), the GPU handoff, what the planner is
told, the download entry, and vocal events kept out of what is shown."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest import mock
import wave

import numpy as np

from assistant_server import Assistant, models
from assistant_server.config import Config
from assistant_server.devices.local import EventPrinter
from assistant_server.planner import contract
from assistant_server.planner.actions import CATALOG
from assistant_server.tts import TTS, styles
from assistant_server.tts.breeze import DEFAULT_VOICE, BreezeVoice
from assistant_server.tts.breeze import __main__ as command

# A stand-in engine, run by the real worker loop in a real process: 24 kHz audio whose
# length says which style it was asked for.
FAKE_WORKER = textwrap.dedent(
    """
    import sys
    import time
    import numpy as np
    from assistant_server.tts.breeze.worker import serve

    LOAD_S = 0

    class Engine:
        active = False

        def __init__(self):
            time.sleep(LOAD_S)

        def activate(self):
            self.active = True
            return {"activate_ms": 1.0}

        def park(self):
            return {"park_ms": 1.0}

        def memory(self):
            return {"reserved_mib": 0.0}

        def persona(self):
            return {"name": "stand-in", "description": "A voice.", "reference": None, "gain_db": 0.0}

        def audio(self, text, cancel, style=None):
            seconds = 0.5 if style is None else 1.0
            for _ in range(2):
                yield (0.1 * np.sin(np.arange(int(12000 * seconds)) / 10)).astype(np.float32)

    wire, sys.stdout = sys.stdout, sys.stderr
    serve(Engine, wire)
    """
)


class StandInVoice(BreezeVoice):
    load_s = 0

    def worker(self):
        work = Path(self.work)
        program = FAKE_WORKER.replace("LOAD_S = 0", "LOAD_S = %g" % self.load_s)
        return [sys.executable, "-c", program], work, self.environment(), work / "worker.log"


class Recognisers:
    """The recognisers' side of the GPU handoff, recording what the voice asks."""

    def __init__(self):
        self.calls = []
        self.backend = None

    def set_speech_backend(self, speech, offload_aux=True, overlap=False):
        self.backend = speech
        self.calls.append(("backend", offload_aux, overlap))

    @contextmanager
    def speech_lease(self, owner, cancel):
        self.calls.append(("lease", owner))
        try:
            self.backend.activate(cancel)
            yield
        finally:
            self.backend.park()
            self.calls.append(("released", owner))


class StylesTests(unittest.TestCase):
    def test_a_style_keeps_who_speaks_and_changes_how(self):
        base = "A young woman with a warm voice. Relaxed and playful."
        self.assertEqual(styles.instruction(base, None), base)
        self.assertEqual(styles.instruction(base, "normal"), base)
        self.assertEqual(
            styles.instruction(base, "whisper"),
            "A young woman with a warm voice. " + styles.STYLES["whisper"],
        )
        self.assertEqual(
            styles.request_fields(None, None, ("clip.wav", "Hi.")),
            {"ref_audio_path": "clip.wav", "ref_text": "Hi."},
        )

    def test_vocal_events_are_not_read_out_or_shown(self):
        self.assertEqual(styles.strip_vocal_events("Oh (laugh) that is  good. (sigh)"), "Oh that is good.")
        lines = []
        EventPrinter(lines.append)({"event": "reply.started", "text": "Sure! (laugh) Done."})
        self.assertEqual(lines, ["assistant: Sure! Done."])
        self.assertEqual(Assistant(planner=False, tts=False).unstyled("Hm (cough) yes."), "Hm yes.")

    def test_the_voice_that_ships_is_young_velvet_with_its_clip(self):
        voice = styles.load_voice(DEFAULT_VOICE)
        self.assertEqual(voice["name"], "young-velvet")
        self.assertTrue(voice["description"].startswith("A young adult American woman in her mid-twenties"))
        clip, words = voice["reference"]
        self.assertTrue(words.startswith("Good evening. The kitchen timer has two minutes left"))
        with wave.open(clip) as audio:
            self.assertEqual(
                (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()), (1, 2, 24000)
            )
            self.assertEqual(audio.getnframes(), 314880)
        notice = (DEFAULT_VOICE / "NOTICE.md").read_text()
        self.assertIn("is not MIT", notice)
        self.assertIn("research and non-commercial", notice)

    def test_a_voice_needs_a_description_or_a_clip_and_a_sane_gain(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "voice.json").write_text("{}")
            with self.assertRaises(ValueError):
                styles.load_voice(folder)
            (folder / "voice.json").write_text(json.dumps({"description": "A calm voice.", "gain_db": 40}))
            with self.assertRaises(ValueError):
                styles.load_voice(folder)
            (folder / "voice.json").write_text(json.dumps({"description": "A  calm voice."}))
            self.assertEqual(styles.load_voice(folder)["description"], "A calm voice.")


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.voices = CATALOG.voices
        self.addCleanup(setattr, CATALOG, "voices", self.voices)

    def test_a_voice_with_styles_lets_the_planner_choose_one(self):
        CATALOG.voices = ("normal",)
        self.assertEqual(contract.voice_note(), "")

        class Styled:
            styles = True

            def chunks(self, text, cancel, **options):
                yield np.zeros(160, dtype=np.int16)

        Assistant(planner=False, tts=Styled())
        self.assertEqual(CATALOG.voices, styles.VOICES)
        self.assertEqual(CATALOG.plan_schema(set())["properties"]["voice"]["enum"], list(styles.VOICES))
        note = contract.voice_note()
        self.assertIn("Set voice to the delivery of the whole reply: normal, excited, cheeky", note)
        self.assertIn("(laugh), (sigh), (clears throat), (cough): at most two per reply", note)

    def test_a_voice_without_styles_changes_nothing(self):
        CATALOG.voices = ("normal",)
        Assistant(planner=False, tts=object())
        self.assertEqual(CATALOG.voices, ("normal",))

    def test_choices_an_integration_set_are_kept(self):
        class Styled:
            styles = True

        CATALOG.voices = ("normal", "calm")
        Assistant(planner=False, tts=Styled())
        self.assertEqual(CATALOG.voices, ("normal", "calm"))


class WorkerTests(unittest.TestCase):
    def voice(self, recognisers=None):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        events = []
        voice = StandInVoice(log=lambda event, **fields: events.append((event, fields)))
        voice.work = work.name
        self.addCleanup(voice.close)
        if recognisers is not None:
            voice.share_gpu(recognisers)
        return voice, events

    def test_it_speaks_int16_at_16_khz_in_the_style_asked(self):
        voice, events = self.voice()
        self.assertIsInstance(voice, TTS)
        plain = np.concatenate(list(voice.chunks("Hello.", threading.Event())))
        styled = np.concatenate(list(voice.chunks("Hello.", threading.Event(), style="cheeky")))
        self.assertEqual(plain.dtype, np.int16)
        # 2 x 6000 samples at 24 kHz -> 8000 at 16 kHz; a style made it twice as long here.
        self.assertEqual((len(plain), len(styled)), (8000, 16000))
        self.assertLessEqual(int(np.abs(plain.astype(np.int32)).max()), 16384)
        generated = [fields for event, fields in events if event == "tts.breeze.generated"]
        self.assertEqual([g["voice"] for g in generated], ["stand-in", "stand-in"])
        self.assertEqual([e for e, _ in events].count("tts.breeze.active"), 1, "alone: activated once")

    def test_beside_the_recognisers_it_speaks_inside_their_lease(self):
        recognisers = Recognisers()
        voice, events = self.voice(recognisers)
        list(voice.chunks("Hi.", threading.Event(), owner="turn-1"))
        self.assertEqual(
            recognisers.calls, [("backend", False, True), ("lease", "turn-1"), ("released", "turn-1")]
        )
        self.assertIn("tts.breeze.parked", [e for e, _ in events])

    def test_a_cancelled_reply_stops(self):
        voice, events = self.voice()
        cancel = threading.Event()
        for _ in voice.chunks("A long reply.", cancel, style="dramatic"):
            cancel.set()
        # The worker is still usable afterwards.
        self.assertEqual(len(np.concatenate(list(voice.chunks("Again.", threading.Event())))), 8000)

    def test_alone_on_the_gpu_a_worker_that_died_between_replies_is_replaced(self):
        voice, events = self.voice()
        list(voice.chunks("Hello.", threading.Event()))
        voice.process.kill()
        voice.process.wait()
        self.assertEqual(len(np.concatenate(list(voice.chunks("Again.", threading.Event())))), 8000)

    def test_a_reply_cancelled_while_the_voice_loads_leaves_it_loading(self):
        recognisers = Recognisers()
        voice, events = self.voice(recognisers)
        voice.load_s = 1.5
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        started = time.monotonic()
        self.assertEqual(list(voice.chunks("Hello.", cancel, owner="turn-1")), [])
        self.assertLess(time.monotonic() - started, 1.2, "the next request does not wait for the load")
        self.assertEqual(recognisers.calls[-1], ("released", "turn-1"))
        loading = voice.process
        spoken = np.concatenate(list(voice.chunks("Again.", threading.Event(), owner="turn-2")))
        self.assertEqual(len(spoken), 8000)
        self.assertIs(voice.process, loading, "one load")

    def test_a_voice_that_leaves_the_gpu_does_not_load_beside_the_recognisers(self):
        voice, events = self.voice(Recognisers())
        voice.resident, voice.load_s = False, 5
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        self.assertEqual(list(voice.chunks("Hello.", cancel, owner="turn-1")), [])
        self.assertIsNone(voice.process)

    def test_too_long_a_text_is_refused_and_the_worker_lives(self):
        voice, events = self.voice()
        list(voice.chunks("Hello.", threading.Event()))
        worker = voice.process
        for text in ("", "a " * 801):
            with self.assertRaisesRegex(ValueError, "1 to 1600 characters"):
                list(voice.chunks(text, threading.Event()))
        self.assertIs(voice.process, worker)
        self.assertIsNone(worker.poll())


class CommandTests(unittest.TestCase):
    def test_a_missing_voice_says_what_to_run_without_a_traceback(self):
        data = tempfile.TemporaryDirectory()
        self.addCleanup(data.cleanup)
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.dict("os.environ", {"ASSISTANT_SERVER_DATA": data.name}),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            self.assertEqual(command.main(["say", "Hello."]), 1)
        self.assertIn("python -m assistant_server.models download --only voice", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_say_writes_the_file_and_says_where_in_any_style_normal_included(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)

        def voice(voice=None, resident=True):
            made = StandInVoice(voice=voice, resident=resident)
            made.work = work.name
            return made

        target = Path(work.name) / "hello.wav"
        out = io.StringIO()
        with mock.patch("assistant_server.tts.breeze.BreezeVoice", voice), redirect_stdout(out):
            self.assertEqual(command.main(["say", "Hello.", "--style", "normal", "--out", str(target)]), 0)
        with wave.open(str(target)) as written:
            self.assertEqual((written.getframerate(), written.getnframes()), (16000, 8000))
        self.assertIn("wrote %s: play it with any audio player" % target, out.getvalue())


class DownloadTests(unittest.TestCase):
    def test_the_weights_are_pinned(self):
        model = models.MODELS["voice"]
        self.assertEqual(model.revision, "3e28c5151381a722f1d8661b4118c298caa77aa4")
        self.assertIn("non-commercial", model.licence)
        names = {f.path for f in model.files}
        self.assertTrue(
            {"LICENSE", "audio_tokenizer/model.safetensors", "model-00002-of-00002.safetensors"} <= names
        )
        self.assertTrue(all(len(f.sha256) == 64 and f.bytes > 0 for f in model.files))
        self.assertEqual(round(model.size / 1e9, 2), 7.68)
        config = Config(Path("/tmp/data"))
        self.assertEqual(model.folder(config), Path("/tmp/data/models/tts/breeze-tts-2"))


if __name__ == "__main__":
    unittest.main()
