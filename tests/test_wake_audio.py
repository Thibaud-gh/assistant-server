"""The wake word's own audio (TurnEngine.wake_audio): the capture a wake word opens does not
hold the wake word, so a device may send it beside the turn. Its speech counts as the
request's first speech for the speaker's name, so a one-word request ("no") can be named."""

import os
import threading
import unittest
from unittest.mock import patch

import numpy as np

from assistant_server import voice_profile as vp
from assistant_server.endpoint import SpeechEndpoint
from assistant_server.endpoint.device import ScoreStream
from assistant_server.session import DeviceSession
from placed_speech import heard as handed_on, place
from assistant_server.testing import QUIET, Endpoint, Recogniser, Rules, ScriptedAssistant, speech, wait

RATE = 16000
ANN = {"id": "a", "name": "Ann", "vector": np.array([1.0, 0.0], dtype=np.float32)}
BEA = {"id": "b", "name": "Bea", "vector": np.array([0.0, 1.0], dtype=np.float32)}


class Vad:
    """The CPU detector stand-in: a 512-sample block louder than 1000 RMS is speech."""

    def __init__(self, hears=True):
        self.hears = hears
        self.pending = np.empty(0, dtype=np.int16)
        self.samples = 0

    def feed(self, pcm):
        self.pending = np.concatenate([self.pending, np.asarray(pcm, dtype=np.int16).reshape(-1)])
        out = []
        while len(self.pending) >= 512:
            block, self.pending = self.pending[:512], self.pending[512:]
            self.samples += 512
            loud = float(np.sqrt(np.mean(block.astype(np.float64) ** 2))) >= 1000
            out.append((self.samples, 0.95 if loud and self.hears else 0.02))
        return out


class Models:
    """Positive audio is Ann's voice, negative audio Bea's (by the mean of the piece)."""

    def __init__(self, hears=True):
        self.hears = hears
        self.embedded = []

    def vad_stream(self):
        return Vad(self.hears)

    def end(self, pcm):
        return 0.9, 1.0

    def speaker(self, pcm):
        self.embedded.append(len(pcm))
        vector = ANN["vector"] if float(np.mean(pcm)) > 0 else BEA["vector"]
        return vector.copy(), 1.0


def voice(person, seconds):
    level = 1000 if person is ANN else -1000
    return [np.full(512, level, dtype=np.int16) for _ in range(int(seconds * RATE / 512))]


def wake_clip(person, seconds=0.5, before_s=0.3):
    """A moment of quiet, then the wake word said by `person`."""
    level = 1000 if person is ANN else -1000
    return np.concatenate(
        [np.zeros(int(before_s * RATE), dtype=np.int16), np.full(int(seconds * RATE), level, dtype=np.int16)]
    )


class NamingTests(unittest.TestCase):
    def endpoint(self, models=None, **options):
        models = models or Models()
        rows = []
        endpoint = SpeechEndpoint(
            models,
            lambda kind, data: None,
            trace=rows.append,
            people=[ANN, BEA],
            detector=ScoreStream(),
            **options,
        )
        self.addCleanup(endpoint.close)
        return endpoint, models, rows

    def say(self, endpoint, pieces, gap=0):
        placed = place(endpoint, pieces, gap)
        endpoint.request_voice += placed
        endpoint.own_voice += placed
        endpoint._name_speaker()

    def named(self, rows):
        return [row for row in rows if row["kind"] == "speaker_named"]

    def test_a_one_word_request_is_named_with_the_wake_word_in_front(self):
        # "No." alone is too short to name.
        endpoint, models, rows = self.endpoint()
        self.say(endpoint, voice(ANN, 0.3))
        self.assertIsNone(endpoint.speaker())
        self.assertEqual(models.embedded, [])
        # With the wake word's speech first it reaches NAMING_TURN.
        endpoint, models, rows = self.endpoint()
        endpoint._wake(wake_clip(ANN))
        self.say(endpoint, voice(ANN, 0.3))
        self.assertEqual(endpoint.speaker()["id"], "a")
        wake = 15 * 512  # the voiced blocks of the word; the quiet before it is not speech
        self.assertEqual(models.embedded, [wake + 9 * 512])
        self.assertEqual(self.named(rows)[-1]["wake_samples"], wake)
        self.assertEqual(self.named(rows)[-1]["voice_samples"], wake + 9 * 512)
        self.assertGreaterEqual(models.embedded[0], vp.NAMING_TURN)

    def test_the_wake_word_is_the_first_speech_of_the_naming_length(self):
        endpoint, models, rows = self.endpoint()
        endpoint._wake(wake_clip(BEA))
        # Bea's wake word, then Ann for longer than the naming length: Bea's speech is in
        # the first NAMING_SAMPLES, the end of Ann's is not.
        self.say(endpoint, voice(ANN, vp.SCORE_LONGEST_S + 1))
        self.assertEqual(models.embedded, [vp.NAMING_SAMPLES])
        self.assertEqual(self.named(rows)[-1]["wake_samples"], 15 * 512)

    def test_its_speech_is_chosen_as_the_request_s_own_is(self):
        # A voice the CPU detector misses is still speech when clearly louder than the quiet.
        endpoint, models, rows = self.endpoint(Models(hears=False))
        endpoint._wake(wake_clip(ANN))
        self.assertEqual(len(endpoint.wake_voice), 15 * 512)
        # A clip with no speech in it adds nothing.
        endpoint, models, rows = self.endpoint()
        endpoint._wake(np.zeros(RATE, dtype=np.int16))
        self.assertEqual(len(endpoint.wake_voice), 0)
        self.say(endpoint, voice(ANN, 0.3))
        self.assertIsNone(endpoint.speaker())

    def test_a_clip_that_comes_after_the_name_was_asked_asks_again_at_once(self):
        endpoint, models, rows = self.endpoint()
        self.say(endpoint, voice(ANN, 0.3))
        self.assertIsNone(endpoint.speaker())
        shown = []
        endpoint.callback = lambda kind, data: shown.append((kind, data))
        endpoint._wake(wake_clip(ANN))
        self.assertEqual(endpoint.speaker()["id"], "a")
        self.assertEqual(shown, [("speaker", {"id": "a", "name": "Ann"})])
        # The same speech is not embedded again at the next proposal.
        endpoint._name_speaker()
        self.assertEqual(len(models.embedded), 1)

    def test_a_clip_before_any_proposal_waits_for_it(self):
        endpoint, models, rows = self.endpoint()
        endpoint._wake(wake_clip(ANN))
        self.assertEqual(models.embedded, [])
        self.assertIsNone(endpoint.speaker())

    def test_a_capture_that_inherited_speech_ignores_it(self):
        endpoint, models, rows = self.endpoint(heard=handed_on(voice(BEA, 2.0)), who=BEA)
        endpoint._wake(wake_clip(ANN))
        self.assertIsNone(endpoint.wake_voice)
        self.assertEqual(rows[-1]["kind"], "wake_audio_ignored")
        endpoint.own_voice = place(endpoint, voice(ANN, 0.3))
        endpoint._name_speaker()
        self.assertEqual(models.embedded, [])

    def test_only_the_first_clip_counts(self):
        endpoint, models, rows = self.endpoint()
        endpoint._wake(wake_clip(ANN))
        endpoint._wake(wake_clip(BEA, 2.0))
        self.assertEqual(len(endpoint.wake_voice), 15 * 512)

    def test_where_the_device_located_the_word_the_whole_word_is_its_speech(self):
        class Blind(Models):
            streams = 0

            def vad_stream(self):
                Blind.streams += 1
                return super().vad_stream()

        # "No." (about 0.25 s) after a 0.6 s wake word the device located at 0.3 s.
        endpoint, models, rows = self.endpoint(Blind())
        endpoint._wake(wake_clip(ANN, 0.6), 4800)
        self.assertEqual(len(endpoint.wake_voice), 9600)
        self.assertEqual((rows[-1]["speech_from"], rows[-1]["wake_samples"]), (4800, 9600))
        self.assertEqual(Blind.streams, 1, "only the endpoint's own detector: no detection of the clip")
        self.say(endpoint, voice(ANN, 0.25))
        self.assertEqual(endpoint.speaker()["id"], "a")
        self.assertEqual(self.named(rows)[-1]["voice_samples"], 9600 + 7 * 512)
        self.assertEqual(self.named(rows)[-1]["wake_samples"], 9600)

    def test_a_location_outside_the_clip_counts_as_none(self):
        for wrong in (-1, 14400, 99999, "4800", 4800.0, True):
            endpoint, models, rows = self.endpoint()
            endpoint._wake(wake_clip(ANN, 0.6), wrong)
            self.assertEqual(rows[-1]["speech_from"], None)
            self.assertEqual(rows[-1]["speech_from_given"], wrong)
            # The detector's selection, as without a location.
            self.assertEqual(rows[-1]["wake_samples"], 18 * 512)

    def test_it_reaches_the_endpoint_through_its_queue(self):
        endpoint, models, rows = self.endpoint()
        endpoint.wake_audio(wake_clip(ANN))
        self.assertTrue(wait(lambda: endpoint.wake_voice is not None))
        self.assertEqual(rows[-1]["kind"], "wake_audio")
        self.assertEqual(rows[-1]["wake_samples"], 15 * 512)


class ReferenceTests(unittest.TestCase):
    """The in-turn reference (the first words' voice, for the resume voice check)."""

    def endpoint(self):
        models, rows = Models(), []
        endpoint = SpeechEndpoint(models, lambda kind, data: None, trace=rows.append, detector=ScoreStream())
        self.addCleanup(endpoint.close)
        return endpoint, models, rows

    def first_words(self, endpoint, pieces, gap=0):
        endpoint.initial_voice = place(endpoint, pieces, gap)

    def test_a_one_word_request_has_a_reference_with_the_wake_word_in_front(self):
        endpoint, models, rows = self.endpoint()
        self.first_words(endpoint, voice(ANN, 0.2))
        endpoint._endpoint(RATE, "desktop")
        self.assertIsNone(endpoint.speaker_reference())
        self.assertIn("speaker_reference_unknown", [row["kind"] for row in rows])
        endpoint, models, rows = self.endpoint()
        endpoint._wake(wake_clip(ANN))
        self.first_words(endpoint, voice(ANN, 0.2))
        endpoint._endpoint(RATE, "desktop")
        self.assertIsNotNone(endpoint.speaker_reference())
        made = [row for row in rows if row["kind"] == "speaker_reference"]
        self.assertEqual(made[0]["voice_samples"], 15 * 512 + 6 * 512)
        self.assertEqual(made[0]["wake_samples"], 15 * 512)
        self.assertEqual(endpoint.reference_samples, 21 * 512)

    def test_a_wake_word_that_comes_after_the_first_proposal_still_makes_one(self):
        endpoint, models, rows = self.endpoint()
        self.first_words(endpoint, voice(ANN, 0.2))
        endpoint._endpoint(RATE, "desktop")
        self.assertIsNone(endpoint.speaker_reference())
        endpoint._wake(wake_clip(ANN))
        self.assertIsNotNone(endpoint.speaker_reference())
        self.assertEqual(endpoint.reference_samples, 21 * 512)

    def test_a_reference_already_made_is_kept(self):
        endpoint, models, rows = self.endpoint()
        self.first_words(endpoint, voice(BEA, 1.0))
        endpoint._endpoint(RATE, "desktop")
        endpoint._wake(wake_clip(ANN))
        self.assertEqual(models.embedded, [31 * 512])
        self.assertEqual(endpoint.reference_samples, 31 * 512)


class Taker(Endpoint):
    """The testing endpoint, keeping the wake audio it is given."""

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.inherited = bool(options.get("heard")) or options.get("who") is not None
        self.wake = []

    def wake_audio(self, pcm, speech_from=None):
        self.wake.append(len(pcm))
        self.speech_from = speech_from


class EngineTests(unittest.TestCase):
    def make(self, listen_ms=3000, asr=None, **environ):
        Endpoint.made = []
        self.assistant = ScriptedAssistant(listen_ms, 10)
        self.logged = []
        with patch.dict(os.environ, environ):
            self.session = DeviceSession(
                self.assistant,
                play=lambda pcm: None,
                asr=asr or Recogniser(["No.", "And tomorrow?"]),
                endpoint=(Taker, Rules),
                log=lambda event, **fields: self.logged.append((event, fields)),
                output_latency_s=0.05,
            )
        self.engine = self.session.engine
        self.addCleanup(self.session.close)

    def lines(self, name):
        return [fields for event, fields in self.logged if event == name]

    def test_the_capture_its_wake_word_opened_takes_it(self):
        self.make()
        turn = self.session.start_turn("wake_word")
        self.session.wake_audio(turn, wake_clip(ANN))
        self.session.idle()
        self.assertEqual(Endpoint.made[-1].wake, [len(wake_clip(ANN))])
        self.assertEqual(
            self.lines("wake_audio.given"),
            [{"session": turn, "samples": 12800, "speech_from": None, "uses": ["naming"]}],
        )

    def test_an_unknown_or_ended_turn_drops_it(self):
        self.make(listen_ms=0)
        self.session.wake_audio("nobody", wake_clip(ANN))
        turn = self.session.start_turn("wake_word")
        self.session.feed(speech(30))
        self.session.feed(speech(12, QUIET))
        self.session.idle()
        self.assertTrue(wait(self.assistant.turns[0].finished.is_set), self.logged)
        self.assertTrue(wait(lambda: self.engine.session is None))
        self.session.wake_audio(turn, wake_clip(ANN))
        self.session.idle()
        self.assertEqual(Endpoint.made[-1].wake, [])
        self.assertEqual(
            [(line["session"], line["reason"]) for line in self.lines("wake_audio.dropped")],
            [("nobody", "unknown_turn"), (turn, "turn_over")],
        )

    def test_a_follow_up_capture_never_takes_it(self):
        self.make()
        self.session.start_turn("wake_word")
        self.session.feed(speech(30))
        self.session.feed(speech(12, QUIET))
        self.session.idle()
        first = self.assistant.turns[0]
        self.assertTrue(wait(first.finished.is_set), self.logged)
        self.assertTrue(wait(lambda: self.engine.interactive_waiting))
        self.assertTrue(wait(lambda: not self.engine.reply_audible()))
        self.session.feed(speech(20))
        self.session.idle()
        self.assertTrue(wait(lambda: len(self.assistant.turns) == 2), self.logged)
        second = self.assistant.turns[1].owner
        self.session.wake_audio(second, wake_clip(ANN))
        self.session.idle()
        self.assertEqual([e.wake for e in Endpoint.made], [[], [], []])
        self.assertEqual(self.lines("wake_audio.dropped")[-1]["reason"], "handoff")

    def test_the_device_s_location_of_the_word_is_passed_on(self):
        self.make()
        turn = self.session.start_turn("wake_word")
        self.session.wake_audio(turn, wake_clip(ANN), 4800)
        self.session.idle()
        self.assertEqual(Endpoint.made[-1].speech_from, 4800)
        self.assertEqual(self.lines("wake_audio.given")[-1]["speech_from"], 4800)

    def test_with_naming_off_the_endpoint_is_not_given_it(self):
        self.make(ASSISTANT_SERVER_WAKE_AUDIO_NAMING="0")
        turn = self.session.start_turn("wake_word")
        self.session.wake_audio(turn, wake_clip(ANN))
        self.session.idle()
        self.assertEqual(Endpoint.made[-1].wake, [])
        self.assertEqual(self.lines("wake_audio.given")[-1]["uses"], [])


from assistant_server import text_norm
from assistant_server.asr.recognisers import AudioTurn, Recognisers
from assistant_server.testing import AsrTurn


class Named(unittest.TestCase):
    """With "computer" as the assistant's spoken name."""

    def setUp(self):
        before = text_norm.WAKE_WORDS
        text_norm.set_wake_words(("computer",))
        self.addCleanup(text_norm.set_wake_words, before)


class LeadInTextTests(Named):
    def test_a_wake_word_first_is_removed(self):
        strip = text_norm.strip_lead_in
        self.assertEqual(strip("Computer, no."), "No.")
        self.assertEqual(strip("computer no"), "No")
        self.assertEqual(strip(" Computer! Stop."), "Stop.")
        self.assertEqual(strip("Computer, tell me about the computer."), "Tell me about the computer.")

    def test_nothing_of_the_request_is_ever_lost(self):
        strip = text_norm.strip_lead_in
        # A hearing that starts otherwise is left whole; the rules ignore the wake word.
        self.assertEqual(strip("So, computer, what time is it?"), "So, computer, what time is it?")
        self.assertEqual(strip("Hey computer. Stop."), "Hey computer. Stop.")
        # The wake word heard without its first word: still all there.
        self.assertEqual(strip("What can computer do?"), "What can computer do?")

    def test_a_request_that_is_only_the_wake_word_is_empty(self):
        for text in ("Computer.", "computer", "Computer!", ""):
            self.assertEqual(text_norm.strip_lead_in(text), "")

    def test_a_hearing_without_the_wake_word_in_front_is_unchanged(self):
        strip = text_norm.strip_lead_in
        self.assertEqual(strip("No."), "No.")
        self.assertEqual(strip("Computers, no."), "Computers, no.")
        self.assertEqual(strip("Turn off the computer."), "Turn off the computer.")
        text_norm.set_wake_words(())
        self.assertEqual(strip("Computer, no."), "Computer, no.")


class Hearer:
    """A main recogniser that writes the wake word when it hears audio before the request."""

    def __init__(self, stream, said="Computer, no.", own="No."):
        self.stream, self.said, self.own = stream, said, own
        self.heard, self.asked = [], []

    def transcribe(self, audio):
        self.heard.append(len(audio))
        return {"text": self.said if len(audio) > self.stream else self.own, "total_ms": 1.0}

    def transcribe_prefix(self, audio, previous, index, cancel):
        return self.transcribe(audio)

    def hypotheses(self, audio, text):
        self.asked.append((len(audio), text))
        return {"asr_confidence": 0.9}


class RecognitionTests(Named):
    def hear(self, model, lead=None, name="qwen"):
        turn = AudioTurn("t")
        turn.feed(np.zeros(2 * RATE, dtype=np.int16))
        if lead is not None:
            turn.lead_in(lead)
        turn.finish()
        text = Recognisers._periodic(turn, model, lambda text, **kw: None, name, "qwen")
        return text, turn

    def test_the_main_recogniser_hears_the_wake_word_in_front_and_the_text_loses_it(self):
        model = Hearer(2 * RATE)
        text, turn = self.hear(model, wake_clip(ANN))
        self.assertEqual(text, "No.")
        self.assertEqual(model.heard, [2 * RATE + 12800])
        self.assertEqual(turn.final_extra["lead_in_text"], "Computer, no.")
        self.assertEqual(turn.final_extra["lead_in_samples"], 12800)
        # Its confidence is still that of the request's own audio and text.
        self.assertEqual(model.asked, [(2 * RATE, "No.")])

    def test_a_request_that_is_only_the_wake_word_stays_empty(self):
        text, turn = self.hear(Hearer(2 * RATE, said="Computer.", own=""), wake_clip(ANN))
        self.assertEqual(text, "")

    def test_the_second_recogniser_never_hears_it(self):
        model = Hearer(2 * RATE)
        text, turn = self.hear(model, wake_clip(ANN), name="nemotron")
        self.assertEqual((text, model.heard), ("No.", [2 * RATE]))

    def test_positions_stay_the_request_s_own_and_a_hearing_before_it_came_is_without_it(self):
        model = Hearer(2 * RATE)
        turn = AudioTurn("t")
        turn.feed(np.zeros(2 * RATE, dtype=np.int16))
        rows = []
        worker = threading.Thread(
            target=Recognisers._periodic,
            args=(turn, model, lambda text, **kw: rows.append((text, kw)), "qwen", "qwen"),
        )
        worker.start()
        self.assertTrue(wait(lambda: len(rows) == 1))
        turn.lead_in(wake_clip(ANN))
        turn.feed(np.zeros(RATE, dtype=np.int16))
        self.assertTrue(wait(lambda: len(rows) == 2))
        turn.finish()
        worker.join(5)
        self.assertEqual(
            rows[0], ("No.", {"compute_ms": 1.0, "endpoint_revision": 0, "audio_samples": 2 * RATE})
        )
        text, extra = rows[1]
        self.assertEqual(text, "No.")
        self.assertEqual(extra["audio_samples"], 3 * RATE)
        self.assertEqual((extra["lead_in_samples"], extra["lead_in_text"]), (12800, "Computer, no."))
        self.assertEqual(model.heard[:2], [2 * RATE, 3 * RATE + 12800])

    def test_without_it_nothing_changes(self):
        model = Hearer(2 * RATE)
        text, turn = self.hear(model)
        self.assertEqual((text, model.heard), ("No.", [2 * RATE]))
        self.assertNotIn("lead_in_text", turn.final_extra)


class LeadTaker(AsrTurn):
    def lead_in(self, pcm):
        self.lead = len(pcm)
        return True


class LeadRecogniser(Recogniser):
    def begin(self, owner, publish, complete):
        text = self.texts.pop(0) if self.texts else ""
        turn = self.turns[owner] = LeadTaker(owner, publish, complete, text)
        return turn


class EngineRecognitionTests(unittest.TestCase):
    make, lines = EngineTests.make, EngineTests.lines

    def given(self, **environ):
        self.asr = LeadRecogniser(["No."])
        self.make(asr=self.asr, **environ)
        turn = self.session.start_turn("wake_word")
        self.session.wake_audio(turn, wake_clip(ANN))
        self.session.idle()
        return self.asr.turns[turn]

    def test_by_default_the_recogniser_is_not_given_it(self):
        with patch.dict(os.environ):
            os.environ.pop("ASSISTANT_SERVER_WAKE_AUDIO_RECOGNITION", None)
            self.assertFalse(hasattr(self.given(), "lead"))
        self.assertEqual(self.lines("wake_audio.given")[-1]["uses"], ["naming"])
        self.assertEqual(Endpoint.made[-1].wake, [12800])

    def test_with_recognition_on_the_main_recogniser_is_given_it(self):
        self.assertEqual(self.given(ASSISTANT_SERVER_WAKE_AUDIO_RECOGNITION="1").lead, 12800)
        self.assertEqual(self.lines("wake_audio.given")[-1]["uses"], ["naming", "recognition"])

    def test_only_1_turns_it_on(self):
        for value in ("0", "", "yes", "true"):
            self.assertFalse(hasattr(self.given(ASSISTANT_SERVER_WAKE_AUDIO_RECOGNITION=value), "lead"))

    def test_with_both_off_nothing_takes_it(self):
        turn = self.given(ASSISTANT_SERVER_WAKE_AUDIO_NAMING="0")
        self.assertFalse(hasattr(turn, "lead"))
        self.assertEqual(Endpoint.made[-1].wake, [])


if __name__ == "__main__":
    unittest.main()
