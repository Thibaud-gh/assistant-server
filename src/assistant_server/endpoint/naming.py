"""Whose voice is heard in a capture: its name, and whether new speech is the same person's.

`Naming` keeps which chunks of the capture are speech and asks the speaker model about them:

- the request is named from the first of its own speech, at every proposed end of speech until
  there is enough (`ended`), with the wake word's speech first when it has come (`wake`);
- a vector of its first words is the reference new speech is compared with (`compare`), beside
  the enrolled voices and the assistant's own;
- each second of it is named too: two people in one capture is people talking to each other.

It runs on the endpoint's thread (speech.SpeechEndpoint, which gives it the chunks); what other
threads read (`speaker`, `speaker_reference`) is under `lock`. Scores are explained in
voice_profile.
"""

from dataclasses import dataclass
import threading

import numpy as np

from .. import voice_profile

RATE = 16000
# The in-turn reference: a speaker vector of the request's first words, from at most this
# much of its speech.
REFERENCE_SAMPLES = 4 * RATE


def _vector(value):
    return None if value is None else np.asarray(value, dtype=np.float32).copy()


@dataclass
class Match:
    """How a stretch of speech compares with the voices known (Naming.compare). The scores are
    adjusted for how much speech they were made from (voice_profile.adjusted), so the resume
    rule's thresholds hold for a one-word continuation as for a sentence; the raw ones are for
    the trace, and for later studies of the rule."""

    similarity: float  # the better of the two:
    in_turn: float | None  # against the request's first words
    profile: float | None  # against the enrolled voices that count here
    people: dict  # against every named voice: {id: score}
    raw_similarity: float
    raw_in_turn: float | None
    raw_profile: float | None
    raw_people: dict
    reference_people: dict | None  # the first words against each named voice, raw
    reference_samples: int | None  # how much speech the first words' vector was made from
    assistant: float | None  # raw, against the assistant's own voice
    assistant_heard: float | None  # and against it as the device's microphones hear it
    samples: int  # the speech scored
    span_samples: int  # the audio the speaker model was given: that speech and its pauses
    compute_ms: float


class Naming:
    def __init__(
        self,
        models,
        rules,
        record,
        announce,
        *,
        people=None,
        profile=None,
        any_speaker=False,
        recent=None,
        reference=None,
        reference_samples=None,
        who=None,
        heard=None,
        assistant=None,
        assistant_heard=None,
    ):
        """`record(kind, **values)`: a row of the trace; `announce(who)`: the name changed. The
        rest: SpeechEndpoint's options of those names."""
        self.models, self.rules, self.record, self.announce = models, rules, record, announce
        self.audio = None
        # Named voices (voice_profile.identify). `who` is the person this turn's
        # voice sample was recognised as, carried over with an inherited sample.
        self.people = list(people or [])
        self.who = who
        # This capture follows another one's speech (a follow-up or a barge-in): it is
        # named from its own voice only (_name_follow_up).
        self.inherited = bool(heard) or who is not None
        self.inherited_who = who
        # What the same voice said just before in the conversation (`heard`: the
        # voice_profile.Speech the turn before handed on), handed on again with this
        # request's own speech to the turn that follows (heard()).
        self.heard_before = heard if heard else None
        # The person named in the request just before (a minute at most): a request
        # too short to name by itself ("Who am I?") may take that name when its
        # voice agrees.
        self.recent = recent
        # The install's shared voice profile (unit vector): the voice check takes the
        # better of "sounds like what was just said" and "sounds like a known voice".
        self.profile = _vector(profile)
        # When anyone may speak next (a skill being built together), any enrolled voice
        # is accepted after a reply, not only the one that spoke.
        self.any_speaker = bool(any_speaker)
        # The assistant's own voice (unit vector), and as the device's microphones hear it:
        # over a reply, speech that sounds like it does not reopen anything.
        self.assistant = _vector(assistant)
        self.assistant_heard = _vector(assistant_heard)

        # The speech of this capture, as positions in `audio` of the chunks chosen as
        # speech, (start, stop, stretch) (voice_profile.Speech): the speaker model is given
        # the audio from the first chosen chunk to the last, pauses included. `stretch`
        # changes at each accepted resume: a request and its continuation are each kept
        # whole and joined, without the pause between them (voice_profile.speech_span).
        self.stretch = 0
        self.initial_voice = []  # before the first proposed end of speech
        self.request_voice = []  # all of this request (at most eight seconds)
        self.own_voice = []  # the same and more, for telling two people talking apart
        # Chunk loudness of this request so far, for speech the CPU detector misses
        # (voice_profile.loud).
        self.levels = []
        # The speech of the wake word that opened this capture (wake; a voice_profile.Speech
        # of its clip), None until it has come: the first speech of the request, for its name.
        self.wake_voice = None
        # How much speech the speaker was last named from, and how much of it was the wake
        # word's (_name): naming uses its first voice_profile.NAMING_SAMPLES only.
        self.named_samples = None
        self.announced = "never"
        self.window_names = []

        self.lock = threading.Lock()
        self.reference = None if reference is None else np.asarray(reference).copy()
        # How much speech the reference was made from: its scores are adjusted for it
        # (voice_profile.adjusted_pair). A reference handed on from the turn before
        # comes with its own length; without one, as much as a reference holds.
        self.reference_samples = REFERENCE_SAMPLES if reference_samples is None else reference_samples
        # The first words when they were too short for a reference (_refer).
        self.first_words = None

    def share(self, audio):
        """The capture's audio, a buffer the endpoint fills."""
        self.audio = audio

    # ---- what other threads ask --------------------------------------------------------

    def speaker_reference(self):
        with self.lock:
            return None if self.reference is None else self.reference.copy()

    def speaker(self):
        """The person recognised in this request ({"id", "name"}), or None: unknown."""
        with self.lock:
            return None if self.who is None else {"id": self.who["id"], "name": self.who["name"]}

    # How much of a request's speech is handed on to the turn that follows (heard()).
    HEARD_SAMPLES = 250 * 512

    def heard(self):
        """This request's speech so far (a voice_profile.Speech in an audio of its own), for
        the turn that follows in the same conversation."""
        return self._request()[-self.HEARD_SAMPLES :].compact("heard")

    def likeness(self, vector):
        """How much this capture's own speech sounds like a given voice (unit vector), or None
        with too little speech. Used to tell the assistant's own voice coming back."""
        if vector is None:
            return None
        voiced = (self.own() if self.own_voice else self._request())[-2 * RATE :]
        if len(voiced) < RATE // 2:
            return None
        found, _ = self.models.speaker(voiced.span())
        return float(np.dot(np.asarray(vector), found))

    def cross_talk(self):
        """Whether this capture sounds like people talking to each other (voice_profile.cross_talk)."""
        return voice_profile.cross_talk(self.window_names, len(self.own()))

    # ---- the capture's speech ----------------------------------------------------------

    def chosen(self, chunks):
        """Chosen chunks of this capture's audio (positions), as voice_profile.Speech."""
        return voice_profile.Speech(self.audio, list(chunks))

    def own(self):
        return self.chosen(self.own_voice)

    def _request(self):
        """What was heard before (heard_before), then this request's speech."""
        own = self.chosen(self.request_voice)
        return own if self.heard_before is None else self.heard_before.then(own)

    def _with_wake(self, speech):
        """The wake word's speech (wake_voice), then `speech` of this capture. The wake
        clip ends where this capture's audio begins, so the audio between the word and the
        request's first chosen chunk is kept (a short gap, as a pause)."""
        wake = self.wake_voice
        return wake.then(speech, contiguous=True) if wake else speech

    def loud(self, chunk):
        """Whether the next detector chunk is clearly louder than the quiet of the chunks before
        it: speech, for naming the voice, that the CPU detector missed (it misses some voices
        entirely)."""
        loud, self.levels = self._loud(chunk, self.levels)
        return loud

    @staticmethod
    def _loud(chunk, levels):
        level = voice_profile.chunk_level(chunk)
        return voice_profile.loud(level, levels), [*levels, level][-250:]

    def said(self, chunk, first=False):
        """A chunk (position) of the request's speech; `first`: before any proposed end."""
        if first:
            self.initial_voice = [*self.initial_voice, chunk][-125:]
        self.request_voice = [*self.request_voice, chunk][-250:]
        self.missed(chunk)

    def missed(self, chunk):
        """Speech the detector missed after an accepted pause: for telling two people apart only."""
        self.own_voice = [*self.own_voice, chunk][-500:]

    def resumed(self, chunks):
        """The speech that reopened the request is part of it: a stretch of its own, kept whole
        and joined to what came before without the pause between."""
        self.stretch += 1
        chunks = [(a, b, self.stretch) for a, b, _ in chunks]
        self.request_voice = (self.request_voice + chunks)[-250:]
        self.own_voice = (self.own_voice + chunks)[-500:]

    # ---- its name ----------------------------------------------------------------------

    def ended(self, samples):
        """An end of speech is proposed at `samples`: the reference, if there is none yet, the
        name, and the name of each second."""
        if self.reference is None:
            self._refer([chunk for chunk in self.initial_voice if chunk[1] <= samples])
        self.initial_voice = []
        self.name()
        self._announce()
        self._name_windows()

    def name(self):
        """Name the speaker at an end-of-speech proposal, from the first
        voice_profile.NAMING_SAMPLES of this capture's own speech, the wake word's speech
        first when it has come (wake): past that length a score names no better
        (voice_profile.adjusted). Until that much has been heard the name is asked again
        from all of it; after, the answer cannot change and nothing is embedded again.
        Within one request a name is only ever gained here. A capture that follows another
        (a follow-up or a barge-in, `inherited`) may be someone else: it is named from its
        own voice only (_name_follow_up)."""
        if not self.people or not (self.request_voice or self.heard_before):
            return
        own = self.own()[: voice_profile.NAMING_SAMPLES]
        wake = None if self.inherited else self.wake_voice
        voiced = (self._with_wake(own) if wake else own)[: voice_profile.NAMING_SAMPLES]
        wake_samples = min(len(wake) if wake else 0, len(voiced))
        if (len(voiced), wake_samples) == self.named_samples:
            return
        self.named_samples = (len(voiced), wake_samples)
        if self.inherited:
            return self._name_follow_up(voiced)
        # Under MINIMUM_TURN a request is named by identify from NAMING_TURN on, and when
        # that names nobody it may keep the name of the request before (carry).
        can_carry = (
            len(voiced) < voice_profile.MINIMUM_TURN
            and self.recent is not None
            and self.who is None
            and len(voiced) >= voice_profile.CARRY_TURN
        )
        if len(voiced) < voice_profile.NAMING_TURN and not can_carry:
            return
        span = voiced.span()
        vector, elapsed = self.models.speaker(span)
        who, best, second = voice_profile.identify(
            vector, self.people, len(voiced), shortest=voice_profile.NAMING_TURN
        )
        short = who is None and can_carry
        if short:
            who, best, second = voice_profile.carry(vector, self.people, self.recent, len(voiced))
        if who is not None:
            with self.lock:
                self.who = who
        self.record(
            "speaker_named",
            voice_samples=len(voiced),
            person=who["id"] if who else None,
            person_score=best,
            person_next=second,
            person_adjusted=voice_profile.adjusted(best, len(voiced)),
            carried=short,
            wake_samples=wake_samples,
            span_samples=len(span),
            compute_ms=elapsed,
        )

    def _name_follow_up(self, own):
        """A capture that inherited the speech and name of the turn before. The earlier
        speech never counts towards its name (a follow-up said by someone else took the
        earlier speaker's name that way): from NAMING_TURN of its own voice (`own`) it is
        named from that voice alone (identify). When that names nobody and it has under
        MINIMUM_TURN, it keeps the earlier name only when its own voice matches it
        (carry); otherwise, or with too little voice to check, it is unnamed. `own`: a
        voice_profile.Speech."""
        earlier = self.inherited_who or self.recent
        can_carry = earlier is not None and voice_profile.CARRY_TURN <= len(own) < voice_profile.MINIMUM_TURN
        who = best = second = elapsed = span = None
        carried = len(own) < voice_profile.NAMING_TURN
        if len(own) >= voice_profile.NAMING_TURN or can_carry:
            span = own.span()
            vector, elapsed = self.models.speaker(span)
            who, best, second = voice_profile.identify(
                vector, self.people, len(own), shortest=voice_profile.NAMING_TURN
            )
            if who is None and can_carry:
                who, best, second = voice_profile.carry(vector, self.people, earlier, len(own))
                carried = True
        with self.lock:
            self.who = who
        self.record(
            "speaker_named",
            voice_samples=len(own),
            person=who["id"] if who else None,
            person_score=best,
            person_next=second,
            person_adjusted=voice_profile.adjusted(best, len(own)),
            carried=carried,
            inherited=self.inherited_who["id"] if self.inherited_who else None,
            span_samples=None if span is None else len(span),
            compute_ms=elapsed,
        )

    def _announce(self):
        """Say who this voice is named as (or unknown) when that changes, so the device can
        show it."""
        who = self.speaker()
        key = who["id"] if who else None
        if self.announced != key:
            self.announced = key
            self.announce(who or {"id": None, "name": None})

    def _name_windows(self):
        """Name each second of this request's speech: two people in one capture is cross-talk."""
        if len([p for p in self.people if p["vector"] is not None]) < 2 or not self.own_voice:
            return
        voiced = self.own()
        vectors, spans = [], []
        for start in range(0, len(voiced) - voice_profile.WINDOW + 1, voice_profile.WINDOW):
            span = voiced[start : start + voice_profile.WINDOW].span()
            vector, _ = self.models.speaker(span)
            vectors.append(vector / max(float(np.linalg.norm(vector)), 1e-9))
            spans.append(len(span))
        self.window_names = voice_profile.window_names(vectors, self.people)
        self.record(
            "speaker_windows",
            names=self.window_names,
            switches=voice_profile.switches(self.window_names),
            voice_samples=len(voiced),
            span_samples=spans,
        )

    def wake(self, pcm, speech_from=None):
        """The wake word's audio (SpeechEndpoint.wake_audio). Where the device located the word
        (`speech_from`, a sample of `pcm`), the audio from there is its speech. Otherwise
        its speech is chosen as the request's own is: the CPU detector's, or chunks clearly
        louder than the clip's own quiet (the clip starts a moment before the word). A
        `speech_from` outside the clip counts as none. When a name was already asked without
        it, it is asked again now: no later proposal may come. So is the in-turn reference
        when the first words alone were too short for one (_refer)."""
        if self.inherited or self.wake_voice is not None:
            self.record("wake_audio_ignored", wake_audio_samples=len(pcm), inherited=self.inherited)
            return
        located = type(speech_from) is int and 0 <= speech_from < len(pcm)
        if located:
            chunks = [(speech_from, len(pcm), 0)]
        else:
            vad, levels, chunks = self.models.vad_stream(), [], []
            for samples, probability in vad.feed(pcm):
                chunk = pcm[max(0, samples - 512) : samples]
                loud, levels = self._loud(chunk, levels)
                if probability >= self.rules.cpu_speech or loud:
                    chunks.append((max(0, samples - 512), samples, 0))
        voice = voice_profile.Speech(pcm, chunks)
        self.wake_voice = voice
        self.record(
            "wake_audio",
            wake_audio_samples=len(pcm),
            speech_from=speech_from if located else None,
            speech_from_given=speech_from,
            wake_samples=len(voice),
        )
        if self.named_samples is not None:
            self.name()
            self._announce()
        if self.reference is None and self.first_words is not None:
            self._refer(self.first_words)

    # ---- whether new speech is the same voice ------------------------------------------

    def _refer(self, pieces):
        """The in-turn reference from the request's first words (`pieces`), the wake word's
        speech in front of them when it has come (wake). `pieces`: chosen chunks
        (positions in this capture's audio). Under 4000 samples of speech there is none,
        and the first words are kept for a wake word that comes later."""
        wake = self.wake_voice
        own = self.chosen(pieces)[-REFERENCE_SAMPLES:]
        voiced = (self._with_wake(own) if wake else own)[-REFERENCE_SAMPLES:]
        wake_samples = min(len(wake) if wake else 0, len(voiced))
        self.first_words = None
        if len(voiced) >= 4000:
            span = voiced.span()
            vector, elapsed = self.models.speaker(span)
            with self.lock:
                self.reference = vector
                self.reference_samples = len(voiced)
            self.record(
                "speaker_reference",
                voice_samples=len(voiced),
                wake_samples=wake_samples,
                span_samples=len(span),
                compute_ms=elapsed,
            )
        else:
            self.first_words = pieces
            self.record("speaker_reference_unknown", voice_samples=len(voiced), wake_samples=wake_samples)

    def compare(self, voice):
        """How candidate speech (`voice`, a voice_profile.Speech: its span is scored, its voiced
        samples count) compares with the voices that may go on here; None when there is none
        to compare it with."""
        with self.lock:
            reference = None if self.reference is None else self.reference.copy()
            reference_samples = self.reference_samples
            who = self.who
        named = [p for p in self.people if p["vector"] is not None]
        everyone = [p["vector"] for p in named]
        if self.profile is not None:
            everyone.append(self.profile)
        if self.any_speaker:
            # Anyone may speak next: whichever enrolled voice speaks.
            profiles = everyone
        elif who is not None:
            # A recognised speaker is compared with their own profile.
            profiles = [who["vector"]]
        elif reference is not None and everyone:
            # Unknown, but heard: when the first words resemble a profile, only that one
            # counts, so someone else enrolled cannot carry on this person's
            # request; when they resemble none, any profile (see first_words_floor).
            score, closest = max(((float(np.dot(p, reference)), p) for p in everyone), key=lambda r: r[0])
            close = voice_profile.adjusted(score, reference_samples) >= self.rules.first_words_floor
            profiles = [closest] if close else everyone
        else:
            profiles = everyone
        if reference is None and not profiles:
            return None
        heard = len(voice)
        span = voice.span()
        vector, elapsed = self.models.speaker(span)
        raw_people = {p["id"]: round(float(np.dot(p["vector"], vector)), 4) for p in named}
        raw_in_turn = None if reference is None else float(np.dot(reference, vector))
        raw_profile = max(float(np.dot(p, vector)) for p in profiles) if profiles else None
        # The first words against the new speech: both sides are short.
        in_turn = voice_profile.adjusted_pair(raw_in_turn, reference_samples, heard)
        profile = voice_profile.adjusted(raw_profile, heard)
        return Match(
            similarity=max(v for v in (in_turn, profile) if v is not None),
            in_turn=in_turn,
            profile=profile,
            people={key: round(voice_profile.adjusted(value, heard), 4) for key, value in raw_people.items()},
            raw_similarity=max(v for v in (raw_in_turn, raw_profile) if v is not None),
            raw_in_turn=raw_in_turn,
            raw_profile=raw_profile,
            raw_people=raw_people,
            reference_people=(
                None
                if reference is None
                else {p["id"]: round(float(np.dot(p["vector"], reference)), 4) for p in named}
            ),
            reference_samples=None if reference is None else reference_samples,
            assistant=None if self.assistant is None else round(float(np.dot(self.assistant, vector)), 4),
            assistant_heard=(
                None
                if self.assistant_heard is None
                else round(float(np.dot(self.assistant_heard, vector)), 4)
            ),
            samples=heard,
            span_samples=len(span),
            compute_ms=elapsed,
        )
