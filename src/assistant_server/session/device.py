"""What a device declares and the callbacks it implements for its DeviceSession.

A device is anything that streams microphone audio and plays audio back. It talks to
its DeviceSession (assistant_server.session.engine) through calls in (start a turn,
feed audio, report what it did) and the callbacks below out. The wire format, if
there is one, is the device adapter's business.

Every callback that concerns a turn takes the turn id first. The session checks that
the turn still owns the device before calling, under its own lock, so a callback is
never made for a superseded turn. A callback returns True when it was carried out
and False when the device refused it (the session then treats the turn as gone).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

RATE = 16000  # samples per second, everywhere inside the session
FRAME = 320  # samples per frame: 20 ms at 16 kHz


class Trigger(str, Enum):
    """How a turn began (the planner is told; `source` in the event log)."""

    WAKE_WORD = "wakeword"  # the device heard its wake word (no score needed)
    BUTTON = "button"  # a short press: pressed once, not held
    FOLLOW_UP = "followup"  # the reply asked a question and the device listens again (the
    # assistant's turns check own echo and cross-talk on this source, as on a handoff)
    REPLAY = "replay"  # a recorded request played in for testing


class Listening(str, Enum):
    ACTIVE = "active"  # a turn is capturing
    FOR_MORE = "for_more"  # an answer is ready or spoken; the speaker may go on
    FOLLOW_UP = "follow_up"  # the window after a reply is open
    IDLE = "idle"


@dataclass(frozen=True)
class Capabilities:
    """What the device can do, declared when it connects. Nothing else is assumed."""

    # Plays interim speech (an acknowledgement before the answer) and reports when each
    # piece of speech has drained, by its id.
    interim_speech: bool = False
    # Closes its capture when the session commits an answer, before its own end of speech.
    early_commit: bool = False
    # The session decides when speech ends and when the speaker went on (the desktop's
    # own end of speech and resume rule). Needs `early_commit`.
    session_endpointing: bool = False
    # One physical capture stream goes on across turns: the session hands a continuation,
    # a follow-up or a barge-in over to a new turn on the same stream. Needs
    # `session_endpointing`.
    continuous_capture: bool = False
    # Pauses what it is playing and resumes it (the barge-in pause). Needs
    # `continuous_capture` and `echo_cancellation`.
    can_pause_playback: bool = False
    # The microphone stream is already echo-cancelled by the device. Without it the
    # microphone hears the reply at full level, so the session never listens over its own
    # voice: while a reply plays (and `DeviceSession.output_latency_s` after its last frame)
    # the microphone reaches no detector or recogniser, speech never barges in, and only a
    # new trigger (wake word or button) interrupts the reply. The window after a reply
    # still opens, once the reply has finished playing. The package does no software echo
    # cancellation.
    echo_cancellation: bool = False
    # The weight of the device's one optional score (DeviceSession.device_score): 1 as
    # tuned on a device with its own end-of-speech detector, 0 (the default) for none. With
    # 0 the session decides from its own models alone (endpoint.free.LEARNED).
    device_score_weight: float = 0.0


@dataclass
class Speech:
    """One piece of speech the session plays through the device, frame by frame."""

    turn_id: str
    speech_id: str | None  # set when the device reports drained speech by id (interim_speech)
    interim: bool = False  # an acknowledgement; more speech follows
    state: Any = None  # the device's own per-speech state (an encoder, a stream)
    extra: dict = field(default_factory=dict)


@runtime_checkable
class Device(Protocol):
    """The callbacks a device implements. All are called with the session's lock held:
    a callback must not block on the session (queue work for another thread instead)."""

    # Speech, paced at real time by the session in FRAME-sample int16 frames.
    def open_reply(self, speech: Speech) -> None: ...  # before the first frame: prepare
    def begin_reply(self, speech: Speech) -> bool: ...  # the first frame is ready
    def encode_reply_frame(self, speech: Speech, sequence: int, frame) -> Any: ...
    def send_reply_frame(self, speech: Speech, encoded: Any) -> bool: ...
    def end_reply(self, speech: Speech, follow_up: bool = False, listen_ms: int | None = None) -> bool: ...
    def release_reply(self, speech: Speech) -> None: ...  # always, last
    def resume_reply(self, turn_id: str, dropped_turn_id: str) -> bool: ...  # after a pause
    def stop_reply(self, turn_id: str, reason: str) -> bool: ...  # drop what is held

    # The capture.
    def close_mic(self, turn_id: str, barge_in: bool, keep_monitoring: bool) -> bool: ...
    def stop_turn(self, turn_id: str) -> bool: ...  # end the capture and the turn now
    def continue_turn(
        self,
        turn_id: str,
        start_sample: int,
        reason: str,
        interactive: bool,
        pause_playback: bool = False,
        next_turn_id: str | None = None,
    ) -> bool: ...

    # The speaker went on (`interactive`: a new request in the window after a reply). With
    # `next_turn_id` (continuous_capture) the device hands its stream over: it ends
    # `turn_id` (turn_cancelled with continuous_capture) and starts `next_turn_id`
    # (start_turn with continuous=True), or lets DeviceSession.hand_over do both.
    # `start_sample` is DeviceSession.LEAD_IN samples after the session's origin for the
    # new turn, for a device that keeps 0.2 s of lead-in before the onset it is given.

    # What the device may show.
    def show_transcript(self, turn_id: str, result: dict) -> bool: ...
    def transcript_done(self, turn_id: str) -> bool: ...
    def name_speaker(self, turn_id: str, speaker_id, name) -> bool: ...
    def ignore_voice(self, turn_id: str, reason: str) -> bool: ...
    def recording_enabled(self, turn_id: str, enabled: bool) -> bool: ...

    # From the assistant's turn.
    def show_progress(self, turn_id: str, event: dict) -> bool: ...
    def end_turn(self, turn_id: str, result: dict) -> bool: ...
