"""What a device adapter implements for the turn engine (assistant_server.session.engine).

Most devices need none of this: `DeviceSession` (assistant_server.session) is the engine
with a built-in adapter, and a device only gives it callables (play, stop, screen, ...).
An adapter is for a device with its own wire format that must follow the engine frame by
frame (a smart speaker with its own protocol, say): it subclasses or wraps `TurnEngine`,
feeds it audio and device signals, and implements the callbacks below.

Every callback that concerns a turn takes the turn id first. The engine checks that the
turn still owns the device before calling, under its own lock, so a callback is never
made for a superseded turn. A callback returns True when it was carried out and False when
the device refused it (the engine then treats the turn as gone).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

RATE = 16000  # samples per second, everywhere inside the engine
FRAME = 320  # samples per frame: 20 ms at 16 kHz


class Trigger(str, Enum):
    """How a turn began (the planner is told; `source` in the event log)."""

    WAKE_WORD = "wakeword"  # the device heard its wake word
    BUTTON = "button"  # a short press: pressed once, not held
    FOLLOW_UP = "followup"  # the reply asked a question and the device listens again
    REPLAY = "replay"  # a recorded request played in for testing


@dataclass
class Speech:
    """One piece of speech the engine plays through the adapter, frame by frame."""

    turn_id: str
    speech_id: str | None  # set when the device reports drained speech by id (interim speech)
    interim: bool = False  # an acknowledgement; more speech follows
    state: Any = None  # the adapter's own per-speech state (an encoder, a stream)
    extra: dict = field(default_factory=dict)


@runtime_checkable
class DeviceAdapter(Protocol):
    """The callbacks an adapter implements. Those that concern ownership are called with the
    engine's lock held: a callback must not block on the engine (queue work instead)."""

    # Speech, paced at real time by the engine in FRAME-sample int16 frames.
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
    # `next_turn_id` (one capture stream across turns) the device hands its stream over: it
    # ends `turn_id` (turn_cancelled with continuous_capture) and starts `next_turn_id`
    # (start_turn with continuous=True), or lets TurnEngine.hand_over do both.
    # `start_sample` is TurnEngine.LEAD_IN samples after the engine's origin for the new
    # turn, for a device that keeps 0.2 s of lead-in before the onset it is given.

    # What the device may show.
    def show_transcript(self, turn_id: str, result: dict) -> bool: ...
    def transcript_done(self, turn_id: str) -> bool: ...
    def name_speaker(self, turn_id: str, speaker_id, name) -> bool: ...
    def ignore_voice(self, turn_id: str, reason: str) -> bool: ...
    def recording_enabled(self, turn_id: str, enabled: bool) -> bool: ...

    # From the assistant's turn.
    def show_progress(self, turn_id: str, event: dict) -> bool: ...
    def end_turn(self, turn_id: str, result: dict) -> bool: ...
