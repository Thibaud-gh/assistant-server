"""`Capture`: what one turn's capture of the microphone holds, from its first frame until the next
turn's begins.

A turn is heard in up to three spells of listening: its request; then, once that is over and
the device goes on streaming, speech over its reply (a barge-in); then the window after the
reply, where a new request needs no wake word. The capture's endpoint is made anew for each.
Every turn begins with a new Capture, so nothing of the one before it can be left standing; a
callback made for a capture that has been replaced still writes to its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any


@dataclass(frozen=True)
class Voice:
    """The voice heard in a capture, handed to the endpoint that listens next: `reference`, a
    speaker vector of it made from `samples` of speech; `who` it was named as; and the speech
    itself, `heard` (voice_profile.Speech), which goes on counting towards its name."""

    reference: Any = None
    samples: int | None = None
    who: dict | None = None
    heard: Any = None

    @classmethod
    def of(cls, endpoint):
        """The voice `endpoint` has heard (none without an endpoint)."""
        if endpoint is None:
            return cls()
        return cls(
            endpoint.speaker_reference(),
            getattr(endpoint, "reference_samples", None),
            endpoint.who,
            endpoint.heard(),
        )


@dataclass(eq=False)
class Capture:
    turn: str | None = None
    # How it began: a Trigger's value, or "bargein".
    source: str = "wakeword"
    # Where on the capture stream the turn begins, and where the endpoint listening now does.
    origin: int = 0
    offset: int = 0
    # Whether a wake word or a button opened it, and not the handoff of the stream.
    woken: bool = False

    # The assistant's turn, the recogniser's (None once it has finished) and the recording.
    brain: Any = None
    asr_turn: Any = None
    recording: Any = None
    endpoint: Any = None

    # The request: its frames, whether a recogniser has written any word of it, where its end
    # was proposed (in samples from `offset`), and set once the device has closed it.
    frames: list = field(default_factory=list)
    words_heard: bool = False
    boundary: int | None = None
    stopped: threading.Event = field(default_factory=threading.Event)

    # More speech: a resume heard while the capture was being closed for the answer; whether
    # this spell of listening has already led to a new turn; that turn while the device has not
    # begun it yet ({"previous", "next", "origin", "stream"}); and the voice it goes on from.
    pending_resume: dict | None = None
    resume_sent: bool = False
    handoff: dict | None = None
    voice: Voice | None = None

    # The window after the reply is open, for an activity (it waits long) or for a moment.
    window: bool = False
    activity: bool = False
