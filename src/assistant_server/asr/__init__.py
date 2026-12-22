"""Speech recognition: what a session hears requests with.

What a session needs is `Recogniser`: any object with its `begin` and `cancel` will do. The
package's own:

- `recognisers.py`: the recognisers one session feeds a capture to (by default Qwen and
  the streaming second hearing, Nemotron), sharing the GPU with the voice.
- `local.py`: one recogniser model on this computer (`LocalASR`): loading, transcripts,
  beam alternatives, the name boost.
- `limits.py`: the capture bounds both use.

For tests, `testing.Recogniser` hears the words it is given, and
`devices.ScriptedRecogniser` publishes them as the audio reaches them.
"""

from __future__ import annotations

import threading
from typing import Callable, Protocol, TypedDict, runtime_checkable

import numpy as np


class Transcript(TypedDict, total=False):
    """What a recogniser has heard of a capture so far, given to `publish`. A plain dict, as it goes
    on to the device (DeviceAdapter.show_transcript) and into the turn's recording as it is.
    The first four are always there; keys a session does not know are passed on."""

    model: str
    text: str
    final: bool  # the last one of this model: the capture has ended
    error: bool  # this model failed; `text` says so and is no transcript
    # Up to which sample of the capture these words were heard. Needed of a streaming (second)
    # recogniser, whose new words are evidence that the speaker went on, and in the answer to a
    # request_snapshot.
    audio_samples: int
    endpoint_revision: int  # the request_snapshot this answers
    full_text: str  # when `text` was shortened for a screen; taken out before the device
    # From a recogniser that can tell, for the words asked to be confirmed and the final ones:
    # other plausible hearings when it is unsure, and how sure it is (of each word).
    alternatives: list[str]
    asr_confidence: float
    word_confidence: list[float | None]


@runtime_checkable
class CaptureTurn(Protocol):
    """One turn's capture on its way to the recognisers (Recogniser.begin)."""

    owner: str
    count: int  # samples fed so far, read under `condition`
    condition: threading.Condition

    def feed(self, frame: np.ndarray) -> None:
        """The next audio, int16 at 16 kHz."""

    def request_snapshot(
        self, revision: int, target: int, force: bool = False, limit: int | None = None
    ) -> None:
        """An end of speech was proposed: the main recogniser publishes, soon, the words of the
        first `limit` samples (all, without one), with this `revision`, once `target` samples
        have been fed. `force`: again, though this revision was answered (to confirm the words)."""

    def finish(self, limit: int | None = None) -> None:
        """The capture has ended (its request at sample `limit`): every model publishes its final
        transcript, then `complete` is called."""


@runtime_checkable
class Recogniser(Protocol):
    """What the sessions of an assistant hear with, one capture at a time.

    Optional, used when it has them: `primary`, the model whose transcripts are planned, when
    there are several (another's are a second hearing); `expect(words, active)`, names the next
    request may hold; `keep_speech(owner)`, whether the paused reply of that turn may go on
    being made beside the next capture; `models`, its models by name; `close()`.
    """

    def begin(
        self,
        owner: str,
        publish: Callable[[Transcript], None],
        complete: Callable[[str], None],
    ) -> CaptureTurn:
        """Turn `owner`'s capture begins, and ends any other. `publish` is called with each
        transcript, from the recogniser's own threads, never for a turn that has been
        superseded; `complete(owner)` once, after the last."""

    def cancel(self, owner: str) -> None:
        """Turn `owner`'s capture is dropped: nothing more of it is published."""
