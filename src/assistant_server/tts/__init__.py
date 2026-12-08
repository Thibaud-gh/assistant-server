"""What the Assistant needs from a voice (speech synthesis).

Any object with `chunks` will do; the rest is optional. The turn calls

    for audio in tts.chunks(text, cancel, on_chunk=..., owner=..., style=...):
        ...                      # int16 mono numpy arrays at 16 kHz, any length

and stops early when `cancel` (a threading.Event) is set. `on_chunk(stats)` is given
{"compute_ms", "audio_ms"} for each piece of audio made. `owner` (the turn id) is passed
only to a voice with `needs_owner = True` (one that shares a GPU with the recognisers and
must know whose turn it speaks for), and `style` (a delivery style the planner chose) only
to a voice with `styles`, the names of the styles it can perform (tts.styles.STYLES): the
Assistant offers them to the planner, which may then also write vocal events such as
"(laugh)" into the speech; to any other voice the text is given without them
(Assistant.unstyled). `voice_label` names it in the progress labels, `prepare()` (optional)
loads its model, `share_gpu(recognisers)` (optional) lets a voice on the GPU take turns with
the recognisers, and `close()` is called when the Assistant closes.

Voices in the package: `tts.pocket.PocketVoice`, on the CPU (the default), and
`tts.breeze.BreezeVoice`, the expressive voice on the GPU (styles and vocal events).
"""

from __future__ import annotations

import threading
from typing import Callable, Iterator, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class TTS(Protocol):
    def chunks(
        self,
        text: str,
        cancel: threading.Event,
        *,
        on_chunk: Callable[[dict], None] | None = None,
        owner: str | None = None,
        style: str | None = None,
    ) -> Iterator[np.ndarray]: ...
