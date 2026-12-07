"""The CPU models every session's endpoint uses, loaded once per process and shared.

`shared(config)` loads, from the data folder (`Config.turn_models`, `Config.streaming_turn`):

- `turn`: turn_models.TurnModels (the voice detector, the turn-end model, the speaker
  model). Their ONNX sessions are stateless or give each stream its own state
  (`vad_stream()`), so every session uses the same object.
- the streaming end-of-turn model (streaming_turn.StreamingTurn), needed by the end of
  speech without a device score (free.LEARNED). Its graphs are loaded once; each capture
  gets a fresh stream with its own state (`turn_stream()`).

The models are not bundled: a missing or mismatched file raises when they are first loaded
(`python -m assistant_server.streaming_turn` and the turn models' download fetch them).
"""

import threading

from ..config import current

_LOCK = threading.Lock()
_SHARED = {}


class EndpointModels:
    """The CPU models of one data folder (see the module docstring)."""

    def __init__(self, config):
        from ..streaming_turn import StreamingTurn
        from ..turn_models import TurnModels

        self.turn = TurnModels(config.turn_models, vad=config.vad)
        self.streaming = StreamingTurn(config.streaming_turn)

    def turn_stream(self):
        """A fresh streaming end-of-turn stream for one capture (shared graphs, own state)."""
        return self.streaming.fork()


def shared(config=None):
    """The process's EndpointModels for this data folder, loaded on first use."""
    config = config or current()
    key = str(config.data)
    with _LOCK:
        models = _SHARED.get(key)
        if models is None:
            models = _SHARED[key] = EndpointModels(config)
        return models
