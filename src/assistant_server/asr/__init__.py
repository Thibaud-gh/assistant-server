"""Speech recognition: what a session hears requests with.

- `recognisers.py`: the recognisers one session feeds a capture to (Qwen, plus the
  streaming second hearing when its model is downloaded), sharing the GPU with the voice.
- `local.py`: one recogniser model on this computer (`LocalASR`): loading, transcripts,
  beam alternatives, the name boost.
- `limits.py`: the capture bounds both use.
"""
