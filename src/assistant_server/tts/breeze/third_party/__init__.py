"""Code of other projects the expressive voice runs on, Apache-2.0 (LICENSE-APACHE-2.0 here).

- breeze_tts: the Breeze TTS 2 inference code (github.com/breezeblue-ai/breeze-tts at
  6eba901d1845353802652c708a4740fdfc5baa75): its models/, and breeze_infer/ without the HTTP
  server.
- qwen_tts: the 12 Hz audio tokenizer of qwen-tts 0.1.1 (PyPI, the Alibaba Qwen team).
- hf457: the parts of transformers 4.57.3 that this code was written against.

Both were written for transformers 4.57.3 and run here on transformers 5, in the same
environment as the recognisers. Each changed file says at its top what changed; the NOTICE
file at the root of the repository lists them. The model weights are not here: they are
downloaded (python -m assistant_server.models).
"""
