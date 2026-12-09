"""The voice's model (Breeze TTS 2) on the GPU, in the worker process (tts.breeze.worker).

Breeze TTS 2 as the voice runs it: the semantic backbone in 4-bit NF4 and the text encoder's
linear layers in INT8 (bitsandbytes), the depth decoder in bfloat16 with CUDA graphs, the
large text-embedding tables on the CPU, and the audio tokenizer in float32. It speaks as a
voice (tts.styles.load_voice): a description, made the same person in every style by a
reference clip of it, with one seed (42) for every part of every reply.
"""

import re
import time

from .. import styles

# Every reply and every part of it starts from this seed (the voice's clips were made with it).
SEED = 42
# The guidance of a voice with a description; a clip with nothing said about it has none.
GUIDANCE = 4.0
# Model context per part of a reply, in characters (less beside a reference clip).
PART_CHARS = 600
PART_CHARS_WITH_REFERENCE = 450


def speech_parts(text, limit=PART_CHARS):
    """Bound model context at sentence boundaries; never truncate a reply."""
    parts = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        for word in sentence.split():
            if len(word) > limit:
                raise ValueError("Speech contains an oversized word")
        if len(sentence) > limit:
            words = sentence.split()
            pieces = []
            piece = ""
            for word in words:
                if piece and len(piece) + len(word) + 1 > limit:
                    pieces.append(piece)
                    piece = ""
                piece = (piece + " " + word).strip()
            if piece:
                pieces.append(piece)
        else:
            pieces = [sentence]
        for piece in pieces:
            if current and len(current) + len(piece) + 1 > limit:
                parts.append(current)
                current = ""
            current = (current + " " + piece).strip()
    if current:
        parts.append(current)
    return parts


class SegmentCache:
    """Text-encoder output for text segments that come back on every reply.

    Breeze encodes each text segment of the prompt by itself, at about a millisecond per
    token. With a reference clip the clip's words are two of those segments, identical in
    every reply: encoding them again cost 70 ms before the first sound (measured). A segment
    is kept the second time it is seen, so one-off sentences are never stored.
    """

    def __init__(self, forward, limit=16):
        self.forward, self.limit = forward, limit
        self.store, self.seen = {}, {}
        self.hits = self.misses = 0

    def __call__(self, segments, output_hidden_states=False):
        keys = [(tuple(segment.tolist()), bool(output_hidden_states)) for segment in segments]
        found = [self.store.get(key) for key in keys]
        missing = [index for index, value in enumerate(found) if value is None]
        self.hits += len(keys) - len(missing)
        self.misses += len(missing)
        if missing:
            hidden, layers = self.forward([segments[index] for index in missing], output_hidden_states)
            for position, index in enumerate(missing):
                found[index] = (hidden[position], None if layers is None else layers[position])
                key = keys[index]
                self.seen[key] = self.seen.get(key, 0) + 1
                if self.seen[key] >= 2 and len(self.store) < self.limit:
                    value = found[index]
                    self.store[key] = (
                        value[0].clone(),
                        None if value[1] is None else [layer.clone() for layer in value[1]],
                    )
            if len(self.seen) > 512:
                self.seen = {key: count for key, count in self.seen.items() if key in self.store}
        layers = [value[1] for value in found]
        wanted = output_hidden_states or any(layer is not None for layer in layers)
        return [value[0] for value in found], (layers if wanted else None)


def one_pass_text_encoder(model):
    """Breeze's own text-encoder batching, but every segment in one padded batch.

    The INT8 text encoder costs about 70 ms per call whatever the length (one row of 25
    tokens: 70 ms, two rows of 100: 76 ms; measured), and the publisher's code calls it once
    per group of similar lengths.
    """

    def forward(segments, output_hidden_states=False):
        if not segments:
            return [], []
        import torch

        device = segments[0].device
        lengths = [segment.shape[0] for segment in segments]
        feature = model.text_encoder_feature_layer_idx
        feature = (feature,) if isinstance(feature, int) else tuple(feature)
        width = max(lengths)
        ids = torch.zeros(len(segments), width, dtype=segments[0].dtype, device=device)
        mask = torch.zeros(len(segments), width, dtype=torch.long, device=device)
        positions = torch.zeros(len(segments), width, dtype=torch.long, device=device)
        for row, segment in enumerate(segments):
            ids[row, : lengths[row]] = segment
            mask[row, : lengths[row]] = 1
            positions[row, : lengths[row]] = torch.arange(lengths[row], device=device)
        output = model.text_encoder(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            output_hidden_states=output_hidden_states,
        )
        if feature == (-1,):
            full = output.last_hidden_state
        else:
            if output.hidden_states is None:
                raise ValueError("The text encoder's layer outputs are needed")
            full = torch.concat([output.hidden_states[index] for index in feature], dim=-1)
        hidden = [full[row, : lengths[row]] for row in range(len(segments))]
        layers = [None] * len(segments) if output_hidden_states else None
        if output.hidden_states is not None:
            layers = [
                [state[row, : lengths[row]] for state in output.hidden_states] for row in range(len(segments))
            ]
        return hidden, layers

    return forward


def joint_branches(runtime):
    """Embed the prompt and its guidance twin together, so their text is one encoder call."""
    from .third_party.breeze_tts.models.fast_streaming import _BranchBatch, select_fast_cfg

    separate = runtime._build_branch_batch

    def build(inputs):
        cfg = select_fast_cfg(inputs)
        if cfg.mode == "single_cfg" and not cfg.use_negative_as_main:
            joint = runtime._merge_cfg_branches(inputs)
            if joint is not None:
                return _BranchBatch(joint[0], joint[1], 2, cfg)
        return separate(inputs)

    return build


class BreezeEngine:
    """The model, loaded from `folder` (the downloaded Breeze TTS 2), speaking as `voice`
    (tts.styles.load_voice). gpu_fraction: the share of the card's memory this process may
    take. resident: keep the weights on the GPU between replies (park() then does nothing)."""

    def __init__(self, folder, voice, gpu_fraction=0.45, resident=False):
        if type(resident) is not bool:
            raise ValueError("resident must be boolean")
        self.resident = resident
        import torch
        import bitsandbytes as bnb
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
        from transformers import AutoTokenizer

        from .third_party.breeze_tts.breeze_infer.runtime import update_generation_config_for_breeze
        from .third_party.breeze_tts.models.breeze import BreezeForConditionalGeneration
        from .third_party.breeze_tts.models.breeze_config import BreezeConfig
        from .third_party.breeze_tts.models.fast_streaming import (
            FastBreezeStreamingRuntime,
            FastStreamingConfig,
        )
        from .third_party.qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer

        self.torch = torch
        self.bnb = bnb
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(gpu_fraction)
        self.voice = voice
        self.instruction = voice["description"]
        self.reference = voice["reference"]
        self.tokenizer = AutoTokenizer.from_pretrained(folder, fix_mistral_regex=False, local_files_only=True)
        # On the CPU the bfloat16 weights stay mapped from their files (no copy: measured, 1 MB
        # more anonymous memory for 6.6 GiB of weights); each layer below is read as it moves.
        model = BreezeForConditionalGeneration.from_pretrained(
            folder,
            config=BreezeConfig.from_pretrained(folder),
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            device_map={"": "cpu"},
            local_files_only=True,
        ).eval()
        for name, module in list(model.named_modules()):
            if not isinstance(module, torch.nn.Linear):
                continue
            if name.startswith("backbone_model."):
                replacement = bnb.nn.Linear4bit(
                    module.in_features,
                    module.out_features,
                    bias=module.bias is not None,
                    compute_dtype=torch.bfloat16,
                    quant_type="nf4",
                    compress_statistics=True,
                )
                replacement.weight = bnb.nn.Params4bit(
                    module.weight.detach(), requires_grad=False, quant_type="nf4", compress_statistics=True
                )
            elif name.startswith("text_encoder."):
                replacement = bnb.nn.Linear8bitLt(
                    module.in_features,
                    module.out_features,
                    bias=module.bias is not None,
                    has_fp16_weights=False,
                    threshold=6.0,
                )
                replacement.weight = bnb.nn.Int8Params(
                    module.weight.detach(), requires_grad=False, has_fp16_weights=False
                )
            else:
                continue
            if module.bias is not None:
                replacement.bias = torch.nn.Parameter(module.bias.detach(), requires_grad=False)
            replacement.to("cuda:0")
            parent, _, key = name.rpartition(".")
            setattr(model.get_submodule(parent), key, replacement)
        for name, module in model.named_children():
            if name not in {"text_encoder", "codec_model", "embed_text_tokens"}:
                module.to("cuda:0")
        for name, module in model.text_encoder.named_children():
            if name != "embed_tokens":
                module.to("cuda:0")
        for embedding in [model.embed_text_tokens, model.text_encoder.embed_tokens]:
            add_hook_to_module(embedding, AlignDevicesHook(execution_device="cpu", io_same_device=True))
        update_generation_config_for_breeze(model)
        codec = Qwen3TTSTokenizer.from_pretrained(str(folder / "audio_tokenizer"), device_map="cuda:0")
        self.model = model
        self.codec = codec
        # One text-encoder call per reply instead of two or three, and none for the words of
        # the reference clip.
        self.segments = SegmentCache(one_pass_text_encoder(model))
        model._batched_text_encoder_forward = self.segments
        self.runtime = FastBreezeStreamingRuntime(
            model,
            codec,
            FastStreamingConfig(
                max_new_tokens=750,
                max_seq_len=1024,
                fast_all=None,
                fast_depth_decoder=True,
                repetition_penalty=1.1,
            ),
            tokenizer=self.tokenizer,
        )
        self.runtime._build_branch_batch = joint_branches(self.runtime)
        self.active = True
        # The shared audio embedding belongs to the captured depth decoder.
        # Never relocate it when parking the semantic backbone.
        self._depth_addresses = None

    def _move(self, device):
        torch = self.torch
        for module in self.model.text_encoder.modules():
            if not isinstance(module, self.bnb.nn.Linear8bitLt):
                continue
            scale = module.state.SCB if module.state.SCB is not None else module.weight.SCB
            if scale is None:
                raise RuntimeError("Missing INT8 scale state")
            module.state.CB = None
            module.state.SCB = None
            module.weight.CB = None
            module.weight.SCB = None
            module.to(device)
            module.state.CB = module.weight.data
            module.state.SCB = scale.to(device)
            module.weight.CB = None
            module.weight.SCB = None
        for model in [self.model.backbone_model, self.model.text_encoder]:
            for name, module in model.named_children():
                if name != "embed_tokens":
                    module.to(device)
        # Module._apply doesn't call child Linear8bitLt.to; restore aliases after traversal.
        for module in self.model.text_encoder.modules():
            if isinstance(module, self.bnb.nn.Linear8bitLt):
                module.state.CB = module.weight.data
        torch.cuda.synchronize()
        addresses = [p.data_ptr() for p in self.model.depth_decoder.parameters()]
        if self._depth_addresses is not None and addresses != self._depth_addresses:
            raise RuntimeError("Captured depth decoder weights were relocated")

    def park(self):
        """Move the weights that can move off the GPU (not when resident)."""
        started = time.perf_counter()
        if self.active and not self.resident:
            self._move("cpu")
            # The external codec isn't captured (fast_codec=False). Park its
            # weights too, and discard only the uncaptured semantic KV caches.
            self.codec.model.to("cpu")
            self.runtime._backbone_graph = None
            self.runtime._backbone_graphs.clear()
            self.runtime._backbone_prefill_graph = None
            self.runtime._backbone_prefill_graphs.clear()
            self.torch.cuda.synchronize()
            self.active = False
            self.torch.cuda.empty_cache()
        return {"park_ms": (time.perf_counter() - started) * 1000, **self.memory()}

    def activate(self):
        started = time.perf_counter()
        if not self.active:
            self._move("cuda:0")
            self.codec.model.to("cuda:0")
            self.torch.cuda.synchronize()
            self.active = True
        return {"activate_ms": (time.perf_counter() - started) * 1000, **self.memory()}

    def memory(self):
        free, total = self.torch.cuda.mem_get_info()
        return {
            "active": self.active,
            "resident": self.resident,
            "reference": bool(self.reference),
            "segments_reused": self.segments.hits,
            "free_gpu_mib": round(free / 1024**2, 1),
            "reserved_mib": round(self.torch.cuda.memory_reserved() / 1024**2, 1),
            "peak_reserved_mib": round(self.torch.cuda.max_memory_reserved() / 1024**2, 1),
        }

    def persona(self):
        """The voice that speaks the next reply: {"name", "description", "reference", "gain_db"}."""
        return self.voice

    def _cache_reference(self):
        """Encode the reference clip once, not on every reply."""
        if getattr(self, "_reference_cached", False):
            return
        self._reference_cached = True
        from .third_party.breeze_tts.breeze_infer import templates

        encode, cache = templates._encode_prompt_audio, {}

        def cached(audio_tokenizer, audio_path):
            if audio_path not in cache:
                cache[audio_path] = encode(audio_tokenizer, audio_path)
            return cache[audio_path].clone()

        templates._encode_prompt_audio = cached

    def audio(self, text, cancel, style=None):
        """Float audio at the model's rate (24 kHz), piece by piece, until `cancel` is set."""
        from .third_party.breeze_tts.breeze_infer.runtime import set_all_seeds
        from .third_party.breeze_tts.breeze_infer.templates import (
            get_template,
            prepare_inputs,
            select_template_name,
        )
        import numpy as np

        if not self.active:
            raise RuntimeError("Breeze is parked")
        persona = self.persona()
        fields = styles.request_fields(persona["description"], style, persona["reference"])
        self._cache_reference()
        # A clip with nothing said about it is a plain copy: no negative prompt, so no guidance.
        guidance = GUIDANCE if "instruction" in fields else 1.0
        # The reference takes part of the model's context: keep each part shorter.
        limit = PART_CHARS_WITH_REFERENCE if persona["reference"] else PART_CHARS
        for index, part in enumerate(speech_parts(text, limit)):
            if cancel.is_set():
                return
            set_all_seeds(SEED)
            request = {
                "id": "live-" + str(index),
                "text": part,
                "speaker": "S0",
                # A style keeps who is speaking and changes how she speaks.
                **fields,
            }
            inputs = prepare_inputs(
                self.tokenizer,
                self.codec,
                self.model,
                [request],
                get_template(select_template_name(request)),
                guidance_scale=guidance,
                guidance_scale_ref=None,
                guidance_scale_ins=None,
            )
            chunks = self.runtime.iter_audio_chunks(inputs, request_id=request["id"], seed=SEED)
            try:
                for chunk in chunks:
                    if cancel.is_set():
                        return
                    audio = np.asarray(chunk.audio, dtype=np.float32).reshape(-1)
                    if not np.isfinite(audio).all():
                        raise RuntimeError("Invalid synthesized audio")
                    if len(audio):
                        yield audio
            finally:
                chunks.close()
        self._depth_addresses = [p.data_ptr() for p in self.model.depth_decoder.parameters()]

    @property
    def sample_rate(self):
        return self.runtime.sample_rate


def design(engine, folder, description, text):
    """Make a voice from a description: the reference clip `text` spoken as `description`,
    written with its words and the description to `folder` (voice.json, reference.wav,
    reference.json). The recipe of the package's own voice: the description alone (no
    reference), guidance 4, seed 42, the clip's level scaled by 0.45 into 16-bit PCM."""
    import json
    import threading
    import wave

    import numpy as np

    description = " ".join(description.split())
    engine.voice = {"name": folder.name, "description": description, "reference": None, "gain_db": 0.0}
    pieces = list(engine.audio(text, threading.Event()))
    audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    if not len(audio):
        raise RuntimeError("The model made no audio for the clip")
    folder.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio * 0.45 * 32767, -32767, 32767).astype("<i2")
    with wave.open(str(folder / "reference.wav"), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(engine.sample_rate)
        out.writeframes(pcm.tobytes())
    made = time.strftime("%Y-%m-%d")
    how = "Breeze TTS 2 from the description alone: seed %d, guidance %g" % (SEED, GUIDANCE)
    (folder / "reference.json").write_text(
        json.dumps({"text": " ".join(text.split()), "made": made, "how": how}, indent=1) + "\n"
    )
    (folder / "voice.json").write_text(json.dumps({"description": description}, indent=1) + "\n")
    return len(audio) / engine.sample_rate
