# coding=utf-8
# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The parts of transformers 4.57.3 that the Breeze code was written against, for transformers 5.

Added by assistant-server; not part of the publisher's code. Breeze's streaming runtime writes
its key/value caches at positions it chooses (`cache_position`), builds its attention masks
from those positions, and runs Qwen3 decoder layers that pass the positions to the cache.
transformers 5 dropped all three: its static cache writes at an internal counter, its masks
take no positions, and its Qwen3 layers do not pass them. So these are the 4.57.3 versions,
copied from transformers 4.57.3 (src/transformers/masking_utils.py, cache_utils.py,
modeling_rope_utils.py, models/qwen3/modeling_qwen3.py) and reduced to what Breeze uses:

- `create_causal_mask`, `create_sliding_window_causal_mask`: masks for the "eager" and
  "sdpa" attention, with padding and packed sequences, from `cache_position` (the 4.57.3
  semantics; vectorised directly instead of through torch.vmap, same values).
- `StaticCache`: transformers 5's StaticCache whose layers write at `cache_position` again
  and take the 4.57.3 `lazy_initialization(key_states)`.
- `Qwen3DecoderLayer`, `Qwen3RMSNorm`, `Qwen3RotaryEmbedding`: the 4.57.3 classes (the
  hub-kernel and deprecation decorators left out).
- `ROPE_INIT_FUNCTIONS` ("default", "llama3") and `dynamic_rope_update` (a pass-through for
  these two types, as in 4.57.3), reading `rope_theta` and `rope_scaling` from the config.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache
from transformers.cache_utils import StaticCache as _StaticCache
from transformers.cache_utils import StaticLayer as _StaticLayer
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

# ---- RoPE (modeling_rope_utils.py) ------------------------------------------------------


def _rope_theta(config):
    theta = getattr(config, "rope_theta", None)
    if theta is None:
        theta = (getattr(config, "rope_parameters", None) or {})["rope_theta"]
    return theta


def _rope_scaling(config):
    scaling = getattr(config, "rope_scaling", None)
    if scaling is None:
        scaling = getattr(config, "rope_parameters", None)
    return scaling


def _compute_default_rope_parameters(config=None, device=None, seq_len=None):
    base = _rope_theta(config)
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    attention_factor = 1.0  # Unused in this type of RoPE
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
    )
    return inv_freq, attention_factor


def _compute_llama3_parameters(config, device, seq_len=None):
    inv_freq, attention_factor = _compute_default_rope_parameters(config, device, seq_len)
    scaling = _rope_scaling(config)
    factor = scaling["factor"]
    low_freq_factor = scaling["low_freq_factor"]
    high_freq_factor = scaling["high_freq_factor"]
    old_context_len = scaling["original_max_position_embeddings"]
    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor
    wavelen = 2 * math.pi / inv_freq
    inv_freq_llama = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
    smooth_factor = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed_inv_freq = (1 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
    is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    inv_freq_llama = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)
    return inv_freq_llama, attention_factor


ROPE_INIT_FUNCTIONS = {"default": _compute_default_rope_parameters, "llama3": _compute_llama3_parameters}


def dynamic_rope_update(rope_forward):
    """4.57.3 updated the frequencies only for the "dynamic" and "longrope" types; Breeze uses neither."""
    return rope_forward


def init_rotary(module):
    """Set a rotary embedding's frequencies with its own (4.57.3) RoPE function; True when the
    module is one. transformers 5 sets them after loading with its own RoPE functions, which
    read the config differently (the models call this first in `_init_weights`)."""
    if not (hasattr(module, "rope_init_fn") and hasattr(module, "original_inv_freq")):
        return False
    from transformers import initialization as init

    inv_freq, _ = module.rope_init_fn(module.config, module.inv_freq.device)
    init.copy_(module.inv_freq, inv_freq)
    init.copy_(module.original_inv_freq, inv_freq)
    return True


def _rope_type(config):
    scaling = _rope_scaling(config)
    if isinstance(scaling, dict):
        return scaling.get("rope_type", scaling.get("type", "default"))
    return "default"


# ---- Masks (masking_utils.py) -----------------------------------------------------------


def _ignore_causal_mask_sdpa(padding_mask, query_length, kv_length, kv_offset, local_attention_size=None):
    is_tracing = (
        torch.jit.is_tracing() or isinstance(padding_mask, torch.fx.Proxy) or torch.compiler.is_compiling()
    )
    if padding_mask is not None and padding_mask.shape[-1] > kv_length:
        mask_indices = torch.arange(kv_length, device=padding_mask.device)
        mask_indices += kv_offset
        padding_mask = padding_mask[:, mask_indices]
    return bool(
        not is_tracing
        and (query_length == 1 or kv_length == query_length)
        and (local_attention_size is None or kv_length < local_attention_size)
        and (padding_mask is None or padding_mask.all())
    )


def _bool_mask(
    batch_size,
    cache_position,
    kv_length,
    kv_offset,
    attention_mask,
    packed_sequence_mask,
    sliding_window=None,
):
    """True where a query may attend to a key: causal (within the window), not padding, same
    packed sequence."""
    device = cache_position.device
    kv_index = torch.arange(kv_length, device=device) + kv_offset
    mask = kv_index[None, :] <= cache_position[:, None]
    if sliding_window is not None:
        mask = mask & (kv_index[None, :] > cache_position[:, None] - sliding_window)
    mask = mask[None, None, :, :].expand(batch_size, 1, -1, -1)
    if attention_mask is not None:
        padding_mask = attention_mask
        if (padding_length := kv_length + kv_offset - attention_mask.shape[-1]) > 0:
            padding_mask = torch.nn.functional.pad(attention_mask, (0, padding_length))
        mask = mask & padding_mask[:, kv_index][:, None, None, :]
    if packed_sequence_mask is not None:
        query = packed_sequence_mask[:, cache_position]
        key = packed_sequence_mask[:, kv_index]
        mask = mask & (query[:, :, None] == key[:, None, :])[:, None, :, :]
    return mask


def _mask(
    config, input_embeds, attention_mask, cache_position, past_key_values, position_ids, sliding_window
):
    if isinstance(attention_mask, torch.Tensor) and len(attention_mask.shape) == 4:
        return attention_mask
    implementation = config._attn_implementation
    if implementation not in ("eager", "sdpa"):
        raise ValueError("Breeze runs with eager or sdpa attention here, not %r" % implementation)
    if attention_mask is not None and attention_mask.ndim == 2:
        attention_mask = attention_mask.to(device=cache_position.device, dtype=torch.bool)
    if past_key_values is not None:
        layer_idx = 0
        sliding = getattr(past_key_values, "is_sliding", None)
        if sliding is not None and (sliding_window is not None) in sliding:
            layer_idx = sliding.index(sliding_window is not None)
        # transformers 5's caches take the query length; Breeze's own codec cache, like 4.57.3's,
        # the positions.
        if isinstance(past_key_values, Cache):
            kv_length, kv_offset = past_key_values.get_mask_sizes(cache_position.shape[0], layer_idx)
        else:
            kv_length, kv_offset = past_key_values.get_mask_sizes(cache_position, layer_idx)
    else:
        kv_length = attention_mask.shape[-1] if attention_mask is not None else input_embeds.shape[1]
        kv_offset = 0
    batch_size, dtype = input_embeds.shape[0], input_embeds.dtype
    packed_sequence_mask = None
    if position_ids is not None and attention_mask is None and past_key_values is None:
        if batch_size != position_ids.shape[0]:
            position_ids = position_ids.expand(batch_size, -1)
        first_dummy_value = position_ids[:, :1] - 1
        position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
        packed_sequence_mask = (position_diff != 1).cumsum(-1)
        if packed_sequence_mask[:, -1].max() == 0:
            packed_sequence_mask = None
    if implementation == "sdpa":
        allow_is_causal_skip = not getattr(past_key_values, "is_compileable", False)
        if allow_is_causal_skip and _ignore_causal_mask_sdpa(
            attention_mask, cache_position.shape[0], kv_length, kv_offset, sliding_window
        ):
            return None
    mask = _bool_mask(
        batch_size, cache_position, kv_length, kv_offset, attention_mask, packed_sequence_mask, sliding_window
    )
    if implementation == "sdpa":
        return mask
    min_dtype = torch.finfo(dtype).min
    return torch.where(mask, torch.tensor(0.0, device=mask.device, dtype=dtype), min_dtype)


def create_causal_mask(
    config, input_embeds, attention_mask, cache_position, past_key_values, position_ids=None
):
    return _mask(config, input_embeds, attention_mask, cache_position, past_key_values, position_ids, None)


def create_sliding_window_causal_mask(
    config, input_embeds, attention_mask, cache_position, past_key_values, position_ids=None
):
    sliding_window = getattr(config, "sliding_window", None)
    if sliding_window is None:
        raise ValueError("Could not find a `sliding_window` argument in the config, or it is not set")
    return _mask(
        config, input_embeds, attention_mask, cache_position, past_key_values, position_ids, sliding_window
    )


# ---- Static cache (cache_utils.py) ------------------------------------------------------


class StaticLayer(_StaticLayer):
    """A static layer that writes at `cache_kwargs["cache_position"]` (4.57.3)."""

    def lazy_initialization(self, key_states, value_states=None):
        super().lazy_initialization(key_states, key_states if value_states is None else value_states)

    def update(self, key_states, value_states, cache_kwargs=None, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        cache_position = cache_kwargs.get("cache_position") if cache_kwargs is not None else None
        cache_position = (
            cache_position
            if cache_position is not None
            else torch.arange(key_states.shape[-2], device=self.device)
        )
        try:
            self.keys.index_copy_(2, cache_position, key_states)
            self.values.index_copy_(2, cache_position, value_states)
        except NotImplementedError:
            self.keys[:, :, cache_position] = key_states
            self.values[:, :, cache_position] = value_states
        return self.keys, self.values

    def get_seq_length(self):
        return (self.keys[0, 0].any(dim=-1)).sum() if self.is_initialized else 0


class StaticCache(_StaticCache):
    """transformers 5's StaticCache with 4.57.3 layers (every layer full attention, as in Breeze).
    `batch_size`, a 4.57.3 argument, is accepted and unused: the layers take it from the first
    keys they hold."""

    def __init__(self, config, max_cache_len, batch_size=None, **kwargs):
        layers = config.get_text_config(decoder=True).num_hidden_layers
        Cache.__init__(self, layers=[StaticLayer(max_cache_len=max_cache_len) for _ in range(layers)])


# ---- Qwen3 decoder layer (models/qwen3/modeling_qwen3.py) -------------------------------


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


class Qwen3Attention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.sliding_window = (
            config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )
        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class Qwen3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3Attention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_type = config.layer_types[layer_idx]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class Qwen3RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, config, device=None):
        super().__init__()
        self.rope_type = _rope_type(config)
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = (
            self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
