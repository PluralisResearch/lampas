"""Qwen3.5's gated attention, the token mixer of its full-attention layers and of the MTP layer: grouped-query
attention with per-head norms on the query and the key, rotary embedding on a quarter of each head, and an output gate.

Precedent: `Qwen3_5Attention.forward`, `apply_rotary_pos_emb`, `rotate_half`, `repeat_kv` and `eager_attention_forward`
in transformers' `models/qwen3_5/modeling_qwen3_5.py` at 5.10.1 (Apache-2.0), with `Qwen3_5TextRotaryEmbedding` for the
rotary tables and `eager_mask` of `masking_utils.py` for the causal mask, the same operations in the same order. The
query projection emits each head's query and its output gate side by side; the query and the key are normalised per
head (the zero-centred norm), rotated on the first quarter of their 256 dims, and the key and the value written into
the cache at their positions; the query attends over every cached position up to its own, the score masked with zeros
where it may read and bf16's lowest value where it may not, the softmax in fp32; the output is multiplied by the
sigmoid of its gate before the output projection. The rotary angles are the reference's interleaved multimodal ones,
which for text, whose three position axes are equal, are the plain angles of the position. `piece` computes a prompt
chunk at once, as the reference's multi-token call does, and `step` one position, as its one-token call does; the CPU
runs a decode row one position at a time. `decode_row` runs a whole decode row on a CUDA device, with the matrix
products over every position at once through the GEMM whose rows keep their bits at any row count, the norms per
position, and each query row's attention alone over the cached positions up to its own, the reference's one-token
attention, so neither a softmax over a longer masked row nor a matrix product over more query rows changes a row's
bits. The attention is the reference's eager form on either device, which the oracle selects; a fused kernel with a
split fixed per variant is a lever for later, measured against this. Left out: the padding mask of a batch, attention
dropout (0 in Qwen3.8) and the bias (none).
"""

from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.plugins.qwen3_5.config import Qwen35Config
from pluralis.engine.plugins.qwen3_5.norm import per_position, rms_norm
from pluralis.engine.plugins.qwen3_5.state import AttentionState, attention_state
from pluralis.engine.plugins.qwen3_5.weights import WeightSource

# why: the reference's three position axes, temporal, height and width, which text positions share
_AXES: Final = 3


class Rotary:
    """The rotary angles of positions, the reference's default rope with its interleaved sections, on `device`."""

    def __init__(self, config: Qwen35Config, device: torch.device) -> None:
        dim = int(config.head_dim * config.partial_rotary_factor)
        steps = torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float)
        self._inverse = 1.0 / (config.rope_theta ** (steps / dim))
        self._sections = config.mrope_section

    def angles(self, start: int, count: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """The cosine and sine of positions `start` to `start + count - 1`, [1, count, rotary dims] in `dtype`, as the
        reference computes them. It takes fp32 angles, interleaves each axis's frequencies, takes the cosine and sine,
        and casts them to `dtype`.
        """
        device = self._inverse.device
        positions = torch.arange(start, start + count, device=device).view(1, 1, -1).expand(_AXES, 1, -1)
        inverse = self._inverse[None, None, :, None].float().expand(_AXES, positions.shape[1], -1, 1)
        freqs = (inverse.float() @ positions[:, :, None, :].float()).transpose(2, 3)
        interleaved = freqs[0]
        for axis, offset in enumerate((1, 2), start=1):
            columns = slice(offset, self._sections[axis] * _AXES, _AXES)
            interleaved[..., columns] = freqs[axis, ..., columns]
        emb = torch.cat((interleaved, interleaved), dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x [1, heads, n, head dim] rotated on its first rotary dims by cos and sin [1, 1, n, rotary dims]."""
    dims = cos.shape[-1]
    rotated, passed = x[..., :dims], x[..., dims:]
    return torch.cat([(rotated * cos) + (_rotate_half(rotated) * sin), passed], dim=-1)


def _repeat_heads(x: Tensor, groups: int) -> Tensor:
    """x [1, key-value heads, n, head dim] with each head repeated `groups` times in place, as the query heads read
    them."""
    batch, heads, length, dim = x.shape
    if groups == 1:
        return x
    return x[:, :, None, :, :].expand(batch, heads, groups, length, dim).reshape(batch, heads * groups, length, dim)


def causal_mask(start: int, count: int, length: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    """The additive mask of `count` queries from position `start` over the first `length` cached positions, [1, 1,
    count, length] in `dtype`. It is zero where the cached position is at or before the query's. Elsewhere it is
    `dtype`'s lowest value.
    """
    queries = torch.arange(count, device=device) + start
    keys = torch.arange(length, device=device)
    readable = keys[None, None, None, :] <= queries[None, None, :, None]
    return torch.where(readable, torch.tensor(0.0, device=device, dtype=dtype), torch.finfo(dtype).min)


class Attention:
    """One attention layer's token mixer, `prefix` naming its weights (`model.language_model.layers.3.self_attn.`,
    `mtp.layers.0.self_attn.`), its rotary angles from `rotary`."""

    def __init__(self, config: Qwen35Config, weights: WeightSource, prefix: str, rotary: Rotary) -> None:
        self._head_dim = config.head_dim
        self._groups = config.num_attention_heads // config.num_key_value_heads
        self._scaling = config.head_dim**-0.5
        self._eps = config.rms_norm_eps
        self._rotary = rotary
        self._q_proj = weights.tensor(f"{prefix}q_proj.weight")
        self._k_proj = weights.tensor(f"{prefix}k_proj.weight")
        self._v_proj = weights.tensor(f"{prefix}v_proj.weight")
        self._o_proj = weights.tensor(f"{prefix}o_proj.weight")
        self._q_norm = weights.tensor(f"{prefix}q_norm.weight")
        self._k_norm = weights.tensor(f"{prefix}k_norm.weight")

    def step(self, x: Tensor, position: int, state: object, carried: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """The output [1, 1, hidden] of x [1, 1, hidden] at `position`; attention carries no state from one position to
        the next beyond its cache, so `carried` passes through."""
        return self.piece(x, position, state), carried

    def piece(self, x: Tensor, start: int, state: object) -> Tensor:
        """The output [1, n, hidden] of x [1, n, hidden] at positions `start` onwards. Their keys and values are
        written into the cache, and each query reads every position up to its own."""
        cache = attention_state(state)
        query, key, value, gate = self._project(x, start, by_position=False)
        end = start + x.shape[1]
        cache.key[:, :, start:end] = key
        cache.value[:, :, start:end] = value
        return self._output(self._attend(query, start, cache), gate)

    def decode_row(self, x: Tensor, start: int, state: object, slot_indices: Tensor) -> Tensor:
        """The outputs [1, n, hidden] of a decode row x [1, n, hidden] at positions `start` onwards on a CUDA device,
        with the matrix products over the whole row, the norms per position, and each query row's attention on its own
        over the cache up to its position; `slot_indices` names Gated DeltaNet slots, which attention has none of."""
        del slot_indices
        cache = attention_state(state)
        query, key, value, gate = self._project(x, start, by_position=True)
        end = start + x.shape[1]
        cache.key[:, :, start:end] = key
        cache.value[:, :, start:end] = value
        rows = [
            self._attend(query[:, :, index : index + 1].contiguous(), start + index, cache)
            for index in range(x.shape[1])
        ]
        return self._output(torch.cat(rows, dim=1), gate)

    def _project(self, x: Tensor, start: int, *, by_position: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The query and the key [1, heads, n, head dim] normalised and rotated, the value [1, key-value heads, n,
        head dim] and the output gate [1, n, heads x head dim] of x [1, n, hidden] at positions `start` onwards, each
        position's norms on their own when `by_position`."""
        shape = x.shape[:-1]
        query, gate = torch.chunk(kernels.linear(x, self._q_proj).view(*shape, -1, self._head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*shape, -1)
        heads = (*shape, -1, self._head_dim)

        def query_norm(rows: Tensor) -> Tensor:
            return rms_norm(rows, self._q_norm, self._eps)

        def key_norm(rows: Tensor) -> Tensor:
            return rms_norm(rows, self._k_norm, self._eps)

        query, key = query.view(heads), kernels.linear(x, self._k_proj).view(heads)
        if by_position:
            query, key = per_position(query_norm, query), per_position(key_norm, key)
        else:
            query, key = query_norm(query), key_norm(key)
        value = kernels.linear(x, self._v_proj).view(heads).transpose(1, 2)
        cos, sin = self._rotary.angles(start, x.shape[1], x.dtype)
        query = _rotate(query.transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
        key = _rotate(key.transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
        return query, key, value, gate

    def _attend(self, query: Tensor, start: int, cache: AttentionState) -> Tensor:
        """The attention of the queries [1, heads, n, head dim] at positions `start` onwards over the cache up to the
        last of them, each reading the positions at or before its own, as [1, n, heads, head dim]."""
        count = query.shape[2]
        end = start + count
        keys = _repeat_heads(cache.key[:, :, :end], self._groups)
        values = _repeat_heads(cache.value[:, :, :end], self._groups)
        scores = torch.matmul(query, keys.transpose(2, 3)) * self._scaling
        scores = scores + causal_mask(start, count, end, query.dtype, query.device)
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(weights, values).transpose(1, 2).contiguous()

    def _output(self, attended: Tensor, gate: Tensor) -> Tensor:
        """The attended values [1, n, heads, head dim] joined per position, times the sigmoid of the gate, through the
        output projection, giving [1, n, hidden]."""
        shape = gate.shape[:-1]
        out = attended.reshape(*shape, -1).contiguous() * torch.sigmoid(gate)
        return kernels.linear(out, self._o_proj)
