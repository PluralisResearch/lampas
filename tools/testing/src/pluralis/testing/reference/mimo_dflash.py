"""vLLM's DFlash speculator written out for the MiMo-V2 plugin's drafter, the oracle and the reference implementation
the ring lane grades it against (MMODEL-3).

The source is vLLM 0.31.0's `model_executor/models/qwen3_dflash.py`: `combine_hidden_states` and
`precompute_and_store_context_kv` for the context, `DFlashQwen3DecoderLayer` and `DFlashQwen3Attention` for a block,
and its speculator's block of the anchor's embedding and the mask embedding (`v1/worker/gpu/spec_decode/dflash/`). One
function, `slot_logits`, computes a block's logits from the raw taps and rebuilds the whole context at each call:

- The context. The taps after each tapped layer, joined in the drafter's tap order, through `fc` and `hidden_norm`;
  each layer's context key is RoPE(k_norm(W_k c)) and its value W_v c times the value scale, with no input norm.
- A block at positions a to a + block - 1: the target's embedding of the anchor's token, then the mask embedding in
  every other row. Each layer is a pre-norm block: per-head q_norm and k_norm, rotate-half RoPE on the first
  `rotary_dim` of each head at absolute positions, the values scaled, attention over the context and the block with
  the head's sink logit as one more term of the softmax's denominator, a query at q reading keys from
  q - (window - 1) on and every key of the block; o_proj and the residual, the post-attention norm, the SiLU MLP and
  the residual; then the drafter's own norm. A slot's logits are the target's output head over the block's row after
  the anchor's. The first layer's residual is the block's rows, which an update of zeros added in the wide dtype
  leaves exact.

It runs at one of two precisions. `ORACLE` computes and keeps every value in float64, the declared algorithm.
`VLLM_BF16` rounds where vLLM's default serving rounds, the reference implementation whose own error the kernel rule
scales: every product of bf16 operands gives a bf16 output; the forward runs under torch.compile, whose inductor fuses
each chain of norms and elementwise operations between two products and computes it in fp32 with one rounding, so a
fused residual add normalises the fp32 sum and carries the rounded sum; the context path runs vLLM's own CUDA kernels,
the norm and the rotation each rounding once; the rotary tables are bf16, computed in fp32; and the attention, as
FlashAttention computes it, keeps its scores, the sink, the running maximum and the sum in fp32 and rounds the
unnormalised weights to bf16 for their product with the values. Nothing here imports the plugin's drafter, so the
oracle never runs the code it grades.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.plugins.mimo_v2.config import MiMoConfig
from pluralis.engine.plugins.mimo_v2.weights import (
    DRAFTER,
    DRAFTER_NORM,
    EMBEDDING,
    FC,
    HIDDEN_NORM,
    MASK_EMBEDDING,
    OUTPUT_HEAD,
    WeightSource,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Precision:
    """Where the speculator rounds: every value it keeps (a product's output, a chain's result, the residual, a
    context key or value) is rounded to `kept`, and every chain of norms and elementwise operations computes in
    `wide`."""

    kept: torch.dtype
    wide: torch.dtype


ORACLE: Final = Precision(kept=torch.float64, wide=torch.float64)
VLLM_BF16: Final = Precision(kept=torch.bfloat16, wide=torch.float32)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Rules:
    """What every step of one call shares: the precision, the configuration's norm epsilon and the drafter's rotary
    tables over the positions the call reaches."""

    precision: Precision
    eps: float
    cos: Tensor
    sin: Tensor

    def kept(self, x: Tensor) -> Tensor:
        """`x` rounded to the kept dtype and widened again, as the next chain reads a kept value."""
        return x.to(self.precision.kept).to(self.precision.wide)

    def product(self, x: Tensor, weight: Tensor) -> Tensor:
        """x times weight transposed, operands and output in the kept dtype, widened for the next chain."""
        kept = self.precision.kept
        return F.linear(x.to(kept), weight.to(kept)).to(self.precision.wide)

    def norm(self, x: Tensor, gain: Tensor) -> Tensor:
        """RMSNorm over the last dimension with the gain applied, in the wide dtype, unrounded."""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * gain.to(self.precision.wide)

    def rotate(self, x: Tensor, positions: slice) -> Tensor:
        """x [n, heads, head_dim] at `positions`: rotate-half RoPE over the first `rotary_dim` of each head, pairing
        dimension i with i + rotary_dim / 2, in the wide dtype, unrounded; the rest of each head passes through."""
        cos, sin = self.cos[positions, None], self.sin[positions, None]
        half = cos.shape[-1] // 2
        first, second = x[..., :half], x[..., half : 2 * half]
        turned_first = first * cos[..., :half] - second * sin[..., :half]
        turned_second = second * cos[..., half:] + first * sin[..., half:]
        return torch.cat((turned_first, turned_second, x[..., 2 * half :]), -1)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Block:
    """A block between two layers: its anchor's position, the normalised context rows [anchor, hidden], which keys
    each of its rows reads ([block, anchor + block], the context's then the block's), the residual and the last
    layer's output."""

    anchor: int
    context: Tensor
    allowed: Tensor
    residual: Tensor
    update: Tensor


def _tables(config: MiMoConfig, positions: int, precision: Precision, device: torch.device) -> tuple[Tensor, Tensor]:
    """The rotary cos and sin [positions, rotary_dim] of the drafter on `device`, as vLLM's `RotaryEmbedding` builds
    its cache: angles position x theta^(-2i / rotary_dim) in the wide dtype, each half repeated, kept, then widened."""
    drafter, wide = config.drafter, precision.wide
    exponents = torch.arange(0, drafter.rotary_dim, 2, dtype=wide, device=device) / drafter.rotary_dim
    angles = torch.outer(torch.arange(positions, dtype=wide, device=device), 1.0 / drafter.rope_theta**exponents)
    angles = torch.cat((angles, angles), -1)
    return angles.cos().to(precision.kept).to(wide), angles.sin().to(precision.kept).to(wide)


def _attend(rules: _Rules, q: Tensor, keys: Tensor, values: Tensor, allowed: Tensor, sink: Tensor) -> Tensor:
    """q [n, heads, d] over keys and values [length, kv heads, d] where `allowed` [n, length] is true, with the sink
    logit [heads], to [n, heads x d], kept. Query head h reads key-value head h // (heads / kv heads)."""
    rows, heads, width = q.shape
    group = heads // keys.shape[1]
    keys, values = keys.repeat_interleave(group, dim=1), values.repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, keys) * width**-0.5
    scores = scores.masked_fill(~allowed, float("-inf"))
    sinks = sink.to(rules.precision.wide)[:, None, None].expand(heads, rows, 1)
    terms = torch.cat((scores, sinks), -1)
    weights = torch.exp(terms - terms.amax(-1, keepdim=True))
    mixed = torch.einsum("hqk,khd->qhd", rules.kept(weights[..., :-1]), values) / weights.sum(-1).T[..., None]
    return rules.kept(mixed.reshape(rows, heads * width))


def _layer(rules: _Rules, tensor: Callable[[str], Tensor], config: MiMoConfig, index: int, step: _Block) -> _Block:
    """Draft layer `index` over the block `step`: its context keys and values from `step.context`, then the block's
    rows through the layer."""
    drafter, prefix = config.drafter, f"{DRAFTER}layers.{index}."
    kv_heads, heads, width = drafter.num_key_value_heads, drafter.num_attention_heads, drafter.head_dim

    def projected(x: Tensor, name: str, count: int) -> Tensor:
        return rules.product(x, tensor(f"{prefix}self_attn.{name}_proj.weight")).view(len(x), count, width)

    def gain(name: str) -> Tensor:
        return tensor(f"{prefix}{name}.weight")

    # why: the context path runs vLLM's CUDA norm and rotation kernels outside the compiled graph, each rounding once
    context_k = rules.kept(rules.norm(projected(step.context, "k", kv_heads), gain("self_attn.k_norm")))
    context_keys = rules.kept(rules.rotate(context_k, slice(0, step.anchor)))
    context_values = rules.kept(projected(step.context, "v", kv_heads) * config.attention_value_scale)
    summed = step.update + step.residual
    residual, x = rules.kept(summed), rules.kept(rules.norm(summed, gain("input_layernorm")))
    block = slice(step.anchor, step.anchor + len(x))
    q = rules.kept(rules.rotate(rules.norm(projected(x, "q", heads), gain("self_attn.q_norm")), block))
    k = rules.kept(rules.rotate(rules.norm(projected(x, "k", kv_heads), gain("self_attn.k_norm")), block))
    v = rules.kept(projected(x, "v", kv_heads) * config.attention_value_scale)
    sink = tensor(f"{prefix}self_attn.attention_sink_bias")
    mixed = _attend(rules, q, torch.cat((context_keys, k)), torch.cat((context_values, v)), step.allowed, sink)
    summed = rules.product(mixed, tensor(f"{prefix}self_attn.o_proj.weight")) + residual
    residual, x = rules.kept(summed), rules.kept(rules.norm(summed, gain("post_attention_layernorm")))
    gate = rules.product(x, tensor(f"{prefix}mlp.gate_proj.weight"))
    up = rules.product(x, tensor(f"{prefix}mlp.up_proj.weight"))
    update = rules.product(rules.kept(F.silu(gate) * up), tensor(f"{prefix}mlp.down_proj.weight"))
    return _Block(anchor=step.anchor, context=step.context, allowed=step.allowed, residual=residual, update=update)


@torch.no_grad()
def slot_logits(
    config: MiMoConfig,
    weights: WeightSource,
    taps: Mapping[int, Tensor],
    anchor_position: int,
    anchor_token: int,
    precision: Precision,
) -> Tensor:
    """The logits [block - 1, vocab] in the wide dtype of the block anchored at `anchor_position` on `anchor_token`,
    its context built from rows 0 to `anchor_position - 1` of `taps`, {tapped layer: rows [positions, hidden] in
    bf16}, every tensor read from `weights` by the plugin's names, computed on the taps' device."""
    drafter, wide = config.drafter, precision.wide
    block = drafter.block_size
    device = taps[drafter.taps[0]].device
    cos, sin = _tables(config, anchor_position + block, precision, device)
    rules = _Rules(precision=precision, eps=config.rms_norm_eps, cos=cos, sin=sin)

    def tensor(name: str) -> Tensor:
        return weights.tensor(name).to(precision.kept)

    joined = torch.cat([taps[tap][:anchor_position] for tap in drafter.taps], -1).to(wide)
    context = rules.kept(rules.norm(rules.product(joined, tensor(FC)), tensor(HIDDEN_NORM)))
    queries = torch.arange(anchor_position, anchor_position + block, device=device)[:, None]
    keys = torch.arange(anchor_position + block, device=device)[None, :]
    rows = torch.cat([tensor(EMBEDDING)[anchor_token][None], tensor(MASK_EMBEDDING).expand(block - 1, -1)]).to(wide)
    step = _Block(
        anchor=anchor_position,
        context=context,
        allowed=queries - keys <= drafter.sliding_window - 1,
        residual=rows,
        update=torch.zeros_like(rows),
    )
    for index in range(drafter.num_hidden_layers):
        step = _layer(rules, tensor, config, index, step)
    final = rules.kept(rules.norm(step.update + step.residual, tensor(DRAFTER_NORM)))
    return rules.product(final[1:], tensor(OUTPUT_HEAD))
