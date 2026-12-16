"""The hyper-connections of DeepSeek V4 keep four residual streams, mixed into each sub-layer and back, then collapsed.

Precedent: `Block.hc_pre`, `Block.hc_post` and `Block.hc_head` in DeepSeek's `inference/model.py` (MIT), the same
operations in the same order. A stage carries the four streams, [positions, 4, dim] in bf16, from layer to layer and
across every stage boundary; `pre` reduces them to one sub-layer input with Sinkhorn-normalised weights, `post` expands
the sub-layer's output back into four and mixes the residual streams, and `head` collapses them before the output head.
A stage's frame takes the frame operators instead (`kernels.hc_pre_rows`, `kernels.hc_post_pre_rows` and
`kernels.hc_post_rows`, called by `Block.attention_half_rows` and `Block.ffn_half_rows`), each mix fused with its
sub-layer's norm and, past a stage's first mix, with the post before it; a row may round differently by the frame's row
count. Left out: the module wrappers; the parameters are tensors the caller holds.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamMix:
    """One mixer's parameters, all fp32: `fn` [mix, hc * dim], `scale` [3] or [1] for a head, `base` [mix]."""

    fn: Tensor
    scale: Tensor
    base: Tensor


def mean_square_rsqrt(flat: Tensor, norm_eps: float) -> Tensor:
    """rsqrt(mean(flat^2) + eps) over the last dim of the flattened fp32 streams, [b, s, 1]."""
    return torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)


def _mixes(x: Tensor, mix: StreamMix, norm_eps: float) -> tuple[Tensor, Tensor]:
    """The streams flattened to fp32, [b, s, hc * dim], and the mixer's logits scaled by their RMS."""
    flat = x.flatten(2).float()
    return flat, F.linear(flat, mix.fn) * mean_square_rsqrt(flat, norm_eps)


def hc_pre(
    x: Tensor, mix: StreamMix, *, hc_mult: int, iterations: int, norm_eps: float, hc_eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    """The sub-layer input from the streams x [b, s, hc, dim], with the post weights [b, s, hc] and the combination
    matrix [b, s, hc, hc] that `hc_post` applies to the sub-layer's output."""
    shape, dtype = x.size(), x.dtype
    flat, mixes = _mixes(x, mix, norm_eps)
    pre, post, comb = kernels.hc_split_sinkhorn(mixes, mix.scale, mix.base, hc_mult, iterations, hc_eps)
    y = torch.sum(pre.unsqueeze(-1) * flat.view(shape), dim=2)
    return y.to(dtype), post, comb


def hc_post(x: Tensor, residual: Tensor, post: Tensor, comb: Tensor) -> Tensor:
    """The streams after a sub-layer: its output x [b, s, dim] weighted into each stream, plus the residual streams
    [b, s, hc, dim] mixed by `comb`, in x's dtype."""
    y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
    return y.type_as(x)


def hc_head(x: Tensor, mix: StreamMix, *, norm_eps: float, hc_eps: float) -> Tensor:
    """The streams x [b, s, hc, dim] collapsed to one [b, s, dim] with sigmoid weights, before a norm and a head."""
    shape, dtype = x.size(), x.dtype
    flat, mixes = _mixes(x, mix, norm_eps)
    pre = torch.sigmoid(mixes * mix.scale + mix.base) + hc_eps
    y = torch.sum(pre.unsqueeze(-1) * flat.view(shape), dim=2)
    return y.to(dtype)
