"""The RMS norm every DeepSeek V4 layer kind applies to the sub-layer inputs, the query and key latents, the compressed
entries, the output head and the drafter's projection.

Precedent: `RMSNorm.forward` in DeepSeek's `inference/model.py` (MIT), the same operations in the same order: the input
in fp32, its mean square over the last dim, the reciprocal square root, the fp32 weight, then the input's dtype. A
stage normalises all of a frame's rows in one call, so a row may round differently by the frame's row count. Left out:
the module wrapper; the weight is a tensor the caller holds.
"""

import torch
from torch import Tensor


def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """x / sqrt(mean(x^2) + eps) times `weight` over the last dim, computed in fp32 and returned in x's dtype."""
    dtype = x.dtype
    x = x.float()
    variance = x.square().mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return (weight * x).to(dtype)
