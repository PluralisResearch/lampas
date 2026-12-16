"""The two RMS norms of Qwen3.5: the zero-centred norm of each sub-layer's input, the attention heads' queries and
keys, the final output and the MTP layer's inputs and output; and the gated norm after the Gated DeltaNet's rule.

Precedent: `Qwen3_5RMSNorm.forward` and `Qwen3_5RMSNormGated.forward` in transformers' `models/qwen3_5/
modeling_qwen3_5.py` at 5.10.1 (Apache-2.0), the same operations in the same order. The zero-centred norm normalises in
fp32 and multiplies by one plus its weight in fp32 before it returns to the input's dtype. The gated norm normalises in
fp32, returns to the input's dtype and multiplies by its weight there, then multiplies by the SiLU of the gate in fp32,
so the norm comes before the gate. A decode row normalises each position on its own (`per_position`), since torch's
CUDA reduction picks its block shape from the number of rows it reduces (`setReduceConfig` in
`ATen/native/cuda/Reduce.cuh`), so a mean over a frame of K + 1 rows can round a row differently from the same row
alone. Left out: the module wrappers; the weight is a tensor the caller holds.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor


def per_position(fn: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """`fn` on each position of x [1, n, ...] alone, the results joined along the positions, so a reduction inside
    `fn` runs on the shape one position has, whatever n is."""
    return torch.cat([fn(x[:, index : index + 1]) for index in range(x.shape[1])], dim=1)


def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """x / sqrt(mean(x^2) + eps) times (1 + weight) over the last dim, computed in fp32 and returned in x's dtype."""
    normed = x.float()
    normed = normed * torch.rsqrt(normed.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * (1.0 + weight.float())).type_as(x)


def gated_rms_norm(x: Tensor, gate: Tensor, weight: Tensor, eps: float) -> Tensor:
    """x / sqrt(mean(x^2) + eps) over the last dim, times `weight` in x's dtype, then times SiLU(gate) in fp32,
    returned in x's dtype."""
    dtype = x.dtype
    normed = x.to(torch.float32)
    variance = normed.pow(2).mean(-1, keepdim=True)
    normed = normed * torch.rsqrt(variance + eps)
    normed = weight * normed.to(dtype)
    normed = normed * F.silu(gate.to(torch.float32))
    return normed.to(dtype)
