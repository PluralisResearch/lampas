"""The declared algorithms of kernels the gpu lane holds to MARGIN-1, written in float64 as the oracles a kernel's
error is measured against (`reference.outside_margins`): the Hadamard rotation and V4's sparse attention. Each is
the formula of the engine's CPU reference (`pluralis.engine.kernels.reference`) for the same operands, written again
here so the oracle never reads the code it judges.
"""

import torch
from torch import Tensor


def hadamard64(x: Tensor) -> Tensor:
    """The orthonormal Hadamard rotation of x's last dim, a power of two, in fp64 on x's device: x times Sylvester's
    matrix over the square root of the width, the matrix built from [[1, 1], [1, -1]] by Kronecker products."""
    width = x.size(-1)
    matrix = torch.ones(1, 1, dtype=torch.float64, device=x.device)
    sign = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64, device=x.device)
    while matrix.size(0) < width:
        matrix = torch.kron(sign, matrix)
    return x.double() @ matrix * width**-0.5


def sparse_attention64(q: Tensor, kv: Tensor, sink: Tensor, lanes: Tensor, scale: float) -> Tensor:
    """The sparse attention's formula in fp64 (`reference.sparse_attention`): each head of each query q [1, s, heads,
    d] over the cache rows kv [1, n, d] its lanes [1, s, k] name, -1 for none, with the head's sink in the softmax's
    denominator, [1, s, heads, d]. A sum over a set of lanes, so its result doesn't depend on their order."""
    valid = (lanes >= 0).unsqueeze(2)
    gathered = kv[0, lanes[0].clamp_min(0).long()].double().unsqueeze(0)
    logits = torch.einsum("bshd,bskd->bshk", q.double(), gathered).mul(scale).masked_fill(~valid, float("-inf"))
    sinks = sink.double().view(1, 1, -1)
    peak = torch.maximum(logits.amax(dim=-1), sinks)
    weights = (logits - peak.unsqueeze(-1)).exp()
    total = weights.sum(dim=-1) + (sinks - peak).exp()
    return torch.einsum("bshk,bskd->bshd", weights, gathered) / total.unsqueeze(-1)
