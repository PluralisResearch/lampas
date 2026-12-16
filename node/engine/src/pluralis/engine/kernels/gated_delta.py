"""The Gated DeltaNet's operators in plain torch are Qwen3.5's short convolution and its gated delta rule, in its
recurrent form for one position at a time and its chunk form for a prompt chunk.

Precedent: the pure-torch bodies in transformers' `models/qwen3_5/modeling_qwen3_5.py` at 5.10.1 (Apache-2.0, the Qwen
Team and the HuggingFace team), the functions that run when neither flash-linear-attention nor causal-conv1d is
installed: `torch_causal_conv1d_update`, the multi-token convolution of `Qwen3_5GatedDeltaNet.forward`, `l2norm`,
`torch_recurrent_gated_delta_rule` and `torch_chunk_gated_delta_rule`, the same operations in the same order, so the
plugin's rows equal the reference's bit for bit. Changed from them: the state a convolution reads comes in as an
argument and is not written back, since the caller keeps its own window; the delta rule always normalises its query
and key (`use_qk_l2norm_in_kernel`, which the reference's layer always sets) and always returns the final state; and
the chunk form's unused second mask is left out. The recurrent form runs its positions in order with the state in
fp32, so one call over several positions and as many one-position calls give the same bits; the chunk form computes a
chunk's positions together and gives other bits. `recurrent_gated_delta_rule_in_slots` runs a decode row through the
recurrent form with the state kept in slots, the CPU reference of the GPU's recurrent kernel. The convolutions run on
a CUDA device as they are, through torch's own kernels, as the reference does there without causal-conv1d; the delta
rule's CUDA kernels are `triton_gated_delta`. Left out: the batch dimension beyond one and the packed-sequence
arguments.
"""

from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

# why: the reference's epsilon for the query and key's L2 norm, FLA's value, apart from the layer norm's
L2NORM_EPS: Final = 1e-6
F32: Final = torch.float32


def causal_conv1d_update(x: Tensor, context: Tensor, weight: Tensor) -> Tensor:
    """The convolution of one position, x [1, C, 1] after the kernel's preceding inputs `context` [1, C, w].
    Each channel is convolved with its row of `weight` [C, w], then SiLU, giving [1, C, 1] in x's dtype."""
    window = torch.cat([context, x], dim=-1).to(weight.dtype)
    out = F.conv1d(window, weight.unsqueeze(1), None, padding=0, groups=x.shape[1])
    return F.silu(out[:, :, -x.shape[-1] :]).to(x.dtype)


def causal_conv1d(x: Tensor, context: Tensor | None, weight: Tensor) -> Tensor:
    """The convolution of a chunk of positions x [1, C, n]. It is causal, so each position reads the w - 1 inputs
    before it, from `context` [1, C, w] when the chunk follows earlier positions and zeros at the sequence's start
    (`context` None). Each channel uses its row of `weight` [C, w], then SiLU, giving [1, C, n] in x's dtype."""
    window = x if context is None else torch.cat([context, x], dim=-1)
    padded = F.conv1d(window, weight.unsqueeze(1), None, padding=weight.shape[-1] - 1, groups=x.shape[1])
    out = F.silu(padded[:, :, : window.shape[-1]])
    return out if context is None else out[:, :, -x.shape[-1] :]


def l2norm(x: Tensor, dim: int = -1, eps: float = L2NORM_EPS) -> Tensor:
    """x over its L2 norm along `dim`, by the reciprocal square root of the sum of squares plus `eps`, in x's dtype."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def _float_heads_first(*tensors: Tensor) -> list[Tensor]:
    """Each of [b, n, h, ...] as [b, h, n, ...], contiguous, in fp32."""
    return [tensor.transpose(1, 2).contiguous().to(F32) for tensor in tensors]


def recurrent_gated_delta_rule(
    query: Tensor, key: Tensor, value: Tensor, g: Tensor, beta: Tensor, initial_state: Tensor
) -> tuple[Tensor, Tensor]:
    """The gated delta rule over positions in order from `initial_state` [b, h, dk, dv] in fp32. Per position the
    state decays by exp(g), takes beta times the gap between the value and what it recalls for the key, and gives its
    read of the query. query and key [b, n, h, dk], value [b, n, h, dv], g and beta [b, n, h]; returns the output
    [b, n, h, dv] in the query's dtype and the state after the last position, in fp32."""
    dtype = query.dtype
    query, key = l2norm(query), l2norm(key)
    query, key, value, beta, g = _float_heads_first(query, key, value, beta, g)
    batch_size, heads, positions, _ = key.shape
    query = query * (1 / (query.shape[-1] ** 0.5))
    out = torch.zeros(batch_size, heads, positions, value.shape[-1], dtype=value.dtype, device=value.device)
    state = initial_state.to(value)
    for i in range(positions):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)
        state = state * g_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * q_t.unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).contiguous().to(dtype), state


def recurrent_gated_delta_rule_in_slots(
    query: Tensor, key: Tensor, value: Tensor, g: Tensor, beta: Tensor, slots: Tensor, indices: Tensor
) -> Tensor:
    """The gated delta rule over a decode row's n positions with the state kept in slots, as the GPU's recurrent kernel
    keeps it. The row starts from the state in slot `indices[-1]`, each position runs alone through
    `recurrent_gated_delta_rule` from the state the position before it left, in fp32, and the state after the row's
    t-th position is copied into slot `indices[t]`. `slots` [S, 1, h, dk, dv] in fp32, transformers' key-major layout;
    `indices` [K + 1] integers, n <= K + 1. Returns the output [1, n, h, dv] in the query's dtype."""
    order = indices.tolist()
    state = slots[order[-1]]
    outputs: list[Tensor] = []
    for t in range(query.shape[1]):
        step = slice(t, t + 1)
        out, state = recurrent_gated_delta_rule(
            query[:, step], key[:, step], value[:, step], g[:, step], beta[:, step], state
        )
        slots[order[t]].copy_(state)
        outputs.append(out)
    return torch.cat(outputs, dim=1)


def chunk_gated_delta_rule(
    query: Tensor, key: Tensor, value: Tensor, g: Tensor, beta: Tensor, initial_state: Tensor | None, chunk: int
) -> tuple[Tensor, Tensor]:
    """The gated delta rule over the positions of a prompt chunk at once, in tiles of `chunk` positions from the
    chunk's first one. It starts from `initial_state` [b, h, dk, dv] in fp32, or from zeros at the sequence's start.
    Within a tile the rule's triangular system is solved by forward substitution and applied as matrix products, and
    the state carries from tile to tile. The shapes and the returns are `recurrent_gated_delta_rule`'s."""
    dtype = query.dtype
    query, key = l2norm(query), l2norm(key)
    query, key, value, beta, g = _float_heads_first(query, key, value, beta, g)
    batch_size, heads, positions, key_width = key.shape
    value_width = value.shape[-1]
    padding = (chunk - positions % chunk) % chunk
    query, key, value = (F.pad(tensor, (0, 0, 0, padding)) for tensor in (query, key, value))
    beta, g = F.pad(beta, (0, padding)), F.pad(g, (0, padding))
    tiles = (positions + padding) // chunk
    query = query * (1 / (query.shape[-1] ** 0.5))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = (
        tensor.reshape(tensor.shape[0], tensor.shape[1], -1, chunk, tensor.shape[-1])
        for tensor in (query, key, value, k_beta, v_beta)
    )
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk).cumsum(dim=-1)
    upper = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool, device=query.device), diagonal=0)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(upper, 0)
    for i in range(1, chunk):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    state = (
        torch.zeros(batch_size, heads, key_width, value_width, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    out = torch.zeros_like(value)
    for i in range(tiles):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_new = v_i - (k_cumdecay[:, :, i]) @ state
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ state
        out[:, :, i] = attn_inter + attn @ v_new
        state = (
            state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )
    out = out.reshape(out.shape[0], out.shape[1], -1, out.shape[-1])[:, :, :positions]
    return out.transpose(1, 2).contiguous().to(dtype), state
