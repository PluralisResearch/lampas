"""Qwen3.5's Gated DeltaNet is the token mixer of its linear-attention layers. It runs a short convolution over the
packed query, key and value, then the gated delta rule on a recurrent state, then a gated norm.

Precedent: `Qwen3_5GatedDeltaNet.forward` in transformers' `models/qwen3_5/modeling_qwen3_5.py` at 5.10.1 (Apache-2.0),
the same operations in the same order, through the operators of `pluralis.engine.kernels`, which on the CPU are
transformers' own pure-torch bodies (`kernels.gated_delta`). The packed projection's output is convolved per channel
with the kernel of width w and passed through SiLU; it splits into the query, the key (16 heads of 128 in Qwen3.8, 2 in
the tiny configuration) and the value (48 heads of 128, 6); the query and key heads repeat to the value heads, three
adjacent value heads to each; the write strength is beta = sigmoid(b) and the decay g = -exp(A_log) x softplus(a +
dt_bias); the delta rule normalises the query and the key and reads the state; the output is the gated norm of each
value head's read, the norm before the SiLU gate, then the output projection. The reference takes its one-position path
for a single position with state before it and its chunk path for anything else. This layer has both, and the stage
model picks by the frame's operation. `step` runs one position of a decode row against the state after the position
before it, through the convolution's one-step update and the recurrent form of the rule, and `piece` runs a prompt
chunk of any length through the causal convolution and the chunk form, from the state the chunk follows or from zeros
at the sequence's start. `decode_row` runs a whole decode row on a CUDA device, its matrix products over every position
at once through the GEMM whose rows keep their bits at any row count, the convolution and the gated norm one position
at a time, and the rule through the recurrent kernel over the row, which writes the state after each position into its
slot, so each row equals the row a frame of that one position gives (QVERIFY-1). Each keeps what the next row reads:
the convolution inputs in the window's columns, and the state after each position it computes (`step`, `decode_row`) or
after its last position (`piece`) in its slot (`state.LinearState`). Left out: the padding mask of a batch (one
sequence per call) and the packed-sequence arguments.
"""

from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.plugins.qwen3_5.config import CHUNK_TILE, Qwen35Config
from pluralis.engine.plugins.qwen3_5.norm import gated_rms_norm
from pluralis.engine.plugins.qwen3_5.state import LinearState, linear_state
from pluralis.engine.plugins.qwen3_5.weights import WeightSource

# why: the rule's inputs after the convolution, as the reference names them, before they reach the kernels
type RuleInputs = tuple[Tensor, Tensor, Tensor, Tensor, Tensor]

# why: one sequence per call, the reference's batch of one
_BATCH: Final = 1


class LinearAttention:
    """One Gated DeltaNet layer's token mixer, `prefix` naming its weights (`model.language_model.layers.0.
    linear_attn.`)."""

    def __init__(self, config: Qwen35Config, weights: WeightSource, prefix: str) -> None:
        self._key_heads = config.linear_num_key_heads
        self._value_heads = config.linear_num_value_heads
        self._key_dim = config.linear_key_head_dim
        self._value_dim = config.linear_value_head_dim
        self._key_width = self._key_heads * self._key_dim
        self._value_width = self._value_heads * self._value_dim
        self._kernel = config.linear_conv_kernel_dim
        self._eps = config.rms_norm_eps
        self._in_proj_qkv = weights.tensor(f"{prefix}in_proj_qkv.weight")
        self._in_proj_z = weights.tensor(f"{prefix}in_proj_z.weight")
        self._in_proj_b = weights.tensor(f"{prefix}in_proj_b.weight")
        self._in_proj_a = weights.tensor(f"{prefix}in_proj_a.weight")
        self._conv = weights.tensor(f"{prefix}conv1d.weight").squeeze(1)
        self._a_log = weights.tensor(f"{prefix}A_log")
        self._dt_bias = weights.tensor(f"{prefix}dt_bias")
        self._norm = weights.tensor(f"{prefix}norm.weight")
        self._out_proj = weights.tensor(f"{prefix}out_proj.weight")

    def step(self, x: Tensor, position: int, state: object, carried: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """The output [1, 1, hidden] of x [1, 1, hidden] at `position`, and the recurrent state after it in fp32, which
        is also kept in its slot. `carried` is the state after the position before, when the same row computed it; a
        row's first position reads it from its slot instead."""
        layer = linear_state(state)
        mixed = kernels.linear(x, self._in_proj_qkv).transpose(1, 2)
        gate, write, decay = self._projections(x)
        convolved = self._convolve(mixed, position, layer)
        query, key, value, g, beta = self._rule_inputs(convolved, write, decay)
        initial = layer.state_after(position - 1) if carried is None else carried
        out, after = kernels.recurrent_gated_delta_rule(query, key, value, g, beta, initial)
        layer.keep_state(position, after)
        return self._output(out, gate), after

    def decode_row(self, x: Tensor, start: int, state: object, slot_indices: Tensor) -> Tensor:
        """The outputs [1, n, hidden] of a decode row x [1, n, hidden] at positions `start` onwards on a CUDA device:
        each position's convolution and gated norm on its own, every matrix product and the rule over the whole row,
        the state after each position written into the slot `slot_indices` names for it ([K + 1],
        `state.row_slots`)."""
        layer = linear_state(state)
        positions = range(x.shape[1])
        mixed = kernels.linear(x, self._in_proj_qkv).transpose(1, 2)
        gate, write, decay = self._projections(x)
        columns = [self._convolve(mixed[:, :, index : index + 1], start + index, layer) for index in positions]
        query, key, value, g, beta = self._rule_inputs(torch.cat(columns, dim=-1), write, decay)
        out = kernels.recurrent_gated_delta_rule_in_slots(query, key, value, g, beta, layer.recurrent, slot_indices)
        normed = [self._gated_norm(out[:, index : index + 1], gate[:, index : index + 1]) for index in positions]
        return kernels.linear(torch.cat(normed, dim=1), self._out_proj)

    def piece(self, x: Tensor, start: int, state: object) -> Tensor:
        """The output [1, n, hidden] of the prompt chunk x [1, n, hidden] at positions `start` onwards, through the
        chunk form, after the state the chunk follows, or from zeros at position 0; the state after its last position
        is kept in that position's slot."""
        layer = linear_state(state)
        count = x.shape[1]
        mixed = kernels.linear(x, self._in_proj_qkv).transpose(1, 2)
        gate, write, decay = self._projections(x)
        context = None if start == 0 else layer.context(start, self._kernel)
        convolved = kernels.causal_conv1d(mixed, context, self._conv)
        layer.keep_inputs(start, mixed)
        query, key, value, g, beta = self._rule_inputs(convolved, write, decay)
        initial = None if start == 0 else layer.state_after(start - 1)
        out, after = kernels.chunk_gated_delta_rule(query, key, value, g, beta, initial, CHUNK_TILE)
        layer.keep_state(start + count - 1, after)
        return self._output(out, gate)

    def _convolve(self, mixed: Tensor, position: int, layer: LinearState) -> Tensor:
        """The convolution [1, packed, 1] of one position's packed inputs `mixed` [1, packed, 1] after the window's
        columns before it; the inputs then take their own column."""
        convolved = kernels.causal_conv1d_update(mixed, layer.context(position, self._kernel), self._conv)
        layer.keep_inputs(position, mixed)
        return convolved

    def _projections(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The output gate z [1, n, value heads, value dim], and the write-strength and decay inputs b and a
        [1, n, value heads], each projected from x [1, n, hidden]."""
        gate = kernels.linear(x, self._in_proj_z).reshape(_BATCH, x.shape[1], -1, self._value_dim)
        return gate, kernels.linear(x, self._in_proj_b), kernels.linear(x, self._in_proj_a)

    def _rule_inputs(self, convolved: Tensor, write: Tensor, decay: Tensor) -> RuleInputs:
        """The delta rule's query, key, value, decay g and write strength beta from the convolved channels
        [1, packed, n]. Query and key heads repeat to the value heads. Here g = -exp(A_log) x softplus(a + dt_bias)
        in fp32, and beta = sigmoid(b)."""
        count = convolved.shape[-1]
        query, key, value = torch.split(
            convolved.transpose(1, 2), [self._key_width, self._key_width, self._value_width], dim=-1
        )
        query = query.reshape(_BATCH, count, -1, self._key_dim)
        key = key.reshape(_BATCH, count, -1, self._key_dim)
        value = value.reshape(_BATCH, count, -1, self._value_dim)
        beta = write.sigmoid()
        g = -self._a_log.float().exp() * F.softplus(decay.float() + self._dt_bias)
        repeats = self._value_heads // self._key_heads
        if repeats > 1:
            query = query.repeat_interleave(repeats, dim=2)
            key = key.repeat_interleave(repeats, dim=2)
        return query, key, value, g, beta

    def _gated_norm(self, out: Tensor, gate: Tensor) -> Tensor:
        """The gated norm of each value head's read `out` [1, n, value heads, value dim] with its gate z, as
        [1, n, value width]."""
        count = out.shape[1]
        normed = gated_rms_norm(
            out.reshape(-1, self._value_dim), gate.reshape(-1, self._value_dim), self._norm, self._eps
        )
        return normed.reshape(_BATCH, count, -1)

    def _output(self, out: Tensor, gate: Tensor) -> Tensor:
        """The gated norm of each value head's read `out` [1, n, value heads, value dim] with its gate, then the
        output projection, giving [1, n, hidden]."""
        return kernels.linear(self._gated_norm(out, gate), self._out_proj)
