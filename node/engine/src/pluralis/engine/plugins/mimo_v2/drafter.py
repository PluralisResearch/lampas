"""MiMo-V2's DFlash drafter sits at the tail. Its non-causal layers draft a whole block of tokens in one forward pass
from the target's taps, behind the drafter port.

Precedent: vLLM 0.31.0's DFlash speculator (`model_executor/models/qwen3_dflash.py`, Apache-2.0), whose
`precompute_and_store_context_kv` normalises and rotates every layer's context keys in one pass, and the port's other
drafters (`deepseek_v4/drafter.py`, `qwen3_5/mtp.py`) for the order refusals. The math is vLLM's:

- The context. The tail's taps are `fc` of the joined taps already, summed over the stages that hold them
  (`slots._step`), so a commit applies `hidden_norm` to each committed position's row, and each layer's context key is
  RoPE(k_norm(W_k c)) and its value W_v c times the value scale, with no input norm. Only committed positions enter
  the context.
- A block. Its rows are [anchor token, mask x (block - 1)] from the anchor's position on: the anchor's row is the
  target's embedding of the token, and each other row is the checkpoint's mask embedding, never the target's row of
  `mask_token_id`. Each layer is a Qwen3 pre-norm block: per-head q_norm and k_norm, rotate-half RoPE on the first
  `rotary_dim` of each head, the values scaled, attention over the context and the whole block with a learned sink
  logit per head in the softmax's denominator, non-causal inside the block, a query at q reading context keys from
  q - (window - 1) on; then o_proj, the residual, the post-attention norm, the SiLU MLP and the residual, and after the
  last layer the drafter's own norm. Each slot's logits are the target's bf16 output head over the block's row after
  the anchor's, widened to fp32.

A slot reads mask rows, not earlier drafts, so one forward pass gives every slot, and each slot's logits are its own
proposal law, so exact speculative sampling holds under both drafting rules. The pass always runs the full trained
block and `propose` sees its first `count` slots, since a shorter block attends to itself both ways and would draft
other tokens; a K above the block is the partition check's refusal.

Formats. Weights, products, the residual and the context rings are bf16, as vLLM serves them; every norm, rotation,
activation and the attention's scores and softmax compute in fp32. A chain of norms and elementwise operations between
two products rounds once, as vLLM's compiled forward does, and the queries and the block's own keys stay fp32 into the
scores. The attention reads the sink as one more fp32 score column and takes one softmax over each row; its weights
are rounded to bf16 for their product with the values, which accumulates in fp32. MMODEL-3 holds the slots' logits
within the kernel rule of vLLM's speculator in float64, the rule's scale the speculator's own error in bf16
(`pluralis.testing.reference.mimo_dflash`).

Cost. A decode step reads the drafter's weights and the output head once (5.5 GB and 1.9 GB of bf16 at
MiMo-V2.6-Pro-RL's shape), so its floor is that read at the card's DRAM rate, and eager torch adds a launch for every
operation. A commit normalises and rotates every layer's context keys in one pass over all layers, and a block reads
each layer's context ring in slot order, the mask naming each slot's position, so no ring is gathered into position
order. The projections stay one product each: a fused q/k/v or gate/up weight would be a second copy of those weights
beside the stage's load, about 3.1 GB on Pro's tail, to save three launches a layer.

A session's context keys and values are a ring of the drafter's window per layer (`state.drafter_descriptors`), each
position at its index modulo the window. A block's first query reads window - 1 positions back, so the ring holds every
key a block reads, and a commit longer than the ring writes only its last window positions, the only ones a later block
reads. So the drafter's `window` is the sliding window, and the tail advances a prompt's positions below its length
less the window, counting them without writing them (TAIL-5). The drafter refuses a commit, an advance or a block
anywhere but at the first uncommitted position (DRAFTER-1, DRAFTER-2), a block before any position is committed, and a
block whose verify row would end past the context. The tail commits the taps of the anchor and the kept drafts only
(`stage.tail`), so a rejected draft never enters the context and nothing is rolled back. Every operation is torch's,
eager on the backend's device, through `backend.forward` with one variant name for each pass. Left out: the GPU kernels
and the graph a round, the attention kernel with a block-end bound and the fused norms.

Unverified: the two passes on a CUDA device, which run the same torch operations as on the CPU and have no CUDA test
yet.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.plugins.mimo_v2.attention import Rotary
from pluralis.engine.plugins.mimo_v2.config import MiMoConfig
from pluralis.engine.plugins.mimo_v2.state import drafter_descriptors
from pluralis.engine.plugins.mimo_v2.weights import (
    DRAFTER,
    DRAFTER_NORM,
    EMBEDDING,
    HIDDEN_NORM,
    MASK_EMBEDDING,
    OUTPUT_HEAD,
    WeightSource,
)
from pluralis.engine.ports import ExecutionBackendPort

# why: the CUDA backend keys an eager family on each of the drafter's two passes; the CPU ignores them
COMMIT_VARIANT: Final = "dflash-commit"
DRAFT_VARIANT: Final = "dflash-draft"
BF16: Final = torch.bfloat16
F32: Final = torch.float32


class CommitOrderError(ValueError):
    """A commit or an advance that does not start at the first uncommitted position."""

    def __init__(self, start_position: int, committed: int) -> None:
        super().__init__(f"a commit from position {start_position}, with {committed} positions committed")


class AnchorError(ValueError):
    """A block anchored anywhere but at the first uncommitted position, or before any position is committed."""

    def __init__(self, anchor_position: int, committed: int) -> None:
        super().__init__(f"a block anchored at position {anchor_position}, with {committed} positions committed")


class DraftShapeError(ValueError):
    """A block whose verify row, the anchor and its drafts, would end past the context."""

    def __init__(self, count: int, anchor_position: int, max_positions: int) -> None:
        end = anchor_position + count + 1
        super().__init__(
            f"the verify row of {count} drafts from anchor {anchor_position} ends at position {end}, "
            f"past the {max_positions}-position context"
        )


class StateTypeError(TypeError):
    """A state that this drafter did not make was passed to it."""

    def __init__(self, state: object) -> None:
        super().__init__(f"the DFlash drafter takes the state its new_state made, not a {type(state).__name__}")


@dataclass(slots=True, kw_only=True)
class DFlashState:
    """A session's drafter state: each layer's context keys and values, [window, key-value heads, head_dim] in bf16,
    a position at its index modulo the window, and the count of committed positions."""

    keys: tuple[Tensor, ...]
    values: tuple[Tensor, ...]
    committed: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class _Shape:
    """The drafter's attention widths and the constants every layer shares."""

    heads: int
    kv_heads: int
    head_dim: int
    half: int
    eps: float
    value_scale: float

    @property
    def group(self) -> int:
        """The query heads that read one key-value head."""
        return self.heads // self.kv_heads


@dataclass(frozen=True, slots=True, kw_only=True)
class _Block:
    """What every layer of one block reads besides its own weights: the rotary cos and sin of the block's positions
    [block, 1, rotary_dim] in fp32, and the additive fp32 mask [block x group, window + block] over each ring slot
    then each of the block's own keys, a query row's position its index // group."""

    cos: Tensor
    sin: Tensor
    mask: Tensor


def _norm(x: Tensor, gain: Tensor, eps: float) -> Tensor:
    """RMSNorm of fp32 `x` over its last dimension with the fp32 gain applied, unrounded."""
    return F.rms_norm(x, (x.size(-1),), gain, eps)


def _rotate(x: Tensor, cos: Tensor, sin: Tensor, half: int) -> Tensor:
    """fp32 `x` [..., head_dim] rotated by rotate-half RoPE over its first 2 x `half` dimensions, which pair i with
    i + half, at the angles whose cos and sin [..., 2 x half] broadcast against it; the rest passes through."""
    turned = x[..., : 2 * half]
    partner = torch.cat((-x[..., half : 2 * half], x[..., :half]), -1)
    return torch.cat((torch.addcmul(turned * cos, partner, sin), x[..., 2 * half :]), -1)


class _DraftLayer:
    """DFlash layer `index`'s weights, the projections in bf16 and the norms' gains and the sink logits in fp32."""

    def __init__(self, config: MiMoConfig, weights: WeightSource, index: int, shape: _Shape) -> None:
        prefix = f"{DRAFTER}layers.{index}."
        attention, mlp = f"{prefix}self_attn.", f"{prefix}mlp."
        self.input_norm = weights.tensor(f"{prefix}input_layernorm.weight").to(F32)
        self.post_norm = weights.tensor(f"{prefix}post_attention_layernorm.weight").to(F32)
        self.q, self.k, self.v, self.o = (weights.tensor(f"{attention}{n}_proj.weight") for n in "qkvo")
        self.q_norm = weights.tensor(f"{attention}q_norm.weight").to(F32)
        self.k_norm = weights.tensor(f"{attention}k_norm.weight").to(F32)
        self.gate, self.up, self.down = (weights.tensor(f"{mlp}{n}_proj.weight") for n in ("gate", "up", "down"))
        self._shape = shape
        # why: query head h = kv x group + g reads its sink in the score column of every row of its key-value head
        self._sink = weights.tensor(f"{attention}attention_sink_bias").to(F32).view(shape.kv_heads, 1, shape.group)

    def block(
        self, update: Tensor, residual: Tensor, keys: Tensor, values: Tensor, block: _Block
    ) -> tuple[Tensor, Tensor]:
        """The block's rows through the layer: `update`, the last layer's output, added to `residual` and normalised,
        attending to the layer's context ring `keys` and `values` [window, kv heads, head_dim] and to the block's own
        keys and values under the block's mask; returns the layer's output and the next residual, in bf16."""
        shape, rows = self._shape, update.size(0)
        summed = update.float() + residual
        x = _norm(summed, self.input_norm, shape.eps).to(BF16)
        q = _norm(F.linear(x, self.q).view(rows, shape.heads, shape.head_dim).float(), self.q_norm, shape.eps)
        k = _norm(F.linear(x, self.k).view(rows, shape.kv_heads, shape.head_dim).float(), self.k_norm, shape.eps)
        v = F.linear(x, self.v).view(rows, shape.kv_heads, shape.head_dim) * shape.value_scale
        q, k = _rotate(q, block.cos, block.sin, shape.half), _rotate(k, block.cos, block.sin, shape.half)
        mixed = self._attention(q, torch.cat((keys.float(), k)), torch.cat((values, v)), block.mask)
        summed = F.linear(mixed, self.o).float() + summed.to(BF16)
        x = _norm(summed, self.post_norm, shape.eps).to(BF16)
        gated = (F.silu(F.linear(x, self.gate).float()) * F.linear(x, self.up)).to(BF16)
        return F.linear(gated, self.down), summed.to(BF16)

    def _attention(self, q: Tensor, keys: Tensor, values: Tensor, mask: Tensor) -> Tensor:
        """q [block, heads, d] in fp32 over keys [length, kv heads, d] in fp32 and values in bf16 under the additive
        mask [block x group, length], to [block, heads x d] in bf16: the scaled scores and the head's sink
        as one more column, one fp32 softmax, its weights rounded to bf16 for the product with the values."""
        shape, rows = self._shape, q.size(0)
        grouped = q.view(rows, shape.kv_heads, shape.group, shape.head_dim).transpose(0, 1)
        grouped = grouped.reshape(shape.kv_heads, rows * shape.group, shape.head_dim)
        scores = torch.baddbmm(mask, grouped, keys.permute(1, 2, 0), alpha=shape.head_dim**-0.5)
        sinks = self._sink.expand(shape.kv_heads, rows, shape.group).reshape(shape.kv_heads, -1, 1)
        weights = torch.softmax(torch.cat((scores, sinks), -1), -1)[..., :-1]
        mixed = torch.bmm(weights.to(BF16), values.transpose(0, 1))
        return mixed.view(shape.kv_heads, rows, shape.group, shape.head_dim).transpose(0, 1).reshape(rows, -1)


class DFlashDrafter:
    """DFlash for one configuration, with the target's embedding and output head, which the tail holds and the
    drafter reads from the same weights."""

    def __init__(self, config: MiMoConfig, weights: WeightSource, backend: ExecutionBackendPort) -> None:
        drafter = config.drafter
        self._config = config
        self._backend = backend
        self._device = backend.device_group()[0]
        self._shape = _Shape(
            heads=drafter.num_attention_heads,
            kv_heads=drafter.num_key_value_heads,
            head_dim=drafter.head_dim,
            half=drafter.rotary_dim // 2,
            eps=config.rms_norm_eps,
            value_scale=config.attention_value_scale,
        )
        self._layers = tuple(
            _DraftLayer(config, weights, index, self._shape) for index in range(drafter.num_hidden_layers)
        )
        self._k_norms = torch.stack([layer.k_norm for layer in self._layers])[:, None, None]
        self._hidden_norm = weights.tensor(HIDDEN_NORM).to(F32)
        self._norm = weights.tensor(DRAFTER_NORM).to(F32)
        self._mask_row = weights.tensor(MASK_EMBEDDING)
        self._embedding = weights.tensor(EMBEDDING)
        self._head = weights.tensor(OUTPUT_HEAD)
        # why: a block rotates up to `block_size - 1` positions past the last verify row the context admits
        positions = config.max_positions + drafter.block_size
        cos, sin = Rotary(drafter.rope_theta, drafter.rotary_dim, positions, self._device).tables
        self._cos, self._sin = cos.to(F32), sin.to(F32)

    @property
    def window(self) -> int:
        """The sliding window: a block's queries read the context keys of the newest `window - 1` committed positions
        at most, so the tail advances a prompt's earlier positions without writing them (TAIL-5)."""
        return self._config.drafter.sliding_window

    def new_state(self) -> DFlashState:
        """A fresh session's drafter state, its context rings from the backend."""
        tensors = [self._backend.alloc(descriptor) for descriptor in drafter_descriptors(self._config)]
        return DFlashState(keys=tuple(tensors[0::2]), values=tuple(tensors[1::2]))

    def commit(self, state: object, start_position: int, taps: Tensor, token_ids: Sequence[int]) -> None:
        """Write the context keys and values of positions `start_position` onwards, the first not yet committed, from
        their summed taps [n, hidden]; DFlash reads no committed token, only each block's anchor."""
        del token_ids
        drafter_state = self._state(state)
        if start_position != drafter_state.committed:
            raise CommitOrderError(start_position, drafter_state.committed)
        self._backend.forward(COMMIT_VARIANT, self._commit, drafter_state, start_position, taps)
        drafter_state.committed += taps.size(0)

    def advance(self, state: object, start_position: int, count: int) -> None:
        """Count the `count` positions `start_position` onwards, the first not yet committed, as committed without
        writing their ring slots. The tail advances only a prompt's positions at least `window` before its end, whose
        slots the prompt's newest `window` positions write before its first block reads them."""
        drafter_state = self._state(state)
        if start_position != drafter_state.committed:
            raise CommitOrderError(start_position, drafter_state.committed)
        drafter_state.committed += count

    def draft(
        self,
        state: object,
        anchor_position: int,
        anchor_token: int,
        count: int,
        propose: Callable[[int, Tensor], Tensor],
    ) -> Tensor:
        """`count` drafts after the anchor at `anchor_position`, the first uncommitted position, each `propose`'s
        choice from its slot's logits [vocab] in fp32, as int64 [count] on the drafter's device. The next round
        verifies the anchor and its drafts in one row, positions `anchor_position` to `anchor_position + count`, so a
        block whose row would end past the context is refused, as the frame codec refuses such a row."""
        drafter_state = self._state(state)
        if anchor_position != drafter_state.committed or anchor_position == 0:
            raise AnchorError(anchor_position, drafter_state.committed)
        if anchor_position + count + 1 > self._config.max_positions:
            raise DraftShapeError(count, anchor_position, self._config.max_positions)
        return self._backend.forward(
            DRAFT_VARIANT, self._draft, drafter_state, anchor_position, anchor_token, count, propose
        )

    def release_state(self, state: object) -> None:
        """Nothing to free: each session's rings are its own tensors, which go with the tail's last reference."""
        self._state(state)

    def _state(self, state: object) -> DFlashState:
        if not isinstance(state, DFlashState):
            raise StateTypeError(state)
        return state

    def _commit(self, state: DFlashState, start_position: int, taps: Tensor) -> None:
        """The last `window` of the committed rows, normalised by `hidden_norm`, projected by every layer, each layer's
        keys normalised and rotated in one pass over all layers, written at their positions' ring slots."""
        shape, window, count = self._shape, self._config.drafter.sliding_window, taps.size(0)
        kept = min(count, window)
        first = start_position + count - kept
        rows = _norm(taps[count - kept :].float(), self._hidden_norm, shape.eps).to(BF16)
        keys = torch.stack([F.linear(rows, layer.k) for layer in self._layers])
        keys = keys.view(len(self._layers), kept, shape.kv_heads, shape.head_dim).float()
        keys = F.rms_norm(keys, (shape.head_dim,), None, shape.eps) * self._k_norms
        positions = slice(first, first + kept)
        keys = _rotate(keys, self._cos[positions, None], self._sin[positions, None], shape.half).to(BF16)
        values = torch.stack([F.linear(rows, layer.v) for layer in self._layers]) * shape.value_scale
        values = values.view(len(self._layers), kept, shape.kv_heads, shape.head_dim)
        slots = torch.arange(first, first + kept, device=self._device) % window
        for layer, (ring_keys, ring_values) in enumerate(zip(state.keys, state.values, strict=True)):
            ring_keys.index_copy_(0, slots, keys[layer])
            ring_values.index_copy_(0, slots, values[layer])

    def _draft(
        self,
        state: DFlashState,
        anchor_position: int,
        anchor_token: int,
        count: int,
        propose: Callable[[int, Tensor], Tensor],
    ) -> Tensor:
        """One forward pass of the full block from `anchor_position`, then each of the first `count` slots' logits to
        `propose`, in slot order."""
        size = self._config.drafter.block_size
        block = self._block(anchor_position)
        residual = torch.cat([self._embedding[anchor_token][None], self._mask_row.expand(size - 1, -1)])
        update = torch.zeros_like(residual)
        for layer, keys, values in zip(self._layers, state.keys, state.values, strict=True):
            update, residual = layer.block(update, residual, keys, values, block)
        final = _norm(update.float() + residual, self._norm, self._shape.eps).to(BF16)
        logits = F.linear(final[1 : count + 1], self._head).to(F32)
        drafts = [propose(slot, logits[slot]) for slot in range(count)]
        return torch.stack(drafts) if drafts else torch.zeros(0, dtype=torch.int64, device=self._device)

    def _block(self, anchor_position: int) -> _Block:
        """The rotation and the mask of a block from `anchor_position`. Ring slot s holds the latest committed
        position congruent to s modulo the window, anchor - 1 - ((anchor - 1 - s) mod window), never written when
        that is negative; the block's query at q reads it when it is written and at least q - (window - 1), and
        reads every key of the block, since a block is no longer than the window."""
        shape, drafter = self._shape, self._config.drafter
        window, size = drafter.sliding_window, drafter.block_size
        slots = torch.arange(window, device=self._device)
        held = anchor_position - 1 - (anchor_position - 1 - slots) % window
        queries = torch.arange(anchor_position, anchor_position + size, device=self._device)[:, None]
        reads = (held >= 0) & (held >= queries - (window - 1))
        reads = torch.cat((reads, torch.ones(size, size, dtype=torch.bool, device=self._device)), -1)
        mask = torch.zeros(reads.shape, dtype=F32, device=self._device).masked_fill_(~reads, float("-inf"))
        positions = slice(anchor_position, anchor_position + size)
        return _Block(
            cos=self._cos[positions, None],
            sin=self._sin[positions, None],
            mask=mask.repeat_interleave(shape.group, 0),
        )
