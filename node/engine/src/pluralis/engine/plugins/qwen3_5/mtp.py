"""Qwen3.5's MTP drafter sits at the tail. It is one full-attention layer that reads a position's normalised hidden
row with the token after it and predicts the token after that. It runs once per draft, each step over its own output.

Precedent: `Qwen3_5MultiTokenPredictor.forward` and `Qwen3_5MTP.compute_logits` in vLLM's
`model_executor/models/qwen3_5_mtp.py` at a94c4481 (Apache-2.0), with the same operations in the same order. The
token's embedding comes through the model's own embedding, since the checkpoint has no MTP embedding. The embedding
and the hidden row are each normalised, then joined with the embedding first and projected by `fc` to the width. The
MTP's decoder layer runs at the hidden row's position, `mtp.norm` normalises its output, and the model's output head
projects it. The input shift follows vLLM's proposer (`set_inputs_first_pass` in
`v1/spec_decode/llm_base_proposer.py`). The layer's row at position p reads the target's tap at p with the committed
token at p + 1, and each later step reads its draft with its own previous output, one position further. The decoder
layer is transformers' (`layer.DecoderLayer`), which computes what vLLM's fused residual norms compute. So the
committed rows run in order as the taps and tokens arrive (`commit` writes the row of each tap whose next token it has
and keeps the newest tap for the token the round commits next). A block starts at the newest tap's row with the anchor
token, which is the newest committed one. That step's row is a committed one, and each later step writes a row past
the committed positions, which the next commits write again before any step reads it, as the attention reads only rows
at or before its own position. Every row runs alone, as the reference driver runs them. Changed from vLLM: each draft
is the caller's choice from its slot's logits (`propose`), the sampler's call. Left out: the multimodal embeddings,
several MTP layers (Qwen3.8 has one), and the first pass over a whole round's rows at once.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.plugins.qwen3_5.attention import Attention, Rotary
from pluralis.engine.plugins.qwen3_5.config import Qwen35Config
from pluralis.engine.plugins.qwen3_5.layer import DecoderLayer
from pluralis.engine.plugins.qwen3_5.norm import rms_norm
from pluralis.engine.plugins.qwen3_5.state import AttentionState, attention_descriptors
from pluralis.engine.plugins.qwen3_5.weights import EMBEDDING, MTP, MTP_LAYER, WeightSource, output_head
from pluralis.engine.ports import ExecutionBackendPort

# why: the CUDA backend keys a graph family on each of the drafter's two passes; the CPU ignores them
COMMIT_VARIANT: Final = "mtp-commit"
DRAFT_VARIANT: Final = "mtp-draft"


class CommitOrderError(ValueError):
    """A commit that does not start at the first uncommitted position, or whose tokens are not one per tap."""

    def __init__(self, start_position: int, committed: int, taps: int, tokens: int) -> None:
        super().__init__(
            f"a commit of {taps} taps and {tokens} tokens from position {start_position}, with {committed} committed"
        )


class AdvanceError(ValueError):
    """An advance, which would leave rows of the key-value cache unwritten that every later step reads."""

    def __init__(self, start_position: int, count: int) -> None:
        super().__init__(
            f"an advance of {count} positions from {start_position}, where the MTP layer reads every position"
        )


class AnchorError(ValueError):
    """A block anchored anywhere but at the first uncommitted position, or before any tap is committed."""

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
        super().__init__(f"the MTP drafter takes the state its new_state made, not a {type(state).__name__}")


@dataclass(slots=True, kw_only=True)
class MtpState:
    """A session's drafter state: the MTP layer's key-value cache, the newest committed tap [1, 1, hidden] in bf16
    whose row waits for the token after it (None once that row is written, and before any tap), and the count of
    committed positions."""

    cache: AttentionState
    pending: Tensor | None = None
    committed: int = 0


class MtpDrafter:
    """The MTP layer of one configuration, with the model's embedding and output head, which it shares."""

    def __init__(self, config: Qwen35Config, weights: WeightSource, backend: ExecutionBackendPort) -> None:
        self._config = config
        self._backend = backend
        self._eps = config.rms_norm_eps
        self._device = backend.device_group()[0]
        rotary = Rotary(config, self._device)
        attention = Attention(config, weights, f"{MTP_LAYER}self_attn.", rotary)
        self._layer = DecoderLayer(config, weights, MTP_LAYER, attention)
        self._embed = weights.tensor(EMBEDDING)
        self._head = weights.tensor(output_head(config))
        self._embedding_norm = weights.tensor(f"{MTP}pre_fc_norm_embedding.weight")
        self._hidden_norm = weights.tensor(f"{MTP}pre_fc_norm_hidden.weight")
        self._fc = weights.tensor(f"{MTP}fc.weight")
        self._norm = weights.tensor(f"{MTP}norm.weight")

    @property
    def window(self) -> None:
        """None: each step's attention reads every committed position's row."""
        return None

    def new_state(self) -> MtpState:
        """A fresh session's drafter state, its cache from the backend."""
        key, value = (self._backend.alloc(descriptor) for descriptor in attention_descriptors(self._config, MTP))
        return MtpState(cache=AttentionState(key=key, value=value))

    def commit(self, state: object, start_position: int, taps: Tensor, token_ids: Sequence[int]) -> None:
        """Take the taps [n, hidden] and the tokens of positions `start_position` onwards, the first not yet
        committed. Each token completes the row of the tap before it, and the newest tap waits for its token."""
        drafter_state = self._state(state)
        if start_position != drafter_state.committed or len(token_ids) != taps.size(0):
            raise CommitOrderError(start_position, drafter_state.committed, taps.size(0), len(token_ids))
        self._backend.forward(COMMIT_VARIANT, self._commit, drafter_state, start_position, taps, token_ids)
        drafter_state.committed += taps.size(0)

    def advance(self, state: object, start_position: int, count: int) -> None:
        """Refused, since every step's attention reads every committed row and an advanced one would hold nothing."""
        self._state(state)
        raise AdvanceError(start_position, count)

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
        if anchor_position != drafter_state.committed:
            raise AnchorError(anchor_position, drafter_state.committed)
        if anchor_position + count + 1 > self._config.max_positions:
            raise DraftShapeError(count, anchor_position, self._config.max_positions)
        return self._backend.forward(
            DRAFT_VARIANT, self._draft, drafter_state, anchor_position, anchor_token, count, propose
        )

    def release_state(self, state: object) -> None:
        """Nothing to free: each session's cache is its own tensors, which go with the tail's last reference."""
        self._state(state)

    def _state(self, state: object) -> MtpState:
        if not isinstance(state, MtpState):
            raise StateTypeError(state)
        return state

    def _commit(self, state: MtpState, start_position: int, taps: Tensor, token_ids: Sequence[int]) -> None:
        for offset, token in enumerate(token_ids):
            if state.pending is not None:
                token_id = torch.tensor([[token]], device=self._device)
                self._row(state.cache, start_position + offset - 1, token_id, state.pending)
            state.pending = taps[offset].view(1, 1, -1).clone()

    def _draft(
        self,
        state: MtpState,
        anchor_position: int,
        anchor_token: int,
        count: int,
        propose: Callable[[int, Tensor], Tensor],
    ) -> Tensor:
        hidden = state.pending
        if hidden is None:
            raise AnchorError(anchor_position, state.committed)
        drafts: list[Tensor] = []
        # why: each slot's row embeds the draft before it as a device index, so no slot waits for the host
        token = torch.tensor([[anchor_token]], device=self._device)
        for slot in range(count):
            hidden = self._row(state.cache, anchor_position - 1 + slot, token, hidden)
            state.pending = None
            drafts.append(propose(slot, kernels.linear(hidden, self._head).float().view(-1)))
            token = drafts[-1].view(1, 1)
        return torch.stack(drafts) if drafts else token.view(-1)[:0]

    def _row(self, cache: AttentionState, position: int, token: Tensor, hidden: Tensor) -> Tensor:
        """The MTP layer's normalised output [1, 1, hidden] at `position` for the token after it, int64 [1, 1] on the
        device, and the hidden row [1, 1, hidden] at it, writing the layer's key and value of `position` into the
        cache."""
        embedded = F.embedding(token, self._embed)
        joined = torch.cat(
            [rms_norm(embedded, self._embedding_norm, self._eps), rms_norm(hidden, self._hidden_norm, self._eps)],
            dim=-1,
        )
        x, _ = self._layer.step(kernels.linear(joined, self._fc), position, cache, None)
        return rms_norm(x, self._norm, self._eps)
