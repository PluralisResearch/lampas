"""One stage of Qwen3.5, a consecutive range of layers that runs a decode row and a prompt chunk against a session's
state.

Precedent: `Qwen3_5TextModel.forward` and `Qwen3_5ForCausalLM`'s output head in transformers' `models/qwen3_5/
modeling_qwen3_5.py` at 5.10.1 (Apache-2.0), cut at a layer range as the DeepSeek V4 plugin's stage cuts DeepSeek's
model. The head embeds the tokens, every stage runs its layers, and the tail normalises the last layer's output and
projects it onto the vocabulary in bf16, the logits returned in fp32, with the normalised rows as the taps the MTP
drafter reads, the hidden state vLLM's MTP takes (`Qwen3NextModel.forward` returns it normalised). The reference
computes one token alone through its one-token path and several through its chunk path, so on the CPU a decode row
(`run`) goes through the stage one position at a time, each position through every layer, as the reference's one-token
call and the DeepSeek V4 plugin's stage run it, and its rows equal decode rows of one position bit for bit. On a CUDA
device a decode row goes through each layer at once (`DecoderLayer.decode_row`). Every matrix product reads its weight
once for the row, through the GEMM whose rows keep their bits at any row count, the Gated DeltaNet's recurrent kernel
runs the row in one call and writes each position's state into its slot, and the norms, the convolution and the
attention run per position. Its rows equal decode rows of one position too (QVERIFY-1), and reading each weight once a
row is what makes verifying K + 1 positions cheaper than decoding them. The CPU keeps one position at a time because
its elementwise loops end in a scalar tail, so an exponential in a tensor of several positions can round a position
differently from the same position alone. A prompt chunk (`prefill`) goes through each layer at once, whatever its
length. A ring cuts a prompt at multiples of 64 positions, the chunk form's tile, and the chunks give rows and state
within the kernel gate of the prompt in one call, since a product over another row count may round otherwise
(QPREFILL-2). A one-position last chunk takes the chunk form as every chunk does, while the reference takes its
one-token path for a one-position call after position 0. QPREFILL-2 holds a prompt whose last chunk is one position
long within the kernel gate of the stage's own prefill of that prompt in one call. Frames carry the hidden rows between
stages as they are, [positions, hidden] in bf16. The stage computes on the backend's first device, where its weights
and every session's state live. Left out: the vision encoder, tensor parallelism, and computing the tail's logits only
for the positions the tail verifies.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.plugins.qwen3_5.attention import Attention, Rotary
from pluralis.engine.plugins.qwen3_5.config import LINEAR, Qwen35Config
from pluralis.engine.plugins.qwen3_5.layer import DecoderLayer
from pluralis.engine.plugins.qwen3_5.linear_attention import LinearAttention
from pluralis.engine.plugins.qwen3_5.norm import per_position, rms_norm
from pluralis.engine.plugins.qwen3_5.state import StageState, allocate_layer, row_slots
from pluralis.engine.plugins.qwen3_5.weights import EMBEDDING, FINAL_NORM, LAYERS, WeightSource, output_head
from pluralis.engine.ports import ExecutionBackendPort, Reads, StageOutput

# why: the CUDA backend keys its graphs on the execution variant, since a decode row and a prompt chunk each have their
# own shapes
DECODE_ROW: Final = "decode-row"
CHUNK: Final = "prefill-chunk"


class StateTypeError(TypeError):
    """A state that this stage model did not make was passed to it."""

    def __init__(self, state: object) -> None:
        super().__init__(f"a Qwen3.5 stage takes the state its new_state made, not a {type(state).__name__}")


class HiddenMissingError(ValueError):
    """A stage that does not embed was run without the previous stage's hidden rows."""

    def __init__(self, layer_start: int) -> None:
        super().__init__(f"the stage starting at layer {layer_start} needs the previous stage's hidden rows")


@dataclass(frozen=True, slots=True, kw_only=True)
class OutputHead:
    """The tail's final norm and its projection onto the vocabulary."""

    norm: Tensor
    weight: Tensor
    eps: float

    def project(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """The normalised rows of x [1, n, hidden] in bf16, the taps, and their logits [1, n, vocab] in fp32,
        projected in bf16 as the reference's head projects them."""
        normed = rms_norm(x, self.norm, self.eps)
        return normed, kernels.linear(normed, self.weight).float()


def mixer(config: Qwen35Config, weights: WeightSource, layer: int, rotary: Rotary) -> LinearAttention | Attention:
    """Layer `layer`'s token mixer, a Gated DeltaNet or an attention layer as its type says."""
    prefix = f"{LAYERS}{layer}."
    if config.layer_types[layer] == LINEAR:
        return LinearAttention(config, weights, f"{prefix}linear_attn.")
    return Attention(config, weights, f"{prefix}self_attn.", rotary)


class StageModel:
    """Layers `layer_start` to `layer_end - 1` of a configuration; the head embeds, the tail yields logits and taps."""

    def __init__(
        self,
        config: Qwen35Config,
        layer_start: int,
        layer_end: int,
        weights: WeightSource,
        backend: ExecutionBackendPort,
    ) -> None:
        self._config = config
        self._backend = backend
        self._layer_start = layer_start
        self._device = backend.device_group()[0]
        rotary = Rotary(config, self._device)
        self._indices = range(layer_start, layer_end)
        self._layers = tuple(
            DecoderLayer(config, weights, f"{LAYERS}{layer}.", mixer(config, weights, layer, rotary))
            for layer in self._indices
        )
        self._embed = weights.tensor(EMBEDDING) if layer_start == 0 else None
        tail = layer_end == config.num_hidden_layers
        self._head = (
            OutputHead(
                norm=weights.tensor(FINAL_NORM), weight=weights.tensor(output_head(config)), eps=config.rms_norm_eps
            )
            if tail
            else None
        )

    def new_state(self, draft_length: int) -> StageState:
        """A fresh session's state for this stage's layers, each tensor from the backend, the recurrent slots in the
        layout the device's kernels read."""
        value_major = kernels.value_major_state(self._device)
        layers = tuple(
            allocate_layer(self._config, layer, draft_length, self._backend.alloc, value_major=value_major)
            for layer in self._indices
        )
        return StageState(layers=layers, draft_length=draft_length)

    def release_state(self, state: object) -> None:
        """Nothing to take back, since each session's state is its own and goes with its last reference."""
        del state

    def run(
        self,
        state: object,
        start_position: int,
        token_ids: Sequence[int],
        hidden: Tensor | None,
        *,
        taps: Tensor | None = None,
    ) -> StageOutput:
        """A decode row, positions `start_position` onwards, one position at a time through every layer on the CPU and
        each layer at once on a CUDA device. It returns the next stage's hidden rows [n, hidden] in bf16, or on the
        tail the logits [n, vocab] in fp32 and the taps [n, hidden] in bf16."""
        stage_state = self._state(state)
        return self._backend.forward(DECODE_ROW, self._decode, stage_state, start_position, token_ids, hidden)

    def prefill(
        self,
        state: object,
        start_position: int,
        token_ids: Sequence[int],
        hidden: Tensor | None,
        reads: Reads = Reads.ALL,
        *,
        taps: Tensor | None = None,
    ) -> StageOutput:
        """A prompt chunk, positions `start_position` onwards, through each layer at once, with the outputs `run`
        gives but the logits, the rows `reads` names of those it computes. A chunk of one position takes the chunk form
        too, as every prompt chunk does (QPREFILL-2 holds a prompt whose last chunk is one position long)."""
        stage_state = self._state(state)
        return self._backend.forward(CHUNK, self._prefill, stage_state, start_position, token_ids, hidden).read(reads)

    def _state(self, state: object) -> StageState:
        if not isinstance(state, StageState):
            raise StateTypeError(state)
        return state

    def _input(self, token_ids: Sequence[int], hidden: Tensor | None) -> Tensor:
        """The layers' input [1, n, hidden] comes from the embedded tokens on the head, and from the previous
        stage's rows everywhere else."""
        if self._embed is not None:
            return F.embedding(torch.tensor([list(token_ids)], device=self._device), self._embed)
        if hidden is None:
            raise HiddenMissingError(self._layer_start)
        return hidden.view(1, len(token_ids), -1)

    def _decode(
        self, state: StageState, start_position: int, token_ids: Sequence[int], hidden: Tensor | None
    ) -> StageOutput:
        match self._device.type:
            case "cuda":
                return self._decode_row(state, start_position, token_ids, hidden)
            case _:
                return self._decode_by_position(state, start_position, token_ids, hidden)

    def _decode_by_position(
        self, state: StageState, start_position: int, token_ids: Sequence[int], hidden: Tensor | None
    ) -> StageOutput:
        x = self._input(token_ids, hidden)
        carried: list[Tensor | None] = [None] * len(self._layers)
        rows: list[Tensor] = []
        for offset in range(x.shape[1]):
            row = x[:, offset : offset + 1]
            for index, (layer, layer_state) in enumerate(zip(self._layers, state.layers, strict=True)):
                row, carried[index] = layer.step(row, start_position + offset, layer_state, carried[index])
            rows.append(row)
        if self._head is None:
            return StageOutput(hidden=torch.cat(rows, dim=1).view(len(rows), -1), logits=None, taps=None)
        projected = [self._head.project(row) for row in rows]
        taps = torch.cat([normed for normed, _ in projected], dim=1)
        logits = torch.cat([scores for _, scores in projected], dim=1)
        return StageOutput(hidden=None, logits=logits.view(len(rows), -1), taps=taps.view(len(rows), -1))

    def _decode_row(
        self, state: StageState, start_position: int, token_ids: Sequence[int], hidden: Tensor | None
    ) -> StageOutput:
        x = self._input(token_ids, hidden)
        slot_indices = row_slots(start_position, state.draft_length, self._device)
        for layer, layer_state in zip(self._layers, state.layers, strict=True):
            x = layer.decode_row(x, start_position, layer_state, slot_indices)
        count, head = x.shape[1], self._head
        if head is None:
            return StageOutput(hidden=x.view(count, -1), logits=None, taps=None)
        taps = per_position(lambda row: rms_norm(row, head.norm, head.eps), x)
        logits = kernels.linear(taps, head.weight).float()
        return StageOutput(hidden=None, logits=logits.view(count, -1), taps=taps.view(count, -1))

    def _prefill(
        self, state: StageState, start_position: int, token_ids: Sequence[int], hidden: Tensor | None
    ) -> StageOutput:
        x = self._input(token_ids, hidden)
        for layer, layer_state in zip(self._layers, state.layers, strict=True):
            x = layer.prefill(x, start_position, layer_state)
        if self._head is None:
            return StageOutput(hidden=x.view(x.shape[1], -1), logits=None, taps=None)
        taps, logits = self._head.project(x)
        return StageOutput(hidden=None, logits=logits.view(x.shape[1], -1), taps=taps.view(x.shape[1], -1))
