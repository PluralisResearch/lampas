"""One Qwen3.5 decoder layer around its token mixer. It normalises the input, mixes it and adds the residual, then
normalises again, runs the gated MLP and adds the residual.

Precedent: `Qwen3_5DecoderLayer.forward` and `Qwen3_5MLP.forward` in transformers' `models/qwen3_5/
modeling_qwen3_5.py` at 5.10.1 (Apache-2.0), the same operations in the same order; the MLP is
down(SiLU(gate(x)) x up(x)). The token mixer is a Gated DeltaNet layer's or an attention layer's, as the layer type
says, and the MTP layer is an attention layer. `prefill` takes a prompt chunk through the mixer's chunk path at once,
as the reference's multi-token call does. `step` takes one position of a decode row, as the reference's one-token call
does, every operation on that position's row alone, so a row's values never depend on the positions after it or on how
many the frame carries. With the output it returns the state the row's next position starts from in this layer, the
Gated DeltaNet's state in fp32, as the GPU's recurrent kernel keeps it in registers, so the layer reads that state from
its slot only at the row's first position. `decode_row` takes a whole decode row through the layer on a CUDA device,
the norms per position and the matrix products over the row at once, so each row equals the row of a frame of that
one position (QVERIFY-1). Left out: the module wrappers and gradient checkpointing.
"""

from typing import Protocol

import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.plugins.qwen3_5.config import Qwen35Config
from pluralis.engine.plugins.qwen3_5.norm import per_position, rms_norm
from pluralis.engine.plugins.qwen3_5.weights import WeightSource


class TokenMixer(Protocol):
    """A layer's token mixer, either the Gated DeltaNet or the gated attention."""

    def step(self, x: Tensor, position: int, state: object, carried: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """The output [1, 1, hidden] of one position x [1, 1, hidden], and what the next position of the row starts
        from instead of reading the session's state back (the recurrent state, or None)."""
        ...

    def piece(self, x: Tensor, start: int, state: object) -> Tensor:
        """The output [1, n, hidden] of a prompt chunk x [1, n, hidden] at positions `start` onwards."""
        ...

    def decode_row(self, x: Tensor, start: int, state: object, slot_indices: Tensor) -> Tensor:
        """The outputs [1, n, hidden] of a decode row x [1, n, hidden] at positions `start` onwards on a CUDA device,
        `slot_indices` naming the recurrent slots of its positions."""
        ...


class DecoderLayer:
    """The norms and the MLP of one layer, `prefix` naming their weights (`model.language_model.layers.3.`,
    `mtp.layers.0.`), around `mixer`."""

    def __init__(self, config: Qwen35Config, weights: WeightSource, prefix: str, mixer: TokenMixer) -> None:
        self._eps = config.rms_norm_eps
        self._mixer = mixer
        self._input_norm = weights.tensor(f"{prefix}input_layernorm.weight")
        self._post_norm = weights.tensor(f"{prefix}post_attention_layernorm.weight")
        self._gate_proj = weights.tensor(f"{prefix}mlp.gate_proj.weight")
        self._up_proj = weights.tensor(f"{prefix}mlp.up_proj.weight")
        self._down_proj = weights.tensor(f"{prefix}mlp.down_proj.weight")

    def step(self, x: Tensor, position: int, state: object, carried: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """The layer's output [1, 1, hidden] for x [1, 1, hidden], one position of a decode row, and the state the
        row's next position starts from in this layer, the mixer's `carried`."""
        mixed, carried = self._mixer.step(rms_norm(x, self._input_norm, self._eps), position, state, carried)
        return self._feed_forward(x + mixed), carried

    def prefill(self, x: Tensor, start: int, state: object) -> Tensor:
        """The layer's output [1, n, hidden] for the prompt chunk x [1, n, hidden] at positions `start` onwards."""
        mixed = self._mixer.piece(rms_norm(x, self._input_norm, self._eps), start, state)
        return self._feed_forward(x + mixed)

    def decode_row(self, x: Tensor, start: int, state: object, slot_indices: Tensor) -> Tensor:
        """The layer's outputs [1, n, hidden] for a decode row x [1, n, hidden] at positions `start` onwards on a CUDA
        device, each norm per position and every matrix product over the row."""
        mixed = self._mixer.decode_row(per_position(self._input, x), start, state, slot_indices)
        x = x + mixed
        return x + self._mlp(per_position(self._post, x))

    def _input(self, x: Tensor) -> Tensor:
        return rms_norm(x, self._input_norm, self._eps)

    def _post(self, x: Tensor) -> Tensor:
        return rms_norm(x, self._post_norm, self._eps)

    def _feed_forward(self, x: Tensor) -> Tensor:
        """The second half of the layer, which adds the gated MLP of x's norm to x."""
        return x + self._mlp(self._post(x))

    def _mlp(self, normed: Tensor) -> Tensor:
        """down(SiLU(gate(normed)) x up(normed))."""
        gate = kernels.linear(normed, self._gate_proj)
        return kernels.linear(F.silu(gate) * kernels.linear(normed, self._up_proj), self._down_proj)
