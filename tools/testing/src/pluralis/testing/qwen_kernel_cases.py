"""QKERNEL-1's cases, each Qwen3.5 operator of `pluralis.engine.kernels` with its own CUDA arm, with its operands at
the tiny model's and Qwen3.8-27B's shapes and the rows it runs at.

QKERNEL-1 (`node/engine/tests/gpu/test_qwen_kernels.py`) holds each case on the GPU to the same operator on the CPU,
transformers' pure-torch bodies, and times it, so the shapes have one source, as KERNEL-1's do in `kernel_cases`. The
cases are vLLM's recurrent kernel writing its slots, vLLM's chunk kernels from zeros and after a state, torch's two
short convolutions, and the row-invariant GEMM. Operands are drawn on the CPU from the generator a caller seeds. A
case places copies of them on a device before its call, the recurrent slots in the layout the device's kernel reads,
as served decode holds them, so a timed call holds the operator alone; the call runs on whichever device its tensors
are on and returns its outputs in one layout on either, the recurrent slots key-major. A rule's query and key arrive
with the key heads already repeated to the value heads, as the plugin hands them over. The decays are negative, g =
-softplus(x), and the write strengths in (0, 1), as the layer's gates make them.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.plugins.qwen3_5.config import CHUNK_TILE
from pluralis.engine.plugins.qwen3_5.state import row_slots

type Draw = Callable[..., Tensor]
# why: Qwen3.8-27B's Gated DeltaNet (48 value heads of 128 over 16 key heads, a width-4 convolution over 10,240 packed
# channels) and its widths (hidden 5,120, the packed projection's 10,240, the MLP's 17,408), and the tiny model's 6
# value heads and 1,280 channels; K = 3, and a row starting where its slots wrap the ring
HEAD_DIM = 128
TINY_HEADS = 6
REAL_HEADS = 48
TINY_CHANNELS = 1280
REAL_CHANNELS = 10240
CONV_WIDTH = 4
HIDDEN = 5120
PACKED = 10240
MLP_WIDTH = 17408
TINY_HIDDEN = 256
DRAFT_LENGTH = 3
ROW_START = 5
# units: the spread of a recurrent state's draw, of a projection's weight (the seeded weights') and of a convolution's
# taps, wide enough that each of the four products moves the output
STATE_STD = 0.1
WEIGHT_STD = 0.02
TAP_STD = 0.2


def copies(tensors: Sequence[Tensor], device: torch.device) -> tuple[Tensor, ...]:
    """A copy of each tensor on `device`, so a call that writes its operands leaves the drawn ones as they were."""
    return tuple(tensor.to(device, copy=True) for tensor in tensors)


@dataclass(frozen=True, slots=True, kw_only=True)
class QwenKernelCase:
    """One case, with its CPU operands from a seeded draw, their placement on a device as its kernel reads them, and
    the engine operator's call over placed operands on either device, its outputs in the same layout on both."""

    operands: Callable[[Draw, torch.Generator], tuple[Tensor, ...]]
    call: Callable[[Sequence[Tensor]], tuple[Tensor, ...]]
    place: Callable[[Sequence[Tensor], torch.device], tuple[Tensor, ...]] = copies


def rule_operands(draw: Draw, heads: int, rows: int) -> tuple[Tensor, ...]:
    """The delta rule's query, key and value [1, rows, heads, 128] in bf16, its decay g [1, rows, heads] in fp32,
    negative, and its write strength beta [1, rows, heads] in bf16 in (0, 1)."""
    query, key, value = (draw(1, rows, heads, HEAD_DIM).bfloat16() for _ in range(3))
    decay = -F.softplus(draw(1, rows, heads))
    beta = draw(1, rows, heads).sigmoid().bfloat16()
    return query, key, value, decay, beta


def in_slots_case(heads: int, rows: int) -> QwenKernelCase:
    """The recurrent kernel over a decode row of `rows` positions from ROW_START, K + 2 slots of random states."""

    def operands(draw: Draw, generator: torch.Generator) -> tuple[Tensor, ...]:
        del generator
        slots = torch.mul(draw(DRAFT_LENGTH + 2, 1, heads, HEAD_DIM, HEAD_DIM), STATE_STD)
        return (*rule_operands(draw, heads, rows), slots, row_slots(ROW_START, DRAFT_LENGTH, torch.device("cpu")))

    def place(tensors: Sequence[Tensor], device: torch.device) -> tuple[Tensor, ...]:
        *rule, slots, indices = tensors
        stored = slots.transpose(-1, -2).contiguous() if kernels.value_major_state(device) else slots
        return copies((*rule, stored, indices), device)

    def call(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
        query, key, value, decay, beta, slots, indices = tensors
        out = kernels.recurrent_gated_delta_rule_in_slots(query, key, value, decay, beta, slots, indices)
        return out, slots.transpose(-1, -2) if kernels.value_major_state(slots.device) else slots

    return QwenKernelCase(operands=operands, call=call, place=place)


def chunk_case(heads: int, rows: int, *, after_a_state: bool) -> QwenKernelCase:
    """The chunk kernels over a prompt chunk of `rows` positions, from zeros or after a random state."""

    def operands(draw: Draw, generator: torch.Generator) -> tuple[Tensor, ...]:
        del generator
        rule = rule_operands(draw, heads, rows)
        return (*rule, torch.mul(draw(1, heads, HEAD_DIM, HEAD_DIM), STATE_STD)) if after_a_state else rule

    def call(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
        query, key, value, decay, beta, *initial = tensors
        start = initial[0] if initial else None
        return kernels.chunk_gated_delta_rule(query, key, value, decay, beta, start, CHUNK_TILE)

    return QwenKernelCase(operands=operands, call=call)


def conv_update_case(channels: int) -> QwenKernelCase:
    """One position's short convolution after a context of four columns."""

    def operands(draw: Draw, generator: torch.Generator) -> tuple[Tensor, ...]:
        del generator
        return (
            draw(1, channels, 1).bfloat16(),
            draw(1, channels, CONV_WIDTH).bfloat16(),
            torch.mul(draw(channels, CONV_WIDTH), TAP_STD).bfloat16(),
        )

    def call(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
        x, context, weight = tensors
        return (kernels.causal_conv1d_update(x, context, weight),)

    return QwenKernelCase(operands=operands, call=call)


def conv_chunk_case(channels: int, rows: int) -> QwenKernelCase:
    """A chunk's causal short convolution after a context of four columns."""

    def operands(draw: Draw, generator: torch.Generator) -> tuple[Tensor, ...]:
        del generator
        return (
            draw(1, channels, rows).bfloat16(),
            draw(1, channels, CONV_WIDTH).bfloat16(),
            torch.mul(draw(channels, CONV_WIDTH), TAP_STD).bfloat16(),
        )

    def call(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
        x, context, weight = tensors
        return (kernels.causal_conv1d(x, context, weight),)

    return QwenKernelCase(operands=operands, call=call)


def linear_case(width: int, outputs: int, rows: int) -> QwenKernelCase:
    """A projection of `rows` rows of `width` onto `outputs`, the weight in bf16 at N(0, 0.02)."""

    def operands(draw: Draw, generator: torch.Generator) -> tuple[Tensor, ...]:
        del generator
        return draw(1, rows, width).bfloat16(), torch.mul(draw(outputs, width), WEIGHT_STD).bfloat16()

    def call(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
        x, weight = tensors
        return (kernels.linear(x, weight),)

    return QwenKernelCase(operands=operands, call=call)


# why: decode and verify rows of one and K + 1 positions at both head counts; prompt chunks of 130 positions, which end
# inside a third tile, and of 4,160 positions, 65 tiles, past the 64 chunks where a 4090 report saw the Triton path go
# wrong (sglang#22087); each GEMM at one row, K + 1 rows and a 64-position chunk
CASES = {
    "fused_recurrent-h6-rows-1": in_slots_case(TINY_HEADS, 1),
    "fused_recurrent-h6-rows-4": in_slots_case(TINY_HEADS, DRAFT_LENGTH + 1),
    "fused_recurrent-h48-rows-1": in_slots_case(REAL_HEADS, 1),
    "fused_recurrent-h48-rows-4": in_slots_case(REAL_HEADS, DRAFT_LENGTH + 1),
    "chunk-h6-rows-130-from-zeros": chunk_case(TINY_HEADS, 130, after_a_state=False),
    "chunk-h48-rows-130-after-a-state": chunk_case(REAL_HEADS, 130, after_a_state=True),
    "chunk-h48-rows-4160-after-a-state": chunk_case(REAL_HEADS, 4160, after_a_state=True),
    "causal_conv1d_update-c1280": conv_update_case(TINY_CHANNELS),
    "causal_conv1d_update-c10240": conv_update_case(REAL_CHANNELS),
    "causal_conv1d-c10240-rows-130": conv_chunk_case(REAL_CHANNELS, 130),
    "matmul_persistent-256x1280-rows-4": linear_case(TINY_HIDDEN, TINY_CHANNELS, DRAFT_LENGTH + 1),
    "matmul_persistent-5120x10240-rows-1": linear_case(HIDDEN, PACKED, 1),
    "matmul_persistent-5120x10240-rows-4": linear_case(HIDDEN, PACKED, DRAFT_LENGTH + 1),
    "matmul_persistent-5120x10240-rows-64": linear_case(HIDDEN, PACKED, CHUNK_TILE),
    "matmul_persistent-17408x5120-rows-4": linear_case(MLP_WIDTH, HIDDEN, DRAFT_LENGTH + 1),
}
