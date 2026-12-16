"""A MiMo-V2 stage's state slots. A slot holds one session's caches at addresses fixed for the stage's life, the static
buffers a frame enters and leaves through, and one step for each frame width that runs the frame through every layer
of the stage over them.

Precedent: the DeepSeek V4 plugin's slots (`deepseek_v4/slots.py`), which take vLLM's breakable capture and llama.cpp's
one context a slot. A slot captures MiMo's whole layer block as one graph with static input and output buffers. A
capture freezes every address it reads, so a slot's step reads only the slot's own tensors, the weights and the rotary
tables, all made before a step first runs and never moved. Each value a frame brings enters a slot tensor before its
step runs: its first position into `position`, from which the step writes the frame's positions, and its tokens or
hidden rows into `inputs`, with the running sum of DFlash's fused taps into `sums_in` on a stage after the head. The
step runs the whole stage, the head's embedding, every layer and the tail's final norm and output head, as one graph
part, since no MiMo kernel reads the host, and leaves its rows in `outputs` and the running sum in `sums_out`, which
the next frame overwrites, so the stage hands out a copy. Each stage that holds a tap adds its own taps into one
running sum, so a frame carries one summed row a position whatever the tap count, where forwarding the taps would carry
every tap below the stage: DFlash's `fc` is linear and comes before its norm, so `fc` of the joined taps is the sum of
each tap times its block of `fc`'s columns. After each tapped layer the step adds the layer's rows times the stage's
block in fp32 to the sum it received, zero on the head, and rounds the stage's sum once to bf16; a stage that holds no
tap copies the sum on as it came, so a ring rounds the sum once per stage that holds a tap. On CUDA the product is one
bf16 product with fp32 output, which reads each block once as it is stored; the CPU has none, so there the inputs are
widened to fp32 first. Either way each product of two bf16 values is exact in fp32 and the sums accumulate in fp32.
Unverified: that the two differ only in the order of the adds, since a tensor core's fp32 accumulation need not round
to nearest; the gpu lane holds the CUDA path within one bf16 rounding a stage (MTAPS-1). The sum is written inside the
step, into a buffer the step owns, so a replay never serves a stale sum an earlier run left in a static buffer, and it
never lands in the buffer the frame's sum entered, so the backend's warm-up runs before a capture never add a stage's
products twice. When a session ends, the stage takes its slot back, and resets it for the next session of the same
draft length K, so one set of steps, and on a GPU one set of graphs, serves one session after another; it makes a new
slot only while every slot of that K is held. The stage warms its first slot at load, which captures every width, and a
later slot captures a width at its first frame of it, in mid-session, as the V4 plugin's verify chunks do: the
backend's warm-up runs the step three times over the frame's own inputs before it captures, which is safe here, since
every write lands at the position that makes it and a row reads only positions at or before its own, so a second run
writes the same values. Changed from the V4 plugin: one step a width over the whole stage, with no eager family between
layers, and none keyed by position. Left out: every session's caches in one arena that a device-side slot index selects
(vLLM, SGLang and TensorRT-LLM), which a paged state would take.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.kernels import mimo_layer
from pluralis.engine.plugins.mimo_v2.config import MiMoConfig
from pluralis.engine.plugins.mimo_v2.layer import DecoderLayer
from pluralis.engine.plugins.mimo_v2.state import CACHE, LayerCache, allocate_layer, widest_frame
from pluralis.engine.plugins.mimo_v2.variants import frame_variant, widths
from pluralis.engine.ports import ExecutionBackendPort, GraphVariant, StateDescriptor


class SlotError(RuntimeError):
    """A state that is not a slot a session holds on this stage: another stage's, another type, or a released one.
    This is an invariant of the state pool, which holds each state it acquires until it releases it."""

    def __init__(self, state: object) -> None:
        super().__init__(f"this {type(state).__name__} is not a slot this stage holds for a session")


@dataclass(frozen=True, slots=True, kw_only=True)
class FramePath:
    """What a frame runs through on a stage: `config`, its `layers` with their model indices `indices`, each layer's
    block of DFlash's `fc` [hidden, hidden] when DFlash taps the layer and None otherwise (`tap_blocks`), the head's
    embedding [vocab, hidden] or None, and the tail's final norm [hidden] and output head [vocab, hidden] or None,
    all in bf16. A slot's steps hold this and not the stage model, so a stage model holds no reference cycle and its
    graphs leave its backend's live count when its last reference goes."""

    config: MiMoConfig
    layers: tuple[DecoderLayer, ...]
    indices: range
    tap_blocks: tuple[Tensor | None, ...]
    embedding: Tensor | None
    final_norm: Tensor | None
    output_head: Tensor | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """One width's step: the variant it runs as and the closure it runs. The closure takes no argument and returns
    nothing, as `GraphVariant`'s contract asks, and it is the same object at every call, since a backend that captures
    it keeps only a weak reference to it."""

    variant: GraphVariant
    run: Callable[[], None]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Slot:
    """One session's state on a stage, at addresses fixed for the stage's life. `index` keys the slot's steps,
    `draft_length` is the K its window rings are sized for, `caches` holds each layer's keys and values in the stage's
    order, and `state` every cache tensor with the descriptor it was allocated from. `position`, [1] int64, is a
    frame's first position; `inputs` holds its tokens, [F] int64, on the head and its hidden rows, [F, hidden] in bf16,
    elsewhere, where `sums_in` holds the running sum of DFlash's fused taps it brought, [F, hidden] in bf16 (None on
    the head); `outputs` holds its rows, [F, hidden] in bf16, or on the tail its logits, [F, vocab] in fp32, and
    `sums_out` the running sum leaving the stage, [F, hidden] in bf16, the tail's taps, F the widest frame. `steps`
    holds the step of each width, a frame's rows in the first rows of the buffers."""

    index: int
    draft_length: int
    caches: tuple[LayerCache, ...]
    position: Tensor
    inputs: Tensor
    sums_in: Tensor | None
    outputs: Tensor
    sums_out: Tensor
    steps: Mapping[int, Step]
    state: tuple[tuple[StateDescriptor, Tensor], ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class _WidthBuffers:
    """One width's views of a slot's frame buffers, each the first rows of its buffer."""

    inputs: Tensor
    sums_in: Tensor | None
    outputs: Tensor
    sums_out: Tensor


def build_slot(path: FramePath, index: int, draft_length: int, backend: ExecutionBackendPort) -> Slot:
    """Slot `index` for a stage running `path` at K = `draft_length`, every tensor from the backend, the caches at
    their fill."""
    state: list[tuple[StateDescriptor, Tensor]] = []

    def alloc(descriptor: StateDescriptor) -> Tensor:
        tensor = backend.alloc(descriptor)
        state.append((descriptor, tensor))
        return tensor

    def buffer(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
        return backend.alloc(StateDescriptor(name=name, shape=shape, dtype=dtype, fill=0.0))

    config, widest = path.config, widest_frame(draft_length)
    caches = tuple(allocate_layer(config, layer, draft_length, alloc) for layer in path.indices)
    position = buffer("position", (1,), torch.int64)
    positions = buffer("positions", (widest,), torch.int64)
    offsets = buffer("offsets", (widest,), torch.int64)
    offsets.copy_(torch.arange(widest, device=offsets.device))
    head, rows = path.embedding is not None, (widest, config.hidden_size)
    inputs = buffer("inputs", (widest,) if head else rows, torch.int64 if head else CACHE)
    sums_in = None if head else buffer("sums_in", rows, CACHE)
    tail = path.output_head is not None
    outputs = buffer("outputs", (widest, config.vocab_size) if tail else rows, torch.float32 if tail else CACHE)
    sums_out = buffer("sums_out", rows, CACHE)
    steps = {
        count: Step(
            variant=frame_variant(index, count),
            run=_step(
                path,
                caches,
                position,
                positions.narrow(0, 0, count),
                offsets.narrow(0, 0, count),
                _WidthBuffers(
                    inputs=inputs.narrow(0, 0, count),
                    sums_in=None if sums_in is None else sums_in.narrow(0, 0, count),
                    outputs=outputs.narrow(0, 0, count),
                    sums_out=sums_out.narrow(0, 0, count),
                ),
            ),
        )
        for count in widths(draft_length)
    }
    return Slot(
        index=index,
        draft_length=draft_length,
        caches=caches,
        position=position,
        inputs=inputs,
        sums_in=sums_in,
        outputs=outputs,
        sums_out=sums_out,
        steps=steps,
        state=tuple(state),
    )


def _step(
    path: FramePath,
    caches: tuple[LayerCache, ...],
    position: Tensor,
    positions: Tensor,
    offsets: Tensor,
    rows: _WidthBuffers,
) -> Callable[[], None]:
    """The step of one width: the frame's positions written from `position`, its rows from `rows.inputs` through the
    head's embedding, every layer over its cache and the tail's final norm and output head, into `rows.outputs`, and
    each tapped layer's rows times its block of `fc` added in fp32 to the running sum from `rows.sums_in`, zero on the
    head, which leaves rounded once to bf16 in `rows.sums_out`; a stage that holds no tap copies the sum it received.
    The logits leave the head's bf16 projection widened to fp32."""
    layers, embedding, eps = path.layers, path.embedding, path.config.rms_norm_eps
    final_norm, output_head, blocks = path.final_norm, path.output_head, path.tap_blocks
    tapped = any(block is not None for block in blocks)

    def run() -> None:
        torch.add(position, offsets, out=positions)
        x = rows.inputs if embedding is None else F.embedding(rows.inputs, embedding)
        summed = rows.sums_in.float() if rows.sums_in is not None and tapped else None
        for layer, cache, block in zip(layers, caches, blocks, strict=True):
            x = layer(x, positions, cache)
            if block is not None:
                product = _tap_product(x, block)
                summed = product if summed is None else summed + product
        if summed is not None:
            rows.sums_out.copy_(summed)
        elif rows.sums_in is not None:
            rows.sums_out.copy_(rows.sums_in)
        else:
            rows.sums_out.zero_()
        if final_norm is None or output_head is None:
            rows.outputs.copy_(x)
        else:
            rows.outputs.copy_(F.linear(mimo_layer.rms_norm(x, final_norm, eps).normed, output_head))

    return run


def reset(slot: Slot) -> None:
    """Fill every cache tensor of `slot` with its descriptor's value, the state a fresh session starts from."""
    for descriptor, tensor in slot.state:
        tensor.fill_(descriptor.fill)


class SlotTable:
    """A stage's slots, each held by at most one session at a time. The table makes a slot only while every slot of
    that K is held, so a stage holds at most as many slots of a K as the state pool holds sessions at once
    (`config.MAX_SESSIONS`). It keeps no reference to the function that makes a slot, so a stage model that holds its
    table holds no reference cycle. The V4 plugin's table is the same code, kept apart until a third plugin needs one
    (the rule of three)."""

    def __init__(self) -> None:
        self._slots: list[Slot] = []
        self._held: set[int] = set()

    def acquire(self, draft_length: int, make: Callable[[int, int], Slot]) -> Slot:
        """A slot of K = `draft_length` for a new session: a released one after a reset, or else a new one that
        `make(index, draft_length)` builds."""
        for slot in self._slots:
            if slot.draft_length == draft_length and slot.index not in self._held:
                reset(slot)
                self._held.add(slot.index)
                return slot
        slot = make(len(self._slots), draft_length)
        self._slots.append(slot)
        self._held.add(slot.index)
        return slot

    def release(self, state: object) -> None:
        """Free `state`, a held slot, for the next session of its K."""
        self._held.remove(self.held(state).index)

    def held(self, state: object) -> Slot:
        """`state` itself, refused unless it is a slot of this table that a session holds."""
        if not isinstance(state, Slot):
            raise SlotError(state)
        mine = state.index < len(self._slots) and self._slots[state.index] is state
        if not mine or state.index not in self._held:
            raise SlotError(state)
        return state


def _tap_product(x: Tensor, block: Tensor) -> Tensor:
    """A tapped layer's rows x [n, hidden] times its block of `fc` [hidden, hidden], transposed, in fp32 from the two
    bf16 operands, so the stage's sum rounds once: on CUDA one bf16 product with fp32 output, which reads the block
    once as stored; on the CPU, which has no such product, over the operands widened to fp32."""
    if x.is_cuda:
        return torch.mm(x, block.t(), out_dtype=torch.float32)
    return F.linear(x.float(), block.float())
