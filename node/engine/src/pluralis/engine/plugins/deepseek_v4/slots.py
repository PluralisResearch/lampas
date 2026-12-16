"""A DeepSeek V4 stage's state slots. A slot holds one session's state at addresses fixed for the stage's life, the
static buffers its layers hand values through, and one decode step per stage key that runs a position through every
layer over them.

Each layer runs in two halves split at the input of its mixture of experts. The first writes the mixture of experts'
input into the slot's hand-off buffers, and the closing half runs inside the next layer's first half, in one call with
its first mix (`Block.attention_half_rows`), and writes its output buffer, which the next layer reads in place; the
slot's `streams` take the stage's input and a step's last call closes the stage's last layer. The warm-up runs each
step at the last position that meets its key, so the reads are at their widest. vLLM's breakable capture
(`vllm/compilation/breakable_cudagraph.py`, Apache-2.0) runs a whole forward as one capture whose eager calls split it
into graph parts, and a stage's step here is that forward: every layer's two halves, with each layer's mixture of
experts called through the backend as an eager family, which a capturing backend runs between two graph parts. The
mixture of experts reads its input from the layer's `ffn_in`, writes into its `ffn_out` and reads the position's token
from the slot's `token`, so a replay's eager call finds every value where the graph parts left it. The in-graph lever
(`MoeLevers.in_graph`, which `fastest_levers` turns on with the grouped dispatch) instead calls the grouped dispatch in
place, so a capture records it inside the graph part around it and a step is one part, which only a dispatch that reads
the host for nothing and launches the same kernels whatever experts its rows chose can take, since a capture of a host
read would freeze the capture step's experts into every replay. llama.cpp's graphs read one context's cache by address,
since a context is one session, and a slot does the same for one session at a time. A capture freezes every address it
reads, so a slot's step reads only the slot's own tensors, the weights and the rotary tables, all made before a step
first runs and never moved. When a session ends, the stage takes its slot back and resets it for the next session of
the same draft length K, so one set of steps, and on a GPU one set of graphs, serves one session after another. The
stage makes a new slot only while every slot of that K is held. A new slot is warmed once: each step runs at a position
inside its key, and one whole position runs through every layer, the mixture of experts and the output head, so every
kernel a position uses has run before a session's first frame. Then the slot is reset. The stage owns its slots and
keys each step by its slot, rather than holding one session in module buffers; the warm-up writes into a slot that no
session holds, so it needs no snapshot and restore; and one step spans the stage's layers rather than capturing each
layer's halves on their own. Left out: the field's design, every session's state in one arena that a device-side slot
index selects (vLLM, SGLang and TensorRT-LLM), which a paged state would take. Every step first writes its frame's
index, the rotary rows, ring slots and lanes each kind of layer reads, once into the slot's buffers
(`frame_index.FrameIndex`), as SGLang's V4 backend builds its metadata once a batch, and each layer's attention reads
its views of them. A chunk has its own steps (`chunk_step`), one per chunk key: a frame's positions through every layer
at once over the first rows of the same buffers, which hold the widest frame the slot runs (`state.frame_rows`). Each
is made and captured at first sight, and the stage's load runs every key its first slot can meet (`warm_chunks`), so no
frame on that slot meets one first; a slot made while that one is held captures its chunk steps at its frames, and
builds no kernel there, since the first slot's warm-up built them all. Only two widths take one: a verify frame of K +
1 positions, which a prompt's pieces of that width share, and a prompt chunk of P positions starting at a multiple of P
(`model.prompt_pieces`). Over a context of 8,192 positions a V4 Flash or V4 Pro stage at K = 5 and P = 32 holds at most
25 verify-chunk steps, whose frames start anywhere, and 5 prompt-chunk steps, whose chunks start at multiples of 32
(103 if they started anywhere), beside its 6 decode steps: 36 a slot. Every width from 2 to K + 1 would make 93 a slot.
Over the served context of 262,144 positions, whose reads cross more rungs, it holds 109, 22 and 23: 154 a slot, 308 at
MAX_SESSIONS and 312 with the tail drafter's two a session (`drafter.py`), the bound `variants.slot_keys` derives.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import partial

import torch
from torch import Tensor

from pluralis.engine.plugins.deepseek_v4.attention import Attention
from pluralis.engine.plugins.deepseek_v4.block import Block, Closing
from pluralis.engine.plugins.deepseek_v4.config import V4Config
from pluralis.engine.plugins.deepseek_v4.frame_index import FrameIndex, LayerIndex
from pluralis.engine.plugins.deepseek_v4.state import (
    ACCUMULATOR,
    ACTIVATION,
    AttentionState,
    allocate_layer,
    frame_rows,
    holds_fp8_state,
)
from pluralis.engine.plugins.deepseek_v4.variants import (
    DECODE,
    LayerKey,
    LayerPlan,
    SlotKey,
    StageKey,
    key,
    keys,
    stage_keys,
)
from pluralis.engine.ports import SERIAL, ExecutionBackendPort, GraphVariant, SideStreams, StateDescriptor


class SlotError(RuntimeError):
    """A state that is not a slot a session holds on this stage: another stage's, another type, or a released one.
    This is an invariant of the state pool, which holds each state it acquires until it releases it."""

    def __init__(self, state: object) -> None:
        super().__init__(f"this {type(state).__name__} is not a slot this stage holds for a session")


@dataclass(frozen=True, slots=True, kw_only=True)
class Layer:
    """One layer of a stage: its index in the model, its block, its attention and the plan its keys come from."""

    index: int
    block: Block
    attention: Attention
    plan: LayerPlan


@dataclass(frozen=True, slots=True, kw_only=True)
class LayerBuffers:
    """One layer's static tensors in a slot, each with one row per position of the widest frame. `out` is the
    layer's output, streams [1, n, hc, dim] in bf16, which the next layer reads as its input. `ffn_in` and `ffn_out`
    [1, n, dim] in bf16 are the mixture of experts' input and output. `residual` [1, n, hc, dim] in bf16, `post`
    [1, n, hc] in fp32 and `comb` [1, n, hc, hc] in fp32 carry the rest of what the closing half reads."""

    residual: Tensor
    out: Tensor
    ffn_in: Tensor
    ffn_out: Tensor
    post: Tensor
    comb: Tensor

    def first(self, count: int) -> "LayerBuffers":
        """The same tensors' first `count` rows, views at fixed addresses, so one allocation serves every width."""
        return LayerBuffers(
            residual=self.residual.narrow(1, 0, count),
            out=self.out.narrow(1, 0, count),
            ffn_in=self.ffn_in.narrow(1, 0, count),
            ffn_out=self.ffn_out.narrow(1, 0, count),
            post=self.post.narrow(1, 0, count),
            comb=self.comb.narrow(1, 0, count),
        )

    def closing(self) -> Closing:
        """The layer's closing mix over these rows, which the next layer's first half or the step's close reads."""
        return Closing(x=self.ffn_out, residual=self.residual, post=self.post, comb=self.comb)


@dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """One decode step: the variant it runs as, the closure it runs, and a position inside its key, where the warm-up
    runs it. The closure takes no argument and returns nothing, as `GraphVariant`'s contract asks, and it is the same
    object at every call, since a backend that captures it keeps only a weak reference to it."""

    variant: GraphVariant
    run: Callable[[], None]
    position: int


@dataclass(frozen=True, slots=True, kw_only=True)
class LayerSlot:
    """One layer's part of a slot: its state; `wide`, its buffers at the widest frame's rows; `buffers`, their first
    row; and over that row its attention half for each key the layer meets, which closes the layer before it, and its
    mixture of experts, each a closure over the buffers that takes no argument and returns nothing. The mixture of
    experts is the
    closure of the eager family `moe_family`, which a capturing backend also holds by a weak reference, or with
    `moe_in_graph` a call inside the graph part around it."""

    state: AttentionState
    wide: LayerBuffers
    buffers: LayerBuffers
    pre: Mapping[LayerKey, Callable[[], None]]
    moe: Callable[[], None]
    moe_family: str
    moe_in_graph: bool


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Slot:
    """One session's state on a stage, at addresses fixed for the stage's life. `index` keys the slot's steps,
    `draft_length` is its K, and its rings and buffers hold F rows, the widest frame it runs (`state.frame_rows`: K + 1
    or the prompt chunk P). `position`, [1] int64, is the position a decode step runs at or the first of a chunk,
    `positions`, [F] int64, are a chunk's, which its step writes from `position`, and `offsets`, [F] int64, are their
    distances from it. `tokens`, [1, F] int64, are a frame's tokens, which route the hash layers' experts, and `token`
    is the view of the first, a decode step's. `streams`, [1, F, hc, dim] in bf16, are the stage's input, which the
    first layer reads. `frame_index` holds the rotary rows, ring slots and lanes of a frame's positions, which each
    step writes first and its layers read. `layers` holds each layer's buffers and halves in layer order, `steps` the
    decode step of each stage key, `chunks` the chunk steps made so far, one per chunk key, and `state` every state
    tensor with the descriptor it was allocated from."""

    index: int
    draft_length: int
    position: Tensor
    positions: Tensor
    offsets: Tensor
    tokens: Tensor
    token: Tensor
    streams: Tensor
    frame_index: FrameIndex
    layers: tuple[LayerSlot, ...]
    steps: Mapping[StageKey, Step]
    chunks: dict[tuple[StageKey, ...], Step]
    state: tuple[tuple[StateDescriptor, Tensor], ...]


def build_slot(  # noqa: PLR0913  # why: the slot's model, layers, plans, index, K, prompt chunk and backend, then the fp8 rule
    config: V4Config,
    layers: tuple[Layer, ...],
    plans: tuple[LayerPlan, ...],
    index: int,
    draft_length: int,
    prompt_chunk: int,
    backend: ExecutionBackendPort,
    *,
    fp8_attention: bool,
) -> Slot:
    """Slot `index` for `layers`, whose distinct compressing plans are `plans`, at K = `draft_length` and prompt chunks
    of `prompt_chunk` positions, every tensor from the backend, the state at its fill, the layers' attention state fp8
    where `state.holds_fp8_state` says so under `fp8_attention`, the model's rule
    (`config.keeps_attention_state_in_fp8`)."""
    state: list[tuple[StateDescriptor, Tensor]] = []

    def alloc(descriptor: StateDescriptor) -> Tensor:
        tensor = backend.alloc(descriptor)
        state.append((descriptor, tensor))
        return tensor

    width = frame_rows(draft_length, prompt_chunk)
    position, positions, offsets, tokens, streams = (
        backend.alloc(descriptor) for descriptor in frame_descriptors(config, width)
    )
    offsets.copy_(torch.arange(width, device=offsets.device))
    token = tokens.narrow(1, 0, 1)
    frame_index = FrameIndex(config, ((layer.plan, layer.attention.rope) for layer in layers), width, backend.alloc)
    parts: list[LayerSlot] = []
    fp8 = holds_fp8_state(config, backend.device_group()[0], switch=fp8_attention)
    for layer in layers:
        wide = _buffers(config, layer.index, width, backend)
        state_of_layer = allocate_layer(config, layer.index, draft_length, alloc, prompt_chunk=prompt_chunk, fp8=fp8)
        previous = parts[-1].buffers if parts else None
        opening = _opening(streams.narrow(1, 0, 1), previous)
        parts.append(_layer_slot(layer, state_of_layer, wide, opening, frame_index, position, token))
    steps: dict[StageKey, Step] = {}
    for stage_key, last in stage_keys(plans, config.max_positions).items():
        by_plan = dict(zip(plans, stage_key, strict=True))
        write = partial(frame_index.write, position, {plan: (layer_key,) for plan, layer_key in by_plan.items()})
        steps[stage_key] = _step(layers, tuple(parts), by_plan, index, last, write, backend)
    return Slot(
        index=index,
        draft_length=draft_length,
        position=position,
        positions=positions,
        offsets=offsets,
        tokens=tokens,
        token=token,
        streams=streams,
        frame_index=frame_index,
        layers=tuple(parts),
        steps=steps,
        chunks={},
        state=tuple(state),
    )


def buffer_descriptors(config: V4Config, layer: int, rows: int) -> tuple[StateDescriptor, ...]:
    """The static buffers of layer `layer` in a slot whose frames reach `rows` positions, in `LayerBuffers`' field
    order, each at its fill; with `frame_descriptors`, the slot's bytes beside its state (`memory.stage_memory`)."""
    hc, dim = config.hc_mult, config.dim
    shapes = (
        ("residual", (1, rows, hc, dim), ACTIVATION),
        ("out", (1, rows, hc, dim), ACTIVATION),
        ("ffn_in", (1, rows, dim), ACTIVATION),
        ("ffn_out", (1, rows, dim), ACTIVATION),
        ("post", (1, rows, hc), ACCUMULATOR),
        ("comb", (1, rows, hc, hc), ACCUMULATOR),
    )
    return tuple(
        StateDescriptor(name=f"layers.{layer}.{name}", shape=shape, dtype=dtype, fill=0.0)
        for name, shape, dtype in shapes
    )


def frame_descriptors(config: V4Config, rows: int) -> tuple[StateDescriptor, ...]:
    """A slot's position, a frame's positions and their offsets from it, a frame's tokens and the stage's input
    streams, for frames of up to `rows` positions."""
    return (
        StateDescriptor(name="position", shape=(1,), dtype=torch.int64, fill=0.0),
        StateDescriptor(name="positions", shape=(rows,), dtype=torch.int64, fill=0.0),
        StateDescriptor(name="offsets", shape=(rows,), dtype=torch.int64, fill=0.0),
        StateDescriptor(name="tokens", shape=(1, rows), dtype=torch.int64, fill=0.0),
        StateDescriptor(name="streams", shape=(1, rows, config.hc_mult, config.dim), dtype=ACTIVATION, fill=0.0),
    )


def _buffers(config: V4Config, layer: int, rows: int, backend: ExecutionBackendPort) -> LayerBuffers:
    descriptors = buffer_descriptors(config, layer, rows)
    return LayerBuffers(**{descriptor.name.rsplit(".", 1)[1]: backend.alloc(descriptor) for descriptor in descriptors})


def _moe(layer: Layer, buffers: LayerBuffers, tokens: Tensor) -> Callable[[], None]:
    """The layer's mixture of experts over `buffers`' rows, one call for all of them, its tokens in `tokens`."""
    block = layer.block

    def moe() -> None:
        buffers.ffn_out.copy_(block.moe(buffers.ffn_in, tokens))

    return moe


def _close(layer: Layer, buffers: LayerBuffers) -> Callable[[], None]:
    """The closing half of a stage's last layer, from the hand-off buffers into `out`, which no next layer runs."""
    closing = buffers.closing()
    ffn_half = layer.block.ffn_half_rows

    def close() -> None:
        ffn_half(closing, buffers.out)

    return close


def _opening(streams: Tensor, previous: LayerBuffers | None) -> tuple[Tensor, Closing | None]:
    """Where a layer's attention half finds its input over a frame's rows: the stage's `streams` for its first layer;
    the output buffer of the layer before for any other, which that layer's closing mix writes in the same call."""
    if previous is None:
        return streams, None
    return previous.out, previous.closing()


def _layer_slot(
    layer: Layer,
    state: AttentionState,
    wide: LayerBuffers,
    opening: tuple[Tensor, Closing | None],
    frame_index: FrameIndex,
    position: Tensor,
    token: Tensor,
) -> LayerSlot:
    buffers = wide.first(1)
    pre = {
        layer_key: _pre(
            layer, (layer_key,), state, buffers, opening, frame_index.layer(layer.plan, (layer_key,), position), SERIAL
        )
        for layer_key in keys(layer.plan)
    }
    return LayerSlot(
        state=state,
        wide=wide,
        buffers=buffers,
        pre=pre,
        moe=_moe(layer, buffers, token),
        moe_family=layer.block.moe_family,
        moe_in_graph=layer.block.moe_in_graph,
    )


def _pre(
    layer: Layer,
    layer_keys: tuple[LayerKey, ...],
    state: AttentionState,
    buffers: LayerBuffers,
    opening: tuple[Tensor, Closing | None],
    index: LayerIndex,
    pieces: SideStreams,
) -> Callable[[], None]:
    """The layer's attention half over the slot's state at the frame's positions, one key each, reading its views
    of the frame's index, `index`, from its `opening` into the hand-off buffers, its pieces on `pieces`; the residual
    streams land in place, the rest in copies."""
    attend = partial(layer.attention.forward, index=index, state=state, keys=layer_keys, pieces=pieces)
    attention_half = layer.block.attention_half_rows
    streams, closing = opening

    def run() -> None:
        ffn_in, post, comb = attention_half(streams, attend, buffers.residual, closing)
        buffers.ffn_in.copy_(ffn_in)
        buffers.post.copy_(post)
        buffers.comb.copy_(comb)

    return run


def _step(
    layers: tuple[Layer, ...],
    parts: tuple[LayerSlot, ...],
    by_plan: Mapping[LayerPlan, LayerKey],
    index: int,
    position: int,
    write: Callable[[], None],
    backend: ExecutionBackendPort,
) -> Step:
    """The step that runs a position through every layer at the key `by_plan` gives each compressing plan: the
    frame index's pass for the slot's position (`write`), then each layer's attention half at its key, which closes
    the layer before it, then its mixture of experts through the
    backend as its eager family (`Block.moe_family`) or, with the in-graph lever, in place inside the graph part; then
    the last layer's closing half. A mixture of experts run in place names its family at the end of the step's key."""
    halves = tuple(
        part.pre[by_plan[layer.plan] if layer.plan.ratio else key(layer.plan, position)]
        for layer, part in zip(layers, parts, strict=True)
    )
    close = _close(layers[-1], parts[-1].buffers)

    def run() -> None:
        write()
        for part, pre in zip(parts, halves, strict=True):
            pre()
            _run_moe(backend, part.moe_family, part.moe, in_graph=part.moe_in_graph)
        close()

    flat = tuple(value for layer_key in by_plan.values() for value in (layer_key.read_width, layer_key.compress))
    held = _held_in_graph(part.moe_family for part in parts if part.moe_in_graph)
    return Step(variant=GraphVariant(family=DECODE, key=(index, *flat, *held)), run=run, position=position)


def _held_in_graph(families: Iterable[str]) -> tuple[str, ...]:
    """The mixture-of-experts families a step runs inside its graph, each once, in order, which end the step's graph
    key, so the stage's report names the dispatch and kernel a capture holds as the eager families name the rest."""
    return tuple(sorted(set(families)))


def _run_moe(backend: ExecutionBackendPort, family: str, moe: Callable[[], None], *, in_graph: bool) -> None:
    """A layer's mixture of experts inside a step: called in place, so a capturing backend records it in the graph part
    around it, when it runs `in_graph`, and otherwise through the backend as its eager family, between two parts."""
    if in_graph:
        moe()
    else:
        backend.forward(family, moe)


def chunk_step(
    slot: Slot,
    layers: tuple[Layer, ...],
    plans: tuple[LayerPlan, ...],
    chunk_key: tuple[StageKey, ...],
    family: str,
    backend: ExecutionBackendPort,
) -> Step:
    """The slot's step of `family` (a verify chunk or a prompt chunk) for a chunk of `chunk_key`, each position's stage
    key, made at its first sight and kept for the slot's life: the positions written from `position` and the frame
    index's pass over them, then each layer's attention half over the chunk's rows, which closes the layer before it,
    with its pieces on the backend's side streams, and its mixture of experts through the backend as its eager family
    or in place inside the graph part, one call for all the rows; then the last layer's closing half. The variant's key
    is the slot, the width and each position's stage key, then the family of a mixture of experts run in place. Its
    first run captures it, in mid-session where a backend captures: the warm-up runs it three times over the frame's
    own inputs, which is safe here, since every write lands at the position that makes it, so a second run writes the
    same values and reads what the first left of its own earlier rows."""
    step = slot.chunks.get(chunk_key)
    if step is not None:
        return step
    count = len(chunk_key)
    pieces = backend.side_streams()
    positions, offsets, position = slot.positions.narrow(0, 0, count), slot.offsets.narrow(0, 0, count), slot.position
    tokens = slot.tokens.narrow(1, 0, count)
    by_plan = [dict(zip(plans, stage_key, strict=True)) for stage_key in chunk_key]
    parts: list[tuple[Callable[[], None], Callable[[], None], Block]] = []
    previous: LayerBuffers | None = None
    for layer, part in zip(layers, slot.layers, strict=True):
        layer_keys = tuple(found[layer.plan] if layer.plan.ratio else key(layer.plan, 0) for found in by_plan)
        buffers = part.wide.first(count)
        opening = _opening(slot.streams.narrow(1, 0, count), previous)
        layer_index = slot.frame_index.layer(layer.plan, layer_keys, positions)
        pre = _pre(layer, layer_keys, part.state, buffers, opening, layer_index, pieces)
        parts.append((pre, _moe(layer, buffers, tokens), layer.block))
        previous = buffers
    frozen = tuple(parts)
    close = _close(layers[-1], slot.layers[-1].wide.first(count))
    write = partial(slot.frame_index.write, positions, {plan: [found[plan] for found in by_plan] for plan in plans})

    def run() -> None:
        positions.copy_(position + offsets)
        write()
        for pre, moe, block in frozen:
            pre()
            _run_moe(backend, block.moe_family, moe, in_graph=block.moe_in_graph)
        close()

    flat = tuple(value for stage_key in chunk_key for one in stage_key for value in (one.read_width, one.compress))
    held = _held_in_graph(block.moe_family for _, _, block in frozen if block.moe_in_graph)
    made = Step(variant=GraphVariant(family=family, key=(slot.index, count, *flat, *held)), run=run, position=0)
    slot.chunks[chunk_key] = made
    return made


def reset(slot: Slot) -> None:
    """Fill every state tensor of `slot` with its descriptor's value, the state a fresh session starts from."""
    for descriptor, tensor in slot.state:
        tensor.fill_(descriptor.fill)


def warm(slot: Slot, backend: ExecutionBackendPort, whole_position: Callable[[Slot], None]) -> None:
    """Run each of the slot's steps once at the last position that meets its key, then `whole_position`, which runs
    one position through every layer, the mixture of experts and the output head, then reset the slot. Every kernel a
    position uses has then run once."""
    for step in slot.steps.values():
        slot.position.fill_(step.position)
        backend.forward(step.variant, step.run)
    whole_position(slot)
    reset(slot)


def warm_chunks(
    slot: Slot,
    layers: tuple[Layer, ...],
    plans: tuple[LayerPlan, ...],
    found: Iterable[SlotKey],
    backend: ExecutionBackendPort,
) -> None:
    """Make the chunk step of each key in `found` on `slot` (`chunk_step`) and run it once from the first position of
    the last frame that meets the key, where its reads are widest, then reset the slot. A backend with graphs captures
    each step there, and every kernel that builds at its first launch of a chunk's rows or read widths, MegaMoE's split
    kernel at a prompt chunk's rows among them, builds then, so no frame on the slot builds or captures."""
    for chunk in found:
        step = chunk_step(slot, layers, plans, chunk.key, chunk.family, backend)
        slot.position.fill_(chunk.start)
        backend.forward(step.variant, step.run)
    reset(slot)


class SlotTable:
    """A stage's slots, each held by at most one session at a time. The table makes a slot only while every slot of
    that K is held, so a stage holds at most as many slots of a K as the state pool holds sessions at once
    (`config.MAX_SESSIONS`). It keeps no reference to the function that makes a slot, so a stage model that holds its
    table holds no reference cycle, and its graphs leave its backend's live count when its last reference goes, not
    when the cycle collector next runs."""

    def __init__(self) -> None:
        self._slots: list[Slot] = []
        self._held: set[int] = set()

    def acquire(self, draft_length: int, make: Callable[[int, int], Slot]) -> Slot:
        """A slot of K = `draft_length` for a new session: a released one after a reset, or else a new one that
        `make(index, draft_length)` builds, warmed and reset."""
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
