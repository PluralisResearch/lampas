"""Each tiny DeepSeek V4 stage step can be captured as CUDA graphs, audited on the CPU (GRAPH-3).

A CUDA graph replays a fixed sequence of kernel launches over fixed addresses. A step whose program depends on its
position therefore captures without error and then replays the capture's position at every later one. The audit runs
the stage of all eight layers over the whole context on one slot, one position a call, through the CPU backend with a
recorder at the port, so it sees each step as a capturing backend would, a `GraphVariant` with its `fn`, and each
layer's mixture of experts inside it as the eager call a capturing backend runs between two graph parts. At two
positions that share the stage's key (`variants.stage_key`), it records the step's aten program outside the eager
calls: each op with every tensor argument's shape, strides, dtype and storage offset, every other argument, and the
storage address of every tensor the step reads but did not make. It also watches for any call that drains, one that
reads a device value on the host, which a capture refuses, or builds a tensor from host values, which a capture would
replay unchanged: by the call's name (`DRAINS`), or for `.to()`, `repeat_interleave` and `where` by its arguments
(`BY_ARGUMENTS`).
The two programs must be equal, neither may drain, and both calls must keep the variant's contract, the same variant
with the same `fn`, called with no argument and returning nothing, the eager calls inside it too. The mixture of
experts, which drains the host to route, runs in those eager calls and outside every graph part.

Precedent: torch's own rules. Its CUDA semantics notes, "CUDA Graphs", list what a capture refuses or freezes: a sync
of the host with the device, and the addresses and host values the capture saw. Its function docs name the calls that
synchronise (`torch/_torch_docs.py`: `nonzero`, `argwhere`, and `repeat_interleave` without `output_size`), and
`torch.cuda.set_sync_debug_mode` flags a sync as it happens on a CUDA device. The audit runs on the CPU, where that
mode sees nothing and `.tolist()`, `.cpu()` and `.numpy()` emit no aten op, so it watches calls at the function level
(`TorchFunctionMode`) and records the program at the dispatch level (`TorchDispatchMode`). Left out: `torch.normal`
with a tensor std and an index by a boolean mask, which synchronise by their arguments as `repeat_interleave` does,
since neither runs in a step's code (the V4 plugin's layers and the CPU reference).
"""

import dataclasses
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any, Final, override

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.kernels.fused_experts import SharedWorkspace
from pluralis.engine.plugins.deepseek_v4.attention import Attention, rope_table
from pluralis.engine.plugins.deepseek_v4.config import CONFIGS, TINY
from pluralis.engine.plugins.deepseek_v4.frame_index import FrameIndex, LayerIndex
from pluralis.engine.plugins.deepseek_v4.moe import ExpertWorkspaces, MoE
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.deepseek_v4.state import AttentionState, allocate_layer
from pluralis.engine.plugins.deepseek_v4.variants import LayerKey, LayerPlan, key, layer_plan
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.ports import SERIAL, GraphVariant, SideStreams
from pluralis.testing.manifests import RingStage, manifest

CPU: Final = torch.device("cpu")
# why: the bf16 tiny configuration and the one with V4 Flash's weight formats, whose projections run the fp8 GEMMs
MODELS = (
    pytest.param("deepseek-v4-tiny", id="bf16"),
    pytest.param("deepseek-v4-tiny-quantised", id="fp8-fp4"),
)
DRAFT_LENGTH = 3
# why: a sequence that fills the context, so the steps of the indexer's second rung and of the last windows run
FULL_CONTEXT = tuple(
    torch.randint(0, TINY.vocab_size, (TINY.max_positions,), generator=torch.Generator().manual_seed(5)).tolist()
)
# why: each case is a step of slot 0 by its family and its key, (slot, indexer width, its compress flag, plain
# compressor width, its compress flag), derived by hand from the ratios (0, 0, 4, 8, 4, 8, 4, 8): the indexer's rung
# 16 up to position 66 and 64 from 67, the ratio-4 flag where (p + 1) % 4 == 0 and the ratio-8 flag where
# (p + 1) % 8 == 0, with two positions where the stage runs it
CASES: Final = (
    ("decode", (0, 16, False, 32, False), (4, 41), "rung-16-without-compression"),
    ("decode", (0, 16, True, 32, False), (3, 59), "rung-16-compressing-at-ratio-4"),
    ("decode", (0, 16, True, 32, True), (7, 63), "rung-16-compressing-at-both-ratios"),
    ("decode", (0, 64, False, 32, False), (68, 200), "rung-64-without-compression"),
    ("decode", (0, 64, True, 32, False), (67, 251), "rung-64-compressing-at-ratio-4"),
    ("decode", (0, 64, True, 32, True), (71, 255), "rung-64-compressing-at-both-ratios"),
)
# why: each of the eight layers calls its mixture of experts once a step
EAGER_CALLS: Final = 8
WATCHED: Final = frozenset(
    (family, step_key, position) for family, step_key, positions, _ in CASES for position in positions
)
# why: each torch call that drains whatever its arguments, with what it reads on the host
DRAINS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "item": "one element, into a Python number",
        "tolist": "every element, into Python numbers",
        "__bool__": "one element, to branch on",
        "__int__": "one element, into a Python int",
        "__float__": "one element, into a Python float",
        "__index__": "one element, to index with",
        "is_nonzero": "one element, into a Python bool",
        "equal": "the comparison, into a Python bool",
        "cpu": "the whole tensor, copied to the host",
        "numpy": "the whole tensor, which numpy needs on the host",
        "nonzero": "the count of nonzero elements, which sizes its output",
        "argwhere": "the count of nonzero elements, which sizes its output",
        "masked_select": "the count of selected elements, which sizes its output",
        "unique": "the count of distinct values, which sizes its output",
        "unique_consecutive": "the count of runs, which sizes its output",
        "bincount": "the largest value, which sizes its output",
        "tensor": "nothing, but it copies host values in, which a capture would replay unchanged",
        "as_tensor": "nothing, but it copies host values in, which a capture would replay unchanged",
    }
)


def _names_a_device(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Whether a `.to()` call names a device, the only case in which it moves a tensor. Its first argument after the
    tensor is a dtype, `None`, or else a device, a device's name or index, or a tensor whose device it takes. A device
    can also come as `device=`, and a tensor whose device and dtype the result takes as `tensor=`. On the CPU,
    `position.to("cpu")` returns the position itself with no aten op, and on a CUDA stage it copies it to the host."""
    first = args[1] if len(args) > 1 else None
    by_position = first is not None and not isinstance(first, torch.dtype)
    return by_position or kwargs.get("device") is not None or kwargs.get("tensor") is not None


def _sizes_by_tensor_repeats(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Whether a `repeat_interleave` call sizes its output from repeats held in a tensor, which torch reads on the host
    unless `output_size` gives the size: the repeats alone (`repeat_interleave(repeats)`), or a tensor of repeats after
    the input. Integer repeats need no read."""
    if kwargs.get("output_size") is not None:
        return False
    repeats = args[1] if len(args) > 1 else kwargs.get("repeats", args[0] if args else None)
    return isinstance(repeats, torch.Tensor)


def _condition_alone(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Whether a `where` call holds its condition alone, which torch documents as `nonzero(condition, as_tuple=True)`,
    sized by the count of true elements; with the two values to pick from, it picks element by element."""
    return len(args) + len(kwargs) == 1


# why: each torch call that drains only with some arguments, by the check of its arguments
BY_ARGUMENTS: Final[Mapping[str, Callable[[tuple[Any, ...], dict[str, Any]], bool]]] = MappingProxyType(
    {"to": _names_a_device, "repeat_interleave": _sizes_by_tensor_repeats, "where": _condition_alone}
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Recording:
    """One call's aten program, op by op, and the names of the drains it called, in order."""

    program: tuple[object, ...]
    drains: tuple[str, ...]


class _Drains(TorchFunctionMode):
    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []
        self.on = True

    @override
    def __torch_function__(
        self, func: Callable[..., Any], types: object, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        kwargs = kwargs or {}
        name = getattr(func, "__name__", str(func))
        by_arguments = BY_ARGUMENTS.get(name)
        if self.on and (name in DRAINS or (by_arguments is not None and by_arguments(args, kwargs))):
            self.names.append(name)
        return func(*args, **kwargs)


class _Tape(TorchDispatchMode):
    """Each aten op with its arguments' signatures, while it is on. A tensor's storage address is recorded only when
    the step did not make the storage, since a graph's own allocations get their addresses from its pool at capture."""

    def __init__(self) -> None:
        super().__init__()
        self.ops: list[object] = []
        self.on = True
        self._made: set[int] = set()

    @override
    def __torch_dispatch__(
        self, func: Any, types: object, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        kwargs = kwargs or {}
        if not self.on:
            return func(*args, **kwargs)
        leaves = pytree.tree_leaves((args, kwargs))
        read = {leaf.untyped_storage().data_ptr() for leaf in leaves if isinstance(leaf, torch.Tensor)}
        self.ops.append((str(func), pytree.tree_map(self._signature, (args, kwargs))))
        out = func(*args, **kwargs)
        for leaf in pytree.tree_leaves(out):
            if isinstance(leaf, torch.Tensor) and leaf.untyped_storage().data_ptr() not in read:
                self._made.add(leaf.untyped_storage().data_ptr())
        return out

    def _signature(self, value: object) -> object:
        if not isinstance(value, torch.Tensor):
            return value
        address = value.untyped_storage().data_ptr()
        layout = (tuple(value.shape), value.stride(), value.dtype, value.storage_offset())
        return ("made", *layout) if address in self._made else ("read", *layout, address)


def _record(step: Callable[[], object], watches: list[tuple[_Drains, _Tape]] | None = None) -> Recording:
    """The program and drains of `step`. With `watches`, the two instruments sit on it while the step runs, so a
    caller inside the step can turn them off around an eager call."""
    drains, tape = _Drains(), _Tape()
    if watches is not None:
        watches.append((drains, tape))
    with torch.no_grad(), drains, tape:
        step()
    return Recording(program=tuple(tape.ops), drains=tuple(drains.names))


def program_difference(first: Recording, second: Recording) -> str | None:
    """Where two programs part, as the op's index and both records, or None when they are equal."""
    for index, (one, other) in enumerate(zip(first.program, second.program, strict=False)):
        if one != other:
            return f"op {index}: {one} against {other}"
    if len(first.program) != len(second.program):
        return f"{len(first.program)} ops against {len(second.program)}"
    return None


def attention_recordings(
    model_id: str, layer: int, positions: tuple[int, int], attention_type: type[Attention] = Attention
) -> tuple[Recording, Recording]:
    """Layer `layer`'s attention run from position 0 through the later of `positions` on one state, each call after
    the frame index's pass over its position as a slot's step runs it, recorded at each of `positions`. Each position's
    input is copied into one buffer first, as a graph's input is. `attention_type` is the attention itself, or a
    subclass that plants a defect for a negative control."""
    config = CONFIGS[model_id]
    rope = rope_table(config, compressed=bool(config.compress_ratios[layer]), device=CPU)
    attention = attention_type(config, SeededWeights(config), f"layers.{layer}.attn.", layer, rope, deep_gemm=False)
    state = allocate_layer(config, layer, DRAFT_LENGTH, CpuBackend().alloc, prompt_chunk=1)
    plan = layer_plan(config, layer)
    frame_index = FrameIndex(config, [(plan, rope)], DRAFT_LENGTH + 1, CpuBackend().alloc)
    inputs = torch.randn(max(positions) + 1, 1, 1, config.dim, generator=torch.Generator().manual_seed(3))
    buffer = torch.empty(1, 1, config.dim, dtype=torch.bfloat16)
    device_position = torch.empty(1, dtype=torch.int64)
    recordings: dict[int, Recording] = {}
    for position in range(max(positions) + 1):
        buffer.copy_(inputs[position])
        device_position.fill_(position)
        layer_keys = (key(plan, position),)
        index = frame_index.layer(plan, layer_keys, device_position)
        step = partial(_indexed_forward, attention, frame_index, plan, buffer, index, state, layer_keys)
        if position in positions:
            recordings[position] = _record(step)
        else:
            with torch.no_grad():
                step()
    return recordings[positions[0]], recordings[positions[1]]


def _indexed_forward(  # why: a slot step's attention, its frame index and plan, then its inputs
    attention: Attention,
    frame_index: FrameIndex,
    plan: LayerPlan,
    x: torch.Tensor,
    index: LayerIndex,
    state: AttentionState,
    keys: Sequence[LayerKey],
) -> torch.Tensor:
    """The frame index's pass over the frame's positions, then the attention over them, as a slot's step runs a
    layer."""
    frame_index.write(index.positions, {plan: keys})
    return attention.forward(x, index, state, keys, SERIAL)


@dataclass(frozen=True, slots=True, kw_only=True)
class EagerCall:
    """One eager call inside a graph step: its variant, its function, the arguments it came with and what it
    returned."""

    variant: Hashable
    fn: Callable[..., object]
    arguments: tuple[object, ...]
    returned: object


@dataclass(frozen=True, slots=True, kw_only=True)
class StepCall:
    """One call of a graph step through the backend: its variant, its function, the arguments it came with, its
    recording outside its eager calls, what it returned, and the eager calls it made, in order."""

    variant: GraphVariant
    fn: Callable[..., object]
    arguments: tuple[object, ...]
    recording: Recording
    returned: object
    eager: tuple[EagerCall, ...]


class _Recorder(CpuBackend):
    """The CPU backend, recording each graph step in WATCHED as it runs it, by family, key and position, with the
    instruments off inside each eager call the step makes, which a capturing backend runs outside its graph parts. The
    audit sets `position` before each call of the stage, since a step takes no argument."""

    def __init__(self) -> None:
        super().__init__()
        self.position = -1
        self.calls: dict[tuple[str, tuple[int | bool | str, ...], int], StepCall] = {}
        self._watches: list[tuple[_Drains, _Tape]] = []
        self._eager_calls: list[EagerCall] = []

    @override
    def forward[**P, R](self, variant: Hashable, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        if self._watches and not isinstance(variant, GraphVariant):
            return self._eager_call(variant, fn, *args, **kwargs)
        if not isinstance(variant, GraphVariant) or (variant.family, variant.key, self.position) not in WATCHED:
            return super().forward(variant, fn, *args, **kwargs)
        returned: list[R] = []
        self._eager_calls = []
        try:
            recording = _record(lambda: returned.append(fn(*args, **kwargs)), self._watches)
        finally:
            self._watches.clear()
        call = StepCall(
            variant=variant,
            fn=fn,
            arguments=(*args, *kwargs.values()),
            recording=recording,
            returned=returned[0],
            eager=tuple(self._eager_calls),
        )
        self.calls[variant.family, variant.key, self.position] = call
        return returned[0]

    def _eager_call[**P, R](self, variant: Hashable, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        (drains, tape) = self._watches[-1]
        drains.on, tape.on = False, False
        try:
            returned = super().forward(variant, fn, *args, **kwargs)
        finally:
            drains.on, tape.on = True, True
        self._eager_calls.append(
            EagerCall(variant=variant, fn=fn, arguments=(*args, *kwargs.values()), returned=returned)
        )
        return returned


@pytest.fixture(scope="module", params=MODELS)
def steps(request: pytest.FixtureRequest) -> dict[tuple[str, tuple[int | bool | str, ...], int], StepCall]:
    """The stage of all eight layers loaded on the recorder and run over the whole context on its first slot, one
    position a call, each watched step recorded where it runs."""
    recorder = _Recorder()
    model = dataclasses.replace(DEEPSEEK_V4_TINY, model_id=request.param)
    ring = manifest([RingStage(node_id="node-0", address="127.0.0.1:9", layer_start=0, layer_end=8)], model=model)
    stage = DeepSeekV4Plugin().load_stage(ring, 0, recorder)  # pyright: ignore[reportArgumentType]  # why: pyright 1.1.414 loses a generic method's type under typing.override, so the recorder's forward, the base's own signature, fails the port's match
    state = stage.new_state(DRAFT_LENGTH)
    for position, token in enumerate(FULL_CONTEXT):
        recorder.position = position
        stage.run(state, position, [token], None)
    return recorder.calls


@pytest.mark.assertion("GRAPH-3")
@pytest.mark.parametrize(
    ("family", "step_key", "positions"),
    [pytest.param(family, step_key, positions, id=name) for family, step_key, positions, name in CASES],
)
def test_two_positions_with_one_key_run_one_program_over_the_same_addresses_without_a_drain(
    steps, family, step_key, positions
):
    """At two positions with one key, the stage runs the same step, one variant with one `fn` called with no argument
    and returning nothing, which makes the same eight eager calls, each one `fn` with no argument returning nothing,
    and outside them runs the same ops on the same shapes, strides, storage offsets and arguments, reads every outside
    tensor at the same address, and moves no value to the host. A position the step reads as a Python int (a rotary
    row sliced by it, a window lane list built from it, a read width cut from the visible count), a row chosen outside
    the step and passed in, a host value copied in, or the position moved to the host would give the two positions
    different programs or a drain, and the graph captured at one would replay that position's rows at the other. A
    new variant or a new `fn` for each call would capture again at every position, and a step or an eager call that
    took an argument or returned a tensor would see neither once a graph replays it."""
    first, second = steps[family, step_key, positions[0]], steps[family, step_key, positions[1]]
    assert first.variant is second.variant
    assert first.fn is second.fn
    assert (first.arguments, first.returned, second.arguments, second.returned) == ((), None, (), None)
    assert [(call.variant, call.fn) for call in first.eager] == [(call.variant, call.fn) for call in second.eager]
    assert {(call.arguments, call.returned) for call in (*first.eager, *second.eager)} == {((), None)}
    assert (len(first.eager), len(second.eager)) == (EAGER_CALLS, EAGER_CALLS)
    assert program_difference(first.recording, second.recording) is None
    assert (first.recording.drains, second.recording.drains) == ((), ())


@pytest.mark.assertion("GRAPH-3")
def test_the_audit_reports_the_drain_of_the_routed_experts():
    """The negative control. The mixture of experts reads its experts' counts on the host to route (`bincount(...)
    .tolist()`), so the audit of one call reports that drain; an audit that missed it, as a dispatch-only tape misses a
    CPU `.tolist()`, would pass a step that cannot be captured."""
    workspace = ExpertWorkspaces(fused=SharedWorkspace(), wide=None)
    moe = MoE(TINY, SeededWeights(TINY), "layers.3.ffn.", 3, deep_gemm=False, workspace=workspace)
    x = torch.randn(1, 1, TINY.dim, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    recording = _record(lambda: moe.forward(x, torch.zeros(1, 1, dtype=torch.int64)))
    assert "tolist" in recording.drains


class _PositionOnTheHost(Attention):
    """The attention with `positions.to("cpu")` planted on the frame's positions it reads."""

    @override
    def forward(
        self,
        x: torch.Tensor,
        index: LayerIndex,
        state: AttentionState,
        keys: Sequence[LayerKey],
        pieces: SideStreams,
    ) -> torch.Tensor:
        index = dataclasses.replace(index, positions=index.positions.to("cpu"))
        return super().forward(x, index, state, keys, pieces)


class _PositionOnTheHostByKeyword(Attention):
    """The attention with `positions.to(device="cpu")` planted on the frame's positions it reads."""

    @override
    def forward(
        self,
        x: torch.Tensor,
        index: LayerIndex,
        state: AttentionState,
        keys: Sequence[LayerKey],
        pieces: SideStreams,
    ) -> torch.Tensor:
        index = dataclasses.replace(index, positions=index.positions.to(device="cpu"))
        return super().forward(x, index, state, keys, pieces)


class _PositionOnTheHostByTemplate(Attention):
    """The attention with `positions.to(tensor=...)`, a host tensor as the template, on the positions it reads."""

    @override
    def forward(
        self,
        x: torch.Tensor,
        index: LayerIndex,
        state: AttentionState,
        keys: Sequence[LayerKey],
        pieces: SideStreams,
    ) -> torch.Tensor:
        template = torch.empty(1, dtype=torch.int64, device=CPU)
        moved = index.positions.to(tensor=template)  # pyright: ignore[reportCallIssue]  # why: torch takes it, its stubs don't
        return super().forward(x, dataclasses.replace(index, positions=moved), state, keys, pieces)


class _PositionToNoDevice(Attention):
    """The attention with `positions.to(None)` planted on the positions it reads, which names no device."""

    @override
    def forward(
        self,
        x: torch.Tensor,
        index: LayerIndex,
        state: AttentionState,
        keys: Sequence[LayerKey],
        pieces: SideStreams,
    ) -> torch.Tensor:
        index = dataclasses.replace(index, positions=index.positions.to(None))
        return super().forward(x, index, state, keys, pieces)


class _PositionRepeatedByATensor(Attention):
    """The attention with the frame's positions it reads repeated once each by a tensor of repeats,
    `repeat_interleave` with no `output_size`."""

    @override
    def forward(
        self,
        x: torch.Tensor,
        index: LayerIndex,
        state: AttentionState,
        keys: Sequence[LayerKey],
        pieces: SideStreams,
    ) -> torch.Tensor:
        flat = index.positions.flatten()
        repeated = flat.repeat_interleave(torch.ones_like(flat)).view_as(index.positions)
        return super().forward(x, dataclasses.replace(index, positions=repeated), state, keys, pieces)


class _PositionPickedByItsCondition(Attention):
    """The attention with the frame's positions it reads indexed by `torch.where` over a condition alone, which every
    position meets."""

    @override
    def forward(
        self,
        x: torch.Tensor,
        index: LayerIndex,
        state: AttentionState,
        keys: Sequence[LayerKey],
        pieces: SideStreams,
    ) -> torch.Tensor:
        flat = index.positions.flatten()
        picked = flat[torch.where(flat >= 0)[0]].view_as(index.positions)
        return super().forward(x, dataclasses.replace(index, positions=picked), state, keys, pieces)


@pytest.mark.assertion("GRAPH-3")
@pytest.mark.parametrize(
    ("planted", "drain"),
    [
        pytest.param(_PositionOnTheHost, "to", id="device-name"),
        pytest.param(_PositionOnTheHostByKeyword, "to", id="device-keyword"),
        pytest.param(_PositionOnTheHostByTemplate, "to", id="tensor-keyword"),
        pytest.param(_PositionRepeatedByATensor, "repeat_interleave", id="tensor-repeats"),
        pytest.param(_PositionPickedByItsCondition, "where", id="condition-alone"),
    ],
)
def test_the_audit_reports_a_drain_that_only_its_arguments_reveal(planted, drain):
    """The negative control for the calls that drain by their arguments. `positions.to("cpu")` planted on the positions
    the attention reads, or the same with `device=` or `tensor=`, returns the positions themselves on the CPU, with no
    aten op, while on a CUDA stage it copies them to the host inside the capture; the positions repeated by a tensor of
    repeats give the same values on the CPU, while on a CUDA stage torch reads the repeats on the host to size its
    output, and so do the positions indexed by `where` over a condition alone, by the count of true elements. An audit
    that matched names alone, or missed the arguments, would pass those steps. The audit reports one drain at each of
    the two positions."""
    first, second = attention_recordings("deepseek-v4-tiny", 0, (0, 1), planted)
    assert (first.drains, second.drains) == ((drain,), (drain,))


@pytest.mark.assertion("GRAPH-3")
def test_the_audit_lets_a_move_that_names_no_device_pass():
    """`positions.to(None)` planted on the positions the attention reads names no device and moves nothing on any
    stage, so the audit reports no drain at either position. An audit that took any argument after the tensor for a
    device would refuse a step that a capture records."""
    first, second = attention_recordings("deepseek-v4-tiny", 0, (0, 1), _PositionToNoDevice)
    assert (first.drains, second.drains) == ((), ())
