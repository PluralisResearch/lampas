"""The tiny DeepSeek V4's decode steps and the tiny MiMo-V2's frame steps captured as CUDA graphs on one GPU, GRAPH-1,
GRAPH-2, GRAPH-5, GRAPH-7 and SLOT-1's gpu arm.

A CUDA backend made with `graphs` captures each stage step, one position through every layer, as CUDA graph parts with
each layer's mixture of experts eager between them (`backends.cuda_graphs`), when the stage loads, and replays the
parts at every position; the load also runs each verify chunk and prompt chunk its first slot can meet, which captures
those too. GRAPH-1 holds a replay to the eager twin, the same stage model on a backend made without graphs on the
same GPU, which runs the same code over the same kind of buffers, so only a value that a capture froze
separates the two: every position's logits and taps over the whole context, then every state tensor of the slot, raw
bits, at both tiny configurations and at the quantised one with `wo_a` in fp8 as `config.FP8_WO_A` keeps it. A MiMo
stage captures one step a frame width, the whole stage in one graph part, so its row runs every width from two starting
positions on the same graph. GRAPH-2 holds the bound on live graphs, a capture past it refused at load and in
mid-serve, and the report that names every live graph, also as the composition root emits it for a tail. GRAPH-5 holds
a capture that fails inside: its graph part is ended and the backend serves on; and a capture whose collection frees
the backend's last graph, which captures into a new pool. GRAPH-7 holds the capture without torch's fills of new
tensors: a replay runs no fill kernel, and everything outside a graph part keeps the process's setting. SLOT-1's gpu
arm holds a recycled slot and two slots held at once to the eager twin's rows of each session alone, and the drafter's
within the error margins of DeepSeek's reference, run in bf16 on the same GPU and in float64 on the CPU, where graphs
of one slot replaying another's tensors would serve wrong rows. A watched backend, the CUDA backend with one check
added, records the address of every tensor a graph step's closure reaches when the step first runs, which captures it:
the slot's tensors, and the layers' weights and rotary tables, which no allocation of the backend's makes. Before every
later run it walks the closure again and compares each tensor's address, as TensorRT-LLM's runner checks its static
buffers at each replay (`_check_strict_buffer_stability`): a replay reads the addresses its capture read, so a tensor
the model now binds at another address, an equal-valued copy among them, would leave the graph reading memory the model
no longer uses. The check keeps addresses only, no tensor.
"""

import dataclasses
import functools
import gc
import inspect
import json
import uuid
import weakref
from collections import Counter
from collections.abc import Callable, Hashable, Iterator, Mapping
from types import ModuleType
from typing import Any, Final, cast, override

import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, LANE_PREFILL_CHUNK, RingModel
from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.plan import SessionRef
from pluralis.contracts.transports import dial_address
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.backends.cuda_graphs import GraphBoundError
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.composition_root import CompositionRoot
from pluralis.engine.config import MAX_SESSIONS
from pluralis.engine.plugins.deepseek_v4.config import CONFIGS, TINY
from pluralis.engine.plugins.deepseek_v4.drafter import STEP_FAMILIES
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.deepseek_v4.slots import Slot
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID
from pluralis.engine.plugins.mimo_v2.config import TINY as MIMO_TINY
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.mimo_v2.slots import Slot as MiMoSlot
from pluralis.engine.plugins.mimo_v2.state import PROMPT_CHUNK
from pluralis.engine.ports import DrafterPort, GraphVariant, StageModelPort
from pluralis.engine.state.pool import StatePool
from pluralis.telemetry.sink import EVENTS_FILE
from pluralis.testing.manifests import RingStage, manifest, profile
from pluralis.testing.reference import first_difference, outside_margins
from pluralis.testing.reference.deepseek_v4 import ReferenceV4
from pluralis.transport import Transport

CUDA: Final = torch.device("cuda", 0)
# why: torch makes `fill_uninitialized_memory` a property by swapping this module's class, which its stubs don't show
DETERMINISTIC: Final[Any] = torch.utils.deterministic
# why: the bf16 tiny configuration and the one with V4 Flash's weight formats
MODELS = (
    pytest.param("deepseek-v4-tiny", id="bf16"),
    pytest.param("deepseek-v4-tiny-quantised", id="fp8-fp4"),
)
DRAFT_LENGTH: Final = 3
FULL_CONTEXT = tuple(
    torch.randint(0, TINY.vocab_size, (TINY.max_positions,), generator=torch.Generator().manual_seed(5)).tolist()
)
FIRST = tuple(torch.randint(0, TINY.vocab_size, (40,), generator=torch.Generator().manual_seed(4)).tolist())
SECOND = tuple(torch.randint(0, TINY.vocab_size, (40,), generator=torch.Generator().manual_seed(6)).tolist())
# why: the tiny configuration whose experts take the grouped dispatch inside a graph, so its drafter's steps are graphs
QUANTISED: Final = "deepseek-v4-tiny-quantised"
# why: GRAPH-1's stages, each tiny configuration with `wo_a` in bf16 and the quantised one again with it in fp8, which
# a plugin given a switch set naming it keeps by V4 Flash 0731's rule, so a stage graph replays SGLang's quantiser and
# DeepGEMM's einsum
REPLAYED = (
    pytest.param("deepseek-v4-tiny", frozenset(), id="bf16"),
    pytest.param(QUANTISED, frozenset(), id="fp8-fp4"),
    pytest.param(QUANTISED, frozenset({QUANTISED}), id="fp8-fp4-with-the-fp8-wo-a"),
)
# why: blocks anchored in the tiny's filling window of 16 and past its wrap, after commits of 5, 4, 8 and 6 positions
DRAFT_ANCHORS: Final = (5, 9, 17, 23)
FIRST_SESSION: Final = SessionRef(session_id="s-1", session_epoch=1)
SECOND_SESSION: Final = SessionRef(session_id="s-2", session_epoch=1)
# why: the stage of all eight layers meets six keys, worked out by hand from the ratios (0, 0, 4, 8, 4, 8, 4, 8): the
# indexer's rung 16 up to position 66 and 64 from 67, the ratio-4 compress flag, and the ratio-8 one, which is set
# only where the ratio-4 one is; the plain compressor reads its one width, 32. In the order the positions first meet
# them (0, 3, 7, 67, 68, 71), each as (slot, indexer width, its flag, plain width, its flag)
STAGE_KEYS: Final = (
    (0, 16, False, 32, False),
    (0, 16, True, 32, False),
    (0, 16, True, 32, True),
    (0, 64, True, 32, False),
    (0, 64, False, 32, False),
    (0, 64, True, 32, True),
)
# why: eight layers, each attention half, which closes the layer before it, in one graph part between two layers'
# mixtures of experts, so nine parts a step
PARTS: Final = 9
# why: the chunk steps the load runs on the first slot of the stage of all eight layers at K = 3 and the lane's prompt
# chunk of 16 (`variants.slot_keys`): a verify chunk of 4 positions from every start meets 8 sequences of keys on rung
# 16, 8 on rung 64 and 3 across positions 66 and 67, and a prompt chunk of 16 from each multiple of 16 meets one on
# each rung and the one across
CHUNK_KEYS: Final = {"verify-chunk": 19, "prefill-chunk": 3}
# why: every graph the load captures on the first slot of the stage of all eight layers
FIRST_SLOT: Final = len(STAGE_KEYS) + sum(CHUNK_KEYS.values())
MIMO_K: Final = 3
# why: the tiny MiMo's frame widths, 1 to 32, as six sessions inside its 256-position context, widths 1 to 21, 22 to 29
# and 30 to 32 rising, then the same falling, so each width starts at two positions: w(w - 1) / 2 rising and
# 231 - w(w + 1) / 2 falling for widths to 21, which meet only where w * w = 231, and likewise apart for the rest
MIMO_SESSIONS: Final = (
    tuple(range(1, 22)),
    tuple(range(22, 30)),
    tuple(range(30, PROMPT_CHUNK + 1)),
    tuple(range(21, 0, -1)),
    tuple(range(29, 21, -1)),
    tuple(range(PROMPT_CHUNK, 29, -1)),
)
MIMO_TOKENS: Final = tuple(
    torch.randint(
        0, MIMO_TINY.vocab_size, (MIMO_TINY.max_positions,), generator=torch.Generator().manual_seed(8)
    ).tolist()
)


# why: the values the walk from a step's closure stops at without recording, beside the backend and modules
LEAVES: Final = (str, bytes, int, float, bool, complex, type(None), torch.dtype, torch.device, torch.Generator)


def graph_inputs(fn: Callable[[], object]) -> dict[str, int]:
    """The address of every tensor `fn`'s closure reaches, by its path from the closure's free variables through
    closures, partial applications, bound methods, dataclasses, containers and objects' attributes. The backend the
    step calls, which holds no tensor a graph reads, and modules are left out."""
    found: dict[str, int] = {}
    _walk(fn, "fn", found, set())
    return found


def _walk(value: object, path: str, found: dict[str, int], seen: set[int]) -> None:
    if isinstance(value, torch.Tensor):
        found[path] = value.data_ptr()
        return
    if isinstance(value, (*LEAVES, CudaBackend, ModuleType, type)) or id(value) in seen:
        return
    seen.add(id(value))
    for name, child in _children(value):
        _walk(child, f"{path}.{name}", found, seen)


def _children(value: object) -> Iterator[tuple[str, object]]:
    """The values `value` holds, each with the name the path gives it."""
    if isinstance(value, functools.partial):
        yield "func", value.func
        yield from ((f"args[{index}]", argument) for index, argument in enumerate(value.args))
        yield from value.keywords.items()
    elif inspect.ismethod(value):
        yield from (("__self__", value.__self__), ("__func__", value.__func__))
    elif inspect.isfunction(value):
        cells = value.__closure__ or ()
        yield from zip(value.__code__.co_freevars, (cell.cell_contents for cell in cells), strict=True)
    elif dataclasses.is_dataclass(value):
        yield from ((field.name, getattr(value, field.name)) for field in dataclasses.fields(value))
    elif isinstance(value, (tuple, list)):
        yield from ((f"[{index}]", item) for index, item in enumerate(cast(Iterator[object], value)))
    elif isinstance(value, Mapping):
        yield from ((f"[{name!r}]", item) for name, item in cast(Mapping[object, object], value).items())
    elif hasattr(value, "__dict__"):
        yield from vars(value).items()


class _Watched(CudaBackend):
    """The CUDA backend, recording the address of every tensor a graph step's closure reaches when the step first
    runs, which captures it, and checking each against the tensor the closure reaches before every later run."""

    def __init__(self, *, graphs: bool, graph_bound: int) -> None:
        super().__init__(CUDA, graphs=graphs, graph_bound=graph_bound)
        self.captured: weakref.WeakKeyDictionary[GraphVariant, dict[str, int]] = weakref.WeakKeyDictionary()
        self.checked = 0

    @override
    def forward[**P, R](self, variant: Hashable, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        if isinstance(variant, GraphVariant):
            current = graph_inputs(cast(Callable[[], object], fn))
            captured = self.captured.setdefault(variant, current)
            moved = sorted(path for path, address in captured.items() if current.get(path) != address)
            assert moved == [], f"{variant.family} {variant.key} would replay over moved tensors {moved}"
            self.checked += 1
        return super().forward(variant, fn, *args, **kwargs)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ran:
    """A stage's logits [n, vocab] and taps [n, 3 * dim] at each position it ran, and its slot's state afterwards."""

    logits: torch.Tensor
    taps: torch.Tensor
    state: tuple[torch.Tensor, ...]


def every_layer(model_id: str) -> EpochManifest:
    """A ring of `model_id` whose one stage holds all eight layers; no address is ever dialled."""
    model = dataclasses.replace(DEEPSEEK_V4_TINY, model_id=model_id)
    return manifest([RingStage(node_id="node-0", address="127.0.0.1:9", layer_start=0, layer_end=8)], model=model)


def every_layer_graphs(model_id: str) -> int:
    """The graphs the plugin bounds the stage of all eight layers of `model_id` at."""
    return DeepSeekV4Plugin().graph_count(every_layer(model_id), 0)


def stage_of_every_layer(
    model_id: str, backend: CudaBackend, fp8_wo_a_models: frozenset[str] = frozenset()
) -> StageModelPort:
    """One stage holding all eight layers, loaded with its first slot, `wo_a` in fp8 for a model of `fp8_wo_a_models`
    that stores it so and in bf16 otherwise; no address is ever dialled."""
    return DeepSeekV4Plugin(fp8_wo_a_models=fp8_wo_a_models).load_stage(every_layer(model_id), 0, backend)


def ran(stage: StageModelPort, state: object, token_ids: tuple[int, ...]) -> Ran:
    """`token_ids` run from position 0 one at a time on `state`, and the slot's state tensors afterwards."""
    logits: list[torch.Tensor] = []
    taps: list[torch.Tensor] = []
    for position, token in enumerate(token_ids):
        output = stage.run(state, position, [token], None)
        assert output.logits is not None
        assert output.taps is not None
        logits.append(output.logits)
        taps.append(output.taps)
    assert isinstance(state, Slot)
    return Ran(
        logits=torch.cat(logits), taps=torch.cat(taps), state=tuple(tensor.clone() for _, tensor in state.state)
    )


def differences(first: Ran, second: Ran) -> list[str | None]:
    """Where two runs first differ, by raw bits: the logits, the taps, then each state tensor."""
    pairs = [(first.logits, second.logits), (first.taps, second.taps), *zip(first.state, second.state, strict=True)]
    return [first_difference(one, other) for one, other in pairs]


@pytest.fixture(scope="module", params=MODELS)
def model_id(request: pytest.FixtureRequest) -> str:
    """Each tiny configuration's model id, the plugin's and the reference's."""
    return request.param


@pytest.mark.assertion("GRAPH-1")
@pytest.mark.parametrize(("model", "fp8_wo_a_models"), REPLAYED)
def test_a_replay_equals_the_eager_twin_at_every_position_and_in_every_state_tensor(model, fp8_wo_a_models):
    """One stage of all eight layers over the whole 256-position context, one position a call, gives on its graphs the
    eager twin's logits and taps at every position and leaves every state tensor of its slot as the twin leaves it, bit
    for bit, while every tensor of the slot keeps its address from its capture through the load's six decode and 22
    chunk captures, the warm-up's whole position and the 256 positions' replays, at each tiny configuration and at the
    quantised one with `wo_a` in fp8. A rotary row, ring slot, read width or compress branch a capture froze would
    replay the capture's position and differ where the positions part; a store to a wrong slot that no later read
    reaches shows only in the state; a slot tensor that moved would leave the graphs reading memory the slot no longer
    owns; and a `wo_a` quantiser or einsum the capture left out, or one reading the scale storage the capture froze for
    another row, would leave each later position's latent as the capture wrote it."""
    graphed, twin = _Watched(graphs=True, graph_bound=every_layer_graphs(model)), _Watched(graphs=False, graph_bound=0)
    stage = stage_of_every_layer(model, graphed, fp8_wo_a_models)
    twin_stage = stage_of_every_layer(model, twin, fp8_wo_a_models)
    on_graphs = ran(stage, stage.new_state(DRAFT_LENGTH), FULL_CONTEXT)
    eager = ran(twin_stage, twin_stage.new_state(DRAFT_LENGTH), FULL_CONTEXT)
    assert differences(on_graphs, eager) == [None] * (2 + len(eager.state))
    # why: the load's capture of each key of the first slot and its whole position, then one replay a position
    steps = FIRST_SLOT + 1 + len(FULL_CONTEXT)
    assert (graphed.checked, len(graphed.report().graphs)) == (steps, FIRST_SLOT)


def mimo_ring(cuts: tuple[tuple[int, int], ...], *, graphs: bool) -> tuple[list[StageModelPort], list[_Watched]]:
    """The tiny MiMo's stages over `cuts`, each loaded at K = 3 as a node loads it on a watched backend of its own, as
    each stage process has one, with graphs or without; no address is ever dialled."""
    stages = [
        RingStage(node_id=f"node-{index}", address=f"127.0.0.1:{9 + index}", layer_start=start, layer_end=end)
        for index, (start, end) in enumerate(cuts)
    ]
    ring = manifest(
        stages,
        model=RingModel(
            model_id=MIMO_V2_TINY_ID,
            layers=MIMO_TINY.num_hidden_layers,
            partition=tuple((stage.node_id, stage.layer_start, stage.layer_end) for stage in stages),
        ),
        execution=profile(draft_length=MIMO_K, prefill_chunk_positions=PROMPT_CHUNK),
    )
    backends = [
        _Watched(graphs=graphs, graph_bound=MiMoV2Plugin().graph_count(ring, index)) for index in range(len(cuts))
    ]
    loaded: list[CudaBackend] = list(backends)
    return [MiMoV2Plugin().load_stage(ring, index, backend) for index, backend in enumerate(loaded)], backends


def mimo_session(stages: list[StageModelPort], widths: tuple[int, ...]) -> list[torch.Tensor]:
    """One session's logits and the tail's summed taps over frames of `widths`, run in order from position 0 through
    the stages in ring order, each on the slot it gives the session and each after the head fed the frame of the stage
    before, then each cache tensor of every stage's slot at the session's end; the slots are handed back after."""
    states = [stage.new_state(MIMO_K) for stage in stages]
    logits, taps, start = [], [], 0
    for width in widths:
        tokens, hidden, summed = MIMO_TOKENS[start : start + width], None, None
        for stage, state in zip(stages[:-1], states[:-1], strict=True):
            sent = stage.run(state, start, tokens, hidden, taps=summed)
            hidden, summed = sent.hidden, sent.taps
        output = stages[-1].run(states[-1], start, tokens, hidden, taps=summed)
        assert output.logits is not None
        assert output.taps is not None
        logits.append(output.logits)
        taps.append(output.taps)
        start += width
    slots = [cast(MiMoSlot, state) for state in states]
    caches = [tensor.clone() for slot in slots for _, tensor in slot.state]
    for stage, state in zip(stages, states, strict=True):
        stage.release_state(state)
    return [torch.cat(logits), torch.cat(taps), *caches]


# why: the tiny MiMo's eight layers as one stage, and cut into a head of layers 0 to 3 and a tail of 4 to 7
MIMO_CUTS: Final = (((0, MIMO_TINY.num_hidden_layers),), ((0, 4), (4, MIMO_TINY.num_hidden_layers)))
MIMO_WIDTHS: Final = tuple(range(1, PROMPT_CHUNK + 1))


@pytest.mark.assertion("GRAPH-1")
@pytest.mark.parametrize("cuts", MIMO_CUTS, ids=["one-stage", "head-and-tail"])
@pytest.mark.parametrize("slot", [0, 1], ids=["warmed-slot", "second-slot"])
def test_a_mimo_replay_equals_the_eager_twin_from_two_positions_at_every_width(cuts, slot):
    """The tiny MiMo's eight layers as one stage, or cut into a head and a tail that takes the head's frame, each
    stage capturing its 32 widths on slot 0 as it loads, run six sessions one after another, every width from two
    starting positions, on slot 0 or, while an idle session holds slot 0, on slot 1, which captures each width at its
    first frame in mid-session. They give on their graphs the eager twins' logits and summed taps at every frame and
    leave every cache as the twins leave it at each session's end, bit for bit, while every tensor a step reaches
    keeps its address from its capture on, through the 64 frames, and each stage's backend holds slot 0's 32 graphs,
    and slot 1's when the sessions ran there, and no others. A position, key range or split count a capture froze
    would replay the capture's and differ where a width's two starts part; a key or value stored in a wrong cache row
    that no later read reaches shows only in the caches; a step of a stage after the head that reads its rows or the
    running sum of the taps from elsewhere than the buffers the frame's two rows enter, or writes into them so a
    mid-session capture's warm-up runs compound, differs on the tail; and a stage that gave each session a new slot
    would capture its widths again."""
    stages, graphed = mimo_ring(cuts, graphs=True)
    twins, _ = mimo_ring(cuts, graphs=False)
    # why: on the second slot, an idle session holds slot 0 of each stage and twin, so the six sessions take slot 1
    _idle = [stage.new_state(MIMO_K) for stage in [*stages, *twins] for _ in range(slot)]
    on_graphs = [mimo_session(stages, widths) for widths in MIMO_SESSIONS]
    eager = [mimo_session(twins, widths) for widths in MIMO_SESSIONS]
    differing = [
        first_difference(one, other)
        for session, twin_session in zip(on_graphs, eager, strict=True)
        for one, other in zip(session, twin_session, strict=True)
    ]
    assert differing == [None] * sum(len(session) for session in eager)
    # why: the 32 widths' captures at load, then one call a frame, a capture at slot 1's first frame of a width
    frames = PROMPT_CHUNK + sum(len(widths) for widths in MIMO_SESSIONS)
    keys = [(index, width) for index in range(slot + 1) for width in MIMO_WIDTHS]
    held = [(backend.checked, sorted(graph.key for graph in backend.report().graphs)) for backend in graphed]
    assert held == [(frames, keys)] * len(cuts)


@pytest.mark.assertion("GRAPH-2")
def test_a_capture_past_the_bound_at_load_refuses_the_stage():
    """With a bound of 5 live graphs, loading the stage of all eight layers, which needs 28, raises GraphBoundError
    at its sixth capture, naming the bound, the count it would reach and the sixth key, (0, 64, True, 32, True), the
    first compressing step of both ratios on rung 64, at position 71. A backend that served that step eagerly past the
    bound would put eager costs into a graphed measurement."""
    backend = CudaBackend(CUDA, graphs=True, graph_bound=len(STAGE_KEYS) - 1)
    expected = r"capturing decode \(0, 64, True, 32, True\) would make 6 live graphs, past the bound of 5"
    with pytest.raises(GraphBoundError, match=expected):
        stage_of_every_layer("deepseek-v4-tiny", backend)


@pytest.mark.assertion("GRAPH-2")
def test_a_capture_past_the_bound_mid_serve_refuses_the_second_slot_and_the_first_still_serves():
    """With a bound of 28, the loaded stage holds one session's slot, every step it can meet captured, and a second
    session's slot raises GraphBoundError at its first capture, (1, 16, False, 32, False), instead of serving eagerly;
    the first slot's next eight positions still equal the eager twin's, bit for bit. A second slot's chunk steps,
    captured while a stage serves, meet the bound the same way."""
    backend = CudaBackend(CUDA, graphs=True, graph_bound=FIRST_SLOT)
    stage = stage_of_every_layer("deepseek-v4-tiny", backend)
    twin = stage_of_every_layer("deepseek-v4-tiny", CudaBackend(CUDA, graphs=False, graph_bound=0))
    first = stage.new_state(DRAFT_LENGTH)
    expected = r"capturing decode \(1, 16, False, 32, False\) would make 29 live graphs, past the bound of 28"
    with pytest.raises(GraphBoundError, match=expected):
        stage.new_state(DRAFT_LENGTH)
    on_graphs = ran(stage, first, FULL_CONTEXT[:8])
    eager = ran(twin, twin.new_state(DRAFT_LENGTH), FULL_CONTEXT[:8])
    assert first_difference(on_graphs.logits, eager.logits) is None


@pytest.mark.assertion("GRAPH-2")
def test_the_report_names_every_live_graph_and_none_once_its_stage_is_gone():
    """With a bound of 28, the loaded stage's backend reports graphs asked for and exactly the steps of slot 0, its six
    decode steps by key and its 19 verify chunks of 4 positions and 3 prompt chunks of 16 by width, each of nine graph
    parts, with the mixture of experts among the eager families, while its twin
    reports none asked for and none held; once the stage's last reference is dropped, with no garbage collection, the
    report names none, and a second stage loads and serves under the same bound. A report that counted instead of
    naming, named graphs the backend no longer holds, a bound that counted every capture ever made, or a stage model
    kept alive by a reference cycle until the collector runs, as a test module's backend sees one stage after another,
    would fail."""
    backend, twin = (
        CudaBackend(CUDA, graphs=True, graph_bound=FIRST_SLOT),
        CudaBackend(CUDA, graphs=False, graph_bound=0),
    )
    stage = stage_of_every_layer("deepseek-v4-tiny", backend)
    stage_of_every_layer("deepseek-v4-tiny", twin)
    loaded = backend.report()
    del stage
    dropped = backend.report()
    second = stage_of_every_layer("deepseek-v4-tiny", backend)
    served = second.run(second.new_state(DRAFT_LENGTH), 0, [FIRST[0]], None).logits
    decode = sorted((graph.key, graph.parts) for graph in loaded.graphs if graph.family == "decode")
    chunks = Counter((graph.family, graph.key[1], graph.parts) for graph in loaded.graphs if graph.family != "decode")
    assert decode == sorted((key, PARTS) for key in STAGE_KEYS)
    assert chunks == {("verify-chunk", DRAFT_LENGTH + 1, PARTS): 19, ("prefill-chunk", LANE_PREFILL_CHUNK, PARTS): 3}
    assert (loaded.graphs_requested, "moe" in loaded.eager) == (True, True)
    assert (twin.report().graphs_requested, twin.report().graphs, dropped.graphs) == (False, (), ())
    assert (served is not None, len(backend.report().graphs)) == (True, FIRST_SLOT)


def serve_in_turn(
    stage: StageModelPort, pool: StatePool, prompts: dict[SessionRef, tuple[int, ...]]
) -> list[torch.Tensor]:
    """Each session's tail logits over its prompt, position p of each session run alone, the sessions in turn, each
    row's state taken from the pool as the stage's `execute` takes it."""
    rows: dict[SessionRef, list[torch.Tensor]] = {session: [] for session in prompts}
    for position in range(len(FIRST)):
        for session, prompt in prompts.items():
            state = pool.acquire(session, position, 1, prefill=False)
            logits = stage.run(state, position, [prompt[position]], None).logits
            assert logits is not None
            rows[session].append(logits)
    return [torch.cat(rows[session]) for session in prompts]


@pytest.mark.assertion("SLOT-1")
def test_on_graphs_sessions_one_after_another_then_two_at_once_get_the_rows_each_has_alone(model_id):
    """On graphs, a second session given the slot the first released gets, bit for bit, the rows the eager twin gives
    its prompt alone on a new slot, and two sessions held at once on slots 0 and 1, their positions interleaved, each
    get theirs, while every slot tensor keeps its address from its capture through every replay. Both sides run the
    same kernels one row a call, so graphs bound to slot 0's state that slot 1 replayed, or a slot reset that moved a
    tensor or left the last session's state behind, would serve the other session's or freed memory's rows."""
    twin = stage_of_every_layer(model_id, _Watched(graphs=False, graph_bound=0))
    expected = tuple(ran(twin, twin.new_state(DRAFT_LENGTH), prompt).logits for prompt in (FIRST, SECOND))
    backend = _Watched(graphs=True, graph_bound=every_layer_graphs(model_id))
    stage = stage_of_every_layer(model_id, backend)
    pool = StatePool(stage, DRAFT_LENGTH, MAX_SESSIONS.value, recurrent=False)
    (first,) = serve_in_turn(stage, pool, {FIRST_SESSION: FIRST})
    pool.release(FIRST_SESSION)
    (second,) = serve_in_turn(stage, pool, {SECOND_SESSION: SECOND})
    pool.release(SECOND_SESSION)
    together = serve_in_turn(stage, pool, {FIRST_SESSION: FIRST, SECOND_SESSION: SECOND})
    in_turn = [first_difference(rows, wanted) for rows, wanted in zip((first, second), expected, strict=True)]
    at_once = [first_difference(rows, wanted) for rows, wanted in zip(together, expected, strict=True)]
    assert (in_turn, at_once) == ([None, None], [None, None])
    # why: every step of the first slot from the load, and the second slot's decode steps, which it warms when made
    assert len(backend.report().graphs) == FIRST_SLOT + len(STAGE_KEYS)


def quantised_drafter(backend: CudaBackend) -> DrafterPort:
    """The quantised tiny's drafter, loaded and warmed as a tail of all eight layers loads it."""
    return DeepSeekV4Plugin().load_drafter(every_layer(QUANTISED), backend)


def block_logits(
    drafter: DrafterPort, state: object, token_ids: tuple[int, ...], taps: torch.Tensor, start: int, anchor: int
) -> torch.Tensor:
    """Commit the taps [start, anchor) of `token_ids` and draft the block anchored at `anchor`, each draft the argmax,
    returning the Markov-biased logits [block, vocab] each slot handed `propose`."""
    drafter.commit(state, start, taps[start:anchor], token_ids[start:anchor])
    seen: list[torch.Tensor] = []

    def propose(slot: int, logits: torch.Tensor) -> torch.Tensor:
        del slot
        seen.append(logits.clone())
        return logits.argmax()

    drafter.draft(state, anchor, token_ids[anchor], TINY.dspark_block_size, propose)
    return torch.stack(seen)


def drafted_in_turn_then_at_once(
    drafter: DrafterPort, backend: CudaBackend, taps: Mapping[tuple[int, ...], torch.Tensor]
) -> tuple[list[torch.Tensor], list[tuple[str, int | bool | str]], dict[tuple[int, ...], list[torch.Tensor]]]:
    """Each prompt's first block from a session that releases its slot after it, the sessions in turn; the live
    graphs then, by family and slot; and each prompt's block at every anchor of DRAFT_ANCHORS from two sessions held
    at once, their commits and drafts interleaved."""
    in_turn = []
    for token_ids, prompt_taps in taps.items():
        state = drafter.new_state()
        in_turn.append(block_logits(drafter, state, token_ids, prompt_taps, 0, DRAFT_ANCHORS[0]))
        drafter.release_state(state)
    graphs = sorted((graph.family, graph.key[0]) for graph in backend.report().graphs)
    states = {token_ids: drafter.new_state() for token_ids in taps}
    at_once: dict[tuple[int, ...], list[torch.Tensor]] = {token_ids: [] for token_ids in taps}
    for start, anchor in zip((0, *DRAFT_ANCHORS[:-1]), DRAFT_ANCHORS, strict=True):
        for token_ids, state in states.items():
            at_once[token_ids].append(block_logits(drafter, state, token_ids, taps[token_ids], start, anchor))
    return in_turn, graphs, at_once


@pytest.mark.assertion("SLOT-1")
def test_on_graphs_the_drafters_sessions_in_turn_then_at_once_get_forward_specs_blocks():
    """On the quantised tiny's drafter in graphs, a session given the slot the one before it released, and then two
    sessions held at once on slots 0 and 1 with their commits and drafts interleaved, each draft logits within MARGIN-1
    of DeepSeek's `forward_spec` run in float64 on the CPU from the same taps, each row's largest error at most 4 times
    that of `forward_spec` in bf16 on the same GPU, both floored at 4 ulps of fp32, and within KERNEL-1's gate of the
    bf16 run, in a filling window and past its wrap; the backend holds the commit and draft steps of slot 0 after the
    sessions in turn, and of slots 0 and 1 after two at once; and every tensor a step reads keeps its address from its
    capture on. A released slot never reused captures two graphs a session until the bound stops the tail, a reset that
    left the last session's count behind refuses the next session's commit, and a step bound to slot 0's tensors that
    slot 1 replayed drafts the other session's block."""
    config = CONFIGS[QUANTISED]
    reference = ReferenceV4(config, SeededWeights(config), device=CUDA)
    oracle = ReferenceV4(config, SeededWeights(config), dtype=torch.float64)
    # why: the drafter's commit and draft steps of each of MAX_SESSIONS slots, so a slot never reused stops the tail
    backend = _Watched(graphs=True, graph_bound=MAX_SESSIONS.value * len(STEP_FAMILIES))
    drafter = quantised_drafter(backend)
    taps = {token_ids: reference.taps(token_ids) for token_ids in (FIRST, SECOND)}
    truth = {token_ids: oracle.drafts_from(token_ids, prompt_taps.cpu()) for token_ids, prompt_taps in taps.items()}
    in_turn, graphs, at_once = drafted_in_turn_then_at_once(drafter, backend, taps)
    turn_differences = [
        outside_margins(
            logits.cpu(),
            reference.forward_spec(token_ids, DRAFT_ANCHORS[0]).cpu(),
            truth[token_ids][DRAFT_ANCHORS[0]],
        )
        for logits, token_ids in zip(in_turn, taps, strict=True)
    ]
    once_differences = {
        token_ids: [
            outside_margins(logits.cpu(), reference.forward_spec(token_ids, anchor).cpu(), truth[token_ids][anchor])
            for logits, anchor in zip(blocks, DRAFT_ANCHORS, strict=True)
        ]
        for token_ids, blocks in at_once.items()
    }
    assert turn_differences == [None, None]
    assert once_differences == {token_ids: [None] * len(DRAFT_ANCHORS) for token_ids in taps}
    assert graphs == [("dspark-commit-step", 0), ("dspark-draft-step", 0)]
    assert sorted((graph.family, graph.key[0]) for graph in backend.report().graphs) == [
        ("dspark-commit-step", 0),
        ("dspark-commit-step", 1),
        ("dspark-draft-step", 0),
        ("dspark-draft-step", 1),
    ]


@pytest.mark.assertion("GRAPH-2")
def test_a_cuda_tail_built_by_the_composition_root_reports_its_graphs_its_eager_families_and_its_streams(tmp_path):
    """A one-stage ring's node built by the composition root on the GPU, the tail holding every layer, emits one
    engine.graph.bound for each of the 28 steps its first slot meets, the six decode steps by key, one
    engine.family.warmed for each of their families with its count, one engine.eager.bound for each family that ran
    as it loaded, the drafter's commit and draft among them, since the drafter warms at its load, and one
    engine.stream.bound for each stream at the end of the device's range it asked for. A report emitted before the
    drafter loaded would leave the drafter's families out of every measurement's record."""
    address = f"memory-{uuid.uuid4().hex}:1"
    ring = manifest([RingStage(node_id="node-0", address=address, layer_start=0, layer_end=8)])
    transport = Transport("memory", dial_address(ring.stages[0].address), decode_window=2, prefill_window=2)
    CompositionRoot(ring, "node-0", transport, SystemClock(), tmp_path, device=CUDA).build()
    events = [json.loads(line) for line in (tmp_path / EVENTS_FILE).read_text(encoding="utf-8").splitlines()]
    graphs = sorted((event["family"], event["key"]) for event in events if event["event_name"] == "engine.graph.bound")
    warmed = sorted(
        (event["family"], event["graphs"]) for event in events if event["event_name"] == "engine.family.warmed"
    )
    eager = sorted(event["family"] for event in events if event["event_name"] == "engine.eager.bound")
    streams = sorted(
        (event["operation"], event["requested_priority"], event["priority"])
        for event in events
        if event["event_name"] == "engine.stream.bound"
    )
    least, greatest = torch.cuda.default_stream(CUDA).priority_range()
    assert [key for family, key in graphs if family == "decode"] == sorted(
        ",".join(str(value).lower() for value in key) for key in STAGE_KEYS
    )
    assert warmed == sorted([("decode", len(STAGE_KEYS)), *CHUNK_KEYS.items()])
    assert eager == ["dspark-commit", "dspark-draft", "moe", "per-position"]
    assert streams == [("decode", greatest, greatest), ("prefill", least, least)]


@pytest.mark.assertion("GRAPH-5")
def test_a_capture_that_fails_inside_ends_its_part_and_leaves_the_backend_serving():
    """A step that synchronises the device inside its capture fails that capture, and ending its graph part fails
    too. Afterwards the garbage collector is enabled again, an eager call runs as one and returns its value, no graph
    of the failed step lives, and a later step captures and replays over new values. A cleanup that stopped at the
    failed end would leave the collector off for the process and take the next eager call for a call inside the
    failed capture, which refuses a returned value."""
    # why: the failing step's capture and the working step's
    backend = CudaBackend(CUDA, graphs=True, graph_bound=2)
    source = torch.arange(8, dtype=torch.float32, device=CUDA)
    doubled = torch.zeros_like(source)

    def synchronises() -> None:
        doubled.copy_(source * 2)
        torch.cuda.synchronize(CUDA)

    def doubles() -> None:
        doubled.copy_(source * 2)

    failing, working = GraphVariant(family="failing", key=(0,)), GraphVariant(family="working", key=(0,))
    with pytest.raises(RuntimeError, match="captur"):
        backend.forward(failing, synchronises)
    collecting, filling = gc.isenabled(), DETERMINISTIC.fill_uninitialized_memory
    returned = backend.forward("after-the-failure", lambda: 7)
    backend.forward(working, doubles)
    source.add_(1)
    backend.forward(working, doubles)
    graphs = [graph.family for graph in backend.report().graphs]
    assert (collecting, filling, returned, graphs) == (True, True, 7, ["working"])
    assert doubled.tolist() == [2.0 * value for value in range(1, 9)]


@pytest.fixture
def collector_off() -> Iterator[None]:
    """The cycle collector paused for one test, so only a capture's own collection frees a reference cycle."""
    gc.disable()
    yield
    gc.enable()


@pytest.mark.assertion("GRAPH-5")
@pytest.mark.usefixtures("collector_off")
def test_a_capture_whose_collection_frees_the_last_live_graph_captures_and_replays():
    """A step whose variant only a reference cycle holds is captured and dropped, so the next capture's collection
    frees its graph, the backend's last. That capture still captures and replays over new values, and the report names
    only it. A capture that chose its pool before collecting would capture into the pool torch dropped with that graph
    and fail torch's assertion on the pool's use count, as a stage loaded after a dropped one did."""
    # why: the dropped step's graph, live until the working step's capture collects it, and the working step's
    backend = CudaBackend(CUDA, graphs=True, graph_bound=2)
    source = torch.arange(8, dtype=torch.float32, device=CUDA)
    doubled = torch.zeros_like(source)

    def doubles() -> None:
        doubled.copy_(source * 2)

    cycle: list[object] = [GraphVariant(family="dropped", key=(0,))]
    cycle.append(cycle)
    backend.forward(cycle[0], doubles)
    del cycle
    working = GraphVariant(family="working", key=(0,))
    backend.forward(working, doubles)
    source.add_(1)
    backend.forward(working, doubles)
    assert [graph.family for graph in backend.report().graphs] == ["working"]
    assert doubled.tolist() == [2.0 * value for value in range(1, 9)]


@pytest.mark.assertion("GRAPH-7")
def test_a_replay_runs_no_fill_of_a_tensor_its_step_makes_and_the_eager_calls_keep_the_fills():
    """A step makes a tensor, writes it, calls an eager family between two graph parts and doubles the tensor into
    an output. Its replay, profiled, runs the step's own kernels and no fill, while every run of the eager call, the
    three warm-ups', the capture's and both replays', sees the process's fill on, and the setting is on afterwards. A
    capture that kept the fill on would replay one fill kernel for `torch.empty_like`."""
    assert DETERMINISTIC.fill_uninitialized_memory
    # why: the one step the test captures
    backend = CudaBackend(CUDA, graphs=True, graph_bound=1)
    source = torch.arange(8, dtype=torch.float32, device=CUDA)
    doubled = torch.zeros_like(source)
    seen: list[bool] = []

    def between() -> None:
        seen.append(DETERMINISTIC.fill_uninitialized_memory)

    def step() -> None:
        made = torch.empty_like(source)
        made.copy_(source)
        backend.forward("between-parts", between)
        doubled.copy_(made * 2)

    variant = GraphVariant(family="makes-a-tensor", key=(0,))
    backend.forward(variant, step)
    source.add_(1)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiled:
        backend.forward(variant, step)
        torch.cuda.synchronize(CUDA)
    # why: torch names a CUDA kernel by its functor and a host op `aten::...`, so the names alone tell them apart
    kernels = [event.name for event in profiled.events() or ()]
    assert any("MulFunctor" in name for name in kernels), kernels
    assert [name for name in kernels if "FillFunctor" in name] == []
    assert doubled.tolist() == [2.0 * value for value in range(1, 9)]
    assert (seen, DETERMINISTIC.fill_uninitialized_memory) == ([True] * 6, True)
