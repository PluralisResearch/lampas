"""The mixture of experts' levers on one CUDA device (LEVER-1). The grouped dispatch on the fused kernel, as V4 Flash
and V4 Pro serve it, holds the reference loop's streams within KERNEL-1's gate, row by row, on the graphs and eagerly,
on the tiny quantised model. The fused kernel's own error against fp64 at the served models' shapes is
`test_fused_experts.py`'s (ROUTED-2); `tests/ring/test_moe_levers.py` holds the loop to DeepSeek's reference on the
CPU. The grouped dispatch inside a graph replays no device-side assert (LEVER-3), and on the MegaMoE lever sends a
prompt chunk of 32 rows to MegaMoE and a verify frame to the fused kernel (LEVER-4)."""

from typing import Final

import pytest
import torch

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import megamoe
from pluralis.engine.kernels.fused_experts import SharedWorkspace
from pluralis.engine.plugins.deepseek_v4.config import (
    CONFIGS,
    TINY,
    keeps_attention_state_in_fp8,
    runs_fp8_gemms_on_deep_gemm,
)
from pluralis.engine.plugins.deepseek_v4.model import StageModel
from pluralis.engine.plugins.deepseek_v4.moe import (
    ExpertWorkspaces,
    MoE,
    MoeDispatch,
    MoeLevers,
    fastest_levers,
    megamoe_knobs,
    megamoe_shape,
)
from pluralis.engine.plugins.deepseek_v4.plugin import stage_graphs
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.ports import GraphVariant
from pluralis.testing.reference import rows_outside_gate
from pluralis.testing.verify_frames import verify_frames

CUDA: Final = torch.device("cuda", 0)
QUANTISED: Final = "deepseek-v4-tiny-quantised"
TOKENS: Final = tuple(torch.randint(0, TINY.vocab_size, (60,), generator=torch.Generator().manual_seed(4)).tolist())
# why: the first seven layers hold the hash layers, both compressors and no output head, so their rows are streams
BEFORE_THE_TAIL: Final = 7
# why: the tiny model's first layer past its hash layers, whose gate scores its experts
LEARNED_LAYER: Final = TINY.n_hash_layers
# units: rows. why: a V4 verify frame at K = 5
VERIFY_ROWS: Final = 6
DRAFT_LENGTH: Final = 5
# units: rows. why: a prompt chunk at the narrowest width MegaMoE serves
PROMPT_CHUNK: Final = 32


def stage(levers: MoeLevers, *, graphs: bool) -> tuple[StageModel, CudaBackend]:
    """Layers 0 to 6 of the tiny quantised model on `levers`, verify frames as chunks, on a backend of its own, and
    that backend."""
    config = CONFIGS[QUANTISED]
    bound = stage_graphs(config, range(BEFORE_THE_TAIL), draft_length=DRAFT_LENGTH, prompt_chunk=1, coordinator=False)
    backend = CudaBackend(CUDA, graphs=graphs, graph_bound=bound)
    model = StageModel(
        config,
        0,
        BEFORE_THE_TAIL,
        SeededWeights(config, device=CUDA),
        backend,
        levers=levers,
        fp8_attention=keeps_attention_state_in_fp8(QUANTISED),
        prompt_chunk=1,
        deep_gemm=runs_fp8_gemms_on_deep_gemm(QUANTISED),
    )
    return model, backend


def streams(model: StageModel, tokens: tuple[int, ...]) -> dict[int, torch.Tensor]:
    """The stage's streams for every verify frame of a session with rewinds at K = 5 over `tokens`, by the frame's
    first position."""
    state = model.new_state(DRAFT_LENGTH)
    found = {}
    for start, frame in verify_frames(tokens, DRAFT_LENGTH, TINY.vocab_size):
        rows = model.run(state, start, frame, None).hidden
        assert rows is not None
        found[start] = rows
    return found


@pytest.mark.assertion("LEVER-1")
@pytest.mark.parametrize("graphs", [True, False], ids=["graphs", "eager"])
def test_the_served_grouped_dispatch_keeps_the_loops_streams_within_the_kernel_gate(graphs):
    """Every frame of a session with rewinds at K = 5, a stage on the levers a GPU stage serves (the grouped dispatch
    on the fused kernel inside the step's graph) against one on the loop: the streams after the hash and score-routed
    layers, each row within KERNEL-1's gate of the loop's, since the kernel sums each GEMM's K in another order than
    DeepSeek's. A slot
    weighted by another row's routing weight, a bank read for another layer or expert, the shared expert's add lost, a
    layer's routed sum overwritten in the shared workspace before its read, or a replay that froze the capture's
    routing moves a frame far past the gate."""
    served = fastest_levers(CONFIGS[QUANTISED], CUDA)
    lever = streams(stage(served, graphs=graphs)[0], TOKENS)
    loop = streams(stage(MoeLevers(), graphs=graphs)[0], TOKENS)
    outside = {start: rows_outside_gate(rows, loop[start]) for start, rows in lever.items()}
    assert outside == dict.fromkeys(outside)


@pytest.mark.assertion("LEVER-2")
def test_the_in_graph_lever_captures_the_mixture_of_experts_and_names_it_in_the_report():
    """With the in-graph lever on the graphs, every decode step and verify chunk a session meets is one graph part
    whose key ends with the mixture of experts' family, and no mixture of experts runs as an eager family. A step that
    still ran it between graph parts, under a lever that reads as on, or a report that dropped the kernel its graphs
    hold, fails."""
    levers = MoeLevers(dispatch=MoeDispatch.GROUPED, in_graph=True)
    model, backend = stage(levers, graphs=True)
    streams(model, TOKENS[:20])
    report = backend.report()
    held = {(graph.family, graph.parts, graph.key[-1]) for graph in report.graphs}
    eager_moe = [family for family in report.eager if family.startswith("moe")]
    assert (held, eager_moe) == ({("decode", 1, levers.family), ("verify-chunk", 1, levers.family)}, [])


@pytest.mark.assertion("LEVER-3")
def test_a_grouped_mixture_of_experts_replays_no_device_side_assert_from_its_graph(lane_summary):
    """A learned layer's mixture of experts on the grouped dispatch, the fused kernel inside the step's graph as V4
    Flash and V4 Pro serve it, over a verify frame's six rows: its graph, captured under the backend's deterministic
    algorithms, launches no `_assert_async_cuda_kernel` when it replays, by the profiler's record, and its output for
    rows written after the capture is the eager call's bit for bit. An indexed write in the dispatch runs as a sorted
    `index_put_` that checks each index tensor's range with device-side asserts, which a replay launches every round; a
    graph that froze the capture's rows or routing gives their output instead."""
    config = CONFIGS[QUANTISED]
    levers = MoeLevers(dispatch=MoeDispatch.GROUPED, in_graph=True)
    # why: the one step the test captures
    backend = CudaBackend(CUDA, graphs=True, graph_bound=1)
    moe = MoE(
        config,
        SeededWeights(config, device=CUDA),
        f"layers.{LEARNED_LAYER}.ffn.",
        LEARNED_LAYER,
        levers,
        deep_gemm=False,
        workspace=ExpertWorkspaces(fused=SharedWorkspace(), wide=None),
    )
    generator = torch.Generator(device=CUDA).manual_seed(0)
    x = torch.randn(1, VERIFY_ROWS, config.dim, generator=generator, device=CUDA).bfloat16()
    tokens = torch.arange(VERIFY_ROWS, device=CUDA).view(1, -1)
    replayed = torch.empty_like(x)

    def step() -> None:
        replayed.copy_(moe.forward(x, tokens))

    variant = GraphVariant(family=levers.family, key=(VERIFY_ROWS,))
    backend.forward(variant, step)
    x.copy_(torch.randn(1, VERIFY_ROWS, config.dim, generator=generator, device=CUDA).bfloat16())
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiled:
        backend.forward(variant, step)
        torch.cuda.synchronize(CUDA)
    launched = [event.name for event in profiled.events() or () if event.device_type == torch.profiler.DeviceType.CUDA]
    eager = backend.forward("moe-eager", moe.forward, x, tokens)
    lane_summary.append(
        f"LEVER-3: a grouped mixture of experts' replay at {VERIFY_ROWS} rows: {len(launched)} kernels"
    )
    assert launched, "the profile holds no kernel of the replay"
    assert [name for name in launched if "_assert_async" in name] == []
    assert torch.equal(replayed, eager)


@pytest.mark.assertion("LEVER-4")
def test_the_megamoe_lever_runs_a_prompt_chunk_on_megamoe_and_a_verify_frame_on_the_fused_kernel():
    """A learned layer of the tiny quantised model's mixture of experts on the fastest levers, in a stage whose prompt
    chunk is 32 rows: a verify frame of 6 rows runs the fused kernel and leaves MegaMoE's output as it was, a prompt
    chunk of 32 rows runs MegaMoE and writes every row of its output, and the chunk's step, captured by the backend
    after its warm-up, replays the eager call's bits for rows written after the capture. A dispatch that sent either
    width to the other kernel, or a capture that froze MegaMoE's staged rows, fails. The dispatch reads a frame's width
    alone, so the tiny model's experts, which the seeded weights draw in under a second, serve where V4 Flash's 256
    take minutes on the CPU; ROUTED-6 and ROUTED-7 hold MegaMoE to Flash's and Pro's shapes."""
    config, layer = CONFIGS[QUANTISED], LEARNED_LAYER
    levers = fastest_levers(config, CUDA)
    # why: the one step the test captures
    backend = CudaBackend(CUDA, graphs=True, graph_bound=1)
    wide = megamoe.SharedWorkspace(PROMPT_CHUNK)
    moe = MoE(
        config,
        SeededWeights(config, device=CUDA),
        f"layers.{layer}.ffn.",
        layer,
        levers,
        deep_gemm=False,
        workspace=ExpertWorkspaces(fused=SharedWorkspace(), wide=wide),
    )
    out = wide.take(megamoe_shape(config), megamoe_knobs(config, PROMPT_CHUNK), CUDA).out
    generator = torch.Generator(device=CUDA).manual_seed(0)

    def frame(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(1, rows, config.dim, generator=generator, device=CUDA).bfloat16()
        return x, torch.arange(rows, device=CUDA).view(1, -1)

    out.fill_(float("nan"))
    backend.forward("moe-eager", moe.forward, *frame(VERIFY_ROWS))
    torch.cuda.synchronize(CUDA)
    after_verify = bool(out.isnan().all())
    x, tokens = frame(PROMPT_CHUNK)
    backend.forward("moe-eager", moe.forward, x, tokens)
    torch.cuda.synchronize(CUDA)
    after_chunk = bool(out.isfinite().all())
    replayed = torch.empty_like(x)

    def step() -> None:
        replayed.copy_(moe.forward(x, tokens))

    variant = GraphVariant(family=levers.family, key=(PROMPT_CHUNK,))
    backend.forward(variant, step)
    x.copy_(frame(PROMPT_CHUNK)[0])
    backend.forward(variant, step)
    eager = backend.forward("moe-eager", moe.forward, x, tokens)
    assert (after_verify, after_chunk) == (True, True)
    assert torch.equal(replayed, eager)
