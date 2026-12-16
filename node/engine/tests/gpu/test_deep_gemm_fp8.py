"""V4's dense fp8 projections on DeepGEMM's GEMM (`kernels.deep_gemm_fp8`) for a model `config.DEEP_GEMM_FP8_GEMM`
names, in the gpu lane: which GEMM a projection launches, which a stage names and for which models (KERNEL-1), its
bits on a captured graph under changed later rows, with no programmatic dependent launch into DeepGEMM's kernels
(DRAFTS-1), and its build at every row count a frame takes when a stage binds its kernels (V4WARM-1).

Each projection loads as a stage loads it, on seeded weights, with DeepGEMM's scales where the load asks for them.
The GEMM's agreement with its CPU reference at every shape DeepGEMM serves is the KERNEL-1 case in
`pluralis.testing.kernel_cases`, and each row's error against fp64 is MARGIN-1's case in `test_frame_margins.py`.
"""

import importlib
import json
import subprocess
import sys
from collections.abc import Callable
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import deep_gemm_fp8
from pluralis.engine.plugins.deepseek_v4.config import (
    FLASH_0731,
    FLASH_0731_ID,
    PRO_0813,
    PRO_0813_ID,
    TINY_QUANTISED,
    V4Config,
)
from pluralis.engine.plugins.deepseek_v4.linear import Joined, Linear, load_joined, load_linear
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.testing.drawn_weights import DrawnOnce
from pluralis.testing.kernel_cases import deep_gemm_projections
from pluralis.testing.reference import first_difference
from pluralis.testing.stage_process import stage_process_environment

CUDA: Final = torch.device("cuda", 0)
# why: the parts of the CUDA function names the profiler records for DeepGEMM's fp8 GEMM on sm_120, at every row count
# (its split-K reduce, at a few rows, is a second kernel), and for DeepSeek's tilelang GEMM (`fp8_gemm_kernel__kernel`)
DEEP_GEMM_FUNCTION: Final = "deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl<"
FP8_GEMM_FUNCTION: Final = "fp8_gemm_kernel"
# why: the mangled names of DeepGEMM's kernels as a captured graph's kernel nodes hold them, all in its namespace
DEEP_GEMM_SYMBOL: Final = "_ZN9deep_gemm"
# why: the driver's CU_GRAPH_DEPENDENCY_TYPE_DEFAULT, an edge whose kernel starts only after the one before it ends;
# CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC, 1, is what a launch with programmatic dependent launch captures as
FULL_DEPENDENCY: Final = 0
# why: the frame widths the graph cells take at each shape DeepGEMM serves, where it serves them: one decode position,
# K + 1 at K = 5, one past the widest verify frame, and prefill chunks of 128 and 512
GRAPH_ROWS: Final = (1, 6, 33, 128, 512)
GRAPH_CELLS: Final = [
    pytest.param(config, names, rows, id=f"{model}-{'+'.join(names)}-rows-{rows}")
    for model, config in (("flash", FLASH_0731), ("pro", PRO_0813))
    for (n, k), names in deep_gemm_projections(config).items()
    for rows in GRAPH_ROWS
    if deep_gemm_fp8.serves(n, k, rows)
]
# why: by hand, the dense fp8 projection shapes [out, in] of V4 Flash 0731's layers that DeepGEMM serves at some row
# count (`deep_gemm_fp8.SERVED`), as a binding names them: the joined latents, `wo_b`, `wq_b`, the indexer's `wq_b`,
# the shared expert's joined w1 and w3 and its w2; DSpark's `main_proj`, 4,096 by 12,288, isn't one
FLASH_LAYER_SHAPES: Final = frozenset(
    {
        "shape=1536x4096",
        "shape=4096x8192",
        "shape=32768x1024",
        "shape=8192x1024",
        "shape=4096x4096",
        "shape=4096x2048",
    }
)
LATENTS: Final = ("layers.0.attn.wq_a", "layers.0.attn.wkv")
WO_B: Final = ("layers.0.attn.wo_b",)
MAIN_PROJ: Final = ("mtp.0.main_proj",)
# why: by hand, a projection of V4 Flash 0731's layers at each dense fp8 shape DeepGEMM serves at some row count, a
# pair the stage runs as one GEMM named in full: the joined latents, `wo_b`, `wq_b`, the indexer's `wq_b` (layer 10
# is ratio 4; layer 0 has no indexer), and the shared expert's joined w1 and w3 and its w2, which serve at 512 rows
FLASH_SERVED_PROJECTIONS: Final = (
    LATENTS,
    WO_B,
    ("layers.0.attn.wq_b",),
    ("layers.10.attn.indexer.wq_b",),
    ("layers.0.ffn.shared_experts.w1", "layers.0.ffn.shared_experts.w3"),
    ("layers.0.ffn.shared_experts.w2",),
)
# why: by hand, every row count a V4 Flash 0731 stage's frames take: one position, a verify frame of K + 1 at each K
# from 1 to DSpark's block of 5, and a prompt chunk of each width up to 128 that each compress ratio, 4 and 128,
# divides or is a multiple of
FLASH_FRAME_ROWS: Final = (1, 2, 3, 4, 5, 6, 8, 16, 32, 64, 128)
# why: the variable DeepGEMM 0820030 reads its JIT cache folder from, once a process, when its first build or load
# makes the JIT runtime; each kernel is a folder under its `cache`
DEEP_GEMM_CACHE_VARIABLE: Final = "DG_JIT_CACHE_DIR"
# why: V4 Flash 0731's kernels bound by the V4 plugin on the GPU with `wo_a` in bf16, so the cache holds no einsum of
# the output latent's, then each projection of the JSON list, loaded with DeepGEMM's scales on seeded weights as the
# stage loads it, called once at each row count of the JSON list; the DeepGEMM cache's kernels listed after the bind
# and after the calls, written as JSON. It runs in a process of its own, since DeepGEMM keeps each kernel it has
# loaded in the process's memory, where no listing sees it, and reads its cache folder once a process. Arguments: the
# cache folder, the JSON file, the projections and the row counts.
FLASH_FIRST_CALLS_PROBE: Final = """
import json
import sys
from pathlib import Path

import torch

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, FLASH_0731_ID
from pluralis.engine.plugins.deepseek_v4.linear import Joined, load_joined, load_linear
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights

cache, out = Path(sys.argv[1]) / "cache", Path(sys.argv[2])
projections, counts = json.loads(sys.argv[3]), json.loads(sys.argv[4])
device = torch.device("cuda", 0)
CudaBackend(device, graphs=False, graph_bound=0)
DeepSeekV4Plugin(fp8_wo_a_models=frozenset()).bind_kernels(FLASH_0731_ID, device)
bound = sorted(entry.name for entry in cache.glob("*"))
weights = SeededWeights(FLASH_0731, device=device)
for names in projections:
    if len(names) == 1:
        loaded = load_linear(FLASH_0731, weights, names[0], deep_gemm=True)
    else:
        loaded = load_joined(FLASH_0731, weights, tuple(names), deep_gemm=True)
    width = (loaded.linear if isinstance(loaded, Joined) else loaded).weight.size(1)
    for rows in counts:
        loaded.forward(torch.randn(1, rows, width, device=device).bfloat16())
torch.cuda.synchronize()
called = sorted(entry.name for entry in cache.glob("*"))
out.write_text(json.dumps({"bind": bound, "calls": called}))
"""


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32 for the whole process."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


def projection(config: V4Config, names: tuple[str, ...], *, deep_gemm: bool) -> Linear | Joined:
    """The projection `names` as a stage loads it on seeded weights on the GPU, a pair as one (`linear.load_joined`),
    with DeepGEMM's scales where DeepGEMM serves its shape under `deep_gemm`."""
    weights = DrawnOnce(config=config, device=CUDA)
    if len(names) == 1:
        return load_linear(config, weights, names[0], deep_gemm=deep_gemm)
    return load_joined(config, weights, names, deep_gemm=deep_gemm)


def width(loaded: Linear | Joined) -> int:
    """The input width of a loaded projection."""
    return (loaded.linear if isinstance(loaded, Joined) else loaded).weight.size(1)


def output(loaded: Linear | Joined, x: Tensor) -> Tensor:
    """The projection's output over x, a pair's two outputs side by side."""
    if isinstance(loaded, Joined):
        return torch.cat(loaded.forward(x), dim=-1)
    return loaded.forward(x)


def launches(call: Callable[[], object]) -> list[str]:
    """The CUDA function name of each kernel `call` launches on the GPU, by the profiler's record."""
    # why: the first call compiles each kernel, whose build launches nothing the profile should see
    call()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiled:
        call()
        torch.cuda.synchronize(CUDA)
    return [event.name for event in profiled.events() or () if event.device_type == torch.profiler.DeviceType.CUDA]


def deep_gemm_dependencies(graph: torch.cuda.CUDAGraph) -> list[int]:
    """The type of each dependency edge into a kernel node of DeepGEMM's in the captured `graph`, by the driver's
    record of the graph: CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC (1) where the kernel was launched with programmatic
    dependent launch, so it may start before the kernel it depends on ends, and the default type (0) otherwise. A
    launch's PDL attribute becomes that edge type in a graph; no node keeps the attribute."""
    # why: cuda-bindings is torch's dependency on Linux only, so the CPU environments the type gate runs in lack it
    driver = importlib.import_module("cuda.bindings.driver")
    success, kernel = driver.CUresult.CUDA_SUCCESS, driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
    handle = driver.CUgraph(graph.raw_cuda_graph())
    error, _, count = driver.cuGraphGetNodes(handle, 0)
    error, nodes, count = driver.cuGraphGetNodes(handle, count)
    assert error == success, error
    deep_gemm = set()
    for node in nodes:
        error, kind = driver.cuGraphNodeGetType(node)
        assert error == success, error
        if kind != kernel:
            continue
        error, params = driver.cuGraphKernelNodeGetParams(node)
        assert error == success, error
        error, name = driver.cuFuncGetName(params.func)
        assert error == success, error
        if name.decode().startswith(DEEP_GEMM_SYMBOL):
            deep_gemm.add(int(node))
    error, _, _, _, count = driver.cuGraphGetEdges(handle, 0)
    error, _, targets, edges, count = driver.cuGraphGetEdges(handle, count)
    assert error == success, error
    assert deep_gemm, "the graph holds no kernel of DeepGEMM's"
    return [int(edge.type) for target, edge in zip(targets, edges, strict=True) if int(target) in deep_gemm]


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("config", "names", "rows", "deep_gemm", "expected"),
    [
        pytest.param(FLASH_0731, LATENTS, 6, True, (1, 0), id="flash-latents-rows-6"),
        pytest.param(FLASH_0731, WO_B, 6, True, (1, 0), id="flash-wo-b-rows-6"),
        pytest.param(FLASH_0731, MAIN_PROJ, 6, True, (1, 0), id="flash-main-proj-rows-6"),
        pytest.param(PRO_0813, LATENTS, 4, True, (1, 0), id="pro-latents-rows-4"),
        pytest.param(PRO_0813, MAIN_PROJ, 4, True, (1, 0), id="pro-main-proj-rows-4"),
        pytest.param(FLASH_0731, ("layers.0.ffn.shared_experts.w2",), 512, True, (1, 0), id="flash-w2-rows-512"),
        pytest.param(FLASH_0731, WO_B, 128, True, (0, 1), id="flash-wo-b-rows-128-kept"),
        pytest.param(FLASH_0731, ("layers.0.attn.wq_b",), 33, True, (0, 1), id="flash-wq-b-rows-33-kept"),
        pytest.param(PRO_0813, WO_B, 4, True, (0, 1), id="pro-wo-b-rows-4-kept"),
        pytest.param(TINY_QUANTISED, WO_B, 6, True, (0, 1), id="tiny-quantised-unserved-shape"),
        pytest.param(FLASH_0731, WO_B, 6, False, (0, 1), id="flash-wo-b-rows-6-loaded-without-deepgemm"),
    ],
)
def test_a_projection_launches_deepgemms_gemm_only_where_it_serves(config, names, rows, deep_gemm, expected):
    """A projection loaded with DeepGEMM's scales launches DeepGEMM's GEMM once and DeepSeek's not at all over a frame
    at a shape and row count DeepGEMM serves, the ring widths (6 rows, and 4, V4 Pro's at K = 3) and a 512-row chunk
    among them, and DeepSeek's GEMM once and DeepGEMM's not at all at a row count it doesn't serve (V4 Flash's `wo_b`
    at 128 rows, its `wq_b` at 33, V4 Pro's `wo_b` at 4), at a shape it wasn't timed at (the tiny quantised V4's), and
    loaded without DeepGEMM, as a model the switch doesn't name and DSpark's projections load, by the profiler's
    record. A dispatch that ignored the served rows, a load that skipped DeepGEMM's scales, or one that took them
    unasked would launch the other GEMM."""
    loaded = projection(config, names, deep_gemm=deep_gemm)
    generator = torch.Generator(device=CUDA).manual_seed(rows)
    x = torch.randn(1, rows, width(loaded), generator=generator, device=CUDA).bfloat16()
    launched = launches(lambda: loaded.forward(x))
    counts = (
        sum(DEEP_GEMM_FUNCTION in name for name in launched),
        sum(FP8_GEMM_FUNCTION in name for name in launched),
    )
    assert counts == expected, launched


@pytest.mark.assertion("KERNEL-1")
def test_a_stage_names_deepgemms_gemm_with_its_rows_at_served_shapes_and_deepseeks_elsewhere():
    """On the RTX PRO 6000, a stage binding its dense fp8 projection shapes under the switch names DeepGEMM's GEMM
    with the rows it serves and PDL off at a served shape (V4 Pro's joined latents from 1 to 512 rows, V4 Flash's
    `wo_b` from 1 to 32 and at 512), and DeepSeek's GEMM at a shape it wasn't timed at (the tiny quantised V4's
    `wo_b`). A binding that named rows other than the dispatch's, or DeepGEMM at a shape it doesn't serve, would report
    kernels other than the ones that run."""
    bindings = deep_gemm_fp8.bind([(2048, 7168), (4096, 8192), (256, 128), (4096, 8192)], CUDA, rows=())
    assert {(binding.operator, binding.kernel, binding.config) for binding in bindings} == {
        ("fp8_gemm", "deep_gemm.fp8_gemm_nt", "shape=2048x7168,rows=1-512,pdl=off"),
        ("fp8_gemm", "deep_gemm.fp8_gemm_nt", "shape=4096x8192,rows=1-32+512-512,pdl=off"),
        ("fp8_gemm", "deepseek_v4.kernel.fp8_gemm_kernel", "shape=256x128,unserved-shape"),
    }


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        pytest.param(FLASH_0731_ID, FLASH_LAYER_SHAPES, id="flash-0731-which-the-switch-names"),
        pytest.param(PRO_0813_ID, frozenset(), id="pro-0813-which-it-doesnt"),
    ],
)
def test_a_stage_binds_deepgemms_gemm_at_its_layers_shapes_only_for_a_model_the_switch_names(model_id, expected):
    """The V4 plugin binds DeepGEMM's GEMM at the start of a V4 Flash 0731 stage, a model `config.DEEP_GEMM_FP8_GEMM`
    names, at each of its layers' dense fp8 projection shapes DeepGEMM serves and not at DSpark's `main_proj`, which
    runs DeepSeek's GEMM, and at none at the start of a V4 Pro 0813 stage, which it doesn't name. The plugin's load
    reads the rule its bindings read, as its memory declaration reads the model's, so a rule that left Flash on
    DeepSeek's GEMM would serve Flash's rounds without the 0.52 ms a round DeepGEMM's GEMM was measured to save over
    Flash's three stages at width 6, and one that ignored the switch would serve Pro on DeepGEMM before Pro's own
    real-weights stage run with it on."""
    bindings = DeepSeekV4Plugin().bind_kernels(model_id, CUDA)
    served = {binding.config.split(",")[0] for binding in bindings if binding.kernel == deep_gemm_fp8.KERNEL}
    assert served == expected


@pytest.mark.assertion("V4WARM-1")
def test_a_flash_stage_compiles_no_deepgemm_gemm_at_its_first_call_of_any_frame_width(tmp_path):
    """V4 Flash 0731's kernels, bound by the V4 plugin on an empty DeepGEMM cache, have DeepGEMM's GEMM built at each
    of its layers' shapes it serves, at every row count a Flash frame takes where it serves, before the bind returns:
    each projection's first call at each frame width, the verify frame of 6 rows, the 32-row prompt chunk and the
    128-row chunk `wq_b` serves among them, adds no kernel to the cache. A bind that only imported DeepGEMM, or left a
    served width out, would build that kernel with nvcc in a request, in the eager run before a graph's capture."""
    cache, result = tmp_path / "deep-gemm", tmp_path / "listings.json"
    environment = stage_process_environment({DEEP_GEMM_CACHE_VARIABLE: str(cache)})
    arguments = (str(cache), str(result), json.dumps(FLASH_SERVED_PROJECTIONS), json.dumps(FLASH_FRAME_ROWS))
    command = [sys.executable, "-c", FLASH_FIRST_CALLS_PROBE, *arguments]
    probe = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    assert probe.returncode == 0, probe.stderr
    listings = json.loads(result.read_text())
    assert listings["bind"], (
        f"no kernel in {cache} after the bind: it built no DeepGEMM GEMM, or DeepGEMM wrote to another cache folder"
    )
    assert listings["calls"] == listings["bind"]


@pytest.mark.assertion("DRAFTS-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(("config", "names", "rows"), GRAPH_CELLS)
def test_a_deepgemm_projection_replayed_from_a_graph_gives_its_eager_bits_and_keeps_earlier_rows(config, names, rows):
    """A dense fp8 projection DeepGEMM serves, loaded with its scales and captured in a CUDA graph over a frame it
    serves, gives an eager call's bits on a replay, over the first input and again after the later half of its rows
    changed, so the graph runs the whole call and the eager KERNEL-1 and MARGIN-1 cells hold for it; the same bits on
    a second replay over the same input (REPEAT-1); each earlier row's bits as they were after the change (DRAFTS-1);
    and no dependency edge into DeepGEMM's kernels of the programmatic kind, so each starts only after the kernel
    before it ends. A kernel launched outside the capture leaves the replay's output as the capture wrote it, a GEMM
    whose split or tile lets a later row change an earlier one changes an earlier row, and DeepGEMM's PDL switched on
    makes its edges programmatic."""
    loaded = projection(config, names, deep_gemm=True)
    generator = torch.Generator(device=CUDA).manual_seed(rows)
    first, second = (torch.randn(1, rows, width(loaded), generator=generator, device=CUDA).bfloat16() for _ in "ab")
    static = first.clone()
    eager = output(loaded, static).cpu()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        out = output(loaded, static)
    dependencies = deep_gemm_dependencies(graph)
    graph.replay()
    replayed = out.cpu()
    graph.replay()
    repeated = out.cpu()
    kept = rows // 2
    static[:, kept:] = second[:, kept:]
    graph.replay()
    changed = out.cpu()
    assert set(dependencies) == {FULL_DEPENDENCY}, dependencies
    assert first_difference(replayed, eager) is None
    assert first_difference(repeated, replayed) is None
    assert first_difference(changed[:, :kept], replayed[:, :kept]) is None
    assert first_difference(changed, output(loaded, static).cpu()) is None
