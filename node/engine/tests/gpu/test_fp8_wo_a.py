"""V4's output latent projection `wo_a` in fp8 (`kernels.fp8_wo_a`), SGLang's `wo_a` quantiser and DeepGEMM's einsum
over the stored fp8 weight, in the gpu lane: each row's error against two fp64 oracles (MARGIN-1), its bits on a
captured graph under changed later rows (DRAFTS-1), its output, its launches and the models whose stages bind and load
it (KERNEL-1), and a stage's first frames of each width, which on an empty DeepGEMM cache build no einsum its load
didn't (V4WARM-1).

The cells are those the released-kernel bake-off ran for `wo_a`: every frame width at V4 Flash's, V4 Pro's and the tiny
quantised V4's shapes, whose two groups of rank 64 share one 128-row scale block, and a frame's widths at four more
seeds. The quantiser's and the einsum's agreement with their CPU references is the KERNEL-1 case in
`pluralis.testing.kernel_cases`, which the operator test of `test_kernels.py` runs with the rest.
"""

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Final

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.engine import kernels
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import fp8_wo_a, wo_a_quant
from pluralis.engine.kernels.reference import unpack_e8m0
from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.engine.plugins.deepseek_v4.attention import OutputLatent, output_latent
from pluralis.engine.plugins.deepseek_v4.checkpoints import INDEX_NAME
from pluralis.engine.plugins.deepseek_v4.config import (
    FLASH_0731,
    FLASH_0731_ID,
    FP8_WO_A,
    PRO_0813,
    PRO_0813_ID,
    TINY_QUANTISED,
    V4Config,
)
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.deepseek_v4.weights import (
    BF16,
    E2M1_X2,
    F32,
    SeededWeights,
    Spec,
    StoredPart,
    StoredSpec,
    fp8_weight,
    weight_specs,
)
from pluralis.engine.plugins.stored_forms import bf16_from_fp8
from pluralis.testing.drawn_weights import DrawnOnce
from pluralis.testing.kernel_cases import (
    DRAFT_LENGTH,
    FP8_BLOCK,
    FRAME_ROWS,
    WO_A_ROWS,
    wo_a_activations,
    wo_a_einsum,
    wo_a_operands,
    wo_a_width,
)
from pluralis.testing.manifests import RingStage, manifest
from pluralis.testing.reference import first_difference, gate_measures
from pluralis.testing.stage_process import stage_process_environment

CUDA: Final = torch.device("cuda", 0)
WO_A_SHAPES: Final = (("flash", FLASH_0731), ("pro", PRO_0813), ("tiny-quantised", TINY_QUANTISED))
WO_A_SEEDS: Final = (1, 2, 3, 4)
WO_A_CELLS: Final = [
    pytest.param(config, rows, seed, id=f"{name}-rows-{rows}-seed-{seed}")
    for name, config in WO_A_SHAPES
    for rows, seed in [(rows, 0) for rows in WO_A_ROWS] + [(rows, seed) for seed in WO_A_SEEDS for rows in FRAME_ROWS]
]
# units: seeds apart, so no two cells draw the same operands
WO_A_SEED_STRIDE: Final = 1_000
# why: the kernel check, a kernel's per-row error against an fp64 oracle at most four times the error of the reference
# implementation it replaces
KERNEL_ERROR_MULTIPLE: Final = 4.0
# why: MARGIN-1's floor, as test_frame_margins.py's: cuBLAS rounds a product by its row count, a few ulps apart
# units: ulps of the output's dtype at the row's largest oracle value
ERROR_FLOOR_ULPS: Final = 4
# why: DeepGEMM's own bar for its einsum (fork 0820030, tests/test_einsum.py), a gross check over the whole frame
CALC_DIFF_MAX: Final = 1e-3
# why: the frame widths whose scale storage, rows rounded up to 4, holds padding rows
WO_A_PADDED_ROWS: Final = (1, 5, 6, 33)
# why: the parts of the CUDA function names the profiler records for SGLang's `wo_a` quantiser and DeepGEMM's einsum,
# which on sm_120 runs the fork's fp8 GEMM template at every frame width
WO_A_QUANT_FUNCTION: Final = "fp8_wo_a_group_major_quant_ue8m0_kernel"
DEEP_GEMM_FUNCTION: Final = "deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl<"
# why: the operators a stage names when it binds the fp8 `wo_a`'s kernels, SGLang's quantiser and DeepGEMM's einsum
WO_A_OPERATORS: Final = frozenset({"fp8_wo_a_quant", "fp8_einsum"})
# why: the tiny quantised V4, whose checkpoint stores `wo_a` in fp8 as V4 Flash 0731's does, which a plugin given its
# own switch set loads by Flash 0731's rule without the 167 GB checkpoint
QUANTISED_ID: Final = "deepseek-v4-tiny-quantised"
# why: one stage of the tiny's eight layers, the coordinator's, whose load reads every file of the checkpoint
ONE_STAGE: Final = manifest(
    [RingStage(node_id="node-0", address="127.0.0.1:9", layer_start=0, layer_end=TINY_QUANTISED.n_layers)],
    model=replace(DEEPSEEK_V4_TINY, model_id=QUANTISED_ID),
)
SHARD: Final = "model.safetensors"
# why: one launch of SGLang's quantiser a layer for a frame, over the tiny's eight layers
QUANTISER_LAUNCHES: Final = 8
# why: a token of the tiny's vocabulary, whose one-position frame runs every layer's output latent once
TOKEN: Final = 5
# why: the variable DeepGEMM 0820030 reads its JIT cache folder from (DeepJIT's `DiskCache::from_env` under the prefix
# DG), once a process, when its first build or load makes the JIT runtime; each kernel is a folder under its `cache`
DEEP_GEMM_CACHE_VARIABLE: Final = "DG_JIT_CACHE_DIR"
# why: a stage of the tiny quantised V4 with `wo_a` in fp8, loaded on the GPU with graphs, then on a slot of each K
# from 1 to DSpark's block a one-position frame and a verify frame of K + 1, every row count from 1 to the block + 1,
# and on one more slot a prompt chunk of the profile's width;
# the DeepGEMM cache's kernels listed after the load and after the frames, with the verify-chunk graphs the frames
# captured, written as JSON. It runs in a process of its own, since DeepGEMM keeps each kernel it has loaded in the
# process's memory, where no listing sees it, and reads its cache folder once a process. Arguments: the model id, the
# cache folder, the stage's layer count, the one-position frame's token and the JSON file.
FIRST_FRAMES_PROBE: Final = """
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.deepseek_v4.config import CONFIGS
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin, stage_graphs
from pluralis.engine.plugins.deepseek_v4.variants import VERIFY_CHUNK
from pluralis.testing.manifests import DEEPSEEK_V4_TINY, RingStage, manifest

model_id, cache, out = sys.argv[1], Path(sys.argv[2]) / "cache", Path(sys.argv[5])
layers, token = int(sys.argv[3]), int(sys.argv[4])
stages = [RingStage(node_id="node-0", address="127.0.0.1:9", layer_start=0, layer_end=layers)]
ring = manifest(stages, model=replace(DEEPSEEK_V4_TINY, model_id=model_id))
config, chunk = CONFIGS[model_id], ring.profile.prefill_chunk_positions
bound = sum(
    stage_graphs(config, range(layers), draft_length=drafts, prompt_chunk=chunk, coordinator=False)
    for drafts in range(1, config.dspark_block_size + 1)
)
backend = CudaBackend(torch.device("cuda", 0), graphs=True, graph_bound=bound)
stage = DeepSeekV4Plugin(fp8_wo_a_models=frozenset({model_id})).load_stage(ring, 0, backend)
loaded = sorted(entry.name for entry in cache.glob("*"))
for drafts in range(1, CONFIGS[model_id].dspark_block_size + 1):
    state = stage.new_state(drafts)
    stage.run(state, 0, [token], None)
    stage.run(state, 1, list(range(1, drafts + 2)), None)
state = stage.new_state(ring.profile.draft_length)
stage.prefill(state, 0, [token] * chunk, None)
torch.cuda.synchronize()
widths = sorted({graph.key[1] for graph in backend.report().graphs if graph.family == VERIFY_CHUNK})
framed = sorted(entry.name for entry in cache.glob("*"))
out.write_text(json.dumps({"load": loaded, "frames": framed, "chunk_widths": widths}))
"""


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32 for the whole process."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


def row_errors(out: Tensor, oracle: Tensor, ulps: int = ERROR_FLOOR_ULPS) -> Tensor:
    """Each position's largest |out - oracle| over its groups and ranks, in fp64, for out [1, s, groups, rank],
    floored at `ulps` ulps of out's dtype at the row's largest oracle value."""
    error = (out.double() - oracle).abs().flatten(2).amax(dim=(0, 2))
    floor = ulps * torch.finfo(out.dtype).eps * oracle.abs().flatten(2).amax(dim=(0, 2))
    return torch.maximum(error, floor)


def launches(call: Callable[[], object]) -> list[str]:
    """The CUDA function name of each kernel `call` launches on the GPU, by the profiler's record."""
    # why: the first call compiles each kernel, whose build launches nothing the profile should see
    call()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiled:
        call()
        torch.cuda.synchronize(CUDA)
    return [event.name for event in profiled.events() or () if event.device_type == torch.profiler.DeviceType.CUDA]


def wo_a_cell(config: V4Config, rows: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """o [rows, groups, width] in bf16 with the quantiser's edge blocks, and an fp8 `wo_a` weight with its block
    scales, as KERNEL-1's case draws them (`kernel_cases.wo_a_operands`), on the GPU."""
    generator = torch.Generator().manual_seed(rows + WO_A_SEED_STRIDE * seed)
    draws = wo_a_operands(config)(lambda *shape: torch.randn(*shape, generator=generator), generator, rows)
    o, weight, scale = (tensor.to(CUDA) for tensor in draws)
    return o, weight, scale


def fp8_gemm_alone(config: V4Config, values: Tensor, scales: Tensor, weight: Tensor, scale: Tensor) -> Tensor:
    """DeepSeek's fp8 GEMM (`kernels.fp8_gemm`) run one row and one group at a time on the fp8 `wo_a`'s operands,
    [1, rows, groups, rank]: each group's weight rows taken in whole 128-row scale blocks, as the tiny quantised V4's
    two groups share one, and the group's own rows cut from the product."""
    groups, rank = config.o_groups, config.o_lora_rank
    a_scales = unpack_e8m0(scales, values.size(-1) // FP8_BLOCK)
    alone = torch.empty(1, values.size(0), groups, rank, dtype=torch.bfloat16, device=values.device)
    for group in range(groups):
        start, stop = group * rank // FP8_BLOCK, -(-(group + 1) * rank // FP8_BLOCK)
        group_values, group_scales = values[:, group].contiguous(), a_scales[:, group].contiguous()
        group_weight, group_scale = weight[start * FP8_BLOCK : stop * FP8_BLOCK], scale[start:stop]
        first = group * rank - start * FP8_BLOCK
        for row in range(values.size(0)):
            row_values, row_scales = group_values[row : row + 1], group_scales[row : row + 1]
            product = kernels.fp8_gemm(row_values, row_scales, group_weight, group_scale)
            alone[0, row, group] = product[0, first : first + rank]
    return alone


def calc_diff(x: Tensor, y: Tensor) -> float:
    """DeepGEMM's `calc_diff` (fork 0820030, `deep_gemm/testing/numeric.py`), 1 - 2<x, y> / (<x, x> + <y, y>) in
    fp64, at least 1 - cosine."""
    a, b = x.double(), y.double()
    return 1.0 - 2.0 * float((a * b).sum()) / float((a * a + b * b).sum())


@pytest.mark.assertion("MARGIN-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(("config", "rows", "seed"), WO_A_CELLS)
def test_the_fp8_output_latent_stays_within_four_times_the_per_position_error(
    record_testsuite_property, config, rows, seed
):
    """Each row of the fp8 output latent over a frame, o rounded by SGLang's `wo_a` quantiser and DeepGEMM's einsum
    over the stored fp8 weight with its scales in the load's layout (`kernel_cases.wo_a_einsum`), has a largest error
    against an fp64 oracle at most four times a reference's, both floored at ERROR_FLOOR_ULPS ulps, twice: over the
    bf16 path's operands (o and convert.py's exact bf16 weight) against the bf16 einsum one position at a time, and
    over the fp8 operands against DeepSeek's fp8 GEMM one position and one group at a time; and the frame's
    `calc_diff` against the bf16 path is under DeepGEMM's 1e-3. A scale read for another row, group or block, a weight
    scale the load's layout repeats for the wrong rows, a row mixed into another or a frame the einsum's second kernel
    (past 32 rows) tiles wrongly moves a row far past either bar. Each cell's ratios, at 1 ulp too, its relative error
    and cosine against the bf16 path and its `calc_diff` go into the JUnit record."""
    groups, rank = config.o_groups, config.o_lora_rank
    o, weight, scale = wo_a_cell(config, rows, seed)
    (fp8_latent,) = wo_a_einsum(config)((o, weight, scale))
    out = fp8_latent.unsqueeze(0)
    wo_a = bf16_from_fp8(weight, scale, FP8_BLOCK).view(groups, rank, -1)
    bf16_oracle = torch.einsum("bsgd,grd->bsgr", o.unsqueeze(0).double(), wo_a.double())
    bf16_alone = torch.cat([output_latent(o[None, row : row + 1], wo_a) for row in range(rows)], dim=1)
    values, scales = fp8_wo_a.quantise(o)
    a_scales = unpack_e8m0(scales, o.size(-1) // FP8_BLOCK).double().repeat_interleave(FP8_BLOCK, -1)
    fp8_oracle = torch.einsum("bsgd,grd->bsgr", (values.double() * a_scales).unsqueeze(0), wo_a.double())
    fp8_alone = fp8_gemm_alone(config, values, scales, weight, scale)
    bf16_path = output_latent(o.unsqueeze(0), wo_a)
    _, error, cosine = gate_measures(out, bf16_path)
    record = {
        "bf16_ratio": (row_errors(out, bf16_oracle) / row_errors(bf16_alone, bf16_oracle)).max().item(),
        "bf16_ratio_1ulp": (row_errors(out, bf16_oracle, 1) / row_errors(bf16_alone, bf16_oracle, 1)).max().item(),
        "fp8_ratio": (row_errors(out, fp8_oracle) / row_errors(fp8_alone, fp8_oracle)).max().item(),
        "fp8_ratio_1ulp": (row_errors(out, fp8_oracle, 1) / row_errors(fp8_alone, fp8_oracle, 1)).max().item(),
        "calc_diff": calc_diff(out, bf16_path),
        "rel_err_bf16": error,
        "cosine_bf16": cosine,
    }
    cell = f"{config.o_groups}-groups-rows-{rows}-seed-{seed}"
    record_testsuite_property(f"margin-1-wo-a[{cell}]", json.dumps(record))
    assert record["bf16_ratio"] <= KERNEL_ERROR_MULTIPLE, record
    assert record["fp8_ratio"] <= KERNEL_ERROR_MULTIPLE, record
    assert record["calc_diff"] < CALC_DIFF_MAX, record


@pytest.mark.assertion("DRAFTS-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(("config", "rows", "seed"), WO_A_CELLS)
def test_the_fp8_output_latent_replayed_from_a_graph_gives_its_eager_bits_and_keeps_earlier_rows(config, rows, seed):
    """The fp8 output latent as a stage loads and runs it (`attention.OutputLatent` on an fp8 `wo_a`), captured in a
    CUDA graph, gives an eager call's bits on a replay, over the first o and again after the later half of o's rows
    changed, so the graph runs the whole call and the eager KERNEL-1 and MARGIN-1 cells hold for it; the same bits on
    a second replay over the same o (REPEAT-1); and each earlier row's bits as they were after the change (DRAFTS-1). A
    kernel launched outside the capture leaves the replay's output as the capture wrote it, and a quantiser that
    scales a block by another row's values or an einsum whose tiling lets a later row change an earlier one changes an
    earlier row."""
    weights = DrawnOnce(config=config, device=CUDA, fp8_wo_a=True)
    latent = OutputLatent(config, weights, "layers.0.attn.wo_a")
    generator = torch.Generator().manual_seed(rows + WO_A_SEED_STRIDE * seed)
    draw, normal = wo_a_activations(config), lambda *shape: torch.randn(*shape, generator=generator)
    (first,), (second,) = draw(normal, generator, rows), draw(normal, generator, rows)
    static = first.to(CUDA).unsqueeze(0)
    eager = latent.forward(static).cpu()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = latent.forward(static)
    graph.replay()
    replayed = out.cpu()
    graph.replay()
    repeated = out.cpu()
    kept = rows // 2
    static[0, kept:] = second[kept:].to(CUDA)
    graph.replay()
    changed = out.cpu()
    assert first_difference(replayed, eager) is None
    assert first_difference(repeated, replayed) is None
    assert first_difference(changed[:, :kept], replayed[:, :kept]) is None
    assert first_difference(changed, latent.forward(static).cpu()) is None


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("rows", WO_A_PADDED_ROWS, ids=[f"rows-{rows}" for rows in WO_A_PADDED_ROWS])
@pytest.mark.parametrize("config", [config for _, config in WO_A_SHAPES], ids=[name for name, _ in WO_A_SHAPES])
def test_the_fp8_output_latent_ignores_the_scale_storages_padding_rows(config, rows):
    """The fp8 output latent gives the same bits whether the scale storage's padding rows, past the frame's rows up
    to a multiple of 4, hold zeros or 0xFF bytes, as SGLang allocates that storage uninitialised and its quantiser
    never writes them. An einsum that reads a padding row's scales into a frame's row, or a quantiser that leaves a
    row's words to whatever the storage held, changes the output."""
    groups, rank, width = config.o_groups, config.o_lora_rank, wo_a_width(config)
    o, weight, scale = wo_a_cell(config, rows, 0)
    layout = fp8_wo_a.weight_scales(scale, groups, rank)

    def latent(fill: int) -> Tensor:
        values = torch.empty_like(o, dtype=torch.float8_e4m3fn)
        storage = wo_a_quant.scale_storage(rows, groups, width, device=CUDA).fill_(fill)
        wo_a_quant.quantise_into(o, values, storage)
        return fp8_wo_a.einsum(values, wo_a_quant.scale_view(storage, rows), weight.view(groups, rank, -1), layout)

    assert first_difference(latent(-1).cpu(), latent(0).cpu()) is None


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(("fp8", "expected"), [(True, (1, 1)), (False, (0, 0))], ids=["fp8", "bf16"])
def test_the_output_latent_runs_sglangs_quantiser_and_deepgemms_einsum_only_on_an_fp8_weight(fp8, expected):
    """V4 Flash's output latent over a verify frame, loaded with the fp8 `wo_a` on, launches SGLang's `wo_a` quantiser
    once and DeepGEMM's einsum once, by the profiler's record; loaded with it off, as a stage of a model
    `config.FP8_WO_A` doesn't name loads it, it launches neither, so a bf16 `wo_a` runs nothing the fp8 one adds."""
    config = FLASH_0731
    latent = OutputLatent(config, DrawnOnce(config=config, device=CUDA, fp8_wo_a=fp8), "layers.0.attn.wo_a")
    generator = torch.Generator(device=CUDA).manual_seed(0)
    o = torch.randn(1, DRAFT_LENGTH + 1, config.o_groups, wo_a_width(config), generator=generator, device=CUDA)
    names = launches(lambda: latent.forward(o.bfloat16()))
    counts = (sum(WO_A_QUANT_FUNCTION in name for name in names), sum(DEEP_GEMM_FUNCTION in name for name in names))
    assert counts == expected, names


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("model_id", "fp8_wo_a_models", "expected"),
    [
        pytest.param(FLASH_0731_ID, frozenset({FLASH_0731_ID}), WO_A_OPERATORS, id="flash-0731-under-a-set-naming-it"),
        pytest.param(FLASH_0731_ID, FP8_WO_A.value, frozenset(), id="flash-0731-under-the-switch-which-doesnt"),
        pytest.param(PRO_0813_ID, FP8_WO_A.value, frozenset(), id="pro-0813-under-the-switch-which-doesnt"),
    ],
)
def test_a_stage_binds_sglangs_quantiser_and_deepgemms_einsum_only_for_a_model_the_switch_names(
    model_id, fp8_wo_a_models, expected
):
    """The V4 plugin binds SGLang's `wo_a` quantiser and DeepGEMM's einsum at the start of a V4 Flash 0731 stage under
    a switch set that names the model, and neither at the start of a V4 Flash 0731 or V4 Pro 0813 stage under
    `config.FP8_WO_A`, which names neither, so both keep DeepSeek's bf16 `wo_a`. The plugin's load reads the rule its
    bindings read, so a rule that ignored the switch would serve `wo_a` on o rounded to fp8, narrower than DeepSeek
    V4's reference keeps it, and load each Flash stage 444 to 571 MiB under the bytes its rental was sized for."""
    bindings = DeepSeekV4Plugin(fp8_wo_a_models=fp8_wo_a_models).bind_kernels(model_id, CUDA)
    assert {binding.operator for binding in bindings} & WO_A_OPERATORS == expected


def stored_form(name: str, spec: Spec, weights: SeededWeights) -> dict[str, Tensor]:
    """The tensors V4 Flash 0731's checkpoint stores for the model's tensor `name`: `wo_a` in fp8 with its block
    scales, an fp32 weight in bf16, int32 expert ids in int64, packed fp4 as int8, and any other as it is."""
    tensor = weights.tensor(name)
    if isinstance(spec, StoredSpec) and spec.part is StoredPart.FP8_AS_BF16:
        values, scales = fp8_weight(tensor)
        return {name: values.contiguous(), name.removesuffix(".weight") + ".scale": scales.contiguous()}
    if tensor.dtype == F32 and name.endswith(".weight"):
        return {name: tensor.to(BF16)}
    if tensor.dtype == torch.int32:
        return {name: tensor.to(torch.int64)}
    return {name: tensor.view(torch.int8) if tensor.dtype == E2M1_X2 else tensor}


def pinned(path: Path) -> PinnedFile:
    data = path.read_bytes()
    return PinnedFile(name=path.name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Checkpoint]:
    """The tiny quantised V4's seeded weights in one file in the forms V4 Flash 0731's checkpoint stores, with an
    index, both pinned by their own bytes."""
    folder = tmp_path_factory.mktemp("checkpoint")
    weights = SeededWeights(TINY_QUANTISED)
    tensors: dict[str, Tensor] = {}
    for name, spec in weight_specs(TINY_QUANTISED).items():
        tensors |= stored_form(name, spec, weights)
    save_file(tensors, folder / SHARD)
    (folder / INDEX_NAME).write_text(json.dumps({"metadata": {}, "weight_map": dict.fromkeys(tensors, SHARD)}))
    index, shard = pinned(folder / INDEX_NAME), pinned(folder / SHARD)
    return folder, Checkpoint(repo=f"test/{QUANTISED_ID}", revision="0" * 40, index=index, shards=(shard,))


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.parametrize(
    ("loaded_from", "fp8_wo_a_models", "expected"),
    [
        pytest.param("checkpoint", frozenset({QUANTISED_ID}), QUANTISER_LAUNCHES, id="checkpoint-of-a-model-it-names"),
        pytest.param("seeds", frozenset({QUANTISED_ID}), QUANTISER_LAUNCHES, id="seeded-weights-of-a-model-it-names"),
        pytest.param("checkpoint", frozenset(), 0, id="checkpoint-of-a-model-it-leaves-out"),
        pytest.param("seeds", frozenset(), 0, id="seeded-weights-of-a-model-it-leaves-out"),
    ],
)
def test_a_loaded_stage_runs_sglangs_quantiser_only_for_a_model_the_switch_names(
    backend, checkpoint, loaded_from, fp8_wo_a_models, expected
):
    """A stage the V4 plugin loads for a model its switch set names, from a checkpoint or from seeded weights, runs
    SGLang's `wo_a` quantiser once a layer over a frame, by the profiler's record, and a stage of a model the set
    leaves out runs it never. The binding test reads the rule only through `bind_kernels`, so a load that dropped it
    where the checkpoint is read, keeping `wo_a` in bf16, would hold each V4 Flash 0731 stage 444 to 571 MiB past the
    bytes its rental was sized for with that test green; a load that ignored the set would serve a model in fp8 before
    its paired comparison."""
    folder, pin = checkpoint
    checkpoints = {QUANTISED_ID: pin} if loaded_from == "checkpoint" else {}
    plugin = DeepSeekV4Plugin(folder, checkpoints, fp8_wo_a_models=fp8_wo_a_models)
    stage = plugin.load_stage(ONE_STAGE, 0, backend)
    state = stage.new_state(ONE_STAGE.profile.draft_length)
    names = launches(lambda: stage.run(state, 0, [TOKEN], None))
    assert sum(WO_A_QUANT_FUNCTION in name for name in names) == expected, names


@pytest.mark.assertion("V4WARM-1")
def test_a_stage_with_wo_a_in_fp8_compiles_no_einsum_at_its_first_frame_of_any_width(tmp_path):
    """A V4 stage that keeps `wo_a` in fp8, loaded on an empty DeepGEMM cache, has DeepGEMM's einsum built at every row
    count its frames take before its load returns, so a one-position frame and a verify frame of K + 1 at every K up to
    DSpark's block, and a prompt chunk of the profile's 16 positions, each the first of its width, add no kernel to the
    cache, and each verify frame ran as one chunk, its width among the verify chunks the backend holds (the load's own
    chunks at the profile's K = 3 hold width 4). A bind that left a width to the slot's one-row warm-up would build
    its kernel with nvcc in the first request, in the warm-up run before its chunk graph's capture, on every V4 Flash
    stage."""
    cache, result = tmp_path / "deep-gemm", tmp_path / "listings.json"
    environment = stage_process_environment({DEEP_GEMM_CACHE_VARIABLE: str(cache)})
    arguments = (QUANTISED_ID, str(cache), str(TINY_QUANTISED.n_layers), str(TOKEN), str(result))
    command = [sys.executable, "-c", FIRST_FRAMES_PROBE, *arguments]
    probe = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    assert probe.returncode == 0, probe.stderr
    listings = json.loads(result.read_text())
    assert listings["load"], f"the load built no kernel in {cache}, so the stage read another cache folder"
    verify_widths = list(range(2, TINY_QUANTISED.dspark_block_size + 2))
    assert listings["chunk_widths"] == verify_widths, "a verify frame ran position by position"
    assert listings["frames"] == listings["load"]
