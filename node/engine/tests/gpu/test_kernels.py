"""The engine's operators on a CUDA device against their CPU reference (KERNEL-1), the ordered top-k on the GPU
(TOPK-1), each batched kernel against an fp64 oracle (MARGIN-1), a second call of each of these by bits (REPEAT-1),
V4's attention under changed drafts (DRAFTS-1), the indexer's launches where its read fits in its picks
(INDEXER-1), and where DeepSeek's sparse attention kernel serves (KERNEL-2), in the gpu lane.

KERNEL-1 qualifies the reference kernels. Each operator of `pluralis.engine.kernels` that runs one of DeepSeek's
tilelang kernels, vLLM's or SGLang's hyper-connection kernels or fast_hadamard_transform's rotation on a CUDA device
runs on random operands at V4 Flash's shapes on the GPU, the hyper-connections at V4 Pro's and the tiny models' too,
and its CPU reference (`kernels.reference`) runs the same operands on the CPU. Each case records the largest relative
error, the cosine and the kernel's median time, and holds them to KERNEL-1's bar, a relative error of at most 0.02 and
a cosine of at least 0.9999, the bar that caught tilelang 0.1.8's wrong fp4 GEMM on sm_120. Since no two arms are
compared by bits, the quantisers keep the quantiser's rule against the fp64 values they encode instead
(`pluralis.testing.quantiser_rule`), and the rotation MARGIN-1 against its fp64 product. MODEL-1 to MODEL-3 cannot
catch a wrong kernel: the plugin and the GPU oracle run the same one for every operator but the hyper-connection mixes,
whose rows on the GPU go on record and gate nothing; this comparison can. The cases, their operands and their shapes
are `pluralis.testing.kernel_cases`, which the gpu lane's profile runs too; its sparse attention at V4 Flash's and V4
Pro's heads runs over an fp8 state, as their stages on the RTX PRO 6000 hold it, and at the tiny model's on DeepSeek's
kernel, which serves only where the shared memory it declares fits a block and is refused elsewhere (KERNEL-2). The
activation quantiser, which runs SGLang's per-token group quantiser wherever it serves, is held to the quantiser's rule
at every input width of V4 Flash's and V4 Pro's quantised projections, with each width's binding, and a CUDA graph's
replay of it to the eager call's bits (REPEAT-1). Each pair of projections V4 runs as one GEMM (`linear.load_joined`)
is held on the GPU to each projection alone on the CPU reference at V4 Flash's and V4 Pro's shapes, run as one and
through each projection's rows alone, V4's attention to one GEMM and one quantisation for its pair, and its mixture of
experts to one GEMM for its shared expert's, by the profiler's record. A learned layer's expert gate, which runs
SGLang's tiny GEMM or cuBLAS and SGLang's fused router at V4 Flash's and V4 Pro's shapes, is held to an fp64 oracle at
the experts it picks, its picks to the oracle's under the near-tie rule, and its launches to its bindings. The state
writes (`kernels.scatter_rows`) are held to `index_copy_` on the CPU the same way, exactly, at each V4 state tensor's
dtype and width and at a width of two blocks (KERNEL-1 and MARGIN-1). vLLM's norms and its rotation and ring insert,
which V4's attention runs at V4 Flash's and V4 Pro's shapes, are held to their CPU references through the cases, their
bindings to those shapes, and V4's first attention, built as a stage builds it over the fp8 state its stage holds, to
launching them and no row scatter at V4 Flash's shape and the scatter at the tiny one's. With the ring written before
the indexer and the compressor, a row of V4 Flash's attention on a window-only, a ratio-4 and a ratio-128 layer keeps
its bits when the drafts after it change (DRAFTS-1), and so does a row of V4 Pro's ratio-4 layer whose indexer gives
its visible entries in entry order. Where the indexer's read fits in its picks, V4 Pro's attention launches neither the
indexer's query projection nor the top-k's sort, and past it both (INDEXER-1).
"""

import json
import statistics
from collections.abc import Callable, Sequence
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import tilelang_v4
from pluralis.engine.kernels.fused_experts import SharedWorkspace
from pluralis.engine.plugins.deepseek_v4.attention import output_latent
from pluralis.engine.plugins.deepseek_v4.config import (
    FLASH_0731,
    OVERLAP_RATIO,
    PRO_0813,
    TINY,
    TINY_QUANTISED,
    V4Config,
)
from pluralis.engine.plugins.deepseek_v4.frame_index import FrameIndex
from pluralis.engine.plugins.deepseek_v4.linear import load_joined, load_linear, quantise_activations
from pluralis.engine.plugins.deepseek_v4.model import attentions
from pluralis.engine.plugins.deepseek_v4.moe import ExpertWorkspaces, MoE, gate_weight, route
from pluralis.engine.plugins.deepseek_v4.state import allocate_layer, holds_fp8_state
from pluralis.engine.plugins.deepseek_v4.variants import key, keys, layer_plan
from pluralis.engine.plugins.deepseek_v4.weights import (
    GEMM_PAIRS,
    SeededWeights,
    quantised_input_widths,
)
from pluralis.testing import kernel_cases
from pluralis.testing.drawn_weights import DrawnOnce
from pluralis.testing.kernel_cases import E8M0, FP8_BLOCK, KERNELS, sparse_operands
from pluralis.testing.reference import first_difference

CUDA: Final = torch.device("cuda", 0)
CPU: Final = torch.device("cpu")
# why: KERNEL-1's qualification bar measures the largest |kernel - reference| over the largest |reference|, and the
# cosine of the two in float64.
REL_ERR_MAX = 0.02
COSINE_MIN = 0.9999
# units: kernel calls timed after the warm-up calls, the first of which compiles the kernel
TIMED_CALLS = 20
WARMUP_CALLS = 3


def compare(actual: Tensor, expected: Tensor) -> tuple[bool, float, float]:
    """Exactness by raw bits, for REPEAT-1, then the largest |actual - expected| over the largest |expected| and the
    cosine, both in float64; a non-finite value on either side adds a whole unit to the error. Packed fp4 as bytes."""
    if actual.dtype == torch.float4_e2m1fn_x2:
        actual, expected = actual.view(torch.uint8), expected.view(torch.uint8)
    exact = first_difference(actual, expected) is None
    a, b = actual.double().flatten(), expected.double().flatten()
    finite = torch.isfinite(a) & torch.isfinite(b)
    scale = float(b[finite].abs().max()) if bool(finite.any()) else 0.0
    gap = float((a[finite] - b[finite]).abs().max()) if bool(finite.any()) else 0.0
    error = (gap / scale if scale > 0 else float(not exact)) + float(not bool(finite.all()))
    cosine = float(torch.nn.functional.cosine_similarity(a[finite], b[finite], dim=0)) if scale > 0 else 1.0
    return exact, error, cosine


def to_cpu(tensor: Tensor) -> Tensor:
    """A GPU output copied to the CPU; packed fp4 crosses as bytes, since under deterministic algorithms torch fills
    the copy's new tensor and has no fill for fp4."""
    if tensor.dtype == torch.float4_e2m1fn_x2:
        return tensor.view(torch.uint8).cpu().view(torch.float4_e2m1fn_x2)
    return tensor.cpu()


def worst(actual: Sequence[Tensor], expected: Sequence[Tensor]) -> tuple[bool, float, float]:
    """Over a call's outputs, in order, this gives whether every one has the same bits, the largest relative error and
    the smallest cosine."""
    compared = [compare(got, want) for got, want in zip(actual, expected, strict=True)]
    return all(each[0] for each in compared), max(each[1] for each in compared), min(each[2] for each in compared)


def median_us(call: Callable[[], object]) -> float:
    """The median time of one call in microseconds. CUDA events time each of TIMED_CALLS calls after the warm-up."""
    for _ in range(WARMUP_CALLS):
        call()
    times: list[float] = []
    for _ in range(TIMED_CALLS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(times)


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32 for the whole process."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("kernel", "rows"),
    [pytest.param(kernel, rows, id=f"{kernel}-rows-{rows}") for kernel, case in KERNELS.items() for rows in case.rows],
)
def test_each_operator_on_the_gpu_matches_its_cpu_reference(record_testsuite_property, kernel, rows):
    """Each engine operator on the GPU agrees with its CPU reference on the same random operands, within a relative
    error of 0.02 and a cosine of 0.9999 for the GEMMs, the sparse attention, the Sinkhorn split and the
    hyper-connection mixes, whose fused path and two-kernel path both run, on each side of 32 rows; at the tiny models'
    width a fused split that ran into the next split's columns would count them twice. A quantiser keeps the
    quantiser's rule against the fp64 values it encodes, and the rotation is within MARGIN-1 of its fp64 product and
    the gate of the CPU reference. A toolchain that compiles a kernel wrongly for the GPU's architecture, as tilelang
    0.1.8 compiled the fp4 GEMM on sm_120 with a relative error near 1, fails, and so does a wrapper that hands a
    kernel other operands than its CPU reference takes, or a quantiser that stores a scale one power up. Each case's
    record (error, cosine, median time) is the calibration the kernels' levers are held to. The sparse attention at V4
    Flash's and V4 Pro's heads runs over an fp8 state, as their stages hold it on the RTX PRO 6000, and at the tiny
    model's heads on DeepSeek's kernel. A second call over fresh copies of the same operands gives the same bits
    (REPEAT-1): a kernel whose output order or rounding follows the order its threads land, as the released top-k
    kernels' did, differs when two calls land differently."""
    case, generator = KERNELS[kernel], torch.Generator().manual_seed(rows)
    arguments = case.operands(lambda *shape: torch.randn(*shape, generator=generator), generator, rows)
    expected = case.call([argument.clone() for argument in arguments])
    actual, repeated = (
        tuple(to_cpu(output) for output in case.call([argument.to(CUDA) for argument in arguments])) for _ in range(2)
    )
    _, error, cosine = worst(actual, expected)
    same_bits = worst(repeated, actual)[0]
    scratch = [argument.to(CUDA) for argument in arguments]
    timing = median_us(lambda: case.call(scratch))
    outside = None if case.rule is None else case.rule(arguments, actual, expected)
    record: dict[str, object] = {"kernel": kernel, "rows": rows, "outside_rule": outside, "rel_err": error}
    record |= {"cosine": cosine, "same_bits": same_bits, "median_us": timing}
    # why: a test case's own properties are refused under the JUnit family the lanes write (xunit2), and the lane
    # turns that warning into an error; a property of the test suite, one per case, is not
    record_testsuite_property(f"kernel-1[{kernel}-rows-{rows}]", json.dumps(record))
    assert outside is None, record
    assert case.rule is not None or (error <= REL_ERR_MAX and cosine >= COSINE_MIN), record
    assert same_bits, record


# why: each V4 state tensor a frame's rows are written into, as its dtype, its row width and the row the written part
# starts at: the attention's window ring at V4 Flash's head width and its compressed entries, which follow the ring's
# 134 slots (128 + K + 1 at K = 5) in the same tensor; the compressors' fp32 rows at ratio 4 (two windows of the head
# width) and 128, and the indexer compressor's (two of its 128); and the indexer's entries. Last, the ratio-4 rows of
# a head width of 576, which bf16 configurations admit: 1,152 values, a second block of 1,024 masked past the row's end
STATE_WRITES: Final = (
    pytest.param(torch.bfloat16, 512, 0, id="window-ring"),
    pytest.param(torch.bfloat16, 512, 134, id="entries-after-the-ring"),
    pytest.param(torch.float32, 1024, 0, id="compressor-rows-ratio-4"),
    pytest.param(torch.float32, 512, 0, id="compressor-rows-ratio-128"),
    pytest.param(torch.float32, 256, 0, id="indexer-compressor-rows"),
    pytest.param(torch.bfloat16, 128, 0, id="indexer-entries"),
    pytest.param(torch.float32, 1152, 0, id="two-blocks-at-head-width-576"),
)
# units: rows of the written part; a write of up to 32 rows starting near the last wraps into the first, as a ring's,
# and one more row that no index names follows them, so a store past a row's end lands in the compared tensor
STATE_ROWS: Final = 40


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.assertion("MARGIN-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("rows", [1, 4, 6, 32], ids=lambda rows: f"rows-{rows}")
@pytest.mark.parametrize(("dtype", "width", "offset"), STATE_WRITES)
def test_a_state_write_on_the_gpu_leaves_the_tensor_as_index_copy_does(dtype, width, offset, rows):
    """A frame's rows written into a state tensor on the GPU (`kernels.scatter_rows`, one Triton launch) leave the
    whole tensor bit for bit as torch's `index_copy_` on the CPU leaves it, at each state write's dtype and width and
    at 1 (decode), 4 and 6 (K + 1 at K = 3 and 5) and 32 rows, with indices that wrap past the last row, from the
    second half of each row of a joined tensor, as a compressor's scores are the second half of its one product's
    columns (`compressor.projections`). A row stored at another index, a row left unwritten, a value taken from
    another row, a view's offset dropped, a source row read at its width rather than its stride, a column or a block
    left unwritten and a store past a row's end each change the tensor. A copy rounds nothing, so its error against an
    fp64 oracle is 0, which this exact check holds at every row count for MARGIN-1, and a second write over a fresh
    copy of the state leaves the same bits (REPEAT-1)."""
    generator = torch.Generator().manual_seed(rows)
    state = torch.randn(1, offset + STATE_ROWS + 1, width, generator=generator).to(dtype)
    joined = torch.randn(1, rows, 2 * width, generator=generator).to(dtype)
    index = (torch.arange(rows) + STATE_ROWS - rows // 2 - 1) % STATE_ROWS
    expected, actual, repeated = state.clone(), state.to(CUDA), state.to(CUDA)
    expected[:, offset:].index_copy_(1, index, joined[..., width:])
    kernels.scatter_rows(actual[:, offset:], index.to(CUDA), joined.to(CUDA)[..., width:])
    kernels.scatter_rows(repeated[:, offset:], index.to(CUDA), joined.to(CUDA)[..., width:])
    assert first_difference(actual.cpu(), expected) is None
    assert first_difference(repeated.cpu(), expected) is None


# why: on the RTX PRO 6000's 101,376 B a block, the most heads of 512 whose declared shared memory fits (16, 100,352
# B) and the tiny model's heads (4 of 128, padded to 16); and past it, 32 heads of 512, the next 16-row step (135,168
# B), and V4 Flash's and V4 Pro's heads (64 and 128 of 512, 204,800 and 344,064 B), which don't fit
FITTING_SHAPES: Final = (
    pytest.param(16, 512, id="16-heads-of-512-the-most-that-fit"),
    pytest.param(TINY.n_heads, TINY.head_dim, id="the-tiny-models-4-heads-of-128"),
)
REFUSED_SHAPES: Final = (
    pytest.param(32, FLASH_0731.head_dim, id="32-heads-of-512-the-next-16-row-step"),
    pytest.param(FLASH_0731.n_heads, FLASH_0731.head_dim, id="v4-flash-64-heads-of-512"),
    pytest.param(PRO_0813.n_heads, PRO_0813.head_dim, id="v4-pro-128-heads-of-512"),
)
SM_120_SHARED_BYTES: Final = 101_376


@pytest.mark.assertion("KERNEL-2")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(("heads", "head_dim"), FITTING_SHAPES)
def test_deepseeks_sparse_attention_runs_at_a_shape_whose_declared_shared_memory_fits(heads, head_dim):
    """At the most heads of 512 whose shared memory, as DeepSeek's kernel.py declares it, fits an sm_120 block (16
    heads, 100,352 B of 101,376), and at the tiny model's 4 heads of 128, the engine's sparse attention runs DeepSeek's
    kernel and agrees with the CPU reference within KERNEL-1's bar. A count that admits a shape the kernel can't start
    at fails the launch at 16 heads, where the count leaves 1,024 B; one that refused it fails the call."""
    assert torch.cuda.get_device_properties(CUDA).shared_memory_per_block_optin == SM_120_SHARED_BYTES
    generator = torch.Generator().manual_seed(heads)
    operands = sparse_operands(
        lambda *shape: torch.randn(*shape, generator=generator), generator, 6, heads=heads, head_dim=head_dim
    )
    query, cache, sink, lanes = operands
    expected = kernels.sparse_attention(query, cache, sink, lanes, head_dim**-0.5)
    query, cache, sink, lanes = (operand.to(CUDA) for operand in operands)
    actual = kernels.sparse_attention(query, cache, sink, lanes, head_dim**-0.5)
    _, error, cosine = compare(actual.cpu(), expected)
    assert error <= REL_ERR_MAX, (error, cosine)
    assert cosine >= COSINE_MIN, (error, cosine)


@pytest.mark.assertion("KERNEL-2")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(("heads", "head_dim"), REFUSED_SHAPES)
def test_deepseeks_sparse_attention_is_refused_where_its_shared_memory_outgrows_the_block(heads, head_dim):
    """At 32 heads of 512, the next 16-row step past the 16 that fit (135,168 B counted, where a launch at 32 heads
    failed asking 104,448), and at V4 Flash's 64 and V4 Pro's 128 heads of 512 on the RTX PRO 6000, where DeepSeek's
    kernel declares more shared memory than a block holds, the engine's sparse attention is refused before any
    launch, by a message that names the fp8 state the model's stages attend over instead. A count without kv_shared
    would admit 32 heads; a refusal that came from the launch would leave a tilelang error with no fix in it."""
    generator = torch.Generator().manual_seed(heads)
    operands = sparse_operands(
        lambda *shape: torch.randn(*shape, generator=generator), generator, 1, heads=heads, head_dim=head_dim
    )
    query, cache, sink, lanes = (operand.to(CUDA) for operand in operands)
    with pytest.raises(tilelang_v4.SharedMemoryError, match=r"^refused: .* name the model in FP8_ATTENTION_STATE"):
        kernels.sparse_attention(query, cache, sink, lanes, head_dim**-0.5)


# units: scores 1 to 128 a served-read case gives each row, which bf16 holds exactly
RISING_SCORES: Final = 128


def served_reads(config: V4Config) -> tuple[int, ...]:
    """Each read the indexer of `config` takes over the context it serves (`variants.keys`), narrowest first: 1,024
    to 65,536 entries at V4 Flash's and V4 Pro's 262,144 positions. A read past the indexer's k runs its top-k."""
    layer = config.compress_ratios.index(OVERLAP_RATIO)
    return tuple(sorted({each.read_width for each in keys(layer_plan(config, layer))}))


def zeros_tied_at_a_read(read: int, k: int) -> tuple[Tensor, int, list[list[list[int]]]]:
    """An indexer case of two rows of `read` bf16 scores floored at 0, its top `k` and the picks by hand. Row r holds
    scores 1 to 128 rising with the entry and ending at entry read - 128 r - 1, and 0 everywhere else, so its top k is
    those entries by score descending, from read - 128 r - 1 down, then the zeros tied at the k-th place from entry 0
    up. A sort that sees only a narrower read misses the rising scores at the read's end."""
    scores = torch.zeros(1, 2, read, dtype=torch.bfloat16)
    chosen: list[list[int]] = []
    for row in range(2):
        last = read - RISING_SCORES * row - 1
        scores[0, row, last - RISING_SCORES + 1 : last + 1] = torch.arange(1, RISING_SCORES + 1)
        chosen.append([*range(last, last - RISING_SCORES, -1), *range(k - RISING_SCORES)])
    return scores, k, [chosen]


@pytest.mark.assertion("TOPK-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("scores", "k", "chosen"),
    [
        pytest.param(
            torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]]),
            2,
            [[1, 3]],
            id="the-gate-four-experts-tied-for-two-places",
        ),
        pytest.param(
            torch.tensor([[[0, 3, 0, 0, 5, 0, 1, 0, 0, 4, 2, 0]]], dtype=torch.bfloat16),
            8,
            [[[4, 9, 1, 10, 6, 0, 2, 3]]],
            id="the-indexer-seven-zero-scores-tied-at-the-kth-place",
        ),
        *(
            pytest.param(
                *zeros_tied_at_a_read(read, config.index_topk),
                id=f"the-indexer-{name}-top-{config.index_topk}-of-{read}-zeros-tied-at-the-kth-place",
            )
            for name, config in (("flash", FLASH_0731), ("pro", PRO_0813))
            for read in served_reads(config)
            if read > config.index_topk
        ),
    ],
)
def test_tied_scores_on_the_gpu_are_ordered_by_index_also_at_the_kth_place(scores, k, chosen):
    """On the GPU, as on the CPU, tied scores at the k-th place and before it come out by index ascending after the
    higher scores, in a gate's shape (8 experts, top 2) and the indexer's (bf16 scores floored at 0, top 8, and V4
    Flash's top 512 and V4 Pro's 1,024 at each read past k the served context gives, up to 65,536 entries, where
    torch's sort changes kernel with the width). A GPU sort whose tie order depends on the width or the thread count
    would pick other experts or compressed entries than the CPU and the oracle, so a row would depend on the device. A
    second call picks the same indices in the same order (REPEAT-1): a released top-k that writes each pick where its
    atomics land changes its order when two calls land differently."""
    first, second = (kernels.ordered_topk(scores.to(CUDA), k).tolist() for _ in range(2))
    assert (first, second) == (chosen, chosen)


SGLANG_QUANT: Final = "sglang.per_token_group_quant.per_token_group_quant_flat_kernel"
DEEPSEEK_QUANT: Final = "deepseek_v4.kernel.act_quant"
# why: the part of each quantiser's CUDA function name the profiler records, SGLang's template and the function
# tilelang emits for DeepSeek's `act_quant_kernel_` (`act_quant_kernel__kernel`)
QUANT_FUNCTIONS: Final = {SGLANG_QUANT: "per_token_group_quant_flat_kernel", DEEPSEEK_QUANT: "act_quant_kernel"}
# why: the input widths of V4 Flash's and V4 Pro's quantised projections: the model width, the query latent, an
# expert's width, the grouped output latent and DSpark's three taps
QUANT_WIDTHS: Final = (4096, 1024, 2048, 8192, 12288, 7168, 1536, 3072, 16384, 21504)
# why: a frame's widths, 1 (decode), 4 and 6 (K + 1 at K = 3 and 5) and 32 (a prompt chunk)
FRAME_ROWS: Final = (1, 4, 6, 32)


def quantise(x: Tensor) -> tuple[Tensor, Tensor]:
    """x quantised by V4's own call, as its projections and routed experts quantise their input: groups of 128 under
    power-of-two e8m0 scales, by SGLang's quantiser wherever it serves."""
    return quantise_activations(x, round_scale=True, scale_dtype=E8M0)


def quantise_without_opt_in(x: Tensor) -> tuple[Tensor, Tensor]:
    """x quantised as a caller that doesn't ask for SGLang's quantiser quantises it, MiMo's projections among them."""
    return kernels.fp8_quant(x, FP8_BLOCK, round_scale=True, scale_dtype=E8M0)


def quant_rows(rows: int, width: int, seed: int) -> Tensor:
    """bf16 rows [rows, width] on the CPU, each row's first group 1e-6 of a normal draw and its second zero, so both
    take V4's amax floor of 1e-4, the vendored kernel's one change from SGLang."""
    x = torch.randn(rows, width, generator=torch.Generator().manual_seed(seed))
    x[:, :FP8_BLOCK] *= 1e-6
    x[:, FP8_BLOCK : 2 * FP8_BLOCK] = 0.0
    return x.bfloat16()


def launched_quantiser(width: int, call: Callable[[Tensor], tuple[Tensor, Tensor]] = quantise) -> str:
    """The quantiser `call` launches on the GPU over a row of `width` values, by the name a binding gives it; a profile
    that holds neither quantiser or both fails."""
    x = quant_rows(1, width, seed=width).to(CUDA)
    # why: the first call compiles the kernel, whose build launches nothing the profile should see
    call(x)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiled:
        call(x)
        torch.cuda.synchronize(CUDA)
    # why: the profiler names a CUDA kernel by its demangled function, which holds the quantiser's function name
    names = [event.name for event in profiled.events() or ()]
    (launched,) = [kernel for kernel, function in QUANT_FUNCTIONS.items() if any(function in name for name in names)]
    return launched


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        pytest.param(
            FLASH_0731,
            {f"width={width}": SGLANG_QUANT for width in (1024, 2048, 4096, 8192, 12288)},
            id="flash",
        ),
        pytest.param(
            PRO_0813,
            {f"width={width}": SGLANG_QUANT for width in (1536, 3072, 7168, 16384, 21504)},
            id="pro",
        ),
        pytest.param(
            TINY_QUANTISED,
            {f"width={width},unaligned-width": DEEPSEEK_QUANT for width in (128, 256, 768)},
            id="tiny-quantised",
        ),
    ],
)
def test_a_stage_names_and_launches_sglangs_quantiser_at_each_quantised_width_a_multiple_of_512(config, expected):
    """A V4 stage binds SGLang's group quantiser at every input width of its quantised projections, and DeepSeek's
    kernel at a width that isn't a multiple of 512, which the aligned kernel can't store, and V4's quantisation at each
    width launches the kernel its binding names. A width missing from the stage's derivation would build the kernel on
    a request and leave it out of the stage's report, and a binding whose width rule drifted from the call's would
    name a kernel other than the one that runs."""
    widths = sorted(quantised_input_widths(config))
    bindings = kernels.bind_fp8_quant(widths, CUDA)
    assert {binding.config: binding.kernel for binding in bindings} == expected
    launched = {binding.config: launched_quantiser(width) for binding, width in zip(bindings, widths, strict=True)}
    assert launched == expected
    assert {binding.operator for binding in bindings} == {"fp8_quant"}


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
def test_a_quantisation_that_doesnt_ask_for_sglangs_quantiser_runs_deepseeks_at_a_width_it_serves():
    """A caller that doesn't ask for SGLang's quantiser, MiMo's projections among them, runs DeepSeek's kernel at V4
    Flash's model width, where V4's call runs SGLang's, since the released kernel serves only the callers whose input
    widths its bake-off ran. A default that asked for it, or a dispatch that skipped the ask, would run SGLang's."""
    assert launched_quantiser(4096, quantise_without_opt_in) == DEEPSEEK_QUANT


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("rows", FRAME_ROWS, ids=[f"rows-{rows}" for rows in FRAME_ROWS])
@pytest.mark.parametrize("width", QUANT_WIDTHS, ids=[f"width-{width}" for width in QUANT_WIDTHS])
def test_sglangs_quantiser_keeps_the_quantisers_rule_at_each_v4_width(width, rows):
    """At every input width of V4 Flash's and V4 Pro's quantised projections and every frame width, the quantiser's
    values and e8m0 scales keep `act_quant`'s rule against the fp64 input (`kernel_cases.ACT_QUANT_RULE`), groups under
    V4's amax floor of 1e-4 among them. A kernel built with SGLang's floor of 1e-10 writes other scales for those
    groups, which break the rule."""
    x = quant_rows(rows, width, seed=width + rows)
    outputs = tuple(tensor.cpu() for tensor in quantise(x.to(CUDA)))
    assert kernel_cases.ACT_QUANT_RULE((x,), outputs, ()) is None


@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
def test_sglangs_quantiser_replayed_from_a_cuda_graph_quantises_the_new_input():
    """The quantiser, launched with programmatic dependent launch on torch's stream, captured in a CUDA graph after the
    kernel that writes its input, and replayed over a new input, writes the bits an eager call writes for that input
    (REPEAT-1). A launch on another stream than the capturing one fails the capture or runs outside the graph, which
    the replay then leaves unwritten. The kernel's wait on the kernel before it, ahead of its every load and store, is
    in the vendored bytes VENDOR-1 pins; torch's kernels don't let a dependent start early, so this case doesn't reach
    that wait."""
    rows, width = 6, 4096
    first, second = quant_rows(rows, width, seed=1), quant_rows(rows, width, seed=2)
    static = first.to(CUDA)
    quantise(static * 2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        values, scales = quantise(static * 2)
    static.copy_(second.to(CUDA))
    graph.replay()
    expected_values, expected_scales = quantise(second.to(CUDA) * 2)
    assert first_difference(values.cpu(), expected_values.cpu()) is None
    assert first_difference(scales.cpu(), expected_scales.cpu()) is None


TINY_GEMM: Final = "sglang.tiny_gemm.tiny_n_gemm_kernel"
CUBLAS: Final = "torch.mm bf16 to fp32 on cuBLAS"
ROUTER: Final = "sglang.moe_fused_gate._router_triton_kernel"
OURS_GATE: Final = "torch fp32 linear, sqrt(softplus) and ordered_topk"
# why: the part of each gate kernel's CUDA function name the profiler records: SGLang's tiny GEMM template, its Triton
# router, and torch's softplus, which only the fp32 product's path launches
GATE_FUNCTIONS: Final = {
    TINY_GEMM: "tiny_n_gemm_kernel",
    ROUTER: "_router_triton_kernel",
    OURS_GATE: "softplus_kernel",
}
# why: about three times the rounding of a 7,168-term fp32 dot product (sqrt(7,168) x 2^-24, 5e-6), V4 Pro's gate, so
# two experts whose fp64 biased scores sit this close may rank either way; the bake-off's near-tie rule
NEAR_TIE: Final = 2.0**-16


def gate_operands(config: V4Config, rows: int) -> tuple[Tensor, Tensor, Tensor]:
    """A stage's bf16 rows [rows, dim] on the GPU, the gate's weight as the checkpoint stores it, bf16 at the scale
    that gives unit-variance logits, and its fp32 bias, as the bake-off drew them."""
    generator = torch.Generator(device=CUDA).manual_seed(rows)
    x = torch.randn(rows, config.dim, generator=generator, device=CUDA).bfloat16()
    weight = torch.randn(config.n_routed_experts, config.dim, generator=generator, device=CUDA) * config.dim**-0.5
    bias = torch.randn(config.n_routed_experts, generator=generator, device=CUDA) * 0.01
    return x, weight.bfloat16(), bias


def gate_scores(x: Tensor, weight: Tensor) -> Tensor:
    """sqrt(softplus(x weight^T)) in fp64, softplus as max(z, 0) + log1p(exp(-|z|)), exact where torch's switches to z
    past 20."""
    z = x.double() @ weight.double().t()
    return (z.clamp_min(0) + torch.log1p(torch.exp(-z.abs()))).sqrt()


def gate(config: V4Config, layer: int, x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
    """Layer `layer`'s gate over x as a stage builds and calls it (`moe.gate_weight`, `moe.route`): a learned layer's
    with its bias, a hash-routed layer's from a table that gives every row the first top-k experts."""
    hashed = layer < config.n_hash_layers
    rows, topk = x.size(0), config.n_activated_experts
    table = torch.arange(topk, dtype=torch.int32, device=CUDA).repeat(rows, 1)
    return route(
        x,
        gate_weight(weight, config, layer),
        bias=None if hashed else bias,
        expert_ids=table if hashed else None,
        token_ids=torch.arange(rows, device=CUDA),
        topk=topk,
        route_scale=config.route_scale,
    )


def assert_routed_as_the_oracle(
    config: V4Config, x: Tensor, weight: Tensor, bias: Tensor, weights: Tensor, picks: Tensor
) -> None:
    """Asserts that a learned gate over x picked distinct experts, each with an fp64 biased score no lower than the
    oracle's sixth less the near-tie allowance, and weighted them within KERNEL-1's bar of the fp64 weights at those
    picks."""
    picks = picks.long()
    scores = gate_scores(x, weight)
    biased = scores + bias.double()
    sixth = biased.topk(config.n_activated_experts, dim=-1).values[:, -1:]
    chosen = scores.gather(1, picks)
    _, error, cosine = compare(weights, chosen / chosen.sum(dim=-1, keepdim=True) * config.route_scale)
    assert bool(picks.sort(dim=-1).values.diff(dim=-1).ne(0).all())
    assert bool((biased.gather(1, picks) >= sixth - NEAR_TIE * sixth.abs()).all())
    assert error <= REL_ERR_MAX
    assert cosine >= COSINE_MIN


def launched_gate(config: V4Config, layer: int, rows: int) -> set[str]:
    """The gate kernels layer `layer`'s gate launches over `rows` rows, by the names a binding gives them."""
    x, weight, bias = gate_operands(config, rows)
    # why: the first call compiles the kernels, whose builds launch nothing the profile should see
    gate(config, layer, x, weight, bias)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiled:
        gate(config, layer, x, weight, bias)
        torch.cuda.synchronize(CUDA)
    names = [event.name for event in profiled.events() or ()]
    return {kernel for kernel, function in GATE_FUNCTIONS.items() if any(function in name for name in names)}


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        pytest.param(
            FLASH_0731,
            {
                "experts=256,width=4096,topk=6,rows=1-16,n_split=2": TINY_GEMM,
                "experts=256,width=4096,topk=6,rows=17-": CUBLAS,
                "experts=256,width=4096,topk=6": ROUTER,
            },
            id="flash",
        ),
        pytest.param(
            PRO_0813,
            {
                "experts=384,width=7168,topk=6,rows=1-16,n_split=3": TINY_GEMM,
                "experts=384,width=7168,topk=6,rows=17-": CUBLAS,
                "experts=384,width=7168,topk=6": ROUTER,
            },
            id="pro",
        ),
        pytest.param(TINY, {"experts=16,width=256,topk=6,unmeasured-shape": OURS_GATE}, id="tiny"),
    ],
)
def test_a_stage_names_sglangs_gate_at_v4s_gate_shapes_and_ours_at_others(config, expected):
    """A V4 stage on the RTX PRO 6000 binds SGLang's tiny GEMM up to 16 rows, cuBLAS above and SGLang's router at V4
    Flash's and V4 Pro's gate shapes, the tiny GEMM's blocks each computing 2 and 3 experts, the fewest that fit 256
    and 384 experts in one wave of the card's 188 multiprocessors, and names the fp32 product at a shape the bake-off
    didn't measure. A shape rule that drifted from the gate's call would name a kernel other than the one that runs,
    and a split from another device's multiprocessor count would run the tiny GEMM in two waves."""
    bindings = kernels.bind_router_gate(config.n_routed_experts, config.dim, config.n_activated_experts, CUDA)
    assert {binding.config: binding.kernel for binding in bindings} == expected
    assert {binding.operator for binding in bindings} == {"router_gate"}


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("config", "layer", "rows", "expected"),
    [
        pytest.param(FLASH_0731, 3, 1, {TINY_GEMM, ROUTER}, id="flash-learned-rows-1"),
        pytest.param(FLASH_0731, 3, 16, {TINY_GEMM, ROUTER}, id="flash-learned-rows-16"),
        pytest.param(FLASH_0731, 3, 17, {ROUTER}, id="flash-learned-rows-17"),
        pytest.param(PRO_0813, 3, 6, {TINY_GEMM, ROUTER}, id="pro-learned-rows-6"),
        pytest.param(PRO_0813, 3, 32, {ROUTER}, id="pro-learned-rows-32"),
        pytest.param(FLASH_0731, 0, 6, {OURS_GATE}, id="flash-hash-routed-rows-6"),
        pytest.param(TINY, 3, 6, {OURS_GATE}, id="tiny-learned-rows-6"),
    ],
)
def test_a_gate_launches_the_kernels_its_binding_names_for_its_layer_and_rows(config, layer, rows, expected):
    """A learned layer's gate at V4 Flash's or V4 Pro's shape launches SGLang's tiny GEMM and router up to 16 rows and
    the router without the tiny GEMM above, and a hash-routed layer's gate, or a learned one at a shape the bake-off
    didn't measure, launches the fp32 product's softplus and neither of SGLang's kernels. The profile doesn't tell
    cuBLAS's product apart by name, so above 16 rows it shows only that the tiny GEMM stays out. A load that kept every
    gate in fp32 would leave SGLang's kernels unlaunched under their bindings, a dispatch that ignored the row bound
    would hand the tiny GEMM more rows than it was built for, and a hash-routed layer sent to the router would rank
    experts its table doesn't name."""
    assert launched_gate(config, layer, rows) == expected


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("rows", FRAME_ROWS, ids=[f"rows-{rows}" for rows in FRAME_ROWS])
@pytest.mark.parametrize("config", [FLASH_0731, PRO_0813], ids=["flash", "pro"])
def test_a_learned_gate_picks_the_oracles_experts_and_weights_them_within_the_bar(config, rows):
    """A learned layer's gate as a stage loads and calls it, at V4 Flash's and V4 Pro's shapes and at 1 (decode), 4
    and 6 (K + 1 at K = 3 and 5) and 32 rows, picks distinct experts, each with an fp64 biased score no lower than the
    oracle's sixth less the near-tie allowance, and weights them within a relative error of 0.02 and a cosine of
    0.9999 of the fp64 weights at those picks. A logit read from another expert's or another row's weight, a softplus
    without its root, or a missing renormalisation or scale picks an expert below the sixth or moves the weights past
    the bar; a near tie that ranks another expert first is no error. The bias drawn here is too small to move the
    weights past this bar if it were added to them, so MARGIN-1's gate case (`test_frame_margins.py`) catches that."""
    x, weight, bias = gate_operands(config, rows)
    weights, picks = gate(config, config.n_hash_layers, x, weight, bias)
    assert_routed_as_the_oracle(config, x, weight, bias, weights, picks)


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("rows", [6, 32], ids=["rows-6-tiny-gemm", "rows-32-cublas"])
def test_a_learned_gate_replayed_from_a_cuda_graph_routes_the_new_rows(rows):
    """V4 Flash's learned gate as a stage calls it, captured in a CUDA graph after the kernel that writes its rows and
    replayed over new rows, at 6 rows (the tiny GEMM) and 32 (cuBLAS), picks the oracle's experts for the new rows and
    weights them within the bar, as a stage's replayed step routes. A launch on another stream than the capturing one,
    or a kernel that reads or writes anything but the captured buffers, leaves the first rows' routing in the replay's
    outputs, whose picks fall below the new rows' sixth."""
    config = FLASH_0731
    first, weight, bias = gate_operands(config, rows)
    generator = torch.Generator(device=CUDA).manual_seed(rows + 1)
    second = torch.randn(rows, config.dim, generator=generator, device=CUDA).bfloat16()
    static = first.clone()
    gate(config, config.n_hash_layers, static * 2, weight, bias)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, picks = gate(config, config.n_hash_layers, static * 2, weight, bias)
    static.copy_(second)
    graph.replay()
    assert_routed_as_the_oracle(config, second * 2, weight, bias, weights, picks)


# why: the projections of each pair V4 runs as one fp8 GEMM (`weights.GEMM_PAIRS`), in a stage's first layer; the
# compressors' bf16 pairs, which the load joins too, run `compressor.projections` and are held above
JOINED_NAMES: Final = tuple(tuple(f"layers.0.{module}{name}" for name in pair) for module, pair in GEMM_PAIRS)
# why: the part of the CUDA function name the profiler records for DeepSeek's fp8 GEMM, which tilelang emits for
# `fp8_gemm_kernel_` (`fp8_gemm_kernel__kernel`)
FP8_GEMM_FUNCTION: Final = "fp8_gemm_kernel"
# units: drafts a frame verifies, V4's K = 5, so a verify frame holds 6 rows
DRAFT_LENGTH: Final = 5


def joined_and_alone(config: V4Config, x: Tensor) -> tuple[list[Tensor], list[Tensor]]:
    """Each projection of each joined pair over x [1, s, dim], on seeded weights, twice on the GPU and copied to the
    CPU: from the pair run as one (`linear.load_joined`), then from its rows of the pair alone (`Joined.part`, as
    DSpark projects a committed tap); and, for each, the projection alone on the CPU reference, as DeepSeek runs it."""
    on_gpu, on_cpu = DrawnOnce(config=config, device=CUDA), DrawnOnce(config=config, device=CPU)
    pairs = [load_joined(config, on_gpu, names, deep_gemm=False) for names in JOINED_NAMES]
    joined = [to_cpu(output) for pair in pairs for output in pair.forward(x.to(CUDA))]
    parts = [to_cpu(pair.part(index).forward(x.to(CUDA))) for pair in pairs for index in range(len(pair.widths))]
    alone = [load_linear(config, on_cpu, name, deep_gemm=False).forward(x) for names in JOINED_NAMES for name in names]
    return joined + parts, alone + alone


def launches(call: Callable[[], object]) -> list[str]:
    """The CUDA function name of each kernel `call` launches on the GPU, by the profiler's record."""
    # why: the first call compiles each kernel, whose build launches nothing the profile should see
    call()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiled:
        call()
        torch.cuda.synchronize(CUDA)
    return [event.name for event in profiled.events() or () if event.device_type == torch.profiler.DeviceType.CUDA]


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("rows", FRAME_ROWS, ids=[f"rows-{rows}" for rows in FRAME_ROWS])
@pytest.mark.parametrize("config", [FLASH_0731, PRO_0813], ids=["flash", "pro"])
def test_each_projection_of_a_joined_pair_on_the_gpu_matches_the_projection_alone_on_the_cpu(config, rows):
    """Each output of a pair of projections V4 runs as one GEMM, the attention's query and key-value latents and the
    shared expert's w1 and w3, agrees on the GPU with that projection alone on the CPU reference within a relative
    error of 0.02 and a cosine of 0.9999, at V4 Flash's and V4 Pro's shapes and every frame width, and so does each
    projection run through its rows of the pair alone. Scales joined out of step with their weights' rows, a split at
    other widths or in another order, or a part that slices fewer scale rows than its weight's blocks (the key-value
    has four at these shapes, one in the tiny ones) gives another projection's outputs or another shape and fails."""
    x = torch.randn(1, rows, config.dim, generator=torch.Generator().manual_seed(rows)).bfloat16()
    _, error, cosine = worst(*joined_and_alone(config, x))
    assert error <= REL_ERR_MAX, (error, cosine)
    assert cosine >= COSINE_MIN, (error, cosine)


def attention_frames(config: V4Config, layer: int, start: int, backend: CudaBackend) -> Callable[[Tensor], Tensor]:
    """A call that runs layer `layer`'s attention of `config` on seeded weights on the GPU, built as a stage builds it
    (`model.attentions`), over a verify frame x [1, K + 1, dim] at positions `start` to `start` + K on a fresh state,
    fp8 wherever the model's shape fits one (`state.holds_fp8_state`), as V4 Flash's and V4 Pro's stages hold it, and
    gives its output."""
    (attention,) = attentions(
        config, DrawnOnce(config=config, device=CUDA), range(layer, layer + 1), CUDA, deep_gemm=False
    )
    plan = layer_plan(config, layer)
    positions = range(start, start + DRAFT_LENGTH + 1)
    keys = [key(plan, position) for position in positions]

    def run(x: Tensor) -> Tensor:
        fp8 = holds_fp8_state(config, CUDA, switch=True)
        state = allocate_layer(config, layer, DRAFT_LENGTH, backend.alloc, prompt_chunk=1, fp8=fp8)
        frame_index = FrameIndex(config, [(plan, attention.rope)], DRAFT_LENGTH + 1, backend.alloc)
        device_positions = torch.tensor(positions, device=CUDA)
        frame_index.write(device_positions, {plan: keys})
        index = frame_index.layer(plan, keys, device_positions)
        return attention.forward(x, index, state, keys, backend.side_streams())

    return run


def frame(config: V4Config, seed: int) -> Tensor:
    """A verify frame's seeded bf16 rows [1, K + 1, dim] on the GPU."""
    generator = torch.Generator(device=CUDA).manual_seed(seed)
    return torch.randn(1, DRAFT_LENGTH + 1, config.dim, generator=generator, device=CUDA).bfloat16()


@pytest.mark.assertion("KERNEL-1")
def test_v4_attention_quantises_its_input_once_and_runs_one_gemm_for_both_latents(backend):
    """V4 Flash's attention over a verify frame launches three fp8 GEMMs and three of SGLang's quantisations, one each
    for `wq_a` with `wkv`, for `wq_b` and for `wo_b`, by the profiler's record. An attention that projects its input to
    the two latents apart again launches four of each."""
    run, x = attention_frames(FLASH_0731, 0, 0, backend), frame(FLASH_0731, 0)
    names = launches(lambda: run(x))
    assert sum(FP8_GEMM_FUNCTION in name for name in names) == 3, names
    assert sum(QUANT_FUNCTIONS[SGLANG_QUANT] in name for name in names) == 3, names


NORM_KERNEL: Final = "vllm.fused_qk_rmsnorm.fused_q_kv_rmsnorm_kernel"
INSERT_KERNEL: Final = "vllm.fused_deepseek_v4_qnorm_rope_kv_insert_kernel.fusedDeepseekV4FullCacheKernel"
QUANT_INSERT_KERNEL: Final = (
    "vllm.fused_deepseek_v4_qnorm_rope_kv_insert_kernel.fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel"
)
OURS_ATTENTION: Final = "rms_norm, unit_rms, rotary and scatter_rows"
# why: the part of the CUDA function name the profiler records for each kernel that can take an attention's latents
# to its ring: vLLM's Triton norm, vLLM's CUDA kernels (templates in the namespace `vllm`) for a bf16 ring and for an
# fp8 one, and the engine's Triton row scatter, which writes the ring on the engine's path
ATTENTION_FUNCTIONS: Final = {
    "vllm-norms": "fused_q_kv_rmsnorm_kernel",
    "vllm-insert": "fusedDeepseekV4FullCacheKernel",
    "vllm-quant-insert": "fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel",
    "ring-scatter": "scatter_rows",
}


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("config", "bf16_ring", "fp8_ring", "expected"),
    [
        pytest.param(
            FLASH_0731,
            True,
            False,
            {
                (NORM_KERNEL, "q_width=1024,heads=64,head_dim=512,rope_dim=64,pdl=off"),
                (INSERT_KERNEL, "q_width=1024,heads=64,head_dim=512,rope_dim=64,pdl=off"),
            },
            id="flash",
        ),
        pytest.param(
            PRO_0813,
            True,
            False,
            {
                (NORM_KERNEL, "q_width=1536,heads=128,head_dim=512,rope_dim=64,pdl=off"),
                (INSERT_KERNEL, "q_width=1536,heads=128,head_dim=512,rope_dim=64,pdl=off"),
            },
            id="pro",
        ),
        pytest.param(
            FLASH_0731,
            False,
            True,
            {
                (NORM_KERNEL, "q_width=1024,heads=64,head_dim=512,rope_dim=64,pdl=off"),
                (QUANT_INSERT_KERNEL, "q_width=1024,heads=64,head_dim=512,rope_dim=64,pdl=off"),
            },
            id="flash-fp8-states",
        ),
        pytest.param(
            PRO_0813,
            False,
            True,
            {
                (NORM_KERNEL, "q_width=1536,heads=128,head_dim=512,rope_dim=64,pdl=off"),
                (QUANT_INSERT_KERNEL, "q_width=1536,heads=128,head_dim=512,rope_dim=64,pdl=off"),
            },
            id="pro-fp8-states",
        ),
        pytest.param(
            TINY,
            True,
            False,
            {(OURS_ATTENTION, "q_width=64,heads=4,head_dim=128,rope_dim=64,unmeasured-shape")},
            id="tiny",
        ),
    ],
)
def test_a_stage_names_vllms_attention_kernels_at_v4s_shapes_and_ours_at_others(config, bf16_ring, fp8_ring, expected):
    """A V4 stage on the RTX PRO 6000 binds vLLM's norm and its rotation and ring insert, each with programmatic
    dependent launch off, at V4 Flash's and V4 Pro's attention shapes, and names the engine's path at a shape the
    bake-off didn't measure. Where the model's layers hold an fp8 attention state it names vLLM's quantising insert
    alone, as on V4 Flash's and V4 Pro's stages, and where they keep a bf16 ring the bf16 insert alone. The names are
    the model's, since a plugin binds a model's kernels and not a stage's. A shape rule that drifted from the
    attention's, or an insert named for a ring form the model's layers don't hold, would name kernels other than the
    ones the model's layers run, and a binding that left PDL on would run vLLM's kernels unordered against the launch
    before them."""
    shape = (config.q_lora_rank, config.n_heads, config.head_dim, config.rope_head_dim)
    bindings = kernels.bind_norm_rope_insert(*shape, CUDA, bf16_ring=bf16_ring, fp8_ring=fp8_ring)
    assert {(binding.kernel, binding.config) for binding in bindings} == expected
    assert {binding.operator for binding in bindings} == {"attention_norm_rope_insert"}


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        pytest.param(
            FLASH_0731,
            {"vllm-norms": 1, "vllm-insert": 0, "vllm-quant-insert": 1, "ring-scatter": 0},
            id="flash",
        ),
        pytest.param(TINY, {"vllm-norms": 0, "vllm-insert": 0, "vllm-quant-insert": 0, "ring-scatter": 1}, id="tiny"),
    ],
)
def test_v4_attention_launches_vllms_norms_and_ring_insert_where_they_serve(backend, config, expected):
    """V4's first attention, a window-only layer, built as a stage builds it, launches vLLM's norm and its quantising
    rotation and ring insert once each over a verify frame at V4 Flash's shape, over the fp8 state its stage holds, and
    no row scatter, and at the tiny V4's shape the engine's row scatter once and none of vLLM's, by the profiler's
    record. A stage that built its attention without vLLM's rotary table, or an attention that kept the engine's path
    where vLLM's serves, launches the scatter at V4 Flash's shape; one that took vLLM's path at a shape it can't run
    fails there; a window-only layer left on a bf16 ring launches the bf16 insert."""
    run, x = attention_frames(config, 0, 0, backend), frame(config, 0)
    names = launches(lambda: run(x))
    counts = {label: sum(function in name for name in names) for label, function in ATTENTION_FUNCTIONS.items()}
    assert counts == expected, names


# why: the part of the CUDA function name torch's sort along a dimension records for each of its in-place key-value
# kernels (bitonic, warp-merge and radix), which the top-k's stable sort (`reference.ordered_topk`) launches and
# nothing else in V4's attention does; a bare "sort" also matches SGLang's quantiser, whose name holds
# `SortedQuantKernelParams`
SORT_FUNCTION: Final = "SortKVInPlace"


@pytest.mark.assertion("INDEXER-1")
@pytest.mark.parametrize(
    ("config", "start", "expected"),
    [
        pytest.param(PRO_0813, 4000, (3, False), id="pro-from-4000-reads-1024-of-k-1024"),
        pytest.param(PRO_0813, 4100, (4, True), id="pro-from-4100-reads-2048"),
        pytest.param(FLASH_0731, 4000, (4, True), id="flash-from-4000-reads-1024-of-k-512"),
    ],
)
def test_an_indexer_whose_read_fits_in_its_picks_launches_no_query_projection_or_top_k(
    backend, config, start, expected
):
    """V4's ratio-4 attention over a verify frame launches three fp8 GEMMs (`wq_a` with `wkv`, `wq_b` and `wo_b`) and
    no sort where its indexer's read of 1,024 entries fits in V4 Pro's k of 1,024, and a fourth fp8 GEMM, the
    indexer's `wq_b`, and the top-k's sort where the read passes k: V4 Pro's read of 2,048 entries from 4,100 and V4
    Flash's of 1,024 over its k of 512, by the profiler's record. An indexer that scored a read whose every visible
    entry is a pick would spend its query's projection, its scores and its top-k on picks it already knows."""
    run, x = attention_frames(config, 2, start, backend), frame(config, 0)
    names = launches(lambda: run(x))
    launched = (sum(FP8_GEMM_FUNCTION in name for name in names), any(SORT_FUNCTION in name for name in names))
    assert launched == expected, names


@pytest.mark.assertion("DRAFTS-1")
@pytest.mark.parametrize(
    ("config", "layer", "start"),
    [
        *(
            pytest.param(FLASH_0731, layer, start, id=f"flash-{layer_id}-{start_id}")
            for layer, layer_id in ((0, "window-only"), (2, "ratio-4"), (3, "ratio-128"))
            for start, start_id in ((4000, "from-4000"), (132, "from-132-across-the-ring-end"))
        ),
        pytest.param(PRO_0813, 2, 4000, id="pro-ratio-4-entry-order-lanes-from-4000"),
    ],
)
def test_v4_attention_keeps_a_rows_bits_when_the_drafts_after_it_change(backend, config, layer, start):
    """A row of V4 Flash's attention over a verify frame, over the fp8 state its stage holds, which writes each row
    into the ring in vLLM's quantising ring insert before the indexer and the compressor run, keeps its bits when every
    draft from index j on changes, for j from 1 to 5, on a window-only layer, a ratio-4 layer with its indexer and a
    ratio-128 layer, and from a start whose frame runs past the ring's last slot into its first; and so does V4 Pro's
    ratio-4 layer from 4,000, whose indexer reads every entry it sees and gives them in entry order. A later row's
    key-value written over a slot an earlier row reads, a norm or rotation that mixes rows, a ring write that lands at
    another slot, or lanes that show a row the entry of a window a later row closes change a row that no draft before
    it touched."""
    run, true_rows = attention_frames(config, layer, start, backend), frame(config, 0)
    changed = {}
    for first_changed in range(1, DRAFT_LENGTH + 1):
        other = torch.cat([true_rows[:, :first_changed], frame(config, first_changed)[:, first_changed:]], dim=1)
        rows, other_rows = run(true_rows), run(other)
        changed[first_changed] = first_difference(rows[:, :first_changed], other_rows[:, :first_changed])
    assert changed == dict.fromkeys(changed)


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
def test_a_v4_mixture_of_experts_runs_its_shared_experts_w1_and_w3_as_one_gemm():
    """The tiny quantised V4's mixture of experts over a verify frame launches two fp8 GEMMs, by the profiler's
    record: its shared expert's `w1` with `w3`, then `w2`. Its routed experts are fp4, as V4 Flash's and V4 Pro's are,
    so they launch none. A shared expert that runs `w1` and `w3` apart again launches three. It counts GEMMs only: the
    tiny widths aren't multiples of 512, so every quantisation here, the routed experts' among them, runs DeepSeek's
    kernel, and the attention's test holds the one quantisation a joined pair takes (`Joined.forward`)."""
    config, generator = TINY_QUANTISED, torch.Generator(device=CUDA).manual_seed(0)
    weights = SeededWeights(config, device=CUDA)
    workspace = ExpertWorkspaces(fused=SharedWorkspace(), wide=None)
    moe = MoE(config, weights, "layers.0.ffn.", 0, deep_gemm=False, workspace=workspace)
    x = torch.randn(1, DRAFT_LENGTH + 1, config.dim, generator=generator, device=CUDA).bfloat16()
    tokens = torch.arange(DRAFT_LENGTH + 1, device=CUDA).view(1, -1)
    names = launches(lambda: moe.forward(x, tokens))
    assert sum(FP8_GEMM_FUNCTION in name for name in names) == 2, names


# why: the kernel check, a kernel's per-row error against an fp64 oracle at most four times the error of the reference
# implementation it replaces
KERNEL_ERROR_MULTIPLE: Final = 4.0
# why: MARGIN-1's floor, as test_frame_margins.py's: cuBLAS rounds a product by its row count, a few ulps apart
# units: ulps of the output's dtype at the row's largest oracle value
ERROR_FLOOR_ULPS: Final = 4


def row_errors(out: Tensor, oracle: Tensor) -> Tensor:
    """Each position's largest |out - oracle| over its groups and ranks, in fp64, for out [1, s, groups, rank],
    floored at ERROR_FLOOR_ULPS ulps of out's dtype at the row's largest oracle value."""
    error = (out.double() - oracle).abs().flatten(2).amax(dim=(0, 2))
    floor = ERROR_FLOOR_ULPS * torch.finfo(out.dtype).eps * oracle.abs().flatten(2).amax(dim=(0, 2))
    return torch.maximum(error, floor)


@pytest.mark.assertion("MARGIN-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("config", "rows"),
    [
        pytest.param(config, rows, id=f"{name}-rows-{rows}")
        for name, config in (
            ("flash", FLASH_0731),
            ("pro", PRO_0813),
            ("tiny", TINY),
            ("tiny-quantised", TINY_QUANTISED),
        )
        for rows in (1, 4, 6, 32)
    ],
)
def test_the_output_latent_in_one_product_stays_within_four_times_the_per_position_error(config, rows):
    """Each row of the attention's output latent over a frame in one bf16 product (`attention.output_latent`, which
    every frame takes) has a largest error against an fp64 oracle at most four times that of the same row in
    DeepSeek's decode product, one position at a time, both floored at ERROR_FLOOR_ULPS ulps, at every width a stage
    serves: 1 (decode), 4 and 6 (K + 1 at K = 3 and 5) and 32. A product batched over the wrong axis, a weight read in
    another layout, a row mixed into another or an output never written moves a row's error far past it; cuBLAS
    rounding a row by the row count stays inside it. A second call over the same operands gives the same bits
    (REPEAT-1)."""
    groups, rank = config.o_groups, config.o_lora_rank
    width = config.n_heads * config.head_dim // groups
    generator = torch.Generator(device=CUDA).manual_seed(rows)
    wo_a = (torch.randn(groups, rank, width, generator=generator, device=CUDA) / width**0.5).bfloat16()
    o = torch.randn(1, rows, groups, width, generator=generator, device=CUDA).bfloat16()
    oracle = torch.einsum("bsgd,grd->bsgr", o.double(), wo_a.double())
    alone = torch.cat([torch.einsum("bsgd,grd->bsgr", o[:, row : row + 1], wo_a) for row in range(rows)], dim=1)
    latent, repeated = (output_latent(o, wo_a) for _ in range(2))
    ratios = row_errors(latent, oracle) / row_errors(alone, oracle)
    assert ratios.max().item() <= KERNEL_ERROR_MULTIPLE, ratios.tolist()
    assert first_difference(repeated, latent) is None
