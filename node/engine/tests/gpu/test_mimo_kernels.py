"""MiMo-V2's layer kernels on a CUDA device against their torch arms and the same operators in float64 (MKERNEL-1), in
the gpu lane.

Each operator of `kernels.mimo_layer` runs its CUDA kernel on the GPU and its torch arm on the CPU over the same random
operands at MiMo-V2.6-Pro-RL's shapes, and each row of the kernel's output has a largest error against the operator in
float64 at most four times the torch arm's on that row (`outside_kernel_rule`), at widths 1 (decode), 2, 4, 6 and 8
(verify frames of K + 1 at K = 1, 3, 5 and 7), 16 (a prompt's last chunk of 9 to 16 rows) and 32 (a prompt chunk), one
at each tile of the norm and the router a frame of 1 to 32 rows takes, and the router also at 33, 128 and 512 rows and
the norm at 512, since both take a frame of any width. The operators: the RMSNorm with the residual, alone and with its
FP8 quantisation under fp32 and power-of-two scales, each of its outputs a case of its own, since a quantised row's
error would hide a summed or normed row's inside four times its own; the quantiser alone, under fp32 scales at the
dense block's width, as the dense block runs it; the router, its picks and weights as one dense row per token; the
dense block-FP8 GEMM on DeepSeek's kernel at each of Pro's FP8 projections, which `test_kernels.py` (KERNEL-1) and
`test_frame_margins.py` (MARGIN-1) also hold; and the two bf16 products cuBLAS runs, the attention's output projection
and the output head, over rows that cancel (`bf16_product_case`). A row holding a NaN leaves the norm with NaN where
the torch arm's rows hold it. The routed experts run on the fused kernel, which `test_fused_experts.py` holds against
MiMo's fp64 oracle (ROUTED-2). The operands are drawn once, at 32 rows or at the widest of the norm's or the router's
wider widths, and a width takes the first rows, since no torch arm mixes one row's values into another's; the CPU runs
the torch arms because `mimo_layer` dispatches by device. A quantised output is compared dequantised, its scales read
as the dtype the torch arm gives, so scales of another dtype fail by shape.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Final, Literal, get_args

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import mimo_layer, reference
from pluralis.engine.kernels.mimo_layer import ActivationScales
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL
from pluralis.engine.plugins.mimo_v2.weights import fp8_shapes
from pluralis.testing.reference import first_difference, outside_kernel_rule

CPU: Final = torch.device("cpu")
CUDA: Final = torch.device("cuda", 0)
PRO: Final = MIMO_V26_PRO_RL
# why: one decode position, verify frames of K + 1 at K = 1, 3, 5 and 7, a prompt's last chunk of 9 to 16 positions
# and the 32-position prompt chunk, so the norm and the router run at each of their tiles up to a prompt chunk
WIDTHS: Final = (1, 2, 4, 6, 8, 16, 32)
WIDEST: Final = 32
# why: the router and the norm past a prompt chunk, as a longer prompt chunk would run them: the router at the first
# width past it and at each wider tile, and the norm at its widest tile, which steps through each row
ROUTER_WIDTHS: Final = (33, 128, 512)
NORM_WIDTHS: Final = (512,)
BLOCK: Final = 128
E8M0: Final = torch.float8_e8m0fnu
SCALE_DTYPES: Final = {ActivationScales.FP32: torch.float32, ActivationScales.POW2: E8M0}
type NormOutput = Literal["summed", "normed", "quantised"]
# why: a cancelling row's second half is its first negated plus noise this size, so a sum over part of the inner dim is
# about 64 times the whole sum's scale, where a bf16 rounding of it costs dozens of ulps of the result
CANCEL_NOISE: Final = 1 / 64
# why: output rows of a weight per float64 block of the oracle, about 0.8 GB of float64 at the head's width of 6,144
ORACLE_BLOCK: Final = 16384


@dataclass(frozen=True, slots=True, kw_only=True)
class Case:
    """An operator over operands drawn at its widest width's rows: its torch arm's output and the operator in float64,
    row by row, the kernel's output over the first `rows` rows, and, where that form hides some of the kernel's bits (a
    pick's place in its row, a quantiser's codes and scales), the kernel's own outputs, which REPEAT-1 compares
    instead."""

    reference: Tensor
    oracle: Tensor
    run: Callable[[int], Tensor]
    outputs: Callable[[int], tuple[Tensor, ...]] | None = None


def drawn(generator: torch.Generator, *shape: int) -> Tensor:
    return torch.randn(*shape, generator=generator)


def dequantised(values: Tensor, scales: Tensor, dtype: torch.dtype) -> Tensor:
    """FP8 E4M3 values [n, k] times their scales [n, k / 128] read as `dtype`, in float64."""
    return values.float().double() * scales.view(dtype).float().double().repeat_interleave(BLOCK, dim=-1)


def norm_case(scales: ActivationScales | None, output: NormOutput) -> Case:
    """One output of the RMSNorm of x plus the residual, quantised under `scales` unless they're None: the summed
    rows, the normed rows, or the normed rows quantised, whose float64 oracle is the normed rows themselves. Its rows
    are drawn at the widest of NORM_WIDTHS."""
    generator = torch.Generator().manual_seed(1)
    hidden, eps = PRO.hidden_size, PRO.rms_norm_eps
    widest = max(NORM_WIDTHS)
    x, residual = drawn(generator, widest, hidden).bfloat16(), drawn(generator, widest, hidden).bfloat16()
    weight = (1 + 0.1 * drawn(generator, hidden)).bfloat16()
    summed = x.double() + residual.double()
    normed = summed * torch.rsqrt(summed.pow(2).mean(-1, keepdim=True) + eps) * weight.double()

    def rows_of(on: torch.device, rows: int) -> Tensor:
        held = (x[:rows].to(on), weight.to(on), eps)
        if scales is None:
            plain = mimo_layer.rms_norm(*held, residual=residual[:rows].to(on))
            return (plain.summed if output == "summed" else plain.normed).double().cpu()
        out = mimo_layer.rms_norm_quantised(*held, scales, residual=residual[:rows].to(on))
        if output == "quantised":
            return dequantised(out.values, out.scales, SCALE_DTYPES[scales]).cpu()
        return (out.summed if output == "summed" else out.normed).double().cpu()

    def outputs_of(scale_kind: ActivationScales, rows: int) -> tuple[Tensor, ...]:
        held = (x[:rows].to(CUDA), weight.to(CUDA), eps)
        out = mimo_layer.rms_norm_quantised(*held, scale_kind, residual=residual[:rows].to(CUDA))
        return out.summed, out.normed, out.values, out.scales

    oracle = summed if output == "summed" else normed
    return Case(
        reference=rows_of(CPU, widest),
        oracle=oracle,
        run=partial(rows_of, CUDA),
        outputs=None if scales is None else partial(outputs_of, scales),
    )


def quantise_case() -> Case:
    """The dense block's quantiser, its SwiGLU product [rows, intermediate] quantised under fp32 scales, which the
    dense block alone runs on the device; its float64 oracle is the product itself."""
    generator = torch.Generator().manual_seed(6)
    product = drawn(generator, WIDEST, PRO.intermediate_size).bfloat16()

    def quantised(on: torch.device, rows: int) -> Tensor:
        values, scales = mimo_layer.quantise(product[:rows].to(on), ActivationScales.FP32)
        return dequantised(values, scales, torch.float32).cpu()

    return Case(
        reference=quantised(CPU, WIDEST),
        oracle=product.double(),
        run=partial(quantised, CUDA),
        outputs=lambda rows: mimo_layer.quantise(product[:rows].to(CUDA), ActivationScales.FP32),
    )


def router_case() -> Case:
    """Pro's router over its 384 experts, each token's picks and weights as one dense row: a weight per picked expert
    and zero elsewhere, so a wrong pick puts a whole weight into the row's error. Its rows are drawn at the widest of
    ROUTER_WIDTHS."""
    generator = torch.Generator().manual_seed(2)
    hidden, experts, picks = PRO.hidden_size, PRO.n_routed_experts, PRO.num_experts_per_tok
    widest = max(ROUTER_WIDTHS)
    h = drawn(generator, widest, hidden).bfloat16()
    gate = (drawn(generator, experts, hidden) / hidden**0.5).bfloat16()
    bias = 0.1 * drawn(generator, experts)
    scores = torch.sigmoid(h.double() @ gate.double().T)
    picked = torch.topk(scores + bias.double(), picks, dim=-1).indices
    chosen = scores.gather(1, picked)
    oracle = torch.zeros(widest, experts, dtype=torch.float64).scatter(
        1, picked, chosen / chosen.sum(-1, keepdim=True)
    )

    def dense(on: torch.device, rows: int) -> Tensor:
        ids, weights = mimo_layer.route(h[:rows].to(on), gate.to(on), bias.to(on), picks)
        return torch.zeros(rows, experts, dtype=torch.float64).scatter(1, ids.cpu(), weights.cpu().double())

    return Case(
        reference=dense(CPU, widest),
        oracle=oracle,
        run=partial(dense, CUDA),
        outputs=lambda rows: mimo_layer.route(h[:rows].to(CUDA), gate.to(CUDA), bias.to(CUDA), picks),
    )


def fp8_case(outputs: int, inputs: int) -> Case:
    """The block-FP8 GEMM of rows quantised under fp32 scales and a weight [outputs, inputs] in E4M3 with one fp32
    scale per 128 x 128 block, the largest magnitude over 448, as MiMo's checkpoint stores them, on DeepSeek's kernel.
    The per-row rule catches a kernel that sums its K blocks in bf16, which KERNEL-1's whole-output error passes at
    6,144 inputs."""
    generator = torch.Generator().manual_seed(5)
    values, scales = mimo_layer.quantise(drawn(generator, WIDEST, inputs).bfloat16(), ActivationScales.FP32)
    blocks = (0.02 * drawn(generator, outputs, inputs)).view(outputs // BLOCK, BLOCK, inputs // BLOCK, BLOCK)
    weight_scale = blocks.abs().amax(dim=(1, 3)) / reference.FP8_MAX
    weight = (blocks / weight_scale[:, None, :, None]).view(outputs, inputs).to(torch.float8_e4m3fn)
    full_scale = weight_scale.double().repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    oracle = dequantised(values, scales, torch.float32) @ (weight.float().double() * full_scale).T

    def product(on: torch.device, rows: int) -> Tensor:
        return mimo_layer.fp8_gemm(
            values[:rows].to(on), scales[:rows].to(on), weight.to(on), weight_scale.to(on)
        ).cpu()

    return Case(reference=product(CPU, WIDEST), oracle=oracle, run=partial(product, CUDA))


def bf16_product_case(outputs: int, inputs: int) -> Case:
    """A bf16 product on cuBLAS as a stage runs it, `F.linear` by a weight [outputs, inputs], over rows whose halves of
    the inner dim cancel: the weight's second half a copy of its first and each row's second half its first negated
    plus noise of CANCEL_NOISE, so each sum over part of the inner dim is far larger than the whole sum. A GEMM that
    rounds its split-K partial sums to bf16 errs there by dozens of bf16 ulps of the result, where the torch arm,
    summing in fp32, errs by half of one."""
    generator = torch.Generator().manual_seed(7)
    half = inputs // 2
    weight = 0.02 * drawn(generator, outputs, inputs)
    weight[:, half:] = weight[:, :half]
    x = drawn(generator, WIDEST, inputs)
    x[:, half:] = CANCEL_NOISE * drawn(generator, WIDEST, half) - x[:, :half]
    x, weight = x.bfloat16(), weight.bfloat16()
    oracle = torch.cat([x.double() @ block.double().T for block in weight.split(ORACLE_BLOCK)], dim=1)
    on_device = weight.to(CUDA)

    def product(rows: int) -> Tensor:
        return F.linear(x[:rows].to(CUDA), on_device).cpu()

    return Case(reference=F.linear(x, weight), oracle=oracle, run=product)


CASES: Final[dict[str, Callable[[], Case]]] = {
    **{f"rms-norm-{output}": partial(norm_case, None, output) for output in ("summed", "normed")},
    **{
        f"rms-norm-{scales}-{output}": partial(norm_case, scales, output)
        for scales in ActivationScales
        for output in get_args(NormOutput.__value__)
    },
    "quantise-fp32": quantise_case,
    "router": router_case,
    **{
        f"fp8-gemm-{outputs}x{inputs}": partial(fp8_case, outputs, inputs)
        for outputs, inputs in sorted(fp8_shapes(PRO))
    },
    "o-proj-bf16": partial(bf16_product_case, PRO.hidden_size, PRO.num_attention_heads * PRO.v_head_dim),
    "head-bf16": partial(bf16_product_case, PRO.vocab_size, PRO.hidden_size),
}


# why: every case at every width a stage's frame takes, and the router and the norm also past a prompt chunk
CASE_WIDTHS: Final = (
    *((name, rows) for name in CASES for rows in WIDTHS),
    *(("router", rows) for rows in ROUTER_WIDTHS),
    *((name, rows) for name in CASES if name.startswith("rms-norm-") for rows in NORM_WIDTHS),
)


@functools.cache
def built(name: str) -> Case:
    """Each case once a process, for all its widths."""
    return CASES[name]()


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms, IEEE float32 and bf16 products summed in
    float32, as a stage runs. It is built from torch's own default for the bf16 reduction, as a stage process starts,
    so the bf16 product cases fail when the backend leaves that default on."""
    # why: the setting is process-wide, and a CUDA reference driver that ran earlier in the lane's process sets it off,
    # which would hide a backend that no longer does
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


@pytest.mark.assertion("MKERNEL-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(("name", "rows"), CASE_WIDTHS, ids=[f"{name}-rows-{rows}" for name, rows in CASE_WIDTHS])
def test_each_mimo_layer_kernel_stays_within_four_times_its_torch_arms_error(name, rows):
    """Each row of each kernel's output, over the first `rows` rows, has a largest error against the operator in
    float64 at most four times the torch arm's on the same row. A kernel that computes another function (a dropped
    residual, scales of the other kind), reads another token's rows, picks another expert or sums a GEMM's blocks in
    bf16 fails; a kernel rounding by the rows its call holds stays inside the bound. A second call gives the same bits,
    the kernel's own outputs where the row compared above hides some of them (REPEAT-1): a router that writes each pick
    where its atomics land, whose dense row doesn't change, differs when two calls land differently."""
    case = built(name)
    outputs = case.outputs or (lambda count: (case.run(count),))
    first, second = (outputs(rows) for _ in range(2))
    assert outside_kernel_rule(case.run(rows), case.reference[:rows], case.oracle[:rows]) is None
    differences = [first_difference(*pair) for pair in zip(second, first, strict=True)]
    assert differences == [None] * len(differences)


@pytest.mark.assertion("MKERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("added", [False, True], ids=["alone", "with-the-residual"])
def test_a_nan_in_a_row_stays_where_the_torch_arm_keeps_it_through_the_norm(added):
    """A row holding one NaN leaves the RMSNorm with NaN where the torch arm's summed and normed rows hold it: at that
    value of the summed row and over the whole normed row, whose root mean square is NaN. A bf16 rounding that carries
    the GPU's NaN, 0x7FFFFFFF, into the sign bit gives -0.0 there instead, and the head would then sample from finite
    logits where the reference's NaN logits are refused."""
    generator = torch.Generator().manual_seed(3)
    hidden, eps = PRO.hidden_size, PRO.rms_norm_eps
    x = drawn(generator, 2, hidden).bfloat16()
    x[0, 5] = float("nan")
    residual = drawn(generator, 2, hidden).bfloat16()
    weight = (1 + 0.1 * drawn(generator, hidden)).bfloat16()
    cpu = mimo_layer.rms_norm(x, weight, eps, residual=residual if added else None)
    gpu = mimo_layer.rms_norm(x.to(CUDA), weight.to(CUDA), eps, residual=residual.to(CUDA) if added else None)
    assert torch.equal(gpu.summed.isnan().cpu(), cpu.summed.isnan())
    assert torch.equal(gpu.normed.isnan().cpu(), cpu.normed.isnan())
