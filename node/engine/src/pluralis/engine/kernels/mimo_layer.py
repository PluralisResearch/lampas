"""MiMo-V2's layer operators around its matrix products: the RMSNorm with its residual add and its activations' FP8
quantisation, the sigmoid router and the dense block-FP8 GEMM, each on either device, and the routed experts' torch
arm, its two GEMMs with the SwiGLU and its quantisation between them, then the combine with the residual. On a CUDA
device the norm and the router run our Triton kernels (`triton_norm_route`), at any frame width, and the dense GEMM
DeepSeek's `fp8_gemm_kernel` (`tilelang_v4.fp8_gemm`, KERNEL-1 and MARGIN-1); on the CPU the same functions run in
torch, each kernel's reference in the gpu lane (MKERNEL-1). A CUDA stage's routed experts run the fused kernel
(`fused_experts`, held to MiMo's oracle by ROUTED-2), and a CPU stage's the torch arm (`experts`, `combine`).

A frame's rows go through each kernel in one call, and a row's result may depend on how many rows the call holds. No
knob picks a kernel, no frame takes the eager ops, and the dense GEMM runs DeepSeek's kernel at the tile DeepSeek
ships. `triton_norm_route` loads at the first call on a CUDA device or at bind, since it imports Triton at module
scope. DeepSeek's GEMM builds at its first call at each shape, and the Triton kernels at each width, which a stage
makes in its warm-up.
"""

import functools
import importlib
from dataclasses import dataclass
from enum import StrEnum
from types import ModuleType
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.kernels import UnsupportedDeviceError, deep_gemm_fp8, fp8_quant, reference, tilelang_v4
from pluralis.engine.kernels.binding import KernelBinding

NORM_ROUTE_MODULE: Final = "pluralis.engine.kernels.triton_norm_route"
# why: the block of values one activation scale covers, and of a weight's scales in each dim
BLOCK: Final = 128
# why: the reference's guard in the denominator of the renormalised routing weights (`MiMoV2MoEGate.forward`)
RENORM_GUARD: Final = 1e-20
F32: Final = torch.float32
E8M0: Final = torch.float8_e8m0fnu


class ActivationScales(StrEnum):
    """The scales a row is quantised to FP8 E4M3 under, one per 128 values: fp32, the largest magnitude over 448, for
    an FP8 projection's input; or E8M0, the power of two at or above it, for a routed expert's."""

    FP32 = "fp32"
    POW2 = "pow2"


# why: the dtype each kind of scale is stored in
SCALE_DTYPES: Final = {ActivationScales.FP32: F32, ActivationScales.POW2: E8M0}


@dataclass(frozen=True, slots=True, kw_only=True)
class NormedRows:
    """A norm's output: the residual stream after its add, [n, hidden] in bf16, and its rows normalised."""

    summed: Tensor
    normed: Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class QuantisedRows:
    """`NormedRows` with the normalised rows quantised to FP8 E4M3 [n, hidden] and their scales [n, hidden / 128]."""

    summed: Tensor
    normed: Tensor
    values: Tensor
    scales: Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpertBank:
    """One mixture of experts' routed experts as one tensor per kind, so a kernel reads a slot's expert by its index:
    `w13` [experts, 2 * inter, hidden / 2], each expert's gate rows then its up rows, since both multiply the same
    input, and `w2` [experts, hidden, inter / 2], in packed fp4, with their E8M0 scales, one per 32 values of a row, in
    `w13_scale` and `w2_scale`; a CUDA stage rewrites it in place into the fused kernel's layout
    (`fused_experts.megamoe_layout`)."""

    w13: Tensor
    w13_scale: Tensor
    w2: Tensor
    w2_scale: Tensor


@functools.cache
def _norm_route() -> ModuleType:
    """`triton_norm_route`, imported at the first call on a CUDA device or at bind."""
    return importlib.import_module(NORM_ROUTE_MODULE)


def rms_norm(x: Tensor, weight: Tensor, eps: float, *, residual: Tensor | None = None) -> NormedRows:
    """x [n, hidden] in bf16, plus `residual` when given with one bf16 rounding, normalised by its root mean square in
    fp32, rounded to bf16 and times `weight` in bf16: Xiaomi's `MiMoV2RMSNorm` after the decoder layer's add."""
    match x.device.type:
        case "cuda":
            summed, normed, _, _ = _norm_route().rms_norm(x, weight, eps, residual, block=BLOCK, scales=None)
            return NormedRows(summed=summed, normed=normed)
        case "cpu":
            return _norm(x, weight, eps, residual)
        case _:
            raise UnsupportedDeviceError("mimo_layer.rms_norm", x.device)


def rms_norm_quantised(
    x: Tensor, weight: Tensor, eps: float, scales: ActivationScales, *, residual: Tensor | None = None
) -> QuantisedRows:
    """`rms_norm` with its normalised rows quantised to FP8 E4M3 under `scales` in the same pass."""
    match x.device.type:
        case "cuda":
            dtype = SCALE_DTYPES[scales]
            outputs = _norm_route().rms_norm(x, weight, eps, residual, block=BLOCK, scales=dtype)
            summed, normed, values, quantised = outputs
            return QuantisedRows(summed=summed, normed=normed, values=values, scales=quantised)
        case "cpu":
            rows = _norm(x, weight, eps, residual)
            values, quantised = quantise(rows.normed, scales)
            return QuantisedRows(summed=rows.summed, normed=rows.normed, values=values, scales=quantised)
        case _:
            raise UnsupportedDeviceError("mimo_layer.rms_norm_quantised", x.device)


def _norm(x: Tensor, weight: Tensor, eps: float, residual: Tensor | None) -> NormedRows:
    """`rms_norm` in torch."""
    summed = x if residual is None else x + residual
    wide = summed.float()
    wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + eps)
    return NormedRows(summed=summed, normed=weight * wide.to(x.dtype))


def quantise(x: Tensor, scales: ActivationScales) -> tuple[Tensor, Tensor]:
    """x [..., n] in bf16 quantised to FP8 E4M3 under `scales`, one per 128 values (`kernels.fp8_quant`)."""
    return fp8_quant(x, BLOCK, round_scale=scales is ActivationScales.POW2, scale_dtype=SCALE_DTYPES[scales])


def fp8_gemm(a: Tensor, a_scale: Tensor, b: Tensor, b_scale: Tensor) -> Tensor:
    """a [n, k] in FP8 E4M3 with fp32 a_scale [n, k / 128] times b [m, k] in FP8 E4M3 with fp32 b_scale [m / 128,
    k / 128], transposed, giving [n, m] in bf16: on a CUDA device DeepSeek's `fp8_gemm_kernel` over the fp32 scales,
    each block's product scaled in fp32 and the blocks summed in ascending order (`tilelang_v4.fp8_gemm`), and on the
    CPU both operands dequantised to fp32 and multiplied there (`reference.fp8_gemm`)."""
    match a.device.type:
        case "cuda":
            return tilelang_v4.fp8_gemm(a, a_scale, b, b_scale)
        case "cpu":
            return reference.fp8_gemm(a, a_scale, b, b_scale)
        case _:
            raise UnsupportedDeviceError("mimo_layer.fp8_gemm", a.device)


def route(h: Tensor, gate: Tensor, bias: Tensor, picks: int) -> tuple[Tensor, Tensor]:
    """Each of h's rows [n, hidden] in bf16 routed by the gate [experts, hidden] in bf16: the sigmoid of its fp32
    scores, the `picks` experts of the highest score plus the correction bias [experts] in fp32, best first, [n, picks]
    int64, and their weights [n, picks] in fp32, each score over the picks' sum plus `RENORM_GUARD` when there are
    two picks or more and the score itself for one, as Xiaomi's gate renormalises. On a CUDA device our two Triton
    kernels at any width, the logits' splits of the width summed in a fixed order (`triton_norm_route.route`)."""
    match h.device.type:
        case "cuda":
            return _norm_route().route(h, gate, bias, picks, guard=RENORM_GUARD)
        case "cpu":
            scores = F.linear(h.float(), gate.float()).sigmoid()
            picked = torch.topk(scores + bias, k=picks, dim=-1).indices
            chosen = scores.gather(1, picked)
            if picks == 1:
                return picked, chosen
            return picked, chosen / (chosen.sum(dim=-1, keepdim=True) + RENORM_GUARD)
        case _:
            raise UnsupportedDeviceError("mimo_layer.route", h.device)


def experts(values: Tensor, scales: Tensor, ids: Tensor, bank: ExpertBank) -> Tensor:
    """Each token's slots through their experts in torch, one slot at a time (`reference.routed_fp4_gemm`): token t's
    quantised row (values [n, hidden] in FP8 E4M3, E8M0 scales [n, hidden / 128]) times the gate and up rows of expert
    ids[t, j] in the row-major `bank`, silu(gate) * up rounded to bf16 twice as the reference rounds it, quantised
    under E8M0 scales, times that expert's down rows: [n * picks, hidden] in bf16, slot t * picks + j. A CPU stage's
    routed experts; a CUDA stage runs the fused kernel."""
    picks = ids.size(1)
    flat = ids.reshape(-1)
    both = reference.routed_fp4_gemm(_slots(values, picks), _slots(scales, picks), bank.w13, bank.w13_scale, flat)
    inter = both.size(1) // 2
    hidden, hidden_scales = quantise(F.silu(both[:, :inter]) * both[:, inter:], ActivationScales.POW2)
    return reference.routed_fp4_gemm(hidden, hidden_scales, bank.w2, bank.w2_scale, flat)


def _slots(t: Tensor, picks: int) -> Tensor:
    """Each row of `t` repeated for its `picks` slots in place, through bytes, since FP8 and E8M0 have few kernels of
    their own and a byte copy moves no bit."""
    return t.view(torch.uint8).repeat_interleave(picks, dim=0).view(t.dtype)


def combine(slots: Tensor, weights: Tensor, residual: Tensor) -> Tensor:
    """The residual [n, hidden] in bf16 plus each token's slot outputs (slots [n * picks, hidden] in bf16) times their
    weights [n, picks] in fp32, summed in fp32 in slot order and rounded to bf16 once before the add, in torch: a CPU
    stage's combine, where a CUDA stage's fused kernel sums the slots itself."""
    count, picks = weights.shape
    weighted = slots.view(count, picks, -1).float() * weights[..., None]
    total = weighted[:, 0]
    for slot in range(1, picks):
        total = total + weighted[:, slot]
    return residual + total.to(residual.dtype)


def bindings(device: torch.device) -> tuple[KernelBinding, ...]:
    """Load the norm's and the router's Triton kernels on `device` and name each kernel with DeepSeek's dense GEMM,
    whose tile its file fixes: none on the CPU. The routed experts' kernel binds as each mixture of experts is built
    (`fused_experts.bind`)."""
    match device.type:
        case "cpu":
            return ()
        case "cuda":
            _norm_route()
            ours = (
                ("rms_norm", "rms_norm_kernel"),
                ("route", "router_logits_kernel"),
                ("route", "router_select_kernel"),
            )
            return (
                *(
                    KernelBinding(operator=f"mimo_layer.{name}", kernel=f"triton_norm_route.{kernel}", config="")
                    for name, kernel in ours
                ),
                KernelBinding(operator="mimo_layer.fp8_gemm", kernel=deep_gemm_fp8.DEEPSEEK, config=""),
            )
        case _:
            raise UnsupportedDeviceError("mimo_layer.bindings", device)
