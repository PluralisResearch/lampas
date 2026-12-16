"""V4's output latent projection `wo_a` in fp8 on either device, the form a stage runs behind `config.FP8_WO_A`: o
quantised to fp8 e4m3 with one power-of-two scale per 128 values (`quantise`), then each group's rows times that
group's stored fp8 weight (`einsum`), whose block scales the load puts into DeepGEMM's layout once (`weight_scales`).
On the CPU they run `reference`; on a CUDA device SGLang's `wo_a` quantiser (`wo_a_quant`) and DeepGEMM's
`fp8_einsum` (`deep_gemm_library`), both with programmatic dependent launch off, which a stage names when it binds its
kernels (`bind`). DeepGEMM compiles its einsum for each row count up to 32 at that count's first call, so `bind` runs
both kernels once at each row count its caller names, and those counts compile before a frame needs them.
"""

import math
from collections.abc import Iterable
from typing import Final

import torch
from torch import Tensor

from pluralis.engine.kernels import UnsupportedDeviceError, deep_gemm_library, reference, wo_a_quant
from pluralis.engine.kernels.binding import KernelBinding

# why: V4's `wo_a` einsum, each group's rows times that group's weight, as DeepGEMM names its operands (b rows, h
# groups, r the reduced width, d the output width), with one scale per row and per 128 values of the input and the
# weight
EINSUM: Final = "bhr,hdr->bhd"
RECIPE: Final = (1, 1, 128)
OPERATOR: Final = "fp8_einsum"
KERNEL: Final = "deep_gemm.fp8_einsum"


def quantise(o: Tensor) -> tuple[Tensor, Tensor]:
    """o [t, g, d] in bf16 quantised to fp8 e4m3 values [t, g, d] and power-of-two scales, one per 128 values, packed
    in the layout DeepGEMM's einsum reads (`reference.fp8_wo_a_quant`); on a CUDA device SGLang's `wo_a` quantiser
    (`wo_a_quant`)."""
    match o.device.type:
        case "cpu":
            return reference.fp8_wo_a_quant(o)
        case "cuda":
            return wo_a_quant.quantise(o)
        case _:
            raise UnsupportedDeviceError("fp8_wo_a.quantise", o.device)


def einsum(a: Tensor, a_scale: Tensor, b: Tensor, b_scale: Tensor) -> Tensor:
    """Each group's fp8 rows a [t, g, d] times that group's fp8 weight b [g, r, d], [t, g, r] in bf16, a's scales from
    `quantise` and b's from `weight_scales` (`reference.fp8_einsum`); on a CUDA device DeepGEMM's `fp8_einsum`
    (`deep_gemm_library`)."""
    match a.device.type:
        case "cpu":
            return reference.fp8_einsum(a, a_scale, b, b_scale)
        case "cuda":
            out = a.new_empty(a.size(0), a.size(1), b.size(1), dtype=torch.bfloat16)
            deep_gemm_library.library().fp8_einsum(EINSUM, (a, a_scale), (b, b_scale), out, recipe=RECIPE)
            return out
        case _:
            raise UnsupportedDeviceError("fp8_wo_a.einsum", a.device)


def weight_scales(scale: Tensor, groups: int, rank: int) -> Tensor:
    """`wo_a`'s stored block scales [ceil(groups * rank / 128), d / 128] as `einsum` reads them, each row's own copy
    packed into [groups, rank, ceil(d / 512)] int32 words, rows innermost (`reference.wo_a_weight_scales`), on the
    scales' own device."""
    match scale.device.type:
        case "cpu" | "cuda":
            return reference.wo_a_weight_scales(scale, groups, rank)
        case _:
            raise UnsupportedDeviceError("fp8_wo_a.weight_scales", scale.device)


def bind(
    device: torch.device, *, groups: int, rank: int, width: int, rows: Iterable[int]
) -> tuple[KernelBinding, ...]:
    """Build SGLang's `wo_a` quantiser on `device` once a process (`wo_a_quant.bind`), run it and DeepGEMM's einsum
    over zeros once at each row count of `rows` at the shape of a `wo_a` of `groups` groups, each `width` values into
    `rank`, so each count's einsum compiles here, and name both kernels; none on the CPU, which keeps the bf16
    `wo_a`."""
    match device.type:
        case "cpu":
            return ()
        case "cuda":
            quantiser = wo_a_quant.bind(device)
            _build_einsums_on_device(device, groups, rank, width, rows)
            recipe = "-".join(map(str, RECIPE))
            einsum_binding = KernelBinding(operator=OPERATOR, kernel=KERNEL, config=f"recipe={recipe},pdl=off")
            return (quantiser, einsum_binding)
        case _:
            raise UnsupportedDeviceError("fp8_wo_a.bind", device)


def _build_einsums_on_device(device: torch.device, groups: int, rank: int, width: int, rows: Iterable[int]) -> None:
    """Build DeepGEMM's einsum at each row count of `rows` by running `quantise` and `einsum` once there, over zero
    activations and a zero weight [groups, rank, width] in fp8 with zero e8m0 block scales, a byte of zeros being 0 in
    e4m3 and 2^-127 in e8m0."""
    with torch.cuda.device(device):
        weight = torch.zeros(groups, rank, width, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        block_rows = math.ceil(groups * rank / reference.GEMM_BLOCK)
        stored = torch.zeros(block_rows, width // reference.GEMM_BLOCK, dtype=torch.uint8, device=device)
        scales = weight_scales(stored, groups, rank)
        for count in rows:
            values, value_scales = quantise(torch.zeros(count, groups, width, dtype=torch.bfloat16, device=device))
            einsum(values, value_scales, weight, scales)
