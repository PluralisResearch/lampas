"""The row arithmetic V4's fused Triton kernels share, as `triton.jit` functions a kernel calls on values it holds in
registers: the RMS norm of one row, the power-of-two scale `act_quant` takes, its e4m3 and e2m1 roundings, and the
orthonormal Hadamard rotation of one row. The CUDA kernels that call them import this module, so it imports Triton at
its top and loads only on a CUDA device.

Each function computes what the CPU reference computes (`reference.py`), the same operations on fp32 values:

- `rms_norm_row`: DeepSeek's `RMSNorm.forward`, the mean of the squares over the row, the reciprocal square root of it
  plus eps, the fp32 weight; the caller rounds the result to the row's dtype.
- `scale_exponent`: the biased exponent of 2^ceil(log2(amax / max)), taken from amax times 1 / max's fp32 bits as
  `reference._round_scale` takes it from `frexp`, so a power of two keeps its exponent; `exponent_scale` and
  `exponent_inverse` give the scale and its inverse exactly, and `exponent_inverse` times a value equals that value
  over the scale, since both are powers of two.
- `e4m3_groups`: `act_quant`'s quantiser over groups of a block, the one every fused kernel's fp8 output takes.
- `e2m1_round`: the nearest e2m1 grid value of a magnitude in [0, 6], a midpoint going to the neighbour with the even
  code (`reference._e2m1`), by rounding to the nearest even integer over the grid's step.
- `hadamard_row`: Sylvester's orthonormal Hadamard rotation of a row of a power-of-two width, each output the fp32 sum
  of the row's signed values times width^-0.5; the CPU reference sums by butterflies, so the two differ only in the
  order of the fp32 sums.
"""

# why: Triton reads a parameter's `tl.constexpr` annotation at runtime to compile it as a constant, which pyright
# can't read as a type
# pyright: reportInvalidTypeForm=false

import triton
import triton.language as tl
from triton.language.extra import libdevice

# why: Triton reads only constexpr globals inside a kernel; e2m1's grid steps by 0.5 below 2 and by 2 from 4
E2M1_FINE_BELOW = tl.constexpr(2.0)
E2M1_COARSE_FROM = tl.constexpr(4.0)
# why: e4m3's largest magnitude and the floor `act_quant` puts under a group's largest magnitude
FP8_MAX = tl.constexpr(448.0)
FP8_AMAX_FLOOR = tl.constexpr(1e-4)


@triton.jit
def rms_norm_row(x, weight, eps, WIDTH: tl.constexpr):
    """x [WIDTH] fp32 normalised by its root mean square, times weight [WIDTH] fp32, in fp32."""
    variance = tl.sum(x * x, axis=0) / WIDTH
    return weight * (x * tl.rsqrt(variance + eps))


@triton.jit
def scale_exponent(amax, MAX: tl.constexpr):
    """The biased fp32 exponent of the power of two at or above amax / MAX, amax a normal fp32 above 0."""
    bits = (amax * (1.0 / MAX)).to(tl.int32, bitcast=True)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)


@triton.jit
def exponent_scale(exponent):
    """2 ** (exponent - 127) in fp32, exactly."""
    return (exponent << 23).to(tl.float32, bitcast=True)


@triton.jit
def exponent_inverse(exponent):
    """2 ** (127 - exponent) in fp32, exactly."""
    return ((254 - exponent) << 23).to(tl.float32, bitcast=True)


@triton.jit
def e4m3_groups(values):
    """values [groups, size] fp32 quantised a group at a time by `act_quant`'s rule: each group's largest magnitude
    floored at 1e-4, its power-of-two scale over 448, each value times the scale's inverse clamped to 448 and rounded
    to e4m3; the codes [groups, size] and the scales' biased exponents [groups] int32."""
    amax = tl.maximum(tl.max(tl.abs(values), axis=1), FP8_AMAX_FLOOR)
    exponent = scale_exponent(amax, FP8_MAX)
    codes = tl.clamp(values * exponent_inverse(exponent)[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    return codes, exponent


@triton.jit
def e2m1_round(magnitude):
    """The nearest of 0, 0.5, 1, 1.5, 2, 3, 4 and 6 to each magnitude in [0, 6], ties to the even code: the grid
    steps by 0.5 below 2, by 1 from 2 to 4 and by 2 from 4, and its codes count up along it, so rounding the magnitude
    over its step to the nearest even integer rounds a tie to the even code."""
    fine = libdevice.rint(magnitude * 2.0) * 0.5
    coarse = libdevice.rint(magnitude * 0.5) * 2.0
    return tl.where(
        magnitude < E2M1_FINE_BELOW, fine, tl.where(magnitude < E2M1_COARSE_FROM, libdevice.rint(magnitude), coarse)
    )


@triton.jit
def hadamard_row(x, WIDTH: tl.constexpr, SCALE: tl.constexpr):
    """x [WIDTH] fp32 times Sylvester's Hadamard matrix of order WIDTH, a power of two, times SCALE, WIDTH^-0.5 as the
    host rounds it to fp32, in fp32."""
    rows = tl.arange(0, WIDTH)
    parity = rows[:, None] & rows[None, :]
    parity = parity ^ (parity >> 8)
    parity = parity ^ (parity >> 4)
    parity = parity ^ (parity >> 2)
    parity = parity ^ (parity >> 1)
    signed = tl.where((parity & 1) == 0, x[:, None], -x[:, None])
    return tl.sum(signed, axis=0) * SCALE
