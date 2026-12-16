"""The rule a block quantiser's output is held to against the fp64 values it encodes (`outside_quantiser_rule`), for
V4's fp8 e4m3 and fp4 e2m1 quantisers with power-of-two scales.

Such a quantiser puts each block of the last dim under one power-of-two scale and rounds each value over its scale to a
code of the format. Its codes are discrete: a value whose quotient sits halfway between two codes may round to either,
and a block whose largest magnitude over the format's largest is itself a power of two fits either of two scales. So
the output is judged against the values it encodes, never by its codes. Each block's scale is the least power of two
that holds the block's largest magnitude, floored as the quantiser floors it, within the format's largest value, or
twice that where the quotient is exactly a power of two. Each value over the scale is a code of the format within
`reach` of the input over the scale, in units of the spacing between codes at the smaller of the two magnitudes: half a
spacing makes it a nearest code, either one at a tie. A scale one power off, a code rounded past its nearest, a value
left unquantised or clamped, a scale from another block and a value written to another place all break the rule.

The constants are the formats' and DeepSeek's quantisers' own (`inference/kernel.py`), written here again so the rule
never reads the code it judges.
"""

from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class CodeFormat:
    """A float format's codes as the rule reads them: its largest value, its mantissa bits and the exponent of its
    least normal value, under which its codes are evenly spaced."""

    largest: float
    mantissa_bits: int
    least_exponent: int


E4M3: Final = CodeFormat(largest=448.0, mantissa_bits=3, least_exponent=-6)
E2M1: Final = CodeFormat(largest=6.0, mantissa_bits=1, least_exponent=0)
# why: the floors DeepSeek's quantisers put under a block's largest magnitude: act_quant's 1e-4, fp4_quant's 6 x
# 2^-126, so its scale stays a normal float, and the released `wo_a` quantisers' 1e-10 (SGLang's and vLLM's)
FP8_AMAX_FLOOR: Final = 1e-4
FP4_AMAX_FLOOR: Final = 6 * 2.0**-126
WO_A_AMAX_FLOOR: Final = 1e-10
# units: code spacings. why: a quantiser's value is a nearest code of its input, either one at a tie
NEAREST: Final = 0.5
# why: e2m1's magnitudes by the code's low three bits, its fourth the sign (OCP MX), two codes a byte, the first in the
# low nibble
E2M1_MAGNITUDES: Final = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_SIGN: Final = 8
NIBBLE: Final = 4
# why: a UE8M0 byte b is the scale 2^(b - 127)
E8M0_BIAS: Final = 127


def e2m1_values(packed: Tensor) -> Tensor:
    """Packed e2m1 codes [..., n / 2], two a byte (`float4_e2m1fn_x2` or uint8), as fp64 values [..., n]."""
    data = packed.view(torch.uint8).long()
    codes = torch.stack([data & 0xF, data >> NIBBLE], dim=-1).flatten(-2)
    magnitudes = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float64)[codes & (E2M1_SIGN - 1)]
    return torch.where(codes >= E2M1_SIGN, -magnitudes, magnitudes)


def e8m0_scales(stored: Tensor) -> Tensor:
    """UE8M0 scales as stored (`float8_e8m0fnu` or their uint8 bytes) as fp64 powers of two."""
    return torch.exp2(stored.view(torch.uint8).double() - E8M0_BIAS)


def dequantised(values: Tensor, scales: Tensor, block: int) -> Tensor:
    """Codes as values [..., n] times their scales [..., n / block] as fp64 (`e8m0_scales`), each spread over its
    block, in fp64."""
    return values.double() * scales.repeat_interleave(block, dim=-1)


def outside_quantiser_rule(
    encoded: Tensor,
    x: Tensor,
    *,
    block: int,
    code: CodeFormat,
    amax_floor: float,
    scales: Tensor | None = None,
    reach: float = NEAREST,
) -> str | None:
    """None when `encoded` [..., n], the dequantised output of a block quantiser of `block` values on x [..., n], keeps
    the rule in every block: its scale (`scales` [..., n / block] in fp64 as stored, or without them the rule's own,
    either of two at a tie) is the least power of two that holds the block's largest |x|, floored at `amax_floor`,
    within `code`'s largest value, or twice it where that largest over the format's is a power of two, and each value
    over the scale is a code of `code` within `reach` code spacings of x over the scale; otherwise how many blocks
    break it and the first, in one line."""
    truth, held = x.double().reshape(-1, block), encoded.double().reshape(-1, block)
    largest = truth.abs().amax(dim=1).clamp_min(amax_floor)
    least = _least_scale(largest, code)
    tie = largest == code.largest * least
    if scales is None:
        found = least
        kept = _codes_hold(held, truth, least, code, reach) | (tie & _codes_hold(held, truth, 2 * least, code, reach))
    else:
        found = scales.double().reshape(-1)
        fits = (found == least) | (tie & (found == 2 * least))
        kept = fits & _codes_hold(held, truth, found, code, reach)
    broken = (~kept).nonzero().flatten()
    if broken.numel() == 0:
        return None
    first = int(broken[0])
    return (
        f"{broken.numel()} of {len(kept)} blocks of {block} break the quantiser's rule; the first, block {first}: "
        f"largest |x| {float(largest[first]):.6g}, scale {float(found[first]):.6g} where the rule takes "
        f"{float(least[first]):.6g}{' or twice it' if bool(tie[first]) else ''}, values "
        f"{[float(value) for value in held[first, :4]]} for x {[float(value) for value in truth[first, :4]]}"
    )


def _least_scale(largest: Tensor, code: CodeFormat) -> Tensor:
    """The least power of two s with largest <= code.largest * s, exactly, for positive normal fp64 values."""
    scale = torch.exp2(torch.ceil(torch.log2(largest / code.largest)))
    scale = torch.where(largest > code.largest * scale, 2 * scale, scale)
    return torch.where(largest <= code.largest * scale / 2, scale / 2, scale)


def _spacing(magnitude: Tensor, code: CodeFormat) -> Tensor:
    """The spacing between `code`'s codes at each magnitude, the subnormal spacing below its least normal value."""
    _, exponent = torch.frexp(magnitude)
    binade = torch.where(magnitude > 0, exponent - 1, code.least_exponent).clamp_min(code.least_exponent)
    return torch.exp2((binade - code.mantissa_bits).double())


def _codes_hold(held: Tensor, truth: Tensor, scale: Tensor, code: CodeFormat, reach: float) -> Tensor:
    """Whether each block's values [blocks, block] over its scale [blocks] are codes of `code` within `reach` spacings
    of the truth over the scale, at the smaller magnitude of the two, so a code on the far side of a power of two
    counts the finer spacing."""
    codes, quotients = held / scale.unsqueeze(1), truth / scale.unsqueeze(1)
    spacing = _spacing(torch.minimum(codes.abs(), quotients.abs()), code)
    on_grid = (codes.abs() <= code.largest) & (torch.remainder(codes, _spacing(codes.abs(), code)) == 0)
    return (on_grid & ((codes - quotients).abs() <= reach * spacing)).all(dim=1)
