"""The quantiser's rule as `outside_quantiser_rule` applies it (QUANTRULE-1): DeepSeek's CPU quantisers keep it, and a
block quantised under a scale it doesn't allow, or to codes that aren't its nearest, breaks it."""

from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from pluralis.engine.kernels import reference
from pluralis.testing.quantiser_rule import (
    E2M1,
    E2M1_MAGNITUDES,
    E4M3,
    FP4_AMAX_FLOOR,
    FP8_AMAX_FLOOR,
    CodeFormat,
    dequantised,
    e2m1_values,
    e8m0_scales,
    outside_quantiser_rule,
)

FP8_BLOCK, FP4_BLOCK = 128, 32
# why: 56 = 448 x 2^-3, so the third block of 128 fits a scale of 2^-3 and of 2^-2
TIE = 56.0


def rows() -> Tensor:
    """Four bf16 rows of 512: the second block of 128 under act_quant's floor of 1e-4, the third with a largest
    magnitude of TIE."""
    x = torch.randn(4, 512, generator=torch.Generator().manual_seed(3))
    x[:, 128:256] *= 1e-6
    x[:, 256:384] = x[:, 256:384].clamp(-TIE / 2, TIE / 2)
    x[:, 256] = TIE
    return x.bfloat16()


def encoded(x: Tensor, scales: Tensor, block: int, code: CodeFormat, *, toward_zero: bool = False) -> Tensor:
    """x over its blocks' fp64 scales [..., n / block], each quotient the nearest code of `code` (rounded toward zero
    with `toward_zero`), times the scale again, in fp64."""
    spread = scales.repeat_interleave(block, dim=-1)
    quotients = x.double() / spread
    if code is E4M3:
        bits = quotients.clamp(-code.largest, code.largest).float().to(torch.float8_e4m3fn).view(torch.uint8)
        # why: an e4m3 byte less one is the next code toward zero, for either sign
        past = toward_zero & (bits.view(torch.float8_e4m3fn).double().abs() > quotients.abs())
        codes = torch.where(past, bits - 1, bits).view(torch.float8_e4m3fn).double()
    else:
        grid = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float64)
        codes = torch.copysign(grid[(quotients.abs().unsqueeze(-1) - grid).abs().argmin(-1)], quotients)
    return codes * spread


def act_quant(x: Tensor, amax_floor: float = FP8_AMAX_FLOOR) -> tuple[Tensor, Tensor]:
    """DeepSeek's `act_quant` on the CPU, as fp64 values and scales."""
    values, scales = reference.fp8_quant(
        x, FP8_BLOCK, round_scale=True, scale_dtype=torch.float8_e8m0fnu, amax_floor=amax_floor
    )
    found = e8m0_scales(scales)
    return dequantised(values, found, FP8_BLOCK), found


def fp4_quant(x: Tensor) -> tuple[Tensor, Tensor]:
    """DeepSeek's `fp4_act_quant` on the CPU, as fp64 values and scales."""
    values, scales = reference.fp4_quant(x, FP4_BLOCK)
    found = e8m0_scales(scales)
    return dequantised(e2m1_values(values), found, FP4_BLOCK), found


def at_the_tie_doubled(x: Tensor) -> tuple[Tensor, Tensor]:
    """act_quant's scales with the tie block's doubled, x quantised under them."""
    scales = act_quant(x)[1].clone()
    scales[:, 2] *= 2
    return encoded(x, scales, FP8_BLOCK, E4M3), scales


def scaled_once_more(
    x: Tensor, block: int, code: CodeFormat, quantiser: Callable[[Tensor], tuple[Tensor, Tensor]]
) -> tuple[Tensor, Tensor]:
    """`quantiser`'s scales one power up, x quantised under them."""
    scales = 2 * quantiser(x)[1]
    return encoded(x, scales, block, code), scales


def another_blocks_scale(x: Tensor) -> tuple[Tensor, Tensor]:
    """act_quant's values, each block's scale stored as the next block's."""
    values, scales = act_quant(x)
    rolled = scales.roll(1, dims=-1)
    return values / scales.repeat_interleave(FP8_BLOCK, -1) * rolled.repeat_interleave(FP8_BLOCK, -1), rolled


def rounded_toward_zero(x: Tensor) -> tuple[Tensor, Tensor]:
    """act_quant's scales, each quotient rounded toward zero."""
    scales = act_quant(x)[1]
    return encoded(x, scales, FP8_BLOCK, E4M3, toward_zero=True), scales


@pytest.mark.unit
@pytest.mark.assertion("QUANTRULE-1")
@pytest.mark.parametrize(
    ("quantised", "block", "code", "floor", "keeps"),
    [
        (act_quant, FP8_BLOCK, E4M3, FP8_AMAX_FLOOR, True),
        (fp4_quant, FP4_BLOCK, E2M1, FP4_AMAX_FLOOR, True),
        (at_the_tie_doubled, FP8_BLOCK, E4M3, FP8_AMAX_FLOOR, True),
        (lambda x: scaled_once_more(x, FP8_BLOCK, E4M3, act_quant), FP8_BLOCK, E4M3, FP8_AMAX_FLOOR, False),
        (lambda x: scaled_once_more(x, FP4_BLOCK, E2M1, fp4_quant), FP4_BLOCK, E2M1, FP4_AMAX_FLOOR, False),
        (lambda x: act_quant(x, amax_floor=1e-10), FP8_BLOCK, E4M3, FP8_AMAX_FLOOR, False),
        (another_blocks_scale, FP8_BLOCK, E4M3, FP8_AMAX_FLOOR, False),
        (rounded_toward_zero, FP8_BLOCK, E4M3, FP8_AMAX_FLOOR, False),
        (lambda x: (x.double(), act_quant(x)[1]), FP8_BLOCK, E4M3, FP8_AMAX_FLOOR, False),
    ],
    ids=[
        "deepseeks-act-quant",
        "deepseeks-fp4-act-quant",
        "a-tie-under-twice-its-scale",
        "an-fp8-scale-one-power-up",
        "an-fp4-scale-one-power-up",
        "the-floor-of-1e-10",
        "the-next-blocks-scale",
        "rounded-toward-zero",
        "left-unquantised",
    ],
)
def test_the_rule_keeps_deepseeks_quantisers_and_refuses_each_planted_defect(quantised, block, code, floor, keeps):
    """DeepSeek's CPU act_quant and fp4_act_quant keep the rule, and so does a block at a tie under twice its least
    scale; a scale one power up in either format, the floor of 1e-10 on the block under 1e-4, another block's scale,
    codes rounded toward zero or values left unquantised each break it. A rule that read only the values' error would
    pass the scale one power up, and one that held codes to their bits would refuse the tie."""
    x = rows()
    values, scales = quantised(x)
    found = outside_quantiser_rule(values, x, block=block, code=code, amax_floor=floor, scales=scales)
    assert (found is None) == keeps, found
