"""The W4A8 oracle of MiMo-V2's routed experts (MORACLE-1): the formats it computes in, by a case derived by hand, and
its reach, against the CPU torch arm and three arms with a planted defect at the tiny MiMo's expert shapes."""

from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.kernels import mimo_layer, reference
from pluralis.engine.kernels.mimo_layer import ActivationScales, ExpertBank
from pluralis.engine.plugins.mimo_v2.config import TINY
from pluralis.testing import mimo_w4a8
from pluralis.testing.reference import outside_gate, outside_kernel_rule

type Quantiser = Callable[[Tensor], tuple[Tensor, Tensor]]
ROWS = 32
BLOCK = 128
POW2 = ActivationScales.POW2
E8M0 = torch.float8_e8m0fnu


def packed(codes: dict[tuple[int, int], int], rows: int, cols: int) -> Tensor:
    """E2M1 codes at (row, col), zero elsewhere, packed two a byte, col 2i in byte i's low nibble."""
    nibbles = torch.zeros(rows, cols, dtype=torch.uint8)
    for (row, col), code in codes.items():
        nibbles[row, col] = code
    return (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).view(torch.float4_e2m1fn_x2)


def scales(codes: dict[tuple[int, int], int], rows: int, cols: int) -> Tensor:
    """E8M0 codes at (row, block of 32), 127 (a scale of 1) elsewhere."""
    held = torch.full((rows, cols // 32), 127, dtype=torch.uint8)
    for (row, block), code in codes.items():
        held[row, block] = code
    return held.view(E8M0)


@pytest.mark.unit
@pytest.mark.assertion("MORACLE-1")
def test_one_expert_gives_the_output_derived_by_hand():
    """One token through one expert of width 128, its down rows the identity. x's block scales by 2^-6 (4 / 448 rounds
    up to it), so 0.296875 becomes 19, a tie, and rounds to 20, 0.3125. Gate rows 0 to 2 give 16, whose SiLU rounds to
    16 in bf16. Up row 0 gives 4 * 0.25 + 0.3125 = 1.3125 and row 1 4 * 0.0625 + 0.3125 = 0.5625, each weight under its
    own block's scale; row 2 gives 0.25 + 0.0390625 + 0.0068359375 = 0.2958984375, a bf16 tie that rounds to 0.296875.
    The products 21, 9 and 4.75 share the scale 2^-4 (21 / 448 rounds up to it): 336 rounds to 320 at a tie, 144 is
    exact and 76 rounds to 80 at a tie, so the output is 20, 9 and 5. An oracle that truncated x would give 8 for the
    second, one that kept the up product unrounded 4.5 for the third, one under fp32 scales 21 for the first, and one
    that read a code's nibbles the other way round or a weight under another block's scale something else again."""
    hidden = inter = BLOCK
    x = torch.zeros(1, hidden, dtype=torch.bfloat16)
    x[0, 0], x[0, 33], x[0, 64] = 4.0, 0.296875, 0.013671875
    # why: E2M1 codes 1, 2 and 6 are 0.5, 1 and 4; E8M0 codes 124, 125 and 126 are 2^-3, 2^-2 and 2^-1
    gate_up = {(0, 0): 6, (1, 0): 6, (2, 0): 6, (128, 0): 1, (128, 33): 2, (129, 0): 1, (129, 33): 2}
    gate_up |= {(130, 0): 1, (130, 33): 2, (130, 64): 1}
    gate_up_scales = {(128, 0): 126, (129, 0): 124, (130, 0): 124, (130, 1): 124}
    bank = ExpertBank(
        w13=packed(gate_up, 2 * inter, hidden)[None],
        w13_scale=scales(gate_up_scales, 2 * inter, hidden)[None],
        w2=packed({(row, row): 2 for row in range(hidden)}, hidden, inter)[None],
        w2_scale=scales({}, hidden, inter)[None],
    )
    expected = torch.zeros(1, 1, hidden, dtype=torch.float64)
    expected[0, 0, :3] = torch.tensor([20.0, 9.0, 5.0])
    out = mimo_w4a8.routed_experts(x, torch.zeros(1, 1, dtype=torch.long), bank)
    assert torch.equal(out, expected)


@pytest.fixture(scope="module")
def operands() -> tuple[Tensor, Tensor, ExpertBank, Tensor]:
    """x [32, hidden] in bf16, each token's two distinct experts, a bank at the tiny MiMo's shapes with every fp4 code
    drawn and E8M0 scales 2^-9 to 2^-4, and the oracle's output over them, [32, 2 * hidden]."""
    generator = torch.Generator().manual_seed(3)
    hidden, inter, experts = TINY.hidden_size, TINY.moe_intermediate_size, TINY.n_routed_experts

    def codes(rows: int, cols: int) -> Tensor:
        drawn = torch.randint(0, 256, (experts, rows, cols // 2), generator=generator, dtype=torch.uint8)
        return drawn.view(torch.float4_e2m1fn_x2)

    def exponents(rows: int, cols: int) -> Tensor:
        drawn = torch.randint(-9, -3, (experts, rows, cols // 32), generator=generator) + 127
        return drawn.to(torch.uint8).view(E8M0)

    x = torch.randn(ROWS, hidden, generator=generator).bfloat16()
    bank = ExpertBank(
        w13=codes(2 * inter, hidden),
        w13_scale=exponents(2 * inter, hidden),
        w2=codes(hidden, inter),
        w2_scale=exponents(hidden, inter),
    )
    ids = torch.rand(ROWS, experts, generator=generator).argsort(dim=-1)[:, : TINY.num_experts_per_tok]
    return x, ids, bank, mimo_w4a8.routed_experts(x, ids, bank).view(ROWS, -1)


def torch_arm(x: Tensor, ids: Tensor, bank: ExpertBank) -> Tensor:
    """The routed experts' torch arm, the CPU stage's, from x's rows quantised as a stage quantises them."""
    values, held = mimo_layer.quantise(x, POW2)
    return mimo_layer.experts(values, held, ids, bank).view(x.size(0), -1)


@pytest.mark.unit
@pytest.mark.assertion("MORACLE-1")
def test_the_torch_arm_meets_kernel_1_and_rounds_within_a_unit_of_the_oracle(operands):
    """The CPU torch arm, which rounds as Xiaomi's code and quantises as MiMo's served experts do, is within KERNEL-1's
    gate of the oracle (a relative error of at most 0.02, a cosine of at least 0.9999), and each row's largest error is
    within one bf16 unit at the row's largest value, its own output's rounding. An oracle that kept the gate and up or
    the SwiGLU product unrounded, rounded the SwiGLU once, or quantised under other scales or blocks would move each
    row by several units, since a bf16 unit before the quantiser moves an E4M3 code a unit about one time in 16."""
    x, ids, bank, oracle = operands
    out = torch_arm(x, ids, bank)
    unit = torch.finfo(torch.bfloat16).eps * torch.exp2(torch.floor(torch.log2(oracle.abs().amax(dim=1))))
    assert outside_gate(out.double(), oracle) is None
    assert ((out.double() - oracle).abs().amax(dim=1) <= unit).all()


def toward_zero(product: Tensor) -> tuple[Tensor, Tensor]:
    """The quantiser with each E4M3 value that rounding moved away from zero stepped back one code toward it."""
    values, held = mimo_layer.quantise(product, POW2)
    quotients = product.float().unflatten(-1, (-1, BLOCK)) / held.float()[..., None]
    codes = values.view(torch.uint8).unflatten(-1, (-1, BLOCK))
    away = values.float().unflatten(-1, (-1, BLOCK)).abs() > quotients.abs()
    return torch.where(away, codes - 1, codes).flatten(-2).view(torch.float8_e4m3fn), held


DEFECTS: dict[str, Quantiser] = {
    "swiglu-under-fp32-scales": lambda product: mimo_layer.quantise(product, ActivationScales.FP32),
    "swiglu-unquantised": lambda product: (product.float(), torch.ones(product.size(0), product.size(1) // BLOCK)),
    "swiglu-rounded-toward-zero": toward_zero,
}


@pytest.mark.unit
@pytest.mark.assertion("MORACLE-1")
@pytest.mark.parametrize("defect", list(DEFECTS), ids=list(DEFECTS))
def test_an_arm_with_a_wrong_rounding_or_scale_fails_both_checks(operands, defect):
    """The torch arm with its SwiGLU output quantised under fp32 scales, left in bf16, or rounded toward zero falls
    outside MKERNEL-1's rule against the oracle (each row's error at most 4 times the torch arm's) and outside
    KERNEL-1's gate."""
    x, ids, bank, oracle = operands
    picks, flat = ids.size(1), ids.reshape(-1)
    # why: each token's row repeated for its slots through its bytes, since FP8 and E8M0 have few kernels of their own
    quantised = mimo_layer.quantise(x, POW2)
    values, held = (t.view(torch.uint8).repeat_interleave(picks, 0).view(t.dtype) for t in quantised)
    both = reference.routed_fp4_gemm(values, held, bank.w13, bank.w13_scale, flat)
    inter = both.size(1) // 2
    hidden, hidden_scales = DEFECTS[defect](F.silu(both[:, :inter]) * both[:, inter:])
    out = reference.routed_fp4_gemm(hidden, hidden_scales, bank.w2, bank.w2_scale, flat).view(x.size(0), -1)
    assert outside_kernel_rule(out, torch_arm(x, ids, bank), oracle) is not None
    assert outside_gate(out.double(), oracle) is not None
