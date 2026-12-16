"""The tiny DeepSeek V4's seeded weights (WEIGHTS-1 to WEIGHTS-3).

For WEIGHTS-1, each tensor is drawn on the CPU from its own seed, whatever device and dtype torch makes tensors with
by default, so the plugin and the reference load the same values on any device; the gpu cases' drawn-once source
(`pluralis.testing.drawn_weights`) gives the same bytes, a copy at every ask. The GPU reference builds DeepSeek's
model with its device as torch's default, as DeepSeek's `generate.py` does, and asks the seeded weights for every
parameter inside that scope; a `meta` default device stands in for the GPU here, where a draw that follows the
default device yields a tensor with no data. `generate.py` also makes bf16 torch's default dtype, which the
reference driver sets around the forward.

For WEIGHTS-2, a quantised projection keeps V4 Flash's format, read back by DeepSeek's own readers. Those are the test
kit's CPU transcriptions of DeepSeek's GEMMs (`deepseek_v4_kernels`), which multiply by an identity input, and
convert.py's rule for `wo_a`. A `wo_a` kept in fp8 under `config.FP8_WO_A` reads back through the fp8 output latent's
CPU path, whose layout of the stored scales CUDA stages share. The inputs sit on each format's grid at a power-of-two
scale per block, the largest value of the format in every block, so the round trip is exact and each block's scale is
known by hand.

For WEIGHTS-3, the quantised configuration's fp8 blocks carry scales of their own, so MODEL-1 sees a GEMM read
another block's scale."""

import contextlib
from collections.abc import Iterator
from typing import Final

import pytest
import torch

from pluralis.engine import kernels
from pluralis.engine.kernels import fp8_wo_a
from pluralis.engine.plugins.deepseek_v4.config import CONFIGS, FP4_BLOCK, FP8_BLOCK, TINY_QUANTISED
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights, fp8_weight
from pluralis.engine.plugins.stored_forms import bf16_from_fp8
from pluralis.testing.drawn_weights import DrawnOnce
from pluralis.testing.reference.deepseek_v4 import cpu_kernels

E4M3: Final = torch.float8_e4m3fn
# why: values e4m3 holds exactly; 448 and -448, its largest, recur in every 128 x 128 block, so a block's largest
# magnitude is 448 times the block's power of two, and its scale is that power of two
E4M3_VALUES: Final = (448.0, -1.5, 0.25, 0.0, -3.5, 0.125, 20.0, -96.0, 1.0, -448.0, 2.5)
# why: the exponents of a [256, 256] weight's four blocks, a grid that is not symmetric, so a transposed read differs
FP8_EXPONENTS: Final = ((-12.0, -9.0), (-11.0, -10.0))
# why: `wo_a`'s groups and rank for FP8_EXPONENTS' [256, 256] weight: each 128-row scale block holds two groups of
# rank 64, as the tiny quantised V4's one block holds its two
WO_A_GROUPS: Final = 4
WO_A_RANK: Final = 64
# why: e2m1 grid values, adjacent ones distinct so a byte's two nibbles differ; 6, its largest, recurs in every block
E2M1_VALUES: Final = (6.0, -0.5, 1.0, -1.5, 2.0, 0.0, -3.0, 4.0, -6.0, 0.5, 3.0)
# why: the exponents of a [4, 128] weight's sixteen blocks of 32 values, with each row's four exponents all different.
FP4_EXPONENTS: Final = (
    (-7.0, -5.0, -8.0, -6.0),
    (-6.0, -8.0, -5.0, -7.0),
    (-5.0, -7.0, -6.0, -8.0),
    (-8.0, -6.0, -7.0, -5.0),
)

# why: one tensor of each weight kind, as (configuration, name, whether `wo_a` is kept in fp8 as a CUDA stage under
# `config.FP8_WO_A` keeps it)
NAMES = [
    pytest.param("deepseek-v4-tiny", "embed.weight", False, id="normal"),
    pytest.param("deepseek-v4-tiny", "layers.0.attn.q_norm.weight", False, id="norm"),
    pytest.param("deepseek-v4-tiny", "layers.0.ffn.gate.tid2eid", False, id="expert-ids"),
    pytest.param("deepseek-v4-tiny-quantised", "layers.0.attn.wq_a.weight", False, id="fp8-values"),
    pytest.param("deepseek-v4-tiny-quantised", "layers.0.attn.wq_a.scale", False, id="fp8-scales"),
    pytest.param("deepseek-v4-tiny-quantised", "layers.0.attn.wo_a.weight", False, id="fp8-as-bf16"),
    pytest.param("deepseek-v4-tiny-quantised", "layers.0.attn.wo_a.weight", True, id="wo-a-fp8-values"),
    pytest.param("deepseek-v4-tiny-quantised", "layers.0.attn.wo_a.scale", True, id="wo-a-fp8-scales"),
    pytest.param("deepseek-v4-tiny-quantised", "layers.2.ffn.experts.0.w1.weight", False, id="fp4-values"),
    pytest.param("deepseek-v4-tiny-quantised", "layers.2.ffn.experts.0.w1.scale", False, id="fp4-scales"),
]


@contextlib.contextmanager
def default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """torch's default dtype for the block, as DeepSeek's `generate.py` sets bf16."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def on_grid(
    values: tuple[float, ...], exponents: tuple[tuple[float, ...], ...], shape: tuple[int, int]
) -> torch.Tensor:
    """A bf16 weight of `shape` whose element (r, c) is values[(3r + c) % len(values)] times 2 to the exponent of its
    block, the blocks tiling the weight as `exponents` does."""
    rows, cols = shape
    index = (torch.arange(rows)[:, None] * 3 + torch.arange(cols)[None, :]) % len(values)
    grid = torch.tensor(exponents)
    block_rows, block_cols = rows // grid.size(0), cols // grid.size(1)
    scale = torch.exp2(grid.repeat_interleave(block_rows, 0).repeat_interleave(block_cols, 1))
    return (torch.tensor(values)[index] * scale).bfloat16()


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTS-1")
@pytest.mark.parametrize(("model_id", "name", "fp8_wo_a"), NAMES)
def test_a_weight_is_drawn_on_the_cpu_under_any_default_device(model_id, name, fp8_wo_a):
    """A weight drawn while torch's default device is another one has the plain CPU draw's bytes and stays on the CPU;
    the draw used to follow the default device, which on the GPU reference met the CPU generator and failed every
    reference comparison, and on another device would hand the plugin and the reference different values."""
    weights = SeededWeights(CONFIGS[model_id], fp8_wo_a=fp8_wo_a)
    expected = weights.tensor(name)

    with torch.device("meta"):
        drawn = weights.tensor(name)

    assert drawn.device == torch.device("cpu")
    assert torch.equal(drawn.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTS-1")
@pytest.mark.parametrize(("model_id", "name", "fp8_wo_a"), NAMES)
def test_a_weight_is_the_same_under_a_bf16_default_dtype(model_id, name, fp8_wo_a):
    """A weight drawn while bf16 is torch's default dtype, as DeepSeek's `generate.py` and the reference driver make
    it, has the bytes of the draw under float32. An expert-id table drawn from uniforms in the default dtype got
    other experts under bf16, and the reference would route tokens the plugin routes elsewhere."""
    weights = SeededWeights(CONFIGS[model_id], fp8_wo_a=fp8_wo_a)
    expected = weights.tensor(name)

    with default_dtype(torch.bfloat16):
        drawn = weights.tensor(name)

    assert drawn.dtype == expected.dtype
    assert torch.equal(drawn.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTS-1")
@pytest.mark.parametrize(("model_id", "name", "fp8_wo_a"), NAMES)
def test_a_weight_drawn_once_is_the_seeded_draw_in_a_tensor_of_its_own(model_id, name, fp8_wo_a):
    """The gpu cases' drawn-once source gives a weight with the seeded draw's dtype, shape and bytes at every ask, each
    ask in a tensor of its own, so a write to one leaves the next as drawn. A source that handed out its kept draw
    would carry one case's write into the next case's weights, and one that copied through another view would give
    the cases other weights than the seeded model's."""
    config = CONFIGS[model_id]
    expected = SeededWeights(config, fp8_wo_a=fp8_wo_a).tensor(name)
    source = DrawnOnce(config=config, device=torch.device("cpu"), fp8_wo_a=fp8_wo_a)

    source.tensor(name).view(torch.uint8).fill_(0xFF)
    again = source.tensor(name)

    assert (again.dtype, again.shape) == (expected.dtype, expected.shape)
    assert torch.equal(again.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTS-2")
def test_an_fp8_weight_keeps_its_values_with_one_power_of_two_scale_per_block():
    """A [256, 256] weight of e4m3 values at 2^-12, 2^-9, 2^-11 and 2^-10 per 128 x 128 block is stored with exactly
    those scales and multiplies back to itself through the reference's fp8 GEMM with an identity input. A scale
    applied twice, a block given its neighbour's scale, a transposed scale grid or a scale off its power of two
    changes it."""
    weight = on_grid(E4M3_VALUES, FP8_EXPONENTS, (256, 256))

    values, scales = fp8_weight(weight)
    product = cpu_kernels().fp8_gemm(torch.eye(256).to(E4M3), torch.ones(256, 2), values, scales)

    assert torch.equal(scales.float(), torch.exp2(torch.tensor(FP8_EXPONENTS)))
    assert torch.equal(product.t(), weight.float())


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTS-2")
def test_wo_a_in_bf16_is_its_fp8_values_times_their_block_scales():
    """`wo_a`, stored in fp8 and turned into bf16 by convert.py's rule, comes back as the weight it stored. A block
    multiplied by another block's scale, by the transposed grid's or by none changes it."""
    weight = on_grid(E4M3_VALUES, FP8_EXPONENTS, (256, 256))

    assert torch.equal(bf16_from_fp8(*fp8_weight(weight), FP8_BLOCK), weight)


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTS-2")
def test_wo_a_kept_in_fp8_reads_back_through_the_fp8_output_latent():
    """`wo_a` kept in fp8, a [256, 256] weight whose two 128-row scale blocks each hold two groups of rank 64, comes
    back as the weight it stored through the fp8 output latent on the CPU with an identity input: o quantised, the
    stored scales put into DeepGEMM's layout (`fp8_wo_a.weight_scales`, which CUDA stages run too) and the einsum. A
    row given another block's scale, a group reading its neighbour's rows or a scale off its power of two changes
    it."""
    weight = on_grid(E4M3_VALUES, FP8_EXPONENTS, (256, 256))
    values, scales = fp8_weight(weight)
    identity = torch.eye(256).unsqueeze(1).repeat(1, WO_A_GROUPS, 1).bfloat16()

    o_values, o_scales = fp8_wo_a.quantise(identity)
    layout = fp8_wo_a.weight_scales(scales, WO_A_GROUPS, WO_A_RANK)
    product = fp8_wo_a.einsum(o_values, o_scales, values.view(WO_A_GROUPS, WO_A_RANK, -1), layout)

    assert torch.equal(product.flatten(1).t(), weight)


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTS-2")
def test_a_packed_fp4_weight_decodes_to_its_values_low_nibble_first():
    """A [4, 128] weight of e2m1 values at a power of two per 32 values is stored with exactly those scales, and the
    reference's fp4 GEMM, which reads each byte's low nibble first as convert.py does, multiplies it back to itself
    with an identity input. Swapped nibbles, a sign in the wrong bit, another code table or another block's scale
    change it."""
    weight = on_grid(E2M1_VALUES, FP4_EXPONENTS, (4, 128))

    packed, scales = kernels.fp4_quant(weight, FP4_BLOCK)
    product = cpu_kernels().fp4_gemm(torch.eye(128).to(E4M3), torch.ones(128, 1), packed, scales)

    assert torch.equal(scales.float(), torch.exp2(torch.tensor(FP4_EXPONENTS)))
    assert torch.equal(product.t(), weight.float())


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTS-3")
def test_the_blocks_of_an_fp8_projection_carry_scales_of_their_own():
    """The twelve 128 x 128 blocks of DSpark's projection of the taps hold more than one scale, as V4 Flash's blocks
    do. N(0, 0.02) values alone give every block 2^-12, and MODEL-1 could not see a GEMM read another block's scale."""
    scales = SeededWeights(TINY_QUANTISED).tensor("mtp.0.main_proj.scale")

    assert scales.float().unique().numel() > 1
