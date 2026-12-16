"""The CPU kernels of DeepSeek's V4 reference model, in plain torch: the oracle's stand-ins for the tilelang kernels
of DeepSeek's `inference/kernel.py` (MIT, vendored as `tools/testing/vendor/deepseek_v4/kernel.py`) and for
`fast_hadamard_transform`.

`model.py` imports `act_quant`, `fp4_act_quant`, `fp8_gemm`, `fp4_gemm`, `sparse_attn` and `hc_split_sinkhorn` from
a module named `kernel`. The driver (`deepseek_v4`) registers this module under that name while `model.py` executes,
and binds the model's `rotate_activation` to `hadamard_transform`. Each function takes its namesake's arguments and
computes what that kernel computes, step by step in the kernel's order, with the loops over a kernel's thread blocks
written as tensor operations over the rows, heads and scale blocks they cover.

The quantisers floor each block's largest magnitude as the kernel does and divide the block by its scale. A
power-of-two scale is the kernel's `fast_round_scale`, read from the float's exponent and mantissa bits, and fp4 rounds
to the nearest e2m1 value with ties to the even code, as the hardware's conversion does. The GEMMs dequantise both
operands to fp32 and multiply there, where the kernels scale each partial product on the tensor cores, 128 wide in the
fp8 GEMM and 32 wide in the fp4 GEMM, whose weight scale covers 32 values, so a product carries fp32's rounding and not
the GPU's. The sparse attention walks each query's indices in the kernel's blocks of 64 with a running maximum and sum,
its probabilities rounded to bf16 before they meet the values, so -1 padding after the last index changes no value. The
engine's CPU operators (`pluralis.engine.kernels.reference`) compute the same steps from the same source, and MODEL-1
and MODEL-2 compare the two bit for bit and MODEL-3 within the error margins; this module imports none of the
engine's code, so the oracle never runs the code it grades.
"""

from typing import Final

import torch
from torch import Tensor

# why: kernel.py's fp8_max and fp4_max, the largest e4m3 and e2m1 magnitudes
E4M3_MAX: Final = 448.0
E2M1_MAX: Final = 6.0
# why: act_quant_kernel's floor on a block's largest magnitude, so an all-zero block still has a scale
E4M3_AMAX_FLOOR: Final = 1e-4
# why: fp4_quant_kernel's floor, 6 * 2^-126, so the scale amax / 6 stays a normal float
E2M1_AMAX_FLOOR: Final = 6 * 2.0**-126
# why: kernel.py's group sizes: an activation scale per 128 values of the reduced dim, an fp8 weight scale per
# 128 x 128 block, an fp4 weight scale per 32 values of a row
ACT_GROUP: Final = 128
WEIGHT_GROUP: Final = 32
# why: sparse_attn_kernel's `block`, the indices it gathers per step of its online softmax
ATTENTION_BLOCK: Final = 64
# why: an IEEE float32's 23 mantissa bits under 8 exponent bits, which fast_log2_ceil and fast_pow2 read and write
MANTISSA_BITS: Final = 23
MANTISSA_MASK: Final = (1 << MANTISSA_BITS) - 1
# why: e2m1 (OCP MX) holds a sign bit, two exponent bits of bias 1 and one mantissa bit, so code 1 is the subnormal
# 0.5 and codes 2 to 7 are 2^(e - 1) * (1 + m / 2) for the exponent field e from 1 to 3 and the mantissa bit m
E2M1_VALUES: Final = torch.tensor(
    [0.0, 0.5, *(2.0 ** (field - 1) * (1 + bit / 2) for field in (1, 2, 3) for bit in (0, 1))], dtype=torch.float32
)
# why: a code's top bit is its sign, and a byte holds two codes, the first in its low nibble, as float4_e2m1fn_x2
# packs them
E2M1_SIGN: Final = 8
E2M1_MAGNITUDE: Final = 7
NIBBLE_BITS: Final = 4
NIBBLE_MASK: Final = 0xF
# why: e2m1's spacing is 0.5 below 2, 1 from 2 to 4 and 2 from 4 to 6, its one subnormal and two normal binades
E2M1_BINADES: Final = (2.0, 4.0)
E2M1_STEPS: Final = (0.5, 1.0, 2.0)


def _ceil_power_of_two(x: Tensor) -> Tensor:
    """2^ceil(log2(x)) of positive normal fp32 values, as `fast_round_scale` finds it: the biased exponent, plus one
    where any mantissa bit is set, put back into an empty mantissa."""
    bits = x.view(torch.int32)
    exponent = bits >> MANTISSA_BITS
    inexact = (bits & MANTISSA_MASK) != 0
    return ((exponent + inexact.to(torch.int32)) << MANTISSA_BITS).view(torch.float32)


def _round_to_e2m1(x: Tensor) -> Tensor:
    """x in [-6, 6] rounded to the nearest e2m1 value, a tie to the even code, the sign kept on a zero: the step of
    x's binade times x over that step rounded half to even, both exact in fp32."""
    magnitude = x.abs()
    low, high = E2M1_BINADES
    fine, middle, coarse = E2M1_STEPS
    step = torch.where(magnitude < high, middle, torch.full_like(magnitude, coarse))
    step = torch.where(magnitude < low, fine, step)
    return (torch.round(magnitude / step) * step).copysign(x)


def _e2m1_codes(values: Tensor) -> Tensor:
    """The four-bit codes, as uint8, of values already on the e2m1 grid."""
    magnitude = torch.searchsorted(E2M1_VALUES, values.abs())
    return (magnitude | values.signbit().to(torch.int64) * E2M1_SIGN).to(torch.uint8)


def _e2m1_values(packed: Tensor) -> Tensor:
    """Packed e2m1 [..., k / 2] as fp32 [..., k], the low nibble of byte i first: the packing undone, then each
    code's magnitude with its sign."""
    data = packed.view(torch.uint8)
    codes = torch.empty(*data.shape[:-1], 2 * data.size(-1), dtype=torch.uint8, device=data.device)
    codes[..., 0::2] = data & NIBBLE_MASK
    codes[..., 1::2] = data >> NIBBLE_BITS
    magnitude = E2M1_VALUES[(codes & E2M1_MAGNITUDE).long()]
    return torch.where((codes & E2M1_SIGN) != 0, -magnitude, magnitude)


def _scaled_blocks(x: Tensor, block_size: int, floor: float, largest: float) -> tuple[Tensor, Tensor]:
    """x's last dim cut into blocks [..., n / block_size, block_size] in fp32, and each block's largest magnitude,
    floored at `floor`, times the fp32 reciprocal of `largest` ([..., n / block_size, 1]), as both quantisers start
    their scale."""
    blocks = x.float().reshape(*x.shape[:-1], -1, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(floor)
    return blocks, amax * (1 / largest)


def _dequantised_rows(values: Tensor, scales: Tensor, group: int) -> Tensor:
    """values [..., k] times their scales [..., ceil(k / group)], each scale spread over its group, in fp32, the last
    group cut to k as kernel.py's `T.ceildiv` scale grids allow."""
    return values.float() * scales.float().repeat_interleave(group, dim=-1)[..., : values.size(-1)]


def _normalise_(comb: Tensor, dim: int, eps: float) -> Tensor:
    """comb divided in place along `dim` by its sum there plus `eps`, one Sinkhorn normalisation of
    hc_split_sinkhorn_kernel, which divides its own fragment in place."""
    return comb.div_(comb.sum(dim=dim, keepdim=True).add_(eps))


def act_quant(
    x: Tensor,
    block_size: int = ACT_GROUP,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    inplace: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """`act_quant` of kernel.py: x's last dim in fp8 e4m3 with a scale per `block_size` values, the scales in
    `scale_dtype`, rounded up to a power of two when `scale_fmt` is set; or, with `inplace`, x quantised and
    dequantised in its own dtype and returned."""
    blocks, scale = _scaled_blocks(x, block_size, E4M3_AMAX_FLOOR, E4M3_MAX)
    if scale_fmt is not None:
        scale = _ceil_power_of_two(scale)
    codes = (blocks / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    if inplace:
        return x.copy_((codes.float() * scale).flatten(-2))
    return codes.flatten(-2), scale.flatten(-2).to(scale_dtype)


def fp4_act_quant(x: Tensor, block_size: int = WEIGHT_GROUP, inplace: bool = False) -> Tensor | tuple[Tensor, Tensor]:
    """`fp4_act_quant` of kernel.py: x's last dim in e2m1, packed two to a byte as float4_e2m1fn_x2, with an e8m0
    power-of-two scale per `block_size` values; or, with `inplace`, x quantised and dequantised in its own dtype and
    returned."""
    blocks, quotient = _scaled_blocks(x, block_size, E2M1_AMAX_FLOOR, E2M1_MAX)
    scale = _ceil_power_of_two(quotient)
    values = _round_to_e2m1((blocks / scale).clamp(-E2M1_MAX, E2M1_MAX))
    if inplace:
        return x.copy_((values * scale).flatten(-2))
    codes = _e2m1_codes(values).flatten(-2)
    packed = codes[..., 0::2] | (codes[..., 1::2] << NIBBLE_BITS)
    return packed.view(torch.float4_e2m1fn_x2), scale.flatten(-2).to(torch.float8_e8m0fnu)


def fp8_gemm(a: Tensor, a_s: Tensor, b: Tensor, b_s: Tensor, scale_dtype: torch.dtype = torch.float32) -> Tensor:
    """`fp8_gemm` of kernel.py: a [..., k] e4m3 with a scale per 128 values, times b [n, k] e4m3 with a scale per
    128 x 128 block, transposed, in torch's default dtype. `scale_dtype` names the scales' storage, fp32 or e8m0,
    which `Tensor.float` reads either way."""
    rows, width = b.shape
    block_scales = b_s.float().repeat_interleave(ACT_GROUP, dim=0).repeat_interleave(ACT_GROUP, dim=1)
    weight = b.float() * block_scales[:rows, :width]
    product = torch.matmul(_dequantised_rows(a, a_s, ACT_GROUP), weight.mT)
    return product.to(torch.get_default_dtype())


def hc_split_sinkhorn(
    mixes: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """`hc_split_sinkhorn` of kernel.py: a hyper-connection mixer mixes [b, s, (2 + hc) * hc] fp32 split into the pre
    weights [b, s, hc], the post weights [b, s, hc] and the combination [b, s, hc, hc], whose rows sum to about 1 and
    whose columns to about 1 after `sinkhorn_iters` column normalisations. The combination opens with a softmax over
    each row with `eps` added after it and a column normalisation; each later round divides each row, then each
    column, by its sum plus `eps`."""
    widths = [hc_mult, hc_mult, hc_mult * hc_mult]
    pre_mix, post_mix, comb_mix = torch.split(mixes, widths, dim=-1)
    pre_base, post_base, comb_base = torch.split(hc_base, widths)
    pre_scale, post_scale, comb_scale = hc_scale.unbind()
    pre = torch.sigmoid(pre_mix * pre_scale + pre_base) + eps
    post = torch.sigmoid(post_mix * post_scale + post_base) * 2
    logits = (comb_mix * comb_scale + comb_base).reshape(*mixes.shape[:-1], hc_mult, hc_mult)
    comb = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    comb = _normalise_(comb.div_(comb.sum(dim=-1, keepdim=True)).add_(eps), -2, eps)
    rounds = sinkhorn_iters - 1
    for _ in range(rounds):
        comb = _normalise_(_normalise_(comb, -1, eps), -2, eps)
    return pre, post, comb


def fp4_gemm(a: Tensor, a_s: Tensor, b: Tensor, b_s: Tensor, scale_dtype: torch.dtype = torch.float32) -> Tensor:
    """`fp4_gemm` of kernel.py: a [..., k] e4m3 with a scale per 128 values, times b [n, k / 2] packed e2m1 with an
    e8m0 scale per 32 values of each row, transposed, in torch's default dtype. `scale_dtype` names the activation
    scales' storage, which `Tensor.float` reads either way."""
    weight = _dequantised_rows(_e2m1_values(b), b_s, WEIGHT_GROUP)
    product = torch.matmul(_dequantised_rows(a, a_s, ACT_GROUP), weight.mT)
    return product.to(torch.get_default_dtype())


def sparse_attn(q: Tensor, kv: Tensor, attn_sink: Tensor, topk_idxs: Tensor, softmax_scale: float) -> Tensor:
    """`sparse_attn` of kernel.py: each query q [b, m, h, d] in bf16 attends over the rows of kv [b, n, d] that its
    indices topk_idxs [b, m, topk] name, -1 naming none, with the per-head sink attn_sink [h] fp32 added to the
    softmax's denominator; the result is [b, m, h, d] in q's dtype.

    The kernel's loop over blocks of 64 indices stays a loop. Each step scores the block in fp32, scales it, raises
    the running maximum, rescales the running sum and output by the exponential of the old maximum minus the new one,
    and adds the block's exponentials to the sum and, rounded to bf16, their product with the values to the output.
    A first block whose indices are all -1 gives NaN, as the kernel's does."""
    batch, queries, _, width = q.shape
    picks = topk_idxs.size(-1)
    indices = torch.nn.functional.pad(topk_idxs, (0, -picks % ATTENTION_BLOCK), value=-1).long()
    # why: one table of every batch's rows, so each step loads its block's rows with one index_select, as the kernel
    # loads only the block it scores
    table = kv.reshape(-1, width)
    named = indices.clamp_min(0) + torch.arange(batch, device=kv.device).mul(kv.size(1)).reshape(batch, 1, 1)
    query = q.float()
    best = query.new_full(query.shape[:-1], float("-inf"))
    total = query.new_zeros(query.shape[:-1])
    out = torch.zeros_like(query)
    for start in range(0, indices.size(-1), ATTENTION_BLOCK):
        valid = indices[:, :, start : start + ATTENTION_BLOCK] >= 0
        loaded = table.index_select(0, named[:, :, start : start + ATTENTION_BLOCK].flatten())
        block = torch.where(valid[..., None], loaded.reshape(batch, queries, -1, width), 0).float()
        scores = torch.where(valid[:, :, None], torch.matmul(query, block.mT), float("-inf")) * softmax_scale
        raised = torch.maximum(best, scores.amax(dim=-1))
        rescale = torch.exp(best - raised)
        weights = torch.exp(scores - raised[..., None])
        total = total * rescale + weights.sum(dim=-1)
        out = out * rescale[..., None] + torch.matmul(weights.bfloat16().float(), block)
        best = raised
    total = total + torch.exp(attn_sink - best)
    return out.div(total[..., None]).type_as(q)


def hadamard_transform(x: Tensor, scale: float = 1.0) -> Tensor:
    """`hadamard_transform` of fast_hadamard_transform: x's last dim, a power of two, times the Sylvester-ordered
    Hadamard matrix and then `scale`, in fp32, in x's dtype. The butterflies pair values a stride apart, from stride 1
    upwards, as that library's kernel orders them; each turns a pair (u, v) into (u + v, u - v)."""
    y = x.float()
    for level in range(x.size(-1).bit_length() - 1):
        halves = y.reshape(*y.shape[:-1], -1, 2, 1 << level)
        u, v = halves.unbind(-2)
        y = torch.cat((u + v, u - v), dim=-1).reshape(x.shape)
    return y.mul(scale).to(x.dtype)
