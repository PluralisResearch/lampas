"""The CPU operator functions of the DeepSeek V4 layer code, in plain torch.

Each transcribes a tilelang kernel of DeepSeek's `inference/kernel.py` (MIT, DeepSeek; vendored under
`kernels/vendor/deepseek_v4/`), a step of its `inference/model.py` or `fast_hadamard_transform`, step by step in the
source's order, with a kernel's loops over its thread blocks written as tensor operations over the rows, heads and
scale blocks they cover. The test kit's oracle (`pluralis.testing.reference.deepseek_v4_kernels`) transcribes the same
kernels for DeepSeek's own model, and MODEL-1 to MODEL-3 hold the stage and the drafter
within the error margins of a bf16 and a float64 run of the reference.

The quantisers floor each block's largest magnitude as the kernels do and divide the block by its scale. A power-of-two
scale is `fast_round_scale`'s, 2^ceil(log2(amax / max)) read from the float's exponent and mantissa bits, and fp4
rounds to the nearest e2m1 value with ties to the even code, as the hardware's conversion does. The GEMMs dequantise
both operands to fp32 and multiply there, where the kernels scale each partial product on the tensor cores, 128 wide in
the fp8 GEMM and 32 wide in the fp4 GEMM, whose weight scale covers 32 values, so a product carries fp32's rounding and
not the GPU's. The sparse attention walks each query's indices in the kernel's blocks of 64 with a running maximum and
sum, its probabilities rounded to bf16 before they meet the values, so -1 padding after the last index changes no
value.

Changed from the sources: typed signatures; each quantiser split in two (`act_quant` and `fp4_simulate` quantise and
dequantise in place, in the input's dtype; `fp8_quant` and `fp4_quant` return the values and their scales); the GEMMs
return bf16, the dtype DeepSeek's `generate.py` makes torch's default, where kernel.py returns the default dtype; and
the Hadamard rotation takes its orthonormal scale itself. Added: `ordered_topk`, the tie order both top-k sites share;
`routed_fp4_gemm`, the routed experts' GEMM from a bank, `fp4_gemm` one slot at a time; the `wo_a` einsum's quantiser,
weight scales and product in DeepGEMM's layouts; and the attention's norms, rotations and ring write as vLLM's kernels
compute them (`q_kv_rms_norm`, `qnorm_rope_kv_insert`), which KERNEL-1 holds those kernels to.
"""

from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

FP8_MAX: Final = 448.0
FP4_MAX: Final = 6.0
# why: act_quant_kernel's floor on a block's largest magnitude, so an all-zero block still has a scale
FP8_AMAX_FLOOR: Final = 1e-4
# why: fp4_quant_kernel's floor, 6 * 2^-126, so the scale amax / 6 stays a normal float
FP4_AMAX_FLOOR: Final = 6 * 2.0**-126
# why: the floor of the released `wo_a` quantisers, SGLang's (LOCAL_ABSMAX_ABS) and vLLM's (eps), which the fp8 `wo_a`
# serves; it differs from V4's own floor only for a block whose largest magnitude is under 1e-4
WO_A_AMAX_FLOOR: Final = 1e-10
# why: DeepGEMM reads e8m0 scales four to an int32 word, scale k in byte k % 4 of word k // 4 (little-endian)
E8M0_PER_WORD: Final = 4
# why: e2m1's magnitudes by code (OCP MX, DeepSeek's convert.py `FP4_TABLE`). Below its sign bit, the code's fourth, a
# code holds two exponent bits of bias 1 and one mantissa bit, so code 1 is the subnormal 0.5 and codes 2 to 7 are
# 2^(e - 1) * (1 + m / 2) for the exponent field e from 1 to 3 and the mantissa bit m; a byte holds two codes, the
# first in its low nibble
E2M1: Final = (0.0, 0.5, *(2.0 ** (field - 1) * (1 + bit / 2) for field in (1, 2, 3) for bit in (0, 1)))
E2M1_SIGN: Final = 8
E2M1_MAGNITUDE: Final = 7
NIBBLE_BITS: Final = 4
NIBBLE_MASK: Final = 0x0F
# why: the magnitudes as a CPU tensor made once, so reading codes builds no tensor from host values, which a CUDA graph
# cannot capture and the capture audit (GRAPH-3) counts as a drain; these functions only get CPU tensors (`kernels`
# dispatches by device), so the table is read where it is, with no `.to()` the audit would count as a transfer
E2M1_GRID: Final = torch.tensor(E2M1, dtype=torch.float32)
# why: each e2m1 magnitude doubled is a whole number from 0 to 12, so 13 entries map a magnitude to its code with one
# lookup; the entries no magnitude names stay 0
E2M1_CODE_BY_DOUBLED_MAGNITUDE: Final = torch.zeros(int(2 * E2M1[-1]) + 1, dtype=torch.uint8).index_put_(
    (E2M1_GRID.mul(2).long(),), torch.arange(len(E2M1), dtype=torch.uint8)
)
# why: e2m1's spacing is 0.5 below 2, 1 from 2 to 4 and 2 from 4 to 6, its one subnormal and two normal binades
E2M1_BINADES: Final = (2.0, 4.0)
E2M1_STEPS: Final = (0.5, 1.0, 2.0)
# why: an IEEE float32's 23 mantissa bits under its exponent, which kernel.py's fast_log2_ceil and fast_pow2 read and
# write
MANTISSA_BITS: Final = 23
MANTISSA_MASK: Final = (1 << MANTISSA_BITS) - 1
# why: kernel.py's scale groups. An fp8 input has one scale per 128 values of the reduced dim, an fp8 weight one per
# 128 x 128 block, an fp4 weight one per 32 values of each row
GEMM_BLOCK: Final = 128
FP4_WEIGHT_BLOCK: Final = 32
# why: sparse_attn_kernel's `block`, the indices it gathers per step of its online softmax
SPARSE_BLOCK: Final = 64
# why: a key tensor [b, s, d] has no head dim, a query [b, s, h, d] has one; the frequencies broadcast accordingly
RANK_WITHOUT_HEADS: Final = 3


def _ceil_power_of_two(x: Tensor) -> Tensor:
    """2^ceil(log2(x)) of positive normal fp32 values, as kernel.py's `fast_round_scale` finds it: the biased exponent,
    one higher where any mantissa bit is set, over an empty mantissa. A full mantissa added to the bits carries into
    the exponent exactly when a mantissa bit is set, and clearing the mantissa then leaves that power of two."""
    return ((x.view(torch.int32) + MANTISSA_MASK) & ~MANTISSA_MASK).view(torch.float32)


def _e4m3_blocks(x: Tensor, block_size: int, *, round_scale: bool, amax_floor: float) -> tuple[Tensor, Tensor]:
    """x's last dim in blocks of `block_size` values as fp8 e4m3, [..., n / block_size, block_size], and their fp32
    scales [..., n / block_size, 1]: each block's largest magnitude, floored at `amax_floor`, times the fp32
    reciprocal of 448, rounded up to a power of two with `round_scale` (DeepSeek's `scale_fmt` "ue8m0")."""
    blocks = x.float().unflatten(-1, (-1, block_size))
    scale = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(amax_floor) * (1 / FP8_MAX)
    if round_scale:
        scale = _ceil_power_of_two(scale)
    return (blocks / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale


def act_quant(x: Tensor, block_size: int, *, round_scale: bool) -> None:
    """Simulate fp8 e4m3 in place, with one scale per `block_size` elements of the last dim. It quantises, then
    dequantises.

    `round_scale` takes the power-of-two scale (DeepSeek's `scale_fmt` "ue8m0"); otherwise the scale is the block's
    largest magnitude times the fp32 reciprocal of 448. `x` may be a view, since the result is copied back into it.
    """
    values, scale = _e4m3_blocks(x, block_size, round_scale=round_scale, amax_floor=FP8_AMAX_FLOOR)
    x.copy_((values.float() * scale).flatten(-2))


def fp8_quant(
    x: Tensor, block_size: int, *, round_scale: bool, scale_dtype: torch.dtype, amax_floor: float = FP8_AMAX_FLOOR
) -> tuple[Tensor, Tensor]:
    """Quantise to fp8 e4m3 as a GEMM's input: the values [..., n] and one scale per `block_size` elements of the last
    dim, [..., n / block_size] in `scale_dtype`, chosen as `act_quant` chooses it, each block's largest magnitude
    floored at `amax_floor`."""
    values, scale = _e4m3_blocks(x, block_size, round_scale=round_scale, amax_floor=amax_floor)
    return values.flatten(-2), scale.flatten(-2).to(scale_dtype)


def pack_e8m0(scales: Tensor) -> Tensor:
    """e8m0 scales [..., n] packed four to an int32 word, [..., ceil(n / 4)], as DeepGEMM reads them: scale k in byte
    k % 4 of word k // 4, the bytes past the last scale zero."""
    codes = scales.contiguous().view(torch.uint8)
    return F.pad(codes, (0, -codes.size(-1) % E8M0_PER_WORD)).view(torch.int32)


def unpack_e8m0(words: Tensor, count: int) -> Tensor:
    """The first `count` e8m0 scales of each row of packed words [..., ceil(count / 4)] (`pack_e8m0`'s inverse), from
    words in any layout."""
    # why: a copy into fresh row-major storage, since `contiguous` keeps the strides of a one-word row stored rows
    # innermost, and viewing int32 as bytes needs a last stride of 1
    row_major = torch.empty(words.shape, dtype=words.dtype, device=words.device).copy_(words)
    return row_major.view(torch.uint8)[..., :count].view(torch.float8_e8m0fnu)


def fp8_wo_a_quant(o: Tensor) -> tuple[Tensor, Tensor]:
    """o [t, g, d] in bf16 quantised to fp8 e4m3 values [t, g, d] with one power-of-two scale per 128 values, each
    block's largest magnitude floored at WO_A_AMAX_FLOOR, as V4's `wo_a` einsum takes its input. The scales come packed
    (`pack_e8m0`) as [t, g, ceil(d / 512)] int32 words, the view DeepGEMM reads of storage [g, ceil(d / 512), t rounded
    up to 4], so a group's words sit in a block of their own, rows innermost; the rows past t are zero."""
    rows, groups, _ = o.shape
    values, scales = fp8_quant(
        o, GEMM_BLOCK, round_scale=True, scale_dtype=torch.float8_e8m0fnu, amax_floor=WO_A_AMAX_FLOOR
    )
    words = pack_e8m0(scales)
    storage = words.new_zeros(groups, words.size(-1), -(-rows // E8M0_PER_WORD) * E8M0_PER_WORD)
    storage[:, :, :rows] = words.permute(1, 2, 0)
    return values, storage.transpose(-1, -2)[:, :rows].transpose(0, 1)


def wo_a_weight_scales(scale: Tensor, groups: int, rank: int) -> Tensor:
    """`wo_a`'s stored scales [ceil(groups * rank / 128), d / 128], one e8m0 per 128 x 128 block of its weight
    [groups * rank, d], as DeepGEMM's einsum reads them: each row's own copy of its block's scales, packed
    (`pack_e8m0`) into [groups, rank, ceil(d / 512)] int32 words stored rows innermost
    (`deep_gemm.transform_sf_into_required_layout` for a 128 x 128 recipe). A rank under 128, as the tiny quantised
    V4's 64, puts several groups in one block of rows."""
    per_row = scale.view(torch.uint8).repeat_interleave(GEMM_BLOCK, 0)[: groups * rank]
    words = pack_e8m0(per_row).view(groups, rank, -1)
    # why: strides set outright, since `contiguous` keeps a one-word row's strides, which DeepGEMM's check refuses
    rows_innermost = (words.size(-1) * rank, 1, rank)
    return torch.empty_strided(words.shape, rows_innermost, dtype=words.dtype, device=words.device).copy_(words)


def _round_to_e2m1(x: Tensor) -> Tensor:
    """x in [-6, 6] rounded to the nearest e2m1 value, a tie to the even code, a zero keeping x's sign: x over its
    binade's step, rounded half to even, times the step, each step exact in fp32."""
    magnitude = x.abs()
    low, high = E2M1_BINADES
    fine, middle, coarse = E2M1_STEPS
    step = torch.where(magnitude < high, middle, torch.full_like(magnitude, coarse))
    step = torch.where(magnitude < low, fine, step)
    return (torch.round(magnitude / step) * step).copysign(x)


def _e2m1_blocks(x: Tensor, block_size: int) -> tuple[Tensor, Tensor]:
    """x's last dim in blocks of `block_size` values on the e2m1 grid, in fp32 [..., n / block_size, block_size], and
    their scales [..., n / block_size, 1]: the power of two at or above the block's largest magnitude, floored at
    FP4_AMAX_FLOOR, times the fp32 reciprocal of 6."""
    blocks = x.float().unflatten(-1, (-1, block_size))
    scale = _ceil_power_of_two(blocks.abs().amax(dim=-1, keepdim=True).clamp_min(FP4_AMAX_FLOOR) * (1 / FP4_MAX))
    return _round_to_e2m1((blocks / scale).clamp(-FP4_MAX, FP4_MAX)), scale


def fp4_simulate(x: Tensor, block_size: int) -> None:
    """Simulate fp4 e2m1 in place: one power-of-two scale per `block_size` elements of the last dim, quantise,
    dequantise; the result is copied back into `x`."""
    values, scale = _e2m1_blocks(x, block_size)
    x.copy_((values * scale).flatten(-2))


def fp4_quant(x: Tensor, block_size: int) -> tuple[Tensor, Tensor]:
    """Quantise to packed fp4 e2m1. Two codes share a byte, the first in the low nibble, and each sign is in its code's
    top bit. The output is [..., n / 2] as `float4_e2m1fn_x2`, with one e8m0 scale per `block_size` elements of the
    last dim, [..., n / block_size], chosen as `fp4_simulate` chooses it."""
    values, scale = _e2m1_blocks(x, block_size)
    signs = values.signbit().to(torch.uint8) * E2M1_SIGN
    codes = (E2M1_CODE_BY_DOUBLED_MAGNITUDE[values.abs().mul(2).long()] | signs).flatten(-2)
    packed = codes[..., 0::2] | (codes[..., 1::2] << NIBBLE_BITS)
    return packed.view(torch.float4_e2m1fn_x2), scale.flatten(-2).to(torch.float8_e8m0fnu)


def _dequantise(values: Tensor, scales: Tensor, block_size: int) -> Tensor:
    """values [..., k] times their scales [..., ceil(k / block_size)], each scale spread over its block, in fp32; a
    last block shorter than `block_size` takes its scale's first values, as kernel.py's ceil-divided scale grids do."""
    spread = scales.float().repeat_interleave(block_size, dim=-1)
    return values.float() * spread.narrow(-1, 0, values.size(-1))


def _e2m1_values(packed: Tensor) -> Tensor:
    """Packed fp4 e2m1 [n, k / 2] as fp32 values [n, k]: byte i holds values 2i and 2i + 1 in its low and its high
    nibble, as DeepSeek's convert.py reads a V4 checkpoint's int8 experts, and a code's top bit is its sign."""
    data = packed.view(torch.uint8)
    codes = torch.empty(*data.shape[:-1], 2 * data.size(-1), dtype=torch.uint8, device=data.device)
    codes[..., 0::2] = data & NIBBLE_MASK
    codes[..., 1::2] = data >> NIBBLE_BITS
    magnitude = E2M1_GRID[(codes & E2M1_MAGNITUDE).long()]
    return torch.where((codes & E2M1_SIGN) != 0, -magnitude, magnitude)


def fp8_gemm(a: Tensor, a_scale: Tensor, b: Tensor, b_scale: Tensor) -> Tensor:
    """a [..., k] in fp8 e4m3 with a_scale [..., ceil(k / 128)], times b [n, k] in fp8 e4m3 with b_scale
    [ceil(n / 128), ceil(k / 128)], transposed, giving [..., n] in bf16. Both operands are dequantised to fp32 and
    multiplied there."""
    rows, width = b.shape
    block_scales = b_scale.float().repeat_interleave(GEMM_BLOCK, dim=0).repeat_interleave(GEMM_BLOCK, dim=1)
    weight = b.float() * block_scales[:rows, :width]
    return torch.matmul(_dequantise(a, a_scale, GEMM_BLOCK), weight.mT).to(torch.bfloat16)


def fp8_einsum(a: Tensor, a_scale: Tensor, b: Tensor, b_scale: Tensor) -> Tensor:
    """a [t, g, d] in fp8 e4m3 with packed scales a_scale [t, g, ceil(d / 512)] (`fp8_wo_a_quant`), each group's rows
    times that group's b [g, r, d] in fp8 e4m3 with packed per-row scales b_scale [g, r, ceil(d / 512)]
    (`wo_a_weight_scales`), giving [t, g, r] in bf16: `fp8_gemm`'s arithmetic a group at a time, both operands
    dequantised to fp32 and multiplied there."""
    blocks = a.size(-1) // GEMM_BLOCK
    dequantised_a = _dequantise(a, unpack_e8m0(a_scale, blocks), GEMM_BLOCK)
    dequantised_b = _dequantise(b, unpack_e8m0(b_scale, blocks), GEMM_BLOCK)
    return torch.einsum("tgd,grd->tgr", dequantised_a, dequantised_b).to(torch.bfloat16)


def fp4_gemm(a: Tensor, a_scale: Tensor, b: Tensor, b_scale: Tensor) -> Tensor:
    """a [..., k] in fp8 e4m3 with a_scale [..., ceil(k / 128)], times b [n, k / 2] in packed fp4 e2m1 with b_scale
    [n, ceil(k / 32)], transposed, giving [..., n] in bf16. Both operands are dequantised to fp32 and multiplied
    there."""
    weight = _dequantise(_e2m1_values(b), b_scale, FP4_WEIGHT_BLOCK)
    return torch.matmul(_dequantise(a, a_scale, GEMM_BLOCK), weight.mT).to(torch.bfloat16)


def routed_fp4_gemm(a: Tensor, a_scale: Tensor, bank: Tensor, bank_scale: Tensor, ids: Tensor) -> Tensor:
    """Row g of a [G, k] in fp8 e4m3 with a_scale [G, ceil(k / 128)] times expert `ids[g]` of `bank` [E, n, k / 2] in
    packed fp4 e2m1 with bank_scale [E, n, ceil(k / 32)], transposed: [G, n] in bf16, each slot its own one-row
    `fp4_gemm`, the experts gathered by the index through their bytes, since packed fp4 and e8m0 have no indexing
    kernels."""
    index = ids.long()
    weights = bank.view(torch.uint8)[index].view(bank.dtype)
    scales = bank_scale.view(torch.uint8)[index].view(bank_scale.dtype)
    rows = [
        fp4_gemm(a[slot : slot + 1], a_scale[slot : slot + 1], weights[slot], scales[slot])
        for slot in range(a.size(0))
    ]
    return torch.cat(rows)


def hadamard(x: Tensor) -> Tensor:
    """The orthonormal Hadamard rotation of the last dim (Sylvester order, scale d^-0.5), in fp32, cast back.

    The last dim is a power of two (`check_config` holds it). The butterflies pair the values a stride apart, from
    stride 1 upwards, as `fast_hadamard_transform`'s kernel orders them, each turning a pair (u, v) into
    (u + v, u - v), and the scale multiplies their result, so the rotation is its own inverse.
    """
    width = x.size(-1)
    rotated = x.float()
    for level in range(width.bit_length() - 1):
        u, v = rotated.unflatten(-1, (-1, 2, 1 << level)).unbind(-2)
        rotated = torch.cat((u + v, u - v), dim=-1).reshape(x.shape)
    return rotated.mul(width**-0.5).to(x.dtype)


def rotary(x: Tensor, freqs: Tensor, *, inverse: bool = False) -> None:
    """Rotate the pairs of `x`'s last dim in place by the complex `freqs` of its positions, or back with `inverse`.

    `x` is [b, s, d] or [b, s, h, d] (a view is fine); `freqs` is [s, d / 2] complex64, one row per position. As
    DeepSeek's `apply_rotary_emb` does, the pairs become complex fp32, are multiplied by the frequencies or their
    conjugates, and are copied back into `x`.
    """
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    turns = freqs.conj() if inverse else freqs
    heads = () if x.ndim == RANK_WITHOUT_HEADS else (1,)
    x.copy_(torch.view_as_real(pairs * turns.view(1, x.size(1), *heads, pairs.size(-1))).flatten(-2))


def _rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """x / sqrt(mean(x^2) + eps) times the fp32 `weight` over the last dim, in fp32, as a new tensor in x's dtype:
    DeepSeek's `RMSNorm.forward`."""
    # why: a copy even of an fp32 x, so the in-place steps below never write into the caller's tensor
    values = x.to(torch.float32, copy=True)
    var = values.square().mean(-1, keepdim=True)
    return values.mul_(var.add_(eps).rsqrt_()).mul_(weight).to(x.dtype)


def q_kv_rms_norm(q: Tensor, kv: Tensor, q_weight: Tensor, kv_weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """The query latent q [s, q_width] and the key-value latent kv [s, head_dim], each normalised over its last dim
    with its fp32 weight in fp32 and rounded once into its dtype, as new tensors: DeepSeek's `RMSNorm.forward` on each,
    which vLLM's fused kernel computes for both in one launch."""
    return _rms_norm(q, q_weight, eps), _rms_norm(kv, kv_weight, eps)


def qnorm_rope_kv_insert(
    q: Tensor, kv: Tensor, ring: Tensor, slots: Tensor, positions: Tensor, cos_sin: Tensor, eps: float
) -> None:
    """Scale each head of q [s, heads, head_dim] to unit RMS and rotate its last dims in place, and write kv
    [s, head_dim] with its last dims rotated into the rows `slots` [s] of the ring [1, n, head_dim], leaving kv as it
    was. Each position's rotation is its row of `cos_sin` [max_positions, rope_dim] fp32, the cosines of its pairs and
    then their sines, which sets how many of the last dims rotate. The query's norm and both rotations run in fp32,
    each result rounded once, as vLLM's op computes them (`norm_rope_insert.rope_insert`)."""
    half = cos_sin.size(-1) // 2
    table = cos_sin.index_select(0, positions)
    freqs = torch.complex(table[:, :half], table[:, half:])
    query = q.float()
    var = query.square().mean(-1, keepdim=True)
    query = query * torch.rsqrt(var + eps)
    key = kv.to(torch.float32, copy=True)
    rotary(query.unsqueeze(0)[..., -2 * half :], freqs)
    rotary(key.unsqueeze(0)[..., -2 * half :], freqs)
    q.copy_(query)
    ring.index_copy_(1, slots, key.unsqueeze(0).to(ring.dtype))


def hc_split_sinkhorn(
    mixes: Tensor, hc_scale: Tensor, hc_base: Tensor, hc_mult: int, iterations: int, eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Split a hyper-connection mixer into (pre, post, comb), with comb made doubly stochastic by Sinkhorn rounds.

    mixes [b, s, (2 + hc) * hc] fp32 gives pre [b, s, hc], post [b, s, hc] and comb [b, s, hc, hc]. DeepSeek's
    `hc_split_sinkhorn_kernel`: the pre and post weights are sigmoids of their scaled and shifted mixes; the
    combination opens with a softmax over each row, the exponential of each value less the row's maximum over the
    row's sum, with `eps` added after it, and a column normalisation, and each of the `iterations - 1` rounds after it
    divides each row, then each column, by its sum plus `eps`.
    """
    widths = [hc_mult, hc_mult, hc_mult * hc_mult]
    pre_mix, post_mix, comb_mix = torch.split(mixes, widths, dim=-1)
    pre_base, post_base, comb_base = torch.split(hc_base, widths)
    pre_scale, post_scale, comb_scale = hc_scale.unbind()
    pre = torch.sigmoid(pre_mix * pre_scale + pre_base) + eps
    post = torch.sigmoid(post_mix * post_scale + post_base) * 2
    logits = (comb_mix * comb_scale + comb_base).unflatten(-1, (hc_mult, hc_mult))
    comb = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    comb.div_(comb.sum(dim=-1, keepdim=True)).add_(eps)
    _normalise_(comb, -2, eps)
    for _ in range(iterations - 1):
        _normalise_(_normalise_(comb, -1, eps), -2, eps)
    return pre, post, comb


def _normalise_(comb: Tensor, dim: int, eps: float) -> Tensor:
    """Divide comb in place along `dim` by its sum there plus `eps`, one Sinkhorn normalisation, and return it; in
    place, since a round's 16 values per row cost less to divide than to allocate."""
    return comb.div_(comb.sum(dim=dim, keepdim=True).add_(eps))


def sparse_attention(q: Tensor, kv: Tensor, sink: Tensor, indices: Tensor, softmax_scale: float) -> Tensor:
    """Attention of each query over the kv rows its indices name, with a learned per-head sink in the denominator.

    q [b, s, h, d] bf16, kv [b, n, d] bf16 (one shared key and value per row), sink [h] fp32, indices [b, s, k] with
    -1 for "no row". The result is [b, s, h, d] in q's dtype. DeepSeek's `sparse_attn_kernel`: each step takes the next
    64 indices, scores them in fp32 and scales them, raises the running maximum, rescales the running sum and output by
    the exponential of the old maximum less the new one, and adds the block's exponentials to the sum and, rounded to
    bf16, their product with the values to the output. A first block whose indices are all -1 would give NaN, as the
    kernel's does, and is never formed: every query keeps its own window position.
    """
    batch, queries, _, width = q.shape
    padded = F.pad(indices, (0, -indices.size(-1) % SPARSE_BLOCK), value=-1).long()
    # why: kv's rows as one table, each lane offset to its batch's rows, so a step reads only its block's 64 rows, as
    # the kernel's shared-memory tile holds them, and never the whole frame's gather at once
    flat_kv = kv.flatten(0, 1)
    lane_rows = padded.clamp_min(0) + kv.size(1) * torch.arange(batch, device=kv.device).view(batch, 1, 1)
    query = q.float()
    best = query.new_full(query.shape[:-1], float("-inf"))
    total = query.new_zeros(query.shape[:-1])
    out = torch.zeros_like(query)
    for start in range(0, padded.size(-1), SPARSE_BLOCK):
        lanes = slice(start, start + SPARSE_BLOCK)
        held = padded[..., lanes] >= 0
        block_rows = flat_kv.index_select(0, lane_rows[..., lanes].reshape(-1)).view(batch, queries, -1, width)
        block = torch.where(held.unsqueeze(-1), block_rows, 0).float()
        scores = torch.where(held.unsqueeze(2), torch.matmul(query, block.mT), float("-inf")) * softmax_scale
        raised = torch.maximum(best, scores.amax(dim=-1))
        rescale = torch.exp(best - raised)
        weights = torch.exp(scores - raised[..., None])
        total = total * rescale + weights.sum(dim=-1)
        out = out * rescale[..., None] + torch.matmul(weights.bfloat16().float(), block)
        best = raised
    total = total + torch.exp(sink - best)
    return out.div(total[..., None]).type_as(q)


@dataclass(frozen=True, slots=True, kw_only=True)
class HyperMix:
    """One sub-layer's hyper-connection mix as a frame's kernels take it: the mixer `fn` [mix, hc * dim], `scale` [3]
    and `base` [mix], the sub-layer's RMSNorm weight `norm` [dim], all fp32; the Sinkhorn rounds; the epsilon of the
    mixer's and the norm's mean squares, and the epsilon of the pre weights and the Sinkhorn sums."""

    fn: Tensor
    scale: Tensor
    base: Tensor
    norm: Tensor
    iterations: int
    norm_eps: float
    hc_eps: float


def hc_pre_rows(streams: Tensor, mix: HyperMix) -> tuple[Tensor, Tensor, Tensor]:
    """A sub-layer's normalised input [1, s, dim] in the streams' dtype from a frame's streams [1, s, hc, dim], and
    the post weights [1, s, hc] and the combination [1, s, hc, hc] in fp32 that mix its output back.

    DeepSeek's `Block.hc_pre`, then its `RMSNorm`, in the same operations in the same order: the streams flattened to
    fp32, the mixer's product scaled by the reciprocal root of their mean square, the Sinkhorn split, the sum over the
    streams weighted by the pre weights, rounded to the streams' dtype, then normalised in fp32 with the fp32 weight.
    """
    shape, dtype = streams.size(), streams.dtype
    flat = streams.flatten(2).float()
    mixes = F.linear(flat, mix.fn) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + mix.norm_eps)
    pre, post, comb = hc_split_sinkhorn(mixes, mix.scale, mix.base, shape[-2], mix.iterations, mix.hc_eps)
    collapsed = torch.sum(pre.unsqueeze(-1) * flat.view(shape), dim=2).to(dtype).float()
    normalised = collapsed * torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + mix.norm_eps)
    return (mix.norm * normalised).to(dtype), post, comb


def hc_post_rows(x: Tensor, residual: Tensor, post: Tensor, comb: Tensor, out: Tensor) -> None:
    """Write into `out` [1, s, hc, dim] the streams after a sub-layer: its output x [1, s, dim] weighted into each
    stream by `post` [1, s, hc], plus the residual streams [1, s, hc, dim] mixed by `comb` [1, s, hc, hc], in x's
    dtype. DeepSeek's `Block.hc_post`, the same operations in the same order."""
    mixed = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
    out.copy_(mixed.type_as(x))


def hc_post_pre_rows(
    x: Tensor, residual: Tensor, post: Tensor, comb: Tensor, out: Tensor, mix: HyperMix
) -> tuple[Tensor, Tensor, Tensor]:
    """`hc_post_rows` into `out`, then `hc_pre_rows` of `mix` over the streams it wrote."""
    hc_post_rows(x, residual, post, comb, out)
    return hc_pre_rows(out, mix)


def ordered_topk(scores: Tensor, k: int) -> Tensor:
    """The indices of the `k` largest scores along the last dim, by score descending, then index ascending.

    A total order, so the selection and its lane order are the same at any width and on any device; `Tensor.topk`
    leaves the order of tied scores undefined, and the indexer's bf16 scores, floored at 0 by a ReLU, tie often.
    """
    return torch.argsort(scores, stable=True, descending=True)[..., :k]
