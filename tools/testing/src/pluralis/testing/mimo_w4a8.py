"""MiMo-V2's routed experts in float64, in the formats MiMo-V2.6-Pro-RL serves them, proven on the CPU by MORACLE-1:
the oracle of the CPU stage's torch arm; ROUTED-2 holds the served fused kernel to its own oracle.

The experts are W4A8: 4-bit weights and 8-bit activations. The checkpoint stores each routed expert's weights as MXFP4
(`store_dtype` "mxfp4", `mxfp4_block_size` 32: E2M1 values with one E8M0 scale per 32 values of a row), and its
`quantization_config` declares FP8 E4M3 activations quantised dynamically in blocks of 128 (`quant_method` "fp8",
`activation_scheme` "dynamic", `weight_block_size` [128, 128]). Xiaomi's modelling code computes an expert in bf16 with
no quantisation, down(silu(gate(x)) * up(x)), each product and the SiLU a bf16 tensor
(`tools/testing/vendor/mimo_v2/modeling_mimo_v2.py:131-132`), and its model card names SGLang, then vLLM, to serve the
checkpoint. SGLang v0.5.23 (297e54fd) reads `store_dtype` as MXFP4 experts (`srt/configs/model_config.py:735-742`).
Where it runs them on DeepGEMM's FP8 x FP4 grouped GEMM, as under the DeepEP all-to-all of the card's command, the
activation scales are powers of two on sm_100 and sm_120 (`srt/layers/deep_gemm_wrapper/configurer.py:58-60`), each
GEMM's activation is quantised in blocks of 128 and its weight read in blocks of 32
(`srt/layers/moe/moe_runner/deep_gemm.py:334-335`), and each GEMM's output is bf16 (`deep_gemm.py:448-468`). Its
quantiser (`kernels/jit/csrc/gemm/per_token_group_quant.cuh:320-350`) takes a block's largest magnitude, floored at
1e-10, over 448, rounds that up to a power of two (`kernels/jit/include/sgl_kernel/deepseek_v4/fp8_utils.cuh:31-36`),
and casts each value over it to E4M3, rounding to nearest and saturating at 448; it quantises the experts' input rows
(`deep_gemm.py:1126-1131`) and the SwiGLU output (`deep_gemm.py:582-588`).

This oracle computes exactly that, in float64 where those engines compute in fp32: the input rows quantised; each
expert's gate and up products exact, then rounded to bf16; silu(gate) rounded to bf16 and its product with up rounded
to bf16 again, as Xiaomi's code rounds it; that product quantised; and the down product exact and left unrounded, so
a kernel's error against it is its own arithmetic and not the gap between W4A8 and wider activations. SGLang's sm_120
path rounds the SwiGLU product once (`kernels/jit/csrc/elementwise/activation.cuh:116`, reached from
`deep_gemm.py:573`) where its fused quantiser on other GPUs rounds twice (`per_token_group_quant.cuh:313-314`); the
oracle follows the model's own code, which the served kernel and the torch arm also follow. The floor is SGLang's; the
torch arm floors a block's largest magnitude at DeepSeek's 1e-4, which moves only a block whose values are all under
it, and the served kernel's MiMo recipe floors fc2's input at 1e-10 (`plugins/mimo_v2/moe.py`).
"""

from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.kernels.mimo_layer import ExpertBank

# why: the values one activation scale covers (`weight_block_size`'s second dim) and one weight scale covers
# (`mxfp4_block_size`)
ACTIVATION_BLOCK: Final = 128
WEIGHT_BLOCK: Final = 32
# why: E4M3's largest finite value, its stored mantissa bits and its smallest normal exponent, under which its values
# are spaced 2^-9 apart
E4M3_MAX: Final = 448.0
E4M3_MANTISSA_BITS: Final = 3
E4M3_MIN_EXPONENT: Final = -6
# why: bf16's stored mantissa bits and smallest normal exponent
BF16_MANTISSA_BITS: Final = 7
BF16_MIN_EXPONENT: Final = -126
# why: SGLang's floor on a block's largest magnitude, so a block of zeros has a scale (`per_token_group_quant.cuh:326`)
AMAX_FLOOR: Final = 1e-10
E8M0_BIAS: Final = 127
# why: frexp gives x = m * 2^e with m in [0.5, 1), and m is exactly 0.5 when x is a power of two
POWER_OF_TWO_MANTISSA: Final = 0.5
# why: the E2M1 values by their three magnitude bits; a code's fourth bit is its sign
E2M1_MAGNITUDES: Final = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_SIGN: Final = 8
E2M1_MAGNITUDE_BITS: Final = 7
NIBBLE: Final = 4
LOW_NIBBLE: Final = 0x0F


def rounded(x: Tensor, mantissa_bits: int, min_exponent: int) -> Tensor:
    """x in float64 rounded to the nearest value of a binary float format with `mantissa_bits` stored mantissa bits and
    normal exponents from `min_exponent` up, ties to even; below the smallest normal its values are evenly spaced.
    Nothing overflows here, since every caller's values sit within the format's range."""
    _, exponent = torch.frexp(x)
    quantum = torch.ldexp(torch.ones_like(x), (exponent - 1).clamp_min(min_exponent) - mantissa_bits)
    return torch.round(x / quantum) * quantum


def bf16(x: Tensor) -> Tensor:
    """x in float64 rounded to bf16's nearest value, ties to even, still in float64."""
    return rounded(x, BF16_MANTISSA_BITS, BF16_MIN_EXPONENT)


def activations(x: Tensor) -> Tensor:
    """Rows x [..., k] whose values are bf16 quantised as MiMo's experts quantise a GEMM's activation, in float64: each
    block of 128 values of a row over its scale, the power of two at or above the block's largest magnitude over 448,
    rounded to E4M3's nearest value, ties to even, and times the scale again. Every quotient sits within 448, so none
    saturates."""
    blocks = x.double().reshape(*x.shape[:-1], x.size(-1) // ACTIVATION_BLOCK, ACTIVATION_BLOCK)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(AMAX_FLOOR)
    mantissa, exponent = torch.frexp(amax / E4M3_MAX)
    exponent = torch.where(mantissa == POWER_OF_TWO_MANTISSA, exponent - 1, exponent)
    scale = torch.ldexp(torch.ones_like(amax), exponent)
    return (rounded(blocks / scale, E4M3_MANTISSA_BITS, E4M3_MIN_EXPONENT) * scale).flatten(-2)


def fp4_weights(packed: Tensor, scales: Tensor) -> Tensor:
    """One expert's MXFP4 rows in float64, [n, k]: packed [n, k / 2], value 2i in byte i's low nibble and 2i + 1 in its
    high one, each an E2M1 code with its sign in the top bit, times its E8M0 scale [n, k / 32], 2 to the code less
    127."""
    codes = packed.view(torch.uint8).long()
    nibbles = torch.stack((codes & LOW_NIBBLE, codes >> NIBBLE), dim=-1).flatten(-2)
    magnitudes = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float64)[nibbles & E2M1_MAGNITUDE_BITS]
    values = torch.where(nibbles >= E2M1_SIGN, -magnitudes, magnitudes)
    exponents = scales.view(torch.uint8).long() - E8M0_BIAS
    powers = torch.ldexp(torch.ones(exponents.shape, dtype=torch.float64), exponents)
    return values * powers.repeat_interleave(WEIGHT_BLOCK, dim=-1)


def routed_experts(x: Tensor, ids: Tensor, bank: ExpertBank) -> Tensor:
    """Each token's slots through their experts in float64, [tokens, picks, hidden], an expert at a time: token t's
    row of x [tokens, hidden] in bf16, quantised (`activations`), times the gate and up rows of expert ids[t, j] of a
    row-major `bank`, each product rounded to bf16; silu(gate) rounded to bf16, times up, rounded to bf16; that
    quantised, times the expert's down rows, unrounded."""
    rows = activations(x)
    out = torch.zeros(*ids.shape, bank.w2.size(1), dtype=torch.float64)
    for expert in range(bank.w13.size(0)):
        token, slot = torch.where(ids == expert)
        both = bf16(rows[token] @ fp4_weights(bank.w13[expert], bank.w13_scale[expert]).T)
        gate, up = both.chunk(2, dim=-1)
        product = bf16(bf16(F.silu(gate)) * up)
        out[token, slot] = activations(product) @ fp4_weights(bank.w2[expert], bank.w2_scale[expert]).T
    return out
