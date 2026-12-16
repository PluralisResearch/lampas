"""MiMo-V2's dense FP8 projections.

A dense projection stored in FP8 E4M3 with one fp32 scale per 128 x 128 block takes its input quantised to FP8 E4M3
with one fp32 scale per 128 values of a row, the largest magnitude over 448: the checkpoint's `quantization_config`
(`activation_scheme` "dynamic", `weight_block_size` [128, 128]) as transformers' fine-grained FP8 linear and vLLM serve
it. The input arrives quantised from the norm before it (`mimo_layer.rms_norm_quantised`), or from the dense SwiGLU's
product (`mimo_layer.quantise`), and the product is DeepSeek's block-scaled GEMM over all of a frame's rows at once
(`mimo_layer.fp8_gemm`), which multiplies the dequantised operands with fp32 accumulation and returns bf16. A routed
expert's MXFP4 projections run from their layer's bank (`moe.RoutedExperts`).
"""

from dataclasses import dataclass

from torch import Tensor

from pluralis.engine.kernels import mimo_layer


@dataclass(frozen=True, slots=True, kw_only=True)
class Fp8Linear:
    """One projection: its E4M3 weight [out, in] with fp32 scales [out / 128, in / 128]."""

    weight: Tensor
    scale: Tensor

    def __call__(self, values: Tensor, scales: Tensor) -> Tensor:
        """Rows [n, in] in FP8 E4M3 with fp32 scales [n, in / 128] projected to [n, out] in bf16."""
        return mimo_layer.fp8_gemm(values, scales, self.weight, self.scale)
