"""DeepSeek V4's projections run in their stored formats. A bf16 weight goes through torch's linear, and an fp8 or
packed fp4 weight through the block-scaled GEMMs.

Precedent: `linear` and `Linear` in DeepSeek's `inference/model.py` (MIT), the same operations in the same order. A
weight stored in fp8 e4m3, with one e8m0 scale per 128 x 128 block, or in packed fp4 e2m1, with one e8m0 scale per 32
values of a row, takes its input quantised to fp8 first, one scale per 128 values of the last dim, rounded to a power
of two under `scale_fmt` "ue8m0" and kept in the configuration's `scale_dtype`; the GEMM multiplies the two
dequantised in fp32 and returns bf16. Any other weight goes through `F.linear` in its input's dtype. Changed from the
reference: a projection holds its weight and its scales as two tensors, where the reference hangs the scales on the
weight as an attribute, and takes the input's quantisation from the configuration, where the reference reads the
module globals `Transformer.__init__` sets; and projections of one input run as one (`Joined`), as SGLang's DeepSeek
model runs `fused_qkv_a_proj_with_mqa` and a dense MLP's `gate_up_proj`, so the input is quantised once and the GEMM
launches once. Loaded with `deep_gemm`, which the plugin sets for a model `config.DEEP_GEMM_FP8_GEMM` names, an fp8
projection whose GEMM shape DeepGEMM serves on its device (`kernels.deep_gemm_fp8`) also holds its block scales in
DeepGEMM's layout, made once at load, and runs DeepGEMM's GEMM at the rows it serves, as vLLM 0.33.0's
`DeepGemmFp8BlockScaledMMKernel` holds them. Left out: the bias, which no V4 projection has, and tensor parallelism.
"""

from dataclasses import dataclass, replace
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.kernels import deep_gemm_fp8
from pluralis.engine.plugins.deepseek_v4.config import FP8, FP8_BLOCK, FP32, V4Config
from pluralis.engine.plugins.deepseek_v4.weights import WeightSource, joined_rows

CPU: Final = "cpu"
# why: the weight dtypes a projection multiplies through a block-scaled GEMM, each beside its `<name>.scale`
QUANTISED: Final = frozenset({torch.float8_e4m3fn, torch.float4_e2m1fn_x2})
# why: `ModelArgs.scale_dtype` names the activation scales' dtype; "fp8" is e8m0, the only 8-bit scale format
SCALE_DTYPES: Final = {FP32: torch.float32, FP8: torch.float8_e8m0fnu}


def quantise_activations(x: Tensor, *, round_scale: bool, scale_dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """x quantised to fp8 as V4's quantised projections and routed experts quantise their input, one scale per 128
    values of the last dim: by SGLang's group quantiser at each width its bake-off's cells serve, and DeepSeek's kernel
    elsewhere (`kernels.fp8_quant`). Every V4 quantisation calls it, so the kernel test profiles the opt-in V4 runs."""
    return kernels.fp8_quant(x, FP8_BLOCK, round_scale=round_scale, scale_dtype=scale_dtype, sglang=True)


@dataclass(frozen=True, slots=True, kw_only=True)
class Linear:
    """One projection, with its weight [out, in] or packed fp4 [out, in / 2]; its scales when the weight is quantised;
    how a quantised projection quantises its input, a power-of-two scale with `round_scale`, kept in `scale_dtype`;
    and an fp8 weight's scales in DeepGEMM's layout where DeepGEMM serves its shape (`deep_gemm_scale`)."""

    weight: Tensor
    scale: Tensor | None
    round_scale: bool
    scale_dtype: torch.dtype
    deep_gemm_scale: Tensor | None = None

    def forward(self, x: Tensor) -> Tensor:
        """x [..., in] projected to [..., out]. It runs in bf16 through a GEMM for a quantised weight, and in x's dtype
        for a plain one."""
        if self.scale is None:
            return F.linear(x, self.weight)
        values, scales = quantise_activations(x, round_scale=self.round_scale, scale_dtype=self.scale_dtype)
        if self.weight.dtype == torch.float4_e2m1fn_x2:
            return kernels.fp4_gemm(values, scales, self.weight, self.scale)
        return kernels.fp8_gemm(values, scales, self.weight, self.scale, deep_gemm_scale=self.deep_gemm_scale)


def e8m0_activations(config: V4Config) -> bool:
    """Whether `config` quantises a projection's input with power-of-two scales kept in e8m0, the scales DeepGEMM's
    GEMM reads packed four to a word."""
    return config.scale_fmt is not None and SCALE_DTYPES[config.scale_dtype] == torch.float8_e8m0fnu


def deep_gemm_scales(config: V4Config, weight: Tensor, scale: Tensor | None, *, deep_gemm: bool) -> Tensor | None:
    """An fp8 weight's block scales in DeepGEMM's layout (`deep_gemm_fp8.weight_scales`) under `deep_gemm`
    (`config.runs_fp8_gemms_on_deep_gemm`), where DeepGEMM serves the weight's shape on its device and the
    configuration's input scales are e8m0 (`e8m0_activations`); None otherwise, and the projection runs DeepSeek's
    GEMM."""
    if not deep_gemm or scale is None or weight.dtype != torch.float8_e4m3fn or not e8m0_activations(config):
        return None
    if not deep_gemm_fp8.measured(weight.size(0), weight.size(1), weight.device):
        return None
    return deep_gemm_fp8.weight_scales(scale, weight.size(0))


def load_linear(config: V4Config, weights: WeightSource, name: str, *, deep_gemm: bool) -> Linear:
    """Projection `name` (e.g. `layers.0.attn.wq_a`): its weight, its scales when the weight is fp8 or fp4, and an
    fp8 weight's scales in DeepGEMM's layout where `deep_gemm_scales` gives them under `deep_gemm`. It has no default,
    so a caller that leaves it out is refused, where a default would run a projection on a GEMM other than the one its
    stage names and its memory declaration counts."""
    weight = weights.tensor(f"{name}.weight")
    scale = weights.tensor(f"{name}.scale") if weight.dtype in QUANTISED else None
    return Linear(
        weight=weight,
        scale=scale,
        round_scale=config.scale_fmt is not None,
        scale_dtype=SCALE_DTYPES[config.scale_dtype],
        deep_gemm_scale=deep_gemm_scales(config, weight, scale, deep_gemm=deep_gemm),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Joined:
    """Projections of one input run as one: `linear` holds their weights joined along the output dim [sum of outs, in],
    and when quantised their block scales joined the same way, so each projection's rows keep their own scales;
    `widths` is each projection's outputs, in order. The GEMM computes each output from its own weight row and scales
    and the input, as the projection alone does. It serves at every row count: the released-kernel bake-off on the
    RTX PRO 6000 timed the joined pairs faster than the separate ones at every row count it ran, 1 to 512, on V4 Flash
    and V4 Pro, and joining changes no output's arithmetic, so no error grows with the rows."""

    linear: Linear
    widths: tuple[int, ...]

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        """x [..., in] through every projection, x quantised once and one GEMM: each projection's output [..., width],
        a view of the GEMM's [..., sum of widths]."""
        return self.linear.forward(x).split(self.widths, dim=-1)

    def part(self, index: int) -> Linear:
        """Projection `index` alone, its weight and scales views of the joined rows, for a caller that projects another
        input by it alone, through DeepSeek's GEMM, as no part's shape is one DeepGEMM was timed at."""
        start = sum(self.widths[:index])
        rows = slice(start, start + self.widths[index])
        weight, scale = self.linear.weight, self.linear.scale
        if scale is None:
            return replace(self.linear, weight=weight[rows])
        # why: an fp8 weight has one scale row per 128 of its rows, a packed fp4 one a scale row per row
        per = weight.size(0) // scale.size(0)
        part = scale[rows.start // per : rows.stop // per]
        return replace(self.linear, weight=weight[rows], scale=part, deep_gemm_scale=None)


def load_joined(config: V4Config, weights: WeightSource, names: tuple[str, ...], *, deep_gemm: bool) -> Joined:
    """Projections `names`, each over the same input (e.g. `layers.0.attn.wq_a` and `layers.0.attn.wkv`), as one
    (`Joined`), from the source's joined tensors (`weights.joined_rows`), with the joined fp8 weight's scales in
    DeepGEMM's layout where `deep_gemm_scales` gives them under `deep_gemm`. Each part's output width of a quantised
    projection is a multiple of 128, as `config.check_config` holds every quantised configuration to (q_lora_rank,
    head_dim and moe_inter_dim), so no 128 x 128 block of scales covers two projections' rows."""
    weight, widths = joined_rows(weights, tuple(f"{name}.weight" for name in names))
    quantised = weight.dtype in QUANTISED
    scale = joined_rows(weights, tuple(f"{name}.scale" for name in names))[0] if quantised else None
    linear = Linear(
        weight=weight,
        scale=scale,
        round_scale=config.scale_fmt is not None,
        scale_dtype=SCALE_DTYPES[config.scale_dtype],
        deep_gemm_scale=deep_gemm_scales(config, weight, scale, deep_gemm=deep_gemm),
    )
    return Joined(linear=linear, widths=widths)
