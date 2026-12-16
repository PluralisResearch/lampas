"""MiMo-V2's feed-forward blocks: the dense SwiGLU of its first layer and the routed mixture of experts of the others,
each taking the layer's second norm with its input quantised (`mimo_layer.QuantisedRows`) and returning the layer's
output rows, the residual added.

Precedent: `MiMoV2MLP`, `MiMoV2MoEGate` and `MiMoV2MoE` in Xiaomi's `modeling_mimo_v2.py` (revision 73875d00,
Apache-2.0), the same operations in the same dtypes. The router scores each row in fp32, takes the sigmoid of the
scores, and picks the `num_experts_per_tok` experts with the highest score plus the expert's correction bias
(`noaux_tc` with one group, which keeps every expert, so the group step is left out); each pick weighs its expert by
its score without the bias, divided by the picks' sum plus the reference's 1e-20 guard (`mimo_layer.route`). Every
slot, a token's pick, runs its expert's SwiGLU from the layer's bank in W4A8: its input under power-of-two E8M0 scales,
and each token's slot outputs times their fp32 weights summed and rounded to bf16 once, then the residual added in
bf16. On a CUDA stage the fused kernel computes the slots and their sum in two launches (`fused_experts.routed_sum`)
with MiMo's recipe (`RECIPE`): the SwiGLU rounded to bf16 at each step as `MiMoV2MLP` rounds it and each slot's bf16
output weighted before the fp32 sum, in ascending expert id as the reference's `index_add_` goes, from the layer's bank
rewritten in place into the kernel's layout (`weights.fused_bank`), its calls writing into the stage's one workspace;
the kernel refuses a device or a shape it can't run as the layer is built. On the CPU the torch arm computes them
(`mimo_layer.experts`), and its combine sums in the router's order of the picks, which changes only rounding
(`mimo_layer.combine`). The dense block runs the same SwiGLU on its FP8 projections, its input and its product under
fp32 scales. Left out: a routed scaling factor and group limits, which the configuration refuses
(`config.TAKEN_AS_GIVEN`).
"""

from collections.abc import Callable
from functools import partial
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.kernels import fused_experts, mimo_layer
from pluralis.engine.kernels.fused_experts import Recipe, SharedWorkspace
from pluralis.engine.kernels.mimo_layer import ActivationScales, QuantisedRows
from pluralis.engine.plugins.mimo_v2.config import MiMoConfig
from pluralis.engine.plugins.mimo_v2.linear import Fp8Linear
from pluralis.engine.plugins.mimo_v2.state import stage_widest_frame
from pluralis.engine.plugins.mimo_v2.weights import FP8_SCALES, WeightSource

CUDA: Final = "cuda"
# why: where Xiaomi's reference rounds and scales inside its routed experts (`MiMoV2MLP`, `MiMoV2MoE.moe`): no clamp,
# silu(gate) and its product with up rounded to bf16, each slot's bf16 output times its fp32 weight before the sum, the
# routed sum handed on in bf16, and Xiaomi's quantiser floor of 1e-10 on a 128 block's largest magnitude before fc2
RECIPE: Final = Recipe(
    swiglu_limit=0.0, weight_in_fc1=False, bf16_chain=True, amax_floor=1e-10, out_dtype=torch.bfloat16
)


class DenseSwiGLU:
    """Layer `layer`'s dense block: `down(silu(gate(h)) * up(h))` on its FP8 projections, plus the residual."""

    scales: Final = ActivationScales.FP32

    def __init__(self, weights: WeightSource, layer: int, prefix: str) -> None:
        mlp = f"{prefix}{layer}.mlp."
        self._gate, self._up, self._down = (
            Fp8Linear(
                weight=weights.tensor(f"{mlp}{name}.weight"), scale=weights.tensor(f"{mlp}{name}.weight{FP8_SCALES}")
            )
            for name in ("gate_proj", "up_proj", "down_proj")
        )

    def __call__(self, rows: QuantisedRows) -> Tensor:
        """The norm's rows to the layer's output [n, hidden] in bf16."""
        product = F.silu(self._gate(rows.values, rows.scales)) * self._up(rows.values, rows.scales)
        values, scales = mimo_layer.quantise(product, self.scales)
        return rows.summed + self._down(values, scales)


class RoutedExperts:
    """Layer `layer`'s router and routed experts, plus the residual; on a CUDA stage its calls write into
    `workspace`, which the stage's other layers share. A device or a shape the fused kernel refuses stops the stage as
    the layer is built (`KernelMismatchError`, `fused_experts.bind`)."""

    scales: Final = ActivationScales.POW2

    def __init__(
        self, config: MiMoConfig, weights: WeightSource, layer: int, prefix: str, workspace: SharedWorkspace
    ) -> None:
        mlp = f"{prefix}{layer}.mlp."
        self._gate = weights.tensor(f"{mlp}gate.weight")
        self._bias = weights.tensor(f"{mlp}gate.e_score_correction_bias")
        self._picks = config.num_experts_per_tok
        self._routed = self._bind(config, weights, layer, mlp, workspace)

    def _bind(
        self, config: MiMoConfig, weights: WeightSource, layer: int, mlp: str, workspace: SharedWorkspace
    ) -> Callable[[QuantisedRows, Tensor, Tensor], Tensor]:
        """The layer's routed experts plus the residual as a call of the quantised rows, the picks and their weights:
        on a CUDA device the fused kernel, built and checked before the bank is rewritten in place for it, and
        elsewhere the torch arm over the row-major bank."""
        device = self._gate.device
        if device.type != CUDA:
            return partial(_in_torch, bank=weights.bank(mlp))
        experts, widest = config.n_routed_experts, stage_widest_frame(config)
        hidden, inter = config.hidden_size, config.moe_intermediate_size
        # why: the kernel is held to the device and the shapes before the bank is rewritten in place
        fused_experts.bind(experts, hidden, inter, self._picks, widest, device, layer=layer)
        bank = weights.fused_bank(mlp)
        space = workspace.take(bank, RECIPE, widest, self._picks)
        return partial(_fused, bank=bank, space=space)

    def __call__(self, rows: QuantisedRows) -> Tensor:
        """The norm's rows to the layer's output [n, hidden] in bf16."""
        ids, weights = mimo_layer.route(rows.normed, self._gate, self._bias, self._picks)
        return self._routed(rows, ids, weights)


def _fused(
    rows: QuantisedRows, ids: Tensor, weights: Tensor, *, bank: fused_experts.FusedBank, space: fused_experts.Workspace
) -> Tensor:
    """The fused kernel's routed sum in bf16 plus the residual, one bf16 add."""
    return rows.summed + fused_experts.routed_sum(rows.values, rows.scales, ids, weights, bank, space)


def _in_torch(rows: QuantisedRows, ids: Tensor, weights: Tensor, *, bank: mimo_layer.ExpertBank) -> Tensor:
    """The torch arm's slots and combine, the residual added."""
    slots = mimo_layer.experts(rows.values, rows.scales, ids, bank)
    return mimo_layer.combine(slots, weights, rows.summed)
