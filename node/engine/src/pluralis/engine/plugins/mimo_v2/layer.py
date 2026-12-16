"""One MiMo-V2 decoder layer: RMSNorm, attention and a residual add, then RMSNorm, the feed-forward block and a
residual add, each in bf16 as Xiaomi's `MiMoV2DecoderLayer` (revision 73875d00, Apache-2.0) adds them. Each norm
quantises its rows to FP8 for the projection after it in the same pass, under the scales that projection takes, and
the second norm makes the first residual add in the same pass (`mimo_layer.rms_norm_quantised`)."""

from torch import Tensor

from pluralis.engine.kernels import mimo_layer
from pluralis.engine.kernels.fused_experts import SharedWorkspace
from pluralis.engine.kernels.mimo_layer import ActivationScales
from pluralis.engine.plugins.mimo_v2.attention import Attention, Rotary
from pluralis.engine.plugins.mimo_v2.config import DENSE, GLOBAL, MiMoConfig
from pluralis.engine.plugins.mimo_v2.moe import DenseSwiGLU, RoutedExperts
from pluralis.engine.plugins.mimo_v2.state import LayerCache
from pluralis.engine.plugins.mimo_v2.weights import LAYERS, WeightSource


class DecoderLayer:
    """Target layer `layer`, its rotary table the global layers' or the window layers' (`rotaries`, in that order), its
    routed experts' calls on a CUDA stage writing into the stage's `workspace`."""

    def __init__(
        self,
        config: MiMoConfig,
        weights: WeightSource,
        layer: int,
        rotaries: tuple[Rotary, Rotary],
        workspace: SharedWorkspace,
    ) -> None:
        prefix = f"{LAYERS}{layer}."
        rotary = rotaries[0] if config.layer_types[layer] == GLOBAL else rotaries[1]
        self._attention = Attention(config, weights, layer, rotary)
        self._feed_forward: DenseSwiGLU | RoutedExperts = (
            DenseSwiGLU(weights, layer, LAYERS)
            if config.mlp_types[layer] == DENSE
            else RoutedExperts(config, weights, layer, LAYERS, workspace)
        )
        self._input_norm = weights.tensor(f"{prefix}input_layernorm.weight")
        self._post_norm = weights.tensor(f"{prefix}post_attention_layernorm.weight")
        self._eps = config.rms_norm_eps

    def __call__(self, x: Tensor, positions: Tensor, cache: LayerCache) -> Tensor:
        """x [n, hidden] in bf16 at `positions` [n] (int64 on x's device), to the layer's output rows [n, hidden] in
        bf16."""
        first = mimo_layer.rms_norm_quantised(x, self._input_norm, self._eps, ActivationScales.FP32)
        attended = self._attention(first.values, first.scales, positions, cache)
        scales = self._feed_forward.scales
        second = mimo_layer.rms_norm_quantised(attended, self._post_norm, self._eps, scales, residual=x)
        return self._feed_forward(second)
