"""MiMo-V2's attention: grouped-query attention with a partial rotary embedding, a value scale, and on a
sliding-window layer a learned sink logit per head.

Precedent: `MiMoV2Attention` and `eager_attention_forward` in Xiaomi's `modeling_mimo_v2.py` (revision 73875d00,
Apache-2.0), the same operations in the same dtypes. One frame's rows (a decode or verify frame of up to K + 1
positions, or a prompt chunk) go through every operation at once. The fused QKV takes the rows quantised by the norm
before it (`mimo_layer.rms_norm_quantised`) into its FP8 GEMM (`linear.Fp8Linear`); the rotary embedding with the cache
write, and the attention, run through `kernels.mimo_attention` (a Triton launch on a CUDA device, the reference's
arithmetic in torch on the CPU); the output projection is torch's bf16 product, cuBLAS on a CUDA device. The fused QKV
holds one chunk per key-value head: its query heads, its key and its value, the order MiMo-V2.6-Pro-RL's checkpoint
stores them in (the oracle's driver takes the same order, so MMODEL-1 can't fail for it), each chunk padded with zero
rows to whole 128-row blocks (`weights.layer_specs`), so query head h reads key-value head h // (heads / key-value
heads), as the reference's `repeat_kv` pairs them. Values are scaled by `attention_value_scale` before they are cached.
The rotary embedding turns the first `rotary_dim` of each query and key head by the reference's `rotate_half` (its two
halves, not interleaved pairs), at `rope_theta` on a global layer and `swa_rope_theta` on a window layer, with cos and
sin computed in fp32 and rounded to bf16 as the reference computes them; the other dimensions pass through. A frame
writes its keys and values before any row reads, then each row attends to every position up to its own, the last
`sliding_window` of them on a window layer, whose ring holds the window plus the widest frame (`state.window_slots`),
so no frame overwrites a slot a row of it still reads. The softmax runs in fp32 over the scores times head_dim^-0.5
and, on a window layer, the sink logit, which takes its share of the denominator, and the weights, rounded to bf16,
multiply the values. A rewind needs nothing restored: a frame from position p rewrites p onwards, and no row reads a
position past its own. Left out: the global layers' optional sink, which MiMo-V2.6-Pro-RL's configuration turns off and
the configuration refuses.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.kernels import mimo_attention
from pluralis.engine.kernels.mimo_attention import Heads, Layer
from pluralis.engine.plugins.mimo_v2.config import WINDOW, MiMoConfig
from pluralis.engine.plugins.mimo_v2.linear import Fp8Linear
from pluralis.engine.plugins.mimo_v2.state import LayerCache
from pluralis.engine.plugins.mimo_v2.weights import BF16, F32, LAYERS, WeightSource


class Rotary:
    """The cos and sin tables of one rotary base for every position of the context, [positions, rotary_dim] in bf16:
    the angles position x base^(-2i / rotary_dim) in fp32, each half repeated, as the reference's
    `MiMoV2RotaryEmbedding` computes them."""

    def __init__(self, base: float, rotary_dim: int, positions: int, device: torch.device) -> None:
        inverse = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.int64).to(F32) / rotary_dim))
        angles = torch.outer(torch.arange(positions, dtype=F32), inverse)
        angles = torch.cat((angles, angles), dim=-1)
        self.tables = (angles.cos().to(BF16).to(device), angles.sin().to(BF16).to(device))


def heads_of(config: MiMoConfig) -> Heads:
    """The query and key-value heads of `config`'s attention layers, with their dims."""
    return Heads(
        heads=config.num_attention_heads,
        kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        v_head_dim=config.v_head_dim,
    )


class Attention:
    """Target layer `layer`'s attention over a frame's rows, with the session's cache of that layer."""

    def __init__(self, config: MiMoConfig, weights: WeightSource, layer: int, rotary: Rotary) -> None:
        prefix = f"{LAYERS}{layer}.self_attn."
        self._qkv = Fp8Linear(
            weight=weights.tensor(f"{prefix}qkv_proj.weight"),
            scale=weights.tensor(f"{prefix}qkv_proj.weight_scale_inv"),
        )
        self._output = weights.tensor(f"{prefix}o_proj.weight")
        window = config.layer_types[layer] == WINDOW
        self._layer = Layer(
            heads=heads_of(config),
            rotary=rotary.tables,
            value_scale=config.attention_value_scale,
            scaling=config.head_dim**-0.5,
            window=config.sliding_window if window else None,
            sink=weights.tensor(f"{prefix}attention_sink_bias") if window else None,
        )

    def __call__(self, quantised: Tensor, scales: Tensor, positions: Tensor, cache: LayerCache) -> Tensor:
        """The normalised rows at `positions` [n] (int64 on the rows' device, consecutive and ascending), quantised to
        FP8 E4M3 [n, hidden] with fp32 scales [n, hidden / 128], to the attention's output [n, hidden] in bf16, the
        frame's keys and values written into `cache` first."""
        mixed = mimo_attention.attend(self._qkv(quantised, scales), positions, cache, self._layer)
        return F.linear(mixed, self._output)
