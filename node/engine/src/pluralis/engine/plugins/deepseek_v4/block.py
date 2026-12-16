"""One DeepSeek V4 block around its attention: mix the streams in, normalise, attend, mix back; then the same around
the mixture of experts.

Precedent: `Block.forward` in DeepSeek's `inference/model.py` (MIT), the same operations in the same order. The
attention is the caller's, bound to its position and state, so one block serves a target layer and a DSpark block,
whose attention reads the taps instead of the layer's own window. DeepSeek's `Block` takes its attention class as an
attribute for the same reason (`attention_cls`). The block also runs in three parts, split at the input of the mixture
of experts: the attention half up to that input, the mixture of experts, whose routing reads the host, and the closing
mix of the streams. `forward` runs them in turn, the same operations in the same order. A stage's frame runs the parts
as separate steps (`slots.py`) on the frame operators (`kernels.hc_pre_rows` and the others), and a layer's closing mix
runs inside the next layer's attention half, in one call with that layer's first mix, as SGLang's `mhc_fused_post_pre`
fuses a layer's last post with the next layer's first pre (`python/sglang/kernels/ops/layernorm/mhc.py`, Apache-2.0);
only a stage's last layer closes on its own. Left out: the module wrapper.
"""

from collections.abc import Callable
from dataclasses import dataclass

from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.kernels.reference import HyperMix
from pluralis.engine.plugins.deepseek_v4.config import V4Config
from pluralis.engine.plugins.deepseek_v4.hyper import StreamMix, hc_post, hc_pre
from pluralis.engine.plugins.deepseek_v4.moe import REFERENCE_LEVERS, ExpertWorkspaces, MoE, MoeLevers
from pluralis.engine.plugins.deepseek_v4.norm import rms_norm
from pluralis.engine.plugins.deepseek_v4.weights import WeightSource


@dataclass(frozen=True, slots=True, kw_only=True)
class Closing:
    """A layer's closing mix over a frame's rows, what `Block.ffn_half_rows` or the next layer's
    `Block.attention_half_rows` reads: the mixture of experts' output `x` [1, s, dim] in bf16, the residual streams
    [1, s, hc, dim] in bf16, the post weights [1, s, hc] and the combination [1, s, hc, hc] in fp32."""

    x: Tensor
    residual: Tensor
    post: Tensor
    comb: Tensor


class Block:
    """The two hyper-connected sub-layers of one layer, `prefix` naming its weights (`layers.3.`, `mtp.0.`), its
    mixture of experts' rows dispatched by `levers`, on the grouped dispatch into the stage's `workspace`, and its
    shared expert's fp8 projections on DeepGEMM's GEMM where it serves them under `deep_gemm`."""

    def __init__(
        self,
        config: V4Config,
        weights: WeightSource,
        prefix: str,
        layer: int,
        levers: MoeLevers = REFERENCE_LEVERS,
        *,
        deep_gemm: bool,
        workspace: ExpertWorkspaces,
    ) -> None:
        self._hc_mult = config.hc_mult
        self._iterations = config.hc_sinkhorn_iters
        self._norm_eps = config.norm_eps
        self._hc_eps = config.hc_eps
        self._attn_mix = StreamMix(
            fn=weights.tensor(f"{prefix}hc_attn_fn"),
            scale=weights.tensor(f"{prefix}hc_attn_scale"),
            base=weights.tensor(f"{prefix}hc_attn_base"),
        )
        self._ffn_mix = StreamMix(
            fn=weights.tensor(f"{prefix}hc_ffn_fn"),
            scale=weights.tensor(f"{prefix}hc_ffn_scale"),
            base=weights.tensor(f"{prefix}hc_ffn_base"),
        )
        self._attn_norm = weights.tensor(f"{prefix}attn_norm.weight")
        self._ffn_norm = weights.tensor(f"{prefix}ffn_norm.weight")
        self._attn_rows = self._frame_mix(self._attn_mix, self._attn_norm)
        self._ffn_rows = self._frame_mix(self._ffn_mix, self._ffn_norm)
        self._ffn = MoE(config, weights, f"{prefix}ffn.", layer, levers, deep_gemm=deep_gemm, workspace=workspace)

    def forward(self, x: Tensor, attend: Callable[[Tensor], Tensor], token_ids: Tensor) -> Tensor:
        """The streams x [b, s, hc, dim] after the layer; `attend` maps the normalised attention input [b, s, dim] to
        the attention output, and `token_ids` route the hash layers' experts."""
        ffn_in, residual, post, comb = self.attention_half(x, attend)
        return self.ffn_half(self.moe(ffn_in, token_ids), residual, post, comb)

    def attention_half(self, x: Tensor, attend: Callable[[Tensor], Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The layer up to the input of its mixture of experts, from the streams x [b, s, hc, dim]. It returns that
        input, normalised, [b, s, dim]; the streams after the attention [b, s, hc, dim], the second sub-layer's
        residual; and that sub-layer's post weights [b, s, hc] and combination [b, s, hc, hc] in fp32."""
        residual = x
        x, post, comb = self._pre(x, self._attn_mix)
        x = attend(rms_norm(x, self._attn_norm, self._norm_eps))
        x = hc_post(x, residual, post, comb)
        residual = x
        x, post, comb = self._pre(x, self._ffn_mix)
        return rms_norm(x, self._ffn_norm, self._norm_eps), residual, post, comb

    def attention_half_rows(
        self, streams: Tensor, attend: Callable[[Tensor], Tensor], residual: Tensor, closing: Closing | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """`attention_half` over a stage's frame of rows, each mix with its norm one call of the frame operators for
        all of them, the same operations in the same order on the CPU. The layer's input is the streams `streams`
        [1, s, hc, dim] hold or, with `closing`, the previous layer's closing mix, which this writes into `streams` in
        one call with the layer's first mix. The streams after the attention, the second sub-layer's residual, are
        written into `residual`. It returns the mixture of experts' input, normalised, [1, s, dim], and that
        sub-layer's post weights [1, s, hc] and combination [1, s, hc, hc] in fp32."""
        if closing is None:
            x, post, comb = kernels.hc_pre_rows(streams, self._attn_rows)
        else:
            x, post, comb = kernels.hc_post_pre_rows(
                closing.x, closing.residual, closing.post, closing.comb, streams, self._attn_rows
            )
        return kernels.hc_post_pre_rows(attend(x), streams, post, comb, residual, self._ffn_rows)

    def moe(self, x: Tensor, token_ids: Tensor) -> Tensor:
        """The mixture of experts' output [b, s, dim] for its normalised input x, `token_ids` routing the hash
        layers, one call over all the rows (`MoE.forward`)."""
        return self._ffn.forward(x, token_ids)

    @property
    def moe_family(self) -> str:
        """The eager family a stage's step runs `moe` as, which names its dispatch (`MoeLevers.family`)."""
        return self._ffn.levers.family

    @property
    def moe_in_graph(self) -> bool:
        """Whether a stage's step runs `moe` inside its graph parts rather than as the eager family
        (`MoeLevers.in_graph`)."""
        return self._ffn.levers.in_graph

    def ffn_half(self, x: Tensor, residual: Tensor, post: Tensor, comb: Tensor) -> Tensor:
        """The streams after the layer: the mixture of experts' output x [b, s, dim] mixed back into the residual
        streams with the weights `attention_half` returned."""
        return hc_post(x, residual, post, comb)

    @staticmethod
    def ffn_half_rows(closing: Closing, out: Tensor) -> None:
        """`ffn_half` over a stage's frame of rows, written into `out` [1, s, hc, dim]: the closing mix of a stage's
        last layer, which no next layer's first mix takes."""
        kernels.hc_post_rows(closing.x, closing.residual, closing.post, closing.comb, out)

    def _frame_mix(self, mix: StreamMix, norm: Tensor) -> HyperMix:
        return HyperMix(
            fn=mix.fn,
            scale=mix.scale,
            base=mix.base,
            norm=norm,
            iterations=self._iterations,
            norm_eps=self._norm_eps,
            hc_eps=self._hc_eps,
        )

    def _pre(self, x: Tensor, mix: StreamMix) -> tuple[Tensor, Tensor, Tensor]:
        return hc_pre(
            x, mix, hc_mult=self._hc_mult, iterations=self._iterations, norm_eps=self._norm_eps, hc_eps=self._hc_eps
        )
