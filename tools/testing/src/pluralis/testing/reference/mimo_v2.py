"""The driver of Xiaomi's own MiMo-V2 model, the oracle the ring lane grades the MiMo-V2 plugin against (MMODEL-1).

It loads `tools/testing/vendor/mimo_v2/modeling_mimo_v2.py` and `configuration_mimo_v2.py`, byte for byte as Xiaomi
published them at revision 73875d00 (VENDOR-1), as one package, so the modelling file's relative import of its
configuration resolves, and builds `MiMoV2ForCausalLM`'s text model from a plugin configuration with eager attention,
the one path that applies the sinks. It copies in the plugin's weights in their served forms, dequantised: an FP8
projection as its E4M3 values times each 128 x 128 block's fp32 scale, an MXFP4 projection as its E2M1 codes (two a
byte, the first in the low nibble) times each 32 values' E8M0 scale, and the fused QKV taken out of its padded chunks,
one per key-value head, into the order the reference splits (every query head, then every key head, then every value
head). The router's correction bias stays in fp32, as the checkpoint stores it. The quantised projections take their
input quantised dynamically, each 128 values of a row to E4M3 under one scale, then multiplied by the dequantised
weight, in fp32 for a bf16 model and in the model's dtype otherwise. An FP8 projection's scale is the values' largest
magnitude over 448, the checkpoint's `quantization_config` (`activation_scheme` "dynamic") as transformers'
fine-grained FP8 linear quantises it. A routed expert's MXFP4 projection runs W4A8 as the MiMo plugin plan decides
("expert activations") and the October ring ran it (its activation quantiser with power-of-two scales on the expert
path): its scale is the power of two at or above that quotient (UE8M0). These are written here again rather than
imported from the plugin, so the oracle never runs the code it grades.

The driver runs at two precisions: bf16, the reference implementation, and float64, the oracle of the declared
algorithm. Xiaomi's code fixes two steps in fp32 at either precision, the router's scores and the attention's softmax,
which leaves the float64 model's error near 2^-24 of a value, far under bf16's 2^-9. It runs a sequence in the frames a
ring sends, each one call over a `DynamicCache` with the masks transformers' own functions make for it (`_masks`), and
records every layer's output rows and the logits.
"""

import functools
import importlib
import importlib.machinery
import importlib.util
import sys
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Final, override

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import masking_utils

from pluralis.engine.plugins.mimo_v2.config import DENSE, GLOBAL, MiMoConfig
from pluralis.engine.plugins.mimo_v2.weights import EMBEDDING, FINAL_NORM, LAYERS, OUTPUT_HEAD, WeightSource

VENDOR: Final = Path(__file__).resolve().parents[4] / "vendor" / "mimo_v2"
PACKAGE: Final = "pluralis_testing_vendor_mimo_v2"
# why: the E2M1 magnitudes of codes 0 to 7 (OCP MX), the fourth bit the sign
E2M1: Final = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E4M3_MAX: Final = 448.0
# why: frexp gives x = m * 2^e with m in [0.5, 1), and m is exactly one half when x is a power of two
POWER_OF_TWO_MANTISSA: Final = 0.5
# units: values. why: the checkpoint's `weight_block_size` and `mxfp4_block_size`, an activation's group the first
ACTIVATION_GROUP, FP8_BLOCK, FP4_GROUP = 128, 128, 32


@functools.cache
def modelling() -> ModuleType:
    """Xiaomi's modelling module, loaded once as a submodule of its own package."""
    spec = importlib.machinery.ModuleSpec(PACKAGE, None, is_package=True)
    package = importlib.util.module_from_spec(spec)
    package.__path__ = [str(VENDOR)]
    sys.modules[PACKAGE] = package
    return importlib.import_module(f"{PACKAGE}.modeling_mimo_v2")


def _fp8(values: Tensor, scales: Tensor) -> Tensor:
    """E4M3 values [out, in] times their [out / 128, in / 128] scales, in float64."""
    expanded = scales.double().repeat_interleave(FP8_BLOCK, 0).repeat_interleave(FP8_BLOCK, 1)
    return values.double() * expanded[: values.shape[0], : values.shape[1]]


def _fp4(packed: Tensor, scales: Tensor) -> Tensor:
    """Packed E2M1 [out, in / 2] times its E8M0 scales [out, in / 32], in float64."""
    codes = packed.view(torch.uint8).long()
    table = torch.tensor(E2M1 + tuple(-value for value in E2M1), dtype=torch.float64)
    values = torch.stack([table[codes & 0x0F], table[codes >> 4]], dim=-1).flatten(-2)
    return values * scales.double().repeat_interleave(FP4_GROUP, -1)


def _split_order(config: MiMoConfig, qkv: Tensor) -> Tensor:
    """The fused QKV [chunks x padded rows, hidden] in the reference's order: each chunk's padding dropped, then every
    chunk's query rows, every chunk's key rows and every chunk's value rows."""
    group = config.num_attention_heads // config.num_key_value_heads
    padded = qkv.view(config.num_key_value_heads, config.padded_chunk_rows(), -1)
    chunks = padded.narrow(1, 0, config.qkv_chunk_rows())
    queries, keys, values = torch.split(chunks, [group * config.head_dim, config.head_dim, config.v_head_dim], dim=1)
    return torch.cat([queries.flatten(0, 1), keys.flatten(0, 1), values.flatten(0, 1)])


def largest_over_max(groups: Tensor) -> Tensor:
    """Each group's scale [..., groups, 1] for an FP8 projection's input [..., groups, 128]: its largest magnitude over
    448, or 1 for a group of zeros, which quantises to zeros under any scale."""
    largest = groups.abs().amax(-1, keepdim=True)
    return torch.where(largest > 0, largest / E4M3_MAX, 1.0)


def power_of_two(groups: Tensor) -> Tensor:
    """Each group's scale [..., groups, 1] for a routed expert's input [..., groups, 128]: the power of two at or above
    its largest magnitude over 448, exact at a power of two."""
    mantissa, exponent = torch.frexp(largest_over_max(groups))
    exact = mantissa == POWER_OF_TWO_MANTISSA
    return torch.ldexp(torch.ones_like(mantissa), torch.where(exact, exponent - 1, exponent))


class QuantisedProjection(nn.Module):
    """A projection whose input is quantised to E4M3 per 128 values of a row, under the scales `scale_rule` gives,
    before it meets the dequantised weight, in `compute`, the result in the input's dtype."""

    dequantised: Tensor
    compute: torch.dtype
    scale_rule: Callable[[Tensor], Tensor]

    def __init__(self, weight: Tensor, compute: torch.dtype, scale_rule: Callable[[Tensor], Tensor]) -> None:
        super().__init__()
        # why: a plain attribute, not a buffer, so the model's cast to its dtype leaves the weight in `compute`
        self.dequantised = weight.to(compute)
        self.compute = compute
        self.scale_rule = scale_rule

    @override
    def forward(self, x: Tensor) -> Tensor:
        """x [..., in] to [..., out]."""
        groups = x.to(self.compute).reshape(*x.shape[:-1], -1, ACTIVATION_GROUP)
        scale = self.scale_rule(groups)
        quantised = (groups / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).to(self.compute) * scale
        return F.linear(quantised.flatten(-2), self.dequantised).to(x.dtype)


def dense_projection(weights: WeightSource, stem: str, compute: torch.dtype) -> QuantisedProjection:
    """The FP8 projection `stem` (its name up to `weight`), dequantised, its input under `largest_over_max`."""
    weight = _fp8(weights.tensor(f"{stem}weight"), weights.tensor(f"{stem}weight_scale_inv"))
    return QuantisedProjection(weight, compute, largest_over_max)


def expert_projection(weights: WeightSource, stem: str, compute: torch.dtype) -> QuantisedProjection:
    """The routed expert's MXFP4 projection `stem` (its name up to `weight`), dequantised, its input under
    `power_of_two`."""
    weight = _fp4(weights.tensor(f"{stem}weight"), weights.tensor(f"{stem}weight_scale"))
    return QuantisedProjection(weight, compute, power_of_two)


def reference_expert(
    config: MiMoConfig, weights: WeightSource, layer: int, expert: int, compute: torch.dtype
) -> nn.Module:
    """Xiaomi's `MiMoV2MLP` as routed expert `expert` of layer `layer`, its three MXFP4 projections the plugin's,
    dequantised, each input under `power_of_two`, computing in `compute`; called on rows [n, hidden], it gives the
    expert's output [n, hidden] in their dtype."""
    mlp: Any = modelling().MiMoV2MLP(reference_config(config), intermediate_size=config.moe_intermediate_size).eval()
    stem = f"{LAYERS}{layer}.mlp.experts.{expert}."
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(mlp, name, expert_projection(weights, f"{stem}{name}.", compute))
    return mlp


class WidenedGate(nn.Module):
    """Xiaomi's router, its weights returned in the wider of fp32 and the rows' dtype. The reference's combine adds
    float64 expert rows into a sum of its weights' dtype, fp32, which `index_add_` refuses; widening the weights makes
    the float64 model's sum float64 and leaves a bf16 model's fp32."""

    gate: Any

    def __init__(self, gate: nn.Module) -> None:
        super().__init__()
        self.gate = gate

    @override
    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        """The picked experts and their weights for `hidden` [batch, positions, hidden]."""
        picked, weights = self.gate(hidden)
        return picked, weights.to(torch.promote_types(weights.dtype, hidden.dtype))


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceRows:
    """Every layer's output rows [positions, hidden] and the logits [positions, vocab], in the model's dtype."""

    layers: tuple[Tensor, ...]
    logits: Tensor


def reference_config(config: MiMoConfig) -> Any:
    """Xiaomi's `MiMoV2Config` of the plugin configuration's text model, with eager attention."""
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    with warnings.catch_warnings():
        # why: Xiaomi's configuration calls transformers' `rope_config_validation`, which 5.10 keeps and marks
        # deprecated; the check it runs still holds the rotary fields
        warnings.filterwarnings("ignore", message="`rope_config_validation` is deprecated", category=FutureWarning)
        reference = _configuration(config, heads, kv_heads)
    reference._attn_implementation = "eager"
    return reference


def _configuration(config: MiMoConfig, heads: int, kv_heads: int) -> Any:
    """Xiaomi's `MiMoV2Config` with the plugin configuration's fields."""
    return modelling().MiMoV2Config(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=config.head_dim,
        v_head_dim=config.v_head_dim,
        swa_num_attention_heads=heads,
        swa_num_key_value_heads=kv_heads,
        swa_head_dim=config.head_dim,
        swa_v_head_dim=config.v_head_dim,
        max_position_embeddings=config.max_positions,
        layernorm_epsilon=config.rms_norm_eps,
        rope_theta=config.rope_theta,
        swa_rope_theta=config.swa_rope_theta,
        sliding_window=config.sliding_window,
        add_swa_attention_sink_bias=True,
        hybrid_layer_pattern=[0 if kind == GLOBAL else 1 for kind in config.layer_types],
        partial_rotary_factor=config.rotary_dim / config.head_dim,
        n_routed_experts=config.n_routed_experts,
        moe_intermediate_size=config.moe_intermediate_size,
        num_experts_per_tok=config.num_experts_per_tok,
        n_group=1,
        topk_group=1,
        moe_layer_freq=[0 if kind == DENSE else 1 for kind in config.mlp_types],
        attention_projection_layout="fused_qkv",
        attention_value_scale=config.attention_value_scale,
    )


class ReferenceMiMo:
    """Xiaomi's text model on the plugin's weights at `dtype`, bf16 or float64."""

    def __init__(self, config: MiMoConfig, weights: WeightSource, dtype: torch.dtype) -> None:
        self._config = config
        model: Any = modelling().MiMoV2ForCausalLM(reference_config(config)).eval()
        model.model.embed_tokens.weight.data = weights.tensor(EMBEDDING).double()
        model.model.norm.weight.data = weights.tensor(FINAL_NORM).double()
        model.lm_head.weight.data = weights.tensor(OUTPUT_HEAD).double()
        for index, layer in enumerate(model.model.layers):
            self._plain(layer, weights, f"{LAYERS}{index}.")
        model.to(dtype)
        compute = torch.float32 if dtype == torch.bfloat16 else dtype
        for index, layer in enumerate(model.model.layers):
            self._quantised(layer, weights, f"{LAYERS}{index}.", compute)
        self._model: Any = model
        self._rows: list[list[Tensor]] = [[] for _ in model.model.layers]
        for index, layer in enumerate(model.model.layers):
            layer.register_forward_hook(functools.partial(self._record, index))

    def _plain(self, layer: Any, weights: WeightSource, prefix: str) -> None:
        """The layer's tensors served unquantised, in float64 until the model takes its dtype."""
        layer.input_layernorm.weight.data = weights.tensor(f"{prefix}input_layernorm.weight").double()
        layer.post_attention_layernorm.weight.data = weights.tensor(
            f"{prefix}post_attention_layernorm.weight"
        ).double()
        layer.self_attn.o_proj.weight.data = weights.tensor(f"{prefix}self_attn.o_proj.weight").double()
        if layer.self_attn.attention_sink_bias is not None:
            sink = weights.tensor(f"{prefix}self_attn.attention_sink_bias").double()
            layer.self_attn.attention_sink_bias.data = sink
        if hasattr(layer.mlp, "gate") and hasattr(layer.mlp.gate, "e_score_correction_bias"):
            layer.mlp.gate.weight.data = weights.tensor(f"{prefix}mlp.gate.weight").double()

    def _quantised(self, layer: Any, weights: WeightSource, prefix: str, compute: torch.dtype) -> None:
        """The layer's quantised projections, dequantised into `QuantisedProjection`s computing in `compute`, and the
        correction bias in fp32 (in float64 for a float64 model, which holds its fp32 values exactly)."""
        attention = f"{prefix}self_attn.qkv_proj."
        fused = _fp8(weights.tensor(f"{attention}weight"), weights.tensor(f"{attention}weight_scale_inv"))
        layer.self_attn.qkv_proj = QuantisedProjection(_split_order(self._config, fused), compute, largest_over_max)
        if not hasattr(layer.mlp, "experts"):
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(layer.mlp, name, dense_projection(weights, f"{prefix}mlp.{name}.", compute))
            return
        bias = weights.tensor(f"{prefix}mlp.gate.e_score_correction_bias")
        layer.mlp.gate.e_score_correction_bias.data = bias.to(torch.float32 if compute == torch.float32 else compute)
        layer.mlp.gate = WidenedGate(layer.mlp.gate)
        for expert, module in enumerate(layer.mlp.experts):
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(module, name, expert_projection(weights, f"{prefix}mlp.experts.{expert}.{name}.", compute))

    def _masks(self, ids: Tensor, cache: object, positions: Tensor) -> dict[str, Any]:
        """The causal and sliding-window masks of a call, made by transformers' own mask functions, as Xiaomi's
        `MiMoV2Model.forward` makes them but for one keyword: transformers 5.10 names the input `inputs_embeds`, where
        the modelling file passes `input_embeds`, so the driver makes the masks and passes them in."""
        arguments: dict[str, Any] = {
            "config": self._model.config,
            "inputs_embeds": self._model.model.embed_tokens(ids),
            "attention_mask": None,
            "past_key_values": cache,
            "position_ids": positions,
        }
        masking: Any = masking_utils
        return {
            "full_attention": masking.create_causal_mask(**arguments),
            "sliding_window_attention": masking.create_sliding_window_causal_mask(**arguments),
        }

    def _record(self, index: int, _module: nn.Module, _inputs: object, output: Tensor) -> None:
        self._rows[index].append(output[0])

    @torch.no_grad()
    def rows(self, token_ids: Sequence[int], frames: Sequence[int]) -> ReferenceRows:
        """`token_ids` through the model in calls of `frames` positions each, in order, over one cache."""
        for recorded in self._rows:
            recorded.clear()
        cache = modelling().DynamicCache(config=self._model.config)
        logits: list[Tensor] = []
        start = 0
        for count in frames:
            ids = torch.tensor([list(token_ids[start : start + count])])
            positions = torch.arange(start, start + count)[None]
            masks = self._masks(ids, cache, positions)
            output = self._model(
                input_ids=ids, attention_mask=masks, position_ids=positions, past_key_values=cache, use_cache=True
            )
            logits.append(output.logits[0])
            start += count
        return ReferenceRows(layers=tuple(torch.cat(rows) for rows in self._rows), logits=torch.cat(logits))


def reference_router(config: MiMoConfig, weights: WeightSource, layer: int) -> nn.Module:
    """Xiaomi's `MiMoV2MoEGate` of routed layer `layer`, its weight and fp32 correction bias the plugin's; called on
    rows [1, n, hidden], it gives their picked experts [n, picks] and weights [n, picks] in fp32."""
    gate: Any = modelling().MiMoV2MoEGate(reference_config(config)).eval()
    prefix = f"{LAYERS}{layer}.mlp.gate."
    gate.weight.data = weights.tensor(f"{prefix}weight")
    gate.e_score_correction_bias.data = weights.tensor(f"{prefix}e_score_correction_bias")
    return gate
