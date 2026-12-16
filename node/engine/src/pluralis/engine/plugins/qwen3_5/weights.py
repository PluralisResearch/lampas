"""The weight specs of a Qwen3.5 configuration, every tensor's name, shape and served dtype, and its seeded weights,
generated from the weight seed and the tensor's name.

A parameter serves in the configuration's dtype, bf16 (`config.json`'s `dtype`, which `config.from_revision_files`
holds to bf16), unless the reference's keep-in-fp32 list names it, as transformers' `from_pretrained` makes its
parameters; that list is empty for Qwen3.5 (`models/qwen3_5/modeling_qwen3_5.py` at 5.10.1 sets no
`_keep_in_fp32_modules`), so every parameter serves in bf16 whatever dtype its checkpoint stores it in, and the load
converts each stored tensor to its served dtype (`plugins.stored_forms`).

Precedent: the DeepSeek V4 plugin's `weights.py`. Each tensor comes from its own generator, seeded from the SHA-256 of
the weight seed and its name, drawn in fp32 on the CPU whatever torch's defaults are, cast to bf16 and then placed on
the stage's device, so a stage generates only its own layers and every device holds the same bits. The names and shapes
are the checkpoint's (the safetensors headers of Qwen/Qwen3.8-27B at revision 1d4bf0f2:
`model.language_model.layers.N.*`, the final norm, `lm_head.weight` and `mtp.*`), so the test kit's driver copies the
same tensors into transformers' modules by name, and the plugin's checkpoint loader (`checkpoint_weights.py`) reads the
same names. Every tensor is drawn from N(0, 0.02), except the gated norm's weights, which are drawn from
1 + N(0, 0.02). The zero-centred norms multiply by one plus their weight, which transformers initialises to zeros, and
the gated norm multiplies by its weight, which transformers initialises to ones. Left out: the vision encoder's
tensors, since the plugin is text only, and the checkpoint loader.
"""

import hashlib
from dataclasses import dataclass, replace
from typing import Final, Protocol

import torch
from torch import Tensor

from pluralis.engine.plugins.qwen3_5.config import FULL, LINEAR, Qwen35Config

# why: the tiny DeepSeek V4's scale for random weights, small enough that the activations of 8 layers stay finite
WEIGHT_STD: Final = 0.02
BF16: Final = torch.bfloat16
F32: Final = torch.float32
CPU: Final = torch.device("cpu")
# why: the checkpoint's names of the tensors outside the layers, which the head, the tail and the drafter read
LAYERS: Final = "model.language_model.layers."
EMBEDDING: Final = "model.language_model.embed_tokens.weight"
FINAL_NORM: Final = "model.language_model.norm.weight"
OUTPUT_HEAD: Final = "lm_head.weight"
MTP: Final = "mtp."
MTP_LAYER: Final = "mtp.layers.0."


class WeightSource(Protocol):
    """Where the layer code takes a stage's tensors from, each by the checkpoint's name, in bf16 and in the shape the
    checkpoint stores. Two sources have this shape, the seeded weights below and a checkpoint's weights, read from the
    files of a pinned revision for a configuration that has one."""

    def names(self) -> tuple[str, ...]:
        """Every tensor name this source holds."""
        ...

    def tensor(self, name: str) -> Tensor:
        """The tensor called `name` on the source's device; a name the source does not hold is refused."""
        ...


class UnknownWeightError(KeyError):
    """A tensor name the configuration's model does not have."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"the Qwen3.5 model has no tensor named {name!r}")


@dataclass(frozen=True, slots=True, kw_only=True)
class WeightSpec:
    """One tensor's shape, the dtype it serves in, and the mean of its normal draw, which is 1 for a gated norm and 0
    for every other tensor."""

    shape: tuple[int, ...]
    mean: float
    dtype: torch.dtype = BF16


# why: the modules the reference keeps in fp32 whatever the configuration's dtype, by the substring transformers
# matches in a parameter's name (`_keep_in_fp32_modules`); `modeling_qwen3_5.py` at 5.10.1 names none
KEEP_IN_FP32: Final[frozenset[str]] = frozenset()


def served_dtype(name: str) -> torch.dtype:
    """The dtype the parameter `name` serves in: fp32 when the reference keeps its module in fp32, else bf16, the
    configuration's dtype."""
    return F32 if any(module in name for module in KEEP_IN_FP32) else BF16


def _normal(*shape: int) -> WeightSpec:
    return WeightSpec(shape=shape, mean=0.0)


def _gated_norm(width: int) -> WeightSpec:
    return WeightSpec(shape=(width,), mean=1.0)


def _linear_attention(config: Qwen35Config, prefix: str) -> dict[str, WeightSpec]:
    """A Gated DeltaNet layer's tensors: the packed query-key-value projection and its depthwise convolution, the
    output gate's projection, the decay and write-strength projections with their per-head scalars, the gated norm and
    the output projection."""
    key_width = config.linear_num_key_heads * config.linear_key_head_dim
    value_width = config.linear_num_value_heads * config.linear_value_head_dim
    packed = 2 * key_width + value_width
    heads, hidden = config.linear_num_value_heads, config.hidden_size
    return {
        f"{prefix}A_log": _normal(heads),
        f"{prefix}conv1d.weight": _normal(packed, 1, config.linear_conv_kernel_dim),
        f"{prefix}dt_bias": _normal(heads),
        f"{prefix}in_proj_a.weight": _normal(heads, hidden),
        f"{prefix}in_proj_b.weight": _normal(heads, hidden),
        f"{prefix}in_proj_qkv.weight": _normal(packed, hidden),
        f"{prefix}in_proj_z.weight": _normal(value_width, hidden),
        f"{prefix}norm.weight": _gated_norm(config.linear_value_head_dim),
        f"{prefix}out_proj.weight": _normal(hidden, value_width),
    }


def _attention(config: Qwen35Config, prefix: str) -> dict[str, WeightSpec]:
    """An attention layer's tensors: the query projection, which also emits the output gate, the key and value
    projections, the output projection and the per-head norms of the query and the key."""
    heads, key_values, head_dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    hidden = config.hidden_size
    return {
        f"{prefix}q_proj.weight": _normal(2 * heads * head_dim, hidden),
        f"{prefix}k_proj.weight": _normal(key_values * head_dim, hidden),
        f"{prefix}v_proj.weight": _normal(key_values * head_dim, hidden),
        f"{prefix}o_proj.weight": _normal(hidden, heads * head_dim),
        f"{prefix}q_norm.weight": _normal(head_dim),
        f"{prefix}k_norm.weight": _normal(head_dim),
    }


def _layer(config: Qwen35Config, prefix: str, kind: str) -> dict[str, WeightSpec]:
    """One decoder layer's tensors: its two norms, its token mixer of `kind` and its gated MLP."""
    hidden, width = config.hidden_size, config.intermediate_size
    mixer = (
        _linear_attention(config, f"{prefix}linear_attn.")
        if kind == LINEAR
        else _attention(config, f"{prefix}self_attn.")
    )
    return {
        f"{prefix}input_layernorm.weight": _normal(hidden),
        **mixer,
        f"{prefix}post_attention_layernorm.weight": _normal(hidden),
        f"{prefix}mlp.gate_proj.weight": _normal(width, hidden),
        f"{prefix}mlp.up_proj.weight": _normal(width, hidden),
        f"{prefix}mlp.down_proj.weight": _normal(hidden, width),
    }


def output_head(config: Qwen35Config) -> str:
    """The name of the tensor the output head multiplies by: the embedding when `config` ties the two, the output
    head's own otherwise."""
    return EMBEDDING if config.tie_word_embeddings else OUTPUT_HEAD


def weight_specs(config: Qwen35Config) -> dict[str, WeightSpec]:
    """Every tensor of the text model and its MTP layer by the checkpoint's name, each in its served dtype
    (`served_dtype`): the embedding, the layers, the final norm, the output head unless it is tied to the embedding,
    and the MTP layer with the norms and the projection in front of it."""
    hidden = config.hidden_size
    specs = {EMBEDDING: _normal(config.vocab_size, hidden)}
    for layer, kind in enumerate(config.layer_types):
        specs |= _layer(config, f"{LAYERS}{layer}.", kind)
    specs[FINAL_NORM] = _normal(hidden)
    if not config.tie_word_embeddings:
        specs[OUTPUT_HEAD] = _normal(config.vocab_size, hidden)
    specs |= {
        f"{MTP}fc.weight": _normal(hidden, 2 * hidden),
        f"{MTP}pre_fc_norm_embedding.weight": _normal(hidden),
        f"{MTP}pre_fc_norm_hidden.weight": _normal(hidden),
        **_layer(config, MTP_LAYER, FULL),
        f"{MTP}norm.weight": _normal(hidden),
    }
    return {name: replace(spec, dtype=served_dtype(name)) for name, spec in specs.items()}


def _seed(weight_seed: int, name: str) -> int:
    """A 64-bit generator seed from the weight seed and the tensor's name."""
    digest = hashlib.sha256(f"{weight_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


class SeededWeights:
    """The tensors of one configuration's model, each generated on the CPU when asked for, the same at every call, and
    returned on `device`."""

    def __init__(self, config: Qwen35Config, *, device: torch.device = CPU) -> None:
        self._config = config
        self._specs = weight_specs(config)
        self._device = device

    def names(self) -> tuple[str, ...]:
        """Every tensor name of the model."""
        return tuple(self._specs)

    def tensor(self, name: str) -> Tensor:
        """The tensor called `name`, in its served dtype on the source's device, is a pure function of the weight seed
        and the name. It is drawn in fp32 on the CPU whatever torch's default device and dtype are, and an unknown
        name is refused."""
        spec = self._specs.get(name)
        if spec is None:
            raise UnknownWeightError(name)
        generator = torch.Generator().manual_seed(_seed(self._config.weight_seed, name))
        drawn = torch.empty(spec.shape, dtype=F32, device=CPU).normal_(spec.mean, WEIGHT_STD, generator=generator)
        return drawn.to(spec.dtype).to(self._device)
