"""The MiMo-V2 configurations the plugin serves: MiMo-V2.6-Pro-RL and its architecture at a size the CPU ring computes.

Precedent: Xiaomi's `MiMoV2Config` (`configuration_mimo_v2.py` at revision 73875d00, Apache-2.0), whose field names
`MiMoConfig` keeps where it has them, the Qwen3.5 plugin's `config.py` for the shape of a configuration read from a
revision's own files. The real configuration is built from the revision's files, vendored byte for byte in
`plugins/vendor/mimo_v2/MiMo-V2.6-Pro-RL/` (VENDOR-1): `config.json` for the target, `dflash/config.json` for its
DFlash drafter, and the end ids of `generation_config.json`, then the id of `tokenizer_config.json`'s `eos_token`, then
`config.json`'s own, without repeats. The served context is the engine's `SERVED_CONTEXT`, or the model's own
`max_position_embeddings` where that is shorter, as for V4.

What the layer code takes as given is held to it, and anything else is refused by name (`RevisionConfigError`): a
`MiMoV2ForCausalLM` in bf16 with SiLU MLPs; the fused QKV layout, one chunk of query, key and value rows per key-value
head; dense projections in FP8 E4M3 with one scale per 128 x 128 block and routed experts in MXFP4 with one scale per
32 values, `o_proj` alone left in bf16; sigmoid router scores in bf16 with a correction bias (`noaux_tc`), one group,
top-k renormalised, no shared expert and no routed scaling; a sink logit on the sliding-window layers and none on the
global ones; one head shape for both kinds of layer; untied embeddings; default rotary embedding with no scaling; every
count or rule two fields give (the layer patterns' lengths, the rotary factor and base) the same; and a DFlash drafter
that is non-causal over its block, with a sink, sliding-window attention only, the target's widths and value scale,
taps on the target's layers and a block no longer than its window. Left out: the vision and audio encoders and MTP,
since the plugin serves text and drafts with DFlash.

The tiny configuration keeps MiMo's formats, its head sizes, its partial rotary embedding and its layer kinds at
width 256 and a 512-token vocabulary: eight layers, the first dense and global, two more global and five sliding-window
layers with a window of 8, so the CPU ring's prompts wrap every window ring; two key-value heads of two query heads
each, so the fused QKV has two chunks of 704 rows that pad to whole 128-row blocks; eight experts with two a token; and
a two-layer DFlash with a window of 16 tapping layers 0, 3 and 7.
"""

import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import msgspec

from pluralis.contracts.profile import SamplingDefaults
from pluralis.engine.config import SERVED_CONTEXT
from pluralis.engine.plugins.card import card_sampling

GLOBAL: Final = "global"
WINDOW: Final = "window"
DENSE: Final = "dense"
ROUTED: Final = "routed"
# units: rows and values. why: the FP8 projections' scale blocks and the MXFP4 experts' scale groups, which the
# checkpoint's `quantization_config` fixes (`weight_block_size` [128, 128], `mxfp4_block_size` 32) and the build
# refuses otherwise
FP8_BLOCK: Final = 128
FP4_BLOCK: Final = 32


@dataclass(frozen=True, slots=True, kw_only=True)
class DrafterConfig:
    """DFlash's architecture: its layers, heads and MLP, the trained block (the anchor and `block_size - 1` drafts),
    the sliding window over the context it attends to, the target layers whose residual streams it reads (`taps`, in
    the order its `fc` concatenates them), the token whose embedding stands for a draft slot, and its rotary base and
    width. Its values are as wide as its keys."""

    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    block_size: int
    sliding_window: int
    taps: tuple[int, ...]
    mask_token_id: int
    rope_theta: float
    rotary_dim: int


@dataclass(frozen=True, slots=True, kw_only=True)
class MiMoConfig:
    """One MiMo-V2 text architecture with its drafter, its context and the seed of its weights.

    `layer_types` holds "global" or "window" per layer and `mlp_types` "dense" or "routed". Every layer's attention has
    `num_attention_heads` query heads over `num_key_value_heads` key-value heads, queries and keys of `head_dim` and
    values of `v_head_dim`, rotary embedding on the first `rotary_dim` of each query and key head, at `rope_theta` on a
    global layer and `swa_rope_theta` on a window layer, and values scaled by `attention_value_scale`. A window layer
    reads the last `sliding_window` positions and adds a learned sink logit per head to its softmax's denominator.
    """

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    mlp_types: tuple[str, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    v_head_dim: int
    rotary_dim: int
    rope_theta: float
    swa_rope_theta: float
    sliding_window: int
    attention_value_scale: float
    rms_norm_eps: float
    n_routed_experts: int
    num_experts_per_tok: int
    drafter: DrafterConfig
    weight_seed: int
    max_positions: int
    eos_token_ids: tuple[int, ...]
    revision: str

    def qkv_chunk_rows(self) -> int:
        """The rows of one key-value head's chunk of the fused QKV: its query heads, then its key and value heads."""
        group = self.num_attention_heads // self.num_key_value_heads
        return group * self.head_dim + self.head_dim + self.v_head_dim

    def padded_chunk_rows(self) -> int:
        """A chunk's rows rounded up to whole FP8 blocks, as the checkpoint's scales count them."""
        return -(-self.qkv_chunk_rows() // FP8_BLOCK) * FP8_BLOCK


TINY: Final = MiMoConfig(
    vocab_size=512,
    hidden_size=256,
    intermediate_size=512,
    moe_intermediate_size=128,
    num_hidden_layers=8,
    layer_types=(GLOBAL, WINDOW, WINDOW, GLOBAL, WINDOW, WINDOW, WINDOW, GLOBAL),
    mlp_types=(DENSE, *(ROUTED,) * 7),
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=192,
    v_head_dim=128,
    rotary_dim=64,
    rope_theta=10_000_000.0,
    swa_rope_theta=10_000.0,
    sliding_window=8,
    attention_value_scale=0.612,
    rms_norm_eps=1e-5,
    n_routed_experts=8,
    num_experts_per_tok=2,
    drafter=DrafterConfig(
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        intermediate_size=512,
        block_size=8,
        sliding_window=16,
        taps=(0, 3, 7),
        mask_token_id=511,
        rope_theta=10_000.0,
        rotary_dim=64,
    ),
    weight_seed=0,
    max_positions=256,
    # why: no end token of MiMo's tokenizer falls inside the toy's 512-token vocabulary, so the toy ends no sequence
    eos_token_ids=(),
    # why: the toy renders a chat with MiMo-V2.6-Pro-RL's template
    revision="MiMo-V2.6-Pro-RL",
)

# why: the revisions' own files, one folder per repository, which the engine build names with the sources
VENDOR: Final = Path(__file__).resolve().parents[1] / "vendor" / "mimo_v2"
CONFIG_FILE, GENERATION_FILE, TOKENIZER_FILE = "config.json", "generation_config.json", "tokenizer_config.json"
DRAFTER_FILE: Final = "dflash/config.json"
# why: what the layer code takes as given, by field of `config.json`, each with the values it takes
TAKEN_AS_GIVEN: Final[Mapping[str, tuple[object, ...]]] = MappingProxyType(
    {
        "architectures": (("MiMoV2ForCausalLM",),),
        "model_type": ("mimo_v2",),
        "dtype": ("bfloat16",),
        "hidden_act": ("silu",),
        "attention_bias": (False,),
        "attention_projection_layout": ("fused_qkv",),
        "add_full_attention_sink_bias": (False,),
        "add_swa_attention_sink_bias": (True,),
        "scoring_func": ("sigmoid",),
        "topk_method": ("noaux_tc",),
        "norm_topk_prob": (True,),
        "n_group": (1,),
        "topk_group": (1,),
        "n_shared_experts": (None,),
        "routed_scaling_factor": (None,),
        "tie_word_embeddings": (False,),
    }
)
QUANTISATION_AS_GIVEN: Final[Mapping[str, tuple[object, ...]]] = MappingProxyType(
    {
        "quant_method": ("fp8",),
        "fmt": ("e4m3",),
        "activation_scheme": ("dynamic",),
        "weight_block_size": ((FP8_BLOCK, FP8_BLOCK),),
        "store_dtype": ("mxfp4",),
        "mxfp4_block_size": (FP4_BLOCK,),
    }
)
DRAFTER_AS_GIVEN: Final[Mapping[str, tuple[object, ...]]] = MappingProxyType(
    {
        "architectures": (("DFlashDraftModel",),),
        "is_causal": (False,),
        "add_swa_attention_sink_bias": (True,),
        "use_sliding_window": (True,),
        "hidden_act": ("silu",),
        "attention_bias": (False,),
        "tie_word_embeddings": (False,),
    }
)


class _Rotary(msgspec.Struct, frozen=True, kw_only=True):
    rope_type: str
    # why: the legacy key Xiaomi's configuration copies over `rope_type` when both are present, so it rules
    legacy_type: str | None = msgspec.field(default=None, name="type")
    partial_rotary_factor: float
    rope_theta: float


class _Quantisation(msgspec.Struct, frozen=True, kw_only=True):
    quant_method: str
    fmt: str
    activation_scheme: str
    weight_block_size: tuple[int, int]
    store_dtype: str
    mxfp4_block_size: int
    ignored_layers: tuple[str, ...]


class _Revision(msgspec.Struct, frozen=True, kw_only=True):
    architectures: tuple[str, ...]
    model_type: str
    dtype: str
    hidden_act: str
    attention_bias: bool
    attention_projection_layout: str
    add_full_attention_sink_bias: bool
    add_swa_attention_sink_bias: bool
    scoring_func: str
    topk_method: str
    norm_topk_prob: bool
    n_group: int
    topk_group: int
    n_shared_experts: int | None
    routed_scaling_factor: float | None
    tie_word_embeddings: bool
    max_position_embeddings: int
    quantization_config: _Quantisation
    rope_parameters: _Rotary
    rope_theta: float
    rope_scaling: dict[str, object] | None = None
    sliding_window_size: int
    moe_router_dtype: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    hybrid_layer_pattern: tuple[int, ...]
    moe_layer_freq: tuple[int, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    v_head_dim: int
    swa_num_attention_heads: int
    swa_num_key_value_heads: int
    swa_head_dim: int
    swa_v_head_dim: int
    partial_rotary_factor: float
    swa_rope_theta: float
    sliding_window: int
    attention_value_scale: float
    layernorm_epsilon: float
    n_routed_experts: int
    num_experts_per_tok: int
    eos_token_id: int


class _DFlashSettings(msgspec.Struct, frozen=True, kw_only=True):
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    block_size: int
    attention_value_scale: float
    attention_sink_bias: bool


class _Drafter(msgspec.Struct, frozen=True, kw_only=True):
    architectures: tuple[str, ...]
    is_causal: bool
    add_swa_attention_sink_bias: bool
    use_sliding_window: bool
    hidden_act: str
    attention_bias: bool
    tie_word_embeddings: bool
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    v_head_dim: int
    partial_rotary_factor: float
    block_size: int
    sliding_window: int
    layer_types: tuple[str, ...]
    rope_theta: float
    rms_norm_eps: float
    vocab_size: int
    num_target_layers: int
    target_hidden_size: int
    dflash_config: _DFlashSettings


class _Generation(msgspec.Struct, frozen=True, kw_only=True):
    eos_token_id: int | tuple[int, ...]


class _AddedToken(msgspec.Struct, frozen=True, kw_only=True):
    content: str


class _Tokenizer(msgspec.Struct, frozen=True, kw_only=True):
    eos_token: str
    added_tokens_decoder: dict[int, _AddedToken]


class RevisionConfigError(ValueError):
    """A revision's configuration that names a value the layer code does not take, refused by the field's name."""

    def __init__(self, folder: Path, field: str, value: object) -> None:
        super().__init__(f"{folder.name}'s {field} is {value!r}, which the MiMo-V2 layer code does not take")


def from_revision_files(folder: Path) -> MiMoConfig:
    """The configuration of the revision whose files are in `folder`: the target's fields from `config.json`, the
    drafter's from `dflash/config.json`, the served context, weight seed 0, which no checkpoint's model reads, and the
    end ids in the order the module names. A value the layer code does not take is refused by name
    (`RevisionConfigError`), and a file of another shape by msgspec's `ValidationError`."""
    revision = msgspec.json.decode((folder / CONFIG_FILE).read_bytes(), type=_Revision)
    drafter = msgspec.json.decode((folder / DRAFTER_FILE).read_bytes(), type=_Drafter)
    _refuse_untaken(folder, revision, drafter)
    return MiMoConfig(
        vocab_size=revision.vocab_size,
        hidden_size=revision.hidden_size,
        intermediate_size=revision.intermediate_size,
        moe_intermediate_size=revision.moe_intermediate_size,
        num_hidden_layers=revision.num_hidden_layers,
        layer_types=tuple(GLOBAL if kind == 0 else WINDOW for kind in revision.hybrid_layer_pattern),
        mlp_types=tuple(DENSE if kind == 0 else ROUTED for kind in revision.moe_layer_freq),
        num_attention_heads=revision.num_attention_heads,
        num_key_value_heads=revision.num_key_value_heads,
        head_dim=revision.head_dim,
        v_head_dim=revision.v_head_dim,
        rotary_dim=int(revision.head_dim * revision.partial_rotary_factor),
        rope_theta=revision.rope_parameters.rope_theta,
        swa_rope_theta=revision.swa_rope_theta,
        sliding_window=revision.sliding_window,
        attention_value_scale=revision.attention_value_scale,
        rms_norm_eps=revision.layernorm_epsilon,
        n_routed_experts=revision.n_routed_experts,
        num_experts_per_tok=revision.num_experts_per_tok,
        drafter=DrafterConfig(
            num_hidden_layers=drafter.num_hidden_layers,
            num_attention_heads=drafter.num_attention_heads,
            num_key_value_heads=drafter.num_key_value_heads,
            head_dim=drafter.head_dim,
            intermediate_size=drafter.intermediate_size,
            block_size=drafter.block_size,
            sliding_window=drafter.sliding_window,
            taps=drafter.dflash_config.target_layer_ids,
            mask_token_id=drafter.dflash_config.mask_token_id,
            rope_theta=drafter.rope_theta,
            rotary_dim=int(drafter.head_dim * drafter.partial_rotary_factor),
        ),
        weight_seed=0,
        max_positions=min(SERVED_CONTEXT.value, revision.max_position_embeddings),
        eos_token_ids=_end_ids(folder, revision.eos_token_id),
        revision=folder.name,
    )


def _refuse_untaken(folder: Path, revision: _Revision, drafter: _Drafter) -> None:
    """Refuse by name a value of the target's or the drafter's files that the layer code does not take."""
    quantisation, settings = revision.quantization_config, drafter.dflash_config
    named: list[tuple[str, object, tuple[object, ...]]] = [
        (field, getattr(revision, field), allowed) for field, allowed in TAKEN_AS_GIVEN.items()
    ]
    named += [(f"quantization_config.{f}", getattr(quantisation, f), a) for f, a in QUANTISATION_AS_GIVEN.items()]
    named += [(f"dflash/{field}", getattr(drafter, field), allowed) for field, allowed in DRAFTER_AS_GIVEN.items()]
    # why: the layer code builds every attention layer at one head shape, so the window layers' must equal the global
    swa = (revision.swa_num_attention_heads, revision.swa_num_key_value_heads, revision.swa_head_dim)
    shape = (revision.num_attention_heads, revision.num_key_value_heads, revision.head_dim)
    named += [("swa head shape", (*swa, revision.swa_v_head_dim), ((*shape, revision.v_head_dim),))]
    named += [("hybrid_layer_pattern", kind, (0, 1)) for kind in revision.hybrid_layer_pattern]
    named += [("moe_layer_freq", kind, (0, 1)) for kind in revision.moe_layer_freq]
    named += [("dflash/layer_types", kind, ("sliding_attention",)) for kind in drafter.layer_types]
    # why: the drafter reads the target's widths, vocabulary and value scale, and drafts a block of one width
    named += [
        ("dflash/hidden_size", drafter.hidden_size, (revision.hidden_size,)),
        ("dflash/target_hidden_size", drafter.target_hidden_size, (revision.hidden_size,)),
        ("dflash/vocab_size", drafter.vocab_size, (revision.vocab_size,)),
        ("dflash/num_target_layers", drafter.num_target_layers, (revision.num_hidden_layers,)),
        ("dflash/v_head_dim", drafter.v_head_dim, (drafter.head_dim,)),
        ("dflash/attention_value_scale", settings.attention_value_scale, (revision.attention_value_scale,)),
        ("dflash/attention_sink_bias", settings.attention_sink_bias, (True,)),
        ("dflash/dflash_config.block_size", settings.block_size, (drafter.block_size,)),
        ("dflash/rms_norm_eps", drafter.rms_norm_eps, (revision.layernorm_epsilon,)),
    ]
    layers, rotary = tuple(range(revision.num_hidden_layers)), revision.rope_parameters
    named += [("dflash/target_layer_ids", tap, layers) for tap in settings.target_layer_ids]
    # why: a stage maps each tapped layer to one block of `fc`, so a layer tapped twice would drop one block's product
    taps = settings.target_layer_ids
    repeated = tuple(sorted({tap for tap in taps if taps.count(tap) > 1}))
    named += [("dflash/target_layer_ids repeated", repeated, ((),))]
    # why: one count and one rotary rule each, read from more than one field, which must agree
    named += [
        ("rope_parameters.rope_type", rotary.rope_type, ("default",)),
        ("rope_parameters.type", rotary.legacy_type, (None, "default")),
        ("rope_scaling", revision.rope_scaling, (None,)),
        ("rope_parameters.partial_rotary_factor", rotary.partial_rotary_factor, (revision.partial_rotary_factor,)),
        ("rope_theta", revision.rope_theta, (rotary.rope_theta,)),
        ("hybrid_layer_pattern length", len(revision.hybrid_layer_pattern), (revision.num_hidden_layers,)),
        ("moe_layer_freq length", len(revision.moe_layer_freq), (revision.num_hidden_layers,)),
        ("dflash/layer_types length", len(drafter.layer_types), (drafter.num_hidden_layers,)),
        ("dflash/block_size", drafter.block_size, tuple(range(2, drafter.sliding_window + 1))),
        ("sliding_window_size", revision.sliding_window_size, (revision.sliding_window,)),
        ("moe_router_dtype", revision.moe_router_dtype, ("bfloat16",)),
    ]
    # why: the weight specs serve every text layer's `o_proj` in bf16 and every other dense projection in FP8, so the
    # quantisation must leave out exactly the layers' `o_proj`; entries outside the text layers (MTP's) are left out
    kept = {name for name in revision.quantization_config.ignored_layers if name.startswith("model.layers.")}
    o_projs = {f"model.layers.{layer}.self_attn.o_proj" for layer in layers}
    named += [("quantization_config.ignored_layers", sorted(kept ^ o_projs)[:4], ([],))]
    for field, value, allowed in named:
        if value not in allowed:
            raise RevisionConfigError(folder, field, value)


def _end_ids(folder: Path, config_end: int) -> tuple[int, ...]:
    """The ids generation stops at, without repeats: `generation_config.json`'s, the id `tokenizer_config.json` gives
    its `eos_token`, then `config_end`. An `eos_token` that is not exactly one of the tokenizer's added tokens is
    refused by name, since generation would run past each chat turn's end."""
    stops = msgspec.json.decode((folder / GENERATION_FILE).read_bytes(), type=_Generation).eos_token_id
    ids = [stops] if isinstance(stops, int) else list(stops)
    tokenizer = msgspec.json.decode((folder / TOKENIZER_FILE).read_bytes(), type=_Tokenizer)
    named = [token for token, added in tokenizer.added_tokens_decoder.items() if added.content == tokenizer.eos_token]
    if len(named) != 1:
        raise RevisionConfigError(folder, "eos_token", tokenizer.eos_token)
    return tuple(dict.fromkeys([*ids, *named, config_end]))


MIMO_V26_PRO_RL_ID: Final = "mimo-v2.6-pro-rl"
MIMO_V26_PRO_RL_FOLDER: Final = VENDOR / "MiMo-V2.6-Pro-RL"
MIMO_V26_PRO_RL: Final = from_revision_files(MIMO_V26_PRO_RL_FOLDER)
MIMO_V2_TINY_ID: Final = "mimo-v2-tiny"

CONFIGS: Final[Mapping[str, MiMoConfig]] = MappingProxyType(
    {MIMO_V2_TINY_ID: TINY, MIMO_V26_PRO_RL_ID: MIMO_V26_PRO_RL}
)
# why: the layers of each stage of a test ring, by model id and stage count: MiMo-V2.6-Pro-RL's eight stages of
# [8, 9 x 6, 8] layers, one to an RTX PRO 6000 Server Edition card, which fits each stage's weights and 11 sessions at
# 131,072 positions, and the tiny model's three of the ring lane, a head with the dense global layer and two window
# layers, a body opening on global layer 3 and a tail ending on global layer 7
RING_CUTS: Final[Mapping[str, Mapping[int, tuple[range, ...]]]] = MappingProxyType(
    {
        MIMO_V26_PRO_RL_ID: MappingProxyType(
            {8: tuple(itertools.starmap(range, itertools.pairwise((0, 8, 17, 26, 35, 44, 53, 62, 70))))}
        ),
        MIMO_V2_TINY_ID: MappingProxyType({3: tuple(itertools.starmap(range, itertools.pairwise((0, 3, 6, 8))))}),
    }
)
# why: the draft length K MiMo-V2.6-Pro-RL's test rings serve: its DFlash drafter's whole trained block, the
# `block_size - 1` drafts after the anchor, the most its stages take (`MiMoV2Plugin.spec`'s `draft_block_size`)
RING_DRAFT_LENGTHS: Final[Mapping[str, int]] = MappingProxyType(
    {MIMO_V26_PRO_RL_ID: MIMO_V26_PRO_RL.drafter.block_size - 1}
)
# units: positions. why: the prefill chunk MiMo-V2.6-Pro-RL's test rings serve, the widest a MiMo stage runs
# (`state.PROMPT_CHUNK`, which imports this module, so it isn't read here); the plugin refuses a wider chunk
RING_PREFILL_CHUNKS: Final[Mapping[str, int]] = MappingProxyType({MIMO_V26_PRO_RL_ID: 32})
# why: the sampling MiMo-V2.6-Pro-RL's card recommends, its revision's temperature 1.0 and top-p 0.95, the one top-p it
# names for every turn
CARD_SAMPLING: Final[Mapping[str, SamplingDefaults]] = MappingProxyType(
    {MIMO_V26_PRO_RL_ID: card_sampling(MIMO_V26_PRO_RL_FOLDER / GENERATION_FILE)}
)
