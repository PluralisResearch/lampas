"""The Qwen3.5 configurations the plugin serves are Qwen3.8-27B itself and its architecture at a size the CPU ring
computes.

Precedent: transformers' `Qwen3_5TextConfig` (`models/qwen3_5/configuration_qwen3_5.py` at 5.10.1, Apache-2.0), whose
field names `Qwen35Config` keeps, and the text configuration of Qwen/Qwen3.8-27B at revision 1d4bf0f2 (`config.json`,
model type `qwen3_5`), whose values the tiny configuration keeps wherever its size allows.
Eight layers, three Gated DeltaNet layers then one full-attention layer, twice, so the ring lane's cut [0, 3), [3, 6),
[6, 8) gives a head of linear layers only and a body and a tail with both kinds; the real head dimensions (128 for the
linear-attention heads, 256 for the attention heads with rotary embedding on a quarter of each); the real groupings,
three value heads to each key head of the linear attention and six query heads to each key-value head of the full
attention; the output gate, the zero-centred norms, the width-4 convolution, the rotary base and its interleaved
sections; and one MTP layer that drafts, as the checkpoint's `mtp_num_hidden_layers` 1 says. Width 256 and a 512-token
vocabulary, as the tiny DeepSeek V4's. Every weight is bf16, as in the checkpoint, and the recurrent state fp32, as
its `mamba_ssm_dtype` asks. The fields that transformers has and this configuration leaves out are the vision
encoder's (the plugin is text only), the token ids of the chat template, the attention bias and dropout (none and 0 in
Qwen3.8), and `full_attention_interval`, which `layer_types` spells out. The configuration adds `weight_seed`, the
seed of the seeded weights, and `max_positions`, the context the state is sized for (transformers'
`max_position_embeddings`).

A real model's configuration is built from its revision's own files, vendored byte for byte in
`plugins/vendor/qwen3_5/<repository name>/` (VENDOR-1), which the engine build names with its sources
(`config.ENGINE_BUILD`): `config.json` field for field (`from_revision_files`), with the served context of 8,192
positions in place of its own and the end-of-sequence ids of the revision's files, in this order without repeats:
`generation_config.json`'s `eos_token_id` where the revision has that file, the id of `tokenizer_config.json`'s
`eos_token` (`<|im_end|>`, the end of a chat turn) and `config.json`'s `eos_token_id` (`<|endoftext|>`). `qwen3.8-27b`
is Qwen3.8-27B's, its weights from its checkpoint (`checkpoints`). The text configuration's other fields hold what the
layer code takes as given, and a value other than its own is refused by name (`RevisionConfigError`): the
`Qwen3_5ForConditionalGeneration` architecture, bf16 weights, the output gate on the attention (`output_gate_type`
"swish" where the file names it), SiLU in the MLP and on the gated norm, an fp32 recurrent state, no attention bias,
no layer without its mixer, one MTP layer that embeds through the model's own
embedding, and rotary positions of the default type, interleaved.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Final

import msgspec

from pluralis.contracts.profile import SamplingDefaults
from pluralis.engine.plugins.card import card_sampling

LINEAR: Final = "linear_attention"
FULL: Final = "full_attention"
# why: the chunk form's tile, transformers' `torch_chunk_gated_delta_rule` chunk size and flash-linear-attention's BT;
# a prefill chunk whose boundaries fall on multiples of it splits no tile
CHUNK_TILE: Final = 64


@dataclass(frozen=True, slots=True, kw_only=True)
class Qwen35Config:
    """One Qwen3.5 text architecture, in `Qwen3_5TextConfig`'s names, with its context and the seed of its weights.

    `layer_types` holds one entry per layer, "linear_attention" for a Gated DeltaNet layer and "full_attention" for an
    attention layer. `mrope_section` splits the rotary frequencies among the three position axes; text positions are
    the same on all three, so it changes nothing for the plugin and stays to build the reference. The MTP layer is a
    full-attention layer with the same shapes. `tie_word_embeddings` says that the output head is the embedding
    matrix, so the checkpoint holds no `lm_head.weight` and the tail reads the embedding for its logits. `revision`
    names the vendored folder of the revision whose files describe the model (`VENDOR / revision`), its chat
    template among them.
    """

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    partial_rotary_factor: float
    rope_theta: float
    mrope_section: tuple[int, int, int]
    rms_norm_eps: float
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    weight_seed: int
    max_positions: int
    eos_token_ids: tuple[int, ...]
    tie_word_embeddings: bool
    revision: str


TINY: Final = Qwen35Config(
    vocab_size=512,
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=8,
    layer_types=(LINEAR, LINEAR, LINEAR, FULL) * 2,
    num_attention_heads=6,
    num_key_value_heads=1,
    head_dim=256,
    partial_rotary_factor=0.25,
    rope_theta=10_000_000.0,
    mrope_section=(11, 11, 10),
    rms_norm_eps=1e-6,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_num_key_heads=2,
    linear_num_value_heads=6,
    weight_seed=0,
    max_positions=256,
    # why: no end token of Qwen's tokenizer falls inside the toy's 512-token vocabulary, so the toy ends no sequence
    eos_token_ids=(),
    tie_word_embeddings=False,
    # why: the toy keeps Qwen3.8-27B's values wherever its size allows, and renders a chat with that revision's
    # template
    revision="Qwen3.8-27B",
)
# why: the toy with its output head tied to its embedding, as Qwen3.5-4B's checkpoint has it, so the ring lane runs
# a tail whose logits read the embedding matrix; it renders a chat with that revision's template
TINY_TIED: Final = replace(TINY, tie_word_embeddings=True, revision="Qwen3.5-4B")

# why: the revisions' own files, one folder per repository, which the engine build names with the sources
VENDOR: Final = Path(__file__).resolve().parents[1] / "vendor" / "qwen3_5"
CONFIG_FILE, GENERATION_FILE, TOKENIZER_FILE = "config.json", "generation_config.json", "tokenizer_config.json"
# units: positions. why: the served context is 8,192 positions, as for V4 Flash, so the state is sized for it
SERVED_POSITIONS: Final = 8192
ARCHITECTURES: Final = ("Qwen3_5ForConditionalGeneration",)
# why: the two layer kinds the layer code builds; any other entry of `layer_types` is refused
LAYER_KINDS: Final = (LINEAR, FULL)
# why: what the layer code takes as given, by field of the text configuration and then of its rotary parameters, each
# with the values it takes; `output_gate_type` and `mlp_only_layers`, which some revisions leave out, read None then
TAKEN_AS_GIVEN: Final[Mapping[str, tuple[object, ...]]] = MappingProxyType(
    {
        "model_type": ("qwen3_5_text",),
        "dtype": ("bfloat16",),
        "hidden_act": ("silu",),
        "attn_output_gate": (True,),
        "output_gate_type": ("swish", None),
        "attention_bias": (False,),
        "mlp_only_layers": ((), None),
        "mamba_ssm_dtype": ("float32",),
        "mtp_num_hidden_layers": (1,),
        "mtp_use_dedicated_embeddings": (False,),
    }
)
ROTARY_AS_GIVEN: Final[Mapping[str, tuple[object, ...]]] = MappingProxyType(
    {"rope_type": ("default",), "mrope_interleaved": (True,)}
)


class _Rotary(msgspec.Struct, frozen=True, kw_only=True):
    rope_type: str
    mrope_interleaved: bool
    mrope_section: tuple[int, int, int]
    rope_theta: float
    partial_rotary_factor: float


class _Text(msgspec.Struct, frozen=True, kw_only=True):
    model_type: str
    dtype: str
    hidden_act: str
    attn_output_gate: bool
    output_gate_type: str | None = None
    attention_bias: bool
    mlp_only_layers: tuple[int, ...] | None = None
    mamba_ssm_dtype: str
    mtp_num_hidden_layers: int
    mtp_use_dedicated_embeddings: bool
    tie_word_embeddings: bool
    rope_parameters: _Rotary
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    eos_token_id: int


class _Revision(msgspec.Struct, frozen=True, kw_only=True):
    architectures: tuple[str, ...]
    tie_word_embeddings: bool
    text_config: _Text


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
        super().__init__(f"{folder.name}'s {field} is {value!r}, which the Qwen3.5 layer code does not take")


def from_revision_files(folder: Path) -> Qwen35Config:
    """The configuration of the revision whose `config.json`, `tokenizer_config.json` and, where the revision has one,
    `generation_config.json` are in `folder`: the text configuration field for field, the served context, weight seed
    0, which no checkpoint's model reads, and the end ids of the three files in the order the module names. A value
    the layer code does not take is refused by name (`RevisionConfigError`), and a file of another shape by msgspec's
    `ValidationError`."""
    revision = msgspec.json.decode((folder / CONFIG_FILE).read_bytes(), type=_Revision)
    text, rotary = revision.text_config, revision.text_config.rope_parameters
    named: list[tuple[str, object, tuple[object, ...]]] = [
        ("architectures", revision.architectures, (ARCHITECTURES,)),
        # why: transformers ties the output head by the top-level flag, so it must agree with the text model's
        ("tie_word_embeddings", revision.tie_word_embeddings, (text.tie_word_embeddings,)),
    ]
    named += [(field, getattr(text, field), allowed) for field, allowed in TAKEN_AS_GIVEN.items()]
    named += [(field, getattr(rotary, field), allowed) for field, allowed in ROTARY_AS_GIVEN.items()]
    named += [("layer_types", kind, LAYER_KINDS) for kind in text.layer_types]
    for field, value, allowed in named:
        if value not in allowed:
            raise RevisionConfigError(folder, field, value)
    return Qwen35Config(
        vocab_size=text.vocab_size,
        hidden_size=text.hidden_size,
        intermediate_size=text.intermediate_size,
        num_hidden_layers=text.num_hidden_layers,
        layer_types=text.layer_types,
        num_attention_heads=text.num_attention_heads,
        num_key_value_heads=text.num_key_value_heads,
        head_dim=text.head_dim,
        partial_rotary_factor=rotary.partial_rotary_factor,
        rope_theta=rotary.rope_theta,
        mrope_section=rotary.mrope_section,
        rms_norm_eps=text.rms_norm_eps,
        linear_conv_kernel_dim=text.linear_conv_kernel_dim,
        linear_key_head_dim=text.linear_key_head_dim,
        linear_value_head_dim=text.linear_value_head_dim,
        linear_num_key_heads=text.linear_num_key_heads,
        linear_num_value_heads=text.linear_num_value_heads,
        weight_seed=0,
        max_positions=SERVED_POSITIONS,
        eos_token_ids=_end_ids(folder, text.eos_token_id),
        tie_word_embeddings=text.tie_word_embeddings,
        revision=folder.name,
    )


def _end_ids(folder: Path, config_end: int) -> tuple[int, ...]:
    """The ids generation stops at, without repeats: `generation_config.json`'s where the revision has that file, the
    id `tokenizer_config.json` gives its `eos_token`, then `config_end`, the text configuration's own. An `eos_token`
    that is not exactly one of the tokenizer's added tokens is refused by name, since generation would run past each
    chat turn's end."""
    ids: list[int] = []
    if (folder / GENERATION_FILE).is_file():
        stops = msgspec.json.decode((folder / GENERATION_FILE).read_bytes(), type=_Generation).eos_token_id
        ids += [stops] if isinstance(stops, int) else stops
    tokenizer = msgspec.json.decode((folder / TOKENIZER_FILE).read_bytes(), type=_Tokenizer)
    named = [token for token, added in tokenizer.added_tokens_decoder.items() if added.content == tokenizer.eos_token]
    if len(named) != 1:
        raise RevisionConfigError(folder, "eos_token", tokenizer.eos_token)
    return tuple(dict.fromkeys([*ids, *named, config_end]))


QWEN38_27B_ID: Final = "qwen3.8-27b"
QWEN38_27B_FOLDER: Final = VENDOR / "Qwen3.8-27B"
QWEN38_27B: Final = from_revision_files(QWEN38_27B_FOLDER)
QWEN35_4B_ID: Final = "qwen3.5-4b"
QWEN35_4B: Final = from_revision_files(VENDOR / "Qwen3.5-4B")

CONFIGS: Final[Mapping[str, Qwen35Config]] = MappingProxyType(
    {"qwen3.8-tiny": TINY, "qwen3.8-tiny-tied": TINY_TIED, QWEN38_27B_ID: QWEN38_27B, QWEN35_4B_ID: QWEN35_4B}
)
# why: the layers of each stage of a test ring, by model id and stage count: Qwen3.8-27B's default three-stage cut on
# RTX 4090s, the one with the most memory margin at eight sessions
RING_CUTS: Final[Mapping[str, Mapping[int, tuple[range, ...]]]] = MappingProxyType(
    {QWEN38_27B_ID: MappingProxyType({3: (range(0, 22), range(22, 46), range(46, QWEN38_27B.num_hidden_layers))})}
)
# why: the draft length K Qwen3.8-27B's test rings and real-stage tests serve, by model id
RING_DRAFT_LENGTHS: Final[Mapping[str, int]] = MappingProxyType({QWEN38_27B_ID: 3})
# units: positions. why: the prefill chunk Qwen3.8-27B's test rings serve, by model id: one chunk tile, the narrowest
# chunk a Qwen3.5 stage takes, since the plugin refuses a chunk that isn't a multiple of the tile
RING_PREFILL_CHUNKS: Final[Mapping[str, int]] = MappingProxyType({QWEN38_27B_ID: CHUNK_TILE})
# why: the sampling Qwen3.8-27B's card recommends, its revision's temperature 1.0 and top-p 0.95, the one top-p it
# names for every turn; its top-k of 20 stays out, since the profile holds no top-k
CARD_SAMPLING: Final[Mapping[str, SamplingDefaults]] = MappingProxyType(
    {QWEN38_27B_ID: card_sampling(QWEN38_27B_FOLDER / GENERATION_FILE)}
)
