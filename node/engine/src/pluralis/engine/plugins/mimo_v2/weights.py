"""The weight specs of a MiMo-V2 configuration: every tensor a stage reads, by its name in the per-layer variant, with
the shape and dtype the checkpoint stores and the shape and dtype the stage serves it in.

The names are the checkpoint's (`model.layers.N.*`, `model.embed_tokens.weight`, `model.norm.weight`,
`lm_head.weight`), and DFlash's carry the prefix `dflash.` the per-layer variant gives them
(`pluralis.testing.variants`). Precedent: the DeepSeek V4 plugin's split of a stored form from a served one
(`plugins.stored_forms`). Four stored forms differ from their served ones:

- the fused QKV's FP8 values, stored as one chunk of query, key and value rows per key-value head (3,392 rows each on
  MiMo-V2.6-Pro-RL), served with each chunk padded by zero rows to whole 128-row blocks (3,456), the rows its scales,
  stored already in padded blocks, count;
- each routed expert's packed MXFP4 values, stored as bytes (U8), two E2M1 codes a byte, served as
  `float4_e2m1fn_x2`;
- their scales, one power of two per 32 values, stored as bytes (U8), served as `float8_e8m0fnu`;
- DFlash's `fc` [hidden, taps x hidden], stored whole and served on each stage that holds tapped layers as those
  layers' [hidden, hidden] blocks of columns, since summed taps let each stage add its own blocks' product.

Every other tensor serves as stored: bf16, but for the router's correction bias in fp32 and the FP8 projections'
values (`float8_e4m3fn`) and their fp32 block scales. Which stage reads what: each layer's own tensors; the embedding
on the first stage and on the last, where DFlash embeds each block's anchor token; the final norm, the output head and
DFlash's layers, norms and mask embedding on the last; and `fc` on every stage holding a tapped layer.

The tiny configuration's weights are seeded (`SeededWeights`), each tensor in its served form: a projection is drawn in
fp32 by its name, its 128 x 128 blocks scaled by 2^-1, 2^0 or 2^1 so a scale on the wrong block shows, and quantised as
the checkpoint stores it, FP8 with one fp32 scale per block (the largest magnitude over 448, as MiMo's scales are, none
a power of two) or MXFP4 with one E8M0 scale per 32 values; the fused QKV is drawn in its stored chunks and padded
before it is quantised, so its added rows are zero. A bank stacks a copy of its experts' tensors. Precedent: the
DeepSeek V4 plugin's `SeededWeights` and `expert_bank`.
"""

import hashlib
from dataclasses import dataclass
from typing import Final, Protocol

import torch
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.kernels import fused_experts
from pluralis.engine.kernels.fused_experts import FusedBank
from pluralis.engine.kernels.mimo_layer import ExpertBank
from pluralis.engine.plugins.mimo_v2.config import FP4_BLOCK, FP8_BLOCK, GLOBAL, ROUTED, MiMoConfig
from pluralis.engine.plugins.stored_forms import padded_chunks

BF16: Final = torch.bfloat16
F32: Final = torch.float32
E4M3: Final = torch.float8_e4m3fn
E2M1_X2: Final = torch.float4_e2m1fn_x2
E8M0: Final = torch.float8_e8m0fnu
U8: Final = torch.uint8
LAYERS: Final = "model.layers."
EMBEDDING: Final = "model.embed_tokens.weight"
FINAL_NORM: Final = "model.norm.weight"
OUTPUT_HEAD: Final = "lm_head.weight"
DRAFTER: Final = "dflash."
FC: Final = "dflash.fc.weight"
HIDDEN_NORM: Final = "dflash.hidden_norm.weight"
DRAFTER_NORM: Final = "dflash.norm.weight"
MASK_EMBEDDING: Final = "dflash.mask_embedding"
FP8_SCALES: Final = "_scale_inv"
FP4_SCALES: Final = "_scale"
CPU: Final = torch.device("cpu")
# why: a routed expert's projections in a bank's two tensors, gate rows then up rows in `w13`, since both multiply the
# same input, and the down rows in `w2`
GATE_AND_UP: Final = ("gate_proj", "up_proj")
DOWN: Final = ("down_proj",)
# why: 1 / sqrt(256), the tiny's width, so a product of a normalised row keeps the row's scale through every layer
WEIGHT_STD: Final = 0.0625
# why: a sink logit near the window's own logits, so a dropped or doubled sink moves a window layer's rows clearly
SINK_MEAN, SINK_STD = 1.0, 1.0
# why: a correction bias a quarter of the router scores' spread, so it changes which experts a token takes
BIAS_STD: Final = 0.25
# why: the factors each 128 x 128 block of a seeded FP8 projection is scaled by, so its scales differ block to block
BLOCK_EXPONENTS: Final = range(-1, 2)


@dataclass(frozen=True, slots=True, kw_only=True)
class WeightSpec:
    """One tensor as the checkpoint stores it and as a stage serves it."""

    stored_shape: tuple[int, ...]
    stored_dtype: torch.dtype
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def served_bytes(self) -> int:
        """The bytes the tensor takes on the stage's device; a packed `float4_e2m1fn_x2` element is one byte."""
        count = 1
        for size in self.shape:
            count *= size
        return count * self.dtype.itemsize


def _plain(*shape: int, dtype: torch.dtype = BF16) -> WeightSpec:
    return WeightSpec(stored_shape=shape, stored_dtype=dtype, shape=shape, dtype=dtype)


def _fp8(rows: int, cols: int, *, stored_rows: int | None = None) -> dict[str, WeightSpec]:
    """An FP8 projection [rows, cols] and its fp32 scales, one per 128 x 128 block; `stored_rows` when the checkpoint
    stores fewer rows than the served, padded projection."""
    values = WeightSpec(stored_shape=(stored_rows or rows, cols), stored_dtype=E4M3, shape=(rows, cols), dtype=E4M3)
    return {"weight": values, "weight_scale_inv": _plain(rows // FP8_BLOCK, cols // FP8_BLOCK, dtype=F32)}


def _fp4(rows: int, cols: int) -> dict[str, WeightSpec]:
    """A routed expert's MXFP4 projection [rows, cols]: two codes a byte and one scale per 32 values of a row."""
    packed, scales = (rows, cols // 2), (rows, cols // FP4_BLOCK)
    return {
        "weight": WeightSpec(stored_shape=packed, stored_dtype=U8, shape=packed, dtype=E2M1_X2),
        "weight_scale": WeightSpec(stored_shape=scales, stored_dtype=U8, shape=scales, dtype=E8M0),
    }


def layer_specs(config: MiMoConfig, layer: int) -> dict[str, WeightSpec]:
    """The tensors of target layer `layer`, by name."""
    prefix, hidden = f"{LAYERS}{layer}.", config.hidden_size
    chunks = config.num_key_value_heads
    qkv = _fp8(chunks * config.padded_chunk_rows(), hidden, stored_rows=chunks * config.qkv_chunk_rows())
    specs = {f"{prefix}self_attn.qkv_proj.{part}": spec for part, spec in qkv.items()}
    specs[f"{prefix}self_attn.o_proj.weight"] = _plain(hidden, config.num_attention_heads * config.v_head_dim)
    specs[f"{prefix}input_layernorm.weight"] = _plain(hidden)
    specs[f"{prefix}post_attention_layernorm.weight"] = _plain(hidden)
    if config.layer_types[layer] != GLOBAL:
        specs[f"{prefix}self_attn.attention_sink_bias"] = _plain(config.num_attention_heads)
    if config.mlp_types[layer] != ROUTED:
        inter = config.intermediate_size
        for name, (rows, cols) in (
            ("gate_proj", (inter, hidden)),
            ("up_proj", (inter, hidden)),
            ("down_proj", (hidden, inter)),
        ):
            specs |= {f"{prefix}mlp.{name}.{part}": spec for part, spec in _fp8(rows, cols).items()}
        return specs
    experts, inter = config.n_routed_experts, config.moe_intermediate_size
    specs[f"{prefix}mlp.gate.weight"] = _plain(experts, hidden)
    specs[f"{prefix}mlp.gate.e_score_correction_bias"] = _plain(experts, dtype=F32)
    shapes = (("gate_proj", (inter, hidden)), ("up_proj", (inter, hidden)), ("down_proj", (hidden, inter)))
    for expert in range(experts):
        for name, (rows, cols) in shapes:
            specs |= {f"{prefix}mlp.experts.{expert}.{name}.{part}": spec for part, spec in _fp4(rows, cols).items()}
    return specs


def drafter_specs(config: MiMoConfig) -> dict[str, WeightSpec]:
    """DFlash's tensors the last stage holds, by name: its layers, its norms and the mask embedding; `fc` is each
    tapping stage's (`fc_spec`)."""
    drafter, hidden = config.drafter, config.hidden_size
    queries, keys = drafter.num_attention_heads * drafter.head_dim, drafter.num_key_value_heads * drafter.head_dim
    specs = {HIDDEN_NORM: _plain(hidden), DRAFTER_NORM: _plain(hidden), MASK_EMBEDDING: _plain(hidden)}
    for layer in range(drafter.num_hidden_layers):
        prefix = f"{DRAFTER}layers.{layer}."
        specs |= {
            f"{prefix}input_layernorm.weight": _plain(hidden),
            f"{prefix}post_attention_layernorm.weight": _plain(hidden),
            f"{prefix}self_attn.q_proj.weight": _plain(queries, hidden),
            f"{prefix}self_attn.k_proj.weight": _plain(keys, hidden),
            f"{prefix}self_attn.v_proj.weight": _plain(keys, hidden),
            f"{prefix}self_attn.o_proj.weight": _plain(hidden, queries),
            f"{prefix}self_attn.q_norm.weight": _plain(drafter.head_dim),
            f"{prefix}self_attn.k_norm.weight": _plain(drafter.head_dim),
            f"{prefix}self_attn.attention_sink_bias": _plain(drafter.num_attention_heads),
            f"{prefix}mlp.gate_proj.weight": _plain(drafter.intermediate_size, hidden),
            f"{prefix}mlp.up_proj.weight": _plain(drafter.intermediate_size, hidden),
            f"{prefix}mlp.down_proj.weight": _plain(hidden, drafter.intermediate_size),
        }
    return specs


def fc_spec(config: MiMoConfig, held: int) -> WeightSpec:
    """`fc` as a stage holding `held` tapped layers serves it: those layers' [hidden, hidden] blocks of the stored
    [hidden, taps x hidden]."""
    hidden, taps = config.hidden_size, len(config.drafter.taps)
    stored = (hidden, taps * hidden)
    return WeightSpec(stored_shape=stored, stored_dtype=BF16, shape=(hidden, held * hidden), dtype=BF16)


def stage_specs(config: MiMoConfig, layers: range) -> dict[str, WeightSpec]:
    """Every tensor the stage holding `layers` reads, by name: its layers', the embedding on the first and the last
    stage, the final norm, the output head and the drafter's on the last, and `fc` where a tapped layer is held."""
    specs = {name: spec for layer in layers for name, spec in layer_specs(config, layer).items()}
    hidden, vocab = config.hidden_size, config.vocab_size
    last = layers.stop == config.num_hidden_layers
    if layers.start == 0 or last:
        specs[EMBEDDING] = _plain(vocab, hidden)
    if last:
        specs |= {FINAL_NORM: _plain(hidden), OUTPUT_HEAD: _plain(vocab, hidden)} | drafter_specs(config)
    held = len(held_taps(config, layers))
    if held:
        specs[FC] = fc_spec(config, held)
    return specs


def held_taps(config: MiMoConfig, layers: range) -> tuple[int, ...]:
    """The tapped layers among `layers`, in the order `fc` joins the taps, which is the order of the stage's blocks."""
    return tuple(tap for tap in config.drafter.taps if tap in layers)


def fc_blocks(config: MiMoConfig, layers: range, fc: Tensor) -> Tensor:
    """The stage holding `layers`' blocks of the stored `fc` [hidden, taps x hidden]: each held tap's [hidden, hidden]
    block of columns, in tap order, joined as [hidden, held x hidden]."""
    hidden = config.hidden_size
    held = (index for index, tap in enumerate(config.drafter.taps) if tap in layers)
    return torch.cat([fc[:, index * hidden : (index + 1) * hidden] for index in held], dim=1)


def fp8_shapes(config: MiMoConfig) -> frozenset[tuple[int, int]]:
    """Every FP8 projection's served shape (outputs, inputs) in the configuration's model: the fused QKV's, padded,
    and the dense block's."""
    specs = stage_specs(config, range(config.num_hidden_layers)).values()
    return frozenset((spec.shape[0], spec.shape[1]) for spec in specs if spec.dtype == E4M3)


class WeightSource(Protocol):
    """Where the layer code takes a stage's tensors from, each by the checkpoint's name, in its served form (`spec`),
    and each mixture of experts' routed experts as one bank. Two sources have this shape, the seeded weights below and
    a checkpoint's weights."""

    def names(self) -> tuple[str, ...]:
        """Every tensor name this source holds."""
        ...

    def tensor(self, name: str) -> Tensor:
        """The tensor called `name` on the source's device; a name the source does not hold is refused."""
        ...

    def bank(self, prefix: str) -> ExpertBank:
        """The routed experts of the mixture of experts whose tensors start with `prefix` (`model.layers.1.mlp.`) as
        one row-major bank on the source's device; a prefix with no routed experts is refused."""
        ...

    def fused_bank(self, prefix: str) -> FusedBank:
        """The same experts as one bank rewritten in place into the fused kernel's layout
        (`fused_experts.megamoe_layout`), after which the source refuses their row-major form wherever it holds it;
        a prefix with no routed experts is refused."""
        ...


class UnknownWeightError(KeyError):
    """A tensor name the source does not hold."""

    def __init__(self, name: str) -> None:
        super().__init__(f"no MiMo-V2 tensor is called {name!r}")


def fp8_projection(projection: Tensor) -> tuple[Tensor, Tensor]:
    """A projection [out, in] as MiMo's checkpoint stores an FP8 one: its E4M3 values [out, in] and one fp32 scale
    per 128 x 128 block, [out / 128, in / 128], the block's largest magnitude over 448. Each block is quantised as one
    row of its 16,384 values (`kernels.fp8_quant`)."""
    rows, cols = projection.shape
    tiles = projection.unflatten(0, (-1, FP8_BLOCK)).unflatten(-1, (-1, FP8_BLOCK)).transpose(1, 2).flatten(2)
    values, scales = kernels.fp8_quant(tiles, FP8_BLOCK * FP8_BLOCK, round_scale=False, scale_dtype=F32)
    values = values.unflatten(-1, (FP8_BLOCK, FP8_BLOCK)).transpose(1, 2).reshape(rows, cols)
    return values, scales.squeeze(-1)


def _seed(weight_seed: int, name: str) -> int:
    """A 64-bit generator seed from the weight seed and the tensor's name."""
    digest = hashlib.sha256(f"{weight_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


class SeededWeights:
    """The tensors of the stage of one configuration's model holding `layers`, every layer unless named, in their
    served forms, each generated on the CPU when asked for, the same at every call, and returned on `device`. `fc` is
    drawn whole, as the checkpoint stores it, and served as the stage's blocks of it (`fc_blocks`), as a stage loaded
    from its checkpoint serves it."""

    def __init__(self, config: MiMoConfig, *, device: torch.device = CPU, layers: range | None = None) -> None:
        self._config = config
        self._layers = range(config.num_hidden_layers) if layers is None else layers
        self._specs = stage_specs(config, self._layers)
        self._device = device

    def names(self) -> tuple[str, ...]:
        """Every tensor name of the stage."""
        return tuple(self._specs)

    def tensor(self, name: str) -> Tensor:
        """The tensor called `name` on this source's device, a pure function of the weight seed and the name (for a
        projection's values and scales, the values' name); an unknown name is refused."""
        spec = self._specs.get(name)
        if spec is None:
            raise UnknownWeightError(name)
        if spec.dtype in {E2M1_X2, E8M0}:
            values_name = name.removesuffix(FP4_SCALES)
            rows, packed = self._specs[values_name].shape
            drawn = self._drawn(values_name, (rows, 2 * packed))
            values, scales = kernels.fp4_quant(drawn.to(BF16), FP4_BLOCK)
            served = values if spec.dtype == E2M1_X2 else scales
            return served.view(U8).to(self._device).view(served.dtype)
        if spec.dtype == E4M3 or name.endswith(FP8_SCALES):
            values_name = name.removesuffix(FP8_SCALES)
            values, scales = fp8_projection(self._blocked(values_name, self._specs[values_name]))
            return (values if spec.dtype == E4M3 else scales).to(self._device)
        drawn = self._drawn(name, spec.stored_shape).to(spec.dtype)
        if name == FC:
            drawn = fc_blocks(self._config, self._layers, drawn)
        return drawn.to(self._device)

    def bank(self, prefix: str) -> ExpertBank:
        """The routed experts at `prefix` stacked into a bank from their tensors, through bytes, since packed fp4 and
        E8M0 have few kernels of their own: a new copy at every call."""
        experts = range(self._config.n_routed_experts)

        def stacked(kinds: tuple[str, ...], part: str) -> Tensor:
            parts = [[self.tensor(f"{prefix}experts.{expert}.{kind}.{part}") for kind in kinds] for expert in experts]
            rows = [torch.cat([served.view(U8) for served in expert]) for expert in parts]
            return torch.stack(rows).view(parts[0][0].dtype)

        return ExpertBank(
            w13=stacked(GATE_AND_UP, "weight"),
            w13_scale=stacked(GATE_AND_UP, f"weight{FP4_SCALES}"),
            w2=stacked(DOWN, "weight"),
            w2_scale=stacked(DOWN, f"weight{FP4_SCALES}"),
        )

    def fused_bank(self, prefix: str) -> FusedBank:
        """A new stacked copy of the routed experts at `prefix` (`bank`), which nothing else reads, rewritten in place
        into the fused kernel's layout."""
        bank = self.bank(prefix)
        return fused_experts.megamoe_layout(bank.w13, bank.w13_scale, bank.w2, bank.w2_scale)

    def _drawn(self, name: str, shape: tuple[int, ...]) -> Tensor:
        """`name`'s values in fp32 in `shape`: a norm's around 1, a sink's around SINK_MEAN, the others around 0;
        a packed MXFP4 projection's are drawn unpacked, two values a byte."""
        generator = torch.Generator().manual_seed(_seed(self._config.weight_seed, name))
        mean, std = 0.0, WEIGHT_STD
        if name.endswith("norm.weight"):
            mean = 1.0
        elif name.endswith("attention_sink_bias"):
            mean, std = SINK_MEAN, SINK_STD
        elif name.endswith("e_score_correction_bias"):
            std = BIAS_STD
        return torch.empty(shape, dtype=F32, device=CPU).normal_(mean, std, generator=generator)

    def _blocked(self, name: str, spec: WeightSpec) -> Tensor:
        """An FP8 projection's values in fp32 in its served shape before quantisation: the fused QKV's chunks padded
        with zero rows, and each 128 x 128 block scaled by a power of two drawn per block."""
        drawn = self._drawn(name, spec.stored_shape)
        if spec.stored_shape != spec.shape:
            config = self._config
            chunks, rows, padded = config.num_key_value_heads, config.qkv_chunk_rows(), config.padded_chunk_rows()
            drawn = padded_chunks(name, drawn, F32, chunks, rows, padded)
        generator = torch.Generator().manual_seed(_seed(self._config.weight_seed, f"{name}{FP8_SCALES}"))
        blocks = (spec.shape[0] // FP8_BLOCK, 1, spec.shape[1] // FP8_BLOCK, 1)
        exponents = torch.randint(BLOCK_EXPONENTS.start, BLOCK_EXPONENTS.stop, blocks, generator=generator)
        tiles = drawn.unflatten(0, (-1, FP8_BLOCK)).unflatten(-1, (-1, FP8_BLOCK))
        return (tiles * torch.exp2(exponents.to(F32))).flatten(2, 3).flatten(0, 1)
