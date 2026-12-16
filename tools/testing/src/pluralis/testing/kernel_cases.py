"""KERNEL-1's cases, each operator of `pluralis.engine.kernels` that runs one of DeepSeek's tilelang kernels or
fast_hadamard_transform's rotation on a CUDA device, with its operands at V4 Flash's shapes and the rows it runs at,
a frame's hyper-connection mixes on vLLM's and SGLang's kernels at V4 Flash's, V4 Pro's and the tiny models', the
attention's norms, rotations and ring write on vLLM's kernels at V4 Flash's and V4 Pro's, the compressors'
projections, one cuBLAS bf16 product where it serves, at V4 Flash's and V4 Pro's joined shapes, the sparse attention
as a V4 stage on the RTX PRO 6000 runs it over an fp8 attention state (`fp8_ds_mla.attend` over the pages
`fp8_state.packed` writes from the cache's rows, which the CPU reference reads as the bf16 values they hold) at V4
Flash's heads and at V4 Flash's and V4 Pro's on the entry-order lanes the indexer gives where its read fits in its
picks, DeepSeek's sparse attention kernel at the tiny model's heads, where it fits a block's shared memory, the
fp8 `wo_a`'s quantiser and einsum at V4 Flash's, V4 Pro's and the tiny quantised V4's shapes, and the dense fp8 GEMM
as a stage runs it under `config.DEEP_GEMM_FP8_GEMM`, DeepGEMM's where it serves, at each V4 Flash and V4 Pro
projection shape DeepGEMM serves, and MiMo-V2's dense block-FP8 GEMM, DeepSeek's over fp32 scales, at each of
MiMo-V2.6-Pro-RL's FP8 projection shapes.

KERNEL-1 (`node/engine/tests/gpu/test_kernels.py`) holds each case to its CPU reference and times it, or to its `rule`
where a case has one: the quantisers to the quantiser's rule against the fp64 values they encode
(`pluralis.testing.quantiser_rule`), and the Hadamard rotation to MARGIN-1 against its fp64 product with the CPU
reference's own error. ORACLE-4 draws the sparse attention's operands here and holds it to its fp64 formula
(`formulas64.sparse_attention64`), and the gpu lane's profile (`pluralis.testing.profiling`) runs the same cases under
Nsight Compute and Nsight Systems, so the shapes have one source. The case names are DeepSeek's kernels, so the records
compare with the step 4.1 calibration's. Operands are drawn on the CPU from the generator a caller seeds; a case's call
runs on whichever device its tensors are on.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.kernels import deep_gemm_fp8, fp8_wo_a, mimo_layer
from pluralis.engine.kernels.mimo_layer import ActivationScales
from pluralis.engine.kernels.reference import HyperMix, unpack_e8m0
from pluralis.engine.plugins.deepseek_v4.attention import rope_table
from pluralis.engine.plugins.deepseek_v4.compressor import projections
from pluralis.engine.plugins.deepseek_v4.config import (
    FLASH_0731,
    OVERLAP_RATIO,
    PRO_0813,
    TINY,
    TINY_QUANTISED,
    V4Config,
)
from pluralis.engine.plugins.deepseek_v4.state import compressed_lanes, frame_rows, window_lanes, window_slots
from pluralis.engine.plugins.deepseek_v4.weights import GEMM_PAIRS, compressor_shapes, fp8_gemms
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL
from pluralis.engine.plugins.mimo_v2.weights import fp8_shapes
from pluralis.testing import fp8_state
from pluralis.testing.formulas64 import hadamard64
from pluralis.testing.quantiser_rule import (
    E2M1,
    E4M3,
    FP4_AMAX_FLOOR,
    FP8_AMAX_FLOOR,
    WO_A_AMAX_FLOOR,
    CodeFormat,
    dequantised,
    e2m1_values,
    e8m0_scales,
    outside_quantiser_rule,
)
from pluralis.testing.reference import outside_margins

# why: V4 Flash's shapes (its inference/config.json): the model width, the query latent, an expert's width, the heads,
# the attention's head width and its non-rotary part, the indexer's head width, a query's lanes (the window's 128 and
# the indexer's top 512) over a cache of the window and 1,024 compressed entries, and the four hyper-connection streams
DIM = 4096
Q_LORA_RANK = 1024
MOE_INTER_DIM = 2048
HEADS = 64
HEAD_DIM = 512
NOPE_DIM = 448
INDEX_HEAD_DIM = 128
LANES = 128 + 512
KV_ROWS = 128 + 1024
HC_MULT = 4
SINKHORN_ITERATIONS = 20
HC_EPS = 1e-6
FP8_BLOCK = 128
KV_QUANT_BLOCK = 64
FP4_BLOCK = 32
FP8_MAX = 448.0
# why: V4's scales are powers of two stored as e8m0 (scale_fmt "ue8m0"); weight scales here span 2^-9 to 2^-4
E8M0 = torch.float8_e8m0fnu
WEIGHT_EXPONENTS = (-9, -3)
# why: one decode position, a verify frame of K + 1 at V4's K = 5, and a 128-position prefill chunk
ROWS = (1, 6, 128)
# why: a frame's hyper-connection kernels switch tile and split at 8 rows, path at 32 and the GEMM's tile at 128: one
# decode position, K + 1 at K = 3 and 5, the fused kernel's widest frame, the widest frame a stage takes (K = 32,
# `contracts.limits.MAX_DRAFT_LENGTH`) on vLLM's post and small tile, and vLLM's large tile
HYPER_ROWS = (1, 4, 6, 32, 33, 128)
# why: the tiny models' width, 256, takes fewer of the fused kernel's splits than SGLang's caller gives: a decode
# position and the fused kernel's widest frame, one on each side of its switch at 8 rows
TINY_HYPER_ROWS = (1, 32)
# why: the fp8 wo_a's frame widths: one decode position, K + 1 at K = 3 and 5, DSpark's block of 5, the widest verify
# frame and one past it, where DeepGEMM leaves its swapped tile, and prefill chunks of 128 and 512
WO_A_ROWS = (1, 4, 5, 6, 32, 33, 128, 512)
# why: the largest |o| of the quantiser's edge blocks, 7 x 2^-3 = 0.875: amax / 448 is then exactly 2^-9, so the scale
# sits on a power of two, and one bf16 ulp (2^-8 here) under and over it takes the scale below and above; a block of
# zeros, and one under the 1e-10 amax floor, which V4's other quantisers set at 1e-4
WO_A_EDGE_TOP = 0.875
WO_A_EDGE_ULP = 2.0**-8
WO_A_UNDER_FLOOR = 1e-12
# why: the dense fp8 GEMM's frame widths: one decode position, K + 1 at K = 3 and 5, DSpark's block of 5, the widest
# verify frame and one past it, where DeepGEMM leaves its swapped tile and its first kernel, and prefill chunks of 128
# and 512, the widest row count it serves
FP8_GEMM_ROWS = WO_A_ROWS
# why: a frame's widths, 1 (decode), 4 and 6 (K + 1 at K = 3 and 5) and 32 (a prompt chunk), the widest frame a stage
# takes on vLLM's norms and insert, and rows the compressors' bf16 product serves at every joined shape of V4 Flash
# and V4 Pro; MiMo-V2's dense GEMM runs at the same rows, each frame in one of the kernel's 32-row tiles
FRAME_ROWS = (1, 4, 6, 32)
# why: the served kernels that a stage runs over a frame's rows and KERNEL-1 held at ROWS alone, the indexer query's
# rotation and fp4 simulation and the Sinkhorn split, at a frame's widths and ROWS' prefill chunk of 128
FRAME_AND_CHUNK_ROWS = (*FRAME_ROWS, 128)
# why: V4's draft length, whose K + 1 spare slots size the window ring
DRAFT_LENGTH = 5
# why: a frame of a long session, past the window ring's first lap, so a row's slot isn't its position
FIRST_POSITION = 4000
type Draw = Callable[..., Tensor]
# why: a case's own judgement of the GPU's outputs, beside its operands and the CPU reference's outputs on them; None
# when they keep it, otherwise why not, in one line
type Rule = Callable[[Sequence[Tensor], Sequence[Tensor], Sequence[Tensor]], str | None]


def fp8_activations(draw: Draw, rows: int) -> tuple[Tensor, Tensor]:
    """A bf16 activation [rows, DIM] quantised on the CPU as a GEMM's input, into fp8 values and e8m0 scales, one per
    128 values."""
    return kernels.fp8_quant(draw(rows, DIM).bfloat16(), FP8_BLOCK, round_scale=True, scale_dtype=E8M0)


def fp8_weight(draw: Draw) -> tuple[Tensor, Tensor]:
    """A [Q_LORA_RANK, DIM] weight quantised to fp8 e4m3 with one power-of-two scale per 128 x 128 block, as DeepSeek's
    checkpoints store their fp8 weights. The values are in fp8, and the scales [Q_LORA_RANK / 128, DIM / 128] are in
    e8m0."""
    blocks = torch.mul(draw(Q_LORA_RANK, DIM), 0.02).reshape(-1, FP8_BLOCK, DIM // FP8_BLOCK, FP8_BLOCK)
    amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(torch.div(amax, FP8_MAX))))
    values = torch.div(blocks, scale).clamp(-FP8_MAX, FP8_MAX).flatten(2, 3).flatten(0, 1).to(torch.float8_e4m3fn)
    return values, scale.squeeze(3).squeeze(1).to(E8M0)


def fp4_weight(generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """An expert's [MOE_INTER_DIM, DIM] weight as packed fp4 e2m1 codes, two a byte and every code drawn, kept as uint8
    because torch fills a new fp4 tensor's memory under deterministic algorithms and has no fill for fp4; with one
    e8m0 scale per 32 values."""
    codes = torch.randint(0, 256, (MOE_INTER_DIM, DIM // 2), generator=generator, dtype=torch.uint8)
    exponents = torch.randint(*WEIGHT_EXPONENTS, (MOE_INTER_DIM, DIM // FP4_BLOCK), generator=generator)
    return codes, torch.exp2(exponents.float()).to(E8M0)


def sparse_operands(
    draw: Draw, generator: torch.Generator, rows: int, heads: int = HEADS, head_dim: int = HEAD_DIM
) -> tuple[Tensor, ...]:
    """A query [1, rows, heads, head_dim] and a cache [1, KV_ROWS, head_dim] in bf16, a sink per head in fp32, and
    each query's LANES distinct cache rows, its last `rows` lanes -1 as a window not yet full leaves them; V4 Flash's
    heads by default."""
    lanes = torch.stack([torch.randperm(KV_ROWS, generator=generator)[:LANES] for _ in range(rows)])
    lanes[:, -rows:] = -1
    query, cache = draw(1, rows, heads, head_dim).bfloat16(), draw(1, KV_ROWS, head_dim).bfloat16()
    return query, cache, draw(heads), lanes.int().unsqueeze(0)


def entry_lane_operands(config: V4Config) -> Callable[[Draw, torch.Generator, int], tuple[Tensor, ...]]:
    """The sparse attention's operands at `config`'s heads where the indexer's read fits in its picks
    (`compressor.Indexer.select`): each query's lanes are the window's (`state.window_lanes`), then its visible entries
    in entry order with -1 after them (`state.compressed_lanes`), for a frame ending at the first position that sees
    `index_topk` entries, over a cache of the window ring at K = DRAFT_LENGTH and those entries."""
    slots, topk = window_slots(config, frame_rows(DRAFT_LENGTH, 1)), config.index_topk

    def operands(draw: Draw, _: torch.Generator, rows: int) -> tuple[Tensor, ...]:
        positions = torch.arange(OVERLAP_RATIO * topk - rows, OVERLAP_RATIO * topk)
        window = window_lanes(positions, config.window_size, slots)
        lanes = torch.cat([window, compressed_lanes(positions, OVERLAP_RATIO, topk, slots)], dim=-1)
        query = draw(1, rows, config.n_heads, config.head_dim).bfloat16()
        cache = draw(1, slots + topk, config.head_dim).bfloat16()
        return query, cache, draw(config.n_heads), lanes

    return operands


def in_place(operator: Callable[[Tensor], None]) -> Callable[[Sequence[Tensor]], tuple[Tensor, ...]]:
    """An in-place operator's call changes its one tensor, which is the output."""

    def call(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
        operator(tensors[0])
        return (tensors[0],)

    return call


def gemm(operator: Callable[..., Tensor]) -> Callable[[Sequence[Tensor]], tuple[Tensor, ...]]:
    """A GEMM's call; packed fp4 codes are viewed as `float4_e2m1fn_x2` here, which copies nothing."""

    def call(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
        activation, scales, weight, weight_scales = tensors
        if weight.dtype == torch.uint8:
            weight = weight.view(torch.float4_e2m1fn_x2)
        return (operator(activation, scales, weight, weight_scales),)

    return call


def sparse_attention(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """The sparse attention's call on a query, a cache, the sinks and the lanes, at the query's softmax scale."""
    query, cache, sink, lanes = tensors
    return (kernels.sparse_attention(query, cache, sink, lanes, query.size(-1) ** -0.5),)


def sinkhorn_split(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """The Sinkhorn split's call on the mixes, the scales and the bases, at V4 Flash's streams and rounds."""
    mixes, scale, base = tensors
    return kernels.hc_split_sinkhorn(mixes, scale, base, HC_MULT, SINKHORN_ITERATIONS, HC_EPS)


def compressor_operands(config: V4Config) -> Callable[[Draw, torch.Generator, int], tuple[Tensor, ...]]:
    """A frame's rows [1, rows, dim] and each joined compressor weight of `config` [2 * width, dim]
    (`weights.compressor_shapes`), in bf16, the weights at the scale of a unit-variance output."""
    shapes = sorted(compressor_shapes(config))

    def operands(draw: Draw, _: torch.Generator, rows: int) -> tuple[Tensor, ...]:
        weights = tuple((draw(joined, dim) * dim**-0.5).bfloat16() for joined, dim in shapes)
        return draw(1, rows, config.dim).bfloat16(), *weights

    return operands


def hyper_operands(config: V4Config) -> Callable[[Draw, torch.Generator, int], tuple[Tensor, ...]]:
    """A frame's hyper-connection operands at `config`'s width: the streams, a sub-layer's output and the residual
    streams in bf16; the post weights in (0, 2) and the combination's rows summing to 1, as the Sinkhorn split gives
    them, a mixer `fn`, its `scale` and `base`, and a norm weight, all in fp32."""
    hc, dim = config.hc_mult, config.dim
    mix = (2 + hc) * hc

    def operands(draw: Draw, _: torch.Generator, rows: int) -> tuple[Tensor, ...]:
        streams, x, residual = draw(1, rows, hc, dim).bfloat16(), draw(1, rows, dim).bfloat16(), draw(1, rows, hc, dim)
        post, comb = 2 * torch.sigmoid(draw(1, rows, hc)), draw(1, rows, hc, hc).softmax(dim=-1)
        return streams, x, residual.bfloat16(), post, comb, draw(mix, hc * dim) * 0.01, draw(3), draw(mix), draw(dim)

    return operands


def compressor_projections(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """V4's compressor projections (`compressor.projections`) of the rows by each joined weight: the keys and the
    scores of each, the bf16 product on a CUDA device where it serves and ours, DeepSeek's two fp32 products, on the
    CPU."""
    x, *weights = tensors
    return tuple(projected for weight in weights for projected in projections(x, weight))


def hyper_connections(config: V4Config) -> Callable[[Sequence[Tensor]], tuple[Tensor, ...]]:
    """The three frame operators on `hyper_operands`' tensors at `config`'s rounds and epsilons: the mix into a
    sub-layer from the streams, the post of the sub-layer's output fused with the next mix, and the post alone; the
    normalised input, the post weights and the combination of each mix, and the streams each post writes."""

    def call(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
        streams, x, residual, post, comb, fn, scale, base, norm = tensors
        mix = HyperMix(
            fn=fn,
            scale=scale,
            base=base,
            norm=norm,
            iterations=config.hc_sinkhorn_iters,
            norm_eps=config.norm_eps,
            hc_eps=config.hc_eps,
        )
        mixed, closed = torch.empty_like(residual), torch.empty_like(residual)
        into = kernels.hc_pre_rows(streams, mix)
        fused = kernels.hc_post_pre_rows(x, residual, post, comb, mixed, mix)
        kernels.hc_post_rows(x, residual, post, comb, closed)
        return (*into, mixed, *fused, closed)

    return call


def wo_a_width(config: V4Config) -> int:
    """The width of one group of the attention's output o, the input of `wo_a`."""
    return config.n_heads * config.head_dim // config.o_groups


def wo_a_activations(config: V4Config) -> Callable[[Draw, torch.Generator, int], tuple[Tensor, ...]]:
    """The attention's output o [rows, groups, width] in bf16 at `config`'s shape, with up to five blocks of 128 values
    of each row the quantiser's edges, each row starting one edge and one block further on: zeros, values under the
    amax floor, and a largest |o| at 7 x 2^-3, one bf16 ulp under it and one over it, times 2^-(row % 4). The tiny
    quantised V4's row holds four blocks, so its rows take turns leaving one edge out."""
    groups, width = config.o_groups, wo_a_width(config)
    tops = (WO_A_EDGE_TOP, WO_A_EDGE_TOP - WO_A_EDGE_ULP, WO_A_EDGE_TOP + WO_A_EDGE_ULP)

    def operands(draw: Draw, _: torch.Generator, rows: int) -> tuple[Tensor, ...]:
        o = draw(rows, groups, width).bfloat16()
        blocks = o.view(rows, -1, FP8_BLOCK)
        for row in range(rows):
            power = 2.0 ** -(row % 4)
            edges = [torch.zeros(FP8_BLOCK), torch.full((FP8_BLOCK,), WO_A_UNDER_FLOOR)]
            edges += [torch.cat([torch.tensor([top]), draw(FP8_BLOCK - 1).clamp(-top, top) / 2]) for top in tops]
            for step in range(min(len(edges), blocks.size(1))):
                edge = edges[(row + step) % len(edges)]
                blocks[row, (row + step) % blocks.size(1)] = (edge * power).bfloat16()
        return (o,)

    return operands


def norm_rope_insert_operands(config: V4Config) -> Callable[[Draw, torch.Generator, int], tuple[Tensor, ...]]:
    """A frame's operands of the attention's norms, rotations and ring write at `config`'s shapes: the query latent
    and the key-value latent in bf16 and their fp32 norm weights, the query [rows, heads, head_dim] in bf16 as the
    up-projection gives it, the window ring [1, slots, head_dim] in bf16 at K = DRAFT_LENGTH, the rows' positions from
    FIRST_POSITION, and the compressing layers' rotary table as vLLM's insert reads it, the cosines then the sines in
    fp32 (`attention.insert_table`)."""
    slots = window_slots(config, frame_rows(DRAFT_LENGTH, 1))

    def operands(draw: Draw, _: torch.Generator, rows: int) -> tuple[Tensor, ...]:
        rope = rope_table(config, compressed=True, device=torch.device("cpu"))
        return (
            draw(rows, config.q_lora_rank).bfloat16(),
            draw(rows, config.head_dim).bfloat16(),
            draw(config.q_lora_rank),
            draw(config.head_dim),
            draw(rows, config.n_heads, config.head_dim).bfloat16(),
            draw(1, slots, config.head_dim).bfloat16(),
            torch.arange(FIRST_POSITION, FIRST_POSITION + rows),
            torch.cat([rope.real, rope.imag], dim=-1),
        )

    return operands


def wo_a_quantised(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """The fp8 `wo_a`'s quantiser on o: its values as fp32 with -0 taken as +0, which the einsum reads as one value,
    and its scales unpacked to e8m0 [rows, groups, width / 128], so the words' padding rows and bytes are left out."""
    o = tensors[0]
    values, scales = fp8_wo_a.quantise(o)
    return values.float() + 0.0, unpack_e8m0(scales, o.size(-1) // FP8_BLOCK)


def wo_a_operands(config: V4Config) -> Callable[[Draw, torch.Generator, int], tuple[Tensor, ...]]:
    """o as `wo_a_activations` draws it, and a `wo_a` weight at `config`'s shape as its checkpoint stores it: fp8
    e4m3 values [groups * rank, width] and one e8m0 scale per 128 x 128 block, each block's own power of two."""
    rows_out, width = config.o_groups * config.o_lora_rank, wo_a_width(config)
    activations = wo_a_activations(config)

    def operands(draw: Draw, generator: torch.Generator, rows: int) -> tuple[Tensor, ...]:
        weight = draw(rows_out, width).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        blocks = (-(-rows_out // FP8_BLOCK), width // FP8_BLOCK)
        exponents = torch.randint(*WEIGHT_EXPONENTS, blocks, generator=generator)
        return (*activations(draw, generator, rows), weight, torch.exp2(exponents.float()).to(E8M0))

    return operands


def wo_a_einsum(config: V4Config) -> Callable[[Sequence[Tensor]], tuple[Tensor, ...]]:
    """The fp8 `wo_a` as a stage runs it on `wo_a_operands`' tensors: o quantised, the weight's scales put into
    DeepGEMM's layout by the load's conversion, then the einsum, [rows, groups, rank] in bf16."""
    groups, rank = config.o_groups, config.o_lora_rank

    def call(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
        o, weight, scale = tensors
        values, scales = fp8_wo_a.quantise(o)
        layout = fp8_wo_a.weight_scales(scale, groups, rank)
        return (fp8_wo_a.einsum(values, scales, weight.view(groups, rank, -1), layout),)

    return call


def fp8_gemm_operands(n: int, k: int) -> Callable[[Draw, torch.Generator, int], tuple[Tensor, ...]]:
    """A projection's input [rows, k] quantised as its GEMM takes it, fp8 values and one e8m0 scale per 128, and an
    fp8 e4m3 weight [n, k] with one e8m0 scale per 128 x 128 block, each block's own power of two, as V4's checkpoints
    store it."""

    def operands(draw: Draw, generator: torch.Generator, rows: int) -> tuple[Tensor, ...]:
        values, scales = kernels.fp8_quant(draw(rows, k).bfloat16(), FP8_BLOCK, round_scale=True, scale_dtype=E8M0)
        weight = draw(n, k).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        exponents = torch.randint(*WEIGHT_EXPONENTS, (n // FP8_BLOCK, k // FP8_BLOCK), generator=generator)
        return values, scales, weight, torch.exp2(exponents.float()).to(E8M0)

    return operands


def deep_gemm_projections(config: V4Config) -> dict[tuple[int, int], tuple[str, ...]]:
    """Each dense fp8 projection shape [out, in] of `config` DeepGEMM serves (`deep_gemm_fp8.SERVED`), with the names
    of the first projection a stage runs at it, or of the pair it runs as one GEMM (`weights.GEMM_PAIRS`)."""
    gemms = fp8_gemms(config)
    projections: dict[tuple[int, int], tuple[str, ...]] = {}
    for shape in sorted(set(gemms.values()) & deep_gemm_fp8.SERVED.keys()):
        first = min(name for name, gemm in gemms.items() if gemm == shape)
        module, _, kind = first.removesuffix(".weight").rpartition(".")
        pair = next((pair for _, pair in GEMM_PAIRS if kind in pair), (kind,))
        projections[shape] = tuple(f"{module}.{name}" for name in pair)
    return projections


def deep_gemm_fp8_gemm(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """The dense fp8 GEMM as a stage runs it under `config.DEEP_GEMM_FP8_GEMM` on `fp8_gemm_operands`' tensors: the
    weight's scales put into DeepGEMM's layout as the load puts them, then the GEMM, DeepGEMM's where it serves the
    shape at the rows and DeepSeek's elsewhere, [rows, n] in bf16."""
    values, scales, weight, scale = tensors
    layout = deep_gemm_fp8.weight_scales(scale, weight.size(0))
    return (kernels.fp8_gemm(values, scales, weight, scale, deep_gemm_scale=layout),)


def mimo_fp8_gemm_operands(n: int, k: int) -> Callable[[Draw, torch.Generator, int], tuple[Tensor, ...]]:
    """A MiMo-V2 projection's input [rows, k] quantised as its GEMM takes it, fp8 values and one fp32 scale per 128
    (`mimo_layer.quantise`), and an fp8 e4m3 weight [n, k] with one fp32 scale per 128 x 128 block, the block's largest
    magnitude over 448, as MiMo's checkpoint stores it."""

    def operands(draw: Draw, _: torch.Generator, rows: int) -> tuple[Tensor, ...]:
        values, scales = mimo_layer.quantise(draw(rows, k).bfloat16(), ActivationScales.FP32)
        blocks = torch.mul(draw(n, k), 0.02).view(n // FP8_BLOCK, FP8_BLOCK, k // FP8_BLOCK, FP8_BLOCK)
        scale = torch.div(blocks.abs().amax(dim=(1, 3)), FP8_MAX)
        weight = torch.div(blocks, scale[:, None, :, None]).view(n, k).to(torch.float8_e4m3fn)
        return values, scales, weight, scale

    return operands


def mimo_fp8_gemm(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """MiMo-V2's dense block-FP8 GEMM (`mimo_layer.fp8_gemm`) on `mimo_fp8_gemm_operands`' tensors, [rows, n] in
    bf16."""
    return (mimo_layer.fp8_gemm(*tensors),)


def quantiser_rule(block: int, code: CodeFormat, amax_floor: float, *, stored: bool) -> Rule:
    """The quantiser's rule (`outside_quantiser_rule`) for a case whose one operand is the quantised input: its
    outputs are the values in place (not `stored`), or the values and their e8m0 scales, the values as fp8, as fp32
    or as packed e2m1 codes."""

    def rule(operands: Sequence[Tensor], outputs: Sequence[Tensor], _: Sequence[Tensor]) -> str | None:
        x = operands[0]
        if not stored:
            return outside_quantiser_rule(outputs[0], x, block=block, code=code, amax_floor=amax_floor)
        values, scales = outputs
        codes = e2m1_values(values) if values.dtype == torch.float4_e2m1fn_x2 else values
        found = e8m0_scales(scales)
        encoded = dequantised(codes, found, block)
        return outside_quantiser_rule(encoded, x, block=block, code=code, amax_floor=amax_floor, scales=found)

    return rule


# why: act_quant's rule on its stored codes and scales, the rule every quantiser of V4's projections keeps
ACT_QUANT_RULE = quantiser_rule(FP8_BLOCK, E4M3, FP8_AMAX_FLOOR, stored=True)


def hadamard_rule(operands: Sequence[Tensor], outputs: Sequence[Tensor], expected: Sequence[Tensor]) -> str | None:
    """MARGIN-1 against the fp64 rotation and KERNEL-1's gate against the CPU reference, each head's vector a row."""
    rows = [tensor.flatten(0, -2) for tensor in (outputs[0], expected[0], hadamard64(operands[0]))]
    return outside_margins(*rows)


def norm_rope_insert(config: V4Config) -> Callable[[Sequence[Tensor]], tuple[Tensor, ...]]:
    """The attention's two launches on `norm_rope_insert_operands`' tensors at `config`'s epsilon: both latents
    normalised, then the query scaled to unit RMS per head and rotated in place and the normalised key-value rotated
    into the ring at each row's slot; the two normalised latents, the query and the whole ring. The key-value's fp8
    simulation between the launches is `act_quant_kv`'s case, since one row rounded to a neighbouring fp8 code would
    move the comparison past the bar for a difference of one bf16 unit."""

    def call(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
        query, key_value, q_weight, kv_weight, q, ring, positions, cos_sin = tensors
        qr, kv = kernels.q_kv_rms_norm(query, key_value, q_weight, kv_weight, config.norm_eps)
        kernels.qnorm_rope_kv_insert(q, kv, ring, positions % ring.size(1), positions, cos_sin, config.norm_eps)
        return qr, kv, q, ring

    return call


@dataclass(frozen=True)
class KernelCase:
    """One kernel of the calibration: its CPU operands for a number of rows, the engine operator's call on either
    device, the rule it is held to in place of the kernel gate against the CPU reference, if any, and the rows it runs
    at."""

    operands: Callable[[Draw, torch.Generator, int], tuple[Tensor, ...]]
    call: Callable[[Sequence[Tensor]], tuple[Tensor, ...]]
    rule: Rule | None = None
    rows: tuple[int, ...] = ROWS


KERNELS = {
    "act_quant": KernelCase(
        operands=lambda draw, _, rows: (draw(rows, DIM).bfloat16(),),
        call=lambda args: kernels.fp8_quant(args[0], FP8_BLOCK, round_scale=True, scale_dtype=E8M0),
        rule=ACT_QUANT_RULE,
    ),
    "act_quant_kv": KernelCase(
        operands=lambda draw, _, rows: (draw(rows, NOPE_DIM).bfloat16(),),
        call=in_place(lambda x: kernels.act_quant(x, KV_QUANT_BLOCK, round_scale=True)),
        rule=quantiser_rule(KV_QUANT_BLOCK, E4M3, FP8_AMAX_FLOOR, stored=False),
    ),
    "fp4_act_quant": KernelCase(
        operands=lambda draw, _, rows: (draw(rows, HEADS, INDEX_HEAD_DIM).bfloat16(),),
        call=in_place(lambda x: kernels.fp4_simulate(x, FP4_BLOCK)),
        rule=quantiser_rule(FP4_BLOCK, E2M1, FP4_AMAX_FLOOR, stored=False),
        rows=FRAME_AND_CHUNK_ROWS,
    ),
    "fp4_act_quant_packed": KernelCase(
        operands=lambda draw, _, rows: (draw(rows, DIM).bfloat16(),),
        call=lambda args: kernels.fp4_quant(args[0], FP4_BLOCK),
        rule=quantiser_rule(FP4_BLOCK, E2M1, FP4_AMAX_FLOOR, stored=True),
    ),
    "hadamard_transform": KernelCase(
        operands=lambda draw, _, rows: (draw(rows, HEADS, INDEX_HEAD_DIM).bfloat16(),),
        call=lambda args: (kernels.hadamard(args[0]),),
        rule=hadamard_rule,
        rows=FRAME_AND_CHUNK_ROWS,
    ),
    "fp8_gemm": KernelCase(
        operands=lambda draw, _, rows: (*fp8_activations(draw, rows), *fp8_weight(draw)),
        call=gemm(kernels.fp8_gemm),
    ),
    "fp4_gemm": KernelCase(
        operands=lambda draw, generator, rows: (*fp8_activations(draw, rows), *fp4_weight(generator)),
        call=gemm(kernels.fp4_gemm),
    ),
    "sparse_attn": KernelCase(operands=fp8_state.held_operands(sparse_operands), call=fp8_state.attend_held),
    "sparse_attn_tiny": KernelCase(
        operands=lambda draw, generator, rows: sparse_operands(
            draw, generator, rows, heads=TINY.n_heads, head_dim=TINY.head_dim
        ),
        call=sparse_attention,
    ),
    **{
        f"sparse_attn_entry_lanes_{name}": KernelCase(
            operands=fp8_state.held_operands(entry_lane_operands(config)),
            call=fp8_state.attend_held,
            rows=FRAME_ROWS,
        )
        for name, config in (("flash", FLASH_0731), ("pro", PRO_0813))
    },
    "hc_split_sinkhorn": KernelCase(
        operands=lambda draw, _, rows: (
            draw(1, rows, (2 + HC_MULT) * HC_MULT),
            draw(3),
            draw((2 + HC_MULT) * HC_MULT),
        ),
        call=sinkhorn_split,
        rows=FRAME_AND_CHUNK_ROWS,
    ),
    **{
        f"compressor_projections_{name}": KernelCase(
            operands=compressor_operands(config),
            call=compressor_projections,
            rows=FRAME_ROWS,
        )
        for name, config in (("flash", FLASH_0731), ("pro", PRO_0813))
    },
    **{
        f"hyper_connections_{name}": KernelCase(
            operands=hyper_operands(config),
            call=hyper_connections(config),
            rows=rows,
        )
        for name, config, rows in (
            ("flash", FLASH_0731, HYPER_ROWS),
            ("pro", PRO_0813, HYPER_ROWS),
            ("tiny", TINY, TINY_HYPER_ROWS),
        )
    },
    **{
        f"{kernel}_{name}": KernelCase(operands=draws(config), call=call, rule=rule, rows=WO_A_ROWS)
        for name, config in (("flash", FLASH_0731), ("pro", PRO_0813), ("tiny_quantised", TINY_QUANTISED))
        for kernel, draws, call, rule in (
            (
                "fp8_wo_a_quant",
                wo_a_activations,
                wo_a_quantised,
                quantiser_rule(FP8_BLOCK, E4M3, WO_A_AMAX_FLOOR, stored=True),
            ),
            ("fp8_einsum", wo_a_operands, wo_a_einsum(config), None),
        )
    },
    **{
        f"norm_rope_insert_{name}": KernelCase(
            operands=norm_rope_insert_operands(config),
            call=norm_rope_insert(config),
            rows=FRAME_ROWS,
        )
        for name, config in (("flash", FLASH_0731), ("pro", PRO_0813))
    },
    **{
        f"deep_gemm_fp8_gemm_{name}_{n}x{k}": KernelCase(
            operands=fp8_gemm_operands(n, k), call=deep_gemm_fp8_gemm, rows=FP8_GEMM_ROWS
        )
        for name, config in (("flash", FLASH_0731), ("pro", PRO_0813))
        for n, k in deep_gemm_projections(config)
    },
    **{
        f"fp8_gemm_mimo_{n}x{k}": KernelCase(
            operands=mimo_fp8_gemm_operands(n, k), call=mimo_fp8_gemm, rows=FRAME_ROWS
        )
        for n, k in sorted(fp8_shapes(MIMO_V26_PRO_RL))
    },
}
