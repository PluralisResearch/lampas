"""Each kernel a V4 stage now runs once over a verify frame's rows, and MiMo-V2's dense block-FP8 GEMM, against an fp64
oracle (MARGIN-1), and a second call of it by bits (REPEAT-1), in the gpu lane.

A frame's rows run as batched kernels, as production engines run them, so a row may round differently by the frame's
row count. Each case runs one such operation over a frame of 1, 4, 6 and 32 rows at V4 Flash's and V4 Pro's shapes on
random operands, the hyper-connections also over 33 and 128, past the row counts where their kernels change path and
tile, the same rows one position at a time as DeepSeek's decode step runs them, and an fp64 oracle of the same formula,
and holds each row's largest error to at most four times the one-position path's, each path's error floored at four
units in the last place (ulps) of the output's dtype at the row's largest oracle value. The compressors' projections
run one bf16 product over the joined weight where it serves, and the one-position path is ours, DeepSeek's two fp32
products. The compressor's fused writes and compressions are `test_compressor_kernel.py`'s. The attention's output
latent (`attention.output_latent`) is `test_kernels.py`'s case. The gate's case runs a learned layer's gate as a stage
serves it, SGLang's tiny GEMM or cuBLAS and its router at V4's shapes, against the fp32 product one position at a time.
The activation quantiser's case dequantises each quantised projection's input and holds a frame's quantisation error to
the same rows' one at a time, and `test_kernels.py` holds the quantiser's bytes to the CPU reference's. The pairs of
projections V4 runs as one GEMM over a frame (`linear.load_joined`) are held to each projection alone one position at a
time, as DeepSeek's decode step runs them, and so is each dense fp8 projection shape DeepGEMM serves under
`config.DEEP_GEMM_FP8_GEMM`, loaded with DeepGEMM's scales and run over the frame as a stage runs it, at 33, 128 and
512 rows too. The attention's path from its latents to the window ring, where vLLM's kernels serve it, is held to the
engine's path one position at a time against an oracle that rounds the key-value to fp8 as the model does. A V4 stage
on the RTX PRO 6000 attends over an fp8 attention state (`config.FP8_ATTENTION_STATE`) with FlashInfer's kernel
(`fp8_ds_mla.attend`), and each of its cells, a window-only layer's, a ratio-4 and a ratio-128 layer's and a DSpark
block's, is held one position at a time to DeepSeek's computation in plain torch (`reference.sparse_attention`) over
the values the state holds; and vLLM's quantising insert to the engine's path, as the bf16 insert is. Where the
indexer's read fits in its picks, the sparse attention over a frame reads each row's entries in entry order, and the
one-position path reads them in the top-k's score order, as DeepSeek's decode step does. A product batched over the
wrong axis, a reduction across rows, a mask or a weight applied to the wrong row, or a row rotated by another
position's angles moves a row's error far past the bar; rounding by the row count stays inside it. MiMo-V2's dense
block-FP8 GEMM, DeepSeek's kernel over fp32 scales, runs over a frame of 1, 4, 6 and 32 rows at each of
MiMo-V2.6-Pro-RL's FP8 projection shapes and is held to the same kernel one position at a time. The indexer's query,
rotated (`kernels.hadamard`) and simulated in fp4 (`kernels.fp4_simulate`) over a frame's rows as `Indexer.select` runs
them, is held to the same rows one position at a time against DeepSeek's steps in fp64, the rotation rounded to bf16
where the model stores it before the simulation, as the attention's path rounds its key-value before the fp8 one; and
the Sinkhorn split (`kernels.hc_split_sinkhorn`), which a DSpark block runs over its rows in `hyper.hc_pre`, to the
same rows one position at a time against DeepSeek's split in fp64. Three take the shapes the served context of
262,144 positions adds: the indexer's scores over each read past 1,024 entries up to 65,536, the ratio-128 cell over
each read of the plain compressor, up to 2,176 lanes, and the insert's rotation at the context's last positions. Each
case records each result's ratio and each path's largest row error.

The hyper-connections' fused call holds its next mix's post weights and combination to the formula from the bf16
streams each path wrote, which the next mix reads, and the streams and the next sub-layer's input to the formula with
the streams unrounded.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Final

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import fp8_ds_mla, fp8_ds_mla_layout, mimo_layer, reference
from pluralis.engine.kernels import norm_rope_insert as norm_rope_insert_kernels
from pluralis.engine.kernels.reference import HyperMix
from pluralis.engine.plugins.deepseek_v4.attention import insert_table, rope_table, unit_rms
from pluralis.engine.plugins.deepseek_v4.compressor import index_picks, index_scores, projections, serves
from pluralis.engine.plugins.deepseek_v4.config import (
    FLASH_0731,
    FP4_BLOCK,
    KV_QUANT_BLOCK,
    OVERLAP_RATIO,
    PRO_0813,
    TINY,
    TINY_QUANTISED,
    V4Config,
)
from pluralis.engine.plugins.deepseek_v4.hyper import StreamMix, hc_head, hc_post, hc_pre
from pluralis.engine.plugins.deepseek_v4.linear import load_joined, load_linear, quantise_activations
from pluralis.engine.plugins.deepseek_v4.moe import gate_weight, route
from pluralis.engine.plugins.deepseek_v4.norm import rms_norm
from pluralis.engine.plugins.deepseek_v4.state import (
    compressed_lanes,
    frame_rows,
    window_lanes,
    window_slots,
)
from pluralis.engine.plugins.deepseek_v4.variants import keys, layer_plan
from pluralis.engine.plugins.deepseek_v4.weights import (
    GEMM_PAIRS,
    compressor_shapes,
    quantised_input_widths,
)
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL
from pluralis.engine.plugins.mimo_v2.weights import fp8_shapes
from pluralis.testing import fp8_state
from pluralis.testing.drawn_weights import DrawnOnce
from pluralis.testing.formulas64 import hadamard64
from pluralis.testing.kernel_cases import deep_gemm_projections, mimo_fp8_gemm_operands
from pluralis.testing.quantiser_rule import E2M1, FP4_AMAX_FLOOR
from pluralis.testing.reference import first_difference

CUDA: Final = torch.device("cuda", 0)
# why: the kernel check, a kernel's per-row error against an fp64 oracle at most four times the error of the reference
# implementation it replaces
KERNEL_ERROR_MULTIPLE: Final = 4.0
# units: compressed entries an indexer query scores, V4's 4-position windows over a 4,096-position context
INDEXER_ENTRIES: Final = 1024
# why: a GEMM's kernel and its split of the sum change with the row count, so a row of the hyper-connections' mix
# product over 32 rows at V4 Pro's shape erred by up to 7 ulps under cuBLAS where the same row alone erred by 1, which
# fails a 1-ulp floor at half of all seeds; at 4 ulps that rounding passes at every seed, while a TF32 product, a real
# loss of precision, still lands at a ratio of several hundred
# units: ulps of the output's dtype at the row's largest oracle value
ERROR_FLOOR_ULPS: Final = 4
# why: one decode position, K + 1 at K = 3 and 5, and a 32-position prompt chunk
ROWS: Final = (1, 4, 6, 32)
# why: the hyper-connections switch from SGLang's fused kernel to vLLM's post above 32 rows and vLLM's GEMM to its
# large tile from 128, so a frame of K + 1 at K = 32 (`contracts.limits.MAX_DRAFT_LENGTH`) and one of 128 take paths
# the four row counts don't; DeepGEMM's GEMM leaves its swapped tile and its first kernel above 32 rows, and three
# shapes it serves only at 512
CASE_ROWS: Final = {"hyper-connections": (*ROWS, 33, 128), "deep-gemm-projections": (*ROWS, 33, 128, 512)}
# why: V4's activation quantisation, groups of 128 values under power-of-two scales stored as e8m0
QUANT_BLOCK: Final = 128
E8M0: Final = torch.float8_e8m0fnu
# why: the largest value fp8 e4m3 holds, and the floor V4's fp8 simulation puts under a block's amax
# (`reference.act_quant`)
FP8_MAX: Final = 448.0
AMAX_FLOOR: Final = 1e-4
# why: a long session's positions, inside a benchmark's 8,192; at 32 rows they run past the window ring's last slot
# into its first
FIRST_POSITION: Final = 4000
# units: drafts a frame verifies at V4's K = 5, which sizes the window ring
DRAFT_LENGTH: Final = 5
# why: MiMo-V2.6-Pro-RL's dense FP8 projections (outputs, inputs), the fused QKV's, padded, and the dense block's
MIMO_FP8_SHAPES: Final = tuple(sorted(fp8_shapes(MIMO_V26_PRO_RL)))


@dataclass(frozen=True, slots=True, kw_only=True)
class Frame:
    """A case's results, each a tuple of tensors [1, s, ...]: the frame's rows in one call, the same rows one position
    at a time, the fp64 oracle of each result, and the oracle of the one-position path where it differs (the gate's,
    whose oracle is taken at the experts each path chose, and the hyper-connections', whose fused call's next mix is
    judged from the streams each path wrote), and the frame's integer outputs, which only REPEAT-1 reads:
    an error bar can't hold a pick, and tied experts' swapped picks leave the weights' bits as they were."""

    batched: tuple[Tensor, ...]
    single: tuple[Tensor, ...]
    oracle: tuple[Tensor, ...]
    single_oracle: tuple[Tensor, ...] | None = None
    picks: tuple[Tensor, ...] = ()


Case = Callable[[V4Config, int, torch.Generator], Frame]


def randn(*shape: int, generator: torch.Generator, scale: float = 1.0) -> Tensor:
    """Standard normal values of `shape` on the GPU, times `scale`, in fp32."""
    return torch.randn(*shape, generator=generator, device=CUDA) * scale


def alone(fn: Callable[..., tuple[Tensor, ...]], *xs: Tensor) -> tuple[Tensor, ...]:
    """`fn` on each position of the tensors xs [1, s, ...] alone, each of its results joined along the positions."""
    parts = [fn(*(x[:, row : row + 1] for x in xs)) for row in range(xs[0].size(1))]
    return tuple(torch.cat([part[kind] for part in parts], dim=1) for kind in range(len(parts[0])))


def row_errors(out: Tensor, oracle: Tensor) -> Tensor:
    """Each position's largest |out - oracle| in fp64 for out [1, s, ...], floored at ERROR_FLOOR_ULPS ulps of out's
    dtype at the row's largest oracle value, so two roundings a few ulps apart pass and a row the one-position path
    gets exactly divides by no zero."""
    error = (out.double() - oracle).abs().flatten(2).amax(dim=(0, 2))
    floor = ERROR_FLOOR_ULPS * torch.finfo(out.dtype).eps * oracle.abs().flatten(2).amax(dim=(0, 2))
    return torch.maximum(error, floor)


def sinkhorn64(mixes: Tensor, scale: Tensor, base: Tensor, config: V4Config) -> tuple[Tensor, Tensor, Tensor]:
    """DeepSeek's `hc_split_sinkhorn` (`kernels/vendor/deepseek_v4/kernel.py`, `hc_split_sinkhorn_kernel`) in fp64,
    since the kernel and the CPU reference both take fp32 mixes. The mixes [..., (2 + hc) * hc] split into the pre,
    post and combination parts, each times its entry of `scale` plus its part of `base`: pre is the sigmoid plus
    `hc_eps`, post twice the sigmoid, and the combination [..., hc, hc] each row's softmax plus `hc_eps`, then each
    column divided by its sum plus `hc_eps`, then `hc_sinkhorn_iters - 1` rounds of the rows and the columns divided
    the same way."""
    hc, eps = config.hc_mult, config.hc_eps
    parts = (hc, hc, hc * hc)
    pieces = zip(mixes.split(parts, dim=-1), scale, base.split(parts), strict=True)
    logits = [part * gain + offset for part, gain, offset in pieces]
    pre = logits[0].sigmoid() + eps
    post = logits[1].sigmoid() * 2
    comb = logits[2].unflatten(-1, (hc, hc)).softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(config.hc_sinkhorn_iters - 1):
        for summed in (-1, -2):
            comb = comb / (comb.sum(dim=summed, keepdim=True) + eps)
    return pre, post, comb


def hyper_connections(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """A frame's hyper-connection mixes as a stage runs them: the mix into a sub-layer from the streams
    (`kernels.hc_pre_rows`), a sub-layer's output mixed back into the streams in one call with the next mix
    (`kernels.hc_post_pre_rows`), and a closing mix alone (`kernels.hc_post_rows`). Each mix gives the sub-layer's
    normalised input in bf16 and its post weights and combination in fp32, each post the streams in bf16. The oracle
    takes the bf16 operands and leaves the streams it computes unrounded, since bf16 there is the stage's storage, not
    the formula's, except for the fused call's next post weights and combination, which each path's oracle computes
    from the bf16 streams that path wrote, since the next mix reads those. A value of the streams near the midpoint
    between two bf16 neighbours can round one way on one path and the other way on the other, and the next mix's
    weights follow that one value, so against the unrounded streams one path's error can pass four times the other's
    with neither path wrong. Against its own streams a path errs by its fp32 arithmetic alone, so the bar on those two
    results sits at fp32's rounding, and a next mix computed wrong, or from other streams than its post wrote, fails
    once its error passes that bar. The streams are held by their own bar only, which the next mix no longer
    tightens."""
    hc, dim, eps = config.hc_mult, config.dim, config.norm_eps
    mix_width = (2 + hc) * hc
    stream_mix = StreamMix(
        fn=randn(mix_width, hc * dim, generator=generator, scale=0.01),
        scale=randn(3, generator=generator),
        base=randn(mix_width, generator=generator),
    )
    norm = randn(dim, generator=generator)
    mix = HyperMix(
        fn=stream_mix.fn,
        scale=stream_mix.scale,
        base=stream_mix.base,
        norm=norm,
        iterations=config.hc_sinkhorn_iters,
        norm_eps=eps,
        hc_eps=config.hc_eps,
    )
    streams = randn(1, rows, hc, dim, generator=generator).bfloat16()
    x = randn(1, rows, dim, generator=generator).bfloat16()
    post = 2 * torch.sigmoid(randn(1, rows, hc, generator=generator))
    comb = randn(1, rows, hc, hc, generator=generator).softmax(dim=-1)
    rules = {"hc_mult": hc, "iterations": config.hc_sinkhorn_iters, "norm_eps": eps, "hc_eps": config.hc_eps}

    def pre(s: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        y, p, c = hc_pre(s, stream_mix, **rules)
        return rms_norm(y, norm, eps), p, c

    def one(s: Tensor, out: Tensor, weights: Tensor, combination: Tensor) -> tuple[Tensor, ...]:
        mixed = hc_post(out, s, weights, combination)
        return (*pre(s), mixed, *pre(mixed), mixed)

    def pre64(s: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        flat = s.flatten(2)
        mixes = F.linear(flat, stream_mix.fn.double()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
        p, q, c = sinkhorn64(mixes, stream_mix.scale.double(), stream_mix.base.double(), config)
        y = (p.unsqueeze(-1) * s).sum(dim=2)
        return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * norm.double(), q, c

    exact = streams.double()
    mixed64 = post.double().unsqueeze(-1) * x.double().unsqueeze(-2)
    mixed64 = mixed64 + (comb.double().unsqueeze(-1) * exact.unsqueeze(-2)).sum(dim=2)
    next_input64, _, _ = pre64(mixed64)

    def oracle(written: Tensor) -> tuple[Tensor, ...]:
        _, next_post64, next_comb64 = pre64(written.double())
        return (*pre64(exact), mixed64, next_input64, next_post64, next_comb64, mixed64)

    mixed, closed = torch.empty_like(streams), torch.empty_like(streams)
    into = kernels.hc_pre_rows(streams, mix)
    fused = kernels.hc_post_pre_rows(x, streams, post, comb, mixed, mix)
    kernels.hc_post_rows(x, streams, post, comb, closed)
    single = alone(one, streams, x, post, comb)
    _, _, _, single_mixed, *_ = single
    return Frame(
        batched=(*into, mixed, *fused, closed),
        single=single,
        oracle=oracle(mixed),
        single_oracle=oracle(single_mixed),
    )


def head_collapse(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """The output head's collapse of the streams and its norm (`OutputHead.collapse`), in bf16."""
    width = config.hc_mult * config.dim
    mix = StreamMix(
        fn=randn(config.hc_mult, width, generator=generator, scale=0.01),
        scale=randn(1, generator=generator),
        base=randn(config.hc_mult, generator=generator),
    )
    norm = randn(config.dim, generator=generator)
    x = randn(1, rows, config.hc_mult, config.dim, generator=generator).bfloat16()

    def collapse(streams: Tensor) -> tuple[Tensor]:
        collapsed = hc_head(streams, mix, norm_eps=config.norm_eps, hc_eps=config.hc_eps)
        return (rms_norm(collapsed, norm, config.norm_eps),)

    flat = x.flatten(2).double()
    mixes = F.linear(flat, mix.fn.double()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + config.norm_eps)
    pre = torch.sigmoid(mixes * mix.scale.double() + mix.base.double()) + config.hc_eps
    y = (pre.unsqueeze(-1) * flat.view(x.size())).sum(dim=2)
    oracle = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + config.norm_eps) * norm.double()
    return Frame(batched=collapse(x), single=alone(collapse, x), oracle=(oracle,))


def gate(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """A learned layer's routing weights over a frame's rows as a stage loads and calls it (`moe.gate_weight`,
    `moe.route`, SGLang's tiny GEMM or cuBLAS and its router), against the fp32 product on the same bf16 weight one
    position at a time, as DeepSeek's decode step runs it, each path's oracle taken at the experts that path chose, so
    a near tie that picks another expert doesn't count as error."""
    weight = randn(config.n_routed_experts, config.dim, generator=generator, scale=config.dim**-0.5).bfloat16()
    bias = randn(config.n_routed_experts, generator=generator, scale=0.01)
    x = randn(1, rows, config.dim, generator=generator).bfloat16()
    scores = F.softplus(F.linear(x.double(), weight.double())).sqrt()
    shape = (config.n_routed_experts, config.dim, config.n_activated_experts)
    # why: on an architecture SGLang's gate wasn't measured on, a stage runs the fp32 product, and the case would hold
    # that path in place of the kernels the stage serves
    bound = {binding.kernel for binding in kernels.bind_router_gate(*shape, CUDA)}
    assert "sglang.moe_fused_gate._router_triton_kernel" in bound

    def routed(loaded: Tensor) -> Callable[[Tensor], tuple[Tensor, Tensor]]:
        def call(row: Tensor) -> tuple[Tensor, Tensor]:
            weights, indices = route(
                row[0],
                loaded,
                bias=bias,
                expert_ids=None,
                token_ids=torch.zeros(row.size(1), dtype=torch.int64, device=CUDA),
                topk=config.n_activated_experts,
                route_scale=config.route_scale,
            )
            return weights[None], indices[None].long()

        return call

    def oracle(indices: Tensor) -> Tensor:
        chosen = scores.gather(-1, indices)
        return chosen / chosen.sum(dim=-1, keepdim=True) * config.route_scale

    served = routed(gate_weight(weight, config, config.n_hash_layers))
    (batched, batched_indices), (single, single_indices) = served(x), alone(routed(weight.float()), x)
    return Frame(
        batched=(batched,),
        single=(single,),
        oracle=(oracle(batched_indices),),
        single_oracle=(oracle(single_indices),),
        picks=(batched_indices,),
    )


def indexer_scores(
    config: V4Config, rows: int, generator: torch.Generator, *, entries: int = INDEXER_ENTRIES
) -> Frame:
    """The indexer's head weights, its bf16 projection of the attention's input (`Indexer.select`), and its scores of
    each query against `entries` compressed entries with them (`compressor.index_scores`)."""
    scale = config.index_head_dim**-0.5 * config.index_n_heads**-0.5
    projection = randn(config.index_n_heads, config.dim, generator=generator, scale=config.dim**-0.5).bfloat16()
    x = randn(1, rows, config.dim, generator=generator).bfloat16()
    q = randn(1, rows, config.index_n_heads, config.index_head_dim, generator=generator).bfloat16()
    read = randn(1, entries, config.index_head_dim, generator=generator).bfloat16()

    def scores(inputs: Tensor, queries: Tensor) -> Tensor:
        return index_scores(queries, F.linear(inputs, projection) * scale, read)

    weights = F.linear(x.double(), projection.double()) * scale
    product = torch.einsum("bshd,btd->bsht", q.double(), read.double()).relu()
    oracle = (product * weights.unsqueeze(-1)).sum(dim=2)
    single = [scores(x[:, row : row + 1], q[:, row : row + 1]) for row in range(rows)]
    return Frame(batched=(scores(x, q),), single=(torch.cat(single, dim=1),), oracle=(oracle,))


def attention64(q: Tensor, kv: Tensor, sink: Tensor, lanes: Tensor, scale: float) -> Tensor:
    """The sparse attention's formula in fp64 (`reference.sparse_attention`): each head of each query q [1, s, heads,
    d] over the cache rows kv [1, n, d] its lanes [1, s, k] name, -1 for none, with the head's sink in the softmax's
    denominator. A sum over a set of lanes, so its result doesn't depend on their order."""
    valid = (lanes >= 0).unsqueeze(2)
    gathered = kv[0, lanes[0].clamp_min(0).long()].double().unsqueeze(0)
    logits = torch.einsum("bshd,bskd->bshk", q.double(), gathered).mul(scale).masked_fill(~valid, float("-inf"))
    sinks = sink.double().view(1, 1, -1)
    peak = torch.maximum(logits.amax(dim=-1), sinks)
    weights = (logits - peak.unsqueeze(-1)).exp()
    total = weights.sum(dim=-1) + (sinks - peak).exp()
    return torch.einsum("bshk,bskd->bshd", weights, gathered) / total.unsqueeze(-1)


def entry_order_attention(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """The sparse attention over an fp8 state (`fp8_ds_mla.attend`) of a frame whose indexer read fits in its picks
    (`Indexer.select`), each row's lanes the window's and then its visible entries in entry order, against each row
    alone on the lanes DeepSeek's decode step gives it, the same entries in its top-k's score order
    (`compressor.index_picks` on random indexer operands), in DeepSeek's computation in plain torch over the values the
    state holds. The frame ends at the first position that sees `index_topk` entries (4,095 at V4 Pro's k of 1,024,
    2,047 at V4 Flash's 512), so its rows read up to k entries, the earlier ones with -1 after them."""
    topk, slots, scale = config.index_topk, window_slots(config, frame_rows(DRAFT_LENGTH, 1)), config.head_dim**-0.5
    positions = torch.arange(OVERLAP_RATIO * topk - rows, OVERLAP_RATIO * topk, device=CUDA)
    window = window_lanes(positions, config.window_size, slots)
    entry_order = torch.cat([window, compressed_lanes(positions, OVERLAP_RATIO, topk, slots)], dim=-1)
    index_q = randn(1, rows, config.index_n_heads, config.index_head_dim, generator=generator).bfloat16()
    index_weights = randn(1, rows, config.index_n_heads, generator=generator)
    entries = randn(1, topk, config.index_head_dim, generator=generator).bfloat16()
    hidden = torch.arange(topk, device=CUDA) >= ((positions + 1) // OVERLAP_RATIO).unsqueeze(-1)
    picks = index_picks(index_q, index_weights, entries, hidden, topk, slots)
    score_order = torch.cat([window, picks.int()], dim=-1)
    query = randn(1, rows, config.n_heads, config.head_dim, generator=generator).bfloat16()
    state = fp8_state.packed(randn(1, slots + topk, config.head_dim, generator=generator).bfloat16()).to(CUDA)
    kv = fp8_state.rows(state, torch.arange(slots + topk, device=CUDA))
    sink = randn(config.n_heads, generator=generator)

    def alone_in_torch(q: Tensor, lanes: Tensor) -> tuple[Tensor]:
        return (reference.sparse_attention(q, kv, sink, lanes, scale),)

    return Frame(
        batched=(fp8_ds_mla.attend(query, state, sink, entry_order, scale),),
        single=alone(alone_in_torch, query, score_order),
        oracle=(attention64(query, kv, sink, entry_order, scale),),
    )


def compressor_projection(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """The compressors' key and score projections of a frame's rows (`compressor.projections`, V4's call in
    `Compressor.write_rows`) at each joined shape a stage's compressors take (`weights.compressor_shapes`): the overlap
    compressor's two windows of the attention's head, the plain one's single window and the indexer's two windows of
    its head. The one-position path is ours, DeepSeek's two fp32 products of a position by each half of the weight
    upcast to fp32, as the decode step ran them before the bf16 product served. Two results each, the keys and the
    scores."""
    batched, single, oracle = [], [], []
    for joined, dim in sorted(compressor_shapes(config)):
        width = joined // 2
        weight = randn(joined, dim, generator=generator, scale=dim**-0.5).bfloat16()
        x = randn(1, rows, dim, generator=generator).bfloat16()
        # why: on another architecture or past the served rows the stage runs ours, and the case would hold ours in
        # place of the product the stage serves
        assert serves(x, weight)

        def ours(row: Tensor, weight: Tensor = weight, width: int = width) -> tuple[Tensor, Tensor]:
            return F.linear(row.float(), weight[:width].float()), F.linear(row.float(), weight[width:].float())

        batched.extend(projections(x, weight))
        single.extend(alone(ours, x))
        oracle.extend(F.linear(x.double(), weight.double()).split(width, dim=-1))
    return Frame(batched=tuple(batched), single=tuple(single), oracle=tuple(oracle))


def query_norm(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """The query's unit RMS per head (`attention.unit_rms`), in bf16."""
    q = randn(1, rows, config.n_heads, config.head_dim, generator=generator).bfloat16()
    oracle = q.double() * torch.rsqrt(q.double().square().mean(-1, keepdim=True) + config.norm_eps)
    single = alone(lambda row: (unit_rms(row.clone(), config.norm_eps),), q)
    return Frame(batched=(unit_rms(q.clone(), config.norm_eps),), single=single, oracle=(oracle,))


def frame_norms(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """The attention's latent norms over a frame's rows (`norm.rms_norm`, where vLLM's fused norm and insert don't
    serve the shape): the query latent over its rank and the key-value over the head's width, and the tiny V4s' widths,
    which the gpu lane's engine path runs, one result each, in bf16."""
    tiny = {width for small in (TINY, TINY_QUANTISED) for width in (small.q_lora_rank, small.head_dim)}
    batched, single, oracle = [], [], []
    for width in sorted({config.q_lora_rank, config.head_dim, *tiny}):
        x = randn(1, rows, width, generator=generator).bfloat16()
        weight = randn(width, generator=generator)
        batched.append(rms_norm(x, weight, config.norm_eps))
        single.append(alone(lambda row, weight=weight: (rms_norm(row, weight, config.norm_eps),), x)[0])
        exact = x.double()
        oracle.append(exact * torch.rsqrt(exact.square().mean(-1, keepdim=True) + config.norm_eps) * weight.double())
    return Frame(batched=tuple(batched), single=tuple(single), oracle=tuple(oracle))


def activation_quant(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """The quantisation of each quantised projection's bf16 input (`linear.quantise_activations`, V4's own call)
    to fp8 values under e8m0 scales, dequantised in fp32: one result per input width, each against the unquantised
    input."""
    widths = sorted(quantised_input_widths(config))
    kernels.bind_fp8_quant(widths, CUDA)

    def dequantised(x: Tensor) -> tuple[Tensor]:
        values, scales = quantise_activations(x, round_scale=True, scale_dtype=E8M0)
        return (values.float() * scales.float().repeat_interleave(QUANT_BLOCK, -1),)

    batched, single, oracle = [], [], []
    for width in widths:
        x = randn(1, rows, width, generator=generator).bfloat16()
        batched.append(dequantised(x)[0])
        single.append(alone(dequantised, x)[0])
        oracle.append(x.double())
    return Frame(batched=tuple(batched), single=tuple(single), oracle=tuple(oracle))


def joined_projections(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """The pairs of projections a stage's first layer runs as one GEMM over a frame's rows (`linear.load_joined`), the
    attention's query and key-value latents and the shared expert's w1 and w3, on seeded weights, against each
    projection alone one position at a time, as DeepSeek's decode step runs it: one result per projection, in bf16,
    each against the fp64 product of the frame's quantised input and the projection's weight, both dequantised."""
    weights = DrawnOnce(config=config, device=CUDA)
    x = randn(1, rows, config.dim, generator=generator).bfloat16()
    values, scales = quantise_activations(x, round_scale=True, scale_dtype=E8M0)
    exact = values.double() * scales.float().double().repeat_interleave(QUANT_BLOCK, -1)
    batched, single, oracle = [], [], []
    for module, pair in GEMM_PAIRS:
        names = tuple(f"layers.0.{module}{name}" for name in pair)
        batched.extend(load_joined(config, weights, names, deep_gemm=False).forward(x))
        for name in names:
            linear = load_linear(config, weights, name, deep_gemm=False)
            single.append(alone(lambda row, linear=linear: (linear.forward(row),), x)[0])
            blocks = weights.tensor(f"{name}.scale").float().double()
            scale = blocks.repeat_interleave(QUANT_BLOCK, 0).repeat_interleave(QUANT_BLOCK, 1)
            oracle.append(F.linear(exact, linear.weight.double() * scale))
    return Frame(batched=tuple(batched), single=tuple(single), oracle=tuple(oracle))


def deep_gemm_frames(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """Each dense fp8 projection shape DeepGEMM serves, the first projection a stage runs at it or its pair run as one
    GEMM (`kernel_cases.deep_gemm_projections`), loaded with DeepGEMM's scales on seeded weights and run over a frame's
    rows as a stage runs it under `config.DEEP_GEMM_FP8_GEMM`, DeepGEMM's GEMM where it serves the rows and DeepSeek's
    elsewhere, against the projection alone one position at a time on DeepSeek's GEMM: one result per projection, in
    bf16, each against the fp64 product of the frame's quantised input and the projection's dequantised weight."""
    weights = DrawnOnce(config=config, device=CUDA)
    batched, single, oracle = [], [], []
    for (_, width), names in deep_gemm_projections(config).items():
        x = randn(1, rows, width, generator=generator).bfloat16()
        values, scales = quantise_activations(x, round_scale=True, scale_dtype=E8M0)
        exact = values.double() * scales.float().double().repeat_interleave(QUANT_BLOCK, -1)
        if len(names) == 1:
            batched.append(load_linear(config, weights, names[0], deep_gemm=True).forward(x))
        else:
            batched.extend(load_joined(config, weights, names, deep_gemm=True).forward(x))
        for name in names:
            linear = load_linear(config, weights, name, deep_gemm=False)
            single.append(alone(lambda row, linear=linear: (linear.forward(row),), x)[0])
            blocks = weights.tensor(f"{name}.scale").float().double()
            scale = blocks.repeat_interleave(QUANT_BLOCK, 0).repeat_interleave(QUANT_BLOCK, 1)
            oracle.append(F.linear(exact, linear.weight.double() * scale))
    return Frame(batched=tuple(batched), single=tuple(single), oracle=tuple(oracle))


def mimo_fp8_gemm(outputs: int, inputs: int, rows: int, generator: torch.Generator) -> Frame:
    """MiMo-V2's dense block-FP8 GEMM (`mimo_layer.fp8_gemm`) at a projection [outputs, inputs] over a frame's rows,
    against the same GEMM one position at a time, on `kernel_cases.mimo_fp8_gemm_operands`' tensors, fp32 scales on
    both operands: one result in bf16, against the fp64 product of the input and weight, both dequantised."""
    draw = partial(randn, generator=generator)
    values, scales, weight, scale = mimo_fp8_gemm_operands(outputs, inputs)(draw, generator, rows)

    def gemm(rows_values: Tensor, rows_scales: Tensor) -> tuple[Tensor]:
        return (mimo_layer.fp8_gemm(rows_values[0], rows_scales[0], weight, scale)[None],)

    exact = values.double() * scales.double().repeat_interleave(mimo_layer.BLOCK, -1)
    blocks = scale.double().repeat_interleave(mimo_layer.BLOCK, 0).repeat_interleave(mimo_layer.BLOCK, 1)
    return Frame(
        batched=gemm(values[None], scales[None]),
        single=alone(gemm, values[None], scales[None]),
        oracle=(F.linear(exact, weight.double() * blocks)[None],),
    )


def rotated64(x: Tensor, rope: Tensor) -> Tensor:
    """x [..., rope_dim] in fp64 with its interleaved pairs times the complex frequencies `rope` [..., rope_dim / 2],
    as `reference.rotary` turns them."""
    pairs = torch.view_as_complex(x.unflatten(-1, (-1, 2)).contiguous())
    return torch.view_as_real(pairs * rope.to(torch.complex128)).flatten(-2)


def fp8_simulated64(x: Tensor, round_scale: bool) -> Tensor:
    """V4's fp8 simulation (`reference.act_quant`) in fp64, reading x as the bf16 it's stored in: each block of
    KV_QUANT_BLOCK values over its scale, power-of-two where `round_scale`, rounded to fp8 e4m3 and scaled back."""
    blocks = x.to(torch.bfloat16).double().unflatten(-1, (-1, KV_QUANT_BLOCK))
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(AMAX_FLOOR)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX))) if round_scale else (amax / FP8_MAX).float().double()
    values = (blocks / scale).clamp(-FP8_MAX, FP8_MAX).float().to(torch.float8_e4m3fn).double()
    return (values * scale).flatten(-2)


def fp4_simulated64(x: Tensor) -> Tensor:
    """V4's fp4 simulation (DeepSeek's `fp4_act_quant` in place) in fp64, reading x as the bf16 it's stored in: each
    block of FP4_BLOCK values over the power of two at or above its largest magnitude, floored at FP4_AMAX_FLOOR, over
    6, rounded to the nearest e2m1 value with a tie to the even code, as the GPU's conversion rounds, and scaled back.
    An e2m1 value's spacing is 2^(e - 1) in its binade [2^e, 2^(e + 1)), 0.5 below 1, so rounding the magnitude over
    its spacing half to even lands a tie on the even code."""
    blocks = x.to(torch.bfloat16).double().unflatten(-1, (-1, FP4_BLOCK))
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(FP4_AMAX_FLOOR)
    scale = torch.exp2(torch.ceil(torch.log2(amax / E2M1.largest)))
    scaled = (blocks / scale).clamp(-E2M1.largest, E2M1.largest)
    binade = torch.floor(torch.log2(scaled.abs())).clamp_min(E2M1.least_exponent)
    spacing = torch.exp2(binade - E2M1.mantissa_bits)
    return (torch.round(scaled.abs() / spacing) * spacing).copysign(scaled).mul(scale).flatten(-2)


def indexer_query(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """The indexer's query after its projection and rotary step, as `Indexer.select` runs it over a frame's rows: the
    Hadamard rotation (`kernels.hadamard`), then the fp4 simulation in place (`kernels.fp4_simulate`). Two results in
    bf16, the rotation and the simulated query, apart so that a code the simulation rounds the other way shows in the
    second alone. The oracle takes DeepSeek's steps (`rotate_activation`, then `fp4_act_quant` in place): the rotation
    in fp64, then the simulation in fp64 of that rotation stored in bf16, as the model stores it."""
    q = randn(1, rows, config.index_n_heads, config.index_head_dim, generator=generator).bfloat16()

    def rotated_and_simulated(heads: Tensor) -> tuple[Tensor, Tensor]:
        rotated = kernels.hadamard(heads)
        simulated = rotated.clone()
        kernels.fp4_simulate(simulated, FP4_BLOCK)
        return rotated, simulated

    rotation = hadamard64(q)
    return Frame(
        batched=rotated_and_simulated(q),
        single=alone(rotated_and_simulated, q),
        oracle=(rotation, fp4_simulated64(rotation)),
    )


def sinkhorn_split(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
    """The mixer's split (`kernels.hc_split_sinkhorn`), which `hyper.hc_pre` runs over every row of a DSpark draft
    block, on the fp32 mixes a stage's mixer gives from bf16 streams: the pre weights, the post weights and the
    combination, in fp32, against DeepSeek's split in fp64 (`sinkhorn64`) on the same mixes."""
    hc, mix_width = config.hc_mult, (2 + config.hc_mult) * config.hc_mult
    fn = randn(mix_width, hc * config.dim, generator=generator, scale=0.01)
    scale, base = randn(3, generator=generator), randn(mix_width, generator=generator)
    flat = randn(1, rows, hc * config.dim, generator=generator).bfloat16().float()
    mixes = F.linear(flat, fn) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + config.norm_eps)

    def split(rows_mixes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return kernels.hc_split_sinkhorn(rows_mixes, scale, base, hc, config.hc_sinkhorn_iters, config.hc_eps)

    return Frame(
        batched=split(mixes),
        single=alone(split, mixes),
        oracle=sinkhorn64(mixes.double(), scale.double(), base.double(), config),
    )


def norm_rope_insert(
    config: V4Config, rows: int, generator: torch.Generator, *, fp8: bool = False, at_end: bool = False
) -> Frame:
    """The attention's path from its latents to the window ring where vLLM's kernels serve it
    (`Attention._fused_query_and_insert`, wq_b's output given): vLLM's norm of both latents, V4's fp8 simulation of the
    key-value's non-rotary dims, and vLLM's unit RMS and rotation of the query heads and rotation of the key-value into
    its ring slot, read back from the ring, against the engine's path one position at a time, as DeepSeek's decode step
    runs it. Four results, in bf16: the normalised query latent, the query, and the key-value's non-rotary and rotary
    dims, apart so that an fp8 rounding flip shows in the third alone. The oracle rounds where the model does, the
    key-value to bf16 and then to fp8. Where `fp8`, the ring is an fp8 attention state (`kernels.fp8_ds_mla`) and
    vLLM's quantising insert takes the place of the simulation and the insert (`norm_rope_insert.rope_quant_insert`),
    the query in a new tensor and the key-value's row quantised as it's stored, read back as the values it holds. The
    frame's positions start at FIRST_POSITION, or where `at_end`, end at the last the context serves, whose rotary
    rows' fp32 angles carry the reference's own rounding, as DeepSeek's table computes them."""
    rope = rope_table(config, compressed=True, device=CUDA)
    cos_sin = insert_table(config, rope)
    # why: on an architecture vLLM's kernels weren't measured on, a stage keeps the engine's path, and the case would
    # hold that path in place of the kernels the stage serves
    assert cos_sin is not None
    eps, rope_dim, round_scale = config.norm_eps, config.rope_head_dim, config.scale_fmt is not None
    q_latent = randn(1, rows, config.q_lora_rank, generator=generator).bfloat16()
    kv_latent = randn(1, rows, config.head_dim, generator=generator).bfloat16()
    q = randn(1, rows, config.n_heads, config.head_dim, generator=generator).bfloat16()
    q_norm, kv_norm = randn(config.q_lora_rank, generator=generator), randn(config.head_dim, generator=generator)
    first = config.max_positions - rows if at_end else FIRST_POSITION
    positions = torch.arange(first, first + rows, device=CUDA)
    ring = torch.zeros(
        1, window_slots(config, frame_rows(DRAFT_LENGTH, 1)), config.head_dim, dtype=torch.bfloat16, device=CUDA
    )
    slots = positions % ring.size(1)

    qr, kv = kernels.q_kv_rms_norm(q_latent[0], kv_latent[0], q_norm, kv_norm, eps)
    if fp8:
        state = torch.zeros(
            fp8_ds_mla_layout.pages(ring.size(1)), 64, fp8_ds_mla_layout.ROW_BYTES, dtype=torch.uint8, device=CUDA
        )
        query = norm_rope_insert_kernels.rope_quant_insert(q[0].clone(), kv, state, slots, positions, cos_sin, eps)
        stored = fp8_state.rows(state, slots)
    else:
        kernels.act_quant(kv[:, :-rope_dim], KV_QUANT_BLOCK, round_scale=round_scale)
        query = q[0].clone()
        kernels.qnorm_rope_kv_insert(query, kv, ring, slots, positions, cos_sin, eps)
        stored = ring.index_select(1, slots)

    def one(latent: Tensor, key_value: Tensor, heads: Tensor, position: Tensor) -> tuple[Tensor, ...]:
        freqs = rope.index_select(0, position[0])
        heads = unit_rms(heads.clone(), eps)
        kernels.rotary(heads[..., -rope_dim:], freqs)
        key_value = rms_norm(key_value, kv_norm, eps)
        kernels.rotary(key_value[..., -rope_dim:], freqs)
        kernels.act_quant(key_value[..., :-rope_dim], KV_QUANT_BLOCK, round_scale=round_scale)
        return rms_norm(latent, q_norm, eps), heads, key_value[..., :-rope_dim], key_value[..., -rope_dim:]

    turns = rope[positions].unsqueeze(0)
    scaled = q.double() * torch.rsqrt(q.double().square().mean(-1, keepdim=True) + eps)
    normed = [
        x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + eps) for x in (q_latent, kv_latent)
    ]
    kv64 = normed[1] * kv_norm.double()
    return Frame(
        batched=(qr[None], query[None], stored[..., :-rope_dim], stored[..., -rope_dim:]),
        single=alone(one, q_latent, kv_latent, q, positions[None]),
        oracle=(
            normed[0] * q_norm.double(),
            torch.cat([scaled[..., :-rope_dim], rotated64(scaled[..., -rope_dim:], turns.unsqueeze(2))], dim=-1),
            fp8_simulated64(kv64[..., :-rope_dim], round_scale),
            rotated64(kv64[..., -rope_dim:], turns),
        ),
    )


def fp8_state_attention(cell_of: Callable[[V4Config, int, torch.Generator], fp8_state.AttentionCell]) -> Case:
    """The sparse attention over an fp8 attention state (`fp8_ds_mla.attend`) in the bake-off's cell `cell_of` gives,
    against DeepSeek's computation in plain torch (`reference.sparse_attention`) one position at a time over the bf16
    values the state holds, and the formula in fp64 over those values."""

    def case(config: V4Config, rows: int, generator: torch.Generator) -> Frame:
        cell = cell_of(config, rows, generator)

        def alone_in_torch(q: Tensor, lanes: Tensor) -> tuple[Tensor]:
            return (reference.sparse_attention(q, cell.values, cell.sink, lanes, cell.scale),)

        return Frame(
            batched=(fp8_ds_mla.attend(cell.q, cell.state, cell.sink, cell.lanes, cell.scale),),
            single=alone(alone_in_torch, cell.q, cell.lanes),
            oracle=(attention64(cell.q, cell.values, cell.sink, cell.lanes, cell.scale),),
        )

    return case


def served_reads(ratio: int) -> tuple[int, ...]:
    """Each read a layer at `ratio` takes over the context V4 Flash and V4 Pro serve (`variants.keys`), narrowest
    first: at ratio 128 the plain compressor's 64, 256, 1,024 and 2,048 entries, and at ratio 4 the indexer's 1,024 to
    65,536."""
    configs = (FLASH_0731, PRO_0813)
    return tuple(
        sorted(
            {
                each.read_width
                for config in configs
                for each in keys(layer_plan(config, config.compress_ratios.index(ratio)))
            }
        )
    )


# why: the indexer's reads at the served context past its first case's 1,024 entries, up to 65,536, where the bake-offs
# ran 2,048 at most
INDEXER_READS: Final = tuple(read for read in served_reads(OVERLAP_RATIO) if read > INDEXER_ENTRIES)
CASES: Final[dict[str, Case]] = {
    "hyper-connections": hyper_connections,
    "head-collapse": head_collapse,
    "gate": gate,
    "indexer-scores": indexer_scores,
    "indexer-query": indexer_query,
    "sinkhorn-split": sinkhorn_split,
    "entry-order-attention": entry_order_attention,
    "compressor-projection": compressor_projection,
    "query-norm": query_norm,
    "frame-norms": frame_norms,
    "activation-quant": activation_quant,
    "joined-projections": joined_projections,
    "deep-gemm-projections": deep_gemm_frames,
    **{f"indexer-scores-read-{read}": partial(indexer_scores, entries=read) for read in INDEXER_READS},
    "norm-rope-insert": norm_rope_insert,
    "norm-rope-quant-insert": partial(norm_rope_insert, fp8=True),
    "norm-rope-insert-at-the-context-end": partial(norm_rope_insert, at_end=True),
    "norm-rope-quant-insert-at-the-context-end": partial(norm_rope_insert, fp8=True, at_end=True),
    **{
        f"fp8-state-attention-ratio-{ratio}": fp8_state_attention(partial(fp8_state.attention_cell, ratio=ratio))
        for ratio in (0, 4, 128)
    },
    **{
        f"fp8-state-attention-ratio-128-read-{read}": fp8_state_attention(
            partial(fp8_state.attention_cell, ratio=128, context=read * 128)
        )
        for read in served_reads(128)
    },
    "fp8-state-attention-dspark-block": fp8_state_attention(fp8_state.dspark_cell),
}


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32, as a stage runs."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


@pytest.mark.assertion("MARGIN-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("case", "config", "rows"),
    [
        pytest.param(case, config, rows, id=f"{case}-{name}-rows-{rows}")
        for case in CASES
        for name, config in (("flash", FLASH_0731), ("pro", PRO_0813))
        for rows in CASE_ROWS.get(case, ROWS)
    ],
)
def test_a_frames_batched_kernel_stays_within_four_times_the_one_position_error(
    record_testsuite_property, request, case, config, rows
):
    """Each row of each result of the case's batched call has a largest error against the fp64 oracle at most four
    times that of the same row computed alone, both floored at ERROR_FLOOR_ULPS ulps, at 1 row (decode), 4 and 6
    (K + 1 at K = 3 and 5) and 32 (a prompt chunk), the hyper-connections at 33 and 128 too, at V4 Flash's and V4
    Pro's shapes. The case run again from the same seed gives each batched result's bits and its picks (REPEAT-1).
    Each case records, per result, the largest ratio and each path's largest row error."""
    frame, again = (CASES[case](config, rows, torch.Generator(device=CUDA).manual_seed(rows)) for _ in range(2))
    single_oracle = frame.oracle if frame.single_oracle is None else frame.single_oracle
    errors = [
        (row_errors(got, want), row_errors(one, one_want))
        for got, one, want, one_want in zip(frame.batched, frame.single, frame.oracle, single_oracle, strict=True)
    ]
    ratios = [(batched / single).max().item() for batched, single in errors]
    record = {"ratios": ratios, "batched_error": [batched.max().item() for batched, _ in errors]}
    record |= {"single_error": [single.max().item() for _, single in errors]}
    # why: a test case's own properties are refused under the JUnit family the lanes write (xunit2), and the lane
    # turns that warning into an error; a property of the test suite, one per case, is not
    record_testsuite_property(f"margin-1[{request.node.callspec.id}]", json.dumps(record))
    assert max(ratios) <= KERNEL_ERROR_MULTIPLE, ratios
    outputs = zip((*again.batched, *again.picks), (*frame.batched, *frame.picks), strict=True)
    differences = [first_difference(*pair) for pair in outputs]
    assert differences == [None] * len(differences)


@pytest.mark.assertion("MARGIN-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("rows", ROWS, ids=[f"rows-{rows}" for rows in ROWS])
@pytest.mark.parametrize(("outputs", "inputs"), MIMO_FP8_SHAPES, ids=[f"{n}x{k}" for n, k in MIMO_FP8_SHAPES])
def test_mimos_dense_fp8_gemm_over_a_frame_stays_within_four_times_the_one_position_error(outputs, inputs, rows):
    """Each row of MiMo-V2's dense block-FP8 GEMM over a frame of 1, 4, 6 and 32 rows, at each of MiMo-V2.6-Pro-RL's
    FP8 projection shapes, has a largest error against the fp64 product at most four times that of the same row run
    alone, both floored at ERROR_FLOOR_ULPS ulps. A GEMM that scales a row by another row's activation scales, or reads
    another row's values, fails at 4 rows and over. The case run again from the same seed gives the frame's bits
    (REPEAT-1)."""
    frame, again = (
        mimo_fp8_gemm(outputs, inputs, rows, torch.Generator(device=CUDA).manual_seed(rows)) for _ in range(2)
    )
    (batched,), (single,), (oracle,) = frame.batched, frame.single, frame.oracle
    ratio = (row_errors(batched, oracle) / row_errors(single, oracle)).max().item()
    assert ratio <= KERNEL_ERROR_MULTIPLE, ratio
    assert first_difference(again.batched[0], batched) is None
