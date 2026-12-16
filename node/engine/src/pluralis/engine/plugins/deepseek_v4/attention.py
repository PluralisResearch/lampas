"""DeepSeek V4's attention for one position is multi-head latent attention over a window and the compressed entries.

Precedent: `Attention.forward` (its decode branch) and `precompute_freqs_cis` in DeepSeek's `inference/model.py` (MIT),
the same operations in the same order. The query comes from a low-rank latent, each head RMS-normalised and rotated;
one shared 128-wide key-value vector per position is normalised, rotated, fp8-simulated on its non-rotary part and
written into the window ring; the query attends over the last W positions and, on a compressing layer, the compressed
entries (all of them at ratio 8, the indexer's top k at ratio 4), with a learned sink per head; the output is rotated
back and projected through grouped low-rank weights. The query, key and output projections run in their stored format
(`linear.py`); `wo_a` is bf16, as convert.py leaves it, unless a CUDA stage loads it in fp8 under its switch
(`OutputLatent`). Changed from the reference: `wq_a` and `wkv`, the two projections of x, run as one GEMM over their
weights joined at load (`linear.load_joined`), with one quantisation of x; the state is the session's (`state.py`),
the window ring has W + F slots, F the widest frame (`state.frame_rows`), and the kv indices keep the reference's lane
layout (the window's lanes oldest first with -1 after them, then the compressed lanes), so the sparse attention
reduces the same values in the same order. Every tensor a layer makes is made on the device its weights and state are
on, as the reference makes them on its default device, so the rotary table's bits are that device's. The position is a
one-element device tensor, so a captured graph replays at any position. The rotary rows, the ring slots and the lanes
no score picks come from the stage's frame index (`frame_index.py`), written on the device once a frame for every layer
of a kind, and the window store is a row scatter. The plain compressor's lanes are padded with -1 to every entry of the
context and the indexer's picks to a
fixed `index_topk`, so a call's shapes depend only on the layer's key (`variants.py`). The padding follows the
reference's lanes, which keep their places. The sparse attention reads a -1 lane as no row, and a block of 64 lanes
that are all -1 rescales its running sum by 1 and adds 0, so the padding changes no bit. Left out: the reference's
prefill branch over a whole prompt (a prompt runs as chunks and single positions, `model.prompt_pieces`,
and at position 0 the decode branch computes what the prefill branch computes for one token) and tensor parallelism.
Where the indexer's read fits in its picks, its lanes come in entry order instead of score order
(`compressor.Indexer.select`), and there the sparse attention reduces the reference's values in another order.

Where vLLM's kernels serve the attention's shape on the stage's device (`kernels.norm_rope_insert_serves`, V4 Flash's
and V4 Pro's on the RTX PRO 6000), the two latents' norms, the query heads' unit RMS, both rotations and the ring write
run as vLLM v0.33.0's DeepSeek V4 attention runs them (`vllm/models/deepseek_v4/attention.py`, Apache-2.0): one Triton
launch for the two norms and, after `wq_b`, one CUDA launch for the rest, with `act_quant` on the key-value's
non-rotary dims between them (`kernels.norm_rope_insert`). Both launch with programmatic dependent launch off. The CUDA
launch reads vLLM's layout of the rotary table, which a stage builds once a rope kind (`insert_table`). On both paths
the ring write comes before the lanes and the indexer's picks, as vLLM's does (`forward`). The drafter's attention
(`drafter.DSparkAttention`) is its own class and keeps the engine's norms and rotation, and over fp8 windows writes
its rows with the row writer and reads them with the same FlashInfer kernel.

Over an fp8 attention state (`state.holds_fp8_state`, for a model `config.FP8_ATTENTION_STATE` names), the attention
runs as vLLM's runs over its `fp8_ds_mla` cache: vLLM's quantising insert takes the query and the key-value after the
norms (`norm_rope_insert.rope_quant_insert`), with no `act_quant` before it, since it quantises the row as `act_quant`
does, and the bf16-math variant of FlashInfer's sparse attention reads the state (`fp8_ds_mla.attend`), with the
same lanes. The engine's path refuses an fp8 state before the frame writes anything (`Fp8RingInsertError`), since
its scatter writes bf16 rows.
"""

import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import Final

import torch
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.kernels import fp8_ds_mla, fp8_wo_a, norm_rope_insert
from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.plugins.deepseek_v4.compressor import Compressor, Indexer
from pluralis.engine.plugins.deepseek_v4.config import KV_QUANT_BLOCK, OVERLAP_RATIO, V4Config, frame_widths
from pluralis.engine.plugins.deepseek_v4.frame_index import LayerIndex
from pluralis.engine.plugins.deepseek_v4.linear import load_joined, load_linear
from pluralis.engine.plugins.deepseek_v4.norm import rms_norm
from pluralis.engine.plugins.deepseek_v4.state import AttentionState, require
from pluralis.engine.plugins.deepseek_v4.variants import LayerKey
from pluralis.engine.plugins.deepseek_v4.weights import LATENTS, WeightSource
from pluralis.engine.ports import SideStreams

# why: a reader of a bf16 attention state, q, the rows, the sinks, the lanes and the softmax scale; no CUDA kernel
# reads one at V4's 512-wide heads on sm_120, so a comparison against the bf16 state there reads it in plain torch
type Bf16Reader = Callable[[Tensor, Tensor, Tensor, Tensor, float], Tensor]

# why: the name of the side stream the attention's compressor chain runs on, apart from the indexer's
ATTENTION_CHAIN: Final = "attention-compressor"


def rope_table(config: V4Config, *, compressed: bool, device: torch.device) -> Tensor:
    """The rotary frequencies of every position, [max_positions, rope_head_dim / 2] complex64, computed on `device`.

    A compressing layer uses YaRN, interpolating the frequencies past `original_seq_len` with a linear ramp between
    the `beta_fast` and `beta_slow` correction dims, at `compress_rope_theta`; a window-only layer uses the plain
    `rope_theta` rotation.
    """
    dim, base = config.rope_head_dim, config.compress_rope_theta if compressed else config.rope_theta
    original = config.original_seq_len if compressed else 0
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    if original > 0:

        def correction(rotations: float) -> float:
            return dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(correction(config.beta_fast)), 0)
        high: float = min(math.ceil(correction(config.beta_slow)), dim - 1)
        if low == high:
            high += 0.001
        ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / (high - low), 0, 1)
        smooth = 1 - ramp
        freqs = freqs / config.rope_factor * (1 - smooth) + freqs * smooth
    angles = torch.outer(torch.arange(config.max_positions, device=device), freqs)
    return torch.polar(torch.ones_like(angles), angles)


def insert_table(config: V4Config, rope: Tensor) -> Tensor | None:
    """The rotary table vLLM's op reads, [max_positions, rope_head_dim] fp32, each row the cosines of the position's
    pairs and then their sines, from the complex table `rope` on its device, where a V4 attention of `config`'s shape
    runs vLLM's norms, rotations and ring write there (`kernels.norm_rope_insert_serves`); None where it keeps the
    engine's path. A stage builds it once a rope kind and its layers share it, as they share `rope`."""
    shape = (config.q_lora_rank, config.n_heads, config.head_dim, config.rope_head_dim)
    if not kernels.norm_rope_insert_serves(*shape, rope.device):
        return None
    return torch.cat([rope.real, rope.imag], dim=-1).contiguous()


def output_latent(o: Tensor, wo_a: Tensor) -> Tensor:
    """o [1, s, groups, width] in bf16 through the grouped low-rank weight wo_a [groups, rank, width], [1, s, groups,
    rank], in one bf16 product over the s positions, which reads the weight once a frame (64 MB on V4 Flash)."""
    return torch.einsum("bsgd,grd->bsgr", o, wo_a)


class OutputLatent:
    """`wo_a`, the grouped low-rank output projection, in the form its weight was loaded in. A bf16 weight, as
    DeepSeek's convert.py leaves it and every CPU stage loads it, runs DeepSeek's bf16 einsum (`output_latent`). An fp8
    weight, which a CUDA stage loads with the fp8 `wo_a` switched on (`config.FP8_WO_A`), runs vLLM's and SGLang's
    form: o rounded to fp8 with one power-of-two scale per 128 values (`fp8_wo_a.quantise`), then DeepGEMM's
    einsum over the stored fp8 weight (`fp8_wo_a.einsum`), whose block scales are put into DeepGEMM's layout once,
    here."""

    def __init__(self, config: V4Config, weights: WeightSource, name: str) -> None:
        groups, rank = config.o_groups, config.o_lora_rank
        weight = weights.tensor(f"{name}.weight")
        self._weight = weight.view(groups, rank, -1)
        self._scale = (
            fp8_wo_a.weight_scales(weights.tensor(f"{name}.scale"), groups, rank)
            if weight.dtype == torch.float8_e4m3fn
            else None
        )

    def forward(self, o: Tensor) -> Tensor:
        """o [1, s, groups, width] in bf16 through the weight, [1, s, groups, rank] in bf16."""
        if self._scale is None:
            return output_latent(o, self._weight)
        values, scales = fp8_wo_a.quantise(o[0])
        return fp8_wo_a.einsum(values, scales, self._weight, self._scale).unsqueeze(0)


def bind_output_latent(config: V4Config, device: torch.device) -> tuple[KernelBinding, ...]:
    """The fp8 `wo_a`'s kernels at `config`'s shape on `device`, each run once at every row count a frame of the
    model passes through an output latent (`fp8_wo_a.bind`), the stage's frame widths (`config.frame_widths`). None on
    the CPU."""
    return fp8_wo_a.bind(
        device,
        groups=config.o_groups,
        rank=config.o_lora_rank,
        width=config.n_heads * config.head_dim // config.o_groups,
        rows=frame_widths(config),
    )


def unit_rms(q: Tensor, eps: float) -> Tensor:
    """q [1, s, heads, head_dim] scaled in place to unit RMS per head, the reference's query normalisation, one call
    for all the rows."""
    q *= torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
    return q


class Attention:
    """One layer's attention, run for one position or a verify chunk against the session's `AttentionState`, its dense
    fp8 projections on DeepGEMM's GEMM where it serves them under `deep_gemm` (`linear.load_linear`). `rope` is its
    rope kind's rotary table, which the stage's frame index gathers the layer's rotary rows from
    (`frame_index.FrameIndex`)."""

    def __init__(
        self,
        config: V4Config,
        weights: WeightSource,
        prefix: str,
        layer: int,
        rope: Tensor,
        *,
        cos_sin: Tensor | None = None,
        deep_gemm: bool,
    ) -> None:
        self._heads = config.n_heads
        self._head_dim = config.head_dim
        self._rope_dim = config.rope_head_dim
        self._groups = config.o_groups
        self._eps = config.norm_eps
        self._round_scale = config.scale_fmt is not None
        self._softmax_scale = self._head_dim**-0.5
        self._ratio = config.compress_ratios[layer]
        self.rope = rope
        self._cos_sin = cos_sin
        self._sink = weights.tensor(f"{prefix}attn_sink")
        self._latents = load_joined(config, weights, tuple(f"{prefix}{name}" for name in LATENTS), deep_gemm=deep_gemm)
        self._q_norm = weights.tensor(f"{prefix}q_norm.weight")
        self._wq_b = load_linear(config, weights, f"{prefix}wq_b", deep_gemm=deep_gemm)
        self._kv_norm = weights.tensor(f"{prefix}kv_norm.weight")
        self._wo_a = OutputLatent(config, weights, f"{prefix}wo_a")
        self._wo_b = load_linear(config, weights, f"{prefix}wo_b", deep_gemm=deep_gemm)
        self._compressor = (
            Compressor(config, weights, f"{prefix}compressor.", self._ratio, config.head_dim, rotate=False, rope=rope)
            if self._ratio
            else None
        )
        self._indexer = (
            Indexer(config, weights, f"{prefix}indexer.", rope, deep_gemm=deep_gemm)
            if self._ratio == OVERLAP_RATIO
            else None
        )

    def forward(
        self, x: Tensor, index: LayerIndex, state: AttentionState, keys: Sequence[LayerKey], pieces: SideStreams
    ) -> Tensor:
        """The attention output [1, s, dim] for x [1, s, dim] at the frame's positions, writing each position into the
        state. `index` is what the layer reads of its frame's index (`frame_index.FrameIndex.layer`): the positions, a
        [s] int64 tensor, their rotary rows, ring slots and lanes, and the indexer's mask where it scores. `keys` holds
        each position's key (`variants.key`), so every shape the call makes depends on the keys alone. One position at
        a time, a decode step, this is DeepSeek's decode branch. Over a verify chunk every projection, norm and
        reduction is one call over all the chunk's rows, each weight read once a frame. The compressor chain starts as
        soon as its input exists and joins before the sparse attention, the one reader of what it writes. Each row's
        key-value goes into the ring as soon as it's normalised and rotated, before the lanes and the indexer's picks,
        which read neither the ring nor the row (the indexer keeps its own cache, and the compressor writes the entries
        after the ring). Every position's key goes straight into the ring, with no scratch rows and no second write,
        since the ring's spare slots, one for each row of the widest frame, keep a later row off every slot an earlier
        row reads. The engine's path refuses an fp8 attention state before the compressor chain starts, so a refused
        frame writes nothing (`Fp8RingInsertError`)."""
        o = self.attended(x, index, state, keys, pieces)
        o = self._wo_a.forward(o.view(1, index.positions.size(0), self._groups, -1))
        return self._wo_b.forward(o.flatten(2))

    def attended(
        self,
        x: Tensor,
        index: LayerIndex,
        state: AttentionState,
        keys: Sequence[LayerKey],
        pieces: SideStreams,
        *,
        bf16_reader: Bf16Reader = kernels.sparse_attention,
    ) -> Tensor:
        """`forward`'s sparse attention output, each head's rotary part rotated back, before the output projections:
        the last value an fp8 state's path and the bf16 state's compute with different kernels, ahead of the fp8
        quantisers of `wo_a` and `wo_b`. It writes each position into the state as `forward` does. A bf16 state is
        read by `bf16_reader`, the engine's sparse attention unless the caller names DeepSeek's computation in plain
        torch (`kernels.reference.sparse_attention`), as a comparison at heads no CUDA kernel serves in bf16 does."""
        positions = index.positions
        if state.fp8 and self._cos_sin is None:
            raise Fp8RingInsertError(state.kv.device)
        if self._compressor is not None:
            compressor = require(state.compressor, "compressor")
            pieces.spawn(ATTENTION_CHAIN, partial(self._compressor.write_rows, x, positions, compressor, keys))
        query, key_value = self._latents.forward(x)
        if self._cos_sin is None:
            qr, q = self._query_and_insert(query, key_value, index, state)
        else:
            qr, q = self._fused_query_and_insert(query, key_value, index, state, self._cos_sin)
        lanes = index.lanes
        if self._indexer is not None:
            indexer = require(state.indexer, "indexer")
            chosen = self._indexer.select(x, qr, index, indexer, keys, state.window_slots, pieces)
            if chosen is not None:
                lanes = torch.cat([lanes, chosen.int()], dim=-1)
        if self._compressor is not None:
            pieces.join(ATTENTION_CHAIN)
        attend = fp8_ds_mla.attend if state.fp8 else bf16_reader
        o = attend(q, state.kv, self._sink, lanes, self._softmax_scale)
        kernels.rotary(o[..., -self._rope_dim :], index.freqs, inverse=True)
        return o

    def _query_and_insert(
        self, query: Tensor, key_value: Tensor, index: LayerIndex, state: AttentionState
    ) -> tuple[Tensor, Tensor]:
        """The engine's path from the latents [1, s, q_width] and [1, s, head_dim]: the normalised query latent qr
        [1, s, q_width] the indexer reads and the scaled, rotated query [1, s, heads, head_dim], with each row's
        normalised, rotated, fp8-simulated key-value written into its ring slot by the scatter. The scatter writes bf16
        rows, so `forward` refuses an fp8 attention state, whose ring takes rows only from vLLM's quantising insert,
        before this runs."""
        qr = rms_norm(query, self._q_norm, self._eps)
        q = unit_rms(self._wq_b.forward(qr).unflatten(-1, (self._heads, self._head_dim)), self._eps)
        kernels.rotary(q[..., -self._rope_dim :], index.freqs)
        kv = rms_norm(key_value, self._kv_norm, self._eps)
        kernels.rotary(kv[..., -self._rope_dim :], index.freqs)
        kernels.act_quant(kv[..., : -self._rope_dim], KV_QUANT_BLOCK, round_scale=self._round_scale)
        kernels.scatter_rows(state.kv, index.slots, kv)
        return qr, q

    def _fused_query_and_insert(
        self, query: Tensor, key_value: Tensor, index: LayerIndex, state: AttentionState, cos_sin: Tensor
    ) -> tuple[Tensor, Tensor]:
        """`_query_and_insert` by vLLM's kernels (`kernels.norm_rope_insert_serves`): one launch normalises both
        latents, the up-projection makes the query, the key-value's non-rotary dims are fp8-simulated, and one launch
        scales and rotates the query and rotates the key-value into its ring slot, the ring taken as one cache block of
        `window_slots` rows. The rotation reads `cos_sin` (`insert_table`), the same angles as `self.rope`. Over an
        fp8 state, vLLM's quantising insert scales and rotates the query into a new tensor and quantises the rotated
        key-value into its row as `act_quant` would, in one launch."""
        qr, kv = kernels.q_kv_rms_norm(query[0], key_value[0], self._q_norm, self._kv_norm, self._eps)
        qr = qr.unsqueeze(0)
        q = self._wq_b.forward(qr).view(-1, self._heads, self._head_dim)
        slots, positions = index.slots, index.positions
        if state.fp8:
            q = norm_rope_insert.rope_quant_insert(q, kv, state.kv, slots, positions, cos_sin, self._eps)
            return qr, q.unsqueeze(0)
        kernels.act_quant(kv[:, : -self._rope_dim], KV_QUANT_BLOCK, round_scale=self._round_scale)
        ring = state.kv[:, : state.window_slots]
        kernels.qnorm_rope_kv_insert(q, kv, ring, slots, positions, cos_sin, self._eps)
        return qr, q.unsqueeze(0)


class Fp8RingInsertError(RuntimeError):
    """The engine's ring insert, whose scatter writes bf16 rows, was handed an fp8 attention state. An fp8 state's ring
    takes its rows only from vLLM's quantising insert, which an attention runs when it's built with vLLM's rotary
    table (`insert_table`), as `model.attentions` builds it where vLLM's kernels serve the attention's shape on the
    stage's device. This is an invariant of the stage model, never an input."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        super().__init__(
            f"the engine's ring insert writes bf16 rows and can't write the fp8 attention state on {device}; an fp8 "
            "state's ring takes rows only from vLLM's quantising insert, so build the attention with vLLM's rotary "
            "table (attention.insert_table) where vLLM's kernels serve, or take the model out of FP8_ATTENTION_STATE"
        )
