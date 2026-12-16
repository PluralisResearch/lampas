"""The compressed path of DeepSeek V4's attention is the gated-pooling compressor, and the indexer that picks which
compressed entries a query reads.

Precedent: `Compressor` and `Indexer` in DeepSeek's `inference/model.py` (MIT), their decode branch, the same
operations in the same order, one position at a time. A compressor at ratio r writes each position's projected key and
gate score into its rows; on the last position of a window it pools the window (at the overlap ratio, the window before
it too, the first half of the width from the earlier window and the second half from the current one) into one
compressed entry, normalised, rotated and quantised as the reference does. The indexer's query projection runs in its
stored format (`linear.py`); the compressors' projections sum in fp32 in every format (`projections`). Changed from the
reference: the two projections run as one cuBLAS product of the bf16 rows by the stored bf16 weights, joined at load
(`weights.joined_rows`), with fp32 out, where the released-kernel bake-off measured it, as vLLM 0.33.0's V4
attention runs them (`deepseek_v4/attention.py:698-703`, `torch.mm` to fp32 over the joined weights, Apache-2.0); the
rows are indexed by position in the session's state (`state.py`) instead of a window shifted in place, so a rewind
needs no restore; the first overlap window reads the window before position 0 from rows no position has written yet,
which hold the state's fill (keys 0, scores -inf), the reference's initial rows, since neither a rewind nor a chunk,
each at most the widest frame (`state.frame_rows`), writes them before position r - 1 runs again; the indexer's top-k
orders ties by index
(`kernels.ordered_topk`). So that a captured graph replays at any position, the position is a one-element device
tensor, every row and entry is chosen from it on the device and
written by a row scatter, and whether a window closes is the host's flag. The indexer scores the number of entries its
layer's key names (`variants.py`), masks the entries past the visible count by the stage's frame index
(`frame_index.py`), takes a fixed `index_topk` picks and sends
a pick of a masked entry to -1, which the sparse attention reads as no row, so a call's shapes depend only on its key.
The visible picks come first, in the reference's order, since the order is total and a masked score sorts after every
visible one. Changed from the reference: where a call's read is at most `index_topk` entries, every visible entry is a
pick whatever the scores, so the indexer skips its query's projection, rotation and quantisation, its head weights, its
scores and its top-k, and each query reads its visible entries in entry order (`state.compressed_lanes`), in the
top-k's shape with the same -1 padding after them, which the frame index holds after the window's lanes. The sparse
attention then sums the same entries in another order
than the reference's score order, a rounding the attention's error margins hold. At the served context that is
V4 Pro's every position up to 4,098 (a read of 1,024 entries, k 1,024), and V4 Flash's only at a context of at most
2,048 positions, since its read rounds up to 1,024 entries past its k of 512. The indexer's compressor still writes
every entry, since a later position's read past k scores them. A chunk's compressors write the frame's rows at
once and then pool all its closing windows in one call, as the reference's prefill branch pools every window of a
prompt, before any query of the chunk reads them; a later position's writes land at or past every earlier position's
visible count. Left out: the reference's prefill branch over a whole prompt at once, since a prompt runs as chunks
and single positions (`model.prompt_pieces`), and the decode branch at position 0 computes what the prefill branch
computes for one token; and tensor parallelism.

On a CUDA device of the measured architecture, at the three compressor shapes V4 Flash and V4 Pro share (`FUSED`),
everything after the projections runs as two Triton launches (`kernels.compressor_kernel`): one writes the frame's rows
with the APE, and one pools, normalises, rotates, quantises and stores every window that closes in the frame, one
program a window, its rows read once, in place of 8 launches a frame where no window closes and 45 to 62 where one
does. SGLang's V4 backend fuses the same steps (`c4_v2.cuh`, `c128_v2.cuh`, `fused_norm_rope_v2.cuh`). A bake-off of
the fused kernels against the chain on the RTX PRO 6000 passed it on KERNEL-1, MARGIN-1 at both floors, COMPRESS-1,
REPEAT and DRAFTS-1 at every cell of 1, 4, 6, 32 and 128 rows, which covers every frame a stage forms
(`config.PROMPT_CHUNK_MAX`), and timed it 5 us faster a call where no window closes and 48 to 98 us faster where one
does. The CPU, another architecture and other shapes keep the chain above.
"""

import functools
import importlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.kernels import fp8_ds_mla
from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.plugins.deepseek_v4.config import FP4_BLOCK, KV_QUANT_BLOCK, OVERLAP_RATIO, V4Config
from pluralis.engine.plugins.deepseek_v4.frame_index import LayerIndex
from pluralis.engine.plugins.deepseek_v4.linear import load_linear
from pluralis.engine.plugins.deepseek_v4.norm import rms_norm
from pluralis.engine.plugins.deepseek_v4.state import CompressorState
from pluralis.engine.plugins.deepseek_v4.variants import LayerKey
from pluralis.engine.plugins.deepseek_v4.weights import (
    COMPRESSOR_PROJECTIONS,
    WeightSource,
    compressor_shapes,
    joined_rows,
)
from pluralis.engine.ports import SideStreams

# why: the name of the side stream the indexer's compressor chain runs on, apart from the attention's
INDEXER_CHAIN: Final = "indexer-compressor"
# why: the names a stage's report gives the compressors' projections and the two paths they take (`bind_projections`)
OPERATOR: Final = "compressor_projections"
BF16_PRODUCT: Final = "cublas.mm_bf16_fp32_out"
FP32_PRODUCTS: Final = "deepseek_v4.fp32_linear"
# why: the RTX PRO 6000's architecture, sm_120, the only one the bake-off measured the bf16 product on
ARCH: Final = (12, 0)
# why: the names a stage's report gives the compressors' work after the projections and the two paths it takes
# (`bind_compressors`); the fused kernels' module imports Triton, which loads only on a CUDA device
COMPRESS_OPERATOR: Final = "compressor"
FUSED_KERNEL: Final = "triton.compressor_kernel"
CHAIN: Final = "deepseek_v4.compressor_chain"
FUSED_MODULE: Final = "pluralis.engine.kernels.compressor_kernel"


@dataclass(frozen=True, slots=True)
class CompressorShape:
    """A compressor's shape as its kernels see it: its ratio, its entry's width, whether it rotates (the indexer's) and
    its entry's rotary width."""

    ratio: int
    head_dim: int
    rotate: bool
    rope_dim: int


# why: the three compressor shapes the fused kernels' bake-off ran, the same on V4 Flash 0731 and V4 Pro 0813: the
# attention's ratio-4 and ratio-128 compressors over 512-wide entries, the indexer's ratio-4 one over 128-wide entries,
# each with a 64-wide rotary part; the fused kernels' fp8 stores take 448 non-rotary values, so another shape keeps the
# chain
FUSED: Final = frozenset(
    {
        CompressorShape(ratio=4, head_dim=512, rotate=False, rope_dim=64),
        CompressorShape(ratio=128, head_dim=512, rotate=False, rope_dim=64),
        CompressorShape(ratio=4, head_dim=128, rotate=True, rope_dim=64),
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Served:
    """Where the bf16 product serves one joined shape: up to `rows` rows a frame, and past them ours, for `past`."""

    rows: int
    past: str


# why: the released-kernel bake-off on the RTX PRO 6000 ran one product over [wkv; wgate] at each joined shape
# [2 * width, dim] of V4 Flash and V4 Pro at 1, 4, 6, 32, 128 and 512 rows, and a cell serves where its bound saving is
# above 0 and every check passes at MARGIN-1's 4-ulp floor. Flash's three shapes and Pro's indexer serve at all six;
# Pro's ratio-4 and ratio-128 compressors pass to 128 rows and fail MARGIN-1 at 512, whose rows err 4.96 and 5.93 times
# ours alone against the bar of 4. Past the largest passing width a frame keeps ours, since the error grows with the
# rows and nothing between is measured
SERVED: Final[Mapping[tuple[int, int], Served]] = MappingProxyType(
    {
        (2048, 4096): Served(rows=512, past="unmeasured-rows"),
        (1024, 4096): Served(rows=512, past="unmeasured-rows"),
        (512, 4096): Served(rows=512, past="unmeasured-rows"),
        (2048, 7168): Served(rows=128, past="margin-1-fails-at-512-rows"),
        (1024, 7168): Served(rows=128, past="margin-1-fails-at-512-rows"),
        (512, 7168): Served(rows=512, past="unmeasured-rows"),
    }
)


def projections(x: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """A compressor's key and gate score projections of a frame's rows x [1, s, dim] in bf16 by its joined weight
    [2 * width, dim] in bf16 (`weights.joined_rows`), each [1, s, width] in fp32. Where the bake-off's cells
    serve (`serves`) one cuBLAS product of the bf16 rows by the bf16 weight sums in fp32, and the two are the halves of
    its columns, views whose rows the state's row scatter reads at their stride, with no copy; elsewhere ours,
    DeepSeek's two fp32 products of the rows and each half of the weight upcast to fp32. Both take the same products,
    each exact in fp32, and differ only in the order of the sums. One call over all the rows either way, those of
    every leading dim of x."""
    width = weight.size(0) // 2
    match x.device.type:
        case "cuda" if serves(x, weight):
            product = torch.mm(x.flatten(0, -2), weight.t(), out_dtype=torch.float32)
            kv, score = product.unflatten(0, x.shape[:-1]).split(width, dim=-1)
            return kv, score
        case _:
            rows = x.float()
            return F.linear(rows, weight[:width].float()), F.linear(rows, weight[width:].float())


def serves(x: Tensor, weight: Tensor) -> bool:
    """Whether the bf16 product serves the rows x [1, s, dim] by the joined weight: both in bf16, on a CUDA device of
    the measured architecture, at a shape the bake-off ran and at most the rows its cells pass at (`SERVED`), counting
    the rows of every leading dim of x, which the product takes as one."""
    served = SERVED.get((weight.size(0), weight.size(1)))
    return (
        served is not None
        and math.prod(x.shape[:-1]) <= served.rows
        and x.dtype == weight.dtype == torch.bfloat16
        and x.device.type == "cuda"
        and _measured(x.device)
    )


def bind_projections(config: V4Config, device: torch.device) -> tuple[KernelBinding, ...]:
    """The path each joined compressor shape of `config` takes on `device` (`weights.compressor_shapes`): the bf16
    product up to the rows its cells pass and ours past them, with why, or ours at every row count at a shape or on an
    architecture the bake-off didn't measure; none on the CPU, where every shape runs ours."""
    match device.type:
        case "cpu":
            return ()
        case "cuda":
            measured = _measured(device)
            return tuple(
                binding
                for shape in sorted(compressor_shapes(config))
                for binding in _bindings_on_device(shape, measured=measured)
            )
        case _:
            raise kernels.UnsupportedDeviceError("bind_projections", device)


def _bindings_on_device(shape: tuple[int, int], *, measured: bool) -> tuple[KernelBinding, ...]:
    """The paths one joined shape [2 * width, dim] takes on a CUDA device, by a frame's rows, with why ours keeps the
    rows it keeps."""
    named = f"shape={shape[0]}x{shape[1]}"
    served = SERVED.get(shape)
    if not measured or served is None:
        reason = "unmeasured-architecture" if not measured else "unmeasured-shape"
        return (KernelBinding(operator=OPERATOR, kernel=FP32_PRODUCTS, config=f"{named},{reason}"),)
    return (
        KernelBinding(operator=OPERATOR, kernel=BF16_PRODUCT, config=f"{named},rows<={served.rows}"),
        KernelBinding(operator=OPERATOR, kernel=FP32_PRODUCTS, config=f"{named},rows>{served.rows},{served.past}"),
    )


def bind_compressors(config: V4Config, device: torch.device) -> tuple[KernelBinding, ...]:
    """The path each compressor shape of `config` takes after its projections on `device`: the fused kernels where they
    serve (`FUSED`, the measured architecture, power-of-two scales, as `Compressor.fuses` rules), their module imported
    here so a device without Triton fails at load and not in a frame, and the chain with why elsewhere; none on the
    CPU, where every compressor runs the chain. Triton compiles each kernel at its first launch, which the backend's
    eager warm-up runs before it captures a step."""
    match device.type:
        case "cpu":
            return ()
        case "cuda":
            measured, rounded = _measured(device), config.scale_fmt is not None
            return tuple(
                _compressor_binding(shape, measured=measured, rounded=rounded) for shape in compressor_kinds(config)
            )
        case _:
            raise kernels.UnsupportedDeviceError("bind_compressors", device)


def compressor_kinds(config: V4Config) -> tuple[CompressorShape, ...]:
    """The shapes of the compressors `config`'s layers hold: each compressing ratio's attention compressor and, at the
    overlap ratio, the indexer's, in ratio order."""
    ratios = sorted({ratio for ratio in config.compress_ratios if ratio})
    attention = [CompressorShape(ratio, config.head_dim, False, config.rope_head_dim) for ratio in ratios]
    indexer = [
        CompressorShape(ratio, config.index_head_dim, True, config.rope_head_dim)
        for ratio in ratios
        if ratio == OVERLAP_RATIO
    ]
    return (*attention, *indexer)


def _compressor_binding(shape: CompressorShape, *, measured: bool, rounded: bool) -> KernelBinding:
    named = f"ratio={shape.ratio},head={shape.head_dim},rotate={shape.rotate}"
    if not measured:
        return KernelBinding(operator=COMPRESS_OPERATOR, kernel=CHAIN, config=f"{named},unmeasured-architecture")
    if shape not in FUSED:
        return KernelBinding(operator=COMPRESS_OPERATOR, kernel=CHAIN, config=f"{named},unmeasured-shape")
    if not rounded:
        return KernelBinding(operator=COMPRESS_OPERATOR, kernel=CHAIN, config=f"{named},unrounded-scales")
    importlib.import_module(FUSED_MODULE)
    return KernelBinding(operator=COMPRESS_OPERATOR, kernel=FUSED_KERNEL, config=named)


@functools.cache
def _measured(device: torch.device) -> bool:
    """Whether `device` has the architecture the bake-off measured the bf16 product on."""
    return torch.cuda.get_device_capability(device) == ARCH


class Compressor:
    """One compressor of a layer. Its `rotate` flag marks the indexer's, which Hadamard-rotates and fp4-simulates its
    entries where the attention's fp8-simulates their non-rotary part."""

    def __init__(
        self,
        config: V4Config,
        weights: WeightSource,
        prefix: str,
        ratio: int,
        head_dim: int,
        *,
        rotate: bool,
        rope: Tensor,
    ) -> None:
        self._ratio = ratio
        self._head_dim = head_dim
        self._overlap = ratio == OVERLAP_RATIO
        self._rotate = rotate
        self._rope = rope
        # why: a window's offsets from its first row, made once so a compression launches no kernel to build them
        self._offsets = torch.arange(ratio, device=rope.device)
        self._rope_dim = config.rope_head_dim
        self._eps = config.norm_eps
        self._round_scale = config.scale_fmt is not None
        self._ape = weights.tensor(f"{prefix}ape")
        self._weight, _ = joined_rows(weights, tuple(f"{prefix}{name}.weight" for name in COMPRESSOR_PROJECTIONS))
        self._norm = weights.tensor(f"{prefix}norm.weight")
        self._shape = CompressorShape(ratio, head_dim, rotate, config.rope_head_dim)

    def write_rows(self, x: Tensor, positions: Tensor, state: CompressorState, keys: Sequence[LayerKey]) -> None:
        """Write the rows of `positions`, [s] int64, from x [1, s, dim], then the entries of the windows that close at
        them; `keys` holds each position's key, whose `compress` is the host's flag for the last position of a window.
        The positions are consecutive positions of one session, as a stage's frames are, so the windows that close
        among them close every `ratio` rows from the first. The projections, the writes and the compressions each run
        once for all the frame's rows, so a frame's launches don't grow with its rows. A compression reads the rows of
        its window, which the frame's later rows never overwrite, since a compressor's rows hold its windows plus the
        longest frame (`state.compressor_rows`). The frame's windows pool in one call (`pool`), as DeepSeek's prefill
        branch pools a prompt's, and each entry before its quantiser is within the kernel gate of the one a write
        position by position makes, and the quantiser can carry the difference to the neighbouring code of an element
        (COMPRESS-1). Where the fused kernels serve (`fuses`), the writes and the compressions are their two launches,
        each window's entry the fp32 sum the chain takes in another order."""
        kv, score = projections(x, self._weight)
        closing = [index for index, key in enumerate(keys) if key.compress]
        # why: a frame's positions are consecutive, so its windows close every `ratio` rows from the first, and a
        # strided view picks them on the device, where a host index list would need a copy a graph capture refuses
        ends = positions[closing[0] :: self._ratio] if closing else None
        if self.fuses(x):
            self._write_fused(kv, score, positions, state, ends)
            return
        score += self._ape.index_select(0, positions % self._ratio)
        row = positions % state.kv_rows.size(1)
        kernels.scatter_rows(state.kv_rows, row, kv)
        kernels.scatter_rows(state.score_rows, row, score)
        if ends is not None:
            self._compress(ends, state, x.dtype)

    def fuses(self, x: Tensor) -> bool:
        """Whether the fused kernels write this compressor's rows and entries from the frame x [1, s, dim]: bf16 rows
        on a CUDA device of the measured architecture, at a measured shape (`FUSED`), with `act_quant`'s power-of-two
        scales, the rounding the kernels take."""
        return (
            self._shape in FUSED
            and self._round_scale
            and x.dtype == torch.bfloat16
            and x.device.type == "cuda"
            and _measured(x.device)
        )

    def _write_fused(
        self, kv: Tensor, score: Tensor, positions: Tensor, state: CompressorState, ends: Tensor | None
    ) -> None:
        """`write_rows` after the projections by the fused kernels: the rows of `positions` with the APE in one
        launch, then, where windows close at `ends`, their entries in one more, stored in the state's form: the fp8
        attention state's pages, the indexer's fp4-simulated rotated entries, or bf16 entries fp8-simulated by
        `act_quant`'s rule."""
        fused = importlib.import_module(FUSED_MODULE)
        fused.write_rows(kv, score, positions, self._ape, state.kv_rows, state.score_rows)
        if ends is None:
            return
        mode = fused.FP8_PAGES if state.fp8 else fused.FP4_ROTATED if self._rotate else fused.FP8_SIMULATED
        fused.compress(
            ends,
            state.kv_rows,
            state.score_rows,
            self._norm,
            self._rope,
            state.entries,
            ratio=self._ratio,
            rope_dim=self._rope_dim,
            eps=self._eps,
            mode=mode,
            offset=state.first_entry,
        )

    def pool(self, ends: Tensor, state: CompressorState, dtype: torch.dtype) -> Tensor:
        """The entry of each window closing at one of `ends`, [n] int64, before its quantiser, [1, n, head_dim] in
        `dtype`: the window's keys weighted by the softmax of its scores over its positions and summed in fp32, then
        normalised in `dtype`, the last `rope_head_dim` values rotated at the position the window's last `ratio` rows
        start at. One call for every window."""
        kv_window, score_window = self._window(ends, state)
        entry = (kv_window * score_window.softmax(dim=2)).sum(dim=2)
        entry = rms_norm(entry.to(dtype), self._norm, self._eps)
        kernels.rotary(entry[..., -self._rope_dim :], self._rope.index_select(0, ends + 1 - self._ratio))
        return entry

    def _compress(self, ends: Tensor, state: CompressorState, dtype: torch.dtype) -> None:
        """Write the entry of each window closing at one of `ends`, [n] int64: its pooling, quantised as the
        reference quantises it. Into an fp8 attention state the row writer quantises it as it stores it
        (`fp8_ds_mla.store_rows`), by `act_quant`'s rule."""
        entry = self.pool(ends, state, dtype)
        if state.fp8:
            fp8_ds_mla.store_rows(state.entries, ends // self._ratio, entry, offset=state.first_entry)
            return
        if self._rotate:
            entry = kernels.hadamard(entry)
            kernels.fp4_simulate(entry, FP4_BLOCK)
        else:
            kernels.act_quant(entry[..., : -self._rope_dim], KV_QUANT_BLOCK, round_scale=self._round_scale)
        kernels.scatter_rows(state.entries, ends // self._ratio, entry)

    def _window(self, ends: Tensor, state: CompressorState) -> tuple[Tensor, Tensor]:
        """The keys and scores each compression closing at one of `ends` pools, [1, n, r or 2r, head_dim], in position
        order. Before position r, the earlier window's rows wrap to the end of the rows, which no position has
        written."""
        ratio, width, rows, offsets = self._ratio, self._head_dim, state.kv_rows.size(1), self._offsets
        first = ends.unsqueeze(-1) + 1 - ratio
        current = (first + offsets) % rows
        if not self._overlap:
            return _gather(state.kv_rows, current), _gather(state.score_rows, current)
        earlier = (first - ratio + offsets) % rows
        kv_window = torch.cat(
            [_gather(state.kv_rows[..., :width], earlier), _gather(state.kv_rows[..., width:], current)], dim=2
        )
        score_window = torch.cat(
            [_gather(state.score_rows[..., :width], earlier), _gather(state.score_rows[..., width:], current)], dim=2
        )
        return kv_window, score_window


def _gather(rows: Tensor, index: Tensor) -> Tensor:
    """The rows [1, R, width] at `index`, [n, r] int64, as [1, n, r, width], in one call."""
    return rows.index_select(1, index.flatten()).unflatten(1, index.shape)


class Indexer:
    """The indexer of an overlap-ratio layer: its own rotating compressor and its top-k of the compressed entries, its
    query projection on DeepGEMM's GEMM where it serves it under `deep_gemm` (`linear.load_linear`)."""

    def __init__(self, config: V4Config, weights: WeightSource, prefix: str, rope: Tensor, *, deep_gemm: bool) -> None:
        self._heads = config.index_n_heads
        self._head_dim = config.index_head_dim
        self._topk = config.index_topk
        self._rope_dim = config.rope_head_dim
        self._softmax_scale = self._head_dim**-0.5
        self._wq_b = load_linear(config, weights, f"{prefix}wq_b", deep_gemm=deep_gemm)
        self._weights_proj = weights.tensor(f"{prefix}weights_proj.weight")
        self.compressor = Compressor(
            config, weights, f"{prefix}compressor.", OVERLAP_RATIO, config.index_head_dim, rotate=True, rope=rope
        )

    def select(
        self,
        x: Tensor,
        qr: Tensor,
        index: LayerIndex,
        state: CompressorState,
        keys: Sequence[LayerKey],
        offset: int,
        pieces: SideStreams,
    ) -> Tensor | None:
        """The kv rows of the `index_topk` compressed entries each query picks, [1, s, index_topk] int64, -1 for a pick
        that reads nothing, or None where the call's read fits in its picks, since the frame index's lanes then hold
        every visible entry in entry order after the window's (`index.lanes`).

        x [1, s, dim] is the attention's input and qr [1, s, q_lora_rank] its normalised query latent; `index` is what
        the layer reads of its frame's index (`frame_index.FrameIndex.layer`), its positions, rotary rows and mask, and
        `keys` holds each position's key on its layer. A query scores the first `read_width` entries of its key, and
        only those of windows closed at or before its position can be picked (`index.hidden`), so a stale entry past
        it, a later row's of the same chunk among them, is never read; `offset` places entry e at row `offset + e` of
        the attention's kv. The compressor chain runs beside the query's path and is joined before the first score
        reads its entries; the projections, the scores and the top-k each run once for all the frame's rows. A read of
        at most `index_topk` entries, a host integer of the keys, picks every visible entry, so the frame index gives
        no mask; that call skips the query's path, the scores and the top-k, and its compressor chain still runs and is
        joined before it returns.
        """
        pieces.spawn(INDEXER_CHAIN, partial(self.compressor.write_rows, x, index.positions, state, keys))
        if index.hidden is None:
            pieces.join(INDEXER_CHAIN)
            return None
        q = self._wq_b.forward(qr).unflatten(-1, (self._heads, self._head_dim))
        kernels.rotary(q[..., -self._rope_dim :], index.freqs)
        q = kernels.hadamard(q)
        kernels.fp4_simulate(q, FP4_BLOCK)
        weights = F.linear(x, self._weights_proj) * (self._softmax_scale * self._heads**-0.5)
        pieces.join(INDEXER_CHAIN)
        return index_picks(q, weights, state.entries, index.hidden, self._topk, offset)


def index_picks(q: Tensor, weights: Tensor, entries: Tensor, hidden: Tensor, topk: int, offset: int) -> Tensor:
    """The kv rows of the `topk` compressed entries each of a frame's queries reads, entry e at row `offset + e`, [1,
    s, topk] int64 with -1 for a pick that reads nothing, by DeepSeek's indexer score: each head's ReLU'd product of
    the query q [1, s, heads, head_dim] with the first `read` entries [1, read, head_dim], weighted by the head's
    weight [1, s, heads] and summed over the heads. `hidden` [s, read] bool marks the entries each query may not pick,
    those of windows not closed at or before its position (`frame_index.FrameIndex.write`), so an entry a later row of
    the frame wrote, or one never written, is never picked; a pick of a hidden entry is -1. One call over every row."""
    score = index_scores(q, weights, entries[:, : hidden.size(-1)])
    picks = kernels.ordered_topk(score.masked_fill(hidden, float("-inf")), topk)
    return torch.where(hidden.expand_as(score).gather(-1, picks), -1, picks + offset)


def index_scores(q: Tensor, weights: Tensor, entries: Tensor) -> Tensor:
    """DeepSeek's indexer score [1, s, entries] of each query q [1, s, heads, head_dim] against each entry [1, entries,
    head_dim]: every head's ReLU'd product weighted by that head's weight [1, s, heads], summed over the heads, in one
    call for all the rows."""
    score = torch.einsum("bshd,btd->bsht", q, entries)
    return (score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
