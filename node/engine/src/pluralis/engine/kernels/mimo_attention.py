"""MiMo-V2's attention operator on either device (`attend`): the rotary embedding of a frame's queries and keys, the
frame's keys and values written into a layer's cache, and grouped-query attention of the frame's rows over that cache,
a window layer's with its sink logits. On a CUDA device one launch of the Triton kernel in `triton_mimo_attention` does
all of it, and a second merges the key segments where the first split the context; on the CPU the same operations run
in torch, each step as Xiaomi's `MiMoV2Attention` computes it in bf16, the kernels' reference in the gpu lane
(MKERNEL-1).

The launch. A frame's rows run through the kernel at once. Its grid is (key-value head, tile of packed rows,
segment): a tile packs every query head of one key-value head for consecutive rows, up to its `Tile.block_m` packed
rows, so the tile reads each key and value once for all of them; MiMo-V2.6-Pro-RL's 16 query heads a key-value head
make one row 16 packed rows. A global layer's frame of one row reads every key of the context for 128 query heads,
21 MB at 4,096 positions, so it runs on 8 tiles, one a key-value head, and only a split of the keys puts a program on
every SM: the launcher sets the segment count from the card's SM count and the frame's tiles (`segments_for`), and
each program reads the frame's first position on the device and takes its run of the context, so one CUDA graph
captured at a width serves every context. A window layer's context is at most the window less one key, so its split
stops at the window's blocks. A split launch's programs each write their segment's fp32 sums, and the merge's launch
reads them back, one program a row, query head and `triton_mimo_attention.MERGE_DIMS` value dims, so the merge's reads
run on every SM: on a 188-SM card a frame of one row splits into 23 segments, and its merge reads 1.5 MB of sums from
L2 in 12 KB a query head, where one program a key-value head would read 188 KB on one SM.

Precedent: vLLM's unified Triton attention (`vllm/v1/attention/ops/triton_unified_attention.py`, Apache-2.0), which
packs a key-value head's query heads into a program's rows and, in its 3D form, splits the keys into segments, merged
there by a second kernel, as here. Changed from it: the rotary embedding and the cache write in the attention's
prologue, which vLLM runs as kernels of their own, MiMo's 192-dim queries and keys as a turned part of
`rotary_dim` and a kept part, and a window layer's key at its position modulo the ring (`state.window_slots` in the
plugin). The tiles follow a table by width (`GLOBAL_TILES`, `WINDOW_TILES`). Every row's bound is its own position,
read in the kernel, so DFlash's non-causal block can bound its rows by the block's end instead.
"""

import functools
import importlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType, ModuleType
from typing import Final, Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.kernels import UnsupportedDeviceError
from pluralis.engine.kernels.binding import KernelBinding, KernelMismatchError

TRITON_MODULE: Final = "pluralis.engine.kernels.triton_mimo_attention"
BF16: Final = torch.bfloat16
F32: Final = torch.float32
# why: tl.dot's smallest tile edge
MIN_BLOCK: Final = 16
# why: a merge program holds a row's segment sums of MERGE_DIMS value dims in registers, [segments, 32] fp32, so the
# split stops where one warp's would pass 64 registers a thread
MAX_SEGMENTS: Final = 64
# why: a merge program's sums are at most [64, 32] fp32, 64 registers a thread of one warp, and a frame of one row
# already has 4 programs a query head
MERGE_WARPS: Final = 1


class KeyValueCache(Protocol):
    """One attention layer's keys [rows, key-value heads, head_dim] and values [rows, key-value heads, v_head_dim] in
    bf16: a global layer's position at its row, a window layer's at its position modulo `ring`."""

    @property
    def keys(self) -> Tensor: ...

    @property
    def values(self) -> Tensor: ...

    @property
    def ring(self) -> int | None: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class Heads:
    """A layer's `heads` query heads over `kv_heads` key-value heads, query head h reading key-value head
    h // (heads / kv_heads); queries and keys of `head_dim`, values of `v_head_dim`."""

    heads: int
    kv_heads: int
    head_dim: int
    v_head_dim: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Layer:
    """One attention layer's constants: its `heads`, the rotary embedding's cos and sin tables [context, rotary_dim]
    in bf16, the values' scale, the scores' scale, and on a window layer its `window` and its sink logits [heads] in
    bf16."""

    heads: Heads
    rotary: tuple[Tensor, Tensor]
    value_scale: float
    scaling: float
    window: int | None
    sink: Tensor | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Tile:
    """How the kernel cuts a frame of one width: at most `block_m` packed rows a program (a power of two, at least
    MIN_BLOCK), `block_n` keys a step of its loop, the context split into as many segments as put `fill` programs on
    each SM (`segments_for`, at least one, so a `fill` of 0 runs the context as one segment), and the program's `warps`
    and pipeline `stages`. A step holds `block_n` keys of
    head_dim and values of v_head_dim in bf16 a stage, 640 bytes a key at MiMo's 192 and 128, under SM120's 99 KiB
    of shared memory a block."""

    block_m: int
    block_n: int
    fill: int
    warps: int
    stages: int


# why: each width's tile is the one a sweep on an RTX PRO 6000 S timed fastest: the least time a call summed over a
# 4,096- and an 8,192-position context, among the tiles that build within sm_120's 99 KiB of shared memory and pass
# KERNEL-1. The global table is the sweep run with the merge in its own launch (298 tiles at fills 1 to 4), since the
# merge no longer limits the segments; a tile narrower than a width's packed rows runs several programs a key-value
# head
GLOBAL_TILES: Final[Mapping[int, Tile]] = MappingProxyType(
    {
        1: Tile(block_m=16, block_n=32, fill=1, warps=4, stages=2),
        2: Tile(block_m=16, block_n=32, fill=1, warps=4, stages=3),
        4: Tile(block_m=16, block_n=64, fill=1, warps=4, stages=3),
        8: Tile(block_m=32, block_n=64, fill=1, warps=4, stages=3),
        16: Tile(block_m=128, block_n=32, fill=1, warps=8, stages=3),
        32: Tile(block_m=128, block_n=32, fill=1, warps=8, stages=3),
    }
)
# why: as above, from the one-launch sweep's 384 tiles; every width's fastest window tile runs one segment (fill 0),
# so a window layer needs no split
WINDOW_TILES: Final[Mapping[int, Tile]] = MappingProxyType(
    {
        1: Tile(block_m=16, block_n=32, fill=0, warps=4, stages=3),
        2: Tile(block_m=16, block_n=64, fill=0, warps=4, stages=3),
        4: Tile(block_m=16, block_n=64, fill=0, warps=4, stages=3),
        8: Tile(block_m=16, block_n=64, fill=0, warps=4, stages=3),
        16: Tile(block_m=32, block_n=64, fill=0, warps=4, stages=2),
        32: Tile(block_m=32, block_n=64, fill=0, warps=4, stages=2),
    }
)
# why: the widest width the tables name; a wider frame takes its tile, with more tiles of packed rows
WIDEST_TILE: Final = max(GLOBAL_TILES)


@functools.cache
def _kernels() -> ModuleType:
    """`triton_mimo_attention`, imported at the first call on a CUDA device or at bind."""
    return importlib.import_module(TRITON_MODULE)


def tile_for(rows: int, *, windowed: bool) -> Tile:
    """The tile a frame of `rows` rows runs on a window layer when `windowed`, on a global layer otherwise."""
    tiles = WINDOW_TILES if windowed else GLOBAL_TILES
    return tiles[min(1 << (rows - 1).bit_length(), WIDEST_TILE)]


def segments_for(tile: Tile, *, sms: int, pairs: int, window: int | None) -> int:
    """The segments a frame's context splits into on a card of `sms` SMs, for `pairs` (key-value head, tile) pairs:
    enough that every SM holds `tile.fill` programs, at least 1, at most MAX_SEGMENTS, and on a window layer at most
    the blocks of the window's context, whose keys are the window less one."""
    most = MAX_SEGMENTS if window is None else -(-(window - 1) // tile.block_n)
    return max(1, min(tile.fill * sms // pairs, most))


def attend(fused: Tensor, positions: Tensor, cache: KeyValueCache, layer: Layer) -> Tensor:
    """`fused` [n, kv_heads x chunk] in bf16, the fused QKV's rows, each key-value head's chunk of chunk columns its
    query heads, its key and its value, then zero padding; `positions` [n] int64 on `fused`'s device, consecutive and
    ascending. Turns the first rotary_dim of each query and key head by rotate-half at its row's position (each
    product and their sum rounded to bf16) and writes each row's turned key, and its value times `layer.value_scale`
    rounded to bf16, into `cache` at the row's position. Returns [n, heads x v_head_dim] in bf16: each row's softmax
    over the keys at or before its position, the last `layer.window` of them on a window layer, of the scores q . k
    times `layer.scaling`, with the head's sink logit in the denominator when given, times the values."""
    match fused.device.type:
        case "cuda":
            return _attend_on_device(fused, positions, cache, layer, _multiprocessors_on_device(fused.device))
        case "cpu":
            queries = _rope_kv_in_torch(fused, positions, cache, layer)
            return _attention_in_torch(queries, positions, cache, layer)
        case _:
            raise UnsupportedDeviceError("mimo_attention.attend", fused.device)


def _slots(positions: Tensor, ring: int | None) -> Tensor:
    """The cache rows that hold `positions`."""
    return positions if ring is None else positions % ring


def _turned(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x [n, heads, dim] with its first rotary_dim turned by rotate-half at each row's cos and sin
    [n, 1, rotary_dim]."""
    width = cos.shape[-1]
    rotated, kept = x[..., :width], x[..., width:]
    first, second = rotated[..., : width // 2], rotated[..., width // 2 :]
    return torch.cat((rotated * cos + torch.cat((-second, first), dim=-1) * sin, kept), dim=-1)


def _rope_kv_in_torch(fused: Tensor, positions: Tensor, cache: KeyValueCache, layer: Layer) -> Tensor:
    """The rotary embedding and the cache write in torch, Xiaomi's `MiMoV2Attention` in bf16: the turned queries
    [n, heads, head_dim]."""
    heads = layer.heads
    count, group = fused.shape[0], heads.heads // heads.kv_heads
    widths = [group * heads.head_dim, heads.head_dim, heads.v_head_dim]
    chunks = fused.unflatten(-1, (heads.kv_heads, -1))[..., : sum(widths)]
    queries, keys, values = chunks.split(widths, dim=-1)
    cos, sin = (table[positions, None] for table in layer.rotary)
    slots = _slots(positions, cache.ring)
    cache.keys[slots] = _turned(keys, cos, sin)
    cache.values[slots] = values * layer.value_scale
    return _turned(queries.reshape(count, heads.heads, heads.head_dim), cos, sin)


def _attention_in_torch(queries: Tensor, positions: Tensor, cache: KeyValueCache, layer: Layer) -> Tensor:
    """The attention in torch, Xiaomi's `eager_attention_forward` in bf16: bf16 scores less their row's largest, the
    softmax in fp32 rounded to bf16, then the sink's column dropped."""
    window, sink = layer.window, layer.sink
    count, group = queries.shape[0], queries.shape[1] // cache.keys.shape[1]
    first, last = int(positions[0]), int(positions[-1])
    lowest = 0 if window is None else max(0, first - window + 1)
    read = torch.arange(lowest, last + 1, device=queries.device)
    visible = read[None, :] <= positions[:, None]
    if window is not None:
        visible &= read[None, :] > positions[:, None] - window
    slots = _slots(read, cache.ring)
    keys = cache.keys[slots].repeat_interleave(group, dim=1).permute(1, 2, 0)
    values = cache.values[slots].repeat_interleave(group, dim=1).transpose(0, 1)
    scores = torch.matmul(queries.transpose(0, 1), keys) * layer.scaling
    scores = scores.masked_fill(~visible, -math.inf)
    if sink is not None:
        scores = torch.cat([scores, sink.view(-1, 1, 1).expand(-1, count, 1)], dim=-1)
    scores = scores - scores.amax(dim=-1, keepdim=True)
    weights = F.softmax(scores, dim=-1, dtype=F32).to(BF16)
    if sink is not None:
        weights = weights[..., :-1]
    return torch.matmul(weights, values).transpose(0, 1).reshape(count, -1)


def _attend_on_device(fused: Tensor, positions: Tensor, cache: KeyValueCache, layer: Layer, sms: int) -> Tensor:
    """`attend` on a card of `sms` SMs: one launch of the attention kernel over (key-value head, tile of packed rows,
    segment), then, where it splits the context, a second of the merge kernel over (frame row, query head, block of
    MERGE_DIMS value dims)."""
    heads, window, sink = layer.heads, layer.window, layer.sink
    cos, sin = layer.rotary
    count, group = fused.shape[0], heads.heads // heads.kv_heads
    tile = tile_for(count, windowed=window is not None)
    block_m = max(tile.block_m, MIN_BLOCK, group)
    tiles = -(-count * group // block_m)
    segments = segments_for(tile, sms=sms, pairs=heads.kv_heads * tiles, window=window)
    out = torch.empty(count, heads.heads, heads.v_head_dim, dtype=BF16, device=fused.device)
    split = segments > 1
    entries = count * heads.heads * segments
    partial = torch.empty(entries, heads.v_head_dim, dtype=F32, device=fused.device) if split else out
    stats = torch.empty(entries, 2, dtype=F32, device=fused.device) if split else out
    kernels = _kernels()
    logits = out if sink is None else sink
    kernels.attend_kernel[(heads.kv_heads, tiles, segments)](
        fused,
        cos,
        sin,
        positions,
        cache.keys,
        cache.values,
        logits,
        out,
        partial,
        stats,
        count,
        fused.stride(0),
        cos.stride(0),
        cache.keys.stride(0),
        cache.values.stride(0),
        layer.value_scale,
        layer.scaling * math.log2(math.e),
        0 if window is None else window,
        0 if cache.ring is None else cache.ring,
        HEADS=heads.heads,
        GROUP=group,
        HEAD_DIM=heads.head_dim,
        V_HEAD_DIM=heads.v_head_dim,
        ROTARY=cos.shape[-1],
        CHUNK=fused.shape[1] // heads.kv_heads,
        BLOCK_M=block_m,
        BLOCK_N=tile.block_n,
        SEGMENTS=segments,
        WINDOWED=window is not None,
        WRAP=cache.ring is not None,
        HAS_SINK=sink is not None,
        num_warps=tile.warps,
        num_stages=tile.stages,
    )
    if split:
        kernels.merge_kernel[(count, heads.heads, heads.v_head_dim // kernels.MERGE_DIMS.value)](
            partial,
            stats,
            logits,
            out,
            HEADS=heads.heads,
            V_HEAD_DIM=heads.v_head_dim,
            SEGMENTS=segments,
            SEGMENTS_POW2=_power_of_two(segments),
            HAS_SINK=sink is not None,
            num_warps=MERGE_WARPS,
        )
    return out.view(count, heads.heads * heads.v_head_dim)


@functools.cache
def _multiprocessors_on_device(device: torch.device) -> int:
    """The SMs of the CUDA card `device`."""
    return torch.cuda.get_device_properties(device).multi_processor_count


def _power_of_two(n: int) -> int:
    """The least power of two at or above `n`."""
    return 1 << (n - 1).bit_length()


def unserved(heads: Heads, *, merge_dims: int) -> str | None:
    """Why the Triton kernel can't serve a layer of `heads`, in one line, or None when it can. It packs a key-value
    head's query heads into tiles of a power of two rows, so each key-value head takes a power of two of them, and a
    split launch merges the values `merge_dims` dims at a time, so they hold a power of two of at least that."""
    group, left = divmod(heads.heads, heads.kv_heads)
    if left or group < 1 or group & (group - 1):
        return (
            f"{heads.heads} query heads over {heads.kv_heads} key-value heads aren't a power of two a key-value head, "
            "as the attention kernel's tiles pack them"
        )
    values = heads.v_head_dim
    if values < merge_dims or values & (values - 1):
        return (
            f"values of {values} dims aren't a power of two of at least {merge_dims}, as the attention's merge reads"
        )
    return None


def bindings(heads: Heads, device: torch.device) -> tuple[KernelBinding, ...]:
    """Load the attention's Triton kernels for `device` and name each: none on the CPU. Each builds at its first launch
    of a width, which a stage's warm-up runs (`StageModel.warm`), and the attention's tile at each width is fixed in
    code. A layer of `heads` the kernels can't serve (`unserved`) is refused as `KernelMismatchError`."""
    match device.type:
        case "cpu":
            return ()
        case "cuda":
            refusal = unserved(heads, merge_dims=_kernels().MERGE_DIMS.value)
            if refusal is not None:
                raise KernelMismatchError(refusal)
            return tuple(
                KernelBinding(operator="mimo_attention.attend", kernel=f"triton_mimo_attention.{kernel}", config="")
                for kernel in ("attend_kernel", "merge_kernel")
            )
        case _:
            raise UnsupportedDeviceError("mimo_attention.bindings", device)
