"""MiMo-V2's attention kernel on a CUDA device against its torch arms and the same operator in float64 (MKERNEL-1), in
the gpu lane.

`kernels.mimo_attention.attend` runs its Triton launches on the GPU (the attention, and the merge of its key segments
where it splits the context) and its torch arms on the CPU over the same random operands at MiMo-V2.6-Pro-RL's shapes
(128 query heads over 8 key-value heads, 192-dim queries and keys with a 64-dim rotary embedding, 128-dim values, a
128-key window). Its results are the attention's rows, the keys and values it writes at the frame's cache rows, and
every other cache row. Each row of the first two has a largest error against the operator in float64 at most four times
the torch arm's on that row (`outside_kernel_rule`), and the other cache rows keep the bits the torch arm leaves them
with, at widths 1, 2, 4, 6, 8, 16 and 32, one on each entry of `GLOBAL_TILES` and `WINDOW_TILES` the widths 1 to 32
take. A case is a layer kind and a key count, the last row's position plus one. A frame of `rows` rows is the last rows
of a 32-row frame ending at that count, run on the cache the torch arm leaves after the 32-row frame with the frame's
own rows put back as drawn, so the earlier rows' keys are in the cache as the torch arm wrote them and the frame's rows
hold only what the kernel writes. Each row's reference is the 32-row frame's same row, which read the same bf16 keys
and values, since each row's result depends only on its own position; its oracle is the operator in float64 over the
narrower frame and that cache, so all three share operands. The torch arm runs on the CPU once a key count, for all
its widths; the kernel and the oracle run on the card, over the drawn cache with the torch arm's rows put in, and the
checks read the caches there.

The kernel splits a global layer's context, the positions before the frame's first, into `segments_for` runs of whole
`block_n` blocks, as many as fill the card's SMs, so a run's length moves by a block each time the context's blocks
pass a multiple of the segments, a split point. The global cases end at key counts on both sides of four split points
for each width's tile, at the card's own SM count (`split_points`), at 32 (a prompt chunk at position 0), at 4,097 and
at the served context, a frame ending at its last position. Every other split point leaves the runs as one of the four
does, so the cases don't grow with the served context. Then key-value head 0's key at the first and head 1's at the
last of every `PLANT_EVERY` positions, where every block and run starts and ends, are replaced by keys that score high
for the frame's last row on their kept dims, so a key dropped or read twice where two blocks or runs meet moves that
row past the bound. The window cases end on both sides of each block edge inside the window, across the ring's end and
at 4,097.
Every cache row and the fused rows' query, key and value columns are drawn, so a read of another slot, head or column
moves a row.
"""

import functools
import math
from dataclasses import dataclass
from typing import Final

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import mimo_attention
from pluralis.engine.kernels.mimo_attention import GLOBAL_TILES, MIN_BLOCK, Heads, Layer, segments_for, tile_for
from pluralis.engine.plugins.mimo_v2.attention import Rotary
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL
from pluralis.engine.plugins.mimo_v2.state import LayerCache, window_slots
from pluralis.testing.reference import first_difference, outside_kernel_rule

CPU: Final = torch.device("cpu")
CUDA: Final = torch.device("cuda", 0)
PRO: Final = MIMO_V26_PRO_RL
HEADS: Final = Heads(
    heads=PRO.num_attention_heads,
    kv_heads=PRO.num_key_value_heads,
    head_dim=PRO.head_dim,
    v_head_dim=PRO.v_head_dim,
)
GROUP: Final = HEADS.heads // HEADS.kv_heads
SCALING: Final = PRO.head_dim**-0.5
# why: one decode position, verify frames of K + 1 at K = 1, 3, 5 and 7, a prompt's last chunk of 9 to 16 positions
# and the 32-position prompt chunk, one width on each entry of both tile tables
WIDTHS: Final = (1, 2, 4, 6, 8, 16, 32)
WIDEST: Final = 32
# why: the ring of a session drafting DFlash's whole block after its anchor, the widest a stage sizes
RING: Final = window_slots(PRO, PRO.drafter.block_size - 1)
# why: one past 4,096 positions, a context whose global split leaves a part-filled last run at every width
CONTEXT: Final = 4097
# why: a sink logit that takes about a third of a full window's denominator when the scores are about N(0, 1), so a
# dropped or doubled sink moves every window row far past the bound
SINK_MEAN: Final = 5.0
# why: every block and run of a global tile starts at a multiple of its block_n, so keys at the edges of every
# PLANT_EVERY positions sit on both sides of every boundary between them
PLANT_EVERY: Final = math.gcd(*(tile.block_n for tile in GLOBAL_TILES.values()))
# why: a score far above the drawn keys', which are about N(0, 1), so a planted head's keys hold nearly all of the last
# row's weight on that head's query heads and one of them dropped or read twice moves those heads past the bound
PLANT_SCORE: Final = 12.0
# why: one head planted at the blocks' first keys and another at their last, since one head planted at both would halve
# each key's share of its weight
FIRST_KEY_HEAD: Final = 0
LAST_KEY_HEAD: Final = 1


@dataclass(frozen=True, slots=True, kw_only=True)
class Arm:
    """The torch arm over a case's 32-row frame on the CPU: its attention rows [32, heads x v_head_dim] and the keys
    [32, kv_heads, head_dim] and values [32, kv_heads, v_head_dim] it wrote at the frame's positions, all bf16."""

    attended: Tensor
    keys: Tensor
    values: Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class Operands:
    """A layer kind's drawn operands on the card: the fused QKV's 32 rows, the cache and the layer's constants."""

    fused: Tensor
    cache: LayerCache
    layer: Layer


@functools.cache
def multiprocessors() -> int:
    """The SMs of the card the lane runs on, which set the global split."""
    return torch.cuda.get_device_properties(CUDA).multi_processor_count


def split_points(rows: int) -> set[int]:
    """The contexts on both sides of four split points a frame of `rows` rows meets on a global layer, under the served
    context. The k-th sits at k x segments x block_n keys, and one key past it a run, the context's blocks over the
    segments rounded up, grows by a block. At the first two, runs first hold two blocks and then three, and the runs
    past the context's last block hold none of it; at the (segments - 2)-th and the (segments - 1)-th, the last run,
    which also holds the frame's own keys, last holds none of the context and then first holds a block of it."""
    tile = tile_for(rows, windowed=False)
    tiles = -(-rows * GROUP // max(tile.block_m, MIN_BLOCK, GROUP))
    segments = segments_for(tile, sms=multiprocessors(), pairs=HEADS.kv_heads * tiles, window=None)
    step = segments * tile.block_n
    points = {k * step + side for k in {1, 2, segments - 2, segments - 1} if k > 0 for side in (0, 1)}
    return {context for context in points if context + rows <= PRO.max_positions}


@functools.cache
def global_spans() -> tuple[int, ...]:
    """The global cases' key counts (the module docstring)."""
    counts = {WIDEST, CONTEXT, PRO.max_positions} | {
        context + rows for rows in WIDTHS for context in split_points(rows)
    }
    return tuple(sorted(span for span in counts if WIDEST <= span <= PRO.max_positions))


def window_spans() -> tuple[int, ...]:
    """The window cases' key counts: both sides of each block edge inside the window, the ring's end, 4,097."""
    edges = {edge + side for edge in range(WIDEST, PRO.sliding_window + 1, WIDEST) for side in (0, 1)}
    return tuple(sorted(edges | {RING, RING + WIDEST // 2, CONTEXT}))


@functools.cache
def drawn(windowed: bool) -> tuple[Tensor, LayerCache, Tensor | None]:
    """The fused QKV's rows [WIDEST, kv_heads x padded chunk], each chunk's padding at zero, a layer's cache with
    every row drawn (the served context on a global layer, the ring on a window layer) and a window layer's sink
    logits, all bf16 on the CPU; on a global layer the planted keys of the module docstring in place."""
    generator = torch.Generator().manual_seed(23 + windowed)
    chunk, used = PRO.padded_chunk_rows(), PRO.qkv_chunk_rows()
    fused = torch.randn(WIDEST, HEADS.kv_heads, chunk, generator=generator)
    fused[..., used:] = 0
    fused = fused.flatten(1).to(torch.bfloat16)
    slots = RING if windowed else PRO.max_positions
    keys = torch.randn(slots, HEADS.kv_heads, HEADS.head_dim, generator=generator).to(torch.bfloat16)
    values = torch.randn(slots, HEADS.kv_heads, HEADS.v_head_dim, generator=generator).to(torch.bfloat16)
    cache = LayerCache(keys=keys, values=values, ring=RING if windowed else None)
    if windowed:
        return fused, cache, (torch.randn(HEADS.heads, generator=generator) + SINK_MEAN).to(torch.bfloat16)
    keys[::PLANT_EVERY, FIRST_KEY_HEAD] = planted_key(fused[-1], FIRST_KEY_HEAD)
    keys[PLANT_EVERY - 1 :: PLANT_EVERY, LAST_KEY_HEAD] = planted_key(fused[-1], LAST_KEY_HEAD)
    return fused, cache, None


def planted_key(last: Tensor, head: int) -> Tensor:
    """A key [head_dim] in bf16 for key-value head `head`, zero on the rotary dims and along the mean direction of
    that head's query heads' kept dims in `last`, the fused row, scaled so its score q . k times SCALING averages
    PLANT_SCORE over them whatever the row's position."""
    rotary = PRO.rotary_dim
    chunk = last.double().unflatten(0, (HEADS.kv_heads, -1))[head, : GROUP * HEADS.head_dim]
    kept = chunk.unflatten(0, (GROUP, HEADS.head_dim))[:, rotary:]
    direction = F.normalize(F.normalize(kept, dim=-1).sum(0), dim=0)
    score = (kept @ direction).mean() * SCALING
    key = torch.zeros(HEADS.head_dim, dtype=torch.float64)
    key[rotary:] = direction * (PLANT_SCORE / score)
    return key.to(torch.bfloat16)


def layer_on(windowed: bool, sink: Tensor | None, device: torch.device) -> Layer:
    """The layer's constants on `device`, its rotary tables at the layer kind's base."""
    base = PRO.swa_rope_theta if windowed else PRO.rope_theta
    return Layer(
        heads=HEADS,
        rotary=Rotary(base, PRO.rotary_dim, PRO.max_positions, device).tables,
        value_scale=PRO.attention_value_scale,
        scaling=SCALING,
        window=PRO.sliding_window if windowed else None,
        sink=None if sink is None else sink.to(device),
    )


def frame_rows(cache: LayerCache, positions: Tensor) -> tuple[Tensor, Tensor]:
    """The cache's rows at `positions`, each its key beside its value, and every other row, on the cache's device."""
    slots = positions if cache.ring is None else positions % cache.ring
    others = torch.ones(len(cache.keys), dtype=torch.bool, device=cache.keys.device)
    others[slots] = False
    return (
        torch.cat((cache.keys[slots].flatten(1), cache.values[slots].flatten(1)), dim=1),
        torch.cat((cache.keys[others].flatten(1), cache.values[others].flatten(1)), dim=1),
    )


def turned_oracle(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x [n, heads, dim] in float64, its first rotary_dim turned by rotate-half at cos and sin [n, 1, rotary_dim]."""
    width = cos.shape[-1]
    first, second, kept = x[..., : width // 2], x[..., width // 2 : width], x[..., width:]
    return torch.cat((x[..., :width] * cos + torch.cat((-second, first), dim=-1) * sin, kept), dim=-1)


def oracle(fused: Tensor, positions: Tensor, cache: LayerCache, layer: Layer) -> tuple[Tensor, Tensor]:
    """The operator in float64 on a frame: the frame's queries and keys turned and its values scaled with no
    rounding, the context's keys and values as `cache` holds them; the attention [n, heads x v_head_dim] and the
    frame's keys beside its values [n, kv_heads x (head_dim + v_head_dim)], on the inputs' device."""
    cos, sin = (table[positions, None].double() for table in layer.rotary)
    chunks = fused.double().unflatten(-1, (HEADS.kv_heads, -1))[..., : PRO.qkv_chunk_rows()]
    queries, keys, values = chunks.split((GROUP * HEADS.head_dim, HEADS.head_dim, HEADS.v_head_dim), dim=-1)
    queries = turned_oracle(queries.reshape(len(positions), HEADS.heads, HEADS.head_dim), cos, sin)
    keys, values = turned_oracle(keys, cos, sin), values * PRO.attention_value_scale
    window, first, last = layer.window, int(positions[0]), int(positions[-1])
    lowest = 0 if window is None else max(0, first - window + 1)
    context = torch.arange(lowest, first, device=positions.device)
    slots = context if cache.ring is None else context % cache.ring
    all_keys = torch.cat((cache.keys[slots].double(), keys))
    all_values = torch.cat((cache.values[slots].double(), values))
    read = torch.arange(lowest, last + 1, device=positions.device)
    visible = read[None, :] <= positions[:, None]
    if window is not None:
        visible &= read[None, :] > positions[:, None] - window
    grouped = queries.unflatten(1, (HEADS.kv_heads, GROUP))
    scores = torch.einsum("nkgd,lkd->nkgl", grouped, all_keys).flatten(1, 2) * SCALING
    scores = scores.masked_fill(~visible[:, None, :], -math.inf)
    if layer.sink is not None:
        scores = torch.cat((scores, layer.sink.double()[None, :, None].expand(len(positions), -1, 1)), dim=-1)
    weights = F.softmax(scores, dim=-1)[..., : len(read)].unflatten(1, (HEADS.kv_heads, GROUP))
    attended = torch.einsum("nkgl,lkv->nkgv", weights, all_values).flatten(1)
    return attended, torch.cat((keys.flatten(1), values.flatten(1)), dim=1)


CASES: Final[dict[str, tuple[bool, int]]] = {
    **{f"global-{span}-keys": (False, span) for span in global_spans()},
    **{f"window-{span}-keys": (True, span) for span in window_spans()},
}


@functools.cache
def torch_arm(windowed: bool, span: int) -> Arm:
    """`attend` on the CPU over the 32-row frame ending at position `span` - 1 on a copy of the drawn cache, once a
    process for all of a case's widths."""
    positions = torch.arange(span - WIDEST, span)
    fused, start, sink = drawn(windowed)
    after = LayerCache(keys=start.keys.clone(), values=start.values.clone(), ring=start.ring)
    attended = mimo_attention.attend(fused, positions, after, layer_on(windowed, sink, CPU))
    slots = positions if after.ring is None else positions % after.ring
    return Arm(attended=attended, keys=after.keys[slots], values=after.values[slots])


def cache_before(card: Operands, arm: Arm, frame: Tensor) -> LayerCache:
    """The cache a frame at positions `frame` reads, on the card: the drawn cache with the torch arm's keys and values
    at the 32-row frame's positions before `frame`'s first, and `frame`'s own rows as drawn, so a skipped write
    fails."""
    earlier = WIDEST - len(frame)
    written = torch.arange(int(frame[0]) - earlier, int(frame[0]), device=frame.device)
    slots = written if card.cache.ring is None else written % card.cache.ring
    keys, values = card.cache.keys.clone(), card.cache.values.clone()
    keys[slots], values[slots] = arm.keys[:earlier].to(frame.device), arm.values[:earlier].to(frame.device)
    return LayerCache(keys=keys, values=values, ring=card.cache.ring)


def run(card: Operands, before: LayerCache, frame: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """`attend` on the card over the frame at positions `frame` on a fresh copy of `before`: its attention rows, the
    cache rows it wrote at the frame and every other cache row."""
    cache = LayerCache(keys=before.keys.clone(), values=before.values.clone(), ring=before.ring)
    attended = mimo_attention.attend(card.fused[-len(frame) :], frame, cache, card.layer)
    return (attended, *frame_rows(cache, frame))


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32, as a stage runs."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


@pytest.fixture(scope="module")
def on_card() -> dict[bool, Operands]:
    """Each layer kind's drawn operands on the card, held for the module's cases."""
    operands: dict[bool, Operands] = {}
    for windowed in (False, True):
        fused, start, sink = drawn(windowed)
        cache = LayerCache(keys=start.keys.to(CUDA), values=start.values.to(CUDA), ring=start.ring)
        operands[windowed] = Operands(fused=fused.to(CUDA), cache=cache, layer=layer_on(windowed, sink, CUDA))
    return operands


@pytest.mark.assertion("MKERNEL-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("rows", WIDTHS, ids=[f"rows-{rows}" for rows in WIDTHS])
@pytest.mark.parametrize("name", list(CASES), ids=list(CASES))
def test_mimo_attention_kernel_stays_within_four_times_its_torch_arms_error(name, rows, on_card):
    """Each row of the kernel's attention and of the cache rows it writes, over a frame of `rows` rows, has a largest
    error against the operator in float64 at most four times the torch arm's on the same row, and every other cache row
    keeps the torch arm's bits. A kernel that drops or repeats a key where two blocks or runs meet, reads a key past
    its row's position or outside its window, reads another slot of the ring, pairs a query head with another key-value
    head, drops or doubles the sink, turns another dimension, scales the values otherwise, skips a frame row's write,
    or writes another cache row, or one row more, fails; a kernel rounding its scores, its weights or its runs' sums
    otherwise than the torch arm stays inside the bound. A second call on a fresh copy of the cache gives the same bits
    (REPEAT-1)."""
    windowed, span = CASES[name]
    arm, card = torch_arm(windowed, span), on_card[windowed]
    frame = torch.arange(span - rows, span, device=CUDA)
    before = cache_before(card, arm, frame)
    first, second = (run(card, before, frame) for _ in range(2))
    # why: earlier frame rows are context to a narrower frame, read as the torch arm rounded them into the cache
    truth, truth_written = (each.cpu() for each in oracle(card.fused[-rows:], frame, before, card.layer))
    written = torch.cat((arm.keys[-rows:].flatten(1), arm.values[-rows:].flatten(1)), dim=1)
    verdicts = [
        outside_kernel_rule(first[0].cpu(), arm.attended[-rows:], truth),
        outside_kernel_rule(first[1].cpu(), written, truth_written),
        first_difference(first[2], frame_rows(before, frame)[1]),
    ]
    assert verdicts == [None, None, None]
    differences = [first_difference(*pair) for pair in zip(second, first, strict=True)]
    assert differences == [None, None, None]
