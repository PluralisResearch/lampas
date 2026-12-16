"""The decode variants of DeepSeek V4's layers. A layer's key at a position holds its read width and its compress flag,
computed on the host from the Python position, so that one captured graph can serve every position with that key.

A compressing layer's key carries the compress flag, `(position + 1) % ratio == 0`, beside its read width, so the
layer meets each of its widths twice, without the flag and with it. The indexer's
scoring read is rounded up to a rung. The rung is floored at `index_topk`, so a read always holds a fixed k of picks,
and clamped to the layer's entries; the layer code masks the columns past the visible count. The plain compressor's
lanes take the same rungs, floored at one block of `LANE_BLOCK` lanes, the block DeepSeek's sparse attention walks its
lanes in, since a narrower read fills as many blocks. At V4's served context of 262,144 positions a ratio-128 layer
holds 2,048 entries, and a read of every entry would walk 34 blocks at each position where 3 serve the first 8,191; a
context of 8,192 positions or fewer holds at most 64 entries a ratio-128 layer, so there it reads them all, as the tiny
ones do. A stage runs a position as one step over all its
layers (`slots.py`), so its key at a position is the key of each distinct plan among its compressing layers: every
layer of one plan meets one key at a position, and a window-only layer has one key. The CUDA backend's bound on live
graphs limits how many a process holds.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from pluralis.engine.plugins.deepseek_v4.config import OVERLAP_RATIO, V4Config

# why: the family of a stage's decode step, one position through every layer of the stage
DECODE: Final = "decode"
# why: the family of a verify chunk's step, one frame's K + 1 positions through every layer of the stage
VERIFY_CHUNK: Final = "verify-chunk"
# why: the family of a prompt chunk's step, P positions from a multiple of P through every layer of the stage, where
# the plugin runs prompt chunks wider than a verify frame
PREFILL_CHUNK: Final = "prefill-chunk"
# why: rungs four times apart, so a read spans at most four times the entries it needs and a layer meets one rung per
# factor of four in its context, and 2,048, a ratio-4 layer's entries at 8,192 positions, the context the benchmarks
# run in, so every position they reach reads what it would at a context of 8,192
RUNGS: Final = (16, 64, 256, 1024, 2048, 4096, 16384, 65536)
# units: lanes. why: DeepSeek's sparse attention walks its lanes in blocks of 64, so a plain compressor's read below
# one block walks as many blocks and saves nothing
LANE_BLOCK: Final = 64


@dataclass(frozen=True, slots=True, kw_only=True)
class LayerPlan:
    """What a layer's keys depend on. `ratio` is the layer's compress ratio, 0 for window attention only. `widest` is
    the number of entries its compressor writes over the context, `max_positions // ratio`, 0 without a compressor.
    `floor` is the narrowest read it takes, `index_topk` at the overlap ratio, `LANE_BLOCK` on a plain compressor and 0
    on a window-only layer."""

    ratio: int
    widest: int
    floor: int


@dataclass(frozen=True, slots=True, kw_only=True)
class LayerKey:
    """A layer's variant at a position. `read_width` is the number of entries its compressed lanes or its indexer's
    scores span, 0 on a window-only layer, and `compress` marks the last position of a compression window."""

    read_width: int
    compress: bool


def layer_plan(config: V4Config, layer: int) -> LayerPlan:
    """The plan of layer `layer` of `config`."""
    ratio = config.compress_ratios[layer]
    return LayerPlan(
        ratio=ratio,
        widest=config.max_positions // ratio if ratio else 0,
        floor=config.index_topk if ratio == OVERLAP_RATIO else LANE_BLOCK if ratio else 0,
    )


def read_width(visible: int, widest: int, floor: int) -> int:
    """A compressing layer's read for `visible` entries is the smallest rung at or above `max(visible, floor)`, clamped
    to `widest`, or `widest` when no rung reaches that far."""
    need = max(visible, floor)
    for rung in RUNGS:
        if rung >= need:
            return min(rung, widest)
    return widest


def key(plan: LayerPlan, position: int) -> LayerKey:
    """The key of `position` on a layer of `plan`. Its width is 0 on a window-only layer and the rung of the visible
    entries, (position + 1) // ratio, on a compressing one. The indexer's compressor shares the layer's ratio, so one
    compress flag serves both compressors of a layer."""
    if not plan.ratio:
        return LayerKey(read_width=0, compress=False)
    return LayerKey(
        read_width=read_width((position + 1) // plan.ratio, plan.widest, plan.floor),
        compress=(position + 1) % plan.ratio == 0,
    )


def keys(plan: LayerPlan) -> tuple[LayerKey, ...]:
    """Every key a layer of `plan` meets over the context, narrowest first, each width without the flag and then with
    it. A window-only layer has one key, and a compressing layer every rung from its first read up to its widest,
    twice each."""
    if not plan.ratio:
        return (LayerKey(read_width=0, compress=False),)
    first = read_width(0, plan.widest, plan.floor)
    widths = sorted({min(rung, plan.widest) for rung in RUNGS if rung >= first} | {plan.widest})
    return tuple(LayerKey(read_width=width, compress=compress) for width in widths for compress in (False, True))


type StageKey = tuple[LayerKey, ...]


def stage_plans(plans: Sequence[LayerPlan]) -> tuple[LayerPlan, ...]:
    """The distinct plans of a stage's compressing layers, in the order its layers first show them."""
    distinct: list[LayerPlan] = []
    for plan in plans:
        if plan.ratio and plan not in distinct:
            distinct.append(plan)
    return tuple(distinct)


def stage_key(plans: tuple[LayerPlan, ...], position: int) -> StageKey:
    """The key of `position` on a stage whose distinct compressing plans are `plans`, one layer key per plan."""
    return tuple(key(plan, position) for plan in plans)


def stage_keys(plans: tuple[LayerPlan, ...], positions: int) -> dict[StageKey, int]:
    """Every key a stage of the distinct plans `plans` meets over a context of `positions` positions, in the order the
    positions first meet them, each with the last position that meets it, where its reads are widest."""
    found: dict[StageKey, int] = {}
    for position in range(positions):
        found[stage_key(plans, position)] = position
    return found


def chunk_keys(plans: tuple[LayerPlan, ...], positions: int, width: int) -> dict[tuple[StageKey, ...], int]:
    """Every key a chunk of `width` consecutive positions meets on a stage of the distinct plans `plans` over a context
    of `positions` positions, each position's stage key in order, in the order the starts first meet them, each with
    the last start that meets it."""
    keys = [stage_key(plans, position) for position in range(positions)]
    return {tuple(keys[start : start + width]): start for start in range(positions - width + 1)}


@dataclass(frozen=True, slots=True, kw_only=True)
class SlotKey:
    """One graph a slot holds: its step's family, its key, each position's stage key in order, and the first position
    of the last frame that meets the key, where a warm-up runs it."""

    family: str
    key: tuple[StageKey, ...]
    start: int


def slot_keys(
    plans: tuple[LayerPlan, ...], *, positions: int, draft_length: int, prompt_chunk: int
) -> tuple[SlotKey, ...]:
    """Every key one slot of K = `draft_length` meets over a context of `positions` positions, in the order a warm-up
    captures them: each decode step's key, one position wide; with drafts, each verify chunk's, K + 1 positions wide
    from every start; and each prompt chunk's, `prompt_chunk` positions wide from each multiple of it, where the plugin
    runs prompt chunks of that width. A prompt chunk of 1 or of K + 1 positions runs the decode or verify-chunk step,
    so it adds no key. A slot holds one graph a key, so their count is the most graphs a slot holds."""
    decode = [SlotKey(family=DECODE, key=(key,), start=start) for key, start in stage_keys(plans, positions).items()]
    width = draft_length + 1
    chunks = chunk_keys(plans, positions, width).items() if draft_length else ()
    found = [*decode, *(SlotKey(family=VERIFY_CHUNK, key=key, start=start) for key, start in chunks)]
    if prompt_chunk not in {1, width}:
        keys = [stage_key(plans, position) for position in range(positions)]
        prompts: dict[tuple[StageKey, ...], int] = {}
        for start in range(0, positions - prompt_chunk + 1, prompt_chunk):
            prompts[tuple(keys[start : start + prompt_chunk])] = start
        found += [SlotKey(family=PREFILL_CHUNK, key=key, start=start) for key, start in prompts.items()]
    return tuple(found)
