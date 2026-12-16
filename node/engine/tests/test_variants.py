"""The keys of DeepSeek V4's decode variants (GRAPH-4), at the tiny configuration and at V4 Flash's numbers, and the
bound on each stage's graphs the plugin derives from them (GRAPH-8).

Every position of the context meets exactly the keys a layer's enumeration lists, the keys at the rung crossings and
the compression boundaries are the hand-derived ones, and a stage's keys, which the CUDA backend captures at load, one
step each, are the hand-derived ones with the last position that meets each, where the step is warmed. V4 Flash's
numbers are those of its attention at a context of 8,192 positions and at its served 262,144, compress ratios 4 and 128
and `index_topk` 512, from `inference/config.json` at revision 7872f01b of `deepseek-ai/DeepSeek-V4-Flash-0731`.
An indexer layer holds 8,192 / 4 = 2,048 entries at 8,192 and 65,536 at 262,144, and a plain compressor 64 and 2,048.
Its first rung crossing is at position 4,099, past every position a tiny-model test runs, and its plain compressor's
at 8,319, past every position of a context of 8,192."""

import pytest

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, QWEN_TINY, ring_model
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.plugins.deepseek_v4.variants import (
    LayerKey,
    LayerPlan,
    key,
    keys,
    layer_plan,
    stage_keys,
    stage_plans,
)
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID
from pluralis.engine.plugins.registry import model_plugin
from pluralis.testing.manifests import RingStage, manifest

FLASH_POSITIONS = 8192
FLASH_INDEXER = LayerPlan(ratio=4, widest=2048, floor=512)
FLASH_PLAIN = LayerPlan(ratio=128, widest=64, floor=64)
SERVED_POSITIONS = 262_144
SERVED_INDEXER = LayerPlan(ratio=4, widest=65_536, floor=512)
SERVED_PLAIN = LayerPlan(ratio=128, widest=2_048, floor=64)
# why: the tiny model's layers 0, 2 and 3 have ratios 0, 4 and 8, one of each kind
TINY_WINDOW, TINY_INDEXER, TINY_PLAIN = layer_plan(TINY, 0), layer_plan(TINY, 2), layer_plan(TINY, 3)


@pytest.mark.unit
@pytest.mark.assertion("GRAPH-4")
@pytest.mark.parametrize(
    ("plan", "positions"),
    [
        pytest.param(TINY_WINDOW, TINY.max_positions, id="tiny-window-only"),
        pytest.param(TINY_INDEXER, TINY.max_positions, id="tiny-indexer"),
        pytest.param(TINY_PLAIN, TINY.max_positions, id="tiny-plain-compressor"),
        pytest.param(FLASH_INDEXER, FLASH_POSITIONS, id="flash-indexer"),
        pytest.param(FLASH_PLAIN, FLASH_POSITIONS, id="flash-plain-compressor"),
        pytest.param(SERVED_INDEXER, SERVED_POSITIONS, id="flash-indexer-at-262144"),
        pytest.param(SERVED_PLAIN, SERVED_POSITIONS, id="flash-plain-compressor-at-262144"),
    ],
)
def test_every_position_meets_exactly_the_keys_the_load_enumerates(plan, positions):
    """The keys the positions of the context meet are the keys the enumeration lists, no more and no fewer. A key a
    position meets that the enumeration lacks has no graph captured at load, so a real stage stops mid-decode there,
    and an enumerated key that no position meets is a graph captured for nothing, counted against the graph bound."""
    assert {key(plan, position) for position in range(positions)} == set(keys(plan))


@pytest.mark.unit
@pytest.mark.assertion("GRAPH-4")
@pytest.mark.parametrize(
    ("plan", "position", "expected"),
    [
        pytest.param(TINY_WINDOW, 100, LayerKey(read_width=0, compress=False), id="tiny-window-only-at-100"),
        pytest.param(TINY_INDEXER, 63, LayerKey(read_width=16, compress=True), id="tiny-indexer-at-63"),
        pytest.param(TINY_INDEXER, 66, LayerKey(read_width=16, compress=False), id="tiny-indexer-at-66"),
        pytest.param(TINY_INDEXER, 67, LayerKey(read_width=64, compress=True), id="tiny-indexer-at-67"),
        pytest.param(TINY_PLAIN, 4, LayerKey(read_width=32, compress=False), id="tiny-plain-at-4"),
        pytest.param(TINY_PLAIN, 7, LayerKey(read_width=32, compress=True), id="tiny-plain-at-7"),
        pytest.param(FLASH_INDEXER, 0, LayerKey(read_width=1024, compress=False), id="flash-indexer-at-0"),
        pytest.param(FLASH_INDEXER, 2051, LayerKey(read_width=1024, compress=True), id="flash-indexer-at-2051"),
        pytest.param(FLASH_INDEXER, 4098, LayerKey(read_width=1024, compress=False), id="flash-indexer-at-4098"),
        pytest.param(FLASH_INDEXER, 4099, LayerKey(read_width=2048, compress=True), id="flash-indexer-at-4099"),
        pytest.param(FLASH_PLAIN, 127, LayerKey(read_width=64, compress=True), id="flash-plain-at-127"),
        pytest.param(FLASH_PLAIN, 128, LayerKey(read_width=64, compress=False), id="flash-plain-at-128"),
        pytest.param(FLASH_PLAIN, 639, LayerKey(read_width=64, compress=True), id="flash-plain-at-639"),
        pytest.param(SERVED_INDEXER, 4099, LayerKey(read_width=2048, compress=True), id="served-indexer-at-4099"),
        pytest.param(SERVED_INDEXER, 8194, LayerKey(read_width=2048, compress=False), id="served-indexer-at-8194"),
        pytest.param(SERVED_INDEXER, 8195, LayerKey(read_width=4096, compress=True), id="served-indexer-at-8195"),
        pytest.param(SERVED_PLAIN, 8191, LayerKey(read_width=64, compress=True), id="served-plain-at-8191"),
        pytest.param(SERVED_PLAIN, 8318, LayerKey(read_width=64, compress=False), id="served-plain-at-8318"),
        pytest.param(SERVED_PLAIN, 8319, LayerKey(read_width=256, compress=True), id="served-plain-at-8319"),
        pytest.param(SERVED_PLAIN, 262143, LayerKey(read_width=2048, compress=True), id="served-plain-at-262143"),
    ],
)
def test_the_key_at_each_rung_crossing_and_compression_boundary_is_the_hand_derived_one(plan, position, expected):
    """Each position's key is derived by hand. The indexer reads the smallest rung at or above its visible entries,
    (position + 1) // 4, floored at `index_topk` and clamped to its entries, and a compression closes where (position
    + 1) % ratio is 0. A rung taken past an exact fit (4,098 sees 1,024 entries), a read narrower than `index_topk`
    picks (position 0 on V4 Flash), a rung past the entries (4,099), a visible count off by one (67) or a compress flag
    off by one (63, 127) each gives a graph of the wrong shape, which replays other rows. At the served context the
    indexer reads the rung of 2,048 from 4,099 to 8,194, as a context of 8,192 reads its 2,048 entries, and 4,096 from
    8,195; the plain compressor takes the same rungs floored at its 64-lane block, 64 entries up to 8,318 (64
    visible), 256 from 8,319 and its 2,048 at the context's last position. A plain read of every entry, or one under
    the block, gives the graph of another key."""
    assert key(plan, position) == expected


def keyed(indexer: tuple[int, bool], plain: tuple[int, bool]) -> tuple[LayerKey, LayerKey]:
    """A stage key of a plain compressor's plan and an indexer's, in the order a stage's layers show them."""
    return (LayerKey(read_width=plain[0], compress=plain[1]), LayerKey(read_width=indexer[0], compress=indexer[1]))


# why: the tiny stages with an indexer's plan first, then a plain compressor's, as layers 2 and 3 show them
def tiny_keyed(indexer: tuple[int, bool], plain: tuple[int, bool]) -> tuple[LayerKey, LayerKey]:
    """A tiny stage key of the indexer's plan and the plain compressor's, in that order."""
    return (LayerKey(read_width=indexer[0], compress=indexer[1]), LayerKey(read_width=plain[0], compress=plain[1]))


@pytest.mark.unit
@pytest.mark.assertion("GRAPH-4")
@pytest.mark.parametrize(
    ("plans", "positions", "expected"),
    [
        pytest.param(
            [layer_plan(TINY, layer) for layer in range(TINY.n_layers)],
            TINY.max_positions,
            {
                tiny_keyed((16, False), (32, False)): 66,
                tiny_keyed((16, True), (32, False)): 59,
                tiny_keyed((16, True), (32, True)): 63,
                tiny_keyed((64, True), (32, False)): 251,
                tiny_keyed((64, False), (32, False)): 254,
                tiny_keyed((64, True), (32, True)): 255,
            },
            id="tiny-every-layer",
        ),
        pytest.param(
            [layer_plan(TINY, layer) for layer in range(3)],
            TINY.max_positions,
            {
                (LayerKey(read_width=16, compress=False),): 66,
                (LayerKey(read_width=16, compress=True),): 63,
                (LayerKey(read_width=64, compress=True),): 255,
                (LayerKey(read_width=64, compress=False),): 254,
            },
            id="tiny-ring-head",
        ),
        pytest.param([TINY_WINDOW, TINY_WINDOW], TINY.max_positions, {(): 255}, id="window-only"),
        pytest.param(
            [FLASH_PLAIN if layer % 2 else FLASH_INDEXER for layer in range(15, 31)],
            FLASH_POSITIONS,
            {
                keyed((1024, False), (64, False)): 4098,
                keyed((1024, True), (64, False)): 4091,
                keyed((1024, True), (64, True)): 4095,
                keyed((2048, True), (64, False)): 8187,
                keyed((2048, False), (64, False)): 8190,
                keyed((2048, True), (64, True)): 8191,
            },
            id="flash-body-of-layers-15-to-30",
        ),
    ],
)
def test_a_stage_meets_the_hand_derived_keys_each_last_where_its_reads_are_widest(plans, positions, expected):
    """A stage's keys are one key per distinct compressing plan, in the order the positions first meet them, each with
    the last position that meets it. The tiny stage of all eight layers meets six, two indexer rungs by three flag
    pairs, since the ratio-8 flag is set only where the ratio-4 one is; V4 Flash's body meets six too, rung 2,048 from
    position 4,099; a window-only stage meets one. A key the serve path computes that the enumeration lacks has no
    graph, so a real stage stops mid-decode there; a warm position outside its key, or short of the widest read,
    warms and captures a step at a shape no position serves."""
    found = stage_keys(stage_plans(plans), positions)
    assert (list(found), found) == (list(expected), expected)


@pytest.mark.unit
@pytest.mark.assertion("GRAPH-8")
@pytest.mark.parametrize(
    ("model", "stage_index", "expected"),
    [
        pytest.param(DEEPSEEK_V4_TINY, 0, 2 * (4 + 11 + 3), id="v4-head"),
        pytest.param(DEEPSEEK_V4_TINY, 1, 2 * (6 + 19 + 3), id="v4-body"),
        pytest.param(DEEPSEEK_V4_TINY, 2, 2 * (6 + 19 + 3 + 2), id="v4-tail"),
        pytest.param(QWEN_TINY, 2, 0, id="qwen-tail"),
        pytest.param(ring_model(MIMO_V2_TINY_ID, 3), 2, 2 * 32, id="mimo-tail"),
    ],
)
def test_a_stage_is_bounded_at_every_graph_its_slots_and_drafter_can_hold(model, stage_index, expected):
    """The plugin bounds each stage's backend at every graph its MAX_SESSIONS (2) slots and, on the tail, its drafter
    can hold, at the ring lane's profile, K = 3 and prompt chunks of 16. By hand, at 256 positions: the tiny V4 head's
    one plan (the indexer, ratio 4) reads 16 entries through position 66 and 64 after it, so 4 decode keys; a
    4-position verify chunk sees one of the 4 rotations of the ratio-4 flag all at width 16 (starts 0 to 63) or all at
    64 (67 on), and 3 starts (64 to 66) cross the width, 4 + 4 + 3 = 11; a 16-position prompt chunk, from each multiple
    of 16, sees every rotation, so its starts 0 to 48 share a key, 64 crosses the width at 67 and 80 to 240 share one,
    3 keys. The body and the tail add the ratio-8 compressor, whose flag splits each rotation in two by the start's
    parity: 6 decode keys and 8 + 8 + 3 = 19 verify-chunk keys, and still 3 prompt-chunk keys, since 16 holds both
    phases; the tail's drafter holds its commit and draft steps a session. A Qwen3.5 stage captures none, and a tiny
    MiMo stage one step for each frame width from 1 to its widest, max(K + 1, 32) = 32. A bound that left out the
    prompt chunks, the verify chunks, the drafter, a width or a session would refuse a capture the stage makes while
    serving."""
    ring = manifest(
        [
            RingStage(node_id=name, address="127.0.0.1:9", layer_start=start, layer_end=end)
            for name, start, end in model.partition
        ],
        model=model,
    )
    assert model_plugin(model.model_id).graph_count(ring, stage_index) == expected
