"""V4's attention over an fp8 attention state (`kernels.fp8_ds_mla`), which a stage holds for a model
`config.FP8_ATTENTION_STATE` names, in the gpu lane: the row writer's codes and scales against `act_quant`'s rule on
the fp64 values they encode (KERNEL-1, `pluralis.testing.quantiser_rule`), FlashInfer's bf16-math sparse attention
against DeepSeek's computation in plain torch on the same values (KERNEL-1), the attention of a layer built as a stage
builds it over an fp8 state, in verify frames and in a prompt chunk, against the same layer's over the bf16 state
(KERNEL-1), that layer replayed from a CUDA graph (REPEAT, DRAFTS-1), that layer's frame from a rewind against the same
frame after other rejected drafts (CHUNK-1), a DSpark block's attention over fp8 windows against bf16 ones (KERNEL-1),
and the models whose stages bind the fp8 state's kernels (KERNEL-1).

The cells are the attention bake-offs': V4 Flash's and V4 Pro's heads at ratio 4 and ratio 128, the window-only layer
and the DSpark block, at 1, 4, 6 and 32 rows, and the ratio-128 layer's at each read the served 262,144 positions give
it, which no bake-off ran. On the RTX PRO 6000 no CUDA kernel serves a bf16 state at those heads,
since DeepSeek's kernel outgrows a block's shared memory there (`tilelang_v4.SharedMemoryError`), so the bf16 side
attends with DeepSeek's computation in plain torch on the GPU (`reference.sparse_attention`). Each row's error against
an fp64 oracle beside that one position at a time (MARGIN-1) is `test_frame_margins.py`'s case, as is the quantising
insert's.
"""

import json
from functools import partial
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import fp8_ds_mla, fp8_ds_mla_layout, norm_rope_insert, reference
from pluralis.engine.plugins.deepseek_v4.attention import Attention, insert_table, rope_table
from pluralis.engine.plugins.deepseek_v4.config import (
    FLASH_0731,
    FLASH_0731_ID,
    PRO_0813,
    PRO_0813_ID,
    RING_PREFILL_CHUNKS,
    V4Config,
)
from pluralis.engine.plugins.deepseek_v4.drafter import DSparkAttention
from pluralis.engine.plugins.deepseek_v4.frame_index import FrameIndex, LayerIndex
from pluralis.engine.plugins.deepseek_v4.model import attentions
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.deepseek_v4.state import AttentionState, allocate_layer, require
from pluralis.engine.plugins.deepseek_v4.variants import LayerKey, LayerPlan, key, keys, layer_plan
from pluralis.engine.ports import SERIAL
from pluralis.testing import fp8_state
from pluralis.testing.drawn_weights import DrawnOnce
from pluralis.testing.quantiser_rule import E4M3, FP8_AMAX_FLOOR, outside_quantiser_rule
from pluralis.testing.reference import first_difference, gate_measures

CUDA: Final = torch.device("cuda", 0)
# why: KERNEL-1's bar for a kernel that isn't exact, against the kernel it replaces
REL_ERR_MAX: Final = 0.02
COSINE_MIN: Final = 0.9999
ROWS: Final = (1, 4, 6, 32)
SHAPES: Final = (("flash", FLASH_0731), ("pro", PRO_0813))
# why: a layer at each ratio, the same in both models (their compress_ratios) and V4 Flash's first at each: its
# window-only layer 0, which V4 Pro has none of, and the first ratio-4 and ratio-128 layers
LAYERS: Final = {("flash", 0): 0, ("flash", 4): 2, ("flash", 128): 3, ("pro", 4): 2, ("pro", 128): 3}
LAYER_IDS: Final = [f"{name}-ratio-{ratio}" for name, ratio in LAYERS]
RATIOS: Final = (0, 4, 128)
# why: each read of the plain compressor at the context the models serve (`variants.keys`), 64, 256, 1,024 and 2,048
# entries in both; a cell ending where one is widest walks the window's 128 lanes and as many entries' lanes, 192 to
# 2,176, where the bake-offs' cells walked 192 at most
PLAIN_READS: Final = tuple(
    sorted({each.read_width for name, config in SHAPES for each in keys(layer_plan(config, LAYERS[name, 128]))})
)
# why: the cells of the attention a stage runs over an fp8 state: each layer ratio's at the bake-offs' 4,096 positions,
# the plain compressor's at each read the served context gives it, and a DSpark block's
CELLS: Final = {
    **{f"ratio-{ratio}": partial(fp8_state.attention_cell, ratio=ratio) for ratio in RATIOS},
    **{
        f"ratio-128-read-{read}": partial(fp8_state.attention_cell, ratio=128, context=read * 128)
        for read in PLAIN_READS
    },
    "dspark-block": fp8_state.dspark_cell,
}
# units: drafts a frame verifies at V4's K = 5, which sizes the window ring
DRAFT_LENGTH: Final = 5
# units: rows a DRAFTS-1 case keeps of a verify frame's W = K + 1 = 6, the first, middle and last cuts: the rows after
# row i changed for i = 0, W/2 - 1 and W - 2
KEPT: Final = (1, 3, 5)
# why: a position of a long session, past the window and 30 closed ratio-128 windows, so the frames read written ring
# rows and entries; row 3 of the first frame closes a window at both ratios (3,967 = 992 x 4 - 1 = 31 x 128 - 1), so
# that frame's graph runs the row writer, and both frames of the layer test stay on the indexer's 1,024-entry rung
FIRST_POSITION: Final = 3964
# units: the row of a frame from FIRST_POSITION that closes a window at both ratios
CLOSING_ROW: Final = 3
# units: positions in the prompt chunk each model's test rings serve, the plugin's width (`config.RING_PREFILL_CHUNKS`)
RING_CHUNKS: Final = {"flash": RING_PREFILL_CHUNKS[FLASH_0731_ID], "pro": RING_PREFILL_CHUNKS[PRO_0813_ID]}
# units: rows a rewind case keeps of its first frame's 6, so the rows it rejects hold the closing row: every draft
# rejected, and the closing row the first rejected
REWOUND_KEPT: Final = (1, CLOSING_ROW)
# units: rows of the bf16 matrix that pass the floor and the power-of-two edge in the writer's case
EDGE_BLOCK: Final = 2
FLOOR_BLOCK: Final = 1
# why: the kernels a stage names when it binds the fp8 state's attention, its merge and the row writer, and vLLM's
# insert that quantises the ring's rows
FP8_STATE_KERNELS: Final = frozenset(
    {fp8_ds_mla.KERNEL, fp8_ds_mla.MERGE, fp8_ds_mla.WRITE_KERNEL, norm_rope_insert.QUANT_INSERT_KERNEL}
)


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32 for the whole process."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


def outside_act_quant(data: Tensor, footer: Tensor, x: Tensor) -> str | None:
    """None when rows' stored codes and scales (`fp8_state.row_bytes`) keep `act_quant`'s rule against the first 448
    values of x [n, 512] in fp64: each block of 64 under the least power of two that fits its largest magnitude,
    floored at 1e-4, in e4m3, either of two at a tie, and each value a nearest code over it; otherwise why not."""
    values, scales = fp8_state.nope_values(data, footer)
    nope = x[:, : fp8_state.NOPE]
    return outside_quantiser_rule(
        values, nope, block=fp8_state.BLOCK, code=E4M3, amax_floor=FP8_AMAX_FLOOR, scales=scales
    )


def writer_rows(count: int, seed: int) -> Tensor:
    """`count` bf16 rows [count, 512] whose seven scale blocks span magnitudes 1e-3 to 1e3, the second block under
    `act_quant`'s 1e-4 floor, and the third with a largest magnitude of 56, whose quotient by 448 is a power of two."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(count, 512, generator=generator) * torch.logspace(-3, 3, 8).repeat_interleave(64)
    x[:, FLOOR_BLOCK * 64 : (FLOOR_BLOCK + 1) * 64] *= 1e-6
    x[:, EDGE_BLOCK * 64 : (EDGE_BLOCK + 1) * 64] = torch.rand(count, 64, generator=generator) * 100 - 50
    x[:, EDGE_BLOCK * 64] = 56.0
    return x.bfloat16()


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("index", "offset"),
    [((0,), 0), ((63, 64, 130, 7), 0), ((2, 0), 134)],
    ids=["one-row", "rows-across-pages", "entries-past-a-ring-of-134"],
)
def test_the_row_writer_stores_act_quants_codes_and_scales_and_the_rotary_values(index, offset):
    """Each row the writer stores holds, at page (offset + index) // 64 and slot (offset + index) % 64, e4m3 codes and
    UE8M0 scales that keep DeepSeek's `act_quant` rule against its 448 non-rotary values in fp64, its 64 rotary values'
    bf16 bytes and a zero pad byte, and every other row keeps its bytes. The rows' blocks include one under the 1e-4
    floor and one whose largest magnitude over 448 is a power of two, which either of two scales fits. A scale one
    power up, from another block or under a floor of 1e-10, or codes truncated toward zero break the rule, and a slot
    or page mixed up or the rotary values quantised changes a byte. A second write of the same rows on a fresh state
    leaves the same bytes (REPEAT-1)."""
    rows = writer_rows(len(index), len(index) + offset)
    targets = torch.tensor(index) + offset

    def written() -> Tensor:
        state = torch.full((fp8_ds_mla_layout.pages(offset + 192), 64, 584), 0xAB, dtype=torch.uint8, device=CUDA)
        fp8_ds_mla.store_rows(state, torch.tensor(index, device=CUDA), rows.unsqueeze(0).to(CUDA), offset=offset)
        return state.cpu()

    stored, repeated = written(), written()
    data, footer = fp8_state.row_bytes(stored, targets)
    untouched = torch.ones(stored.size(0) * 64, dtype=torch.bool)
    untouched[targets] = False
    others = torch.cat(fp8_state.row_bytes(stored, untouched.nonzero().squeeze(1)), dim=1)
    assert outside_act_quant(data, footer, rows) is None
    assert first_difference(data[:, 448:], rows[:, 448:].contiguous().view(torch.uint8)) is None
    assert footer[:, 7].eq(0).all()
    assert others.eq(0xAB).all()
    assert first_difference(repeated, stored) is None


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("slots", [(0,), (63, 64, 130, 7)], ids=["one-row", "rows-across-pages"])
def test_the_quantising_insert_stores_act_quants_codes_and_scales_at_the_floor_and_the_power_of_two_edge(slots):
    """vLLM's quantising insert (`norm_rope_insert.rope_quant_insert`), as V4 Flash's attention calls it, stores in
    each ring row it writes, at page slot // 64 and slot % 64, e4m3 codes and UE8M0 scales that keep DeepSeek's
    `act_quant` rule against the key-value's 448 non-rotary values in fp64, and a zero pad byte, and every other row
    keeps its bytes. The rows hold the row writer's case's blocks: one under the 1e-4 floor, and one whose largest
    magnitude, 56, over 448 is a power of two, which either of two scales fits. The rule holds each scale on its own,
    since a scale one power too large leaves every value's error about where it was, which a bar on the values alone
    misses. A floor of 1e-10, a scale one power up or codes truncated toward zero break the rule, and a row written to
    another page or slot changes a byte."""
    config = FLASH_0731
    generator = torch.Generator(device=CUDA).manual_seed(len(slots))
    kv = writer_rows(len(slots), 100 + len(slots)).to(CUDA)
    q = torch.randn(len(slots), config.n_heads, config.head_dim, generator=generator, device=CUDA).bfloat16()
    index = torch.tensor(slots, device=CUDA)
    cos_sin = insert_table(config, rope_table(config, compressed=True, device=CUDA))
    # why: on an architecture vLLM's kernels weren't measured on, a stage keeps the engine's path and never runs this
    assert cos_sin is not None
    state = torch.full((fp8_ds_mla_layout.pages(192), 64, 584), 0xAB, dtype=torch.uint8, device=CUDA)
    norm_rope_insert.rope_quant_insert(q, kv, state, index, index + FIRST_POSITION, cos_sin, config.norm_eps)
    stored = state.cpu()
    data, footer = fp8_state.row_bytes(stored, index.cpu())
    untouched = torch.ones(stored.size(0) * 64, dtype=torch.bool)
    untouched[index.cpu()] = False
    others = torch.cat(fp8_state.row_bytes(stored, untouched.nonzero().squeeze(1)), dim=1)
    assert outside_act_quant(data, footer, kv.cpu()) is None
    assert footer[:, 7].eq(0).all()
    assert others.eq(0xAB).all()


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("rows", ROWS, ids=[f"rows-{rows}" for rows in ROWS])
@pytest.mark.parametrize("cell_name", CELLS)
@pytest.mark.parametrize("config", [config for _, config in SHAPES], ids=[name for name, _ in SHAPES])
def test_the_fp8_state_attention_agrees_with_the_reference_on_the_values_it_holds(
    record_testsuite_property, config, cell_name, rows
):
    """FlashInfer's bf16-math sparse attention over an fp8 state (`fp8_ds_mla.attend`) agrees with DeepSeek's
    computation in plain torch on the GPU (`reference.sparse_attention`) over the bf16 values the state holds within a
    relative error of 0.02 and a cosine of 0.9999, at the bake-offs' cells: V4 Flash's 64 heads and V4 Pro's 128, the
    lanes of a window-only layer (the window ring alone), a ratio-4 layer (the window and the indexer's picks, half -1
    at 4,096 positions), a ratio-128 layer (the window and every entry), the same at each read the served context
    gives it (192 to 2,176 lanes, ending at position 262,143) and a DSpark block (the drafter's full window and the
    block's own rows), at 1, 4, 6 and 32 rows. A row read from another page or slot, a scale applied to the
    wrong block, the released kernel's e4m3 probabilities (relative error up to 0.048 in the bake-off), a split merged
    twice or without the sink, or a lane of -1 read as row 0 moves the output far past the bar."""
    generator = torch.Generator(device=CUDA).manual_seed(rows + len(cell_name))
    cell = CELLS[cell_name](config, count=rows, generator=generator)
    out = fp8_ds_mla.attend(cell.q, cell.state, cell.sink, cell.lanes, cell.scale)
    expected = reference.sparse_attention(cell.q, cell.values, cell.sink, cell.lanes, cell.scale)
    _, error, cosine = gate_measures(out, expected)
    record_testsuite_property(
        f"kernel-1-fp8-attention[{config.n_heads}-heads-{cell_name}-rows-{rows}]",
        json.dumps({"rel_err": error, "cosine": cosine}),
    )
    assert error <= REL_ERR_MAX, (error, cosine)
    assert cosine >= COSINE_MIN, (error, cosine)


def seeded_states(
    config: V4Config, layer: int, backend: CudaBackend, prompt_chunk: int = 1
) -> tuple[AttentionState, AttentionState]:
    """Layer `layer`'s bf16 state and its fp8 state, sized for verify frames and prompt chunks of `prompt_chunk`
    positions, holding the same seeded values: every ring row and entry written by the row writer and the bf16 state
    given the values it holds, and a compressing layer's compressors' rows and scores and indexer's entries the same
    seeded draws in both, so a frame reads written rows everywhere."""
    bf16 = allocate_layer(config, layer, DRAFT_LENGTH, backend.alloc, prompt_chunk=prompt_chunk)
    fp8 = allocate_layer(config, layer, DRAFT_LENGTH, backend.alloc, prompt_chunk=prompt_chunk, fp8=True)
    generator = torch.Generator(device=CUDA).manual_seed(layer)
    every = torch.arange(bf16.kv.size(1), device=CUDA)
    written = torch.randn(1, every.numel(), config.head_dim, generator=generator, device=CUDA).bfloat16()
    fp8_ds_mla.store_rows(fp8.kv, every, written)
    bf16.kv.copy_(fp8_state.rows(fp8.kv, every))
    pairs = [] if bf16.compressor is None else [(bf16.compressor, require(fp8.compressor, "compressor"))]
    if bf16.indexer is not None:
        ours, theirs = require(bf16.indexer, "indexer"), require(fp8.indexer, "indexer")
        theirs.entries.copy_(ours.entries.copy_(torch.randn(ours.entries.shape, generator=generator, device=CUDA)))
        pairs.append((ours, theirs))
    for ours, theirs in pairs:
        theirs.kv_rows.copy_(ours.kv_rows.copy_(torch.randn(ours.kv_rows.shape, generator=generator, device=CUDA)))
        scores = torch.randn(ours.score_rows.shape, generator=generator, device=CUDA)
        theirs.score_rows.copy_(ours.score_rows.copy_(scores))
    return bf16, fp8


def layer_run(
    config: V4Config, layer: int, count: int = 2, rows: int = DRAFT_LENGTH + 1
) -> tuple[Attention, list[Tensor]]:
    """Layer `layer`'s attention on seeded weights as a stage builds it (`model.attentions`) and `count` calls' seeded
    inputs [1, `rows`, dim] in bf16, verify frames of K + 1 rows by default."""
    (attention,) = attentions(
        config, DrawnOnce(config=config, device=CUDA), range(layer, layer + 1), CUDA, deep_gemm=False
    )
    generator = torch.Generator(device=CUDA).manual_seed(layer)
    frames = [torch.randn(1, rows, config.dim, generator=generator, device=CUDA).bfloat16() for _ in range(count)]
    return attention, frames


type Frame = tuple[FrameIndex, LayerIndex, list[LayerKey], LayerPlan]


def frame_at(attention: Attention, config: V4Config, layer: int, start: int, rows: int = DRAFT_LENGTH + 1) -> Frame:
    """The `rows` positions from `start`, a verify frame's K + 1 by default: a frame index made before any capture for
    the frames a state of `seeded_states` holds, K + 1 rows or a prompt chunk of `rows`, the views layer `layer`
    reads of it at the positions, a device tensor, each position's layer key, and the layer's plan."""
    plan = layer_plan(config, layer)
    frame_index = FrameIndex(
        config,
        [(plan, attention.rope)],
        max(DRAFT_LENGTH + 1, rows),
        lambda descriptor: torch.full(descriptor.shape, descriptor.fill, dtype=descriptor.dtype, device=CUDA),
    )
    positions = range(start, start + rows)
    keys = [key(plan, position) for position in positions]
    return frame_index, frame_index.layer(plan, keys, torch.tensor(positions, device=CUDA)), keys, plan


def forward(attention: Attention, x: Tensor, frame: Frame, state: AttentionState) -> Tensor:
    """The attention's output over the frame x at the frame's positions after the frame index's pass over them, as a
    slot's step runs a layer, run one piece after another."""
    frame_index, index, keys, plan = frame
    frame_index.write(index.positions, {plan: keys})
    return attention.forward(x, index, state, keys, SERIAL)


def attended(attention: Attention, x: Tensor, frame: Frame, state: AttentionState) -> Tensor:
    """The attention's sparse attention output over the frame x at the frame's positions after the frame index's pass
    over them, before its output projections, run one piece after another."""
    frame_index, index, keys, plan = frame
    frame_index.write(index.positions, {plan: keys})
    # why: no CUDA kernel reads a bf16 state at these heads on sm_120 (tilelang_v4.SharedMemoryError)
    return attention.attended(x, index, state, keys, SERIAL, bf16_reader=reference.sparse_attention)


def calls(name: str, *, chunked: bool) -> tuple[int, list[int], int]:
    """The layer test's calls on model `name`'s layer: the prompt chunk its states are sized for, each call's first
    position and every call's rows. Two verify frames of K + 1 rows from FIRST_POSITION on states for frames alone,
    or when `chunked` one prompt chunk of the P rows the model's test rings serve on states for chunks of P, cut at a
    multiple of P as a stage cuts a prompt and holding the closing row, its last at P = 32 (3,936 to 3,967)."""
    if not chunked:
        return 1, [FIRST_POSITION, FIRST_POSITION + DRAFT_LENGTH + 1], DRAFT_LENGTH + 1
    chunk = RING_CHUNKS[name]
    return chunk, [(FIRST_POSITION + CLOSING_ROW) // chunk * chunk], chunk


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.parametrize("chunked", [False, True], ids=["two-verify-frames", "a-prompt-chunk"])
@pytest.mark.parametrize(("name", "ratio"), LAYERS, ids=LAYER_IDS)
def test_a_layer_over_an_fp8_state_gives_the_bf16_states_output_and_values(backend, name, ratio, chunked):
    """A layer of V4 Flash or V4 Pro, V4 Flash's window-only layer 0 and each model's first ratio-4 and ratio-128
    layer, built as a stage builds it, over two consecutive verify frames from position 3,964, the first closing a
    window at row 3, or over one prompt chunk of the 32 rows the model's test rings serve, from 3,936 to 3,967, whose
    last row closes a window at both ratios, each on states sized for it, gives over an fp8 state the attention output
    it gives over the bf16 state holding the same values, its sparse attention DeepSeek's computation in plain torch on
    the GPU (the module's docstring), within a relative error of 0.02 and a cosine of 0.9999 in each call, and leaves
    every ring row and entry, the calls' writes among them, with codes and scales that keep `act_quant`'s rule against
    the bf16 state's non-rotary values within one code: the two states quantise the same key-values by one rule, so
    their values differ by at most one code, where a key-value sits at a tie, and a block's scale is the one the bf16
    state's values fit, either of two at a tie. The writers' own tests above hold each code to its nearest on known
    inputs. The bar judges the sparse attention's output, the last value the two paths compute with different kernels.
    The layer's own output passes `wo_b`, which quantises its input to e4m3 and so turns the two kernels' bf16
    roundings (1 - cos about 4e-6) into whole codes, putting a correct call at 1 - cos of 8e-5 to 1.1e-4, the bar's own
    scale. The prompt chunk writes its rows in one call of vLLM's quantising insert into an fp8 ring of W + 32 slots,
    as a V4 ring's prefill writes them; the ring lane's prompt-chunk tests run the tiny models, which hold no fp8
    state. A ring row or an entry written to another slot or page, an entry written without the ring's offset or not at
    all, an insert that truncates its codes toward zero or takes a scale one power up, or an attention that reads the
    state's rows at other lanes moves the attention's output past the bar or a value or a scale off."""
    config = dict(SHAPES)[name]
    layer = LAYERS[name, ratio]
    prompt_chunk, starts, rows = calls(name, chunked=chunked)
    attention, pieces = layer_run(config, layer, count=len(starts), rows=rows)
    bf16, fp8 = seeded_states(config, layer, backend, prompt_chunk)
    for start, x in zip(starts, pieces, strict=True):
        frame = frame_at(attention, config, layer, start, rows)
        found = attended(attention, x, frame, fp8)
        expected = attended(attention, x, frame, bf16)
        _, error, cosine = gate_measures(found, expected)
        assert error <= REL_ERR_MAX, (start, error, cosine)
        assert cosine >= COSINE_MIN, (start, error, cosine)
    data, footer = fp8_state.row_bytes(fp8.kv.cpu(), torch.arange(bf16.kv.size(1)))
    values, scales = fp8_state.nope_values(data, footer)
    reference = bf16.kv[0, :, : fp8_state.NOPE].cpu()
    within_a_code = outside_quantiser_rule(
        values, reference, block=fp8_state.BLOCK, code=E4M3, amax_floor=FP8_AMAX_FLOOR, scales=scales, reach=1.0
    )
    assert within_a_code is None


@pytest.mark.assertion("DRAFTS-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.parametrize("kept", KEPT, ids=[f"{kept}-rows-kept" for kept in KEPT])
@pytest.mark.parametrize(("name", "ratio"), LAYERS, ids=LAYER_IDS)
def test_a_layer_over_an_fp8_state_replayed_from_a_graph_keeps_its_bits_and_earlier_rows(backend, name, ratio, kept):
    """V4 Flash's window-only layer or a ratio-4 or ratio-128 layer of V4 Flash or V4 Pro over an fp8 state, captured
    in a CUDA graph over a verify frame whose row 3 closes a window, so the graph runs the quantising insert, a
    compressing layer's row writer and FlashInfer's kernel and merge, gives an eager call's bits on a replay; the same
    bits on a second replay (REPEAT); and the bits of rows 0 to i after the rows after row i changed, for i = 0, 2 and
    4 of the frame's 6 rows (DRAFTS-1), where i = 0 and 2 change the closing row and its entry and i = 4 keeps them,
    with rows i + 1 to 5 the bits of an eager call over the changed frame on a fresh state. A ratio-128 layer reads
    every entry where a ratio-4 layer reads the indexer's picks, so its lane, chunk and split counts differ. A split
    count that followed the values, a merge that read another row's splits, a ring row or an entry written to a slot an
    earlier row reads, or a kernel launched outside the capture changes a row. So does an entry write the capture
    leaves out, where a changed row reads that entry: the eager call before the capture wrote the first frame's entry,
    which the changed rows then read in place of their own. They read it only at i = 0 and 2, which change the closing
    row, and in V4 Flash's ratio-4 layer, whose rows read the indexer's top 512 of the 992 entries at row 3's position,
    only where their picks include the closing entry; at i = 4 the entry is the first frame's either way."""
    config = dict(SHAPES)[name]
    layer = LAYERS[name, ratio]
    attention, (first, second) = layer_run(config, layer)
    _, state = seeded_states(config, layer, backend)
    static, frame = first.clone(), frame_at(attention, config, layer, FIRST_POSITION)
    eager = forward(attention, static, frame, state).cpu()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = forward(attention, static, frame, state)
    graph.replay()
    replayed = out.cpu()
    graph.replay()
    repeated = out.cpu()
    static[:, kept:] = second[:, kept:]
    graph.replay()
    changed = out.cpu()
    _, fresh = seeded_states(config, layer, backend)
    expected = forward(attention, static.clone(), frame, fresh).cpu()
    assert first_difference(replayed, eager) is None
    assert first_difference(repeated, replayed) is None
    assert first_difference(changed[:, :kept], replayed[:, :kept]) is None
    assert first_difference(changed[:, kept:], expected[:, kept:]) is None


def state_tensors(state: AttentionState) -> dict[str, Tensor]:
    """Every tensor of a layer's state on the host, by name: the fp8 rows, which hold the window ring and the attention
    compressor's entries, each compressor's rows and scores, and the indexer's entries."""
    parts = {"kv": state.kv}
    for name, part in (("compressor", state.compressor), ("indexer", state.indexer)):
        if part is not None:
            parts |= {f"{name}.kv_rows": part.kv_rows, f"{name}.score_rows": part.score_rows}
    if state.indexer is not None:
        parts["indexer.entries"] = state.indexer.entries
    return {name: tensor.cpu() for name, tensor in parts.items()}


def rewound_session(
    attention: Attention, config: V4Config, layer: int, backend: CudaBackend, frames: tuple[Tensor, Tensor], kept: int
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """One session on a fresh seeded fp8 state of layer `layer`: the verify frame `frames[0]` from FIRST_POSITION,
    whose rows from `kept` on are rejected drafts, then `frames[1]` from the rewind at FIRST_POSITION + `kept`, as a
    stage's next round runs it. On the host: the bytes of the rows the rejected drafts wrote, read before the rewind
    (their ring rows, then on a compressing layer the entry the closing row stored), the rows of the frame from the
    rewind, and every tensor of the state after it."""
    drafted, continuation = frames
    _, state = seeded_states(config, layer, backend)
    forward(attention, drafted, frame_at(attention, config, layer, FIRST_POSITION), state)
    written = torch.arange(FIRST_POSITION + kept, FIRST_POSITION + DRAFT_LENGTH + 1) % state.window_slots
    if state.compressor is not None:
        entry = state.compressor.first_entry + (FIRST_POSITION + CLOSING_ROW) // config.compress_ratios[layer]
        written = torch.cat([written, torch.tensor([entry])])
    rejected = torch.cat(fp8_state.row_bytes(state.kv.cpu(), written), dim=1)
    rows = forward(attention, continuation, frame_at(attention, config, layer, FIRST_POSITION + kept), state).cpu()
    return rejected, rows, state_tensors(state)


@pytest.mark.assertion("CHUNK-1")
@pytest.mark.parametrize("kept", REWOUND_KEPT, ids=[f"{kept}-rows-kept" for kept in REWOUND_KEPT])
@pytest.mark.parametrize(("name", "ratio"), LAYERS, ids=LAYER_IDS)
def test_a_rewind_over_an_fp8_state_leaves_no_state_of_the_drafts_it_rejected(backend, name, ratio, kept):
    """V4 Flash's window-only layer or a ratio-4 or ratio-128 layer of V4 Flash or V4 Pro over an fp8 state, built as a
    stage builds it, runs a verify frame from position 3,964 whose rows from `kept` on are rejected drafts, among them
    row 3, which closes a window at both ratios, then the frame from the rewind at 3,964 + `kept`. Against the same
    session whose rejected drafts are other rows, the frame from the rewind gives the same rows, and every byte of the
    state after it is the same: the fp8 ring rows and entries, the compressors' rows and scores and the indexer's
    entries. Before the rewind the two sessions' ring rows of the rejected positions and a compressing layer's entry
    the closing row stored differ, so each is state the rewind has to replace. A rewound frame that leaves out a
    rejected position's ring write (vLLM's insert skips a slot of -1) or doesn't store that window's entry again leaves
    a rejected draft's key or entry in the fp8 state, which the state's bytes show whether or not a row of the frame
    reads it. The tiny models can't hold an fp8 state, so CHUNK-1's session tests never run one."""
    config = dict(SHAPES)[name]
    layer = LAYERS[name, ratio]
    attention, (drafted, others, continuation) = layer_run(config, layer, count=3)
    other_drafted = torch.cat([drafted[:, :kept], others[:, kept:]], dim=1)
    rejected, rows, state = rewound_session(attention, config, layer, backend, (drafted, continuation), kept)
    other_rejected, other_rows, other_state = rewound_session(
        attention, config, layer, backend, (other_drafted, continuation), kept
    )
    assert rejected.ne(other_rejected).any(dim=1).tolist() == [True] * rejected.size(0)
    assert first_difference(rows, other_rows) is None
    assert {part: first_difference(held, other_state[part]) for part, held in state.items()} == dict.fromkeys(state)


# units: positions committed before a DSpark block, past the drafter's 128-slot window, so every slot holds a tap and
# the ring has wrapped
COMMITTED: Final = 131
# why: a DSpark block's output passes `wo_b`, whose e4m3 input turns the two attentions' bf16 roundings into whole
# codes (1 - cos about 1e-4 at the layer's output, the layer test's docstring), so the bar is ten times that
PROJECTED_COSINE_MIN: Final = 0.999


def dspark_block(config: V4Config, *, fp8: bool) -> tuple[Tensor, Tensor]:
    """The first DSpark block's attention of `config` on seeded weights on the GPU, over windows fp8 pages where
    `fp8` and bf16 rows elsewhere, after COMMITTED seeded taps committed in order, then over a block of seeded rows
    anchored at COMMITTED on the drafter's lanes past the wrap: its output [1, B, dim] and its window."""
    window, block = config.window_size, config.dspark_block_size
    # why: no CUDA kernel reads a bf16 window at these heads on sm_120 (tilelang_v4.SharedMemoryError)
    attention = DSparkAttention(
        config, DrawnOnce(config=config, device=CUDA), "mtp.0.attn.", fp8=fp8, bf16_reader=reference.sparse_attention
    )
    rope = rope_table(config, compressed=False, device=CUDA)
    held = (
        torch.zeros(fp8_ds_mla_layout.pages(window + block), 64, 584, dtype=torch.uint8, device=CUDA)
        if fp8
        else torch.zeros(1, window, config.head_dim, dtype=torch.bfloat16, device=CUDA)
    )
    generator = torch.Generator(device=CUDA).manual_seed(block)
    taps = torch.randn(1, COMMITTED, config.dim, generator=generator, device=CUDA).bfloat16()
    for position in range(COMMITTED):
        slot = torch.tensor([position % window], device=CUDA)
        attention.write(taps[:, position : position + 1], rope[position : position + 1], slot, held)
    x = torch.randn(1, block, config.dim, generator=generator, device=CUDA).bfloat16()
    lanes = torch.arange(window + block, dtype=torch.int32, device=CUDA).expand(1, block, -1).contiguous()
    return attention.attend(x, rope[COMMITTED : COMMITTED + block], lanes, held), held


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("name", [name for name, _ in SHAPES])
def test_a_dspark_block_over_fp8_windows_gives_the_bf16_windows_output_and_values(record_testsuite_property, name):
    """V4 Flash's or V4 Pro's first DSpark block, after 131 committed positions wrapped its 128-slot window, gives
    over fp8 windows (`drafter.DSparkAttention` with `fp8`) the output it gives over a bf16 window, whose sparse
    attention is DeepSeek's computation in plain torch on the GPU (the module's docstring), within a cosine of 0.999,
    and the fp8 window's 128 rows hold codes and scales that keep `act_quant`'s rule against the bf16 window's
    non-rotary values within one code, both windows quantising the same taps by one rule, so the drafter reads what it
    read from bf16 windows. A commit written to another slot or by another rule moves a value or a scale off; a block's
    rows written over the window's or without the writer's offset, or lanes that miss them, move the output far past
    the bar."""
    config = dict(SHAPES)[name]
    found, pages = dspark_block(config, fp8=True)
    expected, rows = dspark_block(config, fp8=False)
    _, error, cosine = gate_measures(found, expected)
    record_testsuite_property(f"kernel-1-dspark-fp8-windows[{name}]", json.dumps({"rel_err": error, "cosine": cosine}))
    data, footer = fp8_state.row_bytes(pages.cpu(), torch.arange(config.window_size))
    values, scales = fp8_state.nope_values(data, footer)
    within_a_code = outside_quantiser_rule(
        values,
        rows[0, :, : fp8_state.NOPE].cpu(),
        block=fp8_state.BLOCK,
        code=E4M3,
        amax_floor=FP8_AMAX_FLOOR,
        scales=scales,
        reach=1.0,
    )
    assert cosine >= PROJECTED_COSINE_MIN, (error, cosine)
    assert within_a_code is None


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("model_id", [FLASH_0731_ID, PRO_0813_ID], ids=["flash-0731", "pro-0813"])
def test_a_stage_binds_the_fp8_states_kernels_for_a_model_the_switch_names(model_id):
    """The V4 plugin binds FlashInfer's bf16-math attention and its merge, the row writer and vLLM's quantising insert
    at the start of a V4 Flash 0731 stage and of a V4 Pro 0813 stage, the models `config.FP8_ATTENTION_STATE` names, at
    each model's heads. The plugin's slot allocation and memory declaration read the rule its bindings read, so a rule
    that left a named model's state in bf16 would serve its rounds without the attention's saving (2.29 ms a Pro round
    at W 4), and a binding that refused Pro's 128 heads would stop its stages at load."""
    bindings = DeepSeekV4Plugin().bind_kernels(model_id, CUDA)
    assert {binding.kernel for binding in bindings} & FP8_STATE_KERNELS == FP8_STATE_KERNELS
