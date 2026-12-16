"""VERIFY-1, DRAFTS-1 and MEM-1's served state on V4 Flash 0731's real stages under the served recipe, in the gpu
lane's checkpoint step (`tools/check gpu --checkpoint-folder DIR`, DIR holding the checkpoint's files).

Each stage of the cut [0, 14), [14, 28), [28, 43), the tail with DSpark's weights, loads in turn onto the GPU as a
stage process loads it (`pluralis.testing.stage_schedules`): the plugin's `load_stage` on a CUDA backend with graphs,
so a verify frame of K + 1 = 6 positions runs as one chunk on its graphs and every mixture of experts on the fastest
levers its experts take (`moe.fastest_levers`), the defaults a stage process serves. Every stage runs the same
schedules, each on a fresh state, the body and the tail on the stage before's rows of the same frame, and keeps each
frame's rows on the host before it is freed.

VERIFY-1: positions 0 to 137 run once in frames of one position, once in frames of 6 from position 0, and once in two
frames of one and then frames of 6 from position 2 (a last frame of 4), so the frames' edges fall on and across the
ratio-4 compressors' windows, which close at every fourth position, and across position 127, where the first ratio-128
entry completes and the 128-position window wraps. Every kernel runs once over a frame's rows, so a row may round
differently by the row count, and the real layers grow that rounding through fp8 activation quantisation and the
router's top-k: each stage's rows through frames of 6 go on record, row by row, against its rows through frames of one
(the relative error, the cosine and the tail's top-1 agreement), a number and not a gate, and their shape, dtype and
finite values are held. DRAFTS-1: from positions 0, 61 and 127, reached in kept
frames of 6 and one of what is left, a frame of 6 against the same frame with every token from draft index j on
replaced, for j from 1 to 5, each on a fresh state: the rows before index j keep their bits at every stage, the tail's
logits among them. MEM-1: once each stage has loaded, the slot its load made and warmed holds each layer's attention
state as `config.keeps_attention_state_in_fp8` and `state.fits_fp8_state` say, fp8 pages in all 43 layers, which the
stage's kernels and its memory declaration assume.

Precedent: the tiny model's VERIFY-1 (`test_tiny_gpu.py`) and DRAFTS-1 (`test_chunk.py`), whose schedules these repeat
at the real stages' shapes, and the checkpoint step's stage turns (`test_v4_stages.py`). Left out: CHUNK-1's
boundaries at 639, 2,051 and 4,099, which `test_v4_stages.py` holds on the real stages, and the drafter."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import pytest
import torch

from pluralis.cli.ring_cut import prefill_chunk
from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, FLASH_0731_ID
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.deepseek_v4.slots import Slot
from pluralis.engine.ports import StageModelPort
from pluralis.telemetry.sink import Sink
from pluralis.testing.reference import first_difference, row_records
from pluralis.testing.stage_memory import FLASH_0731_CUT
from pluralis.testing.stage_schedules import Call, Rows, Schedule, chained_rows
from pluralis.testing.verify_frames import rejected

pytestmark = pytest.mark.checkpoint(FLASH_0731_ID)

CUDA: Final = torch.device("cuda", 0)
# why: V4's K, DSpark's block size, so a verify frame holds K + 1 = 6 positions
K: Final = FLASH_0731.dspark_block_size
WIDTH: Final = K + 1
# why: past position 127, where the first ratio-128 entry completes and the 128-position window wraps, and 23 frames
# of 6 from position 0
POSITIONS: Final = 138
SEQUENCE: Final = tuple(
    torch.randint(0, FLASH_0731.vocab_size, (POSITIONS + WIDTH,), generator=torch.Generator().manual_seed(7)).tolist()
)
TAIL: Final = len(FLASH_0731_CUT) - 1
DRAFT_STARTS: Final = (0, 61, 127)
# why: a layer's attention state as its slot holds it, the state's fp8 flag and the dtype of its rows: fp8 pages of
# 584-byte rows
FP8_PAGES: Final = (True, torch.uint8)


def ring() -> EpochManifest:
    """The checkpoint step's cut as a ring at V4's K and the prefill chunk V4 Flash's test rings serve
    (`ring_cut.prefill_chunk`), to which each slot's rings and buffers are sized, the coordinator on the tail; no
    address is ever dialled."""
    stages = tuple(
        Stage(
            node_id=f"node-{index}",
            layer_start=layers.start,
            layer_end=layers.stop,
            address=TcpAddress(host="127.0.0.1", port=29_700 + index),
        )
        for index, layers in enumerate(FLASH_0731_CUT)
    )
    execution = ExecutionProfile(
        sampling=SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=K,
        prefill_chunk_positions=prefill_chunk(FLASH_0731_ID),
        engine_build="dev",
        test_ring_greedy=False,
        code_prefill_frames=False,
        code_decode_frames=False,
    )
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=FLASH_0731_ID,
        model_layer_count=FLASH_0731.n_layers,
        stages=stages,
        coordinator_stage=TAIL,
        profile=execution,
    )


def frames(first: int, end: int, *widths: int) -> Schedule:
    """Kept frames of the sequence from `first` to `end`, of `widths` in turn and then of WIDTH, the last of what is
    left."""
    calls: list[Call] = []
    start, pending = first, list(widths)
    while start < end:
        width = min(pending.pop(0) if pending else WIDTH, end - start)
        calls.append(Call(start=start, tokens=SEQUENCE[start : start + width]))
        start += width
    return tuple(calls)


def drafted(start: int, changed: int | None) -> Schedule:
    """The kept frames to `start`, then a frame of WIDTH from it whose tokens from draft index `changed` on are others,
    or are the sequence's when `changed` is None."""
    tokens = SEQUENCE[start : start + WIDTH]
    if changed is not None:
        tokens = (*tokens[:changed], *(rejected(token, FLASH_0731.vocab_size) for token in tokens[changed:]))
    return (*frames(0, start), Call(start=start, tokens=tokens))


SCHEDULES: Final[dict[str, Schedule]] = {
    "one": frames(0, POSITIONS, *([1] * POSITIONS)),
    "from-0": frames(0, POSITIONS),
    "from-2": frames(0, POSITIONS, 1, 1),
} | {
    f"drafts-{start}-{changed}": drafted(start, changed)
    for start in DRAFT_STARTS
    for changed in (None, *range(1, WIDTH))
}


@dataclass(frozen=True, slots=True, kw_only=True)
class FlashStages:
    """Every schedule's rows on each stage of the cut, and each layer's attention state as its stage's load made it,
    by layer, as its fp8 flag and the dtype of its rows."""

    rows: Rows
    states: dict[int, tuple[bool, torch.dtype]]


@pytest.fixture(scope="module")
def flash_stages(checkpoint_folder: Path, tmp_path_factory: pytest.TempPathFactory) -> FlashStages:
    """Every schedule's rows on each stage of the cut, in turn, and each layer's attention state in the slot the
    stage's load made and warmed, read before the stage's schedules run."""
    states: dict[int, tuple[bool, torch.dtype]] = {}

    def plugin_of(folder: Path, sink: Sink) -> DeepSeekV4Plugin:
        return DeepSeekV4Plugin(folder, sink=sink)

    def read_states(index: int, model: StageModelPort) -> None:
        # why: the stage's load released the slot it made and warmed at K, so this takes that slot back
        slot = cast(Slot, model.new_state(K))
        first = FLASH_0731_CUT[index].start
        states.update({first + at: (layer.state.fp8, layer.state.kv.dtype) for at, layer in enumerate(slot.layers)})
        model.release_state(slot)

    stages = tmp_path_factory.mktemp("stages")
    rows = chained_rows(ring(), plugin_of, checkpoint_folder, SCHEDULES, stages, CUDA, on_load=read_states)
    return FlashStages(rows=rows, states=states)


@pytest.mark.assertion("VERIFY-1")
@pytest.mark.parametrize("schedule", ["from-0", "from-2"], ids=["frames-of-6-from-0", "two-of-1-then-frames-of-6"])
def test_a_rows_verify_frame_on_the_real_stages_goes_on_record_against_its_frame_of_one(
    flash_stages, record_testsuite_property, schedule
):
    """Every position's rows at each stage, computed through frames of 6 at every stage, against its rows through
    frames of one: each row's relative error and cosine, and on the tail whether it keeps the top-1 token, go into the
    suite property `verify-1-real[<schedule>]`, a number and not a gate, since a frame's kernels round by its row count
    and the real layers grow that rounding to a cosine near 0.99. A stage whose rows through frames of 6 take another
    shape or dtype than through frames of one, or hold a NaN or an infinity, fails."""
    found = [torch.cat(calls) for calls in flash_stages.rows[schedule]]
    alone = [torch.cat(calls) for calls in flash_stages.rows["one"]]
    assert [(rows.shape, rows.dtype) for rows in found] == [(rows.shape, rows.dtype) for rows in alone]
    records = [row_records(rows, one) for rows, one in zip(found, alone, strict=True)]
    record_testsuite_property(f"verify-1-real[{schedule}]", json.dumps(records))
    assert [bool(torch.isfinite(rows).all()) for rows in found] == [True] * len(found)


@pytest.mark.assertion("DRAFTS-1")
@pytest.mark.parametrize("start", DRAFT_STARTS, ids=lambda start: f"from-{start}")
def test_a_rows_bits_on_the_real_stages_hold_when_the_drafts_after_it_change(flash_stages, start):
    """A frame of 6 against the same frame with every token from draft index j on replaced, j from 1 to 5: the rows
    before index j keep their bits at every stage, the tail's logits among them. A cross-position leak in the chunk's
    attention or compressor, a mask off by one, or an expert lever whose rounding follows how many rows it holds
    changes a row no draft before it touched."""
    base = flash_stages.rows[f"drafts-{start}-None"]
    found = {
        (stage, changed): first_difference(
            flash_stages.rows[f"drafts-{start}-{changed}"][stage][-1][:changed], base[stage][-1][:changed]
        )
        for stage in range(len(FLASH_0731_CUT))
        for changed in range(1, WIDTH)
    }
    assert found == dict.fromkeys(found)


@pytest.mark.assertion("MEM-1")
def test_a_stage_loaded_as_served_holds_the_fp8_state_in_every_layer(flash_stages):
    """Each stage of the cut, loaded as a stage process loads it (`load_stage`), holds its session's attention state in
    fp8 pages in every layer, 0 to 42, the window-only layers 0 and 1 among them, since V4 Flash 0731's rule names the
    model. A load that lost the rule on its way to the slot would hold the bf16 state, 24.8 to 31.8 MB a session at
    the ring's 32-position prompt chunk, where the stage's memory declaration counts 18.5 to 23.6 MB, and no attention
    kernel on sm_120 reads bf16 rows at V4 Flash's 64 heads of 512."""
    expected = dict.fromkeys(range(FLASH_0731.n_layers), FP8_PAGES)
    assert flash_stages.states == expected
