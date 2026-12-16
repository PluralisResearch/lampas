"""QVERIFY-1, QDRAFTS-1 and QROLLBACK-1 on Qwen3.8-27B's real bf16 stages under the served recipe, in the gpu lane's
checkpoint step (`tools/check gpu --checkpoint-folder DIR`, DIR holding the checkpoint's files at revision 1d4bf0f2).

Each stage of the cut the run names with `--stage-cut`, or else of the ring's cut, [0, 22), [22, 46) and [46, 64)
(`pluralis.testing.stage_memory.CUTS`; the real-stage tests take the cut as a parameter), loads in turn onto the GPU as
a stage process loads it (`pluralis.testing.stage_schedules`): the plugin's `load_stage` on the CUDA backend, eager, as
Qwen's stages run. Every stage runs the same schedules, each a fresh session that prefills a 130-token prompt in pieces
of 64, 64 and 2 and then decodes, the body and the tail on the stage before's rows of the same call, and keeps each
call's rows on the host before it is freed. On a CUDA device a decode row runs layer by layer with every product over
the whole row, so each of the three clauses holds bit for bit at every stage, the tail's logits among them.

QVERIFY-1: 24 decode positions in frames of K + 1 = 4 from the prompt's end, after a first frame of 2, and after a
first frame of 3 with a last frame of 1, against the same positions one per frame. QROLLBACK-1: a round of 4 whose
drafts after the first `accepted` are other tokens, at each index 0 to K, then frames of 1, 2, 3 or 4 positions from
one past the last kept one; the kept rows and every later row against the session that decoded the committed sequence
one token per frame. That session is the plugin's own, since no 4090 holds transformers' whole model; QMODEL-1 holds
each real stage's one-token rows to the oracle bit for bit. QDRAFTS-1: a frame of 4 after the prompt against the same
frame with every token after its first 1, 2 or 3 replaced, on the same history: the rows before the replaced tokens.

Precedent: the tiny Qwen's QVERIFY-1 and QROLLBACK-1 on the GPU (`test_qwen_gpu.py`) and QDRAFTS-1 in the ring lane,
whose schedules these repeat at the real stages' shapes (48 value heads, width 5,120), and the checkpoint step's stage
turns (`test_qwen_stages.py`). Left out: the MTP drafter, which QMODEL-3 holds."""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import torch

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress, check_layer_ranges
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B, QWEN38_27B_ID
from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin
from pluralis.telemetry.sink import Sink
from pluralis.testing.reference import first_difference
from pluralis.testing.stage_memory import CUTS
from pluralis.testing.stage_schedules import Call, Rows, Schedule, chained_rows
from pluralis.testing.verify_frames import rejected

pytestmark = pytest.mark.checkpoint(QWEN38_27B_ID)

CUDA: Final = torch.device("cuda", 0)
# why: the served drafter, the MTP layer at K = 3 as vLLM's recipe runs it, so a decode frame holds 1 to K + 1 = 4
# positions
K: Final = 3
CHUNK: Final = 64
# why: two full chunks and two positions of a third, so the prompt crosses two chunk boundaries and its last chunk
# ends inside a tile of the chunk form
PROMPT_CHUNKS: Final = (CHUNK, CHUNK, 2)
PROMPT: Final = sum(PROMPT_CHUNKS)
DECODED: Final = 24
SEQUENCE: Final = tuple(
    torch.randint(0, QWEN38_27B.vocab_size, (PROMPT + DECODED,), generator=torch.Generator().manual_seed(6)).tolist()
)
# why: the ring's cut, which a run that names no cut takes
DEFAULT_CUT: Final = CUTS[QWEN38_27B_ID]
# why: the tiny model's QROLLBACK-1 cases on the GPU (`test_qwen_gpu.py`), each named with its kept drafts and the
# widths of the frames after the round
ROLLBACKS: Final = (
    ("rejected-at-0", 0, (K + 1,)),
    ("rejected-at-1", 1, (K + 1,)),
    ("rejected-at-2", 2, (K + 1,)),
    ("every-draft-kept", K, (K + 1,)),
    ("rejected-at-1-then-a-frame-of-1", 1, (1, K + 1)),
    ("rejected-at-2-then-a-frame-of-1", 2, (1, K + 1)),
    ("rejected-at-0-then-a-frame-of-2", 0, (2, K + 1)),
    ("rejected-at-1-then-a-frame-of-3", 1, (3, K + 1)),
)


def cut_of(stage_cut: tuple[int, ...] | None) -> tuple[range, ...]:
    """The stages of the cut a run names by the first layer of each stage after the first, or the ring's cut."""
    if stage_cut is None:
        return DEFAULT_CUT
    ends = (*stage_cut, QWEN38_27B.num_hidden_layers)
    return tuple(range(start, end) for start, end in zip((0, *stage_cut), ends, strict=True))


def ring(cut: tuple[range, ...]) -> EpochManifest:
    """`cut` at K = 3 and 64-position prompt chunks, the coordinator on the tail; no address is dialled."""
    stages = tuple(
        Stage(
            node_id=f"node-{index}",
            layer_start=layers.start,
            layer_end=layers.stop,
            address=TcpAddress(host="127.0.0.1", port=29_800 + index),
        )
        for index, layers in enumerate(cut)
    )
    execution = ExecutionProfile(
        sampling=SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=K,
        prefill_chunk_positions=CHUNK,
        engine_build="dev",
        test_ring_greedy=False,
        code_prefill_frames=False,
        code_decode_frames=False,
    )
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=QWEN38_27B_ID,
        model_layer_count=QWEN38_27B.num_hidden_layers,
        stages=stages,
        coordinator_stage=len(stages) - 1,
        profile=execution,
    )


def prompt() -> Schedule:
    """The prompt in its pieces through `prefill`."""
    calls: list[Call] = []
    start = 0
    for count in PROMPT_CHUNKS:
        calls.append(Call(start=start, tokens=SEQUENCE[start : start + count], prefill=True))
        start += count
    return tuple(calls)


def decoded(start: int, *widths: int) -> Schedule:
    """Frames of the sequence from `start`, one of each width in turn."""
    calls: list[Call] = []
    for width in widths:
        calls.append(Call(start=start, tokens=SEQUENCE[start : start + width]))
        start += width
    return tuple(calls)


def round_of(accepted: int, widths: tuple[int, ...]) -> Schedule:
    """A round of K + 1 from the prompt's end whose drafts after the first `accepted` are other tokens, then frames of
    `widths` from one past the last kept position."""
    tokens = tuple(
        SEQUENCE[p] if p <= PROMPT + accepted else rejected(SEQUENCE[p], QWEN38_27B.vocab_size)
        for p in range(PROMPT, PROMPT + K + 1)
    )
    return (*prompt(), Call(start=PROMPT, tokens=tokens), *decoded(PROMPT + accepted + 1, *widths))


def drafts(kept: int | None) -> Schedule:
    """A frame of K + 1 from the prompt's end whose tokens after its first `kept` are other tokens, or the sequence's
    when `kept` is None."""
    tokens = SEQUENCE[PROMPT : PROMPT + K + 1]
    if kept is not None:
        tokens = (*tokens[:kept], *(rejected(token, QWEN38_27B.vocab_size) for token in tokens[kept:]))
    return (*prompt(), Call(start=PROMPT, tokens=tokens))


VERIFIED: Final = {
    "frames-of-4": (K + 1,) * (DECODED // (K + 1)),
    "a-frame-of-2-then-frames-of-4": (2, *((K + 1,) * ((DECODED - 2) // (K + 1))), (DECODED - 2) % (K + 1)),
    "a-frame-of-3-then-frames-of-4-and-a-frame-of-1": (3, *((K + 1,) * ((DECODED - 3) // (K + 1))), 1),
}
SCHEDULES: Final[dict[str, Schedule]] = (
    {"one": (*prompt(), *decoded(PROMPT, *((1,) * DECODED)))}
    | {name: (*prompt(), *decoded(PROMPT, *(w for w in widths if w))) for name, widths in VERIFIED.items()}
    | {f"rollback-{name}": round_of(accepted, widths) for name, accepted, widths in ROLLBACKS}
    | {f"drafts-{kept}": drafts(kept) for kept in (None, 1, 2, 3)}
)


@dataclass(frozen=True, slots=True)
class QwenRun:
    """The stages a run computed on, by their layers, and every schedule's rows on each of them."""

    cut: tuple[range, ...]
    rows: Rows

    @property
    def stages(self) -> range:
        """The stages' indices, from the cut, never from the rows, so a stage that returned nothing fails."""
        return range(len(self.cut))


@pytest.fixture(scope="module")
def qwen_rows(
    checkpoint_folder: Path, stage_cut: tuple[int, ...] | None, tmp_path_factory: pytest.TempPathFactory
) -> QwenRun:
    """Every schedule's rows on each stage of the cut the run names, or of the ring's cut, in turn; a cut whose stages
    do not cover the model's layers once, in order, is refused before any stage loads."""

    def plugin_of(folder: Path, sink: Sink) -> Qwen35Plugin:
        return Qwen35Plugin(folder, sink=sink)

    cut = cut_of(stage_cut)
    ring_of_cut = ring(cut)
    # why: a manifest built here skips the decoder's checks, so a malformed --stage-cut is refused by name (the
    # contract's layer_ranges_invalid) before any stage loads
    check_layer_ranges(ring_of_cut.stages, model_layer_count=QWEN38_27B.num_hidden_layers)
    rows = chained_rows(ring_of_cut, plugin_of, checkpoint_folder, SCHEDULES, tmp_path_factory.mktemp("stages"), CUDA)
    return QwenRun(cut=cut, rows=rows)


def decode_rows(run: QwenRun, name: str, stage: int) -> torch.Tensor:
    """A schedule's rows of its calls after the prompt, at `stage`, in order."""
    return torch.cat(run.rows[name][stage][len(PROMPT_CHUNKS) :])


@pytest.mark.assertion("QVERIFY-1")
@pytest.mark.parametrize("schedule", list(VERIFIED))
def test_a_rows_decode_frame_on_the_real_stages_equals_its_frame_of_one(qwen_rows, schedule):
    """The rows of 24 decode positions in frames of 4, after a first frame of 4, 2 or 3 and with a last frame of what
    is left, equal their rows one position a frame at every stage, bit for bit. A GEMM or a norm whose rounding follows
    the number of rows, an attention over a longer masked row, a strided read that holds at some widths only, or a
    recurrent state rounded between frames at the real model's 48 value heads, gives a row bits its decode row lacks.
    """
    found = {
        stage: first_difference(decode_rows(qwen_rows, schedule, stage), decode_rows(qwen_rows, "one", stage))
        for stage in qwen_rows.stages
    }
    assert found == dict.fromkeys(found)


@pytest.mark.assertion("QROLLBACK-1")
@pytest.mark.parametrize(("name", "accepted", "widths"), ROLLBACKS, ids=[name for name, _, _ in ROLLBACKS])
def test_after_a_rejection_the_real_stages_next_rows_equal_the_one_token_session(qwen_rows, name, accepted, widths):
    """A round of 4 that keeps its first `accepted` drafts, then frames of `widths` from one past the last kept
    position: the kept rows and every later row equal, at every stage, the rows of the session that decoded the
    committed sequence one token a frame. A rejected draft's state left in a recurrent slot or the convolution window
    the next frame reads, a start taken from a slot one off or from the null slot, or a frame of 1, 2 or 3 positions
    that reads another slot than a frame of 4, changes the later rows' bits."""
    end = accepted + 1 + sum(widths)
    found = {}
    for stage in qwen_rows.stages:
        calls = qwen_rows.rows[f"rollback-{name}"][stage][len(PROMPT_CHUNKS) :]
        rows = torch.cat([calls[0][: accepted + 1], *calls[1:]])
        found[stage] = first_difference(rows, decode_rows(qwen_rows, "one", stage)[:end])
    assert found == dict.fromkeys(found)


@pytest.mark.assertion("QDRAFTS-1")
def test_a_rows_bits_on_the_real_stages_hold_when_the_drafts_after_it_change(qwen_rows):
    """A frame of 4 after the prompt against the same frame with every token after its first 1, 2 or 3 replaced: the
    rows before the replaced tokens keep their bits at every stage. A cross-position leak through the convolution
    window or the recurrent state's slots at the real model's shapes changes a row no draft before it touched."""
    found = {
        (stage, kept): first_difference(
            qwen_rows.rows[f"drafts-{kept}"][stage][-1][:kept], qwen_rows.rows["drafts-None"][stage][-1][:kept]
        )
        for stage in qwen_rows.stages
        for kept in (1, 2, 3)
    }
    assert found == dict.fromkeys(found)
