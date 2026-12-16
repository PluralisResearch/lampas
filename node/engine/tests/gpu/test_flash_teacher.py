"""TEACHER-3 on V4 Flash 0731's real checkpoint: the whole-model teacher-forcing reference's rows against the stage
oracle's, held to the validation rule's model check. It runs in the gpu lane's checkpoint step when the run also names
the reference's run folder, its frozen floor and the model check's calibration frozen from the floor's two runs
(`--checkpoint-folder DIR --teacher-reference DIR --teacher-floor FILE --teacher-calibration FILE`).

The reference's rows come from `python -m pluralis.testing.reference.deepseek_v4_whole generate`: DeepSeek's model
sharded over a box's GPUs, its prompts decoded in batches as generate.py decodes them. The stage oracle is the same
model cut at the plugin's three stages (`ReferenceStage`, FLASH_0731_CUT), each loaded in turn onto one GPU from the
checkpoint's files through DeepSeek's convert.py and fed each prompt and its continuation one token at a time, the body
and the tail on the streams of the stage before. MODEL-1 holds the plugin's stages to these cuts bit for bit, so this
test links the plugin to the reference. The two shard and batch differently, so the rows differ by rounding, and the
test is the model check (`teacher.verdict`) on the continuation rows of the shortest prompt of each class in the
reference's run: no flip whose two rows both clear the calibration's δ, and the KL median, the KL p99 and the mean
|dNLL| each at most FLOOR_MULTIPLE times the floor's. Top-1 agreement is recorded beside the floor's, with no bar, as
the rule has it. Each row's KL, largest logit difference and top-two gap's change, the cell's statistics, the bounds
and the floor's statistics go into the JUnit record as `teacher-3`. A cut that mixed up a stage's layers or a reference
whose batches moved a row gives a KL far past the floor, and one row off gives files that don't pair. Left out: the
verify and prefill paths of the ring, which X4 compares to the same rows.
"""

import gc
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.executor import ForcedContinuation, TeacherPath
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, FLASH_0731_ID
from pluralis.engine.plugins.registry import model_plugin
from pluralis.engine.stage.teacher_rows import TEACHER_ROWS_FILE, TeacherRows
from pluralis.engine.stage.verifier import teacher_scores
from pluralis.testing.reference.deepseek_v4_stage import ReferenceStage
from pluralis.testing.stage_memory import FLASH_0731_CUT
from pluralis.testing.teacher import (
    CONTINUATIONS_FILE,
    Comparison,
    Continuation,
    measure,
    read_continuations,
    read_rows,
    report_failure,
)
from pluralis.testing.teacher_records import Floor, ModelCalibration, read_record
from pluralis.testing.teacher_rule import FLOOR_STATISTICS, verdict

pytestmark = pytest.mark.checkpoint(FLASH_0731_ID)

CUDA: Final = torch.device("cuda", 0)


def chosen(lines: Sequence[Continuation]) -> list[Continuation]:
    """The shortest prompt of each class, the first in file order among equals, so every class's context reaches the
    oracle at the least cost; the longest of them crosses the indexer's 2,051-position boundary on an agentic turn."""
    shortest: dict[str, Continuation] = {}
    for line in lines:
        held = shortest.get(line.gates_label)
        if held is None or len(line.prompt_ids) < len(held.prompt_ids):
            shortest[line.gates_label] = line
    return list(shortest.values())


def oracle_logits(folder: Path, sequences: Sequence[Sequence[int]], scratch: Path) -> list[Tensor]:
    """Each sequence's logits [n, vocab] fp32 on the host from the stage oracle: each cut of FLASH_0731_CUT loaded in
    turn onto the GPU and fed every sequence from position 0, the stage before's streams in, then freed."""
    outputs: list[Tensor] | None = None
    for index, layers in enumerate(FLASH_0731_CUT):
        stage = ReferenceStage(FLASH_0731, layers, device=CUDA)
        stage.load(folder, scratch / f"stage-{index}")
        outputs = [
            stage.rows(sequence, None if outputs is None else outputs[number])
            for number, sequence in enumerate(sequences)
        ]
        del stage
        gc.collect()
        torch.cuda.empty_cache()
    assert outputs is not None
    return outputs


@pytest.mark.assertion("TEACHER-3")
def test_the_whole_references_rows_are_the_stage_oracles_within_the_noise_floor(
    checkpoint_folder: Path, teacher_reference: tuple[Path, Path, Path], tmp_path: Path, record_property
):
    """The reference run's rows of the shortest prompt of each class against the stage oracle's: the files pair one
    for one, no disagreement is decisive at the calibration's δ, and the KL median, KL p99 and mean |dNLL| sit within
    FLOOR_MULTIPLE times the frozen floor's. A reference whose sharding, batching or loading changed the model gives
    confident flips and KL past the floor; a floor or a calibration frozen on these prompts, or after this run's rows,
    is refused."""
    reference_dir, floor_path, calibration_path = teacher_reference
    picked = chosen(read_continuations(reference_dir / CONTINUATIONS_FILE))
    sequences = [(*line.prompt_ids, *line.continuation[:-1]) for line in picked]
    oracle = TeacherRows(tmp_path / TEACHER_ROWS_FILE, FLASH_0731_ID, SystemClock())
    for line, logits in zip(picked, oracle_logits(checkpoint_folder, sequences, tmp_path), strict=True):
        start = len(line.prompt_ids) - 1
        rows = logits[start:]
        argmax, logprobs = teacher_scores(rows, line.continuation)
        forced = ForcedContinuation.of(line.prompt_ids, line.continuation, TeacherPath.VERIFY)
        oracle.write(forced, start, rows, line.continuation, argmax, logprobs)
    judged = read_rows(tmp_path / TEACHER_ROWS_FILE)
    floor = read_record(floor_path, Floor, judged)
    calibration = read_record(calibration_path, ModelCalibration, judged)

    reference = read_rows(reference_dir / TEACHER_ROWS_FILE)
    measured = measure(reference, judged, calibration=calibration)

    cell, found = measured.statistics, verdict(measured.statistics, floor)
    lines = read_continuations(reference_dir / CONTINUATIONS_FILE)
    text = model_plugin(FLASH_0731_ID, checkpoint_folder).chat_text(FLASH_0731_ID).text
    comparison = Comparison(statistics=cell, verdict=found)
    report = report_failure(tmp_path / "teacher-3.md", reference, judged, measured, comparison, lines, text)
    record_property("teacher-3-report", report)
    record_property(
        "teacher-3",
        json.dumps(
            {
                "prompts": [f"{line.id}#{line.occurrence}" for line in picked],
                "statistics": {name: getattr(cell, name) for name in cell.__struct_fields__},
                "verdict": {name: getattr(found, name) for name in found.__struct_fields__},
                "delta": calibration.delta,
                "floor": {name: getattr(floor, name) for name in FLOOR_STATISTICS}
                | {"top1_agreement": floor.top1_agreement, "logit_difference_p999": floor.logit_difference_p999},
                "kl": measured.kl.tolist(),
                "logit_difference": measured.logit_difference.tolist(),
                "gap_change": measured.gap_change.tolist(),
            }
        ),
    )
    assert found.failures == ()
