"""The teacher-forced comparison: formula 2 against an exact recomputation and the refusal of rows that don't pair
(TEACHER-2), the near-tie rule (NEARTIE-1), where δ may come from (NEARTIE-2), and the rule's verdict, its command and
its frozen records (TEACHERGATE-1). Every rows file is written by the
tail's own writer (`pluralis.engine.stage.teacher_rows`) with the tail's own scores (`stage.verifier`)."""

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Final

import msgspec
import numpy as np
import pytest
import torch

from pluralis.engine.executor import ForcedContinuation, TeacherPath, token_digest
from pluralis.engine.plugins.checkpoint import CheckpointError
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.engine.plugins.registry import model_plugin
from pluralis.engine.stage.teacher_rows import TeacherRows
from pluralis.engine.stage.verifier import teacher_scores
from pluralis.testing.clock import FakeClock
from pluralis.testing.teacher import (
    DELTA_QUANTILE,
    AlignmentError,
    Comparison,
    Continuation,
    ContinuationsError,
    Rows,
    Statistics,
    calibrate,
    calibrate_model,
    compare,
    decisive,
    main,
    near_tie,
    parse_arguments,
    read_continuations,
    read_rows,
)
from pluralis.testing.teacher_records import (
    CALIBRATION_VERSION,
    MODEL_CALIBRATION_VERSION,
    Calibration,
    Floor,
    ModelCalibration,
    RecordError,
    read_record,
)
from pluralis.testing.teacher_report import ReportError
from pluralis.testing.teacher_rule import verdict

START: Final = datetime(2026, 11, 3, 12, tzinfo=UTC)
# why: a model whose plugin has a tokenizer with no checkpoint folder, the byte tokenizer of its toy vocabulary, so
# `compare` can decode a report for rows of it
TINY_ID: Final = "deepseek-v4-tiny"
PROMPTS: Final = ((3, 1, 4), (1, 5, 9, 2))
CONTINUATIONS: Final = ((2, 0, 4), (4, 4, 1))
# why: six positions of a five-token vocabulary from a fixed seed, whose top-two gaps are 0.229 to 2.56
REFERENCE: Final = torch.from_numpy(np.random.default_rng(7).normal(0, 2, (6, 5)).astype(np.float32))
# why: moved by at most 0.05 a logit, too little to reorder any row's first two, then row 4's first two swapped, so
# exactly one of six positions disagrees
JUDGED: Final = REFERENCE + torch.from_numpy(np.random.default_rng(8).uniform(-0.05, 0.05, (6, 5)).astype(np.float32))
JUDGED[4, [3, 4]] = JUDGED[4, [4, 3]]

type Entry = tuple[tuple[int, ...], tuple[int, ...], int, tuple[int, ...], torch.Tensor]


def entries(logits: torch.Tensor) -> list[Entry]:
    """PROMPTS and CONTINUATIONS as the tail writes them: each continuation's rows from the prompt's last position,
    teacher tokens the continuation, three rows of `logits` each."""
    return [
        (prompt, continuation, len(prompt) - 1, continuation, logits[3 * index : 3 * index + 3])
        for index, (prompt, continuation) in enumerate(zip(PROMPTS, CONTINUATIONS, strict=True))
    ]


def write(path: Path, rows: Sequence[Entry], *, opened_at: datetime = START, model_id: str = TINY_ID) -> Rows:
    """The rows file at `path` of each entry (prompt, continuation, first position, teacher tokens, logits), opened
    at `opened_at`, read back."""
    record = TeacherRows(path, model_id, FakeClock(start_wall=opened_at))
    for prompt, continuation, first, teacher, logits in rows:
        argmax, logprobs = teacher_scores(logits, teacher)
        forced = ForcedContinuation.of(prompt, continuation, TeacherPath.VERIFY)
        record.write(forced, first, logits, teacher, argmax, logprobs)
    return read_rows(path)


def gap(row: torch.Tensor) -> float:
    """A row's first logit less its second, from its values sorted in Python."""
    first, second = sorted(row.tolist(), reverse=True)[:2]
    return first - second


def exact(p: torch.Tensor, q: torch.Tensor, teacher: int) -> tuple[Decimal, Decimal, Decimal]:
    """KL from p to q, ln p(x) - ln q(x) and -ln p(x) for logits rows p and q, at 50 digits."""
    with localcontext() as context:
        context.prec = 50

        def log_softmax(row: torch.Tensor) -> list[Decimal]:
            values = [Decimal(float(value)) for value in row]
            top = max(values)
            total = sum(((value - top).exp() for value in values), Decimal(0))
            return [value - top - total.ln() for value in values]

        log_p, log_q = log_softmax(p), log_softmax(q)
        kl = sum((a.exp() * (a - b) for a, b in zip(log_p, log_q, strict=True)), Decimal(0))
        return kl, log_p[teacher] - log_q[teacher], -log_p[teacher]


@pytest.mark.unit
@pytest.mark.assertion("TEACHER-2")
def test_the_statistics_match_an_exact_recomputation_within_a_billionth_of_a_nat(tmp_path):
    """Two prompts' six positions give the share of argmax agreement 5/6, and KL's median (the 3rd smallest of six)
    and p99 (the largest), the mean and mean absolute dNLL and the reference's NLL each within 1e-9 nats of a 50-digit
    recomputation, and the largest logit difference's p99.9 and the top-two gap's change at its quantile each the
    largest of six, and the one flip's smaller top-two gap. A log-softmax in fp32, KL taken from q to p, dNLL's sign
    reversed, a percentile interpolated, a gap read from the other row's first two tokens, or rows paired across
    prompts fails."""
    reference = write(tmp_path / "reference.bin", entries(REFERENCE))
    judged = write(tmp_path / "judged.bin", entries(JUDGED))
    teachers = [token for continuation in CONTINUATIONS for token in continuation]
    kl, dnll, nll = zip(*(exact(REFERENCE[t], JUDGED[t], teachers[t]) for t in range(6)), strict=True)
    found = compare(reference, judged)
    assert (found.positions, found.prompts, found.top1_agreement) == (6, 2, 5 / 6)
    assert [found.kl_median, found.kl_p99] == pytest.approx([float(sorted(kl)[2]), float(max(kl))], abs=1e-9)
    assert found.nll_mean_difference == pytest.approx(float(sum(dnll) / 6), abs=1e-9)
    assert found.nll_mean_absolute_difference == pytest.approx(float(sum(map(abs, dnll)) / 6), abs=1e-9)
    assert found.reference_nll == pytest.approx(float(sum(nll) / 6), abs=1e-9)
    assert found.logit_difference_p999 == pytest.approx(
        float((REFERENCE.double() - JUDGED.double()).abs().max()), abs=1e-9
    )
    assert found.top_two_gap_change == pytest.approx(
        max(abs(gap(REFERENCE[t]) - gap(JUDGED[t])) for t in range(6)), abs=1e-9
    )
    assert found.disagreements == 1
    assert found.smaller_gap_at_flips == pytest.approx(min(gap(REFERENCE[4]), gap(JUDGED[4])), abs=1e-9)


@pytest.mark.unit
@pytest.mark.assertion("TEACHER-2")
def test_a_reversal_that_fp16_storage_would_tie_is_a_disagreement(tmp_path):
    """A review's row of probabilities [0.50001, 0.49999] against its reversal is a disagreement, A = 0. Logits stored
    or scored in fp16, where the two round to one value and both argmax ids fall to token 0, report an agreement."""
    row = torch.tensor([[math.log(0.50001), math.log(0.49999)]], dtype=torch.float32)
    reference = write(tmp_path / "reference.bin", [((7,), (0,), 0, (0,), row)])
    found = compare(reference, write(tmp_path / "judged.bin", [((7,), (0,), 0, (0,), row.flip(-1))]))
    assert found.top1_agreement == 0.0


@pytest.mark.unit
@pytest.mark.assertion("TEACHER-2")
def test_kl_never_falls_below_zero_by_rounding(tmp_path):
    """A row against itself with one logit one fp32 step higher has a KL that fp64 summation can round to about
    -1.3e-17 (measured on arm64); the statistic floors it at 0, so a floor frozen from near-identical runs never gives
    a negative tolerance that fails a cell equal to the reference."""
    row = torch.tensor(
        [[0.2514604330062866, -0.26420971751213074, 1.280845284461975, 0.20980022847652435, -1.0713387727737427]]
    )
    moved = row.clone()
    moved[0, 0] = torch.nextafter(moved[0, 0], torch.tensor(math.inf))
    reference = write(tmp_path / "reference.bin", [((7,), (2,), 0, (2,), row)])
    found = compare(reference, write(tmp_path / "judged.bin", [((7,), (2,), 0, (2,), moved)]))
    assert min(found.kl_median, found.kl_p99) >= 0.0


# why: 120 positions of a five-token vocabulary, so one broken row is under 1% and the KL median and p99 stay finite;
# row 50 is [-2.12, -0.93, -2.42, -5.88, -2.18], its first token 1 and token 3 its last, never the teacher token 0
WIDE: Final = torch.from_numpy(np.random.default_rng(9).normal(0, 2, (120, 5)).astype(np.float32))
KEPT: Final = float(WIDE[50, 3])


@pytest.mark.unit
@pytest.mark.assertion("TEACHER-2")
@pytest.mark.parametrize(
    ("reference_value", "judged_value", "failures"),
    [
        pytest.param(KEPT, -math.inf, ("non_finite_rows",), id="minus-infinity-in-one-judged-row"),
        pytest.param(math.nan, KEPT, ("non_finite_rows", "non_finite_statistics"), id="nan-in-one-reference-row"),
        pytest.param(-math.inf, -math.inf, (), id="a-token-masked-on-both-sides"),
    ],
)
def test_a_row_with_a_non_finite_logit_the_other_side_lacks_fails_the_cell(
    tmp_path, reference_value, judged_value, failures
):
    """One row of 120 with token 3 at minus infinity on the judged side, which leaves the KL median and p99 finite,
    fails the cell, as does a NaN on the reference's side; the same minus infinity on both sides, a masked token,
    passes. A comparison that reads only the statistics passes the first."""
    reference_logits, judged_logits = WIDE.clone(), WIDE.clone()
    reference_logits[50, 3], judged_logits[50, 3] = reference_value, judged_value
    teacher = (0,) * len(WIDE)
    reference = write(tmp_path / "reference.bin", [((7,), teacher, 0, teacher, reference_logits)])
    judged = write(tmp_path / "judged.bin", [((7,), teacher, 0, teacher, judged_logits)])

    found = compare(reference, judged, calibration=model_record(2.67))

    assert verdict(found, None).failures == failures


SHIFTED = [entries(JUDGED)[0], (PROMPTS[1], CONTINUATIONS[1], len(PROMPTS[1]), CONTINUATIONS[1], JUDGED[3:])]
TEACHER_ONE_ON = [entries(JUDGED)[0], (PROMPTS[1], CONTINUATIONS[1], 3, (4, 1, 0), JUDGED[3:])]
CUT_SHORT = [entries(JUDGED)[0], (PROMPTS[1], CONTINUATIONS[1], 3, CONTINUATIONS[1][:2], JUDGED[3:5])]


@pytest.mark.unit
@pytest.mark.assertion("TEACHER-2")
@pytest.mark.parametrize(
    ("judged", "model_id", "refused"),
    [
        pytest.param(SHIFTED, TINY_ID, "rows the reference lacks, the first at position 6", id="one-position-on"),
        pytest.param(TEACHER_ONE_ON, TINY_ID, "paired rows whose teacher differs", id="teacher-one-token-on"),
        pytest.param(CUT_SHORT, TINY_ID, "cut short", id="a-continuation-cut-short"),
        pytest.param(entries(JUDGED), "another", "model_id differ", id="another-model"),
    ],
)
def test_rows_that_do_not_pair_one_for_one_are_refused(tmp_path, judged, model_id, refused):
    """Judged rows written one position on, labelled with the next token, cut short of their continuation, or of
    another model are refused before any statistic is computed, so a cell compared off by one never reports."""
    reference = write(tmp_path / "reference.bin", entries(REFERENCE))
    with pytest.raises(AlignmentError, match=refused):
        compare(reference, write(tmp_path / "judged.bin", judged, model_id=model_id))


REVERSAL_VERIFY: Final = torch.tensor([10.0, 0.0, -100.0], dtype=torch.float64)
REVERSAL_DECODE: Final = torch.tensor([1.0, 11.0, -100.0], dtype=torch.float64)
NEAR_A: Final = torch.tensor([5.0, 4.98, 0.0], dtype=torch.float64)
NEAR_B: Final = torch.tensor([4.99, 5.0, 0.0], dtype=torch.float64)


@pytest.mark.unit
@pytest.mark.assertion("NEARTIE-1")
@pytest.mark.parametrize(
    ("a", "b", "delta", "passes"),
    [
        pytest.param(REVERSAL_VERIFY, REVERSAL_DECODE, 0.0, False, id="reversal-at-0"),
        pytest.param(REVERSAL_VERIFY, REVERSAL_DECODE, 9.999, False, id="reversal-just-under-10"),
        pytest.param(REVERSAL_VERIFY, REVERSAL_DECODE, 10.0, True, id="reversal-at-10"),
        pytest.param(NEAR_A, NEAR_B, 0.05, True, id="planted-near-tie-within-delta"),
        pytest.param(NEAR_A, NEAR_B, 0.015, False, id="planted-near-tie-past-delta-in-the-first-row"),
        pytest.param(NEAR_B, NEAR_A, 0.015, False, id="planted-near-tie-past-delta-in-the-second-row"),
        pytest.param(torch.tensor([5.0, 4.9, 4.95]), NEAR_B, 1.0, False, id="a-third-token-between"),
    ],
)
def test_a_divergence_passes_only_as_a_near_tie_within_delta(a, b, delta, passes):
    """A review's verify [10, 0, -100] against decode [1, 11, -100], each ranking the other's token second ten logits
    down, fails for any δ under 10; a planted near-tie passes within δ and fails once one row's gap passes it, and a
    row that ranks a third token between the two fails at any δ. A rule that checks one row, reads the gap of the
    other row's tokens, or skips the rank fails."""
    assert near_tie(a, b, delta) is passes


CONFIDENT_A: Final = torch.tensor([10.0, 0.0, -5.0], dtype=torch.float64)
CONFIDENT_B: Final = torch.tensor([0.0, 10.0, -5.0], dtype=torch.float64)
NEAR_TIED: Final = torch.tensor([4.0, 3.9, -5.0], dtype=torch.float64)


def model_record(delta: float, prompts: tuple[str, ...] = ("ab" * 32,), at: datetime = START) -> ModelCalibration:
    """A model check's calibration of δ `delta`, from a margin of 1.5 over a smaller gap of `delta` / 1.5."""
    return ModelCalibration(
        version=MODEL_CALIBRATION_VERSION,
        check="model",
        delta=delta,
        margin=1.5,
        smaller_gap=delta / 1.5,
        flips=1,
        positions=6,
        prompts=prompts,
        frozen_at=at,
    )


@pytest.mark.unit
@pytest.mark.assertion("NEARTIE-1")
@pytest.mark.parametrize(
    ("a", "b", "delta", "counted"),
    [
        pytest.param(CONFIDENT_A, CONFIDENT_B, 2.67, True, id="both-rows-ten-logits-ahead"),
        pytest.param(CONFIDENT_A, CONFIDENT_B, 10.0, False, id="both-rows-at-delta"),
        pytest.param(NEAR_TIED, CONFIDENT_B, 2.67, False, id="the-first-row-near-tied"),
        pytest.param(CONFIDENT_A, NEAR_TIED.flip(-1), 2.67, False, id="the-second-row-near-tied"),
        pytest.param(REVERSAL_VERIFY, REVERSAL_DECODE, 2.67, True, id="reversal"),
    ],
)
def test_the_model_check_counts_a_flip_only_when_both_rows_are_confident(a, b, delta, counted):
    """A flip whose two rows each put their first token more than δ above their second is decisive; one at δ, or one
    whose either row is near-tied (0.1 logits), is not, since rounding moves a top token only there. A rule that
    reads one row, takes the larger gap, or counts a gap equal to δ fails."""
    assert decisive(model_record(delta), a, b) is counted


def frozen_record(tmp_path: Path) -> Path:
    """A calibration record frozen at START from two runs' rows of PROMPTS, JUDGED's against REFERENCE's."""
    first = write(tmp_path / "first.bin", entries(JUDGED))
    second = write(tmp_path / "second.bin", entries(REFERENCE))
    out = tmp_path / "calibration.json"
    calibrate(first, second, out, FakeClock(start_wall=START))
    return out


def judged_rows(tmp_path: Path, prompt: tuple[int, ...], opened_at: datetime) -> Rows:
    """One row after `prompt`, its file opened at `opened_at`."""
    return write(tmp_path / "judged.bin", [(prompt, (0,), len(prompt) - 1, (0,), REFERENCE[:1])], opened_at=opened_at)


LATER: Final = START + timedelta(minutes=1)
EARLIER: Final = START - timedelta(minutes=1)


@pytest.mark.unit
@pytest.mark.assertion("NEARTIE-2")
def test_delta_is_the_frozen_records_and_the_record_is_never_overwritten(tmp_path):
    """δ, read for rows of another prompt opened after the freeze, is the record's: the top-two gap's change between
    the two runs' rows at its quantile, over six positions the largest, and its two prompts; a second freeze at the
    same path is refused, so no δ is retuned once rows are judged."""
    out = frozen_record(tmp_path)
    found = read_record(out, Calibration, judged_rows(tmp_path, (8, 8, 8), LATER))
    assert found.delta == pytest.approx(max(abs(gap(REFERENCE[t]) - gap(JUDGED[t])) for t in range(6)), abs=1e-9)
    assert (found.quantile, found.positions, len(found.prompts)) == (DELTA_QUANTILE.value, 6, 2)
    with pytest.raises(FileExistsError, match=r"calibration\.json"):
        calibrate(
            read_rows(tmp_path / "first.bin"), read_rows(tmp_path / "second.bin"), out, FakeClock(start_wall=START)
        )


# why: positions whose top-two gap moves by 0.25 between the runs but for one row's 7.0, as few as keep the nearest
# rank at DELTA_QUANTILE below the largest change (10,001 at 99.99%), so δ is 0.25 and only the largest is 7.0; each
# position costs the comparison about 4.5 microseconds on the hook box, so twice as many would take the test to its
# 0.1 s budget
POSITIONS: Final = math.ceil(1 / (1 - DELTA_QUANTILE.value))
STEADY: Final = torch.tensor([[1.0, 0.0, -5.0]]).repeat(POSITIONS, 1)
MOVED: Final = STEADY + torch.tensor([0.25, 0.0, 0.0])
MOVED[0, 0] = 8.0


@pytest.mark.unit
@pytest.mark.assertion("NEARTIE-2")
def test_one_rows_outlying_change_does_not_set_delta(tmp_path):
    """Two runs whose top-two gap moves by 0.25 logits at every position but one, which moves 7.0, freeze δ at 0.25,
    the change at the record's quantile. A δ taken from the largest change, which one defective row would set, is
    7.0 and fails."""
    teacher = tuple([0] * len(STEADY))
    first = write(tmp_path / "first.bin", [((7,), teacher, 0, teacher, MOVED)])
    second = write(tmp_path / "second.bin", [((7,), teacher, 0, teacher, STEADY)])

    frozen = calibrate(first, second, tmp_path / "calibration.json", FakeClock(start_wall=START))

    assert frozen.delta == pytest.approx(0.25)


@pytest.mark.unit
@pytest.mark.assertion("NEARTIE-2")
def test_the_model_checks_delta_is_its_margin_over_the_largest_smaller_gap_at_a_flip(tmp_path):
    """The model check's record from two runs' rows of PROMPTS holds the margin it was given, the one flip (row 4)
    and its smaller top-two gap, and δ that gap times the margin; read as an identity check's calibration, it is
    refused, as is an identity record read for the model check. A δ from the larger gap, from every position, or with
    no margin fails."""
    first = write(tmp_path / "held-out.bin", entries(JUDGED))
    second = write(tmp_path / "reference.bin", entries(REFERENCE))
    out = tmp_path / "model.json"
    smaller = min(gap(REFERENCE[4]), gap(JUDGED[4]))

    frozen = calibrate_model(first, second, out, FakeClock(start_wall=START), 1.5)

    assert (frozen.margin, frozen.flips, frozen.positions) == (1.5, 1, 6)
    assert (frozen.smaller_gap, frozen.delta) == pytest.approx((smaller, 1.5 * smaller), abs=1e-9)
    judged = judged_rows(tmp_path, (8, 8, 8), LATER)
    with pytest.raises(msgspec.ValidationError, match="quantile"):
        read_record(out, Calibration, judged)
    with pytest.raises(msgspec.ValidationError, match="check"):
        read_record(frozen_record(tmp_path), ModelCalibration, judged)


DIGEST: Final = "ab" * 32


@pytest.mark.unit
@pytest.mark.assertion("NEARTIE-2")
@pytest.mark.parametrize(
    ("prompt", "opened_at", "since", "forged", "refused"),
    [
        pytest.param(PROMPTS[0], LATER, None, None, "include 1 of the judged", id="a-calibration-prompt-judged"),
        pytest.param((8, 8, 8), START, None, None, "not before", id="rows-opened-as-it-froze"),
        pytest.param((8, 8, 8), LATER, START, None, "not before", id="a-judged-run-begun-as-it-froze"),
        pytest.param((8, 8, 8), LATER, None, {"version": 1}, "version 1", id="the-largest-logit-difference-version"),
        pytest.param((8, 8, 8), LATER, None, {"positions": 0}, "positions", id="no-positions"),
        pytest.param((8, 8, 8), LATER, None, {"prompts": []}, "prompts", id="no-prompts"),
        pytest.param((8, 8, 8), LATER, None, {"delta": -1.0}, "delta", id="a-negative-delta"),
    ],
)
def test_a_record_is_refused_unless_frozen_before_the_judged_run_from_other_prompts(  # why: the table's columns
    tmp_path, prompt, opened_at, since, forged, refused
):
    """A record whose prompts include one the judged rows hold, frozen at or after the judged rows were opened or
    the judged run began, of version 1 (δ from the largest logit difference, which tail tokens set), from no positions
    or no prompts, or with a negative δ is refused by name, so an allowance tuned on the rows it judges, or no
    allowance at all, never judges them."""
    out = frozen_record(tmp_path)
    if forged is not None:
        out.write_bytes(msgspec.json.encode(msgspec.json.decode(out.read_bytes()) | forged))
    with pytest.raises((RecordError, msgspec.ValidationError), match=refused):
        read_record(out, Calibration, judged_rows(tmp_path, prompt, opened_at), since)


CELL: Final = Statistics(
    positions=51_200,
    prompts=100,
    top1_agreement=0.97,
    disagreements=1_536,
    non_finite_rows=0,
    decisive_disagreements=0,
    kl_median=2e-4,
    kl_p99=1e-2,
    nll_mean_difference=0.0,
    nll_mean_absolute_difference=2e-3,
    reference_nll=1.0,
    logit_difference_p999=13.0,
    top_two_gap_change=5.0,
    smaller_gap_at_flips=1.8,
)
FLOOR: Final = Floor(
    version=1,
    kl_median=1e-4,
    kl_p99=5e-3,
    nll_mean_absolute_difference=1e-3,
    top1_agreement=0.9998,
    logit_difference_p999=0.05,
    positions=51_200,
    prompts=(DIGEST,),
    frozen_at=START,
)


@pytest.mark.unit
@pytest.mark.assertion("TEACHERGATE-1")
@pytest.mark.parametrize(
    ("cell", "floor", "failures"),
    [
        pytest.param(CELL, FLOOR, (), id="top1-at-97-percent-passes"),
        pytest.param(msgspec.structs.replace(CELL, kl_median=3.1e-4), FLOOR, ("kl_median",), id="kl-median-past"),
        pytest.param(msgspec.structs.replace(CELL, kl_p99=1.6e-2), FLOOR, ("kl_p99",), id="kl-p99-past"),
        pytest.param(
            msgspec.structs.replace(CELL, nll_mean_absolute_difference=3.1e-3),
            FLOOR,
            ("nll_mean_absolute_difference",),
            id="mean-absolute-dnll-past-with-a-mean-of-zero",
        ),
        pytest.param(
            msgspec.structs.replace(CELL, decisive_disagreements=1),
            FLOOR,
            ("decisive_disagreements",),
            id="one-decisive-disagreement",
        ),
        pytest.param(
            msgspec.structs.replace(CELL, decisive_disagreements=None),
            FLOOR,
            ("decisive_disagreements",),
            id="no-calibration",
        ),
        pytest.param(msgspec.structs.replace(CELL, kl_p99=1.0), None, (), id="the-identity-check-holds-d-alone"),
        pytest.param(
            msgspec.structs.replace(CELL, nll_mean_absolute_difference=math.nan),
            FLOOR,
            ("non_finite_statistics", "nll_mean_absolute_difference"),
            id="a-nan-dnll-from-a-nan-logit",
        ),
        pytest.param(
            msgspec.structs.replace(CELL, kl_p99=math.inf), None, ("non_finite_statistics",), id="identity-infinite-kl"
        ),
    ],
)
def test_the_rule_holds_a_cell_to_no_decisive_disagreement_and_three_times_the_floor(cell, floor, failures):
    """The model check passes a cell with no decisive disagreement whose KL median, KL p99 and mean |dNLL| are each
    within three times the floor's (3e-4, 1.5e-2, 3e-3), whatever its top-1 agreement, and fails each criterion
    past its bound, one decisive disagreement, and a cell with no count of them; the identity check holds D alone. A
    verdict that bars top-1, takes the floor unscaled, holds the signed mean dNLL, ignores a decisive disagreement or
    passes a missing count or a NaN statistic, which compares false with any bound, fails."""
    found = verdict(cell, floor)
    assert found.failures == failures
    if floor is not None:
        assert (found.kl_median, found.kl_p99, found.nll_mean_absolute_difference) == pytest.approx(
            (3e-4, 1.5e-2, 3e-3)
        )


def calibration_file(path: Path, delta: float, *, model: bool = False) -> Path:
    """A calibration of δ `delta`, the model check's or the identity check's, frozen a minute before START from
    another prompt than any judged here."""
    record = (
        model_record(delta, at=EARLIER)
        if model
        else Calibration(
            version=CALIBRATION_VERSION,
            delta=delta,
            quantile=0.9999,
            positions=1,
            prompts=(DIGEST,),
            frozen_at=EARLIER,
        )
    )
    path.write_bytes(msgspec.json.encode(record))
    return path


def continuations_file(
    path: Path, prompts: Sequence[tuple[int, ...]] = PROMPTS, continuations: Sequence[tuple[int, ...]] = CONTINUATIONS
) -> Path:
    """The continuations of `prompts` and `continuations`, PROMPTS and CONTINUATIONS by default, as a reference run
    writes them, the lines `a`, `b` and on."""
    lines = [
        Continuation(
            id=name, occurrence=0, gates_label="prose", prompt_ids=prompt, continuation=tokens, temperature=0.0, seed=7
        )
        for name, prompt, tokens in zip("abcdef", prompts, continuations, strict=False)
    ]
    path.write_bytes(b"".join(msgspec.json.encode(line) + b"\n" for line in lines))
    return path


@pytest.mark.unit
@pytest.mark.assertion("TEACHERGATE-1")
def test_a_failing_check_exits_1_and_writes_its_report_beside_the_json(tmp_path):
    """`compare`'s identity check of the six positions, whose one disagreement is a reversal of a top-two gap above
    0.229 logits, exits 1 at a δ of 0.1 and writes, beside its JSON, a report naming the decisive disagreement's
    workload line and position, the text before it in the model's own decoding, and both rows' top tokens; at a δ of
    3 it exits 0 with no report, and an output path naming its own judged rows is refused, the rows unchanged. A
    command that passes a decisive flip, writes no report, or quotes another position's text fails."""
    write(tmp_path / "reference.bin", entries(REFERENCE))
    judged = tmp_path / "judged.bin"
    write(judged, entries(JUDGED))
    before = judged.read_bytes()
    lines = ["--continuations", str(continuations_file(tmp_path / "continuations.jsonl"))]
    cell = ["compare", str(tmp_path / "reference.bin"), str(judged), "--check", "identity", *lines]
    tight, wide = calibration_file(tmp_path / "tight.json", 0.1), calibration_file(tmp_path / "wide.json", 3.0)
    decode = model_plugin(TINY_ID).chat_text(TINY_ID).text

    status = main([*cell, "--calibration", str(tight), "--out", str(tmp_path / "out.json")])

    written = msgspec.json.decode((tmp_path / "out.json").read_bytes(), type=Comparison)
    report = (tmp_path / "out.md").read_text(encoding="utf-8")
    assert (status, written.verdict.failures, written.statistics.decisive_disagreements) == (
        1,
        ("decisive_disagreements",),
        1,
    )
    assert "## 1. decisive flip: b#0 (prose), position 4" in report
    assert decode([1, 5, 9, 2, 4]) in report
    assert "| decisive disagreements | 1 | 0 |" in report
    assert f"Teacher token `{decode([4])!r}` (id 4)" in report
    assert main([*cell, "--calibration", str(wide), "--out", str(tmp_path / "passed.json")]) == 0
    assert not (tmp_path / "passed.md").exists()
    with pytest.raises(FileExistsError, match=r"judged\.bin"):
        main([*cell, "--calibration", str(wide), "--out", str(judged)])
    assert judged.read_bytes() == before


def failing_cell(tmp_path: Path, lines: Path) -> list[str]:
    """The identity check's command line for the six positions, whose one reversal is decisive at a δ of 0.1, with
    the continuations at `lines`."""
    write(tmp_path / "reference.bin", entries(REFERENCE))
    write(tmp_path / "judged.bin", entries(JUDGED))
    records = ["--calibration", str(calibration_file(tmp_path / "c.json", 0.1)), "--continuations", str(lines)]
    return ["compare", str(tmp_path / "reference.bin"), str(tmp_path / "judged.bin"), "--check", "identity", *records]


@pytest.mark.unit
@pytest.mark.assertion("TEACHERGATE-1")
@pytest.mark.parametrize(("there", "left_out"), [("out.json", "out.md"), ("out.md", "out.json")], ids=["json", "md"])
def test_a_failing_cell_whose_output_is_already_there_writes_neither_file(tmp_path, there, left_out):
    """A failing cell whose JSON, or whose report, an earlier run left at its --out is refused before either is
    written, so a failure's report never stands beside another run's passing JSON. A command that checks only the
    JSON, at its own write, writes the report first and fails."""
    cell = failing_cell(tmp_path, continuations_file(tmp_path / "continuations.jsonl"))
    (tmp_path / there).write_text("an earlier run's", encoding="utf-8")

    with pytest.raises(FileExistsError, match=there.replace(".", r"\.")):
        main([*cell, "--out", str(tmp_path / "out.json")])

    assert not (tmp_path / left_out).exists()


@pytest.mark.unit
@pytest.mark.assertion("TEACHERGATE-1")
def test_a_failure_whose_report_cant_name_its_rows_leaves_no_json(tmp_path):
    """A failing cell compared with the continuations of other prompts is refused naming the prompt of the row it
    can't show, and leaves no JSON, so a rerun with the right file at the same --out isn't stopped by a result with no
    report. A command that writes the JSON before the report, or fails on a bare KeyError, fails."""
    other = continuations_file(tmp_path / "other.jsonl", [(8, 8, 8)], [(0, 0, 0)])

    with pytest.raises(ReportError, match=f"prompt {token_digest(PROMPTS[1]).hex()} for its row at position 4"):
        main([*failing_cell(tmp_path, other), "--out", str(tmp_path / "out.json")])

    assert not (tmp_path / "out.json").exists()


# why: 150 positions whose rows each put token 0, then token 1, ten logits ahead, so every one is a decisive flip, more
# than the hundred the report once kept
CONFIDENT: Final = torch.tensor([[10.0, 0.0, -5.0, -5.0, -5.0]]).repeat(150, 1)


@pytest.mark.unit
@pytest.mark.assertion("TEACHERGATE-1")
def test_the_report_shows_every_decisive_flip(tmp_path):
    """A cell of 150 positions, each a confident reversal, fails with all 150 in its report, the last as its 150th
    section. A report that keeps the first hundred fails."""
    teacher = (0,) * len(CONFIDENT)
    write(tmp_path / "reference.bin", [((7,), teacher, 0, teacher, CONFIDENT)])
    write(tmp_path / "judged.bin", [((7,), teacher, 0, teacher, CONFIDENT[:, [1, 0, 2, 3, 4]])])
    lines = continuations_file(tmp_path / "continuations.jsonl", [(7,)], [teacher])
    records = ["--calibration", str(calibration_file(tmp_path / "c.json", 0.1)), "--continuations", str(lines)]
    cell = ["compare", str(tmp_path / "reference.bin"), str(tmp_path / "judged.bin"), "--check", "identity", *records]

    status = main([*cell, "--out", str(tmp_path / "out.json")])

    report = (tmp_path / "out.md").read_text(encoding="utf-8")
    assert (status, report.count("decisive flip: a#0")) == (1, 150)
    assert "## 150. decisive flip: a#0 (prose), position 149" in report


@pytest.mark.unit
@pytest.mark.assertion("TEACHERGATE-1")
def test_a_comparison_that_cant_report_a_failure_writes_nothing(tmp_path):
    """Rows of a real checkpoint compared with no `--checkpoint-folder`, whose tokenizer the report needs, are refused
    before anything is written, so a rerun with the folder and the same `--out` isn't stopped by a JSON whose report
    never came. A command that writes the JSON first leaves one behind and fails."""
    write(tmp_path / "reference.bin", entries(REFERENCE), model_id=FLASH_0731_ID)
    write(tmp_path / "judged.bin", entries(JUDGED), model_id=FLASH_0731_ID)
    records = ["--calibration", str(calibration_file(tmp_path / "c.json", 0.1))]
    records += ["--continuations", str(continuations_file(tmp_path / "continuations.jsonl"))]
    cell = ["compare", str(tmp_path / "reference.bin"), str(tmp_path / "judged.bin"), "--check", "identity", *records]

    with pytest.raises(CheckpointError, match="folder_not_given"):
        main([*cell, "--out", str(tmp_path / "out.json")])

    assert not (tmp_path / "out.json").exists()


@pytest.mark.unit
@pytest.mark.assertion("TEACHERGATE-1")
def test_compare_holds_a_cell_to_the_floor_frozen_before_it(tmp_path):
    """A floor frozen by `floor` from PROMPTS' rows holds a later cell of another prompt to three times its KL median,
    KL p99 and mean |dNLL|; the same floor is refused for rows of its own prompts."""
    write(tmp_path / "reference.bin", entries(REFERENCE))
    write(tmp_path / "held-out.bin", entries(JUDGED))
    floor = tmp_path / "floor.json"
    reference, held_out = str(tmp_path / "reference.bin"), str(tmp_path / "held-out.bin")
    assert main(["floor", reference, held_out, "--out", str(floor)]) == 0
    later = datetime.now(UTC) + timedelta(days=1)
    gate = [((8, 8, 8), (0,), 2, (0,), REFERENCE[:1])]
    write(tmp_path / "gate-reference.bin", gate)
    write(tmp_path / "gate.bin", gate, opened_at=later)
    records = ["--floor", str(floor), "--calibration", str(calibration_file(tmp_path / "c.json", 2.67, model=True))]
    records += ["--continuations", str(continuations_file(tmp_path / "continuations.jsonl"))]
    cell = ["compare", str(tmp_path / "gate-reference.bin"), str(tmp_path / "gate.bin"), "--check", "model", *records]
    assert main([*cell, "--out", str(tmp_path / "cell.json")]) == 0
    found = msgspec.json.decode((tmp_path / "cell.json").read_bytes(), type=Comparison).verdict
    frozen = msgspec.json.decode(floor.read_bytes(), type=Floor)
    assert (found.check, found.kl_median, found.kl_p99, found.nll_mean_absolute_difference) == pytest.approx(
        ("model", 3 * frozen.kl_median, 3 * frozen.kl_p99, 3 * frozen.nll_mean_absolute_difference)
    )
    with pytest.raises(RecordError, match="include 2 of the judged"):
        main(["compare", reference, held_out, "--check", "model", *records, "--out", str(tmp_path / "own.json")])


# why: a compare line whose files and records are named, its check and what goes with it left to each case
COMPARE: Final = ["compare", "a", "b", "--out", "o", "--calibration", "k", "--continuations", "l"]


@pytest.mark.unit
@pytest.mark.assertion("TEACHERGATE-1")
@pytest.mark.parametrize(
    "named",
    [
        pytest.param(
            [*COMPARE, "--check", "identity", "--judged-since", "2026-11-03T11:59"], id="a-time-with-no-offset"
        ),
        pytest.param([*COMPARE, "--check", "model"], id="a-model-check-with-no-floor"),
        pytest.param([*COMPARE, "--check", "identity", "--floor", "f"], id="an-identity-check-with-a-floor"),
        pytest.param(["calibrate", "a", "b", "--out", "c", "--check", "model"], id="a-model-record-with-no-margin"),
        pytest.param(
            ["calibrate", "a", "b", "--out", "c", "--check", "identity", "--margin", "2"], id="an-identity-margin"
        ),
        pytest.param(["calibrate", "a", "b", "--out", "c", "--check", "model", "--margin", "nan"], id="a-nan-margin"),
        pytest.param(["calibrate", "a", "b", "--out", "c", "--check", "model", "--margin", "0"], id="a-zero-margin"),
    ],
)
def test_the_command_refuses_a_line_the_rule_cant_judge(named):
    """`compare` refuses a judged run's start with no UTC offset, which names no instant, a model check with no floor
    and an identity check with one, and `calibrate` a model record with no margin, a NaN or a zero one, and an
    identity record with one, so neither check runs as the other and no record is frozen that no reader accepts;
    `--judged-since` with its offset reads as that instant."""
    since = parse_arguments([*COMPARE, "--check", "identity", "--judged-since", "2026-11-03T11:59Z"])
    assert since.judged_since == EARLIER
    with pytest.raises(SystemExit, match="2"):
        parse_arguments(named)


@pytest.mark.unit
@pytest.mark.assertion("TEACHERGATE-1")
@pytest.mark.parametrize(
    ("record", "golden"),
    [
        pytest.param(
            Calibration(version=2, delta=0.25, quantile=0.9999, positions=6, prompts=(DIGEST,), frozen_at=START),
            f'{{"version":2,"delta":0.25,"quantile":0.9999,"positions":6,"prompts":["{DIGEST}"],'
            '"frozen_at":"2026-11-03T12:00:00Z"}',
            id="calibration",
        ),
        pytest.param(
            model_record(3.0),
            '{"version":1,"check":"model","delta":3.0,"margin":1.5,"smaller_gap":2.0,"flips":1,"positions":6,'
            f'"prompts":["{DIGEST}"],"frozen_at":"2026-11-03T12:00:00Z"}}',
            id="model-calibration",
        ),
        pytest.param(
            FLOOR,
            '{"version":1,"kl_median":0.0001,"kl_p99":0.005,"nll_mean_absolute_difference":0.001,'
            f'"top1_agreement":0.9998,"logit_difference_p999":0.05,"positions":51200,"prompts":["{DIGEST}"],'
            '"frozen_at":"2026-11-03T12:00:00Z"}',
            id="floor",
        ),
    ],
)
def test_a_frozen_record_is_its_documented_json(record, golden):
    """Both calibrations and a floor encode to the JSON written out here by hand and decode back to themselves, so a
    record frozen today is read the same by a later reader; a renamed, reordered or retyped field fails."""
    assert msgspec.json.encode(record).decode() == golden
    assert msgspec.json.decode(golden, type=type(record)) == record


# why: one continuations line as a reference run writes it, its fields in the struct's order
LINE: Final = (
    '{"id":"p","occurrence":0,"gates_label":"prose","prompt_ids":[3,1],"continuation":[2,0],"temperature":0.0,'
    '"seed":7}'
)


@pytest.mark.unit
@pytest.mark.assertion("TEACHERGATE-1")
@pytest.mark.parametrize(
    ("lines", "refusal"),
    [
        pytest.param((LINE.replace("[2,0]", "[-1,6]"),), "continuation", id="a-negative-token"),
        pytest.param((LINE.replace("[2,0]", "[]"),), "continuation", id="an-empty-continuation"),
        pytest.param((LINE.replace('"temperature":0.0', '"temperature":-1.0'),), "temperature", id="a-negative-temp"),
        pytest.param((LINE, LINE.replace("[2,0]", "[2]")), "differ in length", id="two-lengths"),
        pytest.param((), "no continuation", id="an-empty-file"),
    ],
)
def test_a_continuations_file_no_run_can_feed_is_refused_by_name(tmp_path, lines, refusal):
    """A continuations line with a negative token, which the reference's loop would read as a position to draw, an
    empty continuation or a negative temperature is refused naming the field, and a file whose lines differ in length
    is refused whole, as is a file with no line, which a pass would serve as nothing and call whole, since one run
    feeds them all; a well-formed line reads back as written."""
    path = tmp_path / "continuations.jsonl"
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    good = tmp_path / "good.jsonl"
    good.write_text(LINE + "\n", encoding="utf-8")

    with pytest.raises((msgspec.ValidationError, ContinuationsError), match=refusal):
        read_continuations(path)
    assert read_continuations(good)[0].continuation == (2, 0)
