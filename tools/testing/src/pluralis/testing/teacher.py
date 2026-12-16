"""The teacher-forced rows a test ring's tail records, read back and compared for the correctness check.

Usage (`compare` also takes `--checkpoint-folder DIR`, for the tokenizer, `--path verify|prefill` and
`--judged-since TIME`):
    python -m pluralis.testing.teacher compare REFERENCE JUDGED --out FILE --check model|identity
        --calibration FILE [--floor FILE] --continuations FILE
    python -m pluralis.testing.teacher floor REFERENCE HELD_OUT --out FILE
    python -m pluralis.testing.teacher calibrate FIRST SECOND --out FILE --check model|identity [--margin M]

The file is the tail's `teacher-rows.bin` (`pluralis.engine.stage.teacher_rows`, which states the format), and so is
the reference's, written through the same writer. `read_rows` decodes the header strictly, refuses a header too long, a
version, a dtype or a row size this reader doesn't hold and a file cut inside a row, and maps the rows in place, so a
53 GB cell is read without a copy. Each row is one element of a structured array whose fields are the writer's, in its
order: `prompt`, `continuation` (each a SHA-256, 32 bytes), `path` (the code of `TeacherPath`), `position`, `length`,
`teacher`, `argmax`, `logprob` and `logits`.

`compare` gives the statistics below for two files, the reference's rows p and the judged rows q. Precedent:
llama.cpp's KL-divergence tool, which aligns a run's logits with its saved base logits and reports top-token agreement,
KL and the NLL difference (`tools/perplexity/perplexity.cpp`, MIT). Each judged row, on the path asked for, pairs with
the one reference row of its prompt, continuation and position, which must hold the same teacher token and continuation
length, and each judged continuation must be whole; otherwise, and for files of two models or vocabularies, a key held
twice, or a row whose argmax isn't its logits', nothing is computed (`AlignmentError`). Pairing reads the key fields
alone and the statistics read BATCH_ROWS pairs at a time, so a comparison holds two batches of logits, never a cell.
Every log-softmax runs in fp64, so a row's statistics carry an error far under 1e-9 nats whatever the logits' dtype.
The statistics:

- A, top-1 agreement: the share of positions where the two devices' argmax ids are the same, reported with no bar.
- D, the decisive disagreements: the positions where they differ and the check's rule rejects the pair, counted
  given a calibration.
- KL_t = sum_v p(v) (ln p(v) - ln q(v)) in nats, floored at 0, below which only rounding takes it, as its median and
  99th percentile.
- dNLL: the mean of ln p(x_t) - ln q(x_t), x_t the teacher token, its mean absolute value, and the reference's NLL.
- the 99.9th percentile of a position's largest absolute logit difference, reported; tail tokens set it, so it
  judges nothing.
- the top-two gap's change: the DELTA_QUANTILE quantile of |g_p - g_q|, g a row's top-two logit gap (its first logit
  less its second) at one position, the identity check's δ when the two files are two valid runs; and the largest
  min(g_p, g_q) at a position where they differ, which the model check's δ multiplies.

A percentile is the nearest rank, the k-th smallest of n for k = ceil(q n). The validation rule has two checks. The
model check (X4, P4, any teacher-forced cell against the reference, `--floor`) passes with no decisive disagreement, a
flip whose two rows both put their first token more than its calibration's δ above their second, and the KL median, KL
p99 and mean |dNLL| each at most FLOOR_MULTIPLE times the floor's. The identity check (X1, a ring's verify rows against
its decode rows) passes with no flip the both-rows near-tie rule rejects. A cell with no count of decisive
disagreements fails. The records each check reads, and why each is frozen apart from the rows it judges, are
`pluralis.testing.teacher_records`'s.

A reference run also writes its continuations (`CONTINUATIONS_FILE`, one `Continuation` a line), which a forced pass or
a held-out run feeds back and a failure's report (`pluralis.testing.teacher_report`, beside the JSON) quotes;
`read_continuations` refuses a file with no line, or whose lines differ in length, temperature or seed.
`compare` writes its output to a new file only, so it never overwrites the rows or a record it reads."""

import argparse
import errno
import itertools
import math
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Final

import msgspec
import numpy as np
import torch
from torch import Tensor

from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.config import Sourced
from pluralis.engine.executor import TeacherPath
from pluralis.engine.plugins.registry import model_plugin
from pluralis.engine.ports import ClockPort
from pluralis.engine.stage.teacher_rows import (
    HEADER_LENGTH,
    MAX_HEADER_BYTES,
    PATH_CODES,
    TEACHER_ROWS_VERSION,
    RowsHeader,
    aligned,
    row_bytes,
)
from pluralis.testing.teacher_records import (
    VERSIONS,
    Calibration,
    Floor,
    ModelCalibration,
    Nonnegative,
    freeze,
    read_record,
)
from pluralis.testing.teacher_report import write_report
from pluralis.testing.teacher_rule import Verdict, verdict

# why: the writer's ROW_FIELDS under the names the check reads, in its order and little-endian, 112 bytes
FIELDS: Final = (
    ("prompt", "V32"),
    ("continuation", "V32"),
    ("path", "<i8"),
    ("position", "<i8"),
    ("length", "<i8"),
    ("teacher", "<i8"),
    ("argmax", "<i8"),
    ("logprob", "<f8"),
)
DELTA_QUANTILE: Final = Sourced(
    value=0.9999,
    source="the identity check's both-rows rule needs δ above the larger gap at V4 "
    "Flash's floor flips, 5.54 logits; the gap change's 99.99th percentile, 6.96, clears it, its 6th largest",
)
KL_QUANTILE: Final = 0.99
# why: the reported logit-difference statistic, the floor record's field
LOGIT_DIFFERENCE_QUANTILE: Final = 0.999
# units: rows. why: two fp64 rows of V4's 129,280 logits take about 2 MB, so a batch holds about 130 MB a side
BATCH_ROWS: Final = 64
CONTINUATIONS_FILE: Final = "continuations.jsonl"
EXIT_PASS, EXIT_FAIL = 0, 1
CHECKS: Final = ("model", "identity")

type Token = Annotated[int, msgspec.Meta(ge=0)]
type Tokens = Annotated[tuple[Token, ...], msgspec.Meta(min_length=1)]


class RowsFileError(ValueError):
    """A teacher-forced rows file this reader can't read as its header describes it."""

    def __init__(self, path: Path, why: str) -> None:
        super().__init__(f"{path}: {why}")


class AlignmentError(ValueError):
    """Two rows files whose rows don't pair one for one, so no statistic of them means anything."""

    def __init__(self, reference: Path, judged: Path, why: str) -> None:
        super().__init__(f"{judged} against {reference}: {why}")


class ContinuationsError(ValueError):
    """A continuations file no run can feed: one with no line, or whose lines differ in length, temperature or seed."""

    def __init__(self, path: Path, why: str) -> None:
        super().__init__(f"{path}: {why}, so no one run feeds them")


class Continuation(msgspec.Struct, frozen=True, kw_only=True):
    """One prompt's continuation as a reference run drew it: the workload line it came from, its ids, the
    continuation's tokens, and the temperature and seed it was drawn at. Its decoder refuses an empty or negative
    token list and a negative temperature, naming the field."""

    id: str
    occurrence: int
    gates_label: str
    prompt_ids: Tokens
    continuation: Tokens
    temperature: Nonnegative
    seed: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Rows:
    """One rows file: its header and its rows, mapped from the file, read-only."""

    path: Path
    header: RowsHeader
    table: np.ndarray


class Statistics(msgspec.Struct, frozen=True, kw_only=True):
    """Formula 2 for one judged file against its reference: the positions and prompts compared, A, the positions whose
    first tokens differ, the rows with a NaN or an unmatched infinity, the decisive flips (None without a
    calibration), the KL median and p99 in nats, the mean and mean absolute dNLL in nats a token, the reference's mean
    NLL, the 99.9th percentile of a position's largest absolute logit difference, the top-two gap's change in logits at
    DELTA_QUANTILE, and the largest smaller top-two gap where first tokens differ, 0 with none."""

    positions: int
    prompts: int
    top1_agreement: float
    disagreements: int
    non_finite_rows: int
    decisive_disagreements: int | None
    kl_median: float
    kl_p99: float
    nll_mean_difference: float
    nll_mean_absolute_difference: float
    reference_nll: float
    logit_difference_p999: float
    top_two_gap_change: float
    smaller_gap_at_flips: float


class Comparison(msgspec.Struct, frozen=True, kw_only=True):
    """What `compare` writes: the statistics and the verdict."""

    statistics: Statistics
    verdict: Verdict


def row_dtype(header: RowsHeader) -> np.dtype:
    """The structured dtype of one row of a file with `header`: the writer's fields, then the logits."""
    logits = np.dtype(header.logits_dtype).newbyteorder("<")
    names = [*(name for name, _ in FIELDS), "logits"]
    formats: list[object] = [*(kind for _, kind in FIELDS), (logits, (header.vocab_size,))]
    offsets = [0, *itertools.accumulate(np.dtype(kind).itemsize for _, kind in FIELDS)]
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": header.row_bytes})


def read_rows(path: Path) -> Rows:
    """The rows of the file at `path`. msgspec refuses a header that doesn't decode, a logits dtype other than
    float32 and float64 among them, naming the field, and `RowsFileError` a header past MAX_HEADER_BYTES, another
    version, a row size the header's vocabulary and dtype don't give, and a file cut inside a row."""
    with path.open("rb") as handle:
        (length,) = HEADER_LENGTH.unpack(handle.read(HEADER_LENGTH.size))
        if length > MAX_HEADER_BYTES:
            raise RowsFileError(path, f"a header of {length} bytes, past the {MAX_HEADER_BYTES} a header holds")
        header = msgspec.json.decode(handle.read(length), type=RowsHeader)
    if header.version != TEACHER_ROWS_VERSION:
        raise RowsFileError(path, f"version {header.version}, and this reader reads {TEACHER_ROWS_VERSION}")
    if header.row_bytes != row_bytes(header.vocab_size, np.dtype(header.logits_dtype).itemsize):
        raise RowsFileError(path, f"rows of {header.row_bytes} bytes, which its vocabulary and dtype don't give")
    start = aligned(HEADER_LENGTH.size + length)
    body = path.stat().st_size - start
    if body % header.row_bytes:
        raise RowsFileError(path, f"{body} bytes of rows, not a whole number of {header.row_bytes}-byte rows")
    count = body // header.row_bytes
    if not count:
        return Rows(path=path, header=header, table=np.empty(0, dtype=row_dtype(header)))
    table = np.memmap(path, dtype=row_dtype(header), mode="r", offset=start, shape=(count,))
    return Rows(path=path, header=header, table=table)


def read_continuations(path: Path) -> list[Continuation]:
    """Every line of a continuations file, in file order; msgspec's `DecodeError` names a line it refuses, `$[i]` for
    line i + 1, and `ContinuationsError` a file with no line or whose lines differ in length, temperature or seed."""
    lines = path.read_bytes().splitlines()
    found = msgspec.json.decode(b"[" + b",".join(lines) + b"]", type=list[Continuation])
    if not found:
        raise ContinuationsError(path, "it holds no continuation")
    if len({(len(line.continuation), line.temperature, line.seed) for line in found}) > 1:
        raise ContinuationsError(path, "its continuations differ in length, temperature or seed")
    return found


def prompt_digests(rows: Rows, chosen: np.ndarray | None = None) -> set[str]:
    """The prompts of the `chosen` rows, every row when None, each by its digest in hex, as a workload names it."""
    prompts = rows.table["prompt"] if chosen is None else rows.table["prompt"][chosen]
    return {bytes(prompt).hex() for prompt in prompts}


def _keys(table: np.ndarray, chosen: np.ndarray) -> list[tuple[bytes, bytes, int]]:
    """Each chosen row's key, its prompt's and its continuation's digests and its position, read from those fields
    alone, so no row's logits are copied."""
    prompts, continuations = table["prompt"][chosen], table["continuation"][chosen]
    positions = table["position"][chosen].tolist()
    return list(zip(map(bytes, prompts), map(bytes, continuations), positions, strict=True))


def pairs(reference: Rows, judged: Rows, path: TeacherPath | None) -> tuple[np.ndarray, np.ndarray]:
    """The reference's and the judged file's row indices, paired, for every judged row on `path` (every row when
    None), in the judged file's order; `AlignmentError` names what keeps the files from pairing one for one."""
    ref, jud = reference.table, judged.table
    named = reference.path, judged.path
    for field in ("model_id", "vocab_size"):
        if getattr(reference.header, field) != getattr(judged.header, field):
            raise AlignmentError(*named, f"the files' {field} differ")
    chosen = np.arange(len(jud)) if path is None else np.flatnonzero(jud["path"] == PATH_CODES[path])
    if not chosen.size:
        raise AlignmentError(*named, f"no judged row on the {path} path")
    held = {key: index for index, key in enumerate(_keys(ref, np.arange(len(ref))))}
    wanted = _keys(jud, chosen)
    if len(held) != len(ref) or len(set(wanted)) != len(wanted):
        raise AlignmentError(*named, "a row's prompt, continuation and position are held twice")
    missing = [key[2] for key in wanted if key not in held]
    if missing:
        raise AlignmentError(
            *named, f"{len(missing)} judged rows the reference lacks, the first at position {missing[0]}"
        )
    matched = np.array([held[key] for key in wanted], dtype=np.int64)
    for field in ("teacher", "length"):
        if not np.array_equal(ref[field][matched], jud[field][chosen]):
            raise AlignmentError(*named, f"paired rows whose {field} differs")
    counts = Counter(key[:2] for key in wanted)
    lengths = dict(zip((key[:2] for key in wanted), jud["length"][chosen].tolist(), strict=True))
    if any(counts[sequence] != length for sequence, length in lengths.items()):
        raise AlignmentError(*named, "a judged continuation is cut short of its length")
    return matched, chosen


def top_two_gap(logits: Tensor) -> Tensor:
    """Each row's first logit less its second, in the logits' dtype."""
    top = logits.topk(2, dim=-1).values
    return top[..., 0] - top[..., 1]


def near_tie(a: Tensor, b: Tensor, delta: float) -> bool:
    """Whether rows `a` and `b` of logits pass the near-tie rule: their first tokens, the lowest id among equal
    logits, are the same, or each row ranks the other's first token second, ties included, within `delta` of its own
    first."""
    first_a, first_b = int(a.argmax()), int(b.argmax())
    return first_a == first_b or (_second(a, first_a, first_b, delta) and _second(b, first_b, first_a, delta))


def _second(row: Tensor, first: int, other: int, delta: float) -> bool:
    """Whether `row` ranks `other` second after `first`, and the two are at most `delta` apart."""
    rest = row.clone()
    rest[first] = -math.inf
    return bool(row[other] == rest.max()) and float(row[first] - row[other]) <= delta


def decisive(calibration: Calibration | ModelCalibration, a: Tensor, b: Tensor) -> bool:
    """Whether rows `a` and `b`, whose first tokens differ, disagree decisively under the rule `calibration` serves:
    for the model check both put their first token more than δ above their second, for the identity check the
    both-rows near-tie rule rejects them."""
    if isinstance(calibration, ModelCalibration):
        return float(top_two_gap(a)) > calibration.delta and float(top_two_gap(b)) > calibration.delta
    return not near_tie(a, b, calibration.delta)


def nearest_rank(values: np.ndarray, quantile: float) -> float:
    """The k-th smallest of n values for k = ceil(quantile n), at least the first."""
    return float(np.sort(values)[max(math.ceil(quantile * values.size), 1) - 1])


@dataclass(frozen=True, slots=True, kw_only=True)
class Measured:
    """Formula 2's statistics for a judged file, each judged row's KL in nats, largest absolute logit difference and
    top-two gap's change in logits, in the judged file's order, and the decisive disagreements and the non-finite
    rows, each as pairs of the reference's and the judged file's row indices."""

    statistics: Statistics
    kl: np.ndarray
    logit_difference: np.ndarray
    gap_change: np.ndarray
    decisive: list[tuple[int, int]]
    non_finite: list[tuple[int, int]]


type Allowance = Calibration | ModelCalibration | None


def compare(
    reference: Rows, judged: Rows, *, path: TeacherPath | None = None, calibration: Allowance = None
) -> Statistics:
    """Formula 2 for the judged rows on `path` against the reference's, D only with a `calibration`."""
    return measure(reference, judged, path=path, calibration=calibration).statistics


def measure(
    reference: Rows, judged: Rows, *, path: TeacherPath | None = None, calibration: Allowance = None
) -> Measured:
    """Formula 2 for the judged rows on `path` against the reference's, D only with a `calibration`, with each row's
    KL, largest absolute logit difference and top-two gap's change."""
    matched, chosen = pairs(reference, judged, path)
    ref, jud = reference.table, judged.table
    count = chosen.size
    kl, dnll, nll, spread, gap_change, smaller = (np.empty(count) for _ in range(6))
    found: list[tuple[int, int]] = []
    broken: list[tuple[int, int]] = []
    for start in range(0, count, BATCH_ROWS):
        span = slice(start, start + BATCH_ROWS)
        p_logits = torch.as_tensor(np.ascontiguousarray(ref["logits"][matched[span]])).double()
        q_logits = torch.as_tensor(np.ascontiguousarray(jud["logits"][chosen[span]])).double()
        for logits, table, rows in ((p_logits, ref, matched[span]), (q_logits, jud, chosen[span])):
            if not torch.equal(logits.argmax(dim=-1), torch.as_tensor(table["argmax"][rows])):
                raise AlignmentError(reference.path, judged.path, "a row whose argmax isn't its logits' argmax")
        # why: a NaN, or an infinity the other side doesn't hold at the same token, is a broken row whatever its
        # statistics; the same infinity on both sides is a masked token, which the rule allows
        unequal = (~p_logits.isfinite() | ~q_logits.isfinite()) & (p_logits != q_logits)
        rows_broken = np.flatnonzero(unequal.any(dim=-1).numpy()).tolist()
        broken += [(int(matched[start + row]), int(chosen[start + row])) for row in rows_broken]
        log_p, log_q = torch.log_softmax(p_logits, dim=-1), torch.log_softmax(q_logits, dim=-1)
        terms = torch.where(log_p > -math.inf, log_p.exp() * (log_p - log_q), 0.0)
        kl[span] = terms.sum(dim=-1).clamp_min(0.0).numpy()
        teacher = torch.as_tensor(jud["teacher"][chosen[span]]).unsqueeze(-1)
        on_p, on_q = log_p.gather(-1, teacher).squeeze(-1), log_q.gather(-1, teacher).squeeze(-1)
        dnll[span], nll[span] = (on_p - on_q).numpy(), (-on_p).numpy()
        spread[span] = (p_logits - q_logits).abs().amax(dim=-1).numpy()
        gap_p, gap_q = top_two_gap(p_logits), top_two_gap(q_logits)
        gap_change[span], smaller[span] = (gap_p - gap_q).abs().numpy(), torch.minimum(gap_p, gap_q).numpy()
        if calibration is not None:
            # why: rows whose argmax ids agree pass the rule, so only the disagreements are read
            split = np.flatnonzero(ref["argmax"][matched[span]] != jud["argmax"][chosen[span]]).tolist()
            kept = [row for row in split if decisive(calibration, p_logits[row], q_logits[row])]
            found += [(int(matched[start + row]), int(chosen[start + row])) for row in kept]
    agreement = ref["argmax"][matched] == jud["argmax"][chosen]
    statistics = Statistics(
        positions=count,
        prompts=len(prompt_digests(judged, chosen)),
        top1_agreement=float(agreement.mean()),
        disagreements=int((~agreement).sum()),
        non_finite_rows=len(broken),
        decisive_disagreements=None if calibration is None else len(found),
        kl_median=nearest_rank(kl, 0.5),
        kl_p99=nearest_rank(kl, KL_QUANTILE),
        nll_mean_difference=float(dnll.mean()),
        nll_mean_absolute_difference=float(np.abs(dnll).mean()),
        reference_nll=float(nll.mean()),
        logit_difference_p999=nearest_rank(spread, LOGIT_DIFFERENCE_QUANTILE),
        top_two_gap_change=nearest_rank(gap_change, DELTA_QUANTILE.value),
        smaller_gap_at_flips=float(smaller[~agreement].max()) if (~agreement).any() else 0.0,
    )
    return Measured(
        statistics=statistics, kl=kl, logit_difference=spread, gap_change=gap_change, decisive=found, non_finite=broken
    )


def report_failure(  # why: the report reads both files, the measures, the verdict, the text and its decoder
    out: Path,
    reference: Rows,
    judged: Rows,
    measured: Measured,
    comparison: Comparison,
    lines: Sequence[Continuation],
    text: Callable[[list[int]], str],
) -> str | None:
    """The report of a failed `comparison` written to `out` (`teacher_report.write_report`), each decisive flip and
    then each non-finite row, and its text; None, with nothing written, when the comparison passed."""
    if not comparison.verdict.failures:
        return None
    shown = [("decisive flip", *pair) for pair in measured.decisive]
    shown += [("non-finite row", *pair) for pair in measured.non_finite]
    return write_report(out, reference, judged, shown, comparison, lines, text)


def calibrate(first: Rows, second: Rows, out: Path, clock: ClockPort) -> Calibration:
    """The identity check's δ, the top-two gap's change at DELTA_QUANTILE between two valid runs' rows of the
    calibration prompts (`first` paired with `second`), frozen at `out` with the clock's wall time."""
    statistics = compare(second, first)
    record = Calibration(
        version=VERSIONS[Calibration],
        delta=statistics.top_two_gap_change,
        quantile=DELTA_QUANTILE.value,
        positions=statistics.positions,
        prompts=tuple(sorted(prompt_digests(first))),
        frozen_at=clock.wall(),
    )
    return freeze(record, out)


def calibrate_model(first: Rows, second: Rows, out: Path, clock: ClockPort, margin: float) -> ModelCalibration:
    """The model check's δ, `margin` times the largest of the smaller top-two gaps at the flips between two valid
    runs' rows of the calibration prompts (the reference's held-out run paired with the reference), frozen at `out`
    with the clock's wall time."""
    statistics = compare(second, first)
    record = ModelCalibration(
        version=VERSIONS[ModelCalibration],
        check="model",
        delta=margin * statistics.smaller_gap_at_flips,
        margin=margin,
        smaller_gap=statistics.smaller_gap_at_flips,
        flips=statistics.disagreements,
        positions=statistics.positions,
        prompts=tuple(sorted(prompt_digests(first))),
        frozen_at=clock.wall(),
    )
    return freeze(record, out)


def freeze_floor(reference: Rows, held_out: Rows, out: Path, clock: ClockPort) -> Floor:
    """The noise floor, the held-out run's rows against the reference's, frozen at `out` with the clock's wall time."""
    statistics = compare(reference, held_out)
    record = Floor(
        version=VERSIONS[Floor],
        kl_median=statistics.kl_median,
        kl_p99=statistics.kl_p99,
        nll_mean_absolute_difference=statistics.nll_mean_absolute_difference,
        top1_agreement=statistics.top1_agreement,
        logit_difference_p999=statistics.logit_difference_p999,
        positions=statistics.positions,
        prompts=tuple(sorted(prompt_digests(held_out))),
        frozen_at=clock.wall(),
    )
    return freeze(record, out)


def _margin(text: str) -> float:
    """A finite margin above 0; any other is refused by name, since it freezes a record no reader accepts."""
    margin = float(text)
    if not (math.isfinite(margin) and margin > 0):
        detail = f"{text!r} is not a finite margin above 0"
        raise argparse.ArgumentTypeError(detail)
    return margin


def _instant(text: str) -> datetime:
    """An ISO 8601 time with its UTC offset; one without is refused by name, since it names no instant."""
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        detail = f"{text!r} has no UTC offset, such as +00:00 or Z"
        raise argparse.ArgumentTypeError(detail)
    return moment


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of `compare`, `floor` and `calibrate`."""
    parser = argparse.ArgumentParser(
        prog="python -m pluralis.testing.teacher", description="Compare teacher-forced rows and freeze their records."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    comparing = commands.add_parser("compare", help="formula 2 and the rule for judged rows against a reference's")
    comparing.add_argument("reference", type=Path, help="the reference's rows file")
    comparing.add_argument("judged", type=Path, help="the judged rows file")
    comparing.add_argument("--out", type=Path, required=True, help="the comparison's JSON, a file not there yet")
    comparing.add_argument(
        "--check", choices=CHECKS, required=True, help="model: D and the floor's bounds; identity: D alone"
    )
    comparing.add_argument("--path", choices=[path.value for path in TeacherPath], help="the judged cell's path")
    comparing.add_argument("--calibration", type=Path, required=True, help="the check's frozen calibration, for D")
    comparing.add_argument("--floor", type=Path, help="the frozen noise floor, for the model check and it alone")
    comparing.add_argument(
        "--continuations", type=Path, required=True, help="the reference run's continuations, for a failure's report"
    )
    comparing.add_argument(
        "--checkpoint-folder",
        type=Path,
        help="the folder of the model's pinned tokenizer, which a real model's rows need",
    )
    comparing.add_argument(
        "--judged-since", type=_instant, help="when the judged run began, if before its rows file, with its offset"
    )
    for name, help_text, first, second in (
        ("floor", "freeze the noise floor", "the reference's rows", "its held-out run's rows"),
        (
            "calibrate",
            "freeze δ",
            "a valid run's rows of the calibration prompts (the held-out run's, or a ring's at K > 0)",
            "a second valid run's rows of them (the reference's, or the ring's at K = 0)",
        ),
    ):
        freezing = commands.add_parser(name, help=help_text)
        freezing.add_argument("first", type=Path, help=first)
        freezing.add_argument("second", type=Path, help=second)
        freezing.add_argument("--out", type=Path, required=True, help="the record, never overwritten")
        if name == "calibrate":
            freezing.add_argument("--check", choices=CHECKS, required=True, help="the check the record serves")
            freezing.add_argument("--margin", type=_margin, help="the model check's margin over the floor's flips")
    args = parser.parse_args(argv)
    if args.command == "compare" and (args.check == "model") != (args.floor is not None):
        parser.error("the model check takes --floor, and the identity check takes none")
    if args.command == "calibrate" and (args.check == "model") != (args.margin is not None):
        parser.error("the model check's calibration takes --margin, and the identity check's takes none")
    return args


def main(argv: Sequence[str]) -> int:
    """Run one command; `compare` exits 0 when the judged rows pass the rule's check, and otherwise writes the
    failure's report beside its JSON, `floor` and `calibrate` exit 0 when the record is written."""
    args = parse_arguments(argv)
    if args.command != "compare":
        first, second = read_rows(args.first), read_rows(args.second)
        written: Calibration | ModelCalibration | Floor
        if args.command == "floor":
            written = freeze_floor(first, second, args.out, SystemClock())
        elif args.check == "model":
            written = calibrate_model(first, second, args.out, SystemClock(), args.margin)
        else:
            written = calibrate(first, second, args.out, SystemClock())
        sys.stdout.write(f"{args.command}: {msgspec.json.encode(written).decode()}\n")
        return EXIT_PASS
    report = args.out.with_suffix(".md")
    for target in (args.out, report):
        if target.exists():
            raise FileExistsError(errno.EEXIST, "compare writes only new files, and this output is there", str(target))
    reference, judged = read_rows(args.reference), read_rows(args.judged)
    # why: the report's tokenizer and text are loaded before anything is written, so a run that can't report a failure
    # stops having written nothing
    text = model_plugin(judged.header.model_id, args.checkpoint_folder).chat_text(judged.header.model_id).text
    lines, since = read_continuations(args.continuations), args.judged_since
    calibration: Calibration | ModelCalibration
    if args.check == "model":
        calibration = read_record(args.calibration, ModelCalibration, judged, since)
    else:
        calibration = read_record(args.calibration, Calibration, judged, since)
    floor = None if args.floor is None else read_record(args.floor, Floor, judged, since)
    path = None if args.path is None else TeacherPath(args.path)
    measured = measure(reference, judged, path=path, calibration=calibration)
    statistics, found = measured.statistics, verdict(measured.statistics, floor)
    comparison = Comparison(statistics=statistics, verdict=found)
    # why: the JSON is written last, so it marks a comparison whose report is whole; a run stopped between the two
    # writes leaves the report alone, which a rerun at that --out refuses, so it runs again with another
    report_failure(report, reference, judged, measured, comparison, lines, text)
    with args.out.open("xb") as handle:
        handle.write(msgspec.json.encode(comparison))
    sys.stdout.write(
        f"teacher: {found.check} check over {statistics.positions} positions: D {statistics.decisive_disagreements}, "
        f"KL median {statistics.kl_median:.3g} p99 {statistics.kl_p99:.3g}, mean |dNLL| "
        f"{statistics.nll_mean_absolute_difference:.3g}, A {statistics.top1_agreement:.6f}; "
        f"failed: {', '.join(found.failures) or 'nothing'}\n"
    )
    return EXIT_FAIL if found.failures else EXIT_PASS


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
