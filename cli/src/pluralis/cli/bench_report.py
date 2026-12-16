"""A benchmark session's report: every class of each part read against its model's rate floor with a verdict, its
acceptance and stalls beside its rate, and the time to first token from the TTFT part's own buckets.

    python -m pluralis.cli.bench_report --session RUN --part NAME=DIR [--part NAME=DIR ...]
        [--ttft NAME=DIR] --out DIR

RUN is the session's run folder, where `ring-run setup` wrote its record (`ring_part.SESSION_FILE`) and its plan
(`part_resume.PLAN`), read as the CLI reads them (`ring_part.read_session`, `part_resume.model_of`). Each NAME is a
part of that session as `ring-run part` named it, `--part` its rate parts (its 20-prompt check, E2E-1 and long-output
parts) and `--ttft` its TTFT part, each name once, and each DIR that part's `bench run` folder inside RUN/parts/NAME,
where its records come home (`ring_part.brought_home`, whose archive holds it as NAME/main, so `tar -xzf
RUN/parts/NAME/records/records.tar.gz -C RUN/parts` puts it at RUN/parts/NAME/main): its `requests.jsonl`,
`result.json` and the tail's round records (`ring/<tail>/round-records.jsonl`, the tail's node id). Every part is the
session's: its record names the part, its folder is in the part's own, and its result serves the plan's model. A part
the session records as resumed from an earlier part of its name (`ring-run part --resume`) holds the records of the
requests the earlier ring served where its resume wrote them, RUN/parts/NAME/resumed/requests.jsonl, as many as the
session records, and the report joins them to the part's own, so the part counts every request the two rings served.
Nothing on the command line names them, so no report can leave them out. Each line is read as the driver's own record
(`bench_results.RequestRecord`), so a line the driver didn't write is refused, and each record file is read only where
it resolves inside its folder.

A part's classes are its first occurrences' (`bench_results.summaries`), each with its median, p10 and the median's
interval, its ends the one-sided 95% bounds (`metrics.median_lower_bound` and `metrics.median_upper_bound`), and beside
them E[C], accepted drafts per round, the share accepted, first-draft acceptance and survival at the part's K. A gate
class (`gate_classes.GATE_CLASSES`) of a model with a floor (`metrics.RATE_FLOORS_TOK_S`) takes a verdict
(`metrics.floor_verdict`) when its part is a validation run with no frame records. A diagnostic class takes none; a
part whose stages recorded frame digests or payloads takes none, nor does a working check, since their rates are no
measurement; and a model without a floor takes none for any class, the report saying why. A part takes the label its
result gives its ring (`metrics.run_label`), and a resumed part is a working check, since no gate record of the earlier
ring comes home with its held records, which `metrics.run_label` reads as a working check. `reproduce` reports a part
under the label of every ring that served it instead, from its record, which describes each (`part_rings`).

A class's stalls come from the tail's round records (`metrics.stalls`): R0 is the part's median decode round from its
issue to its completion on the coordinator's clock, and a session's gaps are the seconds between the completions of its
consecutive records that committed a token, which are its deliveries. A resumed part's held requests have no round
record here, so its stalls are its own ring's, its held requests counted apart. The time to first token comes from the
TTFT part alone, each bucket of uncached prompt tokens with its count (`metrics.first_tokens`): the E2E-1 part's short
prompts would fill the smallest bucket and flatter its p95, so no rate part's first tokens join it. Each request is
timed to its first content event (`ttft_s`), the benchmark's TTFT, when every request the buckets hold records one,
as a run through the endpoint does, and to its first delivery (`first_token_s`) otherwise, the report naming which.

The report goes to `report.json` and `report.txt` in the --out folder and to stdout, exit 0. Refused at parse, exit 2:
no session, no part and a name given twice. Refused before anything is written: by the CLI's own readers
(`PreconditionError`), a run folder holding no session record or no plan; and by `PartError`, a part the session holds
no record of, a part folder outside RUN/parts/NAME, missing one of its records or holding one that resolves outside
it, a result serving another model than the plan, a request file holding another count of lines than its result
counts, a resumed part's held records missing or of another count than its session records, and a request a part's
records and its held records name more than once; and by msgspec's `ValidationError`, a result whose stages aren't
node ids, at least one. The precedent is `bench compare` (`pluralis.testing.compare`), which reads run folders the
same way.
"""

import argparse
import itertools
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Annotated, Final

import msgspec

from pluralis.cli import metrics
from pluralis.cli.bench_results import (
    ALL,
    REQUESTS_FILE,
    RESULT_FILE,
    RING_DIR,
    ROUND_RECORDS,
    ClassSummary,
    RequestRecord,
    joined_requests,
    summaries,
)
from pluralis.cli.gate_classes import GATE_CLASSES
from pluralis.cli.part_bytes import bounds_for, file_data
from pluralis.cli.part_resume import key, model_of
from pluralis.cli.ring_part import RESUMED, PartState, Session, read_session
from pluralis.cli.serve_loop import request_records
from pluralis.contracts.plan import Operation
from pluralis.contracts.round_record import RoundRecord, decode_round_record
from pluralis.contracts.scalars import Identifier

REPORT_FILE, REPORT_TEXT = "report.json", "report.txt"
# why: the folder of a session's run folder that holds each part's own, RUN/parts/NAME (`ring_part.sent_part`)
PARTS_DIR: Final = "parts"
# why: the record fields a TTFT is timed by, as report.json names them: the first content event the benchmark's TTFT
# times, and the first delivery, the one a run without the endpoint records
CONTENT_CLOCK, DELIVERY_CLOCK = "ttft_s", "first_token_s"
EXIT_PASS: Final = 0
# why: the round records' stamps are the low 32 bits of the coordinator's clock in microseconds
_WRAP: Final = 2**32
_US_PER_S: Final = 1e6


class PartError(ValueError):
    """A part whose records can't be reported: one missing, or one that disagrees with another; `reason` names it and
    `action` says what to give instead."""

    def __init__(self, reason: str, action: str) -> None:
        super().__init__(f"refused: {reason}; {action}")


class PartSettings(msgspec.Struct, frozen=True, kw_only=True):
    """The settings a part's result records that the report reads: K, the drafts a round, whether its stages
    recorded frame digests or payloads, a diagnostic whose rates bench marks as no measurement
    (`bench.summary_text`), and the temperature and top-p it applied to every request, each None for the workload's
    own."""

    draft_length: int
    frame_digests: bool
    temperature: float | None = None
    top_p: float | None = None
    # why: bench wrote no frame_payloads before it could record payloads, so a result without it recorded none
    frame_payloads: bool = False


class PartManifest(msgspec.Struct, frozen=True, kw_only=True):
    """The ring a part's result records: the model it served and its stages' node ids in ring order, the tail last,
    at least one, so the tail's round records are a path inside the part's folder."""

    model_id: str
    stages: Annotated[tuple[Identifier, ...], msgspec.Meta(min_length=1)]


class PartResult(msgspec.Struct, frozen=True, kw_only=True):
    """The fields of a part's result that the report reads, each required: its label and why, its settings, its ring
    and the count of requests it served."""

    label: metrics.Label
    label_reasons: tuple[str, ...]
    settings: PartSettings
    manifest: PartManifest
    requests: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Run:
    """The session a report reads: its run folder, its record and the model its plan serves."""

    folder: Path
    session: Session
    model_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Part:
    """One part as read: its result, the request records its own ring served and those it held of the requests an
    earlier ring served (None unless it was resumed), each in order, and the tail's round records in order."""

    result: PartResult
    records: tuple[RequestRecord, ...]
    held: tuple[RequestRecord, ...] | None
    rounds: tuple[RoundRecord, ...]

    @property
    def requests(self) -> list[RequestRecord]:
        """Every request in report order, this ring's records followed by the held ones."""
        return joined_requests(self.held or (), self.records, key, current_first=True)


@dataclass(frozen=True, slots=True, kw_only=True)
class ClassReport:
    """One class of a part: its summary, the one-sided 95% upper bound of its median, the floor it was judged against
    and its verdict (both None when no floor judges it, `unjudged` then saying why), its stalls, and its requests an
    earlier ring served, which its stalls leave out."""

    summary: ClassSummary
    upper_bound_95_tok_s: float | None
    floor_tok_s: float | None
    verdict: metrics.FloorVerdict | None
    unjudged: str | None
    stalls: metrics.Stalls
    held_requests: int


@dataclass(frozen=True, slots=True, kw_only=True)
class PartReport:
    """One part: its label and why, its K, its R0 in seconds (None without a decode round) and each class in the order
    its first request came."""

    label: metrics.Label
    label_reasons: tuple[str, ...]
    draft_length: int
    round_s: float | None
    classes: Mapping[str, ClassReport]


@dataclass(frozen=True, slots=True, kw_only=True)
class Report:
    """A session's report: the model, its floor and, without one, the line that says why no class is judged; each
    part by its name; and the TTFT part's name, the record field its first tokens are timed by and those first tokens
    by bucket, each None without a TTFT part."""

    model_id: str
    floor_tok_s: float | None
    unjudged: str | None
    parts: Mapping[str, PartReport]
    ttft_part: str | None
    ttft_clock: str | None
    first_tokens: Mapping[int, metrics.FirstTokens] | None


def read_run(folder: Path) -> Run:
    """The session in its run folder `folder`, its record and plan read as the CLI reads them; `PreconditionError` for
    a folder holding either none."""
    folder = folder.resolve()
    return Run(folder=folder, session=read_session(folder), model_id=model_of(folder))


def read_part(name: str, folder: Path, run: Run) -> Part:
    """The part `name` of the session `run` from its bench run folder and, when the session records it resumed, the
    records it held of the requests an earlier ring served (`held_records`); `PartError` for a part the session holds
    no record of, a folder outside the session's RUN/parts/NAME, a record the folder lacks or that resolves outside it,
    a result serving another model than the session's plan, a request file holding another count of lines than its
    result counts, or a request its records, with its held records, name more than once, within a file or across
    both, which the report's own views would count once (`bench_results.joined_requests`)."""
    state, own = run.session.parts.get(name), run.folder / PARTS_DIR / name
    if state is None:
        reason = f"the session in {run.folder} holds no part {name}"
        raise PartError(reason, "report the session's own parts")
    if not folder.resolve().is_relative_to(own.resolve()):
        reason = f"part {name}'s folder {folder} isn't in its session's {own}"
        raise PartError(reason, f"unpack its records archive in {own.parent} and give the folder it holds")
    result = msgspec.json.decode(_found(name, folder, Path(RESULT_FILE)).read_bytes(), type=PartResult)
    if result.manifest.model_id != run.model_id:
        served = result.manifest.model_id
        reason = f"part {name} served {served}, and its session in {run.folder} serves {run.model_id}"
        raise PartError(reason, "report the session's own parts")
    limit = bounds_for(run.folder, name).file_bytes
    records = _requests(_found(name, folder, Path(REQUESTS_FILE)), limit)
    if len(records) != result.requests:
        reason = (
            f"part {name}'s {REQUESTS_FILE} holds {len(records)} requests where its result counts {result.requests}"
        )
        raise PartError(reason, "give the part's records as its run ended")
    held = None if state.resumed_from is None else held_records(name, own, state, limit)
    counted = Counter(key(record) for record in (*records, *(held or ())))
    if twice := sorted(request for request, count in counted.items() if count > 1):
        # why: a request id is the tail's text, so `!a` writes it as `ascii` does, a terminal acting on none of it
        spelled = ", ".join(f"{request!a}#{occurrence}" for request, occurrence in twice)
        reason = f"part {name} holds {spelled} more than once in its {REQUESTS_FILE}"
        if held is None:
            raise PartError(reason, "run the part again")
        reason += " and its held records"
        raise PartError(reason, "give the session's run folder as the part's resume left it")
    tail = _found(name, folder, Path(RING_DIR, result.manifest.stages[-1], ROUND_RECORDS))
    rounds = tuple(decode_round_record(line) for line in tail.read_bytes().splitlines())
    return Part(result=result, records=records, held=held, rounds=rounds)


def held_records(name: str, own: Path, state: PartState, limit: int) -> tuple[RequestRecord, ...]:
    """The records the resumed part `name` holds of the requests an earlier ring served, read from its folder in its
    session's run folder, `own`, where `ring-run part --resume` writes them (RUN/parts/NAME/resumed/requests.jsonl),
    `state` the session's record of the part; `PartError` for a file missing or holding another count than the
    session records, so held records cut short are never joined."""
    path = _found(name, own, Path(RESUMED, REQUESTS_FILE))
    records = _requests(path, limit)
    if len(records) != state.held_records:
        reason = (
            f"part {name}'s {RESUMED}/{REQUESTS_FILE} in {own} holds {len(records)} records where its session records "
            f"{state.held_records}"
        )
        raise PartError(reason, "give the session's run folder as the part's resume left it")
    return records


def _found(name: str, folder: Path, relative: Path) -> Path:
    """The record `relative` of part `name` in `folder`, as the path it resolves to, once that is a file inside
    `folder`; a link out of it would read another part's records as this one's."""
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder.resolve()):
        reason = f"part {name}'s {relative} in {folder} resolves outside it, to {path}"
        raise PartError(reason, "give the part's records as files in its folder, not links out of it")
    if not path.is_file():
        reason = f"part {name} has no {relative} in {folder}"
        raise PartError(reason, "give the part's bench run folder with its records brought home whole")
    return path


def _requests(path: Path, limit: int) -> tuple[RequestRecord, ...]:
    lines = file_data(path, limit).splitlines()
    records = request_records(lines)
    if len(records) != len(lines):
        reason = f"{path} holds a line that isn't a request record"
        raise PartError(reason, "give the part's records as its run ended")
    return tuple(records)


def unloaded_round_s(rounds: Sequence[RoundRecord]) -> float | None:
    """R0: the median of the decode rounds' times from issue to completion, in seconds, None without one."""
    decoded = [_span_s(r.issued_us, r.completed_us) for r in rounds if r.operation is Operation.DECODE]
    return metrics.quantile(decoded, 0.5)


def gaps_by_session(rounds: Sequence[RoundRecord]) -> dict[str, list[float]]:
    """Each session's gaps in seconds between the completions of its consecutive records that committed a token."""
    completed: dict[str, list[int]] = {}
    for record in rounds:
        for row in record.rows:
            if row.committed_count:
                completed.setdefault(row.session_id, []).append(record.completed_us)
    return {session: [_span_s(a, b) for a, b in itertools.pairwise(times)] for session, times in completed.items()}


def _span_s(start_us: int, end_us: int) -> float:
    return ((end_us - start_us) % _WRAP) / _US_PER_S


def part_label(part: Part) -> tuple[metrics.Label, tuple[str, ...]]:
    """The part's label and why: its result's, or a working check for a resumed part, since no gate record of the
    earlier ring comes home with its held records."""
    if part.held is None:
        return part.result.label, part.result.label_reasons
    earlier = f"{len(part.held)} requests served by an earlier ring, whose gate record the report doesn't read"
    return metrics.Label.WORKING_CHECK, (*part.result.label_reasons, earlier)


def unjudged(label: str, floor: float | None, run_label: metrics.Label, settings: PartSettings) -> str | None:
    """Why the class `label` of a part labelled `run_label` and run with `settings` takes no verdict against its
    model's `floor`, None when it takes one: a model without a floor, a diagnostic class, frame records on or a working
    check."""
    if floor is None:
        return "not judged"
    if label not in GATE_CLASSES:
        return "diagnostic, no floor"
    if settings.frame_digests or settings.frame_payloads:
        return "not judged: frame records on"
    if run_label is not metrics.Label.VALIDATION:
        return "not judged: working check"
    return None


def floor_judged(  # why: the class, its median's two bounds, the floor, and the part's label and settings
    label: str,
    summary: ClassSummary,
    upper: float | None,
    floor: float | None,
    run_label: metrics.Label,
    settings: PartSettings,
) -> tuple[float | None, metrics.FloorVerdict | None, str | None]:
    """The floor the class `label` of a part labelled `run_label` and run with `settings` is judged against, its
    verdict on the median's one-sided 95% bounds (`summary`'s lower one and `upper`), and why it takes none
    (`unjudged`): the floor and the verdict None when it takes none, the reason None when it takes one."""
    why = unjudged(label, floor, run_label, settings)
    judged = floor if why is None else None
    verdict = None if judged is None else metrics.floor_verdict(summary.lower_bound_95_tok_s, upper, judged)
    return judged, verdict, why


def relabelled(
    report: PartReport, floor: float | None, labelled: tuple[metrics.Label, tuple[str, ...]], settings: PartSettings
) -> PartReport:
    """The part's `report` under `labelled`, its label and why, with every field that follows from the label judged
    again as `part_report` judges it (`floor_judged`): each class's floor, verdict and reason against `floor`, its part
    run with `settings`. Every measured figure stays as the report holds it."""
    run_label, reasons = labelled
    classes = {}
    for label, row in report.classes.items():
        judged, verdict, why = floor_judged(label, row.summary, row.upper_bound_95_tok_s, floor, run_label, settings)
        classes[label] = replace(row, floor_tok_s=judged, verdict=verdict, unjudged=why)
    return replace(report, label=run_label, label_reasons=reasons, classes=classes)


def part_report(part: Part, floor: float | None, labelled: tuple[metrics.Label, tuple[str, ...]]) -> PartReport:
    """The report of `part` under `labelled`, its label and why: each gate class judged against `floor` when there is
    one and the part is a validation, its held requests in its classes and out of its stalls."""
    run_label, reasons = labelled
    held = part.held or ()
    first = [r for r in part.requests if r.occurrence == 0]
    classes = {label: s for label, s in summaries(first, part.result.settings.draft_length).items() if label != ALL}
    round_s, gaps = unloaded_round_s(part.rounds), gaps_by_session(part.rounds)
    reported: dict[str, ClassReport] = {}
    for label, summary in classes.items():
        rates = [r.rate_tok_s for r in first if r.gates_label == label and r.rate_tok_s is not None]
        upper = metrics.median_upper_bound(rates)
        judged, verdict, why = floor_judged(label, summary, upper, floor, run_label, part.result.settings)
        # why: a held request's session id is the earlier ring's, which a session of this ring may also carry
        sessions = [gaps.get(r.session_id, []) for r in part.records if r.occurrence == 0 and r.gates_label == label]
        reported[label] = ClassReport(
            summary=summary,
            upper_bound_95_tok_s=upper,
            floor_tok_s=judged,
            verdict=verdict,
            unjudged=why,
            stalls=metrics.stalls(list(itertools.chain.from_iterable(sessions)), round_s),
            held_requests=sum(r.occurrence == 0 and r.gates_label == label for r in held),
        )
    return PartReport(
        label=run_label,
        label_reasons=reasons,
        draft_length=part.result.settings.draft_length,
        round_s=round_s,
        classes=reported,
    )


def timed_first_tokens(part: Part) -> tuple[str, Mapping[int, metrics.FirstTokens]]:
    """The TTFT part's first tokens by bucket beside the record field that times them: each request's first content
    event (CONTENT_CLOCK), the benchmark's TTFT, when every request the buckets hold (`metrics.ttft_bucket`) records
    one, as a run through the endpoint does, else each request's first delivery (DELIVERY_CLOCK), so the two clocks
    never mix and a warm-up the buckets leave out never picks the clock."""
    first = [r for r in part.requests if r.occurrence == 0]
    measured = [
        r for r in first if r.first_token_s is not None and metrics.ttft_bucket(r.gates_label, r.prompt_tokens)
    ]
    content = bool(measured) and all(r.ttft_s is not None for r in measured)
    times = [(r.gates_label, r.prompt_tokens, r.ttft_s if content else r.first_token_s) for r in first]
    return (CONTENT_CLOCK if content else DELIVERY_CLOCK), metrics.first_tokens(times)


def report(run: Run, parts: Sequence[tuple[str, Path]], ttft: tuple[str, Path] | None) -> Report:
    """The report of the session `run` over its rate `parts` and its TTFT part `ttft`, each a name and its folder;
    `PartError` for a part that isn't the session's or can't be read whole."""
    folders = [*parts, *([ttft] if ttft is not None else [])]
    read = {name: read_part(name, folder, run) for name, folder in folders}
    floor = metrics.RATE_FLOORS_TOK_S.get(run.model_id)
    unjudged_line = (
        f"not judged: {run.model_id} has no rate floor; its classes are reported with no verdict until one is set"
        if floor is None
        else None
    )
    timed = None if ttft is None else read[ttft[0]]
    clock, first_tokens = (None, None) if timed is None else timed_first_tokens(timed)
    return Report(
        model_id=run.model_id,
        floor_tok_s=floor,
        unjudged=unjudged_line,
        parts={name: part_report(part, floor, part_label(part)) for name, part in read.items()},
        ttft_part=None if ttft is None else ttft[0],
        ttft_clock=clock,
        first_tokens=first_tokens,
    )


def report_text(found: Report) -> str:
    """The report's lines for the operator: the floor or why there is none, each part's label, K and R0, each class's
    rate, interval and verdict with its acceptance and stalls, then the TTFT part's buckets."""
    floor = f"{found.model_id}: each gate class's median against {_number(found.floor_tok_s)} tok/s per sequence"
    lines = [found.unjudged or floor]
    for name, part in found.parts.items():
        label = part.label.value + (f": {'; '.join(part.label_reasons)}" if part.label_reasons else "")
        rounds = (
            "no decode round"
            if part.round_s is None
            else f"R0 {part.round_s:.3f} s, a stall over {metrics.STALL_ROUNDS * part.round_s:.3f} s"
        )
        lines.append(f"{name} ({label}): K = {part.draft_length}, {rounds}")
        for label_of, row in part.classes.items():
            lines.extend(_class_lines(label_of, row))
    lines.extend(_ttft_lines(found))
    return "\n".join(lines) + "\n"


def _class_lines(label: str, row: ClassReport) -> list[str]:
    summary, taken, stalled = row.summary, row.summary.acceptance, row.stalls
    rank = "no bound" if summary.lower_bound_rank is None else f"k={summary.lower_bound_rank}"
    verdict = row.unjudged if row.verdict is None else f"{row.verdict} at {_number(row.floor_tok_s)}"
    survival = "/".join(f"{share:.3f}" for share in taken.survival) or "none"
    stall_count = "none" if stalled.stalls is None else str(stalled.stalls)
    held = f" of this ring's requests, not the {row.held_requests} an earlier ring served" if row.held_requests else ""
    rate = (
        f"  {label}: n={summary.requests} rated={summary.rated} one-delivery={summary.one_delivery} "
        f"median={_number(summary.median_tok_s)} p10={_number(summary.p10_tok_s)} tok/s, interval "
        f"{_number(summary.lower_bound_95_tok_s)} to {_number(row.upper_bound_95_tok_s)} ({rank}): {verdict}"
    )
    beside = (
        f"    E[C]={_number(taken.expected_committed)} accepted/round={_number(taken.accepted_per_round)} "
        f"share={_number(taken.share_accepted)} first-draft={_number(taken.first_draft_acceptance)} "
        f"survival={survival}; stalls={stall_count} of {stalled.gaps} gaps{held}, {_number(stalled.stall_share)} of "
        f"decode seconds, p99 gap {_number(stalled.p99_gap_s)} s"
    )
    return [rate, beside]


def _ttft_lines(found: Report) -> list[str]:
    if found.first_tokens is None:
        return ["not reported: the time to first token, since no --ttft part was given; pass the session's TTFT part"]
    clock = (
        "its first content event from submission"
        if found.ttft_clock == CONTENT_CLOCK
        else "its first delivery from submission, since not every request records a first content event"
    )
    lines = [f"TTFT of part {found.ttft_part} alone, {clock}, by uncached prompt tokens:"]
    lines.extend(
        f"  up to {bucket}: n={figures.requests} p50={_number(figures.p50_s)} p95={_number(figures.p95_s)} "
        f"p99={_number(figures.p99_s)} s"
        for bucket, figures in found.first_tokens.items()
    )
    return lines


def _number(value: float | None) -> str:
    return "none" if value is None else f"{value:.3f}"


def named_part(text: str) -> tuple[str, Path]:
    """A part as NAME=DIR, its name in its session and its bench run folder; argparse turns the `ValueError` into a
    usage error."""
    name, equals, folder = text.partition("=")
    if not name or not equals or not folder:
        raise ValueError(text)
    return name, Path(folder)


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line: the session's run folder and at least one part, each name once across the rate parts and the
    TTFT part; exit 2 otherwise."""
    parser = argparse.ArgumentParser(
        prog="python -m pluralis.cli.bench_report", description="Read a session's parts against their floors."
    )
    parser.add_argument(
        "--session", type=Path, required=True, help="the session's run folder, RUN, holding its record and plan"
    )
    parser.add_argument(
        "--part",
        type=named_part,
        action="append",
        default=[],
        help="a rate part as NAME=DIR, its name in the session and its bench run folder in RUN/parts/NAME",
    )
    parser.add_argument("--ttft", type=named_part, help="the TTFT part as NAME=DIR, the TTFT figures' only source")
    parser.add_argument("--out", type=Path, required=True, help="the folder for report.json and report.txt")
    args = parser.parse_args(argv)
    names = [name for name, _ in args.part] + ([args.ttft[0]] if args.ttft is not None else [])
    if not names:
        parser.error("give --part or --ttft, at least one")
    if len(set(names)) < len(names):
        parser.error(f"each part takes one name; got {', '.join(names)}")
    return args


def main(argv: Sequence[str]) -> int:
    """Report the session's parts: write `report.json` and `report.txt` in --out and print the text."""
    args = parse_arguments(argv)
    found = report(read_run(args.session), args.part, args.ttft)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT_FILE).write_text(json.dumps(asdict(found), indent=2) + "\n", encoding="utf-8")
    text = report_text(found)
    (out / REPORT_TEXT).write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return EXIT_PASS


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
