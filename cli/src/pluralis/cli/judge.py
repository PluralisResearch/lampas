"""A rerun of a published record judged against it: its correctness, its acceptance and its rate, each class of each
part a line, and one verdict.

- Correctness, every part: its outputs correct (`record.output_problems`), its requests admitted at the published
  run's sampling and drafting rule, its K the published one's, and each request's prompt the published one's by
  SHA-256, so each pair served the same token ids.
- Acceptance, each class of each part but the check parts, whose few prompts give an interval too wide to judge: the
  rerun's E[C] over the published one's, less one, each pooled over the class's full rounds as `metrics.acceptance`
  pools them, its requests paired by id and occurrence, first occurrences alone as the report counts them. The
  interval's ends are the ALPHA and 1 - ALPHA quantiles of the statistic over RESAMPLES resamples of the pairs from a
  fixed seed (`metrics.BOOTSTRAP_SEED`), the benchmark's one-sided 95% bound on each side. A class reproduces when both
  ends sit within MARGIN, doesn't when both sit beyond one side, and is otherwise inconclusive, since missing evidence
  never reads as a pass.
- Rate, the same classes: the rerun's median rate over the published one projected onto the rerun's lap, less one,
  within RATE_MARGIN. A rate is E[C] over the round, which is the stages' own time plus the lap, so the projection
  keeps the published part's stages and swaps its lap for the rerun's, both measured from each part's round records
  (`record.measured`): the published median times its round over its round less its lap plus the rerun's lap, each
  part's round and lap those of every ring that served its requests, a resumed part's two rings or more among them
  (`part_rings`). A part served on a ring whose gate measured a hop over the bar, or none, is a working check
  (`metrics.run_label`), whose rates are no measurement, so a class's rate is judged only when both records' parts are
  validations: a rerun's working check is never within, and a published one is no rate to judge against, so neither
  reproduces, whether or not the rate gates; its line says why, and neither its line nor its record holds a
  projection or a change, nor its line our rates, since a working check is never a rate baseline.

A part the published record doesn't hold as measured has no evidence to judge against, so it is left out and the
verdict can't be `reproduced`. The verdict is `reproduced` when every part is correct, every asked part was measured in
the published record, and every class judged, at least one, reproduces with its rate within RATE_MARGIN, the rate only
while RATE_GATES; `not reproduced` when a part isn't correct, a class doesn't reproduce, or a rate that gates is
outside; `inconclusive` otherwise.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from pluralis.cli import metrics
from pluralis.cli.console import Lines
from pluralis.cli.judge_record import ClassJudged, Counted, Judged, Published
from pluralis.cli.prereg import Prereg
from pluralis.cli.provision import EXIT_FAIL, EXIT_PASS
from pluralis.cli.record import MEASURED, PartRecord, Record, Sampling, output_problems, outputs_checked, shown

# why: a rerun's margins on each class's E[C] and on its median rate
MARGIN: Final = 0.10
RATE_MARGIN: Final = 0.15
# why: whether the rate decides the verdict beside acceptance and correctness; off, the rate is still judged into the
# record and its lines
RATE_GATES: Final = True
REPRODUCED, NOT_REPRODUCED, INCONCLUSIVE = "reproduced", "not reproduced", "inconclusive"
# why: a rate's outcomes: within RATE_MARGIN of the projection, outside it, a working check's, or unmeasured
WITHIN, OUTSIDE, UNMEASURED = f"within {RATE_MARGIN:.0%}", f"outside {RATE_MARGIN:.0%}", "unmeasured"
WORKING_CHECK: Final = metrics.Label.WORKING_CHECK.value
# why: a request's (full rounds, drafts kept over j = 1 to K) in the published run, then in the rerun
type Pair = tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True, slots=True, kw_only=True)
class Against:
    """What a rerun is judged against: the published record's name and pinned SHA-256, and the record."""

    published: Published
    record: Record


@dataclass(frozen=True, slots=True, kw_only=True)
class Compared:
    """A class's E[C] compared: the pairs, the rerun's E[C] over the published one's less one and its interval's ends,
    each None without a pair, and the verdict."""

    pairs: int
    change: float | None
    low: float | None
    high: float | None
    verdict: str


def compared(pairs: Sequence[Pair]) -> Compared:
    """The comparison of a class's `pairs` (the module's acceptance); a pair whose either run has no full round
    carries no E[C] and is left out."""
    held = np.asarray([pair for pair in pairs if pair[0][0] and pair[1][0]], dtype=np.float64).reshape(-1, 2, 2)
    if not len(held):
        return Compared(pairs=0, change=None, low=None, high=None, verdict=INCONCLUSIVE)
    drawn = np.random.default_rng(metrics.BOOTSTRAP_SEED).integers(0, len(held), (metrics.RESAMPLES, len(held)))
    pooled = held[drawn].sum(axis=1)
    e_c = 1.0 + pooled[..., 1] / pooled[..., 0]
    ends = np.quantile(e_c[:, 1] / e_c[:, 0] - 1.0, [metrics.ALPHA, 1.0 - metrics.ALPHA])
    low, high = float(ends[0]), float(ends[1])
    whole = held.sum(axis=0)
    point = 1.0 + whole[:, 1] / whole[:, 0]
    verdict = (
        REPRODUCED
        if low >= -MARGIN and high <= MARGIN
        else NOT_REPRODUCED
        if low > MARGIN or high < -MARGIN
        else INCONCLUSIVE
    )
    return Compared(pairs=len(held), change=float(point[1] / point[0] - 1.0), low=low, high=high, verdict=verdict)


def judged(published: Record, rerun: Record, prereg: Prereg, parts: Sequence[str]) -> Judged:
    """The `rerun` of the preregistration `prereg`, its parts `parts` measured, judged against the `published` record
    (the module's verdict)."""
    classes: list[ClassJudged] = []
    problems: dict[str, tuple[str, ...]] = {}
    asked = [part for part in prereg.parts if part.name in parts]
    unjudged = tuple(part.name for part in asked if published.parts[part.name].status != MEASURED)
    for part in (part for part in asked if part.name not in unjudged):
        ours, theirs = published.parts[part.name], rerun.parts[part.name]
        if found := correctness(ours, theirs, checked=outputs_checked(prereg.model)):
            problems[part.name] = found
        labels = list(ours.report.classes) if ours.report is not None and not part.check else []
        classes += [judged_class(part.name, label, ours, theirs) for label in labels]
    verdicts = {row.verdict for row in classes}
    rates = {row.rate for row in classes if gating(row)} or {WITHIN}
    verdict = (
        NOT_REPRODUCED
        if problems or NOT_REPRODUCED in verdicts or OUTSIDE in rates
        else REPRODUCED
        if verdicts == {REPRODUCED} and rates == {WITHIN} and not unjudged
        else INCONCLUSIVE
    )
    return Judged(verdict=verdict, classes=tuple(classes), problems=problems, unjudged=unjudged)


def rerun_judged(
    lines: Lines, against: Against, rerun: Record, prereg: Prereg, parts: Sequence[str], status: int
) -> tuple[Judged, int]:
    """The `rerun` judged against the record in `against` (`judged`), its lines said (`lines_of`), and the run's exit
    status: `status`, but EXIT_FAIL for a run that passed with a verdict short of REPRODUCED."""
    found = judged(against.record, rerun, prereg, parts)
    for word, text in lines_of(found):
        lines.step(word, text)
    return found, EXIT_FAIL if status == EXIT_PASS and found.verdict != REPRODUCED else status


def gating(row: ClassJudged) -> bool:
    """Whether a class's rate decides the verdict: while RATE_GATES, and a working check's always, since its rates are
    no measurement."""
    return RATE_GATES or row.rate == WORKING_CHECK


def correctness(ours: PartRecord, theirs: PartRecord, *, checked: bool) -> tuple[str, ...]:
    """Why the rerun's entry `theirs` of a part isn't correct against the published entry `ours` (the module's
    correctness), its outputs checked by the tail when `checked`; none when it is."""
    problems = list(output_problems(theirs, [request.finish for request in theirs.requests], checked=checked))
    if theirs.admitted != ours.admitted:
        problems.append(f"admitted at {sampled(theirs.admitted)}, where ours were at {sampled(ours.admitted)}")
    k = [entry.report.draft_length if entry.report is not None else None for entry in (theirs, ours)]
    if k[0] != k[1]:
        problems.append(f"K {k[0]}, where ours was {k[1]}")
    prompts = {(request.id, request.occurrence): request.prompt_sha256 for request in ours.requests}
    other = [
        f"{request.id}#{request.occurrence}"
        for request in theirs.requests
        if prompts.get((request.id, request.occurrence), request.prompt_sha256) != request.prompt_sha256
    ]
    if other:
        problems.append(f"{len(other)} prompts aren't ours by SHA-256 ({', '.join(other)})")
    return tuple(problems)


def sampled(admitted: Sequence[Sampling]) -> str:
    """The samplings a part's requests were admitted at, as a line says them."""
    fields = (("temperature", "temperature"), ("top_p", "top-p"), ("drafting_rule", "drafting rule"))
    return "; ".join(
        ", ".join(f"{word} {shown(value)}" for field, word in fields if (value := getattr(each, field)) is not None)
        for each in admitted
    )


def judged_class(part: str, label: str, ours: PartRecord, theirs: PartRecord) -> ClassJudged:
    """The class `label` of the part `part` judged: its first occurrences in both entries paired (`compared`), each
    entry's acceptance and rates at p50 and p10 beside them, and the rerun's p50 against the published one projected
    onto its lap (`projected`); a working check's rate, the rerun's or ours, is no measurement, so it is neither a
    baseline nor compared: no projection and no change, and the rate isn't judged (the module's rate)."""

    def firsts(entry: PartRecord) -> dict[tuple[str, int], Counted]:
        return {(r.id, r.occurrence): r for r in entry.requests if r.occurrence == 0 and r.label == label}

    mine, yours = firsts(ours), firsts(theirs)
    found = compared(
        [((r.full, sum(r.kept)), (yours[k].full, sum(yours[k].kept))) for k, r in mine.items() if k in yours]
    )
    rows = [entry.report.classes.get(label) if entry.report is not None else None for entry in (ours, theirs)]
    rates = [(row.summary.median_tok_s, row.summary.p10_tok_s) if row is not None else (None, None) for row in rows]
    theirs_working = theirs.report is None or theirs.report.label == metrics.Label.WORKING_CHECK
    ours_working = ours.report is not None and ours.report.label == metrics.Label.WORKING_CHECK
    working = theirs_working or ours_working
    projection = projected(
        rates[0][0], ours, theirs.report.label if theirs.report is not None else None, theirs.lap_ms
    )
    change = rates[1][0] / projection - 1.0 if projection and rates[1][0] is not None else None
    reasons = (
        *(theirs.report.label_reasons if theirs.report is not None and theirs_working else ()),
        *(f"ours, {why}" for why in (ours.report.label_reasons if ours.report is not None and ours_working else ())),
    )
    return ClassJudged(
        part=part,
        label=label,
        pairs=found.pairs,
        published=rows[0].summary.acceptance if rows[0] is not None else None,
        rerun=rows[1].summary.acceptance if rows[1] is not None else None,
        published_tok_s=rates[0],
        rerun_tok_s=rates[1],
        change=found.change,
        low=found.low,
        high=found.high,
        verdict=found.verdict,
        laps_ms=(ours.lap_ms, theirs.lap_ms),
        projected_tok_s=projection,
        rate_change=change,
        rate=WORKING_CHECK if working else rate_of(change),
        working=reasons,
    )


def rate_of(change: float | None) -> str:
    """A measured rate's outcome by its `change` from the projection: within RATE_MARGIN, outside it, or unmeasured."""
    if change is None:
        return UNMEASURED
    return WITHIN if abs(change) <= RATE_MARGIN else OUTSIDE


def projected(rate: float | None, ours: PartRecord, label: metrics.Label | None, lap_ms: float | None) -> float | None:
    """The published part `ours`'s rate `rate` projected onto a rerun's ring labelled `label` whose lap is `lap_ms`:
    its round with its own lap swapped for that one; None unless both parts are validations, since a working check's
    rate is no measurement to project or to project onto (the module's rate), and None when a figure is unmeasured.
    The judge and a rerun's final report (`run_said.compared`) both project through it, so the report expects no
    rate the judge doesn't."""
    published = ours.report.label if ours.report is not None else None
    if published is not metrics.Label.VALIDATION or label is not metrics.Label.VALIDATION:
        return None
    if rate is None or lap_ms is None or ours.round_ms is None or ours.lap_ms is None:
        return None
    return rate * ours.round_ms / (ours.round_ms - ours.lap_ms + lap_ms)


def lines_of(found: Judged) -> list[tuple[str, str]]:
    """The judge's lines: one for each class judged, then the verdict's."""
    lines: list[tuple[str, str]] = []
    for row in found.classes:
        e_c = [number(a.expected_committed if a is not None else None, ".2f") for a in (row.rerun, row.published)]
        kept = [number(a.share_accepted if a is not None else None, ".0%") for a in (row.rerun, row.published)]
        p50, p10 = (number(rate, ".1f") for rate in row.rerun_tok_s)
        said = (
            f"{row.part} {row.label}: E[C] {e_c[0]}, ours {e_c[1]}, {changed(row)}, {row.verdict}; {kept[0]} of "
            f"drafts kept, ours {kept[1]}; {p50} and {p10} tok/s at p50 and p10, {beside(row)}{rated(row)}"
        )
        lines.append(("class", said))
    return [*lines, ("verdict", f"{found.verdict}: {reason_of(found)}")]


def beside(row: ClassJudged) -> str:
    """What a class's line sets beside the rerun's rates before its rate's outcome: our p50 and p10, and our p50 moved
    from our lap onto the rerun's; nothing when either part is a working check, whose rate is no measurement to set a
    rate beside (the module's rate)."""
    if row.rate == WORKING_CHECK:
        return ""
    p50, p10 = (number(rate, ".1f") for rate in row.published_tok_s)
    ours, yours = (number(lap, ".1f") for lap in row.laps_ms)
    moved = f"ours {number(row.projected_tok_s, '.1f')} at p50 moved from our {ours} ms lap to your {yours} ms"
    return f"ours {p50} and {p10}, {moved}, "


def reason_of(found: Judged) -> str:
    """Why the verdict is what it is, as its line says."""
    if found.verdict == REPRODUCED:
        rate = f", each p50 rate within {RATE_MARGIN:.0%} of ours projected," if RATE_GATES else ""
        return f"every class's E[C] within {MARGIN:.0%} of ours{rate} and every output correct"
    said = [f"{part}: {'; '.join(problems)}" for part, problems in found.problems.items()]
    said += [
        f"{row.part} {row.label}'s E[C] {changed(row)} from ours" for row in found.classes if row.verdict != REPRODUCED
    ]
    rates = [row for row in found.classes if row.rate != WITHIN and gating(row)]
    said += [f"{row.part} {row.label}'s p50 rate {rated(row)}" for row in rates]
    said += [f"{part}: ours holds no measurement of it to judge against" for part in found.unjudged]
    return (
        "; ".join(said) or "no class's E[C] was judged, since every part it ran is a check part; rerun without --part"
    )


def changed(row: ClassJudged) -> str:
    """A class's change in E[C], with its interval's ends."""
    if row.change is None or row.low is None or row.high is None:
        return "with no pair to compare"
    return f"{row.change:+.1%} ({row.low:+.1%} to {row.high:+.1%})"


def rated(row: ClassJudged) -> str:
    """A class's rate outcome, with its change from the projection when it has one, or why a working check's isn't
    judged: its part's label reasons, which name the earlier ring's run when a resume brought that ring's in."""
    if row.rate == WORKING_CHECK:
        return "not judged, a working check" + (f": {'; '.join(row.working)}" if row.working else "")
    return row.rate if row.rate_change is None else f"{row.rate_change:+.1%}, {row.rate}"


def number(value: float | None, spec: str) -> str:
    """A figure as a line shows it, `none` when it's unmeasured."""
    return "none" if value is None else f"{value:{spec}}"
