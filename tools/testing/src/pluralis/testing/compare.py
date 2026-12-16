"""Experiment 1's comparison: a paired plan's block runs read back, each arm against the control class by class, with
the runs' label, the round's attribution and the first tokens beside it.

`bench compare --blocks FILE --runs DIR` reads the run of each block under each arm from `DIR/b<block>-<arm>` (its
`requests.jsonl` and `result.json`, whichever engine served it), pairs the prompts both arms rated in each block, and
writes `compare.json` in DIR and a table to stdout: for every class (the label each prompt was fixed with before
measurement, never one inferred from its acceptance) and for all prompts, the pairs, each arm's median, the treatment
over the control less one, its one-sided 95% bound from paired resamples within blocks and the verdict
(`metrics.paired_comparison`), and the prompts the pre-registration's rule asks for from block 1's spread
(`metrics.required_pairs`); then each arm's attribution pooled over its runs and its difference from the control's,
part by part (`pluralis.cli.attribution`), and each arm's first tokens by bucket. The comparison is a working check
when any of its runs is one. A run missing from DIR is refused before anything is written, since a comparison over the
blocks that ran would pass on the evidence that survived.
"""

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Final, cast

import msgspec

from pluralis.cli import attribution, metrics
from pluralis.cli.blocks import BlockPlan, read_block_plan

COMPARE_FILE: Final = "compare.json"
ALL: Final = "all"
EXIT_PASS: Final = 0


class Served(msgspec.Struct, frozen=True, kw_only=True):
    """The fields of a request's line that the comparison reads."""

    id: str
    occurrence: int
    gates_label: str
    prompt_tokens: int
    rate_tok_s: float | None
    first_token_s: float | None


class RunResult(msgspec.Struct, frozen=True, kw_only=True):
    """The fields of a run's result that the comparison reads."""

    label: metrics.Label
    label_reasons: tuple[str, ...]
    attribution: dict[str, object] | None


class MissingRunError(FileNotFoundError):
    """A block's run under an arm that the runs' folder does not hold."""

    def __init__(self, missing: Sequence[str]) -> None:
        super().__init__(f"no run of {', '.join(missing)}; nothing is compared")


def folder(runs: Path, block: int, arm: str) -> Path:
    """The run of `block` (from 1) under `arm`."""
    return runs / f"b{block}-{arm}"


def served(path: Path) -> list[Served]:
    """A run's first occurrences."""
    lines = path.read_bytes().splitlines()
    return [
        line for line in msgspec.json.decode(b"[" + b",".join(lines) + b"]", type=list[Served]) if not line.occurrence
    ]


def pairs_by_block(
    control: Sequence[Sequence[Served]], treatment: Sequence[Sequence[Served]], label: str
) -> list[list[tuple[float, float]]]:
    """Each block's (control, treatment) rates of the prompts of class `label`, every class for ALL, that both arms
    rated."""
    found: list[list[tuple[float, float]]] = []
    for ours, theirs in zip(control, treatment, strict=True):
        rated = {r.id: r.rate_tok_s for r in theirs if r.rate_tok_s is not None and label in {ALL, r.gates_label}}
        found.append([(r.rate_tok_s, rated[r.id]) for r in ours if r.rate_tok_s is not None and r.id in rated])
    return found


def comparison(plan: BlockPlan, runs: Path) -> dict[str, object]:
    """The comparison's record (the module's docstring)."""
    names = [arm.name for arm in plan.arms]
    blocks = range(1, len(plan.blocks) + 1)
    missing = [f"b{b}-{a}" for b in blocks for a in names if not (folder(runs, b, a) / "result.json").is_file()]
    if missing:
        raise MissingRunError(missing)
    requests = {a: [served(folder(runs, b, a) / "requests.jsonl") for b in blocks] for a in names}
    results = {
        (b, a): msgspec.json.decode((folder(runs, b, a) / "result.json").read_bytes(), type=RunResult)
        for b in blocks
        for a in names
    }
    labels = list(dict.fromkeys(r.gates_label for a in names for block in requests[a] for r in block))
    arms: dict[str, object] = {}
    for arm in (a for a in names if a != plan.control):
        classes = {}
        for label in [*labels, ALL]:
            paired = pairs_by_block(requests[plan.control], requests[arm], label)
            found = metrics.paired_comparison(paired, seed=metrics.BOOTSTRAP_SEED)
            classes[label] = asdict(found) | {"required_pairs": metrics.required_pairs(paired[0])}
        arms[arm] = classes
    rounds = {a: _pooled(a, [results[b, a].attribution for b in blocks]) for a in names}
    reasons = {
        f"b{b}-{a}": list(results[b, a].label_reasons) for b in blocks for a in names if results[b, a].label_reasons
    }
    working = any(result.label is metrics.Label.WORKING_CHECK for result in results.values())
    control_rounds = rounds[plan.control]
    return {
        "label": (metrics.Label.WORKING_CHECK if working else metrics.Label.VALIDATION).value,
        "label_reasons": reasons,
        "control": plan.control,
        "arms": arms,
        "attribution": {a: asdict(found) if found else None for a, found in rounds.items()},
        "difference": {
            a: attribution.difference(control_rounds, found)
            for a, found in rounds.items()
            if a != plan.control and found and control_rounds
        },
        "first_tokens": {a: _first_tokens(requests[a]) for a in names},
    }


def _pooled(arm: str, runs: Sequence[dict[str, object] | None]) -> attribution.Attribution | None:
    """An arm's attribution over its runs' rounds, each run's checked as it is read."""
    found = [msgspec.convert(run, type=attribution.Attribution) for run in runs if run is not None]
    return attribution.pooled(arm, found)


def _first_tokens(blocks: Sequence[Sequence[Served]]) -> dict[str, object]:
    times = [(r.gates_label, r.prompt_tokens, r.first_token_s) for block in blocks for r in block]
    return {str(bucket): asdict(figures) for bucket, figures in metrics.first_tokens(times).items()}


def table(record: Mapping[str, object]) -> str:
    """The comparison's lines for the operator."""
    arms = cast("dict[str, dict[str, dict[str, object]]]", record["arms"])
    difference = cast("dict[str, list[tuple[str, float, float, float]]]", record["difference"])
    lines = [f"{record['label']}; control {record['control']}"]
    for arm, classes in arms.items():
        for label, found in classes.items():
            lines.append(
                f"{arm} {label}: pairs {found['pairs']} control {_number(found['control_median'])} "
                f"{arm} {_number(found['treatment_median'])} tok/s, ratio {_number(found['ratio'])} "
                f"bound {_number(found['lower_bound'])}: {found['verdict']}; needs {found['required_pairs']}"
            )
    for arm, rows in difference.items():
        lines.extend(f"{arm} {part}: {a:.3f} -> {b:.3f} ms ({d:+.3f})" for part, a, b, d in rows)
    return "\n".join(lines) + "\n"


def _number(value: object) -> str:
    return "none" if value is None else f"{value:.3f}"


def main(blocks_file: Path, runs: Path) -> int:
    """Compare a plan's runs, write the record and print the table."""
    record = comparison(read_block_plan(blocks_file), runs)
    (runs / COMPARE_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(table(record))
    return EXIT_PASS
