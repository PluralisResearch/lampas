"""The merge of a lane's parts, `tools/check <lane> --merge DIR...`, into the result one run of the whole lane writes.

CI runs a lane as N jobs, each `tools/check <lane> --shard K/N`. Each folder given holds one part's `<lane>.json` and
the JUnit files its pytest steps wrote. The merge writes `<out-dir>/<lane>.json` with four kinds of step:

- `parts`: the folders hold parts 1 to N of one N, each once, each a run of the whole lane at one commit, and every
  part passed;
- one per pytest step of the lane, named for it: every test the parts ran carries its session's collection, every
  part collected the same tests, no test ran in two parts, and together the parts ran every test collected, so a
  split that dropped or doubled a test fails here; a step that must run tests ran some;
- `registry`: every id registered for the lane has a passing test in some part;
- `durations`, report only: how many tests the split had no recorded seconds for.

The failures, with each part's replay command, the budget overruns and the retimings are the parts'. The merge also
writes `<out-dir>/<lane>-durations.json`, each test's seconds in this run, in the format of the record the split reads
(`pluralis.testing.shard`); refreshing `tools/durations/<lane>.json` is copying that file from a CI run's artifact.
"""

import json
import os
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import junit
import result
import steps
from pluralis.testing import shard
from pluralis.testing.lanes import Lane
from pluralis.testing.registry import Assertion, host_system

Part = tuple[Path, dict[str, object]]


def merge(
    lane: Lane, registry: Mapping[str, Assertion], context: steps.Context, folders: Sequence[Path]
) -> result.LaneResult:
    """The lane's result from its parts' folders, with the per-test seconds written beside it."""
    record = result.LaneResult(
        lane=lane.name, started_at=result.now(), seed=None, selected_steps=None, budget_s=lane.budget_s
    )
    started = time.monotonic()
    parts = [(folder, _read(folder, lane.name)) for folder in folders]
    record.steps.append(_step("parts", _part_problems(parts, lane.name)))
    cases: list[junit.Case] = []
    for step in steps.plan(lane, context):
        if step.junit is None:
            continue
        step_cases = [
            case
            for folder, _ in parts
            if (folder / step.junit.name).is_file()
            for case in junit.read_cases(folder / step.junit.name, step.command)
        ]
        record.steps.append(_step(step.name, _collection_problems(step_cases, required=not step.empty_is_pass)))
        cases += step_cases
    for _, part in parts:
        record.failures += _entries(part, "failures")
        record.budget_overruns += _entries(part, "budget_overruns")
        record.budget_retimed += _entries(part, "budget_retimed")
    record.tests = junit.counts(cases)
    record.missing_oracles = junit.missing_oracles(cases, registry, lane.name, host_system())
    missing = len(record.missing_oracles)
    record.steps.append(_step("registry", [f"{missing} registered ids without a passing test"] if missing else []))
    record.steps.append(_unrecorded(cases, shard.recorded_seconds(context.root, lane.name), lane.name))
    _write_durations(cases, context.out_dir / f"{lane.name}-durations.json")
    record.finish(duration_s=time.monotonic() - started)
    return record


def _read(folder: Path, lane: str) -> dict[str, object]:
    path = folder / f"{lane}.json"
    if not path.is_file():
        return {}
    loaded: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def _part_problems(parts: Sequence[Part], lane: str) -> list[str]:
    """What keeps the folders from being every part of one split of the whole lane, each passed, at one commit."""
    problems = [f"{folder} holds no result of the {lane} lane" for folder, part in parts if not part]
    labels: list[str] = []
    for folder, part in parts:
        if not part:
            continue
        if part.get("part") is None:
            problems.append(f"{folder} holds a run of the whole lane, not a part")
        else:
            labels.append(str(part["part"]))
        if part.get("selected_steps"):
            problems.append(f"{folder} ran the steps {part['selected_steps']} only")
        if part.get("status") != "pass":
            problems.append(f"part {part.get('part')} ended {part.get('status')}, in {folder}")
    counts = {label.partition("/")[2] for label in labels}
    if len(counts) > 1:
        problems.append(f"the parts come from splits into {sorted(counts)} parts")
    elif counts:
        [count] = counts
        expected = {f"{index}/{count}" for index in range(1, int(count) + 1)}
        doubled = sorted(label for label, times in Counter(labels).items() if times > 1)
        problems += [f"parts {sorted(expected - set(labels))} are missing"] if expected - set(labels) else []
        problems += [f"parts {doubled} appear more than once"] if doubled else []
    heads = {str(_head(part)) for _, part in parts if part}
    if len(heads) > 1:
        problems.append(f"the parts ran at different commits, {sorted(heads)}")
    return problems


def _head(part: Mapping[str, object]) -> object:
    git = part.get("git")
    return git.get("head") if isinstance(git, dict) else None


def _collection_problems(cases: Sequence[junit.Case], *, required: bool) -> list[str]:
    """What keeps the parts' tests of one step from being its collection exactly once."""
    if not cases:
        return ["no part ran a test of this step"] if required else []
    tags = Counter(case.collection for case in cases)
    if None in tags:
        return [f"{tags[None]} tests carry no collection, so they ran outside a split"]
    if len(tags) > 1:
        return [f"the parts collected different tests: {sorted(str(tag) for tag in tags)}"]
    [tag] = tags
    collected = int(str(tag).split()[0])
    ran = Counter(case.nodeid for case in cases)
    doubled = sorted(nodeid for nodeid, times in ran.items() if times > 1)
    problems = [f"{len(doubled)} tests ran in two parts, the first {doubled[0]}"] if doubled else []
    if len(ran) != collected:
        problems.append(f"the parts ran {len(ran)} of the {collected} tests collected")
    return problems


def _step(name: str, problems: list[str]) -> result.StepResult:
    return result.StepResult(
        name=name, group="merge", command=None, status="fail" if problems else "pass", message="; ".join(problems)
    )


def _unrecorded(cases: Sequence[junit.Case], recorded: Mapping[str, float], lane: str) -> result.StepResult:
    """A report-only step naming how many tests the split had no recorded seconds for. It counted each at the mean,
    so a heavy new module can leave one part far slower than the others until the record is refreshed."""
    count = len({case.nodeid for case in cases} - set(recorded))
    refresh = f"refresh tools/durations/{lane}.json from this run's {lane}-durations.json"
    message = f"{count} tests have no recorded seconds, so the split counted each at the mean; {refresh}"
    return result.StepResult(
        name="durations",
        group="merge",
        command=None,
        status="fail" if count else "pass",
        report_only=True,
        message=message if count else "",
    )


def _entries(part: Mapping[str, object], key: str) -> list[dict[str, object]]:
    entries = part.get(key) or []
    return [dict(entry) for entry in entries] if isinstance(entries, list) else []


def _write_durations(cases: Sequence[junit.Case], path: Path) -> None:
    """Each test's seconds in this run, with the run it came from: the Actions run's id when there is one."""
    run = os.environ.get("GITHUB_RUN_ID")
    source = f"Actions run {run}" if run else "a local merge"
    seconds = {case.nodeid: round(case.duration_s, 2) for case in sorted(cases, key=lambda case: case.nodeid)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"source": source, "seconds": seconds}, indent=1) + "\n", encoding="utf-8")
