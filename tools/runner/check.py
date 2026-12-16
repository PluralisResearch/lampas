"""The lane runner behind `tools/check <lane>`, with one command and one versioned JSON result per lane.

Usage: tools/check <lane> [--only STEP]... [--out-dir DIR] [--seed N] [--coverage] [--report-budgets] [--nightly]
                          [--profile] [--checkpoint-folder DIR] [--shard K/N]
       tools/check <lane> --merge DIR... [--out-dir DIR]
       tools/check select --base REF [--out-dir DIR]
       tools/check fix

Run it from the repository root. It writes `<out-dir>/<lane>.json` (schema `tools/runner/result.schema.json`) and, for
a pytest lane, the JUnit files beside it. Exit 0 pass, 1 fail, 2 inconclusive, 3 infrastructure error, 4 unsupported,
which is a lane the table marks unsupported or one this machine cannot run (the gpu lane without a CUDA device), each
with its reason; 64 usage error with no result written. `--only` takes a step name or a step group and may repeat; each
CI job runs one gate this way, so CI and a local run share the commands and the result format. `--nightly` runs a lane
at its nightly sizes, the nightly CI job's run, and only a lane that has them takes it (`steps.NIGHTLY_LANES`).
`--report-budgets` makes the unit lane report its tests over their size budgets without failing on them or timing
them again, as the commit hook runs it on a laptop whose other work slows its tests. `--profile` adds the profile's
steps to the gpu lane, after its tests (`steps.PROFILE_LANES`, `pluralis.testing.profiling`), so an ordinary run of the
lane stays as it was. `--checkpoint-folder DIR` adds the
gpu lane's checkpoint step after its tests (`steps.CHECKPOINT_LANES`), which runs the tests marked `checkpoint` on the
real checkpoint in DIR. `--shard K/N` runs part K of the N parts a lane's tests split into (`pluralis.testing.shard`),
for a lane whose steps are all pytest sessions, so CI runs one lane as N jobs; a part leaves the join against the
registry to `--merge`, which reads the N parts' folders and writes the lane's result as one run of the whole lane
would (`tools/runner/merge.py`). `tools/check fix` is not a lane because it changes files. It runs the safe fixers and
prints the findings left (`tools/runner/fix.py`). `tools/check select` is not a lane either: it prints the lanes a
change from the merge base of REF chooses, writes the choice to `<out-dir>/selection.json`, and in shadow mode lists
every lane to run while recording the ones it would skip (`tools/runner/selection.py`).
"""

import argparse
import os
import secrets
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import NoReturn, override

import fix
import junit
import merge
import result
import selection
import steps
from pluralis.testing.lanes import (
    SELECT,
    Lane,
    LaneTableError,
    RootNotFoundError,
    find_root,
    load_lanes,
    load_selection,
)
from pluralis.testing.registry import Assertion, RegistryError, host_system, load_registry
from pluralis.testing.shard import parse_part

USAGE_ERROR = 64
FIX = "fix"


class _Parser(argparse.ArgumentParser):
    @override
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        print(f"tools/check: {message}", file=sys.stderr)
        raise SystemExit(USAGE_ERROR)


def main(argv: Sequence[str]) -> int:
    """Run one lane and return its exit code."""
    parser = _Parser(prog="tools/check", description="Run one lane and write its JSON result.")
    parser.add_argument("lane")
    parser.add_argument("--only", action="append", default=[], metavar="STEP", help="a step name or group; repeatable")
    parser.add_argument("--out-dir", type=Path, default=None, help="where the result goes; default out/")
    parser.add_argument("--seed", type=int, default=None, help="the pytest-randomly seed; default a fresh one")
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="measure coverage (CI): the unit lane starts the data, the contracts and network lanes append to it",
    )
    parser.add_argument(
        "--report-budgets",
        action="store_true",
        help="the unit lane reports its tests over their size budgets and does not fail on them (the commit hook)",
    )
    parser.add_argument(
        "--nightly",
        action="store_true",
        help="run the lane at its nightly sizes (the nightly CI job): the ring lane's DIST-1 at ten times its tokens",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="after the gpu lane's tests, profile its kernels with Nsight Compute and a served sequence with Nsight "
        "Systems, and summarise both",
    )
    parser.add_argument(
        "--checkpoint-folder",
        type=Path,
        default=None,
        metavar="DIR",
        help="after the gpu lane's tests, run the tests marked checkpoint on the real checkpoint in DIR, which "
        "tools/fetch-checkpoint fills",
    )
    parser.add_argument(
        "--shard",
        type=parse_part,
        default=None,
        metavar="K/N",
        help="run part K of the N parts the lane's tests split into, one CI job's share; --merge joins the parts",
    )
    parser.add_argument(
        "--merge",
        action="extend",
        nargs="+",
        type=Path,
        default=[],
        metavar="DIR",
        help="write the lane's result from its parts' folders, each holding one part's result and JUnit files",
    )
    parser.add_argument("--base", default=None, metavar="REF", help="select: the ref the change merges onto")
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:  # boundary: the lane table and registry are edited by pull requests; a broken one is reported by name
        if find_root(root) != root:
            parser.error("run tools/check from the repository root")
        lanes = load_lanes(root)
        registry = load_registry(root, lanes)
    except (RootNotFoundError, LaneTableError, RegistryError) as error:
        parser.error(str(error))
    if FIX in lanes:
        parser.error(f"{FIX!r} is the fixer's name and cannot be a lane in tools/lanes.toml")
    if args.lane == FIX:
        return fix.run_fix(root)
    if args.lane == SELECT:
        return _select(root, lanes, args, parser)
    lane = _lane(lanes, args, parser)
    out_dir = (args.out_dir or root / "out").resolve()
    seed = args.seed if args.seed is not None else secrets.randbelow(2**32 - 1) + 1
    context = steps.Context(
        root=root,
        out_dir=out_dir,
        seed=seed,
        coverage=args.coverage,
        report_budgets=args.report_budgets,
        nightly=args.nightly,
        profile=args.profile,
        checkpoint_folder=None if args.checkpoint_folder is None else args.checkpoint_folder.resolve(),
        shard=args.shard,
    )
    if args.merge:
        return _report(merge.merge(lane, registry, context, [folder.resolve() for folder in args.merge]), context)
    return _run_lane(lane, registry, context, args.only, parser)


def _lane(lanes: dict[str, Lane], args: argparse.Namespace, parser: _Parser) -> Lane:
    """The lane the command names, once every flag it was given suits that lane."""
    if args.base is not None:
        parser.error("--base is for tools/check select")
    if args.report_budgets and args.lane != "unit":
        parser.error("--report-budgets is for the unit lane, the one lane with budgets")
    given = [args.seed, args.checkpoint_folder, args.shard]
    if args.merge and (
        args.only or args.coverage or args.nightly or args.profile or any(v is not None for v in given)
    ):
        parser.error("--merge takes the parts' folders and --out-dir only")
    lane = lanes.get(args.lane)
    if lane is None:
        parser.error(f"unknown lane {args.lane!r}; the lanes are {', '.join(lanes)}")
    if args.nightly and lane.name not in steps.NIGHTLY_LANES:
        parser.error(
            f"the {lane.name} lane has no nightly sizes; --nightly is for {', '.join(sorted(steps.NIGHTLY_LANES))}"
        )
    if args.profile and lane.name not in steps.PROFILE_LANES:
        parser.error(f"the {lane.name} lane has no profile; --profile is for {', '.join(sorted(steps.PROFILE_LANES))}")
    if args.checkpoint_folder is not None and lane.name not in steps.CHECKPOINT_LANES:
        lanes_with_one = ", ".join(sorted(steps.CHECKPOINT_LANES))
        parser.error(f"the {lane.name} lane has no checkpoint step; --checkpoint-folder is for {lanes_with_one}")
    return lane


def _select(root: Path, lanes: dict[str, Lane], args: argparse.Namespace, parser: _Parser) -> int:
    """`tools/check select`: the lanes a change runs. It takes --base and --out-dir and no lane flag."""
    given = [args.seed, args.checkpoint_folder, args.shard]
    flags = [args.only, args.coverage, args.report_budgets, args.nightly, args.profile, args.merge]
    if any(flags) or any(v is not None for v in given):
        parser.error("select takes --base and --out-dir only")
    if args.base is None:
        parser.error("select needs --base REF, the ref the change merges onto")
    try:  # boundary: a malformed [select] table or a base that names no commit is reported by name
        table = load_selection(root, lanes)
        return selection.select_main(
            root, args.base, (args.out_dir or root / "out").resolve(), lanes=lanes, table=table
        )
    except (LaneTableError, selection.BaseNotFoundError) as error:
        parser.error(str(error))


def _run_lane(
    lane: Lane, registry: dict[str, Assertion], context: steps.Context, only: list[str], parser: _Parser
) -> int:
    part = None if context.shard is None else f"{context.shard[0]}/{context.shard[1]}"
    record = result.LaneResult(
        lane=lane.name,
        started_at=result.now(),
        seed=context.seed,
        selected_steps=only or None,
        budget_s=lane.budget_s,
        part=part,
    )
    started = time.monotonic()
    reason = lane.unsupported or steps.unrunnable(lane)
    if reason:
        record.seed = None
        record.finish(duration_s=0.0, unsupported=reason)
        return _report(record, context)
    planned = steps.plan(lane, context)
    if part is not None and not all(step.pytest for step in planned):
        parser.error(f"--shard splits a lane whose steps are all pytest sessions, and the {lane.name} lane's are not")
    if part is not None:
        # why: a part can hold no test of a step, the slow ring tests' modules all in other parts; the merge fails a
        # step whose parts together ran none
        planned = [replace(step, empty_is_pass=True) for step in planned]
    selected = steps.select(planned, only)
    unknown = sorted(set(only) - {step.name for step in planned} - {step.group for step in planned})
    if unknown:
        parser.error(f"unknown steps {unknown} for the {lane.name} lane")
    context.out_dir.mkdir(parents=True, exist_ok=True)
    for step in selected:
        record.steps.append(steps.run(step, context.root))
    _analyse(record, selected, registry, lane, context)
    record.finish(duration_s=time.monotonic() - started)
    return _report(record, context)


def _analyse(
    record: result.LaneResult,
    selected: list[steps.Step],
    registry: dict[str, Assertion],
    lane: Lane,
    context: steps.Context,
) -> None:
    written = [(step.junit, step.command, step.replay) for step in selected if step.junit is not None]
    passed = {step.name for step in record.steps if step.status == "pass"}
    absent = [path for step in selected if step.name in passed and (path := step.junit) and not path.is_file()]
    if absent:
        # why: a step that passed without its JUnit file, after a profile lost its junit table or the file was
        # removed, leaves its tests unchecked against the registry, so the lane can't pass on it
        message = f"a step passed and its JUnit file isn't there: {', '.join(map(str, absent))}"
        record.steps.append(
            result.StepResult(
                name="junit", group="junit", command=None, status="infrastructure_error", message=message
            )
        )
        return
    if not written or not all(path.is_file() for path, _, _ in written):
        return
    read = [(junit.read_cases(path, command), kept) for path, command, kept in written]
    cases = [case for step_cases, _ in read for case in step_cases]
    flag = () if lane.name == "unit" else (f"--run-{lane.name}",)
    # why: options a run took from PYTEST_ADDOPTS, a measuring run's headroom or a stage cut, are part of what ran,
    # and a replay is run where that variable is not set; they come first, so the step's own flags after them, its
    # marker expression among them, override theirs as they did in the step
    taken = shlex.split(os.environ.get("PYTEST_ADDOPTS", ""))
    replay = ["uv", "run", "--no-sync", "pytest", *taken, f"--randomly-seed={context.seed}", "-n", "0", *flag]
    record.tests = junit.counts(cases)
    # why: a test is replayed as its step ran it, so a failure at the nightly sizes replays at those sizes
    record.failures = [
        failure for step_cases, kept in read for failure in junit.failures(step_cases, [*replay, *kept])
    ]
    if lane.name == "unit":
        overruns = junit.budget_overruns(cases)
        judged = not (context.coverage or context.report_budgets)
        if judged:
            overruns, record.budget_retimed = _retime(overruns, cases, context)
        record.budget_overruns = overruns
        over, cleared = len(overruns), len(record.budget_retimed)
        message = [f"{over} tests over their size budget"] if over else []
        message += [f"{cleared} within it when timed again alone"] if cleared else []
        record.steps.append(
            result.StepResult(
                name="budget",
                group="pytest",
                command=None,
                status="fail" if over else "pass",
                message="; ".join(message),
                # why: the budgets hold on an idle machine without coverage; coverage's tracer on a 2-CPU CI runner
                # slows pure-Python tests about twenty times, and on a laptop whose other work keeps its cores busy a
                # passing test can take past its budget, so those runs report the overruns and are judged by their
                # other steps
                report_only=not judged,
            )
        )
    if context.shard is not None:
        # why: a part ran only some of the lane's tests, so the join against the registry is the merge's, over them all
        return
    record.missing_oracles = junit.missing_oracles(cases, registry, lane.name, host_system())
    unnamed = junit.unregistered(cases, registry, lane.name)
    record.failures += unnamed
    missing = len(record.missing_oracles)
    problems = [
        *([f"{missing} registered ids without a passing test"] if missing else []),
        *([f"{len(unnamed)} Rust tests naming no registered id"] if unnamed else []),
    ]
    record.steps.append(
        result.StepResult(
            name="registry",
            group="pytest",
            command=None,
            status="fail" if problems else "pass",
            message="; ".join(problems),
        )
    )


def _retime(
    overruns: list[dict[str, object]], cases: list[junit.Case], context: steps.Context
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """The overruns split by a second timing of each test that passed, run alone and serially. The first list holds
    those still over their budget, and the second holds those within it. Each entry carries its second timing's own
    seconds, its duration less the collector's pauses, as `retimed_s`, or None when it was not timed again.

    A machine under load from other programs can pause one worker long enough to push a 10 ms test past its 100 ms
    budget; timed again with no other test beside it, the pause does not repeat, while a slow test is slow again. Only
    a test that passed is timed again, so a failure is never run a second time (the testing skill's rule 9), and a
    test whose second run does not pass keeps its first timing as the verdict."""
    passed = {case.nodeid for case in cases if case.outcome == "passed"}
    again = [str(overrun["nodeid"]) for overrun in overruns if overrun["nodeid"] in passed]
    if not again:
        return [{**overrun, "retimed_s": None} for overrun in overruns], []
    path = context.out_dir / "unit-retime.xml"
    command = [sys.executable, "-m", "pytest", "-p", "no:randomly", "-n", "0", f"--junitxml={path}", *again]
    subprocess.run(command, cwd=context.root, capture_output=True, check=False)
    timed = junit.read_cases(path, command) if path.is_file() else []
    seconds = {case.nodeid: case.own_s for case in timed if case.outcome == "passed"}
    still: list[dict[str, object]] = []
    within: list[dict[str, object]] = []
    for overrun in overruns:
        second = seconds.get(str(overrun["nodeid"]))
        entry = {**overrun, "retimed_s": second}
        budget = overrun["budget_s"]
        cleared = second is not None and isinstance(budget, float) and second <= budget
        (within if cleared else still).append(entry)
    return still, within


def _report(record: result.LaneResult, context: steps.Context) -> int:
    path = result.write(record, context.root, context.out_dir)
    result.print_summary(record, path)
    return record.exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
