"""The pull-request workflow's job selection and its gate (`.github/workflows/ci.yml`), and the nightly's rule for its
long jobs (`nightly.yml`).

`select` decides, for every job the workflow can run, whether the event runs it and why, and writes the decision to
the step's outputs. `verify` is the gate job: it passes only when the selection succeeded, every job the selection ran
succeeded and every other job was skipped, and it prints why each job that didn't run was left out. With the title
check (pr-title.yml), it is the check a ruleset requires, so no required check sits "Expected".

A merge group runs every job. A pull request runs `python` and `checks` always, and `rust`, `audit` and `gpu-setup`
only when its change touches a path the job reads (`INPUTS`, and for `rust` the files a run of the netns lane reads,
which `netns_reads` derives from the files on disk), since most pull requests touch none of them. The change is what
the commit the run checks out, GitHub's test merge, changes against its first parent, the base branch's head.
A change to the selection itself or to ci.yml runs every job, and so does a run whose HEAD is not a merge of two
parents, since its change is unknown. A push to main runs only `checks`: the landing tested the merged tree, and the
nightly, on a dispatch, runs every other job but python's and gpu-setup's, which runs on a dispatch of its own. A draft
runs nothing, and the gate fails on it, since a skipped required check reads as a pass and a verdict on a draft must
not stand for the ready pull request while its jobs run.

The gate takes the shape of re-actors/alls-green: one job that needs every other job and checks each one's result,
tested in `tests/lint/test_gate.py`.

`changed` decides whether a nightly's long job runs: always on a dispatch, and on a schedule only when a path of the
code the job tests, the pathspecs of `--paths`, changed between the head of its workflow's newest successful run on
main, `--since`, and HEAD, or when no such run exists or its head is not in the clone. A run that skipped the job is
green only when nothing in the paths changed since the green run before it, so its head stands for the same code.

Usage: gate.py select --event EVENT
       gate.py verify
       gate.py changed --event EVENT --since SHA --paths FILE
Run from the repository root. Exit 0 pass, 1 fail, 64 usage error. `select` writes `selection` (JSON) and one
`<job>=true|false` line per job to the file GITHUB_OUTPUT names; on a pull request it reads HEAD and its parents, so
the checkout fetches two commits deep. `verify` reads the job's `needs` context as JSON from
NEEDS and the pull request's draft flag from DRAFT. `changed` writes `run=true|false`. Each prints its table, and
appends it to the file GITHUB_STEP_SUMMARY names when it is set.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import NoReturn, override

from import_graph import ImportGraph, UnreadableSourceError

USAGE_ERROR = 64
PUSH = "push"
PULL_REQUEST = "pull_request"
EVENTS = (PULL_REQUEST, "merge_group", PUSH)
SELECT = "select"
CHANGED = "changed"
NIGHTLY_EVENTS = ("schedule", "workflow_dispatch")
# why: a run's head as GitHub's API gives it, a SHA-1 or SHA-256 hash, so no other text reaches git as an argument
COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# why: the changed paths a decision names, so a large merge keeps the table one line
NAMED_PATHS = 5
# why: `git rev-list --parents` writes a merge commit's line as its own hash and its two parents'
MERGE_LINE_WORDS = 3


class Job(StrEnum):
    """The jobs of ci.yml other than the selection and the gate, in the workflow's order; tests/lint/test_gate.py holds
    the workflow to this list."""

    RUST = "rust"
    PYTHON = "python"
    CHECKS = "checks"
    AUDIT = "audit"
    GPU_SETUP = "gpu-setup"


# why: what a build of the transport's crates reads, as git pathspecs, where a `**/` matches the root too: the
# transport's sources, the Cargo manifests and lock, the toolchain pin under either name and cargo's configuration
BRIDGE = (
    "node/transport",
    ":(glob)**/Cargo.toml",
    ":(glob)**/Cargo.lock",
    ":(glob)**/rust-toolchain",
    ":(glob)**/rust-toolchain.toml",
    ":(glob)**/.cargo/**",
)
# why: the Cargo workspace's folder, which holds its manifest, its lock and the files rustfmt, clippy, nextest, cargo
# deny and cargo vet read; every cargo call the runner makes passes MANIFEST, or for cargo machete, which takes
# folders, names folders under it, so a command it prints and a Rust test's replay line run as written from the
# repository root. A file that can't import this names the folder itself, and tests/lint/test_workspace_folder.py holds
# each such file to it
WORKSPACE = "node/transport"
MANIFEST = ("--manifest-path", f"{WORKSPACE}/Cargo.toml")
# why: the paths each job a pull request can skip reads. The Rust jobs build the crates and read the rust lane's
# inputs (tools/lanes.toml), every Rust source, the lane runner each gate runs through with the test kit's modules it
# loads, and the assertion registry its verdict joins the tests to; their sync reads the lock and the members'
# manifests as python's does on every pull request, and the registry's schema is the contracts lane's. Their netns job
# runs the netns lane, so they read its tests and inputs too, and what its run loads (`netns_reads`). pip-audit reads
# the lock. tools/gpu-setup syncs the lock over every workspace member's manifest on the pinned Python, which builds
# the transport bridge, and installs its build requirements. Each reads its own workflow too.
INPUTS: dict[Job, tuple[str, ...]] = {
    Job.RUST: (
        *BRIDGE,
        ":(glob)**/*.rs",
        "contracts/goldens",
        "contracts/schemas",
        "cli/tests/placement/probe_records",
        "contracts/assertions.toml",
        "tests/fuzz",
        ":(glob)**/clippy.toml",
        ":(glob)**/.clippy.toml",
        ":(glob)**/rustfmt.toml",
        ":(glob)**/.rustfmt.toml",
        "tools/check",
        "tools/runner",
        "tools/testing/src/pluralis/testing/__init__.py",
        "tools/testing/src/pluralis/testing/lanes.py",
        "tools/testing/src/pluralis/testing/registry.py",
        "tools/testing/src/pluralis/testing/shard.py",
        "tools/testing/src/pluralis/testing/profiling/__init__.py",
        "cli/src/pluralis/cli/nsight.py",
        "tools/lanes.toml",
        "tools/testing/tests/netns",
        "cli/src/pluralis/cli/placement/route.py",
        ".github/workflows/rust.yml",
    ),
    Job.AUDIT: ("uv.lock", ".github/workflows/audit.yml"),
    Job.GPU_SETUP: (
        *BRIDGE,
        "tools/gpu-setup",
        "tools/gpu-build-requirements.txt",
        "uv.lock",
        ":(glob)**/pyproject.toml",
        ".python-version",
        ".github/workflows/gpu-setup.yml",
    ),
}
# why: a change to the selection's rules or to the workflow that calls each job runs every job, so the pull request
# that changes them shows every job passing under them; nothing else calls the jobs through ci.yml
SELECTION = ("tools/runner/gate.py", ".github/workflows/ci.yml")
# why: the tree a pull request's run checks out and runs this file from, whose netns suite `netns_reads` reads
ROOT = Path(__file__).resolve().parents[2]
# why: where a netns run starts: the lane table names the lane's tests, pytest.ini holds every pytest run's options and
# loads the test kit's plugin, and the plugin loads before any test
LANE_TABLE = "tools/lanes.toml"
PYTEST_OPTIONS = "pytest.ini"
PLUGIN = "tools/testing/src/pluralis/testing/plugin.py"


@dataclass(frozen=True, slots=True, kw_only=True)
class Choice:
    """Whether the event runs one job, and why."""

    runs: bool
    reason: str


class _Parser(argparse.ArgumentParser):
    @override
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        print(f"gate.py: {message}", file=sys.stderr)
        raise SystemExit(USAGE_ERROR)


def shown(path: str) -> str:
    """A name as JSON writes it, quoted with every control character escaped, so a name can't break a line of the
    table or of the outputs."""
    return json.dumps(path)


def choose(event: str) -> dict[Job, Choice]:
    """Each job with whether `event` runs it, and why: every job on a merge group, checks alone on a push to main, and
    on a pull request the jobs its change reaches."""
    if event == PUSH:
        why = "a push to main runs only checks; the landing tested the merged tree, the nightly the rest but python"
        return {job: Choice(runs=job is Job.CHECKS, reason=why) for job in Job}
    if event == PULL_REQUEST:
        return _pull_request()
    return {job: Choice(runs=True, reason="every merge group runs every job") for job in Job}


def _pull_request() -> dict[Job, Choice]:
    """A pull request runs python and checks, and each job of INPUTS whose paths its change touches; every job when
    the change touches the selection itself or can't be read, as when HEAD is not GitHub's test merge."""
    parents = _git("rev-list", "--parents", "-n", "1", "HEAD").split()
    if len(parents) != MERGE_LINE_WORDS:
        why = "HEAD is not a merge of two parents, so the change is unknown and every job runs"
        return {job: Choice(runs=True, reason=why) for job in Job}
    edited = _touched(SELECTION)
    if edited:
        why = f"the change edits the selection or ci.yml ({_named(edited)}), so every job runs"
        return {job: Choice(runs=True, reason=why) for job in Job}
    return {job: _reached(job) for job in Job}


def _reached(job: Job) -> Choice:
    """Whether a pull request's change reaches one job: always for a job with no INPUTS, else when it touches one, or
    for the Rust jobs a file a netns run reads, or when those files are unknown."""
    if job not in INPUTS:
        return Choice(runs=True, reason="every pull request runs it")
    pathspecs = list(INPUTS[job])
    if job is Job.RUST:
        reads = netns_reads(ROOT)
        if isinstance(reads, str):
            return Choice(runs=True, reason=reads)
        pathspecs += reads
    touched = _touched(pathspecs)
    if not touched:
        return Choice(runs=False, reason="the change touches no path it reads (INPUTS in tools/runner/gate.py)")
    return Choice(runs=True, reason=f"the change touches {len(touched)} paths it reads: {_named(touched)}")


def netns_reads(root: Path) -> list[str] | str:
    """What a run of the netns lane reads beyond its paths and inputs, as literal git pathspecs: pytest.ini, and every
    repository module that the lane's Python files and the conftest files above them import, transitively, a module a
    string names included, and that the test kit's plugin imports as it loads (`import_graph`, as the lane selection
    reads a lane's tests and its machinery); or, so the Rust jobs run, why that is unknown: a file that doesn't parse,
    or a module of the repository's own that no file holds, as after a change deleted it."""
    lane = tomllib.loads((root / LANE_TABLE).read_text(encoding="utf-8"))["netns"]
    folders = [root / path for path in lane["paths"]]
    above = {folder / "conftest.py" for top in folders for folder in top.parents if folder.is_relative_to(root)}
    tests = [*(file for top in folders for file in top.rglob("*.py")), *(file for file in above if file.is_file())]
    graph = ImportGraph(root)
    try:  # boundary: a file that doesn't parse leaves the suite's imports unknown, so the Rust jobs run and name it
        reached = graph.reached(tests)
        loaded = graph.reached([root / PLUGIN], eager=True)
    except UnreadableSourceError as error:
        return f"{error}, so what the netns suite imports is unknown and the job runs"
    if missing := reached.missing | loaded.missing:
        return f"the netns suite imports {min(missing)}, which no file holds, so the job runs"
    files = sorted(file.relative_to(root).as_posix() for file in reached.files | loaded.files)
    return [PYTEST_OPTIONS, *(f":(literal){file}" for file in files)]


def _touched(pathspecs: Sequence[str]) -> list[str]:
    """The paths among `pathspecs` that HEAD changes against its first parent, a moved file under both names."""
    return _git("diff", "--name-only", "--no-renames", "HEAD^1", "HEAD", "--", *pathspecs).splitlines()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def _named(paths: Sequence[str]) -> str:
    """The first few paths, each quoted, so a large change keeps the table one line."""
    return ", ".join(map(shown, paths[:NAMED_PATHS])) + (", ..." if len(paths) > NAMED_PATHS else "")


def changed(event: str, since: str, pathspecs: Sequence[str]) -> Choice:
    """Whether a nightly's long job runs, and why: on a dispatch always; on a schedule when `since`, the head of the
    workflow's newest successful run on main, is empty, not a commit hash or not in this clone, or when a path of
    `pathspecs` changed between it and HEAD."""
    if event == "workflow_dispatch":
        return Choice(runs=True, reason="a dispatch runs the job whatever changed")
    if not since:
        return Choice(runs=True, reason="no run of this workflow on main has passed yet")
    if not COMMIT.fullmatch(since):
        return Choice(runs=True, reason=f"the newest green run's head {shown(since)} is not a commit hash")
    known = subprocess.run(["git", "cat-file", "-e", f"{since}^{{commit}}"], capture_output=True, check=False)
    if known.returncode != 0:
        return Choice(runs=True, reason=f"the newest green run's head {since[:12]} is not in this clone")
    diff = ["git", "diff", "--name-only", "--no-renames", since, "HEAD", "--", *pathspecs]
    paths = subprocess.run(diff, capture_output=True, text=True, check=True).stdout.splitlines()
    if not paths:
        return Choice(
            runs=False, reason=f"nothing the job tests changed since {since[:12]}, the newest green run's head"
        )
    return Choice(runs=True, reason=f"{len(paths)} paths the job tests changed since {since[:12]}: {_named(paths)}")


def pathspecs_of(path: Path) -> list[str]:
    """The git pathspecs a file lists, one a line, blank lines and `#` comments left out."""
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def verify(needs: object, *, draft: bool) -> tuple[bool, list[str]]:
    """The gate's verdict over the `needs` context of its job, and the lines that explain it. It passes only when the
    pull request is not a draft, the selection succeeded and named exactly the jobs the gate needs, and every job the
    selection ran succeeded while every other job was skipped."""
    if draft:
        return False, ["the pull request is a draft: its jobs skip drafts, and marking it ready runs them"]
    results = _results(needs)
    if isinstance(results, str):
        return False, [results]
    result, outputs = results.get(SELECT, ("absent", {}))
    if result != "success":
        return False, [f"the selection's result is {result}, so a skipped job here proves nothing"]
    selection = _selection(outputs.get("selection", ""))
    if isinstance(selection, str):
        return False, [selection]
    jobs = sorted(set(results) - {SELECT})
    if sorted(selection) != jobs:
        return False, [f"the selection names {sorted(selection)}, and the gate needs {jobs}"]
    lines, passed = [], True
    for job, choice in selection.items():
        got, want = results[job][0], "success" if choice.runs else "skipped"
        passed = passed and got == want
        state = "runs" if choice.runs else "skipped"
        lines.append(f"{'ok  ' if got == want else 'FAIL'} {job:<14} {state:<7} {got}, want {want}: {choice.reason}")
    return passed, lines


def _results(needs: object) -> dict[str, tuple[str, dict[str, str]]] | str:
    """Each needed job's result and outputs, or why the context doesn't hold them."""
    if not isinstance(needs, dict):
        return "the needs context is not a mapping of jobs"
    results: dict[str, tuple[str, dict[str, str]]] = {}
    for job, need in needs.items():
        result = need.get("result") if isinstance(need, dict) else None
        outputs = need.get("outputs", {}) if isinstance(need, dict) else None
        if not isinstance(result, str) or not isinstance(outputs, dict):
            return f"the needs context holds no result and outputs for {shown(str(job))}"
        results[str(job)] = (result, {str(key): str(value) for key, value in outputs.items()})
    return results


def _selection(text: str) -> dict[str, Choice] | str:
    """The selection's jobs and their choices, or why its output doesn't hold them."""
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:  # boundary: an output that isn't JSON is reported by name, never as a traceback
        return "the selection's output is not JSON"
    jobs = decoded.get("jobs") if isinstance(decoded, dict) else None
    if not isinstance(jobs, dict):
        return "the selection's output names no jobs"
    choices: dict[str, Choice] = {}
    for job, entry in jobs.items():
        fields = entry if isinstance(entry, dict) else {}
        runs, reason = fields.get("runs"), fields.get("reason")
        if not isinstance(runs, bool) or not isinstance(reason, str):
            return f"the selection's entry for {shown(str(job))} is not a choice"
        choices[str(job)] = Choice(runs=runs, reason=reason)
    return choices


def _report(title: str, lines: Sequence[str]) -> None:
    """Print the table, and append it to the step summary inside a code fence, where no name is read as Markdown."""
    text = "\n".join([title, *lines])
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as file:
            file.write(f"```\n{text}\n```\n")


def _select_main(event: str) -> int:
    choices = choose(event)
    record = {"event": event, "jobs": {job: asdict(choice) for job, choice in choices.items()}}
    outputs = [f"selection={json.dumps(record)}"]
    outputs += [f"{job}={'true' if choice.runs else 'false'}" for job, choice in choices.items()]
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with Path(target).open("a", encoding="utf-8") as file:
            file.write("".join(f"{line}\n" for line in outputs))
    _report(
        f"{event}: every job's choice",
        [f"{job:<10} {'runs' if c.runs else 'skips'}  {c.reason}" for job, c in choices.items()],
    )
    return 0


def _changed_main(event: str, since: str, paths: Path) -> int:
    choice = changed(event, since, pathspecs_of(paths))
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with Path(target).open("a", encoding="utf-8") as file:
            file.write(f"run={'true' if choice.runs else 'false'}\n")
    _report(f"{event}: the long jobs {'run' if choice.runs else 'skip'}", [choice.reason])
    return 0


def _verify_main() -> int:
    try:
        needs = json.loads(os.environ.get("NEEDS", ""))
    except json.JSONDecodeError:  # boundary: a needs context that isn't JSON fails the gate by name
        needs = None
    passed, lines = verify(needs, draft=os.environ.get("DRAFT") == "true")
    _report(f"gate: {'pass' if passed else 'fail'}", lines)
    return 0 if passed else 1


def main(argv: Sequence[str]) -> int:
    """Run `select` or `verify` and return its exit code."""
    parser = _Parser(prog="gate.py", description="Select the pull-request workflow's jobs, or verify their results.")
    commands = parser.add_subparsers(dest="command", required=True)
    chooser = commands.add_parser("select", help="write which jobs the event runs, and why, to the step's outputs")
    chooser.add_argument("--event", required=True, choices=EVENTS, help="the event that started ci.yml")
    commands.add_parser("verify", help="the gate: every job that ran succeeded and every other job was skipped")
    nightly = commands.add_parser(CHANGED, help="write whether a nightly's long jobs run, and why, to the outputs")
    nightly.add_argument("--event", required=True, choices=NIGHTLY_EVENTS, help="the event that started the nightly")
    nightly.add_argument("--since", default="", help="the head of the workflow's newest successful run on main")
    nightly.add_argument("--paths", type=Path, required=True, help="the file of pathspecs the long jobs test")
    args = parser.parse_args(argv)
    if args.command == CHANGED:
        return _changed_main(args.event, args.since, args.paths)
    return _select_main(args.event) if args.command == SELECT else _verify_main()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
