"""The pull-request workflow's job selection and its gate, run as `.github/workflows/ci.yml` runs them: the selection
(`tools/runner/gate.py select`, its `main` called in this process) in a scratch repository, a pull request's checked
out as GitHub's test merge, its decision read back from the file GITHUB_OUTPUT names; the
gate (`gate.py verify`) over the needs context GitHub hands its job, with a real selection in it; the merge group's
title step under bash; the workflow's wiring, read from ci.yml and nightly.yml; and the nightly's rule for its long
jobs (`gate.py changed`) over the repository's own list of the code they test."""

import functools
import importlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest
import yaml

from pluralis.testing.lanes import load_lanes

REPO = Path(__file__).resolve().parents[2]
GATE = REPO / "tools" / "runner" / "gate.py"
WORKFLOWS = REPO / ".github" / "workflows"
CI = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
NIGHTLY = yaml.safe_load((WORKFLOWS / "nightly.yml").read_text(encoding="utf-8"))
TITLE = yaml.safe_load((WORKFLOWS / "pr-title.yml").read_text(encoding="utf-8"))
RING_CODE = REPO / "tools" / "nightly" / "ring-code.txt"
LANES = load_lanes(REPO)
# why: what the Rust jobs' lanes read, the rust lane's gates and the netns lane in the netns job, its tests included
RUST_JOB_PATHS = list(dict.fromkeys([*LANES["rust"].inputs, *map(str, LANES["netns"].paths), *LANES["netns"].inputs]))
# why: the jobs the selection chooses among are the workflow's own, every job but the selection and the gate
CHOOSABLE = sorted(set(CI["jobs"]) - {"select", "gate"})
EVERY_JOB = {"rust", "python", "checks", "audit", "gpu-setup"}
# why: the jobs every pull request runs, whatever its change touches
UNCONDITIONAL = {"python", "checks"}
# why: the jobs that build the transport bridge: the Rust jobs build its crates, and gpu-setup's sync builds the bridge
BRIDGE = {"rust", "gpu-setup"}
# why: the files the lane runner loads as it starts, which every Rust gate runs through: check.py and each repository
# module it imports outside a function body, transitively, read as the lane selection reads its machinery
# (tools/runner/import_graph.py); the runner's folder is scripts, not a package, so the graph is read in a child
# process that puts the folder on the path
RUNNER_LOADS = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("tools/runner").resolve()))
from import_graph import ImportGraph
root = Path.cwd()
loaded = ImportGraph(root).reached([root / "tools" / "runner" / "check.py"], eager=True).files
print(json.dumps(sorted(path.relative_to(root).as_posix() for path in loaded)))
"""
# why: the modules a run of the netns lane imports, as the lane selection reads them (tools/runner/selection.py): its
# test files by pytest's rule with the conftest files above them, every module those import, a module a string names
# included, and every module the lane runner and the test kit's plugin, the table's machinery, load as they start
NETNS_LOADS = """
import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path("tools/runner").resolve()))
from import_graph import ImportGraph
from selection import test_files
from pluralis.testing.lanes import load_lanes, load_selection
root = Path.cwd()
lanes = load_lanes(root)
done = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, check=True)
listed = [name for name in done.stdout.split("\\0") if name]
graph = ImportGraph(root)
loaded = graph.reached(test_files(root, lanes, listed)["netns"]).files
loaded |= graph.reached((root / path for path in load_selection(root, lanes).machinery), eager=True).files
print(json.dumps(sorted(path.relative_to(root).as_posix() for path in loaded)))
"""


class Repo:
    """A git repository with one commit on main, where a test commits changes and runs the selection and the gate."""

    def __init__(self, root: Path, selection: ModuleType) -> None:
        self.selection = selection
        self.root = root / "repo"
        self.outputs, self.summary = root / "outputs.txt", root / "summary.md"
        self.env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
        }
        self.commits = 0
        self.root.mkdir()
        self.git("init", "-q", "-b", "main")
        self.base = self.commit(["README.md", "node/transport/README.md"])

    def git(self, *args: str) -> str:
        """Run git in the repository and return its output, stripped."""
        done = subprocess.run(["git", *args], cwd=self.root, env=self.env, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    def commit(self, written: Sequence[str], moved: Sequence[tuple[str, str]] = (), subject: str = "change") -> str:
        """Write each file of `written` with text no earlier commit gave it, move each (from, to) of `moved` with its
        bytes kept, which git's rename detection would list as the new path alone, commit, and return the new head."""
        self.commits += 1
        for name in written:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{name}, commit {self.commits}\n", encoding="utf-8")
        for old, new in moved:
            (self.root / new).parent.mkdir(parents=True, exist_ok=True)
            self.git("mv", old, new)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", subject)
        return self.git("rev-parse", "HEAD")

    def merge_pull_request(
        self, written: Sequence[str], moved: Sequence[tuple[str, str]] = (), on_main: Sequence[str] = ()
    ) -> None:
        """Check out GitHub's test merge of a pull request: a branch from main's head commits `written` and `moved`,
        main then commits `on_main`, and HEAD becomes the merge of the branch into main, main its first parent."""
        self.git("checkout", "-q", "-b", "pull", "main")
        self.commit(written, moved)
        self.git("checkout", "-q", "main")
        if on_main:
            self.commit(on_main)
        self.git("checkout", "-q", "--detach")
        self.git("merge", "-q", "--no-ff", "--no-edit", "pull")

    def gate(self, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        """Run gate.py in the repository as a workflow step runs it, with the step's output and summary files."""
        files = {"GITHUB_OUTPUT": str(self.outputs), "GITHUB_STEP_SUMMARY": str(self.summary)}
        return subprocess.run(
            [sys.executable, str(GATE), *args],
            cwd=self.root,
            env={**self.env, **files, **(env or {})},
            capture_output=True,
            text=True,
            check=False,
        )

    def changed(self, event: str, since: str) -> dict[str, str]:
        """The step outputs `changed` writes for `event` against the green run's head `since`, by name."""
        self.outputs.unlink(missing_ok=True)
        # why: the workflow passes the head as `--since=VALUE`, so a value that starts with dashes stays a value
        done = self.gate("changed", "--event", event, f"--since={since}", "--paths", str(RING_CODE))
        assert done.returncode == 0, done.stderr
        return dict(line.split("=", 1) for line in self.outputs.read_text(encoding="utf-8").splitlines())

    def select(self, event: str) -> dict[str, str]:
        """The step outputs the selection writes for `event`, by name, from gate.py's `main` run in the repository
        with the step's output and summary files, as the workflow step runs the script."""
        self.outputs.unlink(missing_ok=True)
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(self.root)
            patch.setenv("GITHUB_OUTPUT", str(self.outputs))
            patch.setenv("GITHUB_STEP_SUMMARY", str(self.summary))
            assert self.selection.main(["select", "--event", event]) == 0
        return dict(line.split("=", 1) for line in self.outputs.read_text(encoding="utf-8").splitlines())


@pytest.fixture(scope="session")
def selection() -> Iterator[ModuleType]:
    """gate.py as a module of this process, imported once a session with its folder on the path for the import alone,
    since the folder holds scripts, not a package, and with what a netns run reads (`netns_reads`) kept per root."""
    with mock.patch.object(sys, "path", [str(GATE.parent), *sys.path]):
        module = importlib.import_module(GATE.stem)
    with pytest.MonkeyPatch.context() as patch:
        # why: every case selects over the same real tree, which no test changes, so the session builds its netns
        # graph once rather than once a case; a case then costs its scratch repository's git calls, and the
        # selection's own code, the graph's included, runs unchanged
        patch.setattr(module, "netns_reads", functools.cache(module.netns_reads))
        yield module


@pytest.fixture
def repo(tmp_path: Path, selection: ModuleType) -> Repo:
    """A scratch repository whose main holds a README at the root and one in the transport's folder."""
    return Repo(tmp_path, selection)


def _triggers(workflow: str) -> set[str]:
    """The events a workflow names; YAML reads the `on` key as true."""
    loaded = yaml.safe_load((WORKFLOWS / Path(workflow).name).read_text(encoding="utf-8"))
    return set(loaded.get(True, loaded.get("on", {})))


@pytest.mark.assertion("GATE-1")
def test_a_merge_group_runs_every_job(repo):
    """A merge group runs every job whatever paths it changes, a documentation change and the README a data folder
    holds among them, each with its reason, so a path rule never skips a job on the last run before main."""
    repo.commit(["docs/server-integration.md", "tests/fuzz/corpus/frame/notes/README.md"])
    outputs = repo.select("merge_group")
    selection = json.loads(outputs["selection"])
    assert {job: outputs[job] for job in CHOOSABLE} == dict.fromkeys(CHOOSABLE, "true")
    assert (set(CHOOSABLE), sorted(selection["jobs"])) == (EVERY_JOB, CHOOSABLE)
    assert all(choice["runs"] and choice["reason"] for choice in selection["jobs"].values())


@pytest.mark.assertion("GATE-10")
@pytest.mark.parametrize(
    ("merged", "written", "moved", "on_main", "runs"),
    [
        pytest.param(True, ["docs/ring.md", "node/engine/src/a.py"], [], [], set(), id="python-and-docs"),
        pytest.param(True, ["node/transport/crates/frame/src/lib.rs"], [], [], BRIDGE, id="a-rust-source"),
        pytest.param(True, ["node/transport/Cargo.lock"], [], [], BRIDGE, id="the-cargo-lock"),
        pytest.param(True, ["node/transport/Cargo.toml"], [], [], BRIDGE, id="the-cargo-workspace-manifest"),
        pytest.param(True, ["rust-toolchain.toml"], [], [], BRIDGE, id="the-toolchain-pin"),
        pytest.param(True, ["rust-toolchain"], [], [], BRIDGE, id="the-legacy-toolchain-pin"),
        pytest.param(True, [".cargo/config.toml"], [], [], BRIDGE, id="cargos-configuration"),
        pytest.param(True, ["contracts/goldens/corpus.json"], [], [], {"rust"}, id="a-golden-the-crates-decode"),
        pytest.param(True, ["contracts/assertions.toml"], [], [], {"rust"}, id="the-assertion-registry"),
        pytest.param(True, [".github/workflows/rust.yml"], [], [], {"rust"}, id="the-rust-workflow"),
        pytest.param(True, ["uv.lock"], [], [], {"audit", "gpu-setup"}, id="the-uv-lock"),
        pytest.param(True, ["node/engine/pyproject.toml"], [], [], {"gpu-setup"}, id="a-member-manifest"),
        pytest.param(True, ["tools/gpu-setup"], [], [], {"gpu-setup"}, id="the-gpu-setup-script"),
        pytest.param(
            True, [], [("node/transport/README.md", "docs/transport.md")], [], BRIDGE, id="moved-out-of-a-rust-input"
        ),
        pytest.param(
            True, ["docs/ring.md"], [], ["node/transport/crates/frame/src/lib.rs"], set(), id="main-moved-on-after"
        ),
        pytest.param(True, ["tools/runner/gate.py"], [], [], EVERY_JOB, id="the-selection"),
        pytest.param(True, [".github/workflows/ci.yml"], [], [], EVERY_JOB, id="the-calling-workflow"),
        pytest.param(False, ["docs/ring.md"], [], [], EVERY_JOB, id="head-is-not-a-merge"),
    ],
)
def test_a_pull_request_runs_a_skippable_job_only_when_its_change_touches_a_path_the_job_reads(
    repo, merged, written, moved, on_main, runs
):
    """A pull request runs python and checks always, and rust, audit and gpu-setup only when its change, the test merge
    against its first parent, touches a path the job reads: a file the transport bridge's build reads (a source under
    the transport, the Cargo manifests and lock, either toolchain pin, cargo's configuration) runs the Rust jobs and
    gpu-setup, whose sync builds the bridge; a golden the crates decode, the assertion registry the rust lane's
    verdict joins its tests to, or the Rust workflow runs the Rust jobs; uv.lock runs audit and gpu-setup; and a
    member's manifest or the script runs gpu-setup, while a Python and documentation change runs none of them. A file
    moved out of the transport runs the jobs that read it, since its old path changed; a change main took after the
    branch point is the base's, not the pull request's; and a change to the selection or to ci.yml, or a HEAD that
    isn't a merge, whose change is unknown, runs every job. A rule that skipped a job its change reaches would land
    code that job never checked."""
    if merged:
        repo.merge_pull_request(written, moved, on_main)
    else:
        repo.commit(written)
    outputs = repo.select("pull_request")
    selection = json.loads(outputs["selection"])
    assert {job: outputs[job] for job in CHOOSABLE} == {
        job: str(job in runs | UNCONDITIONAL).lower() for job in CHOOSABLE
    }
    assert all(choice["reason"] for choice in selection["jobs"].values())


def _a_file_named_by(pattern: str) -> str:
    """A file a lane-table pattern names: the file itself, one inside the folder, or one of the name in a folder."""
    if pattern.startswith("**/"):
        return f"a/{pattern.removeprefix('**/')}"
    return pattern if (REPO / pattern).is_file() else f"{pattern}/a"


@pytest.mark.assertion("GATE-10")
@pytest.mark.parametrize("pattern", RUST_JOB_PATHS)
def test_a_pull_request_runs_the_rust_jobs_after_a_change_to_any_input_of_a_lane_they_run(repo, pattern):
    """The Rust jobs run the rust lane's gates and, in their netns job, the netns lane, so a change to any input the
    lane table names for either, or to a netns test, runs them; a path the table gains and the selection lacks would
    let such a change land with no Rust gate run."""
    repo.merge_pull_request([_a_file_named_by(pattern)])
    assert repo.select("pull_request")["rust"] == "true"


def _loaded_by_the_lane_runner() -> list[str]:
    """The repository files the lane runner loads as it starts, as repository paths."""
    done = subprocess.run([sys.executable, "-c", RUNNER_LOADS], cwd=REPO, capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


@pytest.mark.assertion("GATE-10")
@pytest.mark.parametrize("path", _loaded_by_the_lane_runner())
def test_a_pull_request_runs_the_rust_jobs_after_a_change_to_a_module_the_lane_runner_loads(repo, path):
    """Every Rust gate runs through the lane runner, whose verdict joins the gate's tests to the registry, so a change
    to a module the runner loads, the test kit's among them, runs the Rust jobs; a module the runner gains and the
    selection lacks would let a change to it land with no Rust gate run."""
    repo.merge_pull_request([path])
    assert repo.select("pull_request")["rust"] == "true"


def _loaded_by_a_netns_run() -> list[str]:
    """The repository files a run of the netns lane loads, pytest.ini first, as repository paths."""
    done = subprocess.run([sys.executable, "-c", NETNS_LOADS], cwd=REPO, capture_output=True, text=True, check=True)
    return ["pytest.ini", *json.loads(done.stdout)]


@pytest.mark.assertion("GATE-10")
@pytest.mark.parametrize("path", _loaded_by_a_netns_run())
def test_a_pull_request_runs_the_rust_jobs_after_a_change_to_a_file_a_netns_run_loads(repo, path):
    """The Rust jobs' netns job runs the netns suite through pytest, so a change to pytest.ini, which sets its options
    and loads the plugin, or to a module its tests, the conftest files above them, the lane runner or the plugin
    import, transitively, runs them; a module the suite reaches that the selection doesn't would let a change to it
    land with the netns suite unrun."""
    repo.merge_pull_request([path])
    assert repo.select("pull_request")["rust"] == "true"


@pytest.mark.assertion("GATE-1")
def test_a_push_to_main_runs_only_checks(repo):
    """The landing tested the merged tree before the push, so a push to main runs only checks."""
    outputs = repo.select("push")
    assert {job: outputs[job] for job in CHOOSABLE} == {job: str(job == "checks").lower() for job in CHOOSABLE}


@pytest.mark.assertion("GATE-2")
@pytest.mark.parametrize(
    ("event", "results", "draft", "passes", "named"),
    [
        pytest.param(
            "push",
            {"select": "success", "checks": "success"},
            "",
            True,
            "a push to main runs only checks",
            id="the-chosen-job-passed-and-the-rest-say-why-they-skipped",
        ),
        pytest.param(
            "merge_group",
            {"select": "success", **dict.fromkeys(CHOOSABLE, "success")},
            "",
            True,
            "every merge group runs every job",
            id="a-merge-group-ran-every-job-and-each-passed",
        ),
        pytest.param(
            "merge_group",
            {"select": "success", **dict.fromkeys(CHOOSABLE, "success"), "gpu-setup": "failure"},
            "",
            False,
            "FAIL gpu-setup",
            id="a-merge-group-ran-a-job-that-failed",
        ),
        pytest.param(
            "push", {"select": "success", "checks": "failure"}, "", False, "FAIL checks", id="a-run-job-failed"
        ),
        pytest.param(
            "push", {"select": "success", "checks": "skipped"}, "", False, "FAIL checks", id="it-was-skipped"
        ),
        pytest.param("push", {"select": "success", "checks": "cancelled"}, "", False, "FAIL checks", id="cancelled"),
        pytest.param(
            "push",
            {"select": "success", "checks": "success", "rust": "success"},
            "",
            False,
            "FAIL rust",
            id="a-job-ran-that-the-selection-skipped",
        ),
        pytest.param(
            "push",
            {"select": "failure", "checks": "skipped"},
            "",
            False,
            "the selection's result is failure",
            id="the-selection-failed",
        ),
        pytest.param(
            "pull_request",
            {"select": "skipped", **dict.fromkeys(CHOOSABLE, "skipped")},
            "true",
            False,
            "the pull request is a draft",
            id="a-draft",
        ),
        pytest.param(
            "push",
            {"select": "success", "checks": "success", "docs": "success"},
            "",
            False,
            "and the gate needs",
            id="a-needed-job-the-selection-never-named",
        ),
        pytest.param(
            "push",
            {"select": "success", "checks": "success", "gpu-setup": None},
            "",
            False,
            "and the gate needs",
            id="a-named-job-the-gate-never-needed",
        ),
    ],
)
def test_the_gate_passes_only_when_every_job_that_ran_passed_and_no_other_ran(
    repo, event, results, draft, passes, named
):
    """A ruleset reads the gate as the whole run, so the gate fails when a job the selection ran failed, was skipped or
    was cancelled, since none of them proved the change; when a job ran that the
    selection skipped, since its condition and the selection disagree; when the selection failed, since its skipped
    jobs then prove nothing; on a draft, whose verdict would otherwise stand for the ready pull request; and when the
    jobs the gate needs and the jobs the selection names differ. It passes when every job that ran passed and every
    other was skipped, printing each job's reason, and it records the same table in the step summary. A job given no
    result (None) is left out of the needs context."""
    outputs = repo.select(event)
    given = dict.fromkeys(CHOOSABLE, "skipped") | results
    needs = {
        job: {"result": result, "outputs": outputs if job == "select" and result == "success" else {}}
        for job, result in given.items()
        if result is not None
    }
    done = repo.gate("verify", env={"NEEDS": json.dumps(needs), "DRAFT": draft})
    assert (done.returncode, named in done.stdout) == (0 if passes else 1, True)
    assert repo.summary.read_text(encoding="utf-8").endswith(f"```\n{done.stdout}```\n")


@pytest.mark.assertion("GATE-2")
@pytest.mark.parametrize(
    ("needs", "named"),
    [
        pytest.param("not json", "the needs context is not a mapping of jobs", id="not-json"),
        pytest.param('{"select": {"outputs": {}}}', "holds no result and outputs", id="no-result"),
        pytest.param(
            '{"select": {"result": "success", "outputs": {"selection": "{}"}}}', "names no jobs", id="no-jobs"
        ),
        pytest.param(
            '{"select": {"result": "success", "outputs": {"selection": "{\\"jobs\\": {\\"rust\\": {}}}"}}}',
            "is not a choice",
            id="a-job-without-a-choice",
        ),
    ],
)
def test_a_malformed_needs_context_fails_the_gate_by_name(repo, needs, named):
    """A needs context or a selection output of another shape can't prove that every job ran or was skipped as
    chosen, so the gate fails, naming what it lacks, never with a traceback."""
    done = repo.gate("verify", env={"NEEDS": needs, "DRAFT": "false"})
    assert (done.returncode, named in done.stdout, "Traceback" in done.stderr) == (1, True, False)


@pytest.mark.assertion("GATE-3")
def test_the_gate_needs_every_job_and_each_job_runs_on_its_own_selection(repo):
    """A job the gate doesn't need can fail while the gate passes; a gate that doesn't always run is skipped when a
    job it needs fails, and a skipped required check reads as a pass; a job whose condition or output reads another
    job's selection runs when that job is chosen; and a job the selection never names never runs. The gate needs
    every other job of ci.yml and always runs, each other job needs the selection and runs on its own output, the
    selection's job outputs are its step's of the same name, and the jobs the selection names are exactly those."""
    jobs = CI["jobs"]
    outputs = repo.select("pull_request")
    assert (sorted(jobs["gate"]["needs"]), jobs["gate"]["if"]) == (sorted(set(jobs) - {"gate"}), "always()")
    assert {job: (jobs[job]["needs"], jobs[job]["if"]) for job in CHOOSABLE} == {
        job: ("select", f"needs.select.outputs.{job} == 'true'") for job in CHOOSABLE
    }
    assert jobs["select"]["outputs"] == {
        name: f"${{{{ steps.select.outputs.{name} }}}}" for name in ["selection", *CHOOSABLE]
    }
    assert sorted(json.loads(outputs["selection"])["jobs"]) == CHOOSABLE


@pytest.mark.assertion("GATE-4")
def test_no_workflow_runs_on_a_schedule_and_each_one_a_change_can_skip_runs_on_a_dispatch():
    """A push to main runs only checks and leans on the full run, which a maintainer dispatches after a major change,
    for the rest; a schedule would spend runner minutes whatever changed, and a workflow ci.yml calls that no dispatch
    reaches would leave main's tree untested by it. No workflow runs on a schedule, and each workflow ci.yml calls is
    called by nightly.yml, which runs on a dispatch, or runs on a dispatch of its own, but python.yml, which every pull
    request runs on its merged tree, stays out of the nightly."""
    called = {job["uses"] for job in CI["jobs"].values() if "uses" in job} - {"./.github/workflows/python.yml"}
    nightly = {job["uses"] for job in NIGHTLY["jobs"].values() if "uses" in job}
    files = sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
    scheduled = [path.name for path in files if "schedule" in _triggers(path.name)]
    started = {"nightly.yml", *(called - nightly)}
    undispatched = sorted(uses for uses in started if "workflow_dispatch" not in _triggers(uses))
    assert (bool(called), scheduled, undispatched) == (True, [], [])


@pytest.mark.assertion("GATE-11")
def test_the_nightly_issue_job_needs_every_job_and_runs_on_any_failure_or_time_limit():
    """A nightly job the issue job doesn't need fails without opening an issue, so no session sees the red night, and
    so does a job stopped at its time limit, which ends cancelled where failure() holds only for a failed job. The
    issue job needs every other job of nightly.yml and, on main and outside a cancelled run, runs when any of them, or
    a job before one, failed, or when any of them was cancelled."""
    jobs = NIGHTLY["jobs"]
    condition = (
        "github.ref == 'refs/heads/main' && !cancelled() && (failure() || contains(needs.*.result, 'cancelled'))"
    )
    assert (sorted(jobs["issue"]["needs"]), jobs["issue"]["if"]) == (sorted(set(jobs) - {"issue"}), condition)


@pytest.mark.assertion("GATE-8")
@pytest.mark.parametrize(
    ("written", "runs"),
    [
        pytest.param(["node/transport/src/lib.rs"], True, id="node-source"),
        pytest.param(["node/transport/Cargo.toml"], True, id="the-cargo-workspace-manifest"),
        pytest.param(["node/transport/README.md"], False, id="node-readme"),
        pytest.param(["cli/src/pluralis/cli/placement/route.py"], True, id="the-clis-source"),
        pytest.param(
            [
                "node/transport/rustfmt.toml",
                "node/transport/clippy.toml",
                "node/transport/deny.toml",
                "node/transport/.config/nextest.toml",
                "node/transport/supply-chain/audits.toml",
            ],
            False,
            id="the-workspaces-gate-files",
        ),
        pytest.param(["node/engine/tests/test_ring.py"], False, id="test-only"),
        pytest.param(["docs/round.md", "README.md"], False, id="docs-only"),
    ],
)
def test_a_scheduled_nightly_runs_its_long_jobs_only_when_the_code_they_test_changed(repo, written, runs):
    """A scheduled nightly whose newest green run was main's first commit runs its long jobs after a change to a
    node's or the CLI's source or the workspace manifest, which changes the transport without touching a lockfile, and
    skips them after a README, a test, a plan or a gate file the workspace keeps beside its manifest changed. A rule
    that read every path would spend a GPU ring on a docs merge; one that left the manifests out would skip a build
    change the ring never saw."""
    green = repo.base
    repo.commit(written)

    assert repo.changed("schedule", green) == {"run": "true" if runs else "false"}


@pytest.mark.assertion("GATE-8")
@pytest.mark.parametrize(
    ("event", "since", "runs"),
    [
        pytest.param("workflow_dispatch", "base", True, id="dispatch-with-nothing-changed"),
        pytest.param("schedule", "", True, id="no-green-run-yet"),
        pytest.param("schedule", "0" * 40, True, id="green-head-not-in-the-clone"),
        pytest.param("schedule", "--output=/dev/null", True, id="not-a-commit-hash"),
        pytest.param("schedule", "base", False, id="nothing-changed"),
    ],
)
def test_a_nightly_runs_its_long_jobs_by_hand_and_whenever_its_green_base_is_unknown(repo, event, since, runs):
    """A dispatch runs the long jobs with nothing changed, and so does a scheduled run with no green run before it, a
    green head this clone lacks or one that is not a commit hash, which never reaches git as an option; a scheduled
    run with nothing changed since its green head skips them. A rule that skipped on an unknown base would leave a
    change untested for good."""
    base = repo.base if since == "base" else since

    assert repo.changed(event, base) == {"run": "true" if runs else "false"}


def privileged_workflows(folder: Path) -> dict[str, list[str]]:
    """Every workflow in `folder`, either extension GitHub reads, that runs on a trigger that runs on main's ref, with
    its secrets, on an outsider's input, with those triggers."""
    privileged: dict[str, list[str]] = {}
    for path in sorted([*folder.glob("*.yml"), *folder.glob("*.yaml")]):
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        outsiders = set(loaded.get(True, loaded.get("on", {}))) & {
            "pull_request_target",
            "workflow_run",
            "repository_dispatch",
        }
        privileged |= {path.name: sorted(outsiders)} if outsiders else {}
    return privileged


@pytest.mark.assertion("GATE-9")
def test_no_workflow_runs_on_mains_ref_with_an_outsiders_input():
    """No workflow runs on pull_request_target, workflow_run or repository_dispatch, which run on main's ref, with its
    secrets, on an outsider's input. A workflow on one of those triggers could hand a secret to code or data no review
    saw."""
    assert privileged_workflows(WORKFLOWS) == {}


@pytest.mark.assertion("GATE-9")
def test_the_trigger_rule_finds_a_planted_yaml_workflow(tmp_path):
    """A workflow on pull_request_target planted beside the repository's own under the .yaml extension is found. A rule
    that read only .yml files would pass it, though GitHub runs both."""
    folder = tmp_path / "workflows"
    shutil.copytree(WORKFLOWS, folder)
    planted = "on:\n  pull_request_target:\njobs:\n  echo:\n    runs-on: ubuntu-24.04\n"
    (folder / "other.yaml").write_text(planted, encoding="utf-8")

    assert privileged_workflows(folder) == {"other.yaml": ["pull_request_target"]}


@pytest.mark.assertion("GATE-7")
@pytest.mark.parametrize(
    ("subjects", "passes"),
    [
        pytest.param(["feat(engine): serve a ring (#1)", "fix(transport): close a link (#2)"], True, id="each-titled"),
        pytest.param(["feat(engine): serve a ring (#1)", "Update the ring"], False, id="one-subject-is-not"),
    ],
)
def test_a_merge_group_passes_its_title_check_only_when_every_commit_it_adds_is_titled(
    repo, tmp_path, subjects, passes
):
    """A ruleset that requires the title check requires it on a merge group too, whose event names no pull request's
    title; each squashed pull request is a commit whose subject is its title, so the step checks every commit the
    group adds, and one untitled subject fails the group. The step runs under bash as the runner runs it."""
    for relative in ("tools/lint/commit_message.py", "tools/lint/repo_files.py"):
        (repo.root / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / relative, repo.root / relative)
    base = repo.commit([])
    for subject in subjects:
        repo.commit(["node/a.py"], subject=subject)
    [step] = [
        step for step in TITLE["jobs"]["title"]["steps"] if step.get("if") == "github.event_name == 'merge_group'"
    ]
    temp = tmp_path / "runner-temp"
    temp.mkdir()
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", step["run"]],
        cwd=repo.root,
        env={**repo.env, "BASE": base, "RUNNER_TEMP": str(temp)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode == 0) is passes
