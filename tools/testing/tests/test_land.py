"""`tools/land` (`pluralis.testing.land`) over real git repositories, an origin, the operator's checkout and the pull
request's worktree, against a stand-in for GitHub's API, the one party that can't run here (LAND-1 to LAND-3).

The stand-in `gh` (`gh_stand_in.py`) answers the four GraphQL operations the command sends and the base branch's
rules from a state file:
the head's checks, in progress for the first `pending` reads; on each enqueue the next of `groups`, `merge` making the
squash on origin's main as GitHub does (the head merged onto main, the branch deleted), `lag` the same squash once
`lag_reads` reads, one unless given, have found the pull request out of the queue and unmerged, `fail` a merge group
whose `group_red` checks fail and `fast` one that fails before any look sees it in the queue, its commit then named
only by its workflow runs, which GitHub lists newest first on queue branches named by the commit each group was built
on; `removed` is the reason of the pull request's last removal from the queue, in GitHub's words, none when it has
none; and when
`cancelled_after` is a count, the first that many reads of the merge group show its checks in progress and later
reads show them cancelled, all but those `group_red` failed, as a group reads once its pull request is taken out of
the queue mid-run. A commit's check runs are numbered in the order `checks` lists them, oldest first, as GitHub
numbers them. The
lane selection and the review scripts are the repository's own, copied into origin; the gpu
lane's command, which rents a box, is a stand-in on PATH under the command's name that takes the box group's word
first, records each call's arguments after it on a line, refuses a `run` folder
that isn't empty as gpu-run does, writes a rental record in state LAND_GPU_STATE when it is set, and exits with
LAND_GPU_EXIT (`kill` ends it by a signal); a LAND_GPU_PLAN file gives each call in turn its exit, state, the word
`results` when the call brought the lane's results home, and the record's other fields, one call a line, as gpu-run's
record reads after a GCP preemption (`test_gcp_rental.py` and `test_detached.py` drive that record through the
stand-in gcloud and box). Every expected value is written by hand.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from pluralis.testing import land
from pluralis.testing.land_checks import with_section

REPO = Path(__file__).resolve().parents[3]
COPIED = (
    "tools/runner",
    "tools/lanes.toml",
    "contracts/assertions.toml",
    "pytest.ini",
    ".claude/skills/review/scripts/review_bar.py",
    ".claude/skills/review/scripts/last_review.py",
    ".claude/skills/review/scripts/validate_findings.py",
    ".claude/skills/review/references/findings.schema.json",
)
BAR = '[strict.keys]\nsummary = "code that holds keys"\npaths = ["keys/**"]\n'
WORKSPACE = "[tool.uv.workspace]\nmembers = []\n"
GPU_RUN = """#!/bin/sh
[ "$1" = box ] || exit 64
shift
printf "%s " "$@" >> "$LAND_GPU_ARGS"; echo >> "$LAND_GPU_ARGS"
command=$1
while [ $# -gt 0 ]; do [ "$1" = --run-dir ] && dir=$2; shift; done
[ "$command" = run ] && [ -n "$(ls -A "$dir" 2>/dev/null)" ] && exit 2
mkdir -p "$dir"
if [ -s "${LAND_GPU_PLAN:-}" ]; then
    read -r LAND_GPU_EXIT LAND_GPU_STATE fields < "$LAND_GPU_PLAN"
    tail -n +2 "$LAND_GPU_PLAN" > "$LAND_GPU_PLAN.next" && mv "$LAND_GPU_PLAN.next" "$LAND_GPU_PLAN"
    case $fields in results*) mkdir -p "$dir/results"; fields=${fields#results}; fields=${fields# } ;; esac
fi
[ -n "$LAND_GPU_STATE" ] && printf '{"state": "%s"%s}' "$LAND_GPU_STATE" "${fields:+, $fields}" > "$dir/rental.json"
[ "$LAND_GPU_EXIT" = kill ] && kill -9 $$
exit "${LAND_GPU_EXIT:-0}"
"""
GATE, TITLE, TEST = "gate", "title", "python / test"
# why: the stand-in's state for a pull request someone put in the queue, its checks green and its group about to
# fail, before the landing
QUEUED = {"pending": 0, "queue": {"oid": "1" * 40, "outcome": "fail", "shown": False}, "last_group": "1" * 40}
GPU_FLAGS = ("--owner", "erfan", "--max-usd", "2", "--hours", "1")
# why: a merge wait that ends a minute in, so a landing that looked again without a bound exits as timed out
MINUTE = ("--merge-minutes", "1")
GH_STAND_IN = Path(__file__).with_name("gh_stand_in.py")


@dataclass(frozen=True, slots=True, kw_only=True)
class World:
    """The origin, the operator's checkout, the pull request's worktree, the stand-in's state, the records and the box
    group as an operator types it."""

    origin: Path
    checkout: Path
    worktree: Path
    state: Path
    records: Path
    box: str

    def git(self, folder: Path, *args: str) -> str:
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, check=True).stdout

    def open_pull(self, path: str, **state: object) -> str:
        """Commit a change of `path` on the branch, push it as pull request 7 and write the stand-in's state."""
        head = self.push(path)
        green = [[name, "COMPLETED", "SUCCESS"] for name in (TEST, TITLE, GATE)]
        defaults = {"pending": 1, "checks": green, "required": [GATE, TITLE], "groups": ["merge"], "group_red": []}
        defaults |= {"removed": "failed_checks", "lag_reads": 1}
        fixed = {"origin": str(self.origin), "branch": "feat/x", "head": head, "body": "Why.", "calls": []}
        idle = {"queue": None, "last_group": None, "merged": None, "lagging": 0, "cancelled_after": None}
        self.state.write_text(json.dumps({**defaults, **idle, **state, **fixed}))
        return head

    def orphan(self) -> str:
        """Replace the branch's head with a commit of the same files and no parent, so it shares no history with main,
        as a shallow or partial checkout sees it, and push it as pull request 7's head."""
        tree = self.git(self.worktree, "rev-parse", "HEAD^{tree}").strip()
        head = self.git(self.worktree, "commit-tree", tree, "-m", "feat: orphan").strip()
        self.git(self.worktree, "update-ref", "refs/heads/feat/x", head)
        self.git(self.worktree, "push", "-qf", "origin", "feat/x")
        self.git(self.origin, "update-ref", "refs/pull/7/head", head)
        self.state.write_text(json.dumps({**self.seen(), "head": head}))
        return head

    def push(self, path: str) -> str:
        """Commit a change of `path` on the branch and push it as pull request 7's head, which the stand-in follows."""
        (self.worktree / path).parent.mkdir(parents=True, exist_ok=True)
        with (self.worktree / path).open("a", encoding="utf-8") as changed:
            changed.write("changed\n")
        self.git(self.worktree, "add", path)
        self.git(self.worktree, "commit", "-qm", "feat: change")
        return self._pushed()

    def main_changes(self, path: str) -> str:
        """Change the first line of `path` on origin's main, as another pull request's merge does; main's new head."""
        _, rest = (self.checkout / path).read_text(encoding="utf-8").split("\n", 1)
        (self.checkout / path).write_text(f"changed on main\n{rest}", encoding="utf-8")
        self.git(self.checkout, "commit", "-qam", "feat: main's change")
        self.git(self.checkout, "push", "-q", "origin", "main")
        return self.git(self.checkout, "rev-parse", "HEAD").strip()

    def merge_main(self) -> str:
        """Merge origin's main into the branch and push the merge as pull request 7's head."""
        self.git(self.worktree, "fetch", "-q", "origin", "main")
        self.git(self.worktree, "merge", "-q", "--no-edit", "origin/main")
        return self._pushed()

    def _pushed(self) -> str:
        head = self.git(self.worktree, "rev-parse", "HEAD").strip()
        self.git(self.worktree, "push", "-q", "-u", "origin", "feat/x")
        self.git(self.origin, "update-ref", "refs/pull/7/head", head)
        if self.state.is_file():
            self.state.write_text(json.dumps({**self.seen(), "head": head}))
        return head

    def seen(self) -> dict[str, object]:
        return json.loads(self.state.read_text())


@pytest.fixture(scope="session")
def stand_ins(tmp_path_factory: pytest.TempPathFactory, cli_name: str) -> Path:
    folder = tmp_path_factory.mktemp("gh")
    (folder / "gh").write_text(f"#!{sys.executable} -IS\n" + GH_STAND_IN.read_text(encoding="utf-8"), encoding="utf-8")
    (folder / cli_name).write_text(GPU_RUN, encoding="utf-8")
    for name in ("gh", cli_name):
        (folder / name).chmod(0o755)
    return folder


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stand_ins: Path, cli_name: str) -> World:
    # why: the commit hook runs this lane with GIT_DIR naming the repository being committed
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    (tmp_path / "gitconfig").write_text("[user]\n\tname = Test\n\temail = test@example.invalid\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("PATH", f"{stand_ins}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LAND_GH_STATE", str(tmp_path / "gh.json"))
    monkeypatch.setenv("LAND_GPU_ARGS", str(tmp_path / "gpu-args"))
    monkeypatch.setenv("LAND_GPU_PLAN", str(tmp_path / "plan"))
    seed = tmp_path / "seed"
    for path in COPIED:
        source, target = REPO / path, seed / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(source, target)
    written = {
        "tools/review-bar.toml": BAR,
        "docs/a.md": "a\n",
        "keys/signer.py": "first\nsecond\nthird\n",
        "pyproject.toml": WORKSPACE,
        ".gitignore": "out/\n.venv/\n",
    }
    for path, text in written.items():
        (seed / path).parent.mkdir(parents=True, exist_ok=True)
        (seed / path).write_text(text, encoding="utf-8")
    world = World(
        origin=tmp_path / "origin.git",
        checkout=tmp_path / "checkout",
        worktree=tmp_path / "pr",
        state=tmp_path / "gh.json",
        records=tmp_path / "records",
        box=f"{cli_name} box",
    )
    subprocess.run(["git", "init", "-qb", "main", str(seed)], check=True)
    world.git(seed, "add", ".")
    world.git(seed, "commit", "-qm", "seed")
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(world.origin)], check=True)
    subprocess.run(["git", "clone", "-q", str(world.origin), str(world.checkout)], check=True)
    world.git(world.checkout, "worktree", "add", "-qb", "feat/x", str(world.worktree), "origin/main")
    monkeypatch.chdir(world.checkout)
    return world


def _land(world: World, *flags: str) -> int:
    return land.main(["7", "--poll-s", "0.01", "--records", str(world.records), *flags])


@pytest.mark.model
@pytest.mark.assertion("LAND-1")
def test_land_enqueues_the_green_head_proves_the_squash_and_removes_the_worktree_and_branch(world, capsys):
    """The happy path: CI in progress, then green; no gpu lane and no review for a documentation change; the body
    gains the marked section; the enqueue names the head; the merged commit is that head on main; the worktree, with
    only a venv ignored in it, and the branch go. A landing that enqueued a stale head, skipped the wait, deleted with
    -D or kept a worktree for a folder a sync rebuilds would fail here."""
    head = world.open_pull("docs/a.md")
    (world.worktree / ".venv" / "bin").mkdir(parents=True)
    (world.worktree / ".venv" / "bin" / "python").write_text("venv\n")

    status = _land(world)

    lines = capsys.readouterr().out.splitlines()
    merged = world.git(world.origin, "rev-parse", "main").strip()
    seen = world.seen()
    assert status == land.EXIT_LANDED
    assert lines[-1] == f"landed: #7 as {merged}"
    assert ["oid=" + head] == [a for call in seen["calls"] if "LandEnqueue" in str(call) for a in call if "oid=" in a]
    assert "<!-- land:checks -->" in seen["body"]
    assert "gpu lane: not run" in seen["body"]
    assert "review: not owed" in seen["body"]
    assert not world.worktree.exists()
    assert world.git(world.checkout, "branch", "--list", "feat/x") == ""


@pytest.mark.model
@pytest.mark.assertion("LAND-1")
@pytest.mark.parametrize(
    ("checks", "required", "named"),
    [
        ([[TEST, "COMPLETED", "FAILURE"], [GATE, "COMPLETED", "FAILURE"]], [GATE], f"failed: {TEST} on #7"),
        ([[TITLE, "COMPLETED", "SKIPPED"]], [TITLE], f"failed: {TITLE} on #7: it finished skipped"),
        (
            [[TITLE, "COMPLETED", "SUCCESS"], [TITLE, "COMPLETED", "FAILURE"]],
            [TITLE],
            f"failed: {TITLE} on #7: it finished failure",
        ),
    ],
    ids=[
        "a red job is named before the gate that sums it",
        "a required check skipped fails",
        "a newer red run fails over an older green one",
    ],
)
def test_a_red_check_fails_the_landing_by_its_name_and_nothing_is_enqueued(world, capsys, checks, required, named):
    """A red check stops the landing before the queue, naming the job that failed rather than the gate, and a
    required check that finished skipped counts as red. Enqueueing past either would land unchecked code."""
    world.open_pull("docs/a.md", checks=checks, required=required)

    status = _land(world)

    assert status == land.EXIT_FAILED
    assert capsys.readouterr().out.splitlines()[-1].startswith(named)
    assert not [call for call in world.seen()["calls"] if "LandEnqueue" in str(call)]


@pytest.mark.model
@pytest.mark.assertion("LAND-1")
@pytest.mark.parametrize(
    "checks",
    [
        [[TITLE, "COMPLETED", "CANCELLED"], [GATE, "COMPLETED", "SUCCESS"], [TITLE, "COMPLETED", "SUCCESS"]],
        [[GATE, "COMPLETED", "FAILURE"], [TITLE, "COMPLETED", "SUCCESS"], [GATE, "COMPLETED", "SUCCESS"]],
    ],
    ids=["a title run a newer run cancelled", "a draft's red gate before the ready run's green one"],
)
def test_only_the_newest_run_of_each_check_counts(world, capsys, checks):
    """The head's rollup keeps every run of a check: a title run its concurrency group cancelled when a body edit
    started another, and the draft's gate, red by design, beside the run after the pull request was marked ready.
    Only each check's newest run counts, as the base branch's rules count it. A landing that read every run would fail
    a green pull request on a run nothing counts any more, and one that took any passing run would land over a newer
    red one (the red-check table's last row)."""
    world.open_pull("docs/a.md", checks=checks, required=[GATE, TITLE])

    assert _land(world) == land.EXIT_LANDED
    assert capsys.readouterr().out.splitlines()[-1].startswith("landed: #7 as ")


@pytest.mark.model
@pytest.mark.assertion("LAND-1")
@pytest.mark.parametrize(
    ("state", "status", "enqueues", "last"),
    [
        ({"groups": ["fail", "merge"], "group_red": [TEST]}, land.EXIT_LANDED, 2, "landed: #7 as "),
        (
            {"groups": ["fail", "fail"], "group_red": [TEST]},
            land.EXIT_FAILED,
            2,
            f"failed: {TEST} on #7: it failed in",
        ),
        (
            {"groups": ["fail", "merge"], "group_red": ["rust"]},
            land.EXIT_FAILED,
            1,
            "failed: rust on #7: it failed in",
        ),
        ({"groups": ["fast", "merge"], "group_red": [TEST]}, land.EXIT_LANDED, 2, "landed: #7 as "),
        (
            {"groups": ["merge"], "group_red": [TEST], **QUEUED},
            land.EXIT_FAILED,
            0,
            f"failed: {TEST} on #7: it failed",
        ),
    ],
    ids=[
        "one flake is enqueued again",
        "a second failure stops",
        "a check new to the group stops at once",
        "a group that fails before any look is still judged by its checks",
        "a pull request queued before the landing is never enqueued again",
    ],
)
def test_a_failed_merge_group_is_enqueued_once_more_only_for_checks_that_passed_here(
    world, capsys, state, status, enqueues, last
):
    """A merge group that fails only checks the pull request's own run passed is enqueued once more, even when it
    failed before a look saw it in the queue; a second failure, a check that never passed here (a job the pull
    request's run skipped), or a pull request someone queued before the landing checked it fails at once by its
    name."""
    world.open_pull("docs/a.md", **state)

    assert _land(world) == status
    assert capsys.readouterr().out.splitlines()[-1].startswith(last)
    assert len([call for call in world.seen()["calls"] if "LandEnqueue" in str(call)]) == enqueues


@pytest.mark.model
@pytest.mark.assertion("LAND-1")
@pytest.mark.parametrize(
    ("state", "wait", "status", "last", "group_reads"),
    [
        ({"groups": ["lag"], "removed": None}, MINUTE, land.EXIT_LANDED, "landed: #7 as ", 1),
        ({"groups": ["lag"], "removed": "failed_checks"}, MINUTE, land.EXIT_LANDED, "landed: #7 as ", 1),
        ({"groups": ["lag"], "removed": None, "lag_reads": 3}, MINUTE, land.EXIT_LANDED, "landed: #7 as ", 3),
        (
            {"groups": ["lag"], "removed": None, "lag_reads": 4},
            MINUTE,
            land.EXIT_FAILED,
            "failed: merge group on #7: taken out of the queue (None); see https://pr/7",
            4,
        ),
        (
            {"groups": ["fast"], "removed": "merge_conflict"},
            ("--poll-s", "0.05", "--merge-minutes", "0.0005"),
            land.EXIT_FAILED,
            "failed: merge group on #7: taken out of the queue (merge_conflict); see https://pr/7",
            4,
        ),
        (
            {"groups": ["fail", "merge"], "removed": None, "cancelled_after": 1},
            MINUTE,
            land.EXIT_FAILED,
            "failed: merge group on #7: taken out of the queue (None); see https://pr/7",
            1,
        ),
        (
            {"groups": ["fail", "merge"], "removed": None, "cancelled_after": 0},
            MINUTE,
            land.EXIT_FAILED,
            "failed: merge group on #7: taken out of the queue (None); see https://pr/7",
            1,
        ),
        (
            {"groups": ["fail", "merge"], "removed": None, "cancelled_after": 0, "group_red": [TEST]},
            MINUTE,
            land.EXIT_FAILED,
            f"failed: {TEST} on #7: it failed in the merge group (None); see https://ci/{TEST}",
            1,
        ),
        (
            {"groups": ["fail", "merge"], "removed": None, "cancelled_after": 1, "group_red": [TEST]},
            MINUTE,
            land.EXIT_FAILED,
            f"failed: {TEST} on #7: it failed in the merge group (None); see https://ci/{TEST}",
            1,
        ),
    ],
    ids=[
        "no removal recorded yet",
        "an earlier removal's reason still shown",
        "a merge shown at the last look lands",
        "a merge shown after the last look fails",
        "taken out for good fails after the looks, past the wait's end",
        "taken out mid-run is no merge",
        "a group cancelled by the removal is no flake",
        "a failure beside the removal's cancels is named, not enqueued again",
        "a failure beside checks still running is named, not enqueued again",
    ],
)
def test_a_pull_request_read_out_of_the_queue_before_github_shows_its_merge_lands_once_it_does(
    world, capsys, state, wait, status, last, group_reads
):
    """GitHub takes a merged group's pull request out of the queue a moment before it shows the merge, so a look
    between the two finds it neither queued nor merged with every check of its group passed, whatever reason its last
    removal gives. The landing looks again, at most three times, reading the group's checks once a look, and once the
    merge shows proves the squash and removes the worktree; a merge the third look doesn't show, or a pull request
    taken out for good, fails naming the removal, even when the wait ends among the looks. One taken out while its
    group still ran fails at the first read of its group, as taken out or by the check that failed beside the rest,
    and is never enqueued again, whether the rest read in progress or already cancelled. A landing that failed the
    first such look would leave a merged pull request unproven with its worktree in place; one that stopped at the
    wait's end would call a pull request out of the queue still in it; one that took a fourth look, or stopped at the
    second, would wait past its bound or fail a merge within it; one that looked again at a group still running would
    wait out its looks on a pull request someone took out; and one that took a failure beside checks cancelled or
    still running for a flake would enqueue that pull request again."""
    world.open_pull("docs/a.md", **state)

    assert _land(world, *wait) == status
    lines = capsys.readouterr().out.splitlines()
    calls = [str(call) for call in world.seen()["calls"]]
    assert lines[-1].startswith(last)
    assert any(line.startswith("squash: ") for line in lines) is (status == land.EXIT_LANDED)
    assert world.worktree.exists() is (status != land.EXIT_LANDED)
    assert len([call for call in calls if "LandEnqueue" in call]) == 1
    assert len([call for call in calls if "LandCommit" in call]) == group_reads


@pytest.mark.model
@pytest.mark.assertion("LAND-2")
@pytest.mark.parametrize(
    ("gpu_run", "flags", "status", "last"),
    [
        (("0", "destroyed"), GPU_FLAGS, land.EXIT_LANDED, "landed: #7 as "),
        (("1", "destroyed"), GPU_FLAGS, land.EXIT_FAILED, "failed: gpu lane on #7: the lane failed"),
        (("2", ""), GPU_FLAGS, land.EXIT_FAILED, "failed: gpu lane on #7: nothing was rented"),
        (("3", "left"), GPU_FLAGS, land.EXIT_BOX_LEFT, "failed: gpu lane on #7: its box may still exist"),
        (
            ("kill", "created"),
            GPU_FLAGS,
            land.EXIT_BOX_LEFT,
            "failed: gpu lane on #7: its box may still exist ({box} exited -9)",
        ),
        (
            ("1", "created"),
            GPU_FLAGS,
            land.EXIT_BOX_LEFT,
            "failed: gpu lane on #7: its box may still exist ({box} exited 1 and rental.json says created)",
        ),
        (
            ("2", "creating"),
            GPU_FLAGS,
            land.EXIT_BOX_LEFT,
            "failed: gpu lane on #7: its box may still exist ({box} exited 2 and rental.json says creating)",
        ),
        (("0", ""), (), land.EXIT_FAILED, "failed: gpu lane on #7: it covers this change"),
    ],
    ids=[
        "green lands",
        "red fails",
        "nothing rented fails",
        "a box left exits 4",
        "a signal exits 4",
        "a red lane whose box stands exits 4",
        "a refusal after the create exits 4",
        "no options",
    ],
)
def test_a_change_the_gpu_lane_covers_lands_only_on_its_green_run_at_the_head(
    world, capsys, monkeypatch, gpu_run, flags, status, last
):
    """A change under the gpu lane's tests makes the landing run the box group's `run` at exactly the head and land
    only on its exit 0; a red lane, nothing rented, a box that may be left (gpu-run's exit 3, any status gpu-run never
    gives, a signal's among them, or an exit 1 or 2 whose rental record doesn't say the box was destroyed or never
    created) and a landing given no rental options never reach the queue, and only the box cases exit 4."""
    monkeypatch.setenv("LAND_GPU_EXIT", gpu_run[0])
    monkeypatch.setenv("LAND_GPU_STATE", gpu_run[1])
    head = world.open_pull("node/engine/tests/gpu/test_kernel.py")

    assert _land(world, *flags) == status
    assert capsys.readouterr().out.splitlines()[-1].startswith(last.format(box=world.box))
    if flags:
        ran = (world.records.parent / "gpu-args").read_text()
        assert f"--commit {head}" in ran
        assert re.search(rf"--run-dir {re.escape(str(world.records))}/[^/ ]+/gpu-lane ", ran)


@pytest.mark.model
@pytest.mark.assertion("LAND-2")
def test_a_second_landing_runs_the_gpu_lane_in_a_new_folder_and_keeps_the_first_log(world, capsys, monkeypatch):
    """Running the landing again, as exit 1, 3 and 4 tell the operator to, gives the gpu lane a new run folder and log:
    reusing the first would truncate the log that may name a live box, and gpu-run refuses a run folder that isn't
    empty, so every rerun would fail as nothing rented."""
    monkeypatch.setenv("LAND_GPU_EXIT", "1")
    world.open_pull("node/engine/tests/gpu/test_kernel.py")

    statuses = [_land(world, *GPU_FLAGS), _land(world, *GPU_FLAGS)]

    failed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("failed:")]
    assert statuses == [land.EXIT_FAILED, land.EXIT_FAILED]
    assert [line.split(";")[0] for line in failed] == ["failed: gpu lane on #7: the lane failed"] * 2
    assert len(list(world.records.glob("*/gpu-lane.log"))) == 2


def _preempted(zone: str, stage: str = "started") -> str:
    """A plan line for a `run` gpu-run ends with its box left because GCP stopped it in `zone` before its deadline, its
    record holding the box script's `stage` as gpu-run writes it (`provision.STARTED`), or none when `stage` is empty,
    as when the stop came before the script's start."""
    script = f', "script": "{stage}"' if stage else ""
    return f'3 left "zone": "{zone}", "preempted_utc": 1794700000{script}'


# why: an attach that found the lane's script killed by GCP's stop before it wrote a status, as a box's restart reads
# (`detached.RESTARTED`), brought its log home and destroyed the box
KILLED = '1 destroyed "script_status": 137'


@pytest.mark.model
@pytest.mark.assertion("LAND-2")
@pytest.mark.parametrize(
    ("plan", "status", "commands", "last", "avoided"),
    [
        (
            [_preempted("us-south1-a"), KILLED, "0 destroyed"],
            land.EXIT_LANDED,
            ["run", "attach", "run"],
            "landed: #7 as ",
            (),
        ),
        (
            [_preempted("us-south1-a"), '0 destroyed results "script_status": 0', "0 destroyed"],
            land.EXIT_LANDED,
            ["run", "attach"],
            "landed: #7 as ",
            (),
        ),
        (
            [_preempted("us-south1-a"), '1 destroyed results "script_status": 137', "0 destroyed"],
            land.EXIT_FAILED,
            ["run", "attach"],
            "failed: gpu lane on #7: the lane failed; see ",
            (),
        ),
        (
            [_preempted("us-south1-a"), '1 destroyed "script_status": 1', "0 destroyed"],
            land.EXIT_FAILED,
            ["run", "attach"],
            "failed: gpu lane on #7: the lane failed; see ",
            (),
        ),
        (
            [_preempted("us-south1-a", "starting"), "3 left", "0 destroyed", "0 destroyed"],
            land.EXIT_BOX_LEFT,
            ["run", "attach"],
            "failed: gpu lane on #7: GCP preempted its box in us-south1-a and {box} attach left it; see ",
            (),
        ),
        (
            [_preempted("us-south1-a", ""), "3 left", "0 destroyed"],
            land.EXIT_BOX_LEFT,
            ["run", "destroy"],
            "failed: gpu lane on #7: GCP preempted its box in us-south1-a and {box} destroy left it; see ",
            (),
        ),
        (
            [
                *(_preempted("us-south1-a"), "1 destroyed"),
                *(_preempted("us-central1-b"), "1 destroyed"),
                *(_preempted("us-west1-a"), "1 destroyed"),
            ],
            land.EXIT_TIMED_OUT,
            ["run", "attach"] * 3,
            "failed: gpu lane on #7: GCP preempted all 3 rentals (us-south1-a, us-central1-b, us-west1-a); run tools",
            ("us-central1-b", "us-central1-c", "us-central1-f"),
        ),
        (
            ['3 left "zone": "us-south1-a"'],
            land.EXIT_BOX_LEFT,
            ["run"],
            "failed: gpu lane on #7: its box may still exist ({box} exited 3)",
            (),
        ),
    ],
    ids=[
        "a lane the stop killed is rented again",
        "a green lane attach reads lands",
        "a red lane attach reads fails",
        "a setup that failed on its own fails",
        "a box attach leaves stays",
        "a box whose script never started and destroy leaves stays",
        "every rental preempted",
        "a box left past its deadline exits 4",
    ],
)
def test_a_preempted_lane_goes_to_attach_or_destroy_and_only_a_lane_the_stop_ended_is_rented_again(
    world, capsys, plan, status, commands, last, avoided
):
    """A rental gpu-run left because GCP preempted its box goes to gpu-run's attach when its record holds the script's
    start, STARTING among them, and to destroy --no-results when it holds none, which attach would refuse. attach's
    verdict stands when the lane's results came home (a red one under the 137 a SIGKILL gives included) or its script
    ended on its own; a box either command leaves exits 4 naming that command, with nothing more destroyed; and only a
    lane the stop killed, or that never started, is rented again in a new folder outside every region that preempted
    one, at most 3 rentals; a box left for another reason, GCP's guard at the deadline among them, exits 4 untouched. A
    landing that rented again over a verdict would land a green rerun over a red lane, one that destroyed a box attach
    left would delete its log and results, one that named attach for a box destroy left would point at a command that
    refuses it, one that never left a preempting region would meet the same preemption, and one with no bound would
    rent without end."""
    (world.records.parent / "plan").write_text("".join(f"{line}\n" for line in plan))
    world.open_pull("node/engine/tests/gpu/test_kernel.py")

    landed = _land(world, *GPU_FLAGS)

    calls = [call.split() for call in (world.records.parent / "gpu-args").read_text().splitlines()]
    runs = [call for call in calls if call[0] == "run"]
    folders = [Path(run[run.index("--run-dir") + 1]).name for run in runs]
    assert landed == status
    assert capsys.readouterr().out.splitlines()[-1].startswith(last.format(box=world.box))
    assert [call[0] for call in calls] == commands
    assert "--zone" not in runs[0]
    assert all("us-south1-a" not in run and "us-south1-b" not in run and "us-east4-c" in run for run in runs[1:])
    assert not set(avoided) & set(runs[-1])
    assert folders == ["gpu-lane", "gpu-lane-2", "gpu-lane-3"][: len(runs)]


def _review(
    world: World,
    entries: Sequence[tuple[str, str, str, list[dict[str, object]]]],
    *,
    triggers: str = "",
    verdict: str | None = None,
    verdicts: str = "",
) -> Path:
    """A review runner's record of a complete standards and spec review for each (mode, base, head, spec findings),
    with `triggers` and `verdicts` as the reviewer's triggers.tsv and verdicts.tsv beside it when given; with
    `verdict`, each fix-only result carries verdicts, the spec one giving `verdict` on the first spec result's first
    finding."""
    folder = world.records.parent / "review"
    folder.mkdir()
    for name, text in (("triggers.tsv", triggers), ("verdicts.tsv", verdicts)):
        if text:
            (folder / name).write_text(text)
    scores = [{"check": c, "score": 9, "not_applicable": False, "evidence": "e", "to_ten": "t"} for c in range(16, 29)]
    lines = []
    for number, (mode, base, head, findings) in enumerate(entries):
        for axis in ("standards", "spec"):
            result = {
                "axis": axis,
                "target": {"mode": mode, "base": base, "head": head},
                "findings": findings if axis == "spec" else [],
                "low_confidence": [],
                "scores": scores if axis == "standards" else [],
                "checks_run": [{"command": "git diff --stat", "result": "1 file changed"}],
                "surveyed_not_inspected": [],
                "decisions_consulted": [],
                "coverage": {"files_in_diff": 1, "files_inspected": 1, "complete": True},
            }
            if mode == "since" and verdict is not None:
                given = {"result": "spec-0.json", "finding": 0, "verdict": verdict, "reason": "r"}
                result["verdicts"] = [given] if axis == "spec" else []
            (folder / f"{axis}-{number}.json").write_text(json.dumps(result))
            lines.append(f"{axis}-{number}.json\t{axis}\t{mode}\t{base}\t{head}\t1\n")
    (folder / "accepted.tsv").write_text("".join(lines))
    return folder


# why: a fix-only run after a branch review's MUST on keys/signer.py: the file its fix changes, the verdict its
# results give on the MUST, none for a run written before verdicts, and the reviewer's verdicts.tsv
FIXES = {
    "fix elsewhere": ("docs/a.md", None, ""),
    "fix in the file": ("keys/signer.py", None, ""),
    "closed by a verdict": ("docs/a.md", "closed", ""),
    "kept open by a verdict": ("keys/signer.py", "open", ""),
    "closed by verdicts.tsv": (
        "docs/a.md",
        None,
        "spec-1.json\tspec-0.json\t0\tclosed\tthe fix is a test elsewhere\n",
    ),
}


def _reviewed(world: World, scenario: str) -> tuple[str, ...]:
    """Open pull request 7 on a review-class file as `scenario` says, with the review record it names; the flags."""
    head = world.open_pull("keys/a\\b.py" if scenario == "backslash" else "keys/signer.py")
    base = world.git(world.checkout, "merge-base", "origin/main", head).strip()
    match scenario:
        case "orphan":
            world.orphan()
        case "must of class none" | "must of class security":
            finding = {**MUST, "class": scenario.removeprefix("must of class ")}
            return ("--review", str(_review(world, [("branch", base, head, [finding])])))
        case "must" | "uncommitted after":
            later = [("uncommitted", base, head, [])] if scenario == "uncommitted after" else []
            return ("--review", str(_review(world, [("branch", base, head, [MUST]), *later])))
        case "pushed after":
            folder = _review(world, [("branch", base, head, [])])
            world.push("keys/signer.py")
            return ("--review", str(folder))
        case fix if fix in FIXES:
            pushed, verdict, filed = FIXES[fix]
            chain = [("branch", base, head, [MUST]), ("since", head, world.push(pushed), [])]
            return ("--review", str(_review(world, chain, verdict=verdict, verdicts=filed)))
        case "base inside the branch":
            later = world.push("keys/signer.py")
            return ("--review", str(_review(world, [("branch", head, later, [])])))
    return ()


MUST = {
    "check": 7,
    "class": "wrong_results",
    "path": "keys/signer.py",
    "line": 1,
    "severity": "MUST",
    "confidence": 90,
    "statement": "s",
    "hostile_input": "h",
    "evidence_demanded": "e",
    "evidence_exists": True,
    "design_line": "d",
}


@pytest.mark.model
@pytest.mark.assertion("LAND-2")
@pytest.mark.parametrize(
    ("scenario", "status", "last"),
    [
        ("none", land.EXIT_FAILED, "failed: review owed on #7: the review class holds keys/signer.py,"),
        ("backslash", land.EXIT_FAILED, "failed: review owed on #7: the review class holds keys/a\\b.py,"),
        ("orphan", land.EXIT_FAILED, "failed: review class on #7: git finds no merge base"),
        ("must", land.EXIT_FAILED, "failed: review owed on #7: the spec review has a wrong_results MUST at"),
        ("must of class none", land.EXIT_LANDED, "landed: #7 as "),
        ("must of class security", land.EXIT_LANDED, "landed: #7 as "),
        ("pushed after", land.EXIT_FAILED, "failed: review owed on #7: review-class files changed after the"),
        ("uncommitted after", land.EXIT_FAILED, "failed: review owed on #7: the spec review has a wrong_results MUST"),
        ("fix elsewhere", land.EXIT_FAILED, "failed: review owed on #7: the spec review has a wrong_results MUST"),
        ("fix in the file", land.EXIT_LANDED, "landed: #7 as "),
        ("closed by a verdict", land.EXIT_LANDED, "landed: #7 as "),
        ("kept open by a verdict", land.EXIT_FAILED, "failed: review owed on #7: the spec review has a wrong_results"),
        ("closed by verdicts.tsv", land.EXIT_LANDED, "landed: #7 as "),
        ("base inside the branch", land.EXIT_FAILED, "failed: review owed on #7: the standards review's base"),
    ],
    ids=[
        "no record is owed",
        "a name review_bar escapes is still in the class",
        "a diff git can't list fails, not lands",
        "a blocking MUST is owed",
        "a MUST of class none goes to the batch",
        "a security MUST goes to the batch in the single-party release",
        "a later push is owed",
        "a later uncommitted review hides no MUST",
        "a fix-only run written before verdicts that left the MUST's file alone leaves it open",
        "a fix-only run written before verdicts that changed the MUST's file closes it",
        "a fix-only run's verdict closes a MUST whose fix is in another file",
        "a fix-only run's verdict keeps open a MUST whose file it changed",
        "verdicts.tsv closes a MUST for a fix-only run written before verdicts",
        "a branch review from a base inside the branch skipped commits",
    ],
)
def test_a_review_class_change_lands_only_on_a_complete_review_without_a_blocking_must(
    world, capsys, scenario, status, last
):
    """A change to a path the review bar names, however git spells it, lands only with the runner's record of a
    complete standards and spec review from a base on main, or one fix-only run continuing it, that leaves no MUST
    of a blocking class open, `none` and `security` being the two that don't block, at a head whose review-class files
    are the ones that land; otherwise the landing says the review is owed, or that git couldn't list the change, and
    never enqueues. A fix-only run closes a MUST by its reviewer's verdict, wherever the fix landed, and one written
    before verdicts by the reviewer's verdicts.tsv line or else by changing the MUST's file. A landing that closed by
    the files a fix touched would hold a MUST fixed by a test open for good, and close one whose file a fix touched
    without fixing it."""
    flags = _reviewed(world, scenario)

    assert _land(world, *flags, *GPU_FLAGS) == status
    assert capsys.readouterr().out.splitlines()[-1].startswith(last)


OPEN = "failed: review owed on #7: the spec review has a wrong_results MUST at keys/signer.py:1"
CHANGED = "failed: review owed on #7: review-class files changed after the standards review at"


@pytest.mark.model
@pytest.mark.assertion("LAND-4")
@pytest.mark.parametrize(
    ("trigger", "given", "status", "last", "listed"),
    [
        ("crash", "", land.EXIT_LANDED, "landed: #7 as ", "keys/signer.py:1, trigger crash"),
        ("interrupt", "", land.EXIT_FAILED, OPEN, None),
        (None, "spec-0.json\t0\trace\tdown beside a live down\n", land.EXIT_LANDED, "landed: #7 as ", "race from"),
        ("normal", "spec-0.json\t0\tcrash\tcalled a crash\n", land.EXIT_FAILED, OPEN, None),
        (
            None,
            "spec-0.json\t0\tcrashed\tcalled a crash\n",
            land.EXIT_FAILED,
            "failed: review owed on #7: triggers",
            None,
        ),
    ],
    ids=[
        "a MUST only a crash reaches goes to the batch, listed in the body",
        "a MUST an interrupt reaches blocks",
        "triggers.tsv gives a MUST written without a trigger its trigger",
        "triggers.tsv never moves a MUST its review gave a trigger",
        "a trigger outside the table moves nothing",
    ],
)
def test_a_must_of_a_blocking_class_blocks_only_on_a_normal_run_or_an_interrupt(
    world, capsys, trigger, given, status, last, listed
):
    """A MUST of a blocking class blocks only when its trigger, the review's own or else the one the reviewer's
    triggers.tsv gives it, is normal or interrupt, or when it has none; a MUST an edge trigger moved lands and is
    listed in the body's checks section. A landing that blocked on a crash would never converge, one that let an
    interrupt through would ship a bug a Ctrl-C hits, and one that let triggers.tsv override a review's own trigger or
    took a trigger outside the table would move a MUST the review kept blocking."""
    head = world.open_pull("keys/signer.py")
    base = world.git(world.checkout, "merge-base", "origin/main", head).strip()
    finding = MUST if trigger is None else {**MUST, "trigger": trigger}
    folder = _review(world, [("branch", base, head, [finding])], triggers=given)

    assert _land(world, "--review", str(folder), *GPU_FLAGS) == status
    assert capsys.readouterr().out.splitlines()[-1].startswith(last)
    assert listed is None or listed in world.seen()["body"]


def _reviewed_merge(world: World, reviewed: str, merged: str) -> str:
    """The commit a fix-only review after a merge of main reads from, written here by hand as the review skill defines
    it: the tree `git merge-tree --write-tree` gives for the reviewed head and main's merged commit, those two as its
    parents, a fixed author, committer, date and message, so its id repeats."""
    merge = ("-c", "merge.conflictStyle=merge", "merge-tree", "--write-tree", reviewed, merged)
    tree = world.git(world.checkout, *merge).split("\n", 1)[0]
    who = "review <review@example.invalid> 0 +0000"
    text = f"tree {tree}\nparent {reviewed}\nparent {merged}\nauthor {who}\ncommitter {who}\n\n"
    text += f"review: {reviewed} merged with {merged}\n"
    command = ["git", "-C", str(world.checkout), "hash-object", "-t", "commit", "-w", "--stdin"]
    return subprocess.run(command, input=text, capture_output=True, text=True, check=True).stdout.strip()


def _chained(world: World, scenario: str) -> Path:
    """Pull request 7 with a branch review holding a MUST on keys/signer.py, or a clean one, then the fix-only hops or
    the merge of main `scenario` names; the record."""
    head = world.open_pull("keys/signer.py")
    base = world.git(world.checkout, "merge-base", "origin/main", head).strip()
    entries = [("branch", base, head, [MUST])]
    if scenario.startswith("three hops"):
        first, second = world.push("docs/a.md"), world.push("docs/a.md")
        third = world.push("keys/signer.py" if scenario.endswith("file") else "docs/a.md")
        return _review(
            world, [*entries, ("since", head, first, []), ("since", first, second, []), ("since", second, third, [])]
        )
    main = world.main_changes("keys/signer.py")
    merged = world.merge_main()
    match scenario:
        case "a clean review, then a merge":
            entries = [("branch", base, head, [])]
        case "a clean review, a merge, then a push":
            entries = [("branch", base, head, [])]
            world.push("keys/signer.py")
        case "merge then fix":
            entries.append(("since", _reviewed_merge(world, head, main), world.push("keys/signer.py"), []))
        case "merge alone":
            entries.append(("since", _reviewed_merge(world, head, main), merged, []))
        case "plain since across the merge":
            entries.append(("since", head, merged, []))
        case "since from main":
            entries.append(("since", main, merged, []))
    return _review(world, entries)


@pytest.mark.model
@pytest.mark.assertion("LAND-5")
@pytest.mark.parametrize(
    ("scenario", "status", "last"),
    [
        ("three hops, the last fixing the file", land.EXIT_LANDED, "landed: #7 as "),
        ("three hops, none fixing it", land.EXIT_FAILED, OPEN),
        ("merge then fix", land.EXIT_LANDED, "landed: #7 as "),
        ("merge alone", land.EXIT_FAILED, OPEN),
        ("plain since across the merge", land.EXIT_FAILED, OPEN),
        ("since from main", land.EXIT_FAILED, "failed: review owed on #7: the standards fix-only review at"),
        ("a clean review, then a merge", land.EXIT_LANDED, "landed: #7 as "),
        ("a clean review, a merge, then a push", land.EXIT_FAILED, CHANGED),
    ],
    ids=[
        "a chain of three fix-only hops reaches its branch review",
        "every hop keeps the branch review's MUST open until one changes its file",
        "a hop after a merge of main reads from the reviewed head merged with main",
        "a file only main changed leaves the MUST on it open",
        "a plain hop across a merge of main clears no MUST on a file only main changed",
        "a hop from a commit no rebuild gives continues nothing",
        "a merge of main after the last review owes no review of main's files",
        "a push after that merge is still owed",
    ],
)
def test_a_fix_only_chain_reaches_its_branch_review_through_every_hop_and_across_a_merge_of_main(
    world, capsys, scenario, status, last
):
    """tools/land walks any number of fix-only hops back to the branch review, each from the head before it, or,
    after a merge of main, from that head merged with the main commit the hop's head holds, rebuilt here to the same
    id; a MUST on a file closes only when a hop's own diff from there changes it, and the review-class files that land
    are held to the last reviewed head merged with main's commit the same way. A landing that read one hop would owe a
    fresh review after every second fix, one that took a hop's files from the reviewed head across a merge would let
    main's edit to a file close the MUST on it unreviewed, and one that held the files to the reviewed head alone would
    owe a review no runner can give after a clean merge of main, whose diff from the merged commit is empty."""
    folder = _chained(world, scenario)

    assert _land(world, "--review", str(folder), *GPU_FLAGS) == status
    assert capsys.readouterr().out.splitlines()[-1].startswith(last)


@pytest.mark.model
@pytest.mark.assertion("LAND-3")
@pytest.mark.parametrize(
    ("leftover", "commit", "kept"),
    [
        ("notes.txt", True, "kept: branch feat/x holds"),
        ("notes.txt", False, "kept: worktree "),
        ("out/run.json", False, "kept: worktree "),
    ],
    ids=[
        "a commit that didn't land keeps the branch",
        "a file in the worktree keeps it and the branch",
        "an ignored record keeps it and the branch",
    ],
)
def test_cleanup_keeps_a_worktree_or_branch_that_holds_work_that_did_not_land(world, capsys, leftover, commit, kept):
    """After the merge the worktree and branch go only when nothing is lost: a local commit past the landed head
    keeps the branch, and an untracked file or an ignored one nothing regenerates (a run's records under `out/`,
    which `git worktree remove` deletes without a word) keeps the worktree and its branch. Either removed would lose
    work for good."""
    world.open_pull("docs/a.md")
    (world.worktree / leftover).parent.mkdir(parents=True, exist_ok=True)
    (world.worktree / leftover).write_text("unsaved\n")
    if commit:
        world.git(world.worktree, "add", "notes.txt")
        world.git(world.worktree, "commit", "-qm", "wip")

    assert _land(world) == land.EXIT_LANDED
    assert any(line.startswith(kept) for line in capsys.readouterr().out.splitlines())
    assert world.worktree.exists()
    assert world.git(world.checkout, "branch", "--list", "--format=%(refname:short)", "feat/x").strip() == "feat/x"


@pytest.mark.unit
@pytest.mark.assertion("LAND-1")
def test_the_checks_section_replaces_its_own_marked_section_and_keeps_the_rest():
    """A second landing's section replaces the first's and the author's text around it stays; appending again would
    stack stale results, and replacing the whole body would lose the author's."""
    first = with_section("Why.\n\nAfter.", ["ci: old"])

    second = with_section(first + "\nTail.", ["ci: new"])

    assert second.count("<!-- land:checks -->") == 1
    assert "ci: new" in second
    assert "ci: old" not in second
    assert second.startswith("Why.\n\nAfter.")
    assert second.endswith("Tail.")
