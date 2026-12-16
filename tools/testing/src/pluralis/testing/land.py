"""`tools/land N`: land pull request N on its checks, so no agent watches CI or the merge queue (AGENTS.md, "Checks
decide merges, not model reviews").

Usage, from the repository's top folder, under `op run` when the change may need the gpu lane:

    tools/land N [--review DIR] [--records DIR] [--owner NAME --max-usd USD --hours H [--gpu NAME]...]
        [--poll-s S] [--ci-minutes M] [--merge-minutes M]

It takes these steps in order and prints one line for each:

1. `ci`: waits, at most --ci-minutes, for every check on the head to finish. A check that finishes red fails the
   landing by its name (a job before the gate that only sums the jobs), and so does a check the base branch's rules
   require that finishes skipped.
2. `review`: when a changed path is in the review class, the paths the review bar names, requires the review runner's
   record in --review to hold a complete standards and spec review with no blocking MUST, at a head whose
   review-class files are the ones that land; else it fails with `review owed`, before any box is rented. A MUST blocks
   by its class and its trigger, and stays open until a later fix-only run's verdict closes it (`land_checks`), and
   each one a trigger moved to the batch list gets a line.
3. `gpu lane`: when the lane selection (`tools/check select`) chooses the gpu lane for the change, runs it at the head
   through `box run` with --owner, --max-usd, --hours and --gpu, which rents, runs, copies home and destroys on its
   own, and requires it green (`pluralis.testing.land_checks`). When GCP preempts the box (gpu-run leaves it, its
   record saying GCP stopped it before its deadline), gpu-run's `attach` starts it again, brings its log and any
   results home and destroys it, or, when the record proves the script never started, gpu-run's `destroy --no-results`
   deletes it: the verdict of a lane that ran to its end, or of a script that ended on its own, stands; a box either
   command leaves stays for its operator; and only a lane the stop killed, or that never started, is rented again,
   outside every region that preempted one, at most LANE_RENTALS rentals, each with its run folder and logs kept.
4. `body`: writes the three results into the marked section of the pull request's body, then waits again for the
   title check that the edit reruns.
5. `queue`: enqueues the head with `enqueuePullRequest` and `expectedHeadOid`; it never merges and never bypasses.
6. `merge`: waits, at most --merge-minutes, for the merge. When the merge group runs every check to its end and fails
   only checks that passed on the pull request's own run, it enqueues once more, unless the pull request was in the
   queue before this landing, which then never checked it; otherwise it fails, naming the check that failed, or the
   removal when none did. A look that finds the pull request out of the queue and unmerged with every check of its
   group passed, which is how GitHub shows a merged pull request for a moment before it shows the merge, is taken
   again, at most MERGE_LAG_LOOKS times and past the wait's end, before the landing fails.
7. `squash` and `cleanup`: proves the commit on the base branch is the head merged onto its parent and nothing else
   (`git merge-tree`), then removes the pull request's worktree with `git worktree remove` and its branch with
   `git branch -d`, each only when git agrees nothing is lost; anything left gets a `kept:` line.

The last line is `landed: #N as <sha>`, `failed: <check> on #N: <reason>; see <path>` or `refused: #N <reason>;
<action>`. Exit 0 landed; 1 failed, where an agent starts from the named check's output; 2 refused, nothing done that
needs undoing; 3 timed out, or GCP preempted every rental of the gpu lane, when running the same command again
continues; 4 the gpu lane's box may still exist (gpu-run said so, ran past its bound or ended by a signal), the line
names its log and the `box` command that finishes or ends it. A pull request already in the queue goes straight to the
wait, and one already merged to the proof and the cleanup. Each landing's records (the lane selection, the review tools
it read, each rental's run folder, `gpu-lane`, `gpu-lane-2` and so on, with its logs beside it) go to a new folder of
its own under --records, `out/land/pr-N` by default, so a second landing never writes over the first's.
"""

import argparse
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from pluralis.cli.lines import BOX_COMMAND, tell
from pluralis.cli.quantities import at_least, positive_finite, rental_hours
from pluralis.testing.land_checks import (
    GPU_BOX_LEFT,
    GPU_FAILED,
    GPU_NOT_RENTED,
    GPU_PASSED,
    LANE_RENTALS,
    GpuOptions,
    after_preemption,
    attached,
    box_may_stand,
    gpu_covers,
    log_of,
    preempted_zone,
    region_of,
    review_class,
    review_owed,
    run_gpu_lane,
    with_section,
    zones_outside,
)
from pluralis.testing.land_github import (
    Check,
    Failed,
    Pull,
    commit_checks,
    enqueue,
    group_commit,
    pull,
    required_checks,
    set_body,
)
from pluralis.testing.land_repo import changed_paths, clean_up, fetch, git, head_tree, squash_differs

EXIT_LANDED, EXIT_FAILED, EXIT_REFUSED, EXIT_TIMED_OUT, EXIT_BOX_LEFT = 0, 1, 2, 3, 4
# units: seconds. How often GitHub is asked again while CI or the queue runs: 120 of the API's 5,000 calls an hour
POLL_S: Final = 30.0
# units: minutes. CI's slowest path is the four ring-lane parts, each held under 10 minutes on GitHub's runner, then
# the coverage job; a queue of runners can double that, and 90 minutes past it CI has stalled
CI_MINUTES: Final = 90.0
# units: minutes. The ruleset gives a merge group 60 minutes for its checks, builds up to five entries at once and
# waits 5 minutes for a group to fill; 180 minutes covers one group ahead, this one and the one re-enqueue
MERGE_MINUTES: Final = 180.0
# why: GitHub takes a merged group's pull request out of the queue a second or so before it shows the merge; three
# more looks a poll apart (90 s at POLL_S) outlast that gap, and a pull request taken out for good still fails after
# them
MERGE_LAG_LOOKS: Final = 3


@dataclass(frozen=True, slots=True, kw_only=True)
class Stop:
    """Where the landing ended: its exit status and its last line."""

    status: int
    line: str


def _failed(check: str, number: int, reason: str, see: object) -> Stop:
    return Stop(status=EXIT_FAILED, line=f"failed: {check} on #{number}: {reason}; see {see}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Landing:
    """One landing of pull request `number` from the repository at `repo`, with its options."""

    repo: Path
    number: int
    records: Path
    review: Path | None
    gpu: GpuOptions | None
    poll_s: float
    ci_s: float
    merge_s: float

    def _read(self) -> Pull | Stop:
        found = pull(self.repo, self.number)
        if isinstance(found, Failed):
            return _failed("github", self.number, found.reason, "gh auth status")
        return found

    def _wait_ci(self, head: str, required: frozenset[str]) -> Pull | Stop:
        """The pull request once every check on `head` finished and none is red, every required one passed."""
        end = time.monotonic() + self.ci_s
        while True:
            found = self._read()
            if isinstance(found, Stop):
                return found
            if found.head != head:
                line = f"refused: #{self.number}'s head moved from {head[:12]} to {found.head[:12]} while CI ran"
                return Stop(status=EXIT_REFUSED, line=f"{line}; run tools/land {self.number} again")
            # why: the gate only sums the other jobs, so a red job before it names the cause
            red = sorted((c for c in found.checks if c.done and not c.passed), key=lambda c: c.name in required)
            red += [c for c in found.checks if c.done and c.name in required and c.conclusion != "SUCCESS"]
            if red:
                return _failed(red[0].name, self.number, f"it finished {red[0].conclusion.lower()}", red[0].url)
            passed = {c.name for c in found.checks if c.passed}
            if all(c.done for c in found.checks) and required <= passed:
                return found
            if time.monotonic() > end:
                running = sorted({c.name for c in found.checks if not c.done} | (required - passed))
                line = f"failed: ci on #{self.number}: {', '.join(running)} still running after {self.ci_s / 60:g} min"
                return Stop(status=EXIT_TIMED_OUT, line=f"{line}; run tools/land {self.number} again")
            time.sleep(self.poll_s)

    def _gpu_lane(self, tree: Path, found: Pull) -> str | Stop:
        covered = gpu_covers(tree, found.base, self.records / "selection")
        if isinstance(covered, str):
            return _failed("gpu lane", self.number, covered, self.records / "selection" / "selection.log")
        if not covered.holds:
            return f"gpu lane: not run; {covered.why}"
        if self.gpu is None:
            reason = f"it covers this change ({covered.why}) and --owner, --max-usd and --hours were not given"
            return _failed("gpu lane", self.number, reason, self.records / "selection" / "selection.json")
        rented = self._rentals(found.head, self.gpu)
        return rented if isinstance(rented, Stop) else self._judged(found.head, *rented)

    def _judged(self, head: str, status: int | None, run_dir: Path, log: Path, preempted: Sequence[str]) -> str | Stop:
        """The gpu lane's line, or where the landing stops, once gpu-run gave `status` for the rental in `run_dir`, its
        words in `log`, after GCP preempted the rentals before it in `preempted`."""
        # why: gpu-run's exit 0 proves no box is left, and its exits 1 and 2 only beside a rental record that proves
        # it, since it can give either after renting; any other status (3, a signal, a crash) or none at all (stopped
        # past its bound, perhaps mid-teardown) may leave one billing
        standing = box_may_stand(run_dir) if status in {GPU_FAILED, GPU_NOT_RENTED} else None
        if status in {GPU_FAILED, GPU_NOT_RENTED} and standing is None:
            reason = "the lane failed" if status == GPU_FAILED else "nothing was rented"
            return _failed("gpu lane", self.number, reason, log)
        if status != GPU_PASSED:
            ended = "ran past its bound" if status is None else f"exited {status}"
            ended += "" if standing is None else f" and {standing}"
            line = f"failed: gpu lane on #{self.number}: its box may still exist ({BOX_COMMAND} {ended}); see {log}"
            return Stop(
                status=EXIT_BOX_LEFT, line=f"{line}, then end it with {BOX_COMMAND} destroy --run-dir {run_dir}"
            )
        before = f"; GCP preempted the rentals before it in {', '.join(preempted)}" if preempted else ""
        return f"gpu lane: green at {head}; results in {run_dir / 'results'}{before}"

    def _rentals(self, head: str, options: GpuOptions) -> tuple[int | None, Path, Path, list[str]] | Stop:
        """gpu-run's status for the lane at `head`, the run folder of the rental it ended on, the log that holds its
        verdict and the zones GCP preempted a rental in before it. A rental GCP preempted goes to `box attach`, or to
        its `destroy --no-results` when the record proves the script never started (`attached`): the verdict attach
        reads stands, a box either command leaves stops the landing, and a lane the stop killed, or that never started,
        is rented again outside every region that preempted one, at most LANE_RENTALS rentals, each in its own
        folder."""
        preempted: list[str] = []
        for rental in range(1, LANE_RENTALS + 1):
            run_dir = self.records / ("gpu-lane" if rental == 1 else f"gpu-lane-{rental}")
            outside = zones_outside({region_of(zone) for zone in preempted})
            status = run_gpu_lane(self.repo, head, options, run_dir, zones=outside)
            zone = preempted_zone(run_dir) if status == GPU_BOX_LEFT else None
            if zone is None:
                return status, run_dir, log_of(run_dir), preempted
            command = after_preemption(run_dir)
            how = (
                "attach reads how its lane ended"
                if command[0] == "attach"
                else "its script never started, so destroy --no-results ends its box"
            )
            tell(f"gpu lane: GCP preempted rental {rental} of {LANE_RENTALS} in {zone}; {how}")
            ended = attached(self.repo, run_dir, options)
            if ended == GPU_BOX_LEFT:
                line = f"failed: gpu lane on #{self.number}: GCP preempted its box in {zone} and {BOX_COMMAND} "
                line += f"{command[0]} left it; see {log_of(run_dir, command[0])}, then run {BOX_COMMAND} "
                return Stop(status=EXIT_BOX_LEFT, line=line + " ".join(command))
            if ended is not None:
                return ended, run_dir, log_of(run_dir, command[0]), preempted
            preempted.append(zone)
            if rental < LANE_RENTALS:
                regions = ", ".join(sorted({region_of(z) for z in preempted}))
                tell(f"gpu lane: GCP's stop ended rental {rental} before its lane did; renting outside {regions}")
        line = f"failed: gpu lane on #{self.number}: GCP preempted all {LANE_RENTALS} rentals ({', '.join(preempted)})"
        return Stop(status=EXIT_TIMED_OUT, line=f"{line}; run tools/land {self.number} again")

    def _review(self, found: Pull) -> tuple[str, ...] | Stop:
        """The review's lines: whether it's owed and, when it isn't, each open MUST a trigger moved to the batch."""
        tools = self.records / "review-tools"
        paths = changed_paths(self.repo, f"origin/{found.base}", found.head)
        if isinstance(paths, str):
            return _failed("review class", self.number, paths, found.url)
        named = review_class(self.repo, found.base, found.head, paths, tools)
        if isinstance(named, str):
            return _failed("review class", self.number, named, tools)
        if not named:
            return ("review: not owed; no changed path is in the review class",)
        owed = review_owed(self.repo, self.review, tools, found.base, found.head, named)
        if owed.holds:
            return _failed("review owed", self.number, owed.why, self.review or tools)
        return (f"review: in the review class ({len(named)} paths); {owed.why}", *owed.more)

    def _checks(self, tree: Path, found: Pull, required: frozenset[str]) -> Pull | Stop:
        """CI, the gpu lane and the review, written into the body; the pull request once its checks pass again."""
        lines = [f"ci: {len(found.checks)} checks finished green at {found.head}"]
        tell(lines[0])
        # why: the review comes first, so a review owed stops the landing before a box is rented
        reviewed = self._review(found)
        if isinstance(reviewed, Stop):
            return reviewed
        for line in reviewed:
            tell(line)
        lane = self._gpu_lane(tree, found)
        if isinstance(lane, Stop):
            return lane
        tell(lane)
        lines += [*reviewed, lane]
        latest = self._read()
        if isinstance(latest, Stop):
            return latest
        written = set_body(self.repo, latest.node_id, with_section(latest.body, lines))
        if written is not None:
            return _failed("body", self.number, written.reason, latest.url)
        tell(f"body: check results written to #{self.number}")
        # why: editing the body reruns the title check (pr-title.yml, `edited`); one interval lets it register
        time.sleep(self.poll_s)
        return self._wait_ci(found.head, required)

    def _wait_merge(self, found: Pull, *, checked: bool) -> str | Stop:
        """The merged commit, after at most one enqueue more when the group fails only checks that passed on `found`'s
        own run and this landing `checked` the head before it entered the queue, and after at most MERGE_LAG_LOOKS
        looks more each time the pull request reads out of the queue and unmerged with every check of its group
        passed."""
        head, group, again = found.head, found.group_head, not checked
        passed_here = frozenset(c.name for c in found.checks if c.conclusion == "SUCCESS")
        lag_looks = 0
        end = time.monotonic() + self.merge_s
        # why: a departure's looks run to their end past the deadline, so the wait never says a pull request it read
        # out of the queue is still in it
        while time.monotonic() <= end or lag_looks > 0:
            time.sleep(self.poll_s)
            latest = self._read()
            if isinstance(latest, Stop):
                return latest
            if latest.merged_as:
                return latest.merged_as
            if latest.queued:
                group, lag_looks = latest.group_head or group, 0
                continue
            checks = self._group_checks(latest, group)
            if isinstance(checks, Stop):
                return checks
            # why: only a group whose every check passed can have merged; the removal reason is no evidence, since it
            # may still be an earlier removal's
            if checks and all(c.passed for c in checks) and lag_looks < MERGE_LAG_LOOKS:
                lag_looks += 1
                continue
            stop = self._out_of_queue(latest, checks, head, passed_here, again=again)
            if stop is not None:
                return stop
            group, again, lag_looks = None, True, 0
        line = f"failed: merge on #{self.number}: still in the queue after {self.merge_s / 60:g} min"
        return Stop(status=EXIT_TIMED_OUT, line=f"{line}; run tools/land {self.number} again")

    def _group_checks(self, found: Pull, group: str | None) -> tuple[Check, ...] | Stop:
        """The checks on the merge group the pull request left, `group` or the one `_group` finds."""
        at = self._group(found, group)
        if isinstance(at, Stop):
            return at
        checks = commit_checks(self.repo, at)
        if isinstance(checks, Failed):
            return _failed("github", self.number, checks.reason, found.url)
        return checks

    def _out_of_queue(
        self, found: Pull, checks: Sequence[Check], head: str, passed_here: frozenset[str], *, again: bool
    ) -> Stop | None:
        """Why the pull request left the queue unmerged with its group's `checks`, or None after enqueueing it once
        more, when every one of them finished, none cancelled, and those that failed all passed on the pull request's
        own run."""
        # why: a check cancelled or still running means the group was stopped before its end, as when someone takes the
        # pull request out of the queue mid-run, so it is no flake to enqueue again, and a cancelled check is no
        # failure to name
        stopped = any(not c.done or c.conclusion == "CANCELLED" for c in checks)
        failed = [c for c in checks if c.done and not c.passed and c.conclusion != "CANCELLED"]
        if failed and not stopped and not again and all(c.name in passed_here for c in failed):
            refused = enqueue(self.repo, found.node_id, head)
            if refused is not None:
                return _failed("queue", self.number, refused.reason, found.url)
            tell(f"queue: enqueued #{self.number} again; {failed[0].name} failed in the merge group, not here")
            return None
        new = [c for c in failed if c.name not in passed_here] or failed
        if not new:
            return _failed("merge group", self.number, f"taken out of the queue ({found.removed})", found.url)
        return _failed(new[0].name, self.number, f"it failed in the merge group ({found.removed})", new[0].url)

    def _group(self, found: Pull, group: str | None) -> str | Stop:
        """The failed merge group's commit: `group`, the last one a look saw, else the one GitHub's merge-group run
        names, for a group that failed before any look saw it."""
        if group is not None:
            return group
        named = group_commit(self.repo, found.base, self.number)
        if isinstance(named, Failed):
            return _failed("github", self.number, named.reason, found.url)
        if named is None:
            return _failed("queue", self.number, f"GitHub took it out of the queue ({found.removed})", found.url)
        return named

    def _finish(self, tree: Path, found: Pull, merged: str) -> Stop:
        fetched = fetch(self.repo, found.base, self.number, found.head)
        if fetched is not None:
            return _failed("squash proof", self.number, fetched, found.url)
        differs = squash_differs(self.repo, merged, found.head)
        if differs is not None:
            return _failed("squash proof", self.number, differs, found.url)
        tell(f"squash: {merged[:12]} is #{self.number}'s head merged onto its parent, and nothing else")
        for line in clean_up(self.repo, tree, found.branch, found.head, here=Path.cwd()):
            tell(line)
        return Stop(status=EXIT_LANDED, line=f"landed: #{self.number} as {merged}")

    def run(self) -> Stop:
        """Take the steps from where the pull request stands, to its last line."""
        found = self._read()
        if isinstance(found, Stop):
            return found
        if found.state == "CLOSED" or found.draft:
            what = "closed" if found.state == "CLOSED" else "a draft"
            return Stop(status=EXIT_REFUSED, line=f"refused: #{self.number} is {what}; open it, or mark it ready")
        fetched = fetch(self.repo, found.base, self.number, found.head)
        if fetched is not None:
            return _failed("fetch", self.number, fetched, found.url)
        with head_tree(self.repo, found.head) as tree:
            if isinstance(tree, str):
                return _failed("checkout", self.number, tree, self.repo)
            return self._land(tree, found)

    def _land(self, tree: Path, found: Pull) -> Stop:
        if found.merged_as:
            return self._finish(tree, found, found.merged_as)
        # why: a pull request already in the queue was enqueued by someone else, without this landing's review and gpu
        # lane, so a failed merge group never enqueues it again
        checked = not found.queued
        if checked:
            entered = self._enter_queue(tree, found)
            if isinstance(entered, Stop):
                return entered
            found = entered
        merged = self._wait_merge(found, checked=checked)
        return merged if isinstance(merged, Stop) else self._finish(tree, found, merged)

    def _enter_queue(self, tree: Path, found: Pull) -> Pull | Stop:
        required = required_checks(self.repo, found.base)
        if isinstance(required, Failed):
            return _failed("github", self.number, required.reason, found.url)
        waited = self._wait_ci(found.head, required)
        if isinstance(waited, Stop):
            return waited
        checked = self._checks(tree, waited, required)
        if isinstance(checked, Stop):
            return checked
        refused = enqueue(self.repo, checked.node_id, checked.head)
        if refused is not None:
            return _failed("queue", self.number, refused.reason, checked.url)
        tell(f"queue: #{self.number} enqueued at {checked.head}")
        return checked


def parse(argv: Sequence[str]) -> argparse.Namespace:
    """The command line; the gpu lane's options come all three or not at all, refused at parse with exit 2."""
    parser = argparse.ArgumentParser(prog="tools/land", description="Land a pull request on its checks.")
    parser.add_argument("number", type=at_least(1), help="the pull request's number")
    parser.add_argument("--review", type=Path, help="the review runner's output folder, for a review-class diff")
    parser.add_argument("--records", type=Path, help="the landing's records, out/land/pr-N by default")
    parser.add_argument("--owner", help="the gpu lane box's label owner, as in <owner>-gpu-lane-<nonce>")
    parser.add_argument("--max-usd", type=positive_finite, help="each gpu lane rental's spend ceiling, in USD")
    parser.add_argument("--hours", type=rental_hours, help="the gpu lane's longest run, in hours")
    parser.add_argument("--gpu", action="append", default=[], help="a GPU the gpu lane may rent; gpu-run's default")
    parser.add_argument("--poll-s", type=positive_finite, default=POLL_S, help="seconds between looks at GitHub")
    parser.add_argument("--ci-minutes", type=positive_finite, default=CI_MINUTES, help="the longest wait for CI")
    parser.add_argument("--merge-minutes", type=positive_finite, default=MERGE_MINUTES, help="the longest merge wait")
    args = parser.parse_args(argv)
    given = [args.owner is not None, args.max_usd is not None, args.hours is not None]
    if any(given) and not all(given):
        parser.error("the gpu lane needs --owner, --max-usd and --hours together")
    return args


def main(argv: Sequence[str]) -> int:
    """Land the pull request the command line names; print each step's line and the last line, return the status."""
    args = parse(argv)
    top = git(Path.cwd(), "rev-parse", "--show-toplevel")
    if not top.ok:
        tell("refused: tools/land runs inside the repository; cd into it and run it again")
        return EXIT_REFUSED
    repo = Path(top.out.strip())
    under = (args.records or repo / "out" / "land" / f"pr-{args.number}").resolve()
    under.mkdir(parents=True, exist_ok=True)
    # why: a folder of its own for each landing, since a rerun's gpu lane needs an empty run folder and the first's
    # log may name a box still to destroy
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    records = Path(tempfile.mkdtemp(prefix=f"{stamp}-", dir=under))
    gpu = GpuOptions(owner=args.owner, max_usd=args.max_usd, hours=args.hours, gpus=tuple(args.gpu))
    stop = Landing(
        repo=repo,
        number=args.number,
        records=records,
        review=args.review.resolve() if args.review else None,
        gpu=gpu if args.owner is not None else None,
        poll_s=args.poll_s,
        ci_s=args.ci_minutes * 60,
        merge_s=args.merge_minutes * 60,
    ).run()
    tell(stop.line)
    return stop.status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
