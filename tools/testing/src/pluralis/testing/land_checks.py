"""The checks `tools/land` (`pluralis.testing.land`) adds to CI: the gpu lane on a rented box when the change touches
code the lane covers, the one review the review class owes, and their record in the pull request's body.

Whether the gpu lane covers a change is the lane selection's own answer (`tools/check select`, run in a checkout of the
head), so no list of the lane's paths is copied here. The lane runs through `box run`, which rents, runs, copies the
results home and destroys on its own, and a box GCP preempts goes to gpu-run's own `attach`, which brings the box's log
and results home before it destroys it, or, when its record proves the script never started, to gpu-run's
`destroy --no-results` (`after_preemption`). This module holds the landing's rule on what follows a preemption
(`attached`): a verdict attach reads stands, a box either command leaves stays, and only a lane the stop killed, or
that never started, is rented again, outside every region that preempted one (`zones_outside`, from gpu-run's machine
table), at most LANE_RENTALS rentals.
The review class is the set of paths the review bar (`tools/review-bar.toml`) names, read at the base branch and at the
head by the base branch's copy of the review skill's `review_bar.py`, so a pull request can't narrow the bar or the
reader it is judged by. A review is accepted from its runner's record (`accepted.tsv` in its output folder), each line
judged complete or not by the base branch's `last_review.py`. For each axis, standards and spec, the last complete
review is a branch review from a base on the base branch, so it covered every commit of the pull request, or a
`--since` fix-only run that reaches such a branch review through any number of fix-only hops, each continuing the one
before from its head or, after a merge of main, from that head merged with main (`reviewed_merge`), as the runner reads
it. None may leave a MUST open that blocks: one whose class is outside NON_BLOCKING and whose trigger is in
BLOCKING_TRIGGERS or absent, a finding without one taking the trigger the reviewer's `triggers.tsv` gives it. A MUST
stays open until a later hop's reviewer judges it closed: the hop's own verdict on it, else the line the reviewer's
`verdicts.tsv` gives it for that hop, and only for a hop written before verdicts existed, with neither, a diff that
changed its file; and the head the chain reached must hold the review-class files that land."""

import json
import re
import shutil
import sys
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from pluralis.cli.detached import RESTARTED
from pluralis.cli.dispatch import command_name
from pluralis.cli.gcp import G4
from pluralis.cli.names import BOX
from pluralis.cli.provision import RENTAL_FILE, STARTED, STARTING
from pluralis.testing.gpu_run import RESULTS
from pluralis.testing.land_repo import git, run

# units: seconds. The lane selection reads every test's imports twice, about 7 s over this repository on a laptop
SELECTION_BOUND_S: Final = 600.0
# units: seconds. A review script reads one record folder
SCRIPT_BOUND_S: Final = 60.0
# units: seconds. `box run` bounds its own run by --hours and then tears down: copying the results home and destroying
# the box take at most GPU_TEARDOWN_S more, and it gets GPU_STOP_GRACE_S to tear down after a stop
GPU_TEARDOWN_S: Final = 1800.0
GPU_STOP_GRACE_S: Final = 900.0
REVIEW_TOOLS: Final = (
    ".claude/skills/review/scripts/review_bar.py",
    ".claude/skills/review/scripts/last_review.py",
    ".claude/skills/review/scripts/validate_findings.py",
    ".claude/skills/review/references/findings.schema.json",
)
REVIEW_BAR: Final = "tools/review-bar.toml"
AXES: Final = ("standards", "spec")
# why: the maintainer's rule for the single-party release sends a security MUST to the batch list, as a `none` one
NON_BLOCKING: Final = frozenset({"none", "security"})
# why: the review skill's trigger table: a MUST blocks only when a normal run or a signal the process can catch reaches
# it, and one with no trigger, as a review written before the field, blocks unless triggers.tsv gives it one
BLOCKING_TRIGGERS: Final = frozenset({"normal", "interrupt"})
# why: the reviewer's file beside accepted.tsv giving a trigger to a finding written without one, a line each: the
# result's file name, the finding's index in its `findings`, from 0, the trigger and a one-line reason, tab-separated
TRIGGERS_FILE: Final = "triggers.tsv"
TRIGGER_FIELDS: Final = 4
# why: the reviewer's file beside accepted.tsv giving a verdict a fix-only result holds none of, as one written before
# verdicts existed, a line each: the fix-only result's file name, the MUST's result file name, its index in that
# result's `findings`, from 0, `closed` or `open` and a one-line reason, tab-separated
VERDICTS_FILE: Final = "verdicts.tsv"
VERDICT_FIELDS: Final = 5
CLOSED: Final = "closed"
# why: the commit a fix-only review after a merge of main reads from, as the runner writes it: a fixed author,
# committer and date, so its id repeats
MERGED_BY: Final = "review <review@example.invalid> 0 +0000"
# why: the runner's accepted.tsv line, tab-separated: the result's file name, the axis, the mode, the base, the head
# and the number of files its diff held
FIELDS: Final = 6
# why: how review_bar.py prints a name on one line (its `shown`): a backslash doubled, and a control character or a
# byte that isn't UTF-8, held here as a lone surrogate, as `\xNN`
ESCAPED: Final = re.compile(r"[\\\x00-\x1f\x7f\udc80-\udcff]")
START: Final = "<!-- land:checks -->"
END: Final = "<!-- /land:checks -->"
SECTION: Final = re.compile(re.escape(START) + ".*?" + re.escape(END), re.DOTALL)
# why: what `box run` exits with (pluralis.cli.provision), and what each means for the landing
GPU_PASSED, GPU_FAILED, GPU_NOT_RENTED, GPU_BOX_LEFT = 0, 1, 2, 3
# why: the states of gpu-run's rental record that prove no box stands: its create refused, or its box destroyed
NO_BOX: Final = frozenset({"not_created", "destroyed"})
# why: the boxes one landing's gpu lane rents at most, each after GCP's stop killed the lane on the one before. If one
# G4 lane rental in two is preempted, one landing in 8 still ends preempted, and its line says to land again
LANE_RENTALS: Final = 3


@dataclass(frozen=True, slots=True, kw_only=True)
class GpuOptions:
    """What `box run` needs that the landing can't derive: the label's owner, the spend ceiling in USD, the longest run
    in hours and the GPUs to rent, its default when empty."""

    owner: str
    max_usd: float
    hours: float
    gpus: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Reviewed:
    """One complete review the runner recorded: its result's file name, its mode (`branch` or `since`), the base and
    head it covered, its findings and its verdicts on earlier MUSTs by result file and finding index, None when it was
    written before verdicts existed."""

    name: str
    mode: str
    base: str
    head: str
    findings: tuple[dict[str, Any], ...]
    verdicts: Mapping[tuple[str, int], str] | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Hop:
    """A review of a chain and the commit its changed files are counted from: the earlier review's head, or that head
    merged with main (`reviewed_merge`) when main came in between; for the branch review, its own base."""

    reviewed: Reviewed
    start: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Must:
    """An open MUST of a blocking class, by its result file and index in its `findings`, with its trigger: the
    review's own, else the one triggers.tsv gives it (`given` then true), else None."""

    result: str
    index: int
    finding: dict[str, Any]
    trigger: str | None
    given: bool

    def blocks(self) -> bool:
        """Whether it blocks the merge: its trigger is a normal run or an interrupt, or it has none."""
        return self.trigger is None or self.trigger in BLOCKING_TRIGGERS


@dataclass(frozen=True, slots=True, kw_only=True)
class Answer:
    """A check's answer: whether it holds, and why, in words for a line, with any further lines it gives."""

    holds: bool
    why: str
    more: tuple[str, ...] = ()


def gpu_covers(tree: Path, base: str, records: Path) -> Answer | str:
    """Whether the lane selection chooses the gpu lane for the change from `origin/<base>` to the head checked out in
    `tree`, and why; or why the selection couldn't answer. Its record stays in `records`."""
    # why: -B, since a byte-code file written into the checkout would be an untracked change the selection counts
    select = ["-B", "tools/runner/check.py", "select", "--base", f"origin/{base}", "--out-dir", str(records)]
    command = [sys.executable, *select]
    records.mkdir(parents=True, exist_ok=True)
    ran = run(command, cwd=tree, bound_s=SELECTION_BOUND_S, log=records / "selection.log")
    if not ran.ok:
        return f"tools/check select failed: {ran.words()}"
    lane = json.loads((records / "selection.json").read_text(encoding="utf-8"))["lanes"].get("gpu")
    if lane is None:
        return "the lane selection names no gpu lane"
    return Answer(holds=lane["selected"], why=lane["reason"])


def log_of(run_dir: Path, command: str = "") -> Path:
    """Where the `box` commands write their words for gpu-run's `run_dir`: `<run_dir>.log` for the rental's `run`, and
    `<run_dir>-<command>.log` for a later `command` on its box, beside the folder so the folder stays gpu-run's."""
    return run_dir.with_name(f"{run_dir.name}-{command}.log" if command else f"{run_dir.name}.log")


def run_gpu_lane(
    repo: Path, head: str, options: GpuOptions, run_dir: Path, *, zones: Sequence[str] = ()
) -> int | None:
    """Run the gpu lane at `head` on a rented box through `box run`, its record in `run_dir`, a new folder in this
    landing's own, and its words beside it (`log_of`), in one of `zones`, or any zone gpu-run ranks when none is given;
    its exit status, None past its bound."""
    money, hours = f"{options.max_usd:g}", f"{options.hours:g}"
    command = [command_name(), BOX, "run", "--owner", options.owner, "--max-usd", money, "--hours", hours]
    command += ["--run-dir", str(run_dir), "--commit", head]
    for gpu in options.gpus:
        command += ["--gpu", gpu]
    for zone in zones:
        command += ["--zone", zone]
    bound_s = options.hours * 3600 + GPU_TEARDOWN_S
    return run(command, cwd=repo, bound_s=bound_s, log=log_of(run_dir), grace_s=GPU_STOP_GRACE_S).status


def _record(run_dir: Path) -> dict[str, object] | None:
    """gpu-run's rental record in `run_dir`, None when there is none, and empty when it isn't a JSON object. gpu-run
    replaces the record whole (`provision.write_record`), so one that isn't JSON is a broken invariant and raises."""
    path = run_dir / RENTAL_FILE
    if not path.exists():
        return None
    record: object = json.loads(path.read_text(encoding="utf-8"))
    return cast("dict[str, object]", record) if isinstance(record, dict) else {}


def box_may_stand(run_dir: Path) -> str | None:
    """Why the rental record in gpu-run's `run_dir` leaves a box possibly standing, or None when it proves none
    does: no record, since gpu-run writes it before its first create, or a state in NO_BOX. gpu-run can exit 1 or 2
    after it rented (an exception its teardown didn't catch, a refusal raised in a step), so its status alone never
    proves this."""
    record = _record(run_dir)
    state = None if record is None else record.get("state")
    return None if record is None or state in NO_BOX else f"{RENTAL_FILE} says {state}"


def preempted_zone(run_dir: Path) -> str | None:
    """The zone of the box gpu-run left in `run_dir` because GCP stopped it before the rental's deadline, a spot
    preemption (`gpu_run.torn_down` writes `preempted_utc`); None for any other record, a box GCP's guard stopped at
    its deadline among them, since a new rental would run out its time again."""
    record = _record(run_dir) or {}
    zone = record.get("zone")
    preempted = record.get("state") == "left" and record.get("preempted_utc") is not None
    return zone if preempted and isinstance(zone, str) else None


def zones_outside(regions: Collection[str]) -> list[str]:
    """Every zone that offers the gpu lane's G4 outside `regions`, by name; none when `regions` is empty, which
    leaves gpu-run every zone it ranks. A region is the unit of a stockout (`gcp_rental.ZONE_TRIES`), so a region
    that just preempted a box is passed over whole."""
    return sorted(zone for zone in G4.zones if region_of(zone) not in regions) if regions else []


def region_of(zone: str) -> str:
    """The region of a GCP zone, `us-south1` of `us-south1-a`."""
    return zone.rsplit("-", 1)[0]


def after_preemption(run_dir: Path) -> list[str]:
    """The `box` command, after the command's name and the group's word, that settles the box GCP preempted under
    `run_dir`: `attach`, which reads how the box's script ended; or `destroy --no-results` when the record holds
    neither STARTING nor STARTED, which proves the script never started (`provision.STARTING`), so the box's disk holds
    only the commit's bundle and the script, and attach refuses such a record."""
    if (_record(run_dir) or {}).get("script") in {STARTING, STARTED}:
        return ["attach", "--run-dir", str(run_dir)]
    return ["destroy", "--run-dir", str(run_dir), "--no-results"]


def attached(repo: Path, run_dir: Path, options: GpuOptions) -> int | None:
    """What the `box` command settled for the box GCP preempted under `run_dir` (`after_preemption`), its words beside
    the folder under the command's name (`log_of`): attach starts the box again, polls its script to its end, brings
    its log and any results home and destroys the box only once they're proven, and destroy deletes a box whose script
    never started. GPU_BOX_LEFT while the box may stand, whatever kept it (its start refused for room, GCP stopping it
    again, a copy attach couldn't prove, a destroy GCP refused, either command past its bound), since it may bill and
    its disk may hold the lane's log and results; None once the box is gone with no verdict, no results home and its
    script killed before it wrote a status (`detached.RESTARTED`, which GCP's stop gives) or never started, so the lane
    may be rented again; otherwise attach's status, the verdict of a lane that ran to its end or of a script that ended
    on its own, which stands."""
    command = after_preemption(run_dir)
    argv = [command_name(), BOX, *command]
    bound_s = options.hours * 3600 + GPU_TEARDOWN_S
    ran = run(argv, cwd=repo, bound_s=bound_s, log=log_of(run_dir, command[0]), grace_s=GPU_STOP_GRACE_S)
    if ran.status is None or box_may_stand(run_dir) is not None:
        return GPU_BOX_LEFT
    script = (_record(run_dir) or {}).get("script_status")
    return None if script in {None, RESTARTED} and not (run_dir / RESULTS).exists() else ran.status


def _copy_review_tools(repo: Path, base: str, head: str, folder: Path) -> str | None:
    """Write the base branch's review scripts and schema into `folder`, with the review bar at the base and, when the
    head holds one, at the head; None, or why they couldn't be read."""
    folder.mkdir(parents=True, exist_ok=True)
    for path in REVIEW_TOOLS:
        shown = git(repo, "show", f"origin/{base}:{path}")
        if not shown.ok:
            return f"origin/{base} holds no {path}"
        (folder / Path(path).name).write_text(shown.out, encoding="utf-8", errors="surrogateescape")
    for name, commit in (("bar-base.toml", f"origin/{base}"), ("bar-head.toml", head)):
        shown = git(repo, "show", f"{commit}:{REVIEW_BAR}")
        if shown.ok:
            (folder / name).write_text(shown.out, encoding="utf-8", errors="surrogateescape")
    return None if (folder / "bar-base.toml").is_file() else f"origin/{base} holds no {REVIEW_BAR}"


def review_class(repo: Path, base: str, head: str, paths: Sequence[str], folder: Path) -> list[str] | str:
    """The changed `paths` the review bar names, at the base or at the head; or why the bar couldn't be read."""
    copied = _copy_review_tools(repo, base, head, folder)
    if copied is not None:
        return copied
    changed = folder / "changed-paths"
    changed.write_bytes("".join(f"{path}\0" for path in paths).encode("utf-8", "surrogateescape"))
    bars = [str(folder / name) for name in ("bar-base.toml", "bar-head.toml") if (folder / name).is_file()]
    ran = run([sys.executable, str(folder / "review_bar.py"), *bars], cwd=repo, bound_s=SCRIPT_BOUND_S, stdin=changed)
    if not ran.ok:
        return f"the review bar can't be read: {ran.words()}"
    named = {line.split("\t", 1)[0] for line in ran.out.splitlines()}
    found = [path for path in paths if _shown(path) in named]
    # why: a name the base branch's reader printed that this copy of its escaping misses counts by the whole diff
    return found if named <= {_shown(path) for path in found} else list(paths)


def _shown(path: str) -> str:
    """`path` as review_bar.py prints it."""
    return ESCAPED.sub(lambda match: "\\\\" if match[0] == "\\" else f"\\x{ord(match[0]) & 0xFF:02x}", path)


def _blobs(repo: Path, commit: str, paths: Sequence[str]) -> str | None:
    """The `git ls-tree` line of each of `paths` at `commit`: its mode, its blob id and its name; None when git
    can't read them."""
    listed = git(repo, "ls-tree", "-r", "-z", commit, "--", *paths)
    return listed.out if listed.ok else None


def _complete(review: Path, tools: Path, line: str, axis: str) -> Reviewed | None:
    """`line` of the record as a complete `axis` review, judged by the base branch's last_review.py over a record
    holding that line alone; None when it isn't one."""
    fields = line.split("\t")
    if len(fields) != FIELDS or fields[1] != axis or Path(fields[0]).name != fields[0]:
        return None
    if not (review / fields[0]).is_file():
        return None
    with tempfile.TemporaryDirectory(prefix="land-review-") as folder:
        alone = Path(folder)
        shutil.copyfile(review / fields[0], alone / fields[0])
        (alone / "accepted.tsv").write_text(f"{line}\n", encoding="utf-8")
        command = [
            sys.executable,
            str(tools / "last_review.py"),
            str(alone),
            axis,
            str(tools / "findings.schema.json"),
        ]
        if not run(command, cwd=alone, bound_s=SCRIPT_BOUND_S).ok:
            return None
        result = json.loads((alone / fields[0]).read_text(encoding="utf-8"))
    verdicts = None
    if "verdicts" in result:
        verdicts = {(verdict["result"], verdict["finding"]): verdict["verdict"] for verdict in result["verdicts"]}
    findings = tuple(result["findings"])
    return Reviewed(
        name=fields[0], mode=fields[2], base=fields[3], head=fields[4], findings=findings, verdicts=verdicts
    )


def reviewed_merge(repo: Path, reviewed: str, merged: str) -> str | None:
    """The commit a fix-only review after a merge of main reads from, as the runner builds it: the tree `git
    merge-tree --write-tree` gives for the reviewed head and the main commit `merged`, its conflicts marked so a diff
    from it shows each resolution, with those two as parents and MERGED_BY's fixed author, committer and date, written
    whole by `git hash-object`, so no identity, date or signing setting changes its id; None when git can't build
    it."""
    merge = git(repo, "-c", "merge.conflictStyle=merge", "merge-tree", "--write-tree", reviewed, merged)
    # why: merge-tree exits 1 for a merge with conflicts, whose tree it still writes
    if merge.status not in {0, 1}:
        return None
    tree = merge.out.split("\n", 1)[0]
    text = f"tree {tree}\nparent {reviewed}\nparent {merged}\nauthor {MERGED_BY}\ncommitter {MERGED_BY}\n\n"
    text += f"review: {reviewed} merged with {merged}\n"
    with tempfile.TemporaryDirectory(prefix="land-merge-") as folder:
        commit = Path(folder) / "commit"
        commit.write_text(text, encoding="utf-8")
        written = run(
            ["git", "-C", str(repo), "hash-object", "-t", "commit", "-w", "--stdin"],
            cwd=repo,
            bound_s=SCRIPT_BOUND_S,
            stdin=commit,
        )
    return written.out.strip() if written.ok else None


def _from(repo: Path, reviewed: str, merged: str) -> str | None:
    """The commit a review continuing from `reviewed` reads from once its head holds main's commit `merged`:
    `reviewed` when it already holds `merged`, since no merge of main came after it, else the two merged
    (`reviewed_merge`); None when git can't merge them."""
    if git(repo, "merge-base", "--is-ancestor", merged, reviewed).ok:
        return reviewed
    return reviewed_merge(repo, reviewed, merged)


def _merged(repo: Path, base: str, head: str) -> str | None:
    """The newest commit of `origin/<base>` that `head` holds; None when git finds none."""
    found = git(repo, "merge-base", head, f"origin/{base}")
    return found.out.strip() if found.ok else None


def _continued(repo: Path, base: str, earlier: Sequence[Reviewed], since: Reviewed) -> tuple[int, str] | str | None:
    """The index in `earlier` of the latest review the `since` hop continues, with the commit the hop's diff ran from:
    that review's head, or, when the hop's head holds a commit of `origin/<base>` that head doesn't, the head merged
    with that commit (`reviewed_merge`), a plain hop from the head written before the runner built the merge included;
    None when it continues none, or why git couldn't tell."""
    merged = _merged(repo, base, since.head)
    if merged is None:
        return f"git finds no merge base of {since.head[:12]} and origin/{base}"
    for index in reversed(range(len(earlier))):
        head = earlier[index].head
        if not git(repo, "merge-base", "--is-ancestor", head, since.head).ok:
            continue
        start = _from(repo, head, merged)
        if start is None:
            return f"git can't merge {head[:12]} with origin/{base}'s {merged[:12]}"
        if since.base in {head, start}:
            return index, start
    return None


def _chain(repo: Path, review: Path, tools: Path, base: str, axis: str) -> list[Hop] | str:
    """The last complete `axis` review in the record back to the branch review it continues, first, through every
    `--since` hop between, each continuing the latest earlier review that fits (`_continued`); or why there is no such
    chain."""
    record = review / "accepted.tsv"
    lines = record.read_text(encoding="utf-8").splitlines() if record.is_file() else []
    complete = [reviewed for line in lines if (reviewed := _complete(review, tools, line, axis))]
    if not complete:
        return f"{review} holds no complete {axis} review"
    *earlier, last = complete
    hops: list[Hop] = []
    while last.mode == "since":
        found = _continued(repo, base, earlier, last)
        if isinstance(found, str):
            return found
        if found is None:
            return f"the {axis} fix-only review at {last.head[:12]} continues no complete review at {last.base[:12]}"
        index, start = found
        hops.append(Hop(reviewed=last, start=start))
        earlier, last = earlier[:index], earlier[index]
    return [Hop(reviewed=last, start=last.base), *reversed(hops)]


def _triggers(review: Path, tools: Path) -> dict[tuple[str, int], str] | str:
    """The triggers the reviewer's triggers.tsv beside the record gives, by result file and finding index, each one of
    the base branch's findings schema; or why a line can't be read, since a line read as best it could be might move a
    MUST its reviewer meant to keep."""
    path = review / TRIGGERS_FILE
    if not path.is_file():
        return {}
    schema = json.loads((tools / "findings.schema.json").read_text(encoding="utf-8"))
    known = schema["$defs"]["finding"]["properties"].get("trigger", {}).get("enum", [])
    given: dict[tuple[str, int], str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split("\t")
        if len(fields) != TRIGGER_FIELDS or not fields[1].isdecimal() or fields[2] not in known or not fields[3]:
            return f"{TRIGGERS_FILE} line {number} isn't a result file, a finding index, a trigger and a reason"
        given[fields[0], int(fields[1])] = fields[2]
    return given


def _verdicts(review: Path, tools: Path) -> dict[tuple[str, str, int], str] | str:
    """The verdicts the reviewer's verdicts.tsv beside the record gives, by fix-only result file, result file and
    finding index, each one of the base branch's findings schema; or why a line can't be read, since a line read as
    best it could be might close a MUST its reviewer meant to keep."""
    path = review / VERDICTS_FILE
    if not path.is_file():
        return {}
    schema = json.loads((tools / "findings.schema.json").read_text(encoding="utf-8"))
    item = schema["properties"].get("verdicts", {}).get("items", {})
    known = item.get("properties", {}).get("verdict", {}).get("enum", [])
    filed: dict[tuple[str, str, int], str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split("\t")
        if len(fields) != VERDICT_FIELDS or not fields[2].isdecimal() or fields[3] not in known or not fields[4]:
            why = "isn't a fix-only result file, a result file, a finding index, a verdict and a reason"
            return f"{VERDICTS_FILE} line {number} {why}"
        filed[fields[0], fields[1], int(fields[2])] = fields[3]
    return filed


def _reviewer_files(
    review: Path, tools: Path
) -> tuple[dict[tuple[str, int], str], dict[tuple[str, str, int], str]] | str:
    """What the two files a reviewer run writes beside the record give, triggers.tsv's triggers and verdicts.tsv's
    verdicts; or why a line of either can't be read."""
    given = _triggers(review, tools)
    if isinstance(given, str):
        return given
    filed = _verdicts(review, tools)
    return filed if isinstance(filed, str) else (given, filed)


def _musts(reviewed: Reviewed, given: dict[tuple[str, int], str]) -> list[Must]:
    """The MUSTs of a blocking class in `reviewed`, each with its own trigger, else the one `given` holds for it."""
    musts: list[Must] = []
    for index, finding in enumerate(reviewed.findings):
        if finding["severity"] == "MUST" and finding["class"] not in NON_BLOCKING:
            trigger = finding.get("trigger")
            from_file = trigger is None and (reviewed.name, index) in given
            trigger = given[reviewed.name, index] if from_file else trigger
            musts.append(Must(result=reviewed.name, index=index, finding=finding, trigger=trigger, given=from_file))
    return musts


def _closes(hop: Reviewed, must: Must, filed: Mapping[tuple[str, str, int], str], touched: Collection[str]) -> bool:
    """Whether the fix-only review `hop` closes `must`: by its own verdict on it, else by the one verdicts.tsv gives it
    for that review, else, only for a review written before verdicts existed, when its diff changed the MUST's file."""
    if hop.verdicts is not None and (must.result, must.index) in hop.verdicts:
        return hop.verdicts[must.result, must.index] == CLOSED
    if (hop.name, must.result, must.index) in filed:
        return filed[hop.name, must.result, must.index] == CLOSED
    return hop.verdicts is None and must.finding["path"] in touched


def _blocking(
    repo: Path, chain: Sequence[Hop], given: dict[tuple[str, int], str], filed: Mapping[tuple[str, str, int], str]
) -> tuple[list[Must], list[Must]] | str:
    """The MUSTs of a blocking class the chain leaves open, those that block and those their trigger moves to the batch
    list: the branch review's and each later hop's own, less those a later hop closes (`_closes`), its diff counted
    from its start; or why git couldn't list a hop's diff."""
    started, *fixed = chain
    open_musts = _musts(started.reviewed, given)
    for hop in fixed:
        touched: set[str] = set()
        if hop.reviewed.verdicts is None:
            diff = git(repo, "diff", "--name-only", "--no-renames", "-z", hop.start, hop.reviewed.head)
            if not diff.ok:
                return f"git diff {hop.start[:12]} {hop.reviewed.head[:12]} failed: {diff.words()}"
            touched = set(diff.out.split("\0"))
        open_musts = [must for must in open_musts if not _closes(hop.reviewed, must, filed, touched)]
        open_musts += _musts(hop.reviewed, given)
    return [must for must in open_musts if must.blocks()], [must for must in open_musts if not must.blocks()]


def _moved(axis: str, must: Must) -> str:
    """The body's line for an open MUST its trigger sends to the batch list."""
    where = f"{must.finding['path']}:{must.finding['line']}"
    trigger = f"{must.trigger} from {TRIGGERS_FILE}" if must.given else must.trigger
    return f"review: to the batch list, the {axis} review's {must.finding['class']} MUST at {where}, trigger {trigger}"


def _axis_owed(repo: Path, review: Path, tools: Path, base: str, axis: str) -> tuple[Reviewed, list[str]] | str:
    """The complete `axis` review that covers the pull request and leaves no blocking MUST open, with a line for each
    open MUST its trigger moved to the batch list; or why the review is owed."""
    chain = _chain(repo, review, tools, base, axis)
    if isinstance(chain, str):
        return chain
    started = chain[0].reviewed
    if not git(repo, "merge-base", "--is-ancestor", started.base, f"origin/{base}").ok:
        return f"the {axis} review's base {started.base[:12]} is not on origin/{base}, so it skipped commits"
    written = _reviewer_files(review, tools)
    if isinstance(written, str):
        return written
    musts = _blocking(repo, chain, *written)
    if isinstance(musts, str):
        return musts
    blocking, moved = musts
    if blocking:
        first = blocking[0].finding
        return f"the {axis} review has a {first['class']} MUST at {first['path']}:{first['line']}"
    return chain[-1].reviewed, [_moved(axis, must) for must in moved]


def review_owed(repo: Path, review: Path | None, tools: Path, base: str, head: str, paths: Sequence[str]) -> Answer:
    """Whether the review of `paths`, the review-class paths of the change from `origin/<base>` to `head`, is still
    owed: no record folder, an axis without a complete review that covers the pull request, a blocking MUST it leaves
    open, or review-class files that changed after it; when it isn't, a line for each open MUST a trigger moved."""
    if review is None:
        more = f" and {len(paths) - 1} more" if len(paths) > 1 else ""
        return Answer(holds=True, why=f"the review class holds {paths[0]}{more}, and no review record was given")
    moved: list[str] = []
    for axis in AXES:
        answered = _axis_owed(repo, review, tools, base, axis)
        if isinstance(answered, str):
            return Answer(holds=True, why=answered)
        reviewed, lines = answered
        moved += lines
        # why: a merge of main after the last review brings main's files, which the reviewed head merged with the same
        # main commit holds too, so only what the pull request changed since then is unreviewed
        merged = _merged(repo, base, head)
        covered = None if merged is None else _from(repo, reviewed.head, merged)
        if covered is None:
            return Answer(holds=True, why=f"git can't merge the {axis} review's head {reviewed.head[:12]} with main")
        before, after = _blobs(repo, covered, paths), _blobs(repo, head, paths)
        if before is None or after is None:
            return Answer(holds=True, why=f"git can't read the review-class files at {covered[:12]}")
        if before != after:
            return Answer(
                holds=True, why=f"review-class files changed after the {axis} review at {reviewed.head[:12]}"
            )
    return Answer(holds=False, why=f"standards and spec reviewed with no blocking MUST ({review})", more=tuple(moved))


def with_section(body: str, lines: Sequence[str]) -> str:
    """`body` with its marked checks section replaced by `lines`, or the section added at its end."""
    section = "\n".join([START, "### Checks (tools/land)", "", *(f"- {line}" for line in lines), END])
    if SECTION.search(body):
        return SECTION.sub(lambda _: section, body, count=1)
    return f"{body.rstrip()}\n\n{section}\n" if body.strip() else f"{section}\n"
