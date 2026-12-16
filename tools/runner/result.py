"""The lane result, one versioned JSON record per lane at `out/<lane>.json`, described by `result.schema.json`.

A lane is pass, fail, inconclusive, infrastructure_error or unsupported, and the runner's exit code follows it. A
failed step means the code was judged and found wrong, so it outranks a step whose infrastructure broke; a lane passes
only when every step it ran passed. A missing result file is never a pass.
"""

import json
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 1
EXIT_CODES = {"pass": 0, "fail": 1, "inconclusive": 2, "infrastructure_error": 3, "unsupported": 4}


@dataclass(slots=True, kw_only=True)
class StepResult:
    """What one step ran and how it ended. A report-only step records its outcome and never fails the lane."""

    name: str
    group: str
    command: list[str] | None
    status: str
    exit_code: int | None = None
    duration_s: float = 0.0
    report_only: bool = False
    message: str = ""


@dataclass(slots=True, kw_only=True)
class LaneResult:
    """The whole record for one lane run; `finish` fixes the status and the exit code from the steps. `part` is the
    share of the lane's tests the run ran, `K/N` under `--shard`, or None for the whole lane."""

    lane: str
    started_at: str
    seed: int | None
    selected_steps: list[str] | None
    budget_s: float | None
    part: str | None = None
    status: str = "pass"
    exit_code: int = 0
    reason: str = ""
    finished_at: str = ""
    duration_s: float = 0.0
    over_budget: bool = False
    steps: list[StepResult] = field(default_factory=list[StepResult])
    tests: dict[str, int] | None = None
    failures: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    budget_overruns: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    budget_retimed: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    missing_oracles: list[str] = field(default_factory=list[str])

    def finish(self, *, duration_s: float, unsupported: str = "") -> None:
        """Fix the status from the steps (fail outranks infrastructure_error outranks pass), or mark unsupported."""
        judged = [step.status for step in self.steps if not step.report_only]
        if unsupported:
            self.status, self.reason = "unsupported", unsupported
        elif "fail" in judged:
            self.status = "fail"
        elif "infrastructure_error" in judged:
            self.status = "infrastructure_error"
        elif not judged:
            self.status, self.reason = "fail", "no step ran; a lane that ran nothing proves nothing"
        self.exit_code = EXIT_CODES[self.status]
        self.finished_at = now()
        self.duration_s = round(duration_s, 3)
        self.over_budget = self.budget_s is not None and duration_s > self.budget_s


def now() -> str:
    """The current UTC time in ISO 8601 with a Z suffix."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def write(result: LaneResult, root: Path, out_dir: Path) -> Path:
    """Write the record to `<out_dir>/<lane>.json` and return the path."""
    record = {"schema_version": SCHEMA_VERSION, **asdict(result)}
    record["host"] = {"platform": platform.platform(), "python": platform.python_version()}
    record["git"] = _git_state(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result.lane}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def _git_state(root: Path) -> dict[str, object]:
    if shutil.which("git") is None:
        return {"head": None, "dirty": None}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False)
    return {
        "head": head.stdout.strip() if head.returncode == 0 else None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def print_summary(result: LaneResult, path: Path) -> None:
    """Print the outcome, each step, each failure with its replay command, and where the record is."""
    print(f"\ntools/check {result.lane}: {result.status} (exit {result.exit_code}) in {result.duration_s} s")
    if result.reason:
        print(f"  reason: {result.reason}")
    for step in result.steps:
        tag = " (report only)" if step.report_only else ""
        print(f"  {step.status:<21} {step.name}{tag} {step.message}".rstrip())
    for failure in result.failures:
        print(f"  failed: {failure['nodeid']}\n    replay: {failure['replay']}")
    for overrun in result.budget_overruns:
        took, allowed, again = overrun["duration_s"], overrun["budget_s"], overrun.get("retimed_s")
        paused = f" with {overrun['gc_pause_s']} s of garbage collection" if overrun["gc_pause_s"] else ""
        alone = "" if again is None else f", then {again} s alone"
        nodeid, size = overrun["nodeid"], overrun["size"]
        print(f"  over budget: {nodeid} took {took} s{paused}{alone}; a {size} test allows {allowed} s")
    for retimed in result.budget_retimed:
        took, again = retimed["duration_s"], retimed["retimed_s"]
        print(f"  within budget timed again alone: {retimed['nodeid']} took {took} s in the lane, then {again} s")
    for assertion_id in result.missing_oracles:
        print(f"  no passing oracle in this lane: {assertion_id}")
    if result.over_budget:
        print(f"  note: the lane took longer than its {result.budget_s} s target")
    print(f"  result: {path}", file=sys.stdout)
