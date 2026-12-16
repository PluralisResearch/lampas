"""The lane runner plans the gpu lane's profile steps only under `--profile`, after the lane's tests, and reports a
step the box refuses as that refusal by name, never as a pass (`tools/runner/steps.py`, `pluralis.testing.profiling`).

The runner's plan is read and run in a child process that puts `tools/runner` on the path, since it is a folder of
scripts, not a package, as `test_ci_jobs.py` reads it. The kernels step runs the real profile command as the runner
runs it, with Nsight Compute replaced by a stand-in that answers as ncu 2025.3.1 does on a container without the
performance counters. It prints its version when asked, and otherwise its refusal, and exits 1 with the workload never
profiled. The steps share one run id, as the steps of one lane run do, and the lane's facts name the commit at HEAD, as
the facts step writes them.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# why: the runner's plan and one step of it, run as the runner runs steps; the step's command gets `--ncu` when the
# test names a stand-in
RUN_STEP = """
import dataclasses, json, sys
from pathlib import Path
sys.path.insert(0, str(Path("tools/runner").resolve()))
import steps
from pluralis.testing.lanes import load_lanes
root, out, name, run, ncu = Path.cwd(), Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
context = steps.Context(root=root, out_dir=out, seed=1, coverage=False, profile=True, run_id=run)
step = next(step for step in steps.plan(load_lanes(root)["gpu"], context) if step.name == name)
if ncu:
    step = dataclasses.replace(step, command=(*step.command, "--ncu", ncu))
result = steps.run(step, root)
print(json.dumps({"status": result.status, "message": result.message, "exit_code": result.exit_code}))
"""
PLAN = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("tools/runner").resolve()))
import steps
from pluralis.testing.lanes import load_lanes
root = Path.cwd()
for profile in (False, True):
    context = steps.Context(root=root, out_dir=root / "out", seed=1, coverage=False, profile=profile)
    print(json.dumps([[step.name, step.group] for step in steps.plan(load_lanes(root)["gpu"], context)]))
"""
REFUSING_NCU = """#!/bin/sh
case "$1" in
--version)
    echo "NVIDIA (R) Nsight Compute Command Line Profiler"
    echo "Copyright (c) 2018-2025 NVIDIA Corporation"
    echo "Version 2025.3.1.0 (build 36398880) (public-release)"
    exit 0 ;;
esac
echo "==PROF== Connected to process 4242 (/usr/bin/python3.12)"
echo "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on \
the target device 0. For instructions on enabling permissions and to get more information see \
https://developer.nvidia.com/ERR_NVGPUCTRPERM"
echo "==PROF== Disconnected from process 4242"
exit 1
"""


def head() -> str | None:
    """The commit at HEAD, which the lane's facts step records, or None outside a git checkout."""
    done = subprocess.run(("git", "rev-parse", "HEAD"), cwd=REPO, capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else None


def run_step(out: Path, name: str, ncu: Path | None) -> dict[str, object]:
    """One planned profile step of the run `runner-14`, run by the runner's own `steps.run`, and its status, message
    and exit code."""
    completed = subprocess.run(
        [sys.executable, "-c", RUN_STEP, str(out), name, "runner-14", str(ncu or "")],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout.splitlines()[-1])


@pytest.mark.assertion("RUNNER-14")
@pytest.mark.parametrize(
    ("stand_in", "reason", "exit_code"),
    [
        pytest.param(True, "not run: performance counters not permitted", 10, id="counters-refused"),
        pytest.param(False, "not run: Nsight Compute 2025.3.1 is not installed", 11, id="ncu-missing"),
    ],
)
def test_a_profile_step_the_box_refuses_is_named_and_never_passes(tmp_path, stand_in, reason, exit_code):
    """A kernels step whose Nsight Compute the box refuses the performance counters, or lacks, is an infrastructure
    error carrying that reason, never a pass and never a silent skip; its record and the summary's Markdown name the
    same reason, so the reader of `profile.md` sees why the kernel table is missing."""
    ncu = tmp_path / "ncu"
    if stand_in:
        ncu.write_text(REFUSING_NCU, encoding="utf-8")
        ncu.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    (out / "gpu-facts.json").write_text(json.dumps({"commit": head()}), encoding="utf-8")
    kernels = run_step(out, "kernels", ncu)
    summary = run_step(out, "summary", None)
    record = json.loads((out / "profile-kernels.json").read_text(encoding="utf-8"))
    assert kernels == {"status": "infrastructure_error", "message": reason, "exit_code": exit_code}
    assert (record["outcome"], record["rows"]) == (reason, [])
    assert summary["status"] == "pass"
    assert f": {reason}." in (out / "profile.md").read_text(encoding="utf-8")


@pytest.mark.assertion("RUNNER-15")
def test_the_gpu_lane_plans_its_profile_only_under_the_profile_flag_after_its_tests():
    """An ordinary gpu lane run plans its facts and tests alone, so it stays as fast as before and needs no Nsight
    tool; under --profile the kernels, sequence and summary steps follow the tests, in that order, so the summary
    reads both tools' records."""
    completed = subprocess.run([sys.executable, "-c", PLAN], cwd=REPO, capture_output=True, text=True, check=True)
    ordinary, profiled = (json.loads(line) for line in completed.stdout.splitlines())
    assert [name for name, group in ordinary if group == "profile"] == []
    assert profiled == [*ordinary, ["kernels", "profile"], ["sequence", "profile"], ["summary", "profile"]]
