"""The profile's steps as `python -m pluralis.testing.profiling` runs them, with stand-ins for its tools (PROFILE-1,
PROFILE-4, PROFILE-5).

The Nsight Systems stand-in answers as nsys 2025.3.2 does for what a step asks of it. It prints the version, and its
collection either writes the report it names or fails. Its stats export either writes the recorded CSVs of
`test_profiling.py` where nsys writes them or fails as an export that cannot read its report does. The Nsight Compute
stand-in prints the version of ncu 2025.3.1 and either writes the report its profile names and prints the raw-page
exports of `test_profiling.py` when asked, or fails its profile, refusing the counters or for another reason. The
bound and interrupt cases run a stand-in that starts a process of its own, as a profiler starts the workload, and
check that process is gone afterwards.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import msgspec
import pytest

from pluralis.cli import nsight
from pluralis.testing.profiling.__main__ import ToolFailedError, main
from pluralis.testing.profiling.summary import Facts, KernelsRecord, SequenceRecord, group_entry
from pluralis.testing.profiling.timeline import read_timeline, summarize

REPO = Path(__file__).resolve().parents[3]
DATA = Path(__file__).parent / "data"
GPU = (DATA / "nsys_cuda_gpu_trace.csv").read_text(encoding="utf-8")
API = (DATA / "nsys_cuda_api_trace.csv").read_text(encoding="utf-8")
NVTX = (DATA / "nsys_nvtx_pushpop_trace.csv").read_text(encoding="utf-8")
COMMIT = "3ea818f6c2b0d4a1e9f8b7c6d5e4f3a2b1c0d9e8"
# why: the value after --output names the report's base for `profile` and the CSVs' base for `stats`
NSYS = """#!/bin/sh
out=""
previous=""
for argument in "$@"; do
    if [ "$previous" = "--output" ]; then out="$argument"; fi
    previous="$argument"
done
case "$1" in
--version) echo "NVIDIA Nsight Systems version 2025.3.2.474-253236389321v0" ;;
profile) @PROFILE@ ;;
stats) @STATS@ ;;
esac
"""
PROFILE_WRITE = 'echo "Collecting data..."; : > "$out.nsys-rep"'
PROFILE_FAIL = 'echo "Collecting data..."; echo "ERROR: the CUDA injection failed" >&2; exit 1'
STATS_WRITE = "; ".join(
    f'cp "{DATA}/nsys_{report}.csv" "$out"_{report}.csv'
    for report in ("cuda_gpu_trace", "cuda_api_trace", "nvtx_pushpop_trace")
)
STATS_FAIL = 'echo "Generating SQLite file $out.sqlite"; echo "ERROR: the importer cannot read the report" >&2; exit 1'
# why: ncu 2025.3.1 on a box that refuses the performance counters, and on one where the profile fails otherwise
NCU = """#!/bin/sh
case "$1" in
--version) echo "Version 2025.3.1.0 (build 36398880) (public-release)" ;;
*) echo "@MESSAGE@"; exit 1 ;;
esac
"""
NCU_REFUSES = NCU.replace(
    "@MESSAGE@", "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU"
)
NCU_FAILS = NCU.replace("@MESSAGE@", "==ERROR== The application returned an error code (1).")
# why: the export renamed by NVTX range is the one asked for with --print-nvtx-rename; a profile writes after --export
NCU_EXPORTS = f"""#!/bin/sh
case "$1" in
--version) echo "Version 2025.3.1.0 (build 36398880) (public-release)" ;;
--import)
    case "$*" in
    *--print-nvtx-rename*) cat "{DATA}/ncu_raw_by_range.csv" ;;
    *) cat "{DATA}/ncu_raw.csv" ;;
    esac ;;
*)
    out=""
    previous=""
    for argument in "$@"; do
        if [ "$previous" = "--export" ]; then out="$argument"; fi
        previous="$argument"
    done
    echo "==PROF== Disconnected from process 4242"
    : > "$out" ;;
esac
"""
# why: the tool prints, starts a process that holds none of its pipes, as ncu starts the workload, and records its pid;
# it then waits as itself (exec), so killing the tool alone frees its pipes and leaves the process it started running.
# It runs as `sh -c`, since macOS checks a new executable file at its first run, which can take longer than the bound
STARTS = """
echo "==PROF== Connected to process $$"
sleep 60 >/dev/null 2>&1 &
echo $! > @PIDFILE@
"""
HANGS = STARTS + "exec sleep 60\n"
# why: the step is interrupted as an operator's Ctrl-C interrupts it, after the step has started waiting on the tool
INTERRUPTS = STARTS + "sleep 0.5\nkill -INT $PPID\nexec sleep 60\n"
INTERRUPTED_STEP = """
import os, sys
from pathlib import Path
from pluralis.cli import nsight
nsight.run(["/bin/sh", "-c", sys.argv[1]], log=Path(sys.argv[2]), env=os.environ, bound_s=60.0)
"""


def stand_in(folder: Path, name: str, text: str) -> Path:
    """An executable script at `folder / name`."""
    path = folder / name
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    return path


def nsys(folder: Path, name: str, profile: str, stats: str) -> Path:
    """An Nsight Systems stand-in whose collection and stats export run the given shell commands."""
    return stand_in(folder, name, NSYS.replace("@PROFILE@", profile).replace("@STATS@", stats))


def gone(pid: int) -> bool:
    """Whether the process has exited, a zombie awaiting its reaper included; a kill gets up to 5 s to land."""
    deadline = time.monotonic() + 5.0
    while True:
        state = subprocess.run(("ps", "-o", "stat=", "-p", str(pid)), capture_output=True, text=True, check=False)
        if not state.stdout.strip() or state.stdout.strip().startswith("Z"):
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)


@pytest.mark.model
@pytest.mark.assertion("PROFILE-4")
def test_a_failed_export_fails_the_step_with_its_output_kept_in_the_log(tmp_path, monkeypatch):
    """A sequence step whose `nsys stats` export fails raises an error that names the step's log, and the log keeps
    the collection's output, then the export's command, what it printed on stdout and on stderr, and its exit status.
    An export whose output is dropped leaves the reader of the copied log the exit status alone."""
    tool = nsys(tmp_path, "nsys", PROFILE_WRITE, STATS_FAIL)
    out = tmp_path / "out"
    monkeypatch.chdir(REPO)
    with pytest.raises(nsight.ExportFailedError, match=r"export exited 1; its output is in .*profile-sequence\.log"):
        main(["sequence", "--out", str(out), "--run-id", "first", "--nsys", str(tool)])
    log = (out / "profile-sequence.log").read_text(encoding="utf-8")
    collection, export = log.split("\n$ ", 1)
    command, *printed = export.splitlines()
    assert collection == "Collecting data...\n"
    assert " stats --report cuda_gpu_trace,cuda_api_trace,nvtx_pushpop_trace " in command
    assert printed[0].startswith("Generating SQLite file ")
    assert printed[1:] == ["ERROR: the importer cannot read the report", "", "(exit 1)"]


@pytest.mark.model
@pytest.mark.assertion("PROFILE-4")
def test_a_tool_past_its_bound_is_killed_with_every_process_it_started(tmp_path):
    """A tool that outlives its bound fails with ToolTimeoutError, the process it started (a profiler's workload) is
    killed with it, and what the tool printed before the kill stays in its log. Killing the tool alone leaves its
    workload holding the GPU into the next step, and a timeout that drops the output leaves no trace of the hang."""
    tool = HANGS.replace("@PIDFILE@", str(tmp_path / "pid"))
    log = tmp_path / "tool.log"
    with pytest.raises(nsight.ToolTimeoutError, match=r"ran past its bound of 0\.5 s and was killed"):
        nsight.run(["/bin/sh", "-c", tool], log=log, env=os.environ, bound_s=0.5)
    assert "==PROF== Connected to process " in log.read_text(encoding="utf-8")
    assert gone(int((tmp_path / "pid").read_text(encoding="utf-8")))


@pytest.mark.model
@pytest.mark.assertion("PROFILE-4")
def test_an_interrupted_step_kills_its_tool_with_every_process_it_started(tmp_path):
    """A step interrupted while its tool runs kills the tool and the process it started on its way out. The tool runs
    in a session of its own, so an operator's Ctrl-C reaches the step alone, and without the kill both run on."""
    tool = INTERRUPTS.replace("@PIDFILE@", str(tmp_path / "pid"))
    step = subprocess.run(
        (sys.executable, "-c", INTERRUPTED_STEP, tool, str(tmp_path / "tool.log")),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert "KeyboardInterrupt" in step.stderr
    assert gone(int((tmp_path / "pid").read_text(encoding="utf-8")))


@pytest.mark.model
@pytest.mark.assertion("PROFILE-5")
@pytest.mark.parametrize(
    ("step", "flag", "first", "second", "first_outcome"),
    [
        pytest.param(
            "sequence",
            "--nsys",
            NSYS.replace("@PROFILE@", PROFILE_WRITE).replace("@STATS@", STATS_WRITE),
            NSYS.replace("@PROFILE@", PROFILE_FAIL).replace("@STATS@", STATS_WRITE),
            "profiled",
            id="a-profiled-sequence",
        ),
        pytest.param(
            "kernels",
            "--ncu",
            NCU_REFUSES,
            NCU_FAILS,
            "not run: performance counters not permitted",
            id="refused-kernels",
        ),
    ],
)
def test_a_failed_attempt_leaves_no_record_for_the_summary_to_report(
    tmp_path, monkeypatch, step, flag, first, second, first_outcome
):
    """After a run whose step wrote its record, a second run whose tool fails leaves no record of that step, so the
    second run's summary reports the step missing rather than the first run's outcome and measurements as its own. A
    step that kept the old record until it succeeded would leave it for the summary, which would refuse it and fail."""
    out = tmp_path / "out"
    monkeypatch.chdir(REPO)
    main([step, "--out", str(out), "--run-id", "first", flag, str(stand_in(tmp_path, "first", first))])
    record = json.loads((out / f"profile-{step}.json").read_text(encoding="utf-8"))
    with pytest.raises(ToolFailedError, match="exited 1 or wrote no report"):
        main([step, "--out", str(out), "--run-id", "second", flag, str(stand_in(tmp_path, "second", second))])
    status = main(["summary", "--out", str(out), "--run-id", "second"])
    summary = json.loads((out / "profile.json").read_text(encoding="utf-8"))[step]
    assert (record["outcome"], record["run"]) == (first_outcome, "first")
    assert (status, summary["outcome"]) == (0, f"missing: the {step} step wrote no record")


@pytest.mark.unit
@pytest.mark.assertion("PROFILE-5")
@pytest.mark.parametrize(
    ("run", "commit", "facts", "expected", "named"),
    [
        pytest.param("second", COMMIT, COMMIT, (0, "profiled", 2), (), id="this-run-of-the-facts-commit"),
        pytest.param("first", COMMIT, COMMIT, (1, "refused", 0), ("first", "second"), id="another-run"),
        pytest.param("second", "0b1d2c4", COMMIT, (1, "refused", 0), ("0b1d2c4", COMMIT), id="another-commit"),
        pytest.param("second", COMMIT, None, (1, "refused", 0), (COMMIT, "none"), id="no-commit-in-the-facts"),
    ],
)
def test_the_summary_takes_a_record_only_from_its_own_run_and_commit(tmp_path, run, commit, facts, expected, named):
    """The summary of run `second` takes a sequence record that run wrote of the commit the lane's facts name. It
    refuses one another run wrote or one of another commit, keeps why in the outcome, naming both runs or commits, with
    no groups, and exits 1. A summary that took either would show stale measurements under this run's commit, and one
    that refused this run's record would hide a profile that worked."""
    groups = tuple(group_entry(group) for group in summarize(read_timeline(GPU, API, NVTX).ranges))
    record = SequenceRecord(outcome="profiled", tool="2025.3.2.474", run=run, commit=commit, groups=groups)
    out = tmp_path / "out"
    out.mkdir()
    (out / "profile-sequence.json").write_bytes(msgspec.json.encode(record))
    (out / "gpu-facts.json").write_bytes(msgspec.json.encode(Facts(commit=facts)))
    status = main(["summary", "--out", str(out), "--run-id", "second"])
    sequence = json.loads((out / "profile.json").read_text(encoding="utf-8"))["sequence"]
    assert (status, sequence["outcome"].split(":")[0], len(sequence["groups"])) == expected
    assert all(name in sequence["outcome"] for name in named)


@pytest.mark.unit
@pytest.mark.assertion("PROFILE-5")
def test_a_summary_that_cannot_read_a_record_leaves_no_earlier_profile(tmp_path):
    """A summary that fails on a record it cannot read (one written before records named their run) leaves neither
    profile.json nor profile.md from an earlier summary, so no reader takes the old profile for this run's."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "profile-kernels.json").write_text('{"outcome": "profiled", "tool": "2025.3.1.0"}\n', encoding="utf-8")
    (out / "profile.json").write_text('{"run": "first"}\n', encoding="utf-8")
    (out / "profile.md").write_text("# GPU profile\n", encoding="utf-8")
    with pytest.raises(msgspec.ValidationError, match="missing required field `run`"):
        main(["summary", "--out", str(out), "--run-id", "second"])
    assert sorted(path.name for path in out.iterdir()) == ["profile-kernels.json"]


@pytest.mark.model
@pytest.mark.assertion("PROFILE-1")
def test_the_kernels_step_records_each_case_from_its_plain_and_renamed_exports(tmp_path, monkeypatch):
    """A kernels step whose ncu profiles and then exports the raw page plain and renamed by NVTX range records each
    case's own kernel, its bound and the device's peaks, under this run. A step that asked for the same export twice
    would name every launch by its kernel and refuse them all."""
    out = tmp_path / "out"
    ncu = stand_in(tmp_path, "ncu", NCU_EXPORTS)
    monkeypatch.chdir(REPO)
    status = main(["kernels", "--out", str(out), "--run-id", "first", "--ncu", str(ncu)])
    record = msgspec.json.decode((out / "profile-kernels.json").read_bytes(), type=KernelsRecord)
    assert status == 0
    assert (record.outcome, record.run, record.peaks.dram_gbps if record.peaks else None) == (
        "profiled",
        "first",
        1790.0,
    )
    assert [(row.case, row.kernel, row.bound) for row in record.rows] == [
        ("sparse_attn-rows-128", "sparse_attn_sm120_kernel__kernel", "compute"),
        ("act_quant-rows-1", "act_quant_kernel__kernel", "memory"),
    ]
