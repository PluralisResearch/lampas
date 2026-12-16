"""`python -m pluralis.testing.profiling <step> --out DIR --run-id ID` runs one of the gpu lane's profile steps from
the repository root, as `tools/check gpu --profile` does after the lane's tests, and writes into DIR, the lane's
`out/`.

- `kernels` runs Nsight Compute over the kernel workload and writes its report `profile-kernels.ncu-rep`, the tool's
  output in `profile-kernels.log` and the step's record, `profile-kernels.json`.
- `sequence` runs Nsight Systems over the sequence workload and writes its report `profile-sequence.nsys-rep`, the
  tool's output in `profile-sequence.log` and the step's record, `profile-sequence.json`.
- `summary` merges both records and the lane's facts (`gpu-facts.json`) into `profile.json` and `profile.md`.
- `tools` prints each tool's version at the path the steps run it from and exits 1 when one is missing, which
  `tools/gpu-setup --profile` checks after it installs them.

The CSV exports a record is read from go to a temporary folder, since the sequence's come to about 50 MB, and each
report gives them again (`ncu --import`, `nsys stats`). A step exits 0 when it did its work, with its `NotRun` status
(10 to 12) when the box gave it no tool or no performance counters and its record names that outcome, and 1 on any
other failure. Its log keeps what the tool printed, a failed export's output after it, and what a tool killed at its
bound printed until then. Every tool runs with the gpu lane's environment from the lane table under whatever the
caller set, as the lane's tests do, since the workloads call cuBLAS under deterministic algorithms.

Each step first removes what an earlier attempt left (its record, log and report, or the summary's two files), so a
failed attempt leaves nothing that could pass for its own. A tool step's record names the run, the id the lane runner
gives all three steps, and the commit at HEAD. The summary refuses a record of another run or of a commit other than
the one the lane's facts name, and exits 1 when it does.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import nsight
from pluralis.cli.nsight import EXIT_STATUS, NotRun
from pluralis.testing.lanes import find_root, load_lanes
from pluralis.testing.profiling import kernels, timeline
from pluralis.testing.profiling.summary import (
    PROFILED,
    Facts,
    KernelsRecord,
    SequenceRecord,
    group_entry,
    kernel_entry,
    markdown,
    merge,
    peaks_entry,
    profile_json,
    refused,
)

WORKLOAD: Final = "pluralis.testing.profiling.workload"
LANE: Final = "gpu"
KERNELS: Final = "profile-kernels"
SEQUENCE: Final = "profile-sequence"
SUMMARY: Final = "profile"
FACTS: Final = "gpu-facts.json"
KERNEL_SETTINGS: Final = (
    "One launch per case, after one warm-up launch, replayed until every metric is collected, with every cache "
    "flushed before each pass and the clocks locked at base, so a percentage is of the peak at those clocks and a "
    "time is longer than the served one; the served time is the sequence's or KERNEL-1's."
)
SEQUENCE_WORKLOAD: Final = (
    "The tiny V4 with V4 Flash's weight formats as one stage of every layer on the CUDA backend, without graphs. One "
    "prefill frame runs first, then one frame per decode position, each range ending once its logits reach the host. "
    "The tiny Qwen3.5 follows as one stage of every layer, its prompt in 64-position chunks (qwen-prefill), then "
    "decode rows of K + 1 positions (qwen-verify). Then each kernel case is called back to back in its own range, "
    "KERNEL-1's and QKERNEL-1's (qwen-), and then the frame path's hops run at V4 Flash's position. hop-before-N "
    "and hop-after-N take a frame of N positions from the GPU through a memory link to the GPU, by the copies "
    "before step 4.7 and "
    "after it, and hop-quic-N takes it by step 4.7's copies through a link of the Iroh adapter on the loopback, where "
    "noq copies the frame into its own send buffer. Inside each hop, send-<path>-N is its send, from the bridge's "
    "send to its ticket's end, and send-quic-rowless is the send of a frame without rows over the same QUIC link, a "
    "small-payload send baseline whose few hundred bytes noq copies too. Each row is the median over a group's "
    "ranges."
)


class ToolFailedError(RuntimeError):
    """A tool that exited with an error or wrote no report, for a reason other than the box's refusal."""

    def __init__(self, tool: str, status: int, log: Path) -> None:
        super().__init__(f"{tool} exited {status} or wrote no report; its output is in {log}")


def head(root: Path) -> str | None:
    """The commit at HEAD, as the lane's facts step reads it, or None without git or a commit."""
    git = shutil.which("git")
    if git is None:
        return None
    done = subprocess.run((git, "rev-parse", "HEAD"), cwd=root, capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else None


def discard(*paths: Path) -> None:
    """Remove what an earlier attempt left at `paths`."""
    for path in paths:
        path.unlink(missing_ok=True)


def lane_env(root: Path) -> dict[str, str]:
    """The process environment with the gpu lane's variables from the lane table at `root` under it."""
    return {**load_lanes(root)[LANE].env, **os.environ}


def workload(name: str) -> list[str]:
    """The command that runs one workload in this interpreter."""
    return [sys.executable, "-m", WORKLOAD, name]


def write_record(path: Path, record: msgspec.Struct) -> None:
    """A step's record as JSON on one line, which only the summary step reads."""
    path.write_bytes(msgspec.json.encode(record) + b"\n")


def read_record[R: msgspec.Struct](path: Path, kind: type[R]) -> R | None:
    """The record a step wrote at `path`, or None when it wrote none; a record of another shape fails the step."""
    if not path.is_file():
        return None
    return msgspec.json.decode(path.read_bytes(), type=kind)


def not_run(
    record: Path,
    reason: NotRun,
    tool: str | None,
    kind: type[KernelsRecord | SequenceRecord],
    *,
    run: str,
    commit: str | None,
) -> int:
    """Record why the step took no profile, say it, and give the outcome's exit status."""
    write_record(record, kind(outcome=reason.value, tool=tool, run=run, commit=commit))
    print(reason.value)
    return EXIT_STATUS[reason]


def profile_kernels(out: Path, ncu: Path, env: Mapping[str, str], *, run: str, commit: str | None) -> int:
    """The kernels step."""
    record, log, report = out / f"{KERNELS}.json", out / f"{KERNELS}.log", out / f"{KERNELS}.ncu-rep"
    discard(record, log, report)
    tool = nsight.version(ncu)
    if tool is None:
        return not_run(record, NotRun.NO_NCU, None, KernelsRecord, run=run, commit=commit)
    command = nsight.ncu_profile(ncu, report, workload("kernels"))
    status, output = nsight.run(command, log=log, env=env, bound_s=nsight.NCU_BOUND_S)
    print(output, end="", flush=True)
    if nsight.counters_refused(output):
        return not_run(record, NotRun.COUNTERS, tool, KernelsRecord, run=run, commit=commit)
    if status != 0 or not report.is_file():
        raise ToolFailedError("ncu", status, log)
    plain = nsight.export(nsight.ncu_raw_csv(ncu, report, renamed=False), env=env, log=log)
    renamed = nsight.export(nsight.ncu_raw_csv(ncu, report, renamed=True), env=env, log=log)
    rows = kernels.kernel_rows(plain, renamed)
    peaks = kernels.peaks(kernels.read_raw(plain)[0])
    profiled = KernelsRecord(
        outcome=PROFILED,
        tool=tool,
        run=run,
        commit=commit,
        settings=KERNEL_SETTINGS,
        peaks=peaks_entry(peaks),
        rows=tuple(kernel_entry(row) for row in rows),
    )
    write_record(record, profiled)
    return 0


def profile_sequence(out: Path, nsys: Path, env: Mapping[str, str], *, run: str, commit: str | None) -> int:
    """The sequence step."""
    base = out / SEQUENCE
    record, log, report = out / f"{SEQUENCE}.json", out / f"{SEQUENCE}.log", base.with_name(f"{SEQUENCE}.nsys-rep")
    discard(record, log, report)
    tool = nsight.version(nsys)
    if tool is None:
        return not_run(record, NotRun.NO_NSYS, None, SequenceRecord, run=run, commit=commit)
    status, output = nsight.run(
        nsight.nsys_profile(nsys, base, workload("sequence")), log=log, env=env, bound_s=nsight.NSYS_BOUND_S
    )
    print(output, end="", flush=True)
    if status != 0 or not report.is_file():
        raise ToolFailedError("nsys", status, log)
    with tempfile.TemporaryDirectory() as scratch:
        csv_base = Path(scratch) / SEQUENCE
        nsight.export(nsight.nsys_stats(nsys, report, csv_base, Path(scratch) / "sequence.sqlite"), env=env, log=log)
        texts = {name: nsight.nsys_csv(csv_base, name).read_text(encoding="utf-8") for name in nsight.NSYS_REPORTS}
    read = timeline.read_timeline(texts["cuda_gpu_trace"], texts["cuda_api_trace"], texts["nvtx_pushpop_trace"])
    sequence = SequenceRecord(
        outcome=PROFILED,
        tool=tool,
        run=run,
        commit=commit,
        workload=SEQUENCE_WORKLOAD,
        groups=tuple(group_entry(group) for group in timeline.summarize(read.ranges)),
        calls_outside=read.calls_outside,
        activities_outside=read.activities_outside,
    )
    write_record(record, sequence)
    return 0


def summarize(out: Path, run: str) -> int:
    """The summary step writes the merged record and its Markdown, and prints the Markdown into the lane's log. It
    exits 1 when it refused a step's record."""
    merged, page = out / f"{SUMMARY}.json", out / f"{SUMMARY}.md"
    discard(merged, page)
    kernels_record = read_record(out / f"{KERNELS}.json", KernelsRecord)
    sequence_record = read_record(out / f"{SEQUENCE}.json", SequenceRecord)
    profile = merge(kernels_record, sequence_record, read_record(out / FACTS, Facts) or Facts(), run)
    merged.write_text(profile_json(profile), encoding="utf-8")
    text = markdown(profile)
    page.write_text(text, encoding="utf-8")
    print(text, end="", flush=True)
    return 1 if refused(profile) else 0


def tools(ncu: Path, nsys: Path) -> int:
    """Each tool's version, and 1 when one is missing."""
    versions = {path: nsight.version(path) for path in (ncu, nsys)}
    for path, found in versions.items():
        print(f"{path}: {found or 'not installed'}")
    return 0 if all(versions.values()) else 1


def main(argv: Sequence[str]) -> int:
    """Run one step."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.profiling", description="The profile's steps.")
    parser.add_argument("step", choices=("kernels", "sequence", "summary", "tools"))
    parser.add_argument("--out", type=Path, default=Path("out"), help="the lane's results folder")
    parser.add_argument("--ncu", type=Path, default=nsight.NCU, help="Nsight Compute's ncu")
    parser.add_argument("--nsys", type=Path, default=nsight.NSYS, help="Nsight Systems' nsys")
    parser.add_argument("--run-id", help="the lane run's id, which every step but tools needs")
    args = parser.parse_args(argv)
    if args.step == "tools":
        return tools(args.ncu, args.nsys)
    if args.run_id is None:
        parser.error(f"the {args.step} step needs --run-id")
    out: Path = args.out
    run: str = args.run_id
    out.mkdir(parents=True, exist_ok=True)
    if args.step == "summary":
        return summarize(out, run)
    root = find_root(Path.cwd())
    if args.step == "kernels":
        return profile_kernels(out, args.ncu, lane_env(root), run=run, commit=head(root))
    return profile_sequence(out, args.nsys, lane_env(root), run=run, commit=head(root))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
