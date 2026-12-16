"""The kernel width gate: whether every kernel family of a real stage stays flat in rows, run on the benchmark commit
before a benchmark session (the standing decision "kernels stay flat in rows" and the first launch's benchmark
protocol, its "Kernel width gate"). A decode step is bound by memory bandwidth, so a kernel's time follows the bytes it
reads, and a family whose time grows with a frame's rows while its bytes don't (a per-row loop, a launch per row,
attention reading the cache once per row) is fixed or swapped before the session.

`measure` runs on the box that holds the stage's checkpoint, from the repository root, one stage a call:

    python -m pluralis.testing.profiling.width_gate measure --model ID [--folder DIR] --stages N --stage INDEX
        --draft-length K --tokens FILE --out DIR [--hidden-in FILE] [--hidden-out FILE]

It runs `pluralis.testing.profiling.widths` three times over the protocol's grid and sample (`width_records`), each
in its own process with the gpu lane's environment under the caller's: the timing run (`stage-<INDEX>-timing.json`,
the times the gate reads), the counting run (`stage-<INDEX>-experts.json`, the routed experts each frame's rows pick,
eagerly, so its times are not read) and the profiled run under Nsight Systems, whose kernels go to
`stage-<INDEX>-kernels.json` and whose reports stay in DIR. A width W is W positions of one session in one frame, the
frame at context C repeated from position C, and every profiled frame is one NVTX range `c<C>-w<W>:<frame>` that holds
each kernel the frame's API calls launched, graph nodes included (`timeline.read_timeline`). The kernels record names
the stage and commit the profiled run's own record (`stage-<INDEX>-profiled.json`) holds. An earlier attempt's files
for the stage, and DIR's verdict, go first into `stage-<INDEX>-attempt-<n>/` in DIR, so a rerun into DIR keeps them
and `judge DIR` reads the new attempt alone. It exits 0 when all three wrote their records; EXIT_REFUSED when a report
holds a range that names no frame; EXIT_FAILED when a run fails or a tool outlives its bound, named with its log; and
12 when Nsight Systems is not installed (`nsight.NotRun`).

`judge` holds every family and kernel of the stages measured to its bar, and exits 0, EXIT_OVER or EXIT_REFUSED
(`width_verdict`):

    python -m pluralis.testing.profiling.width_gate judge DIR [DIR ...]
"""

import argparse
import os
import re
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final

import msgspec

from pluralis.cli import nsight
from pluralis.cli.durable import flushed, made, replaced
from pluralis.cli.nsight import EXIT_STATUS, NotRun
from pluralis.testing.lanes import find_root, load_lanes
from pluralis.testing.profiling import timeline
from pluralis.testing.profiling.width_records import (
    CONTEXTS,
    EXPERTS,
    KERNELS,
    PROFILED,
    PROFILED_FRAMES,
    TIMED_FRAMES,
    TIMING,
    WIDTHS,
    FrameKernels,
    Kernels,
    Timing,
    stage_file,
)
from pluralis.testing.profiling.width_verdict import (
    EXIT_FAILED,
    EXIT_PASSED,
    EXIT_REFUSED,
    GATE,
    RecordRefusedError,
    judge,
)

MEASURING: Final = "pluralis.testing.profiling.widths"
GPU_LANE: Final = "gpu"
# units: seconds a run of `widths` may take: a V4 stage's load took 1 to 3 minutes on an RTX PRO 6000, and its 14
# cells at 4,096 cached positions take minutes more, the counting run's eager prefill several times the timing run's
STEP_BOUND_S: Final = 7_200.0
RANGE: Final = re.compile(r"^c(?P<context>\d+)-w(?P<width>\d+):(?P<frame>\d+)$")


def frame_kernels(ranges: Sequence[timeline.RangeTotals]) -> list[FrameKernels]:
    """Each profiled frame's kernels from its NVTX range; a range of any other name is refused, since its kernels would
    leave the frame that holds it."""
    found: list[FrameKernels] = []
    for held in ranges:
        named = RANGE.match(held.name)
        if named is None:
            reason = f"the profile holds a range {held.name!r} that names no frame; profile the stage again"
            raise RecordRefusedError(reason)
        found.append(
            FrameKernels(
                context=int(named["context"]),
                width=int(named["width"]),
                frame=int(named["frame"]),
                kernel_ns=dict(held.kernel_ns),
                kernel_count=dict(held.kernel_count),
            )
        )
    return found


def nsys_cells(nsys: Path, report_base: Path, workload: Sequence[str]) -> list[str]:
    """The Nsight Systems command over `workload` that writes one report for each cell, `<report_base>.<n>.nsys-rep`:
    CUDA and NVTX between each of the workload's `cudaProfilerStart` and `cudaProfilerStop`, every kernel a graph
    launches traced as its own node, no CPU sampling and no context-switch trace."""
    return [
        str(nsys),
        "profile",
        "--trace",
        "cuda,nvtx",
        "--cuda-graph-trace",
        "node",
        "--sample",
        "none",
        "--cpuctxsw",
        "none",
        "--capture-range",
        "cudaProfilerApi",
        "--capture-range-end",
        "repeat",
        "--output",
        str(report_base),
        "--force-overwrite",
        "true",
        *workload,
    ]


def _profiled(
    nsys: Path, reports: Sequence[Path], env: Mapping[str, str], log: Path
) -> tuple[list[FrameKernels], int]:
    """Every frame of every cell's report and the activities outside every frame, through `nsys stats`' exports."""
    frames: list[FrameKernels] = []
    outside = 0
    with tempfile.TemporaryDirectory() as scratch:
        for number, report in enumerate(reports):
            csv_base = Path(scratch) / f"cell-{number}"
            nsight.export(nsight.nsys_stats(nsys, report, csv_base, csv_base.with_suffix(".sqlite")), env=env, log=log)
            texts = {name: nsight.nsys_csv(csv_base, name).read_text(encoding="utf-8") for name in nsight.NSYS_REPORTS}
            read = timeline.read_timeline(
                texts["cuda_gpu_trace"], texts["cuda_api_trace"], texts["nvtx_pushpop_trace"]
            )
            frames += frame_kernels(read.ranges)
            outside += read.activities_outside
    return frames, outside


def _stage_arguments(arguments: argparse.Namespace) -> list[str]:
    """The arguments every run of `widths` for the stage takes, the protocol's grid included."""
    given = [
        *("--model", arguments.model, "--stages", str(arguments.stages), "--stage", str(arguments.stage)),
        *("--draft-length", str(arguments.draft_length), "--tokens", str(arguments.tokens)),
        *("--contexts", *map(str, CONTEXTS), "--widths", *map(str, WIDTHS)),
    ]
    if arguments.folder is not None:
        given += ["--folder", str(arguments.folder)]
    if arguments.hidden_in is not None:
        given += ["--hidden-in", str(arguments.hidden_in)]
    return given


def kept_aside(out: Path, index: int) -> Path | None:
    """Move every file an earlier attempt at stage `index` left in `out`, with the folder's verdict, which judged that
    attempt, into the next free `stage-<index>-attempt-<n>` folder, so the new attempt starts clean and nothing of the
    earlier one is lost or passes for the new one's; none when no earlier attempt is there."""
    earlier = [path for path in sorted(out.glob(f"stage-{index}-*")) if path.is_file()]
    if not earlier:
        return None
    held = {path.name for path in out.glob(f"stage-{index}-attempt-*")}
    number = next(number for number in range(1, len(held) + 2) if f"stage-{index}-attempt-{number}" not in held)
    kept = made(out / f"stage-{index}-attempt-{number}")
    verdicts = [path for path in (out / f"{GATE}.json", out / f"{GATE}.md") if path.is_file()]
    for path in (*earlier, *verdicts):
        path.rename(kept / path.name)
    flushed(kept, out)
    return kept


def measure(arguments: argparse.Namespace) -> int:
    """Run the stage's three runs of `widths` and write its kernels record, after moving an earlier attempt at the
    stage and the folder's verdict aside (`kept_aside`)."""
    out = made(arguments.out)
    index: int = arguments.stage
    kept = kept_aside(out, index)
    if kept is not None:
        print(f"kept: stage {index}'s earlier attempt and the verdict that judged it, in {kept}")
    tool = nsight.version(arguments.nsys)
    if tool is None:
        print(NotRun.NO_NSYS.value)
        return EXIT_STATUS[NotRun.NO_NSYS]
    try:  # boundary: a run outlives its bound, an export fails, or a report isn't the one the profiled run writes
        return _measured(arguments, out, tool)
    except RecordRefusedError as error:
        print(error)
        return EXIT_REFUSED
    except (nsight.ToolTimeoutError, nsight.ExportFailedError, timeline.TraceError) as error:
        print(f"failed: stage {index}'s measure stopped: {error}")
        return EXIT_FAILED


def _measured(arguments: argparse.Namespace, out: Path, tool: str) -> int:
    """The three runs into `out`, then the kernels record from the profiled run's reports."""
    index: int = arguments.stage
    base = out / f"stage-{index}-cells"
    env = {**load_lanes(find_root(Path.cwd()))[GPU_LANE].env, **os.environ}
    stage = _stage_arguments(arguments)

    def widths(mode: str, *extra: str) -> list[str]:
        return [sys.executable, "-m", MEASURING, mode, *stage, *extra]

    timed = ["--frames", str(TIMED_FRAMES), "--record", str(stage_file(out, index, TIMING))]
    if arguments.hidden_out is not None:
        timed += ["--hidden-out", str(arguments.hidden_out)]
    profiled = widths(
        "time", "--frames", str(PROFILED_FRAMES), "--profile", "--record", str(stage_file(out, index, PROFILED))
    )
    runs = {
        TIMING: widths("time", *timed),
        EXPERTS: widths("count", "--record", str(stage_file(out, index, EXPERTS))),
        KERNELS: nsys_cells(arguments.nsys, base, profiled),
    }
    for kind, command in runs.items():
        if not _ran(command, out / f"stage-{index}-{kind}.log", env, kind):
            return EXIT_FAILED
    log = out / f"stage-{index}-{KERNELS}.log"
    reports = sorted(out.glob(f"{base.name}*.nsys-rep"))
    if not reports:
        print(f"failed: Nsight Systems wrote no report for stage {index}; see {log}")
        return EXIT_FAILED
    frames, outside = _profiled(arguments.nsys, reports, env, log)
    # why: the profiled run's own record names the stage it built and the commit it read, so the gate compares them
    # with the timing and counting runs' rather than with a copy of the timing run's
    profiled_run = msgspec.json.decode(stage_file(out, index, PROFILED).read_bytes(), type=Timing)
    kernels = Kernels(
        stage=profiled_run.stage,
        commit=profiled_run.box.commit,
        tool=tool,
        frames=tuple(frames),
        activities_outside=outside,
    )
    replaced(stage_file(out, index, KERNELS), msgspec.json.encode(kernels).decode() + "\n")
    print(f"measured: stage {index}'s {len(frames)} profiled frames from {len(reports)} reports in {out}")
    return EXIT_PASSED


def _ran(command: Sequence[str], log: Path, env: Mapping[str, str], kind: str) -> bool:
    """Run one step, say how it ended, and whether it exited 0."""
    status, _ = nsight.run(command, log=log, env=env, bound_s=STEP_BOUND_S)
    if status != 0:
        print(f"failed: the {kind} run exited {status}; see {log}")
    return status == 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.profiling.width_gate", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    run = steps.add_parser("measure", help="time, count and profile one stage on its box")
    run.add_argument("--model", required=True, help="the model id, as the plugins' registry names it")
    run.add_argument("--folder", type=Path, help="the checkpoint's folder; a tiny model draws its weights")
    run.add_argument("--stages", type=int, required=True, help="the stages of the model's cut")
    run.add_argument("--stage", type=int, required=True, help="the stage's index in the cut, 0 for the head")
    run.add_argument("--draft-length", type=int, required=True, help="K of the benchmark session")
    run.add_argument("--tokens", type=Path, required=True, help="a JSON list of token ids of real text")
    run.add_argument(
        "--out", type=Path, required=True, help="the gate's folder; an earlier attempt there is kept aside"
    )
    run.add_argument("--hidden-in", type=Path, help="the previous stage's streams over the tokens")
    run.add_argument("--hidden-out", type=Path, help="where to save this stage's streams over the tokens")
    run.add_argument("--nsys", type=Path, default=nsight.NSYS, help="Nsight Systems' nsys")
    judged = steps.add_parser("judge", help="hold every family and kernel of the stages measured to its bar")
    judged.add_argument("folders", type=Path, nargs="+", help="folders measure wrote into")
    return parser


STEPS: Final[Mapping[str, Callable[[argparse.Namespace], int]]] = MappingProxyType(
    {
        "measure": measure,
        "judge": lambda arguments: judge(arguments.folders),
    }
)


def main(argv: Sequence[str]) -> int:
    """Run one step."""
    arguments = _parser().parse_args(argv)
    return STEPS[arguments.step](arguments)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
