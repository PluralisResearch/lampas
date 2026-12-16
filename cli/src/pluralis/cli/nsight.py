"""Nsight Compute and Nsight Systems as the gpu lane's profile runs them: where each is installed on a box, the options
of each run, how a run the box refused is told apart, and the CSV exports the parsers read.

Nsight Compute 2025.3.1 comes with the CUDA 13.0.3 devel image the box runs (`cuda-nsight-compute-13-0=13.0.3-1`).
Nsight Systems 2025.3.2.474 is the build CUDA 13.0.3 pairs with (`cuda-nsight-systems-13-0=13.0.3-1`), which
`tools/gpu-setup --profile` installs, since the nsys the image links from inside Nsight Compute collects but cannot
import its own reports. The parsers read these versions' exports. A rented container may refuse the GPU's performance
counters (ERR_NVGPUCTRPERM); Nsight Compute then profiles nothing, and the step's outcome names that instead of
passing. Nsight Systems traces through CUPTI's activity records, which need no counters, and samples no CPU, which
would need the kernel's perf events. A vast container refuses those too (`nsys status --environment` reports the
kernel's paranoid level at 4 and no `perf_event_open`), so the frame path's sends are timed by NVTX ranges instead.

Nsight Compute runs one process of the workload with profiling off until the workload's `cudaProfilerStart`, each
kernel launch of a case inside the case's NVTX range, and the export renames each result by that range, so a row names
its case. It replays each kernel until every metric is collected, flushing the caches before each pass and holding the
clocks at base, so a row's percentages are of the peaks at those clocks.
"""

import os
import re
import shlex
import signal
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePath
from types import MappingProxyType
from typing import Final

NCU: Final = Path("/opt/nvidia/nsight-compute/2025.3.1/ncu")
NSYS: Final = Path("/opt/nvidia/nsight-systems/2025.3.2/bin/nsys")
# why: the token both of Nsight Compute's messages carry when the driver refuses the performance counters
COUNTERS_REFUSED: Final = "ERR_NVGPUCTRPERM"
_VERSION: Final = re.compile(r"\b20\d\d\.\d+\.\d+[\w.-]*")
# units: seconds a tool may run before the step fails as hung. The kernel profile replays about 35 kernels some tens
# of passes each, which takes minutes, and the sequence's capture takes seconds after the warm-up's compiles
NCU_BOUND_S: Final = 1800.0
NSYS_BOUND_S: Final = 1200.0
EXPORT_BOUND_S: Final = 600.0
VERSION_BOUND_S: Final = 60.0


class NotRun(StrEnum):
    """Why a profile step took no profile. Each has its own exit status, which the lane result names as an
    infrastructure error, never a pass."""

    COUNTERS = "not run: performance counters not permitted"
    NO_NCU = "not run: Nsight Compute 2025.3.1 is not installed"
    NO_NSYS = "not run: Nsight Systems 2025.3.2 is not installed; tools/gpu-setup --profile installs it"


# why: statuses no Python failure exits with (1 an exception, 2 a usage error), so the lane runner names the outcome
# from the status alone
EXIT_STATUS: Final[Mapping[NotRun, int]] = MappingProxyType(
    {NotRun.COUNTERS: 10, NotRun.NO_NCU: 11, NotRun.NO_NSYS: 12}
)
# why: the sections whose derived metrics the summary reads (the launch's resources, and theoretical occupancy with
# the block limits behind it); every other metric is named, each checked against `ncu --query-metrics --chip gb202`
NCU_SECTIONS: Final = ("LaunchStats", "Occupancy")
TENSOR_PATHS: Final = (
    "src_bf16_dst_fp32",
    "src_fp16_dst_fp32",
    "src_fp16_dst_fp16",
    "src_tf32_dst_fp32",
    "src_fp8_dst_fp32_sparsity_off",
    "src_fp8_dst_fp16_sparsity_off",
    "src_fp4_dst_fp32_sparsity_off",
    "src_fp4_fp6_dst_fp32_sparsity_off",
)
STALL_REASONS: Final = (
    "barrier",
    "branch_resolving",
    "dispatch_stall",
    "drain",
    "lg_throttle",
    "long_scoreboard",
    "math_pipe_throttle",
    "membar",
    "mio_throttle",
    "misc",
    "no_instruction",
    "not_selected",
    "short_scoreboard",
    "sleeping",
    "tex_throttle",
    "wait",
)
NCU_METRICS: Final = (
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum",
    "dram__bytes_op_read.sum",
    "dram__bytes_op_write.sum",
    "dram__bytes.sum.peak_sustained",
    "dram__cycles_elapsed.avg.per_second",
    "sm__cycles_elapsed.avg.per_second",
    *(f"sm__ops_path_tensor_{path}.sum" for path in TENSOR_PATHS),
    *(f"sm__ops_path_tensor_{path}.sum.peak_sustained" for path in TENSOR_PATHS),
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "sm__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__sass_inst_executed_op_local_ld.sum",
    "smsp__sass_inst_executed_op_local_st.sum",
    "smsp__sass_inst_executed_op_shared_ld.sum",
    "smsp__sass_inst_executed_op_shared_st.sum",
    "smsp__inst_executed_op_ldsm.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "lts__t_sector_hit_rate.pct",
    *(f"smsp__average_warps_issue_stalled_{reason}_per_issue_active.ratio" for reason in STALL_REASONS),
)
NSYS_REPORTS: Final = ("cuda_gpu_trace", "cuda_api_trace", "nvtx_pushpop_trace")
# why: times in nanoseconds and sizes in bytes, since the default unit for sizes is MB, rounded
NSYS_FORMAT: Final = "csv:time=ns:bytes=B"


def ncu_profile(ncu: Path, report: Path, workload: Sequence[str]) -> list[str]:
    """The Nsight Compute command over `workload` that writes `report`: no config file, the workload's process
    alone, nothing profiled before its `cudaProfilerStart`, NVTX recorded, kernel replay with every cache flushed
    before each pass and the clocks at base, and the sections and metrics the summary reads."""
    sections = [item for section in NCU_SECTIONS for item in ("--section", section)]
    options = (
        ("--config-file", "off"),
        ("--target-processes", "application-only"),
        ("--profile-from-start", "off"),
        ("--replay-mode", "kernel"),
        ("--cache-control", "all"),
        ("--clock-control", "base"),
    )
    flags = [item for option in options for item in option]
    metrics = ["--metrics", ",".join(NCU_METRICS)]
    return [str(ncu), *flags, "--nvtx", *sections, *metrics, "--export", str(report), "--force-overwrite", *workload]


def ncu_raw_csv(ncu: Path, report: Path, *, renamed: bool) -> list[str]:
    """The command that prints a report's raw page as CSV in base units, each kernel by its whole demangled name (so a
    torch fill shows its FillFunctor); `renamed` names each result by the NVTX range it was launched in instead."""
    rename = ["--print-nvtx-rename", "kernel"] if renamed else []
    page = ["--csv", "--page", "raw", "--print-units", "base", "--rename-kernels", "off"]
    return [str(ncu), "--import", str(report), *page, *rename]


def nsys_profile(nsys: Path, report_base: Path, workload: Sequence[str]) -> list[str]:
    """The Nsight Systems command over `workload` that writes `<report_base>.nsys-rep` traces CUDA and NVTX between the
    workload's `cudaProfilerStart` and `cudaProfilerStop`, with no CPU sampling and no context-switch trace."""
    return [
        str(nsys),
        "profile",
        "--trace",
        "cuda,nvtx",
        "--sample",
        "none",
        "--cpuctxsw",
        "none",
        "--capture-range",
        "cudaProfilerApi",
        "--capture-range-end",
        "stop",
        "--output",
        str(report_base),
        "--force-overwrite",
        "true",
        *workload,
    ]


@dataclass(frozen=True, slots=True, kw_only=True)
class NsysWindow:
    """A short Nsight Systems capture of a serving process: from `delay_s` after it starts, for `duration_s`, both in
    seconds and above 0."""

    delay_s: float
    duration_s: float


def nsys_window(nsys: Path, report_base: PurePath, window: NsysWindow) -> list[str]:
    """The Nsight Systems prefix that runs a serving process under a capture of `window`, CUDA and NVTX with every
    kernel a graph launches traced as its own node, the report at `<report_base>.nsys-rep`, and the process left to
    serve after the window (`--kill none`), so a ring's stage keeps its part going."""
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
        "--delay",
        f"{window.delay_s:g}",
        "--duration",
        f"{window.duration_s:g}",
        "--kill",
        "none",
        "--output",
        str(report_base),
        "--force-overwrite",
        "true",
    ]


def nsys_stats(nsys: Path, report: Path, csv_base: Path, sqlite: Path) -> list[str]:
    """The command that writes `<csv_base>_<report>.csv` for each of NSYS_REPORTS from `report`, its SQLite export
    at `sqlite`."""
    return [
        str(nsys),
        "stats",
        "--report",
        ",".join(NSYS_REPORTS),
        "--format",
        NSYS_FORMAT,
        "--output",
        str(csv_base),
        "--sqlite",
        str(sqlite),
        "--force-export",
        "true",
        "--force-overwrite",
        "true",
        str(report),
    ]


def nsys_csv(csv_base: Path, report: str) -> Path:
    """Where `nsys stats` writes one report's CSV for `--output csv_base`."""
    return csv_base.with_name(f"{csv_base.name}_{report}.csv")


class ToolTimeoutError(RuntimeError):
    """A tool that outlived its bound. It and every process it started were killed, and what it printed is in `log`."""

    def __init__(self, tool: str, bound_s: float, log: Path) -> None:
        super().__init__(f"{tool} ran past its bound of {bound_s:g} s and was killed with all it started; see {log}")


class ExportFailedError(RuntimeError):
    """An export that exited with an error; its stdout and stderr are appended to `log`."""

    def __init__(self, tool: str, status: int, log: Path) -> None:
        super().__init__(f"{tool}'s export exited {status}; its output is in {log}")


def _append(log: Path, command: Sequence[str], status: int | None, output: str) -> None:
    """A finished or stopped command, its exit status and its output, added to the end of `log`."""
    with log.open("a", encoding="utf-8") as sink:
        sink.write(f"\n$ {shlex.join(command)}\n{output}\n(exit {status})\n")


def _bounded(command: Sequence[str], env: Mapping[str, str], bound_s: float, log: Path) -> tuple[int, str, str]:
    """Run `command` to its end in a process group of its own and return its exit status, stdout and stderr. Past
    `bound_s` the whole group is killed (the tool, the workload it launched and any compiler that started), what it
    printed is appended to `log`, and `ToolTimeoutError` is raised. A step interrupted while the tool runs kills the
    group as well, as `subprocess.run` kills its child, because a group in a session of its own gets no signal from
    the terminal."""
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(env), start_new_session=True
    ) as process:
        try:  # boundary: a tool past its bound, or whose step is interrupted, is killed with every process it started
            stdout, stderr = process.communicate(timeout=bound_s)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            _append(log, command, process.returncode, stdout + stderr)
            raise ToolTimeoutError(command[0], bound_s, log) from None
        finally:
            if process.returncode is None:
                os.killpg(process.pid, signal.SIGKILL)
    return process.wait(), stdout, stderr


def run(command: Sequence[str], *, log: Path, env: Mapping[str, str], bound_s: float) -> tuple[int, str]:
    """Run a tool to its end, write its output (stdout, then stderr) to `log`, and return its exit status and that
    output. Past `bound_s`, `ToolTimeoutError` fails the step with the tool's output so far in `log`."""
    log.write_text("", encoding="utf-8")
    status, stdout, stderr = _bounded(command, env, bound_s, log)
    log.write_text(stdout + stderr, encoding="utf-8")
    return status, stdout + stderr


def export(command: Sequence[str], *, env: Mapping[str, str], log: Path) -> str:
    """An export's stdout. An export that fails, or outlives EXPORT_BOUND_S, fails the step with its stdout and
    stderr appended to `log`."""
    status, stdout, stderr = _bounded(command, env, EXPORT_BOUND_S, log)
    if status != 0:
        _append(log, command, status, stdout + stderr)
        raise ExportFailedError(command[0], status, log)
    return stdout


def counters_refused(output: str) -> bool:
    """Whether Nsight Compute's output says the driver refused the performance counters."""
    return COUNTERS_REFUSED in output


def version(tool: Path) -> str | None:
    """The tool's version (`2025.3.1.0`, `2025.3.2.474-253236389321v0`), or None when it is not installed."""
    if not tool.is_file():
        return None
    done = subprocess.run(
        (str(tool), "--version"), capture_output=True, text=True, timeout=VERSION_BOUND_S, check=False
    )
    found = _VERSION.search(done.stdout)
    return found[0] if found else done.stdout.strip() or None
