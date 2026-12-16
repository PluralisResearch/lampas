"""The kernel summary holds one row per profiled kernel launch from Nsight Compute's raw page, exported as CSV, with
the numbers that say what bounds the kernel and how far it is from the roofline.

Nsight Compute's own definitions are kept, so a row reads as its report does. A peak is the unit's peak per cycle times
the unit's clock during the profile, the roofline its charts draw. The throughputs are its speed-of-light percentages.
Theoretical occupancy is its Occupancy section's, and the limiter is the block limit its rule names. Shared-memory bank
conflicts are counted as its SharedMemoryConflicts rule counts them, and a kernel whose compute and memory throughputs
both stay under 60% of their peaks is latency-bound by its SpeedOfLight rule. The roofline's operations are those of
the tensor path the kernel used most, or the FP32 pipe's (an FMA as two, an add or a multiply as one) when it used no
tensor path. A kernel whose operations per DRAM byte stay under the ridge point, peak
operations over peak bandwidth, is memory-bound, and its distance from the roofline is its DRAM bandwidth over the
peak; above the ridge it is compute-bound, and the distance is its operations per second over the peak.

The export prints a header row of metric names, a row of their units and a row per result, numbers in base units (ns,
byte, hz, byte/cycle) and thousands separators dropped if present. A result names its NVTX range in the export that
renames kernels by range, and its kernel in the one that doesn't, the two joined by the result's ID.

Unverified: that an export of the profile's own workload reads as described here. PROFILE-1 checks the attribution and
every derivation against an export built from NVIDIA's raw-page format (the columns, units row and number format of
ncu 2025.3.1's export of its own sample report, and each metric's unit for gb202), because no rented box has given the
performance counters yet. An export recorded on a box that gives them replaces it.
"""

import csv
import io
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from pluralis.cli.nsight import STALL_REASONS, TENSOR_PATHS

# why: Nsight Compute's SpeedOfLight rule reads throughputs below 60% of peak as latency issues
LATENCY_PCT: Final = 60.0
TOP_STALLS: Final = 3
ID: Final = "ID"
NAME: Final = "Kernel Name"
DURATION: Final = "gpu__time_duration.sum"
# why: torch fills every new tensor under deterministic algorithms, with this functor's kernel
FILL: Final = "FillFunctor"
FILL_LABEL: Final = "fill"
# why: the SI prefixes of Nsight Compute's unit names (ns, Kbyte, Ghz); in base units it prints ns, hz and byte
_PREFIXES: Final = {"n": 1e-9, "u": 1e-6, "m": 1e-3, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}
_SCALED: Final = re.compile(r"^(?P<prefix>[numKMGT]?)(?P<base>s|second|byte|cycle|hz)$")
_NUMBER: Final = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_OCCUPANCY_LIMITS: Final = ("blocks", "registers", "shared_mem", "warps", "barriers")


class RawPageError(ValueError):
    """An export that is not the raw page this module reads; `detail` names what is missing or malformed."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"Nsight Compute raw page: {detail}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """One profiled launch, with its ID and each column's value and unit as the export printed them."""

    result_id: int
    values: Mapping[str, str]
    units: Mapping[str, str]

    def text(self, column: str) -> str:
        """A column's value as printed; a missing column is a malformed export."""
        if column not in self.values:
            detail = f"result {self.result_id} has no column {column!r}"
            raise RawPageError(detail)
        return self.values[column]

    def number(self, column: str) -> float:
        """A column's value in its SI base unit (seconds, bytes, cycles a second), thousands separators dropped."""
        printed = self.text(column).replace(",", "")
        if not _NUMBER.match(printed):
            detail = f"result {self.result_id} prints {column!r} as {printed!r}, not a number"
            raise RawPageError(detail)
        return float(printed) * _scale(self.units.get(column, ""))


def _scale(unit: str) -> float:
    """The factor from a unit, a prefixed unit over a prefixed unit, to its SI base; 1 for a count."""
    numerator, _, denominator = unit.partition("/")
    return _prefix(numerator) / (_prefix(denominator) if denominator else 1.0)


def _prefix(unit: str) -> float:
    matched = _SCALED.match(unit)
    return _PREFIXES.get(matched["prefix"], 1.0) if matched else 1.0


def read_raw(text: str) -> list[Result]:
    """The results of a raw-page CSV export, whose header row starts with ID and whose units row follows it."""
    rows = [row for row in csv.reader(io.StringIO(text)) if row]
    start = next((index for index, row in enumerate(rows) if row[0] == ID), None)
    if start is None or start + 1 >= len(rows):
        detail = "no header row starting with ID and units row after it"
        raise RawPageError(detail)
    header, units = rows[start], rows[start + 1]
    results: list[Result] = []
    for row in rows[start + 2 :]:
        if len(row) != len(header):
            detail = f"a row of {len(row)} columns under a header of {len(header)}"
            raise RawPageError(detail)
        values = dict(zip(header, row, strict=True))
        results.append(Result(result_id=int(values[ID]), values=values, units=dict(zip(header, units, strict=True))))
    return results


@dataclass(frozen=True, slots=True, kw_only=True)
class Peaks:
    """The device's peaks during the profile, from Nsight Compute, in DRAM bytes a second and each path's operations
    a second, each a peak per cycle times its unit's clock."""

    dram_bytes_per_s: float
    ops_per_s: Mapping[str, float]


@dataclass(frozen=True, slots=True, kw_only=True)
class KernelRow:
    """One kernel launch with its case, its kernel, its launch shape and the numbers that place it on the roofline
    and say why it sits where it does. Times are in microseconds, rates in units a second and shares in percent."""

    case: str
    kernel: str
    grid_blocks: int
    block_threads: int
    duration_us: float
    dram_read_bytes: int
    dram_write_bytes: int
    dram_bytes_per_s: float
    dram_pct: float
    sm_pct: float
    memory_pct: float
    path: str
    ops: float
    ops_per_s: float
    ops_pct: float
    intensity: float
    ridge: float
    bound: str
    roofline_pct: float
    latency_bound: bool
    occupancy_theoretical_pct: float
    occupancy_achieved_pct: float
    occupancy_limit: str
    registers_per_thread: int
    shared_static_bytes: int
    shared_dynamic_bytes: int
    local_loads: int
    local_stores: int
    shared_load_conflict_pct: float | None
    shared_store_conflict_pct: float | None
    l2_hit_pct: float
    stalls: tuple[tuple[str, float], ...]
    other_launches: tuple[tuple[str, float], ...] = ()


def peaks(result: Result) -> Peaks:
    """The peaks a result was profiled at. DRAM's is its bytes a cycle times the DRAM clock, and each tensor path's
    and the FP32 pipe's is its operations a cycle times the SM clock."""
    sm_hz = result.number("sm__cycles_elapsed.avg.per_second")
    paths = {path: result.number(f"sm__ops_path_tensor_{path}.sum.peak_sustained") * sm_hz for path in TENSOR_PATHS}
    fp32 = 2.0 * result.number("sm__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained") * sm_hz
    dram = result.number("dram__bytes.sum.peak_sustained") * result.number("dram__cycles_elapsed.avg.per_second")
    return Peaks(dram_bytes_per_s=dram, ops_per_s={**paths, "fp32": fp32})


def operations(result: Result) -> tuple[str, float]:
    """The path the kernel used most and its operations, a tensor path's ops or, when no tensor path ran, the FP32
    pipe's FMAs counted twice plus its adds and multiplies."""
    tensor = {path: result.number(f"sm__ops_path_tensor_{path}.sum") for path in TENSOR_PATHS}
    path = max(tensor, key=lambda name: tensor[name])
    if tensor[path] > 0:
        return path, tensor[path]
    fma = result.number("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum")
    add = result.number("smsp__sass_thread_inst_executed_op_fadd_pred_on.sum")
    multiply = result.number("smsp__sass_thread_inst_executed_op_fmul_pred_on.sum")
    return "fp32", 2.0 * fma + add + multiply


def occupancy_limit(result: Result) -> str:
    """The resource whose block limit is lowest, Nsight Compute's theoretical-occupancy limiter; ties joined by +."""
    limits = {
        name: result.number(f"launch__occupancy_limit_{name}")
        for name in _OCCUPANCY_LIMITS
        if f"launch__occupancy_limit_{name}" in result.values
    }
    if not limits:
        detail = f"result {result.result_id} has no launch__occupancy_limit_* column"
        raise RawPageError(detail)
    lowest = min(limits.values())
    return "+".join(name for name, limit in limits.items() if limit == lowest)


def conflict_pct(result: Result, operation: str) -> float | None:
    """Shared-memory bank conflicts as a share of the wavefronts of one operation (`ld` or `st`), as Nsight Compute's
    SharedMemoryConflicts rule counts them, or None when the kernel issued none."""
    requests = result.number(f"smsp__sass_inst_executed_op_shared_{operation}.sum")
    if operation == "ld":
        requests += result.number("smsp__inst_executed_op_ldsm.sum")
    wavefronts = result.number(f"l1tex__data_pipe_lsu_wavefronts_mem_shared_op_{operation}.sum")
    if requests == 0 or wavefronts == 0:
        return None
    return 100.0 * result.number(f"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{operation}.sum") / wavefronts


def top_stalls(result: Result, count: int = TOP_STALLS) -> tuple[tuple[str, float], ...]:
    """The `count` stall reasons with the most warp cycles per issued instruction, each as its share of all stalls in
    percent; a warp being selected to issue is not a stall."""
    cycles = {
        reason: result.number(f"smsp__average_warps_issue_stalled_{reason}_per_issue_active.ratio")
        for reason in STALL_REASONS
    }
    total = sum(cycles.values())
    if total == 0:
        return ()
    ranked = sorted(cycles.items(), key=lambda item: (-item[1], item[0]))[:count]
    return tuple((reason, 100.0 * value / total) for reason, value in ranked)


def kernel_row(
    result: Result, *, case: str, kernel: str, other_launches: tuple[tuple[str, float], ...] = ()
) -> KernelRow:
    """The summary row of one launch, with the case's other launches as (kernel, microseconds)."""
    seconds = result.number(DURATION)
    dram_bytes = result.number("dram__bytes.sum")
    path, ops = operations(result)
    peak = peaks(result)
    peak_ops = peak.ops_per_s[path]
    intensity = ops / dram_bytes if dram_bytes > 0 else math.inf
    ridge = peak_ops / peak.dram_bytes_per_s
    bound = "memory" if intensity < ridge else "compute"
    bytes_per_s, ops_per_s = dram_bytes / seconds, ops / seconds
    roofline = bytes_per_s / peak.dram_bytes_per_s if bound == "memory" else ops_per_s / peak_ops
    sm_pct = result.number("sm__throughput.avg.pct_of_peak_sustained_elapsed")
    memory_pct = result.number("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed")
    return KernelRow(
        case=case,
        kernel=kernel,
        grid_blocks=int(result.number("launch__grid_size")),
        block_threads=int(result.number("launch__block_size")),
        duration_us=seconds * 1e6,
        dram_read_bytes=int(result.number("dram__bytes_op_read.sum")),
        dram_write_bytes=int(result.number("dram__bytes_op_write.sum")),
        dram_bytes_per_s=bytes_per_s,
        dram_pct=result.number("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"),
        sm_pct=sm_pct,
        memory_pct=memory_pct,
        path=path,
        ops=ops,
        ops_per_s=ops_per_s,
        ops_pct=100.0 * ops_per_s / peak_ops,
        intensity=intensity,
        ridge=ridge,
        bound=bound,
        roofline_pct=100.0 * roofline,
        latency_bound=max(sm_pct, memory_pct) < LATENCY_PCT,
        occupancy_theoretical_pct=result.number("sm__maximum_warps_per_active_cycle_pct"),
        occupancy_achieved_pct=result.number("sm__warps_active.avg.pct_of_peak_sustained_active"),
        occupancy_limit=occupancy_limit(result),
        registers_per_thread=int(result.number("launch__registers_per_thread")),
        shared_static_bytes=int(result.number("launch__shared_mem_per_block_static")),
        shared_dynamic_bytes=int(result.number("launch__shared_mem_per_block_dynamic")),
        local_loads=int(result.number("smsp__sass_inst_executed_op_local_ld.sum")),
        local_stores=int(result.number("smsp__sass_inst_executed_op_local_st.sum")),
        shared_load_conflict_pct=conflict_pct(result, "ld"),
        shared_store_conflict_pct=conflict_pct(result, "st"),
        l2_hit_pct=result.number("lts__t_sector_hit_rate.pct"),
        stalls=top_stalls(result),
        other_launches=other_launches,
    )


def label(result: Result) -> str:
    """A launch's name as a row lists it, `fill` for torch's fill of a new tensor and its kernel otherwise."""
    name = result.text(NAME)
    return FILL_LABEL if FILL in name else name


def main_launch(launches: list[Result]) -> Result:
    """A case's own kernel, its longest launch that is not torch's fill of a new tensor. Deterministic algorithms add
    a fill to every allocation, so an operator that allocates its output launches a fill before its kernel."""
    kernels = [launch for launch in launches if FILL not in launch.text(NAME)] or launches
    return max(kernels, key=lambda launch: (launch.number(DURATION), -launch.result_id))


def kernel_rows(plain: str, renamed: str) -> list[KernelRow]:
    """One row per case, in the order the cases launched, from the raw-page export (`plain`) and the same export with
    each result renamed by its NVTX range (`renamed`), which names the launch's case. A case's row is its own kernel,
    with its other launches beside it; a launch in no range keeps its kernel's name and is refused, so no launch is
    attributed to the wrong case. Unverified: on an export of the profile's own workload, as the module says."""
    results = read_raw(plain)
    if not results:
        detail = "no profiled launch"
        raise RawPageError(detail)
    named = {result.result_id: result.text(NAME) for result in read_raw(renamed)}
    if set(named) != {result.result_id for result in results}:
        detail = "the renamed export and the plain one hold different results"
        raise RawPageError(detail)
    by_case: dict[str, list[Result]] = {}
    for result in results:
        case, kernel = named[result.result_id], result.text(NAME)
        if case == kernel:
            detail = f"result {result.result_id}, {kernel!r}, was launched in no NVTX range"
            raise RawPageError(detail)
        by_case.setdefault(case, []).append(result)
    rows: list[KernelRow] = []
    for case, launches in by_case.items():
        main = main_launch(launches)
        others = tuple((label(launch), launch.number(DURATION) * 1e6) for launch in launches if launch is not main)
        rows.append(kernel_row(main, case=case, kernel=main.text(NAME), other_launches=others))
    return rows
