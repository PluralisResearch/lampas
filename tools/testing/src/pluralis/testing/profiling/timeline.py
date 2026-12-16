"""The sequence summary says what Nsight Systems saw inside each NVTX range of the served sequence, from its CUDA GPU
trace, CUDA API trace and NVTX push-pop trace exported as CSV. A range counts the kernels launched in it, the GPU's
busy share of its wall time, the idle gaps between the GPU's activities, host synchronisations, and copies with their
bytes.

A GPU activity (a kernel, a copy or a memset) belongs to the range that holds the CUDA API call that launched it, the
call with the activity's correlation id, on the range's thread, starting inside the range. A call that starts in no
range, and the activities it launched, are counted as outside every range. An activity whose correlation id no call in
the API trace carries is refused, since the export lost the call that would place it, and so is an export without a
column this module reads. The ranges are the workload's, in NVTX's default domain; the export names a range
`<domain>:<message>`, so the workload's read `:decode:17`, and a library's own ranges inside them (CCCL's
`CCCL:cub::DeviceRadixSort` around CUB's sorts) are left out, so their kernels count in the workload's range. A CUDA
graph's replay is one call whose correlation id its kernels share, so a graphed range counts its kernels the same way.
The workload ends each range after the GPU's work in it, so the range's wall time holds its activities. A range's busy
time is the union of its activities' intervals, and a gap is a stretch between two of its activities with the GPU idle.
A host synchronisation is a device, stream or event synchronise, or a synchronous copy or memset, each a call that
blocks the host until the GPU's work before it is done. The ranges group by the part of their name before a colon
(`decode:17` is one position of `decode`), and a group reports the median over its instances. The precedent is Nsight
Systems' own `gpu_gaps`, `gpu_time_util` and `cuda_api_sync` rules, which define the same gaps, busy share and
synchronising calls over a whole report rather than per range.
"""

import bisect
import csv
import io
import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

GROUP_SEPARATOR: Final = ":"
DOMAIN_SEPARATOR: Final = ":"
TOP_KERNELS: Final = 8
# why: the CUDA runtime and driver calls that block the host until the GPU's work before them is done
SYNCHRONISING: Final = frozenset(
    {
        "cudaDeviceSynchronize",
        "cudaStreamSynchronize",
        "cudaEventSynchronize",
        "cudaMemcpy",
        "cudaMemcpy2D",
        "cudaMemset",
        "cuCtxSynchronize",
        "cuStreamSynchronize",
        "cuEventSynchronize",
        "cuMemcpy",
        "cuMemcpyDtoH",
        "cuMemcpyHtoD",
        "cuMemsetD8",
        "cuMemsetD32",
    }
)
# why: a call's name carries its API version (`cudaStreamIsCapturing_v10000`), which nsys strips only when it has
# four digits, and a per-thread default-stream variant its own suffix
_SUFFIXES: Final = re.compile(r"(?:_v\d+)?(?:_ptsz|_ptds)?(?:_v\d+)?$")
_HEADER: Final = re.compile(r"^(?P<name>.+?)(?: \((?P<unit>[^)]*)\))?$")
_TIME_UNITS: Final = {"ns": 1, "us": 1_000, "ms": 1_000_000, "sec": 1_000_000_000}
_BYTE_UNITS: Final = {"B": 1, "KB": 1_000, "KiB": 1_024, "MB": 1_000_000, "MiB": 1_048_576}
_COPY: Final = re.compile(r"^\[CUDA memcpy (?P<kind>[^\]]+)\]$")
_MEMSET: Final = "[CUDA memset]"
# why: the columns each export must hold, named as `nsys stats` 2025.3.2 names them without their units
GPU_COLUMNS: Final = ("Start", "Duration", "CorrId", "Bytes", "Name")
API_COLUMNS: Final = ("Start", "Name", "CorrID", "Tid")
NVTX_COLUMNS: Final = ("Start", "End", "Name", "TID")


class TraceError(ValueError):
    """A stats export that is not the report this module reads; `detail` names what is missing or malformed."""

    def __init__(self, report: str, detail: str) -> None:
        super().__init__(f"nsys stats {report}: {detail}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Activity:
    """One GPU activity, with its interval on the GPU in nanoseconds, the API call's correlation id, its name and,
    for a copy, its direction and bytes."""

    start_ns: int
    end_ns: int
    correlation: int
    name: str
    copy: str | None = None
    copy_bytes: int = 0

    @property
    def is_kernel(self) -> bool:
        """Whether the activity is a kernel, rather than a copy or a memset."""
        return self.copy is None and self.name != _MEMSET


@dataclass(frozen=True, slots=True, kw_only=True)
class ApiCall:
    """One CUDA API call on the host, with when it started, its name, its correlation id and its thread."""

    start_ns: int
    name: str
    correlation: int
    thread: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Span:
    """One NVTX push-pop range, with its interval on the host in nanoseconds, its name and its thread."""

    start_ns: int
    end_ns: int
    name: str
    thread: int


@dataclass(frozen=True, slots=True, kw_only=True)
class RangeTotals:
    """What one range held, with its wall time, its kernels, the GPU's busy time, the gaps between its activities,
    its host synchronisations, its copies by direction with their bytes, and its kernels' GPU time and launches by
    name."""

    name: str
    wall_ns: int
    kernels: int
    busy_ns: int
    gaps: int
    gap_ns: int
    gap_max_ns: int
    syncs: int
    copies: Mapping[str, int] = field(default_factory=dict[str, int])
    copy_bytes: Mapping[str, int] = field(default_factory=dict[str, int])
    kernel_ns: Mapping[str, int] = field(default_factory=dict[str, int])
    kernel_count: Mapping[str, int] = field(default_factory=dict[str, int])


@dataclass(frozen=True, slots=True, kw_only=True)
class Timeline:
    """Each range's totals, in the order the ranges started, and the API calls and GPU activities outside every
    range."""

    ranges: tuple[RangeTotals, ...]
    calls_outside: int
    activities_outside: int


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupSummary:
    """A group of ranges, with how many there are, the median of each total over them, the fewest and most kernels,
    and its kernels by GPU time per instance, the most first."""

    name: str
    instances: int
    kernels_min: int
    kernels_median: float
    kernels_max: int
    wall_us: float
    busy_us: float
    busy_pct: float
    gaps: float
    gap_us: float
    gap_max_us: float
    syncs: float
    copies: float
    copy_bytes: float
    top_kernels: tuple[tuple[str, float, float], ...] = ()


def _table(report: str, text: str, required: Sequence[str]) -> list[dict[str, str]]:
    """A stats CSV's rows, keyed by column name with its unit dropped; units other than ns and B are converted. An
    export without a header row, without one of the `required` columns or with a row of another width is refused."""
    rows = [row for row in csv.reader(io.StringIO(text)) if row]
    if not rows:
        raise TraceError(report, "no header row")
    names: list[str] = []
    scales: list[int | None] = []
    for column in rows[0]:
        matched = _HEADER.match(column)
        if matched is None:
            raise TraceError(report, f"a column {column!r} this module cannot read")
        unit = matched["unit"]
        names.append(matched["name"])
        scales.append(None if unit is None else _TIME_UNITS.get(unit, _BYTE_UNITS.get(unit)))
    missing = [column for column in required if column not in names]
    if missing:
        raise TraceError(report, f"no {', '.join(map(repr, missing))} column")
    table: list[dict[str, str]] = []
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(names):
            raise TraceError(report, f"line {number} has {len(row)} cells under {len(names)} columns")
        table.append({name: _scaled(cell, scale) for name, cell, scale in zip(names, row, scales, strict=True)})
    return table


def _scaled(cell: str, scale: int | None) -> str:
    """A cell in nanoseconds or bytes, as printed when its unit is already that or it has none."""
    if scale is None or scale == 1 or not cell:
        return cell
    return str(round(float(cell) * scale))


def _integer(report: str, row: Mapping[str, str], column: str) -> int:
    value = row.get(column)
    if value is None or not value.lstrip("-").isdigit():
        raise TraceError(report, f"{column!r} is {value!r}, not an integer")
    return int(value)


def activities(text: str) -> list[Activity]:
    """The GPU activities of a `cuda_gpu_trace` export."""
    found: list[Activity] = []
    for row in _table("cuda_gpu_trace", text, GPU_COLUMNS):
        start = _integer("cuda_gpu_trace", row, "Start")
        name = row["Name"]
        copy = _COPY.match(name)
        found.append(
            Activity(
                start_ns=start,
                end_ns=start + _integer("cuda_gpu_trace", row, "Duration"),
                correlation=_integer("cuda_gpu_trace", row, "CorrId"),
                name=name,
                copy=copy["kind"] if copy else None,
                copy_bytes=_integer("cuda_gpu_trace", row, "Bytes") if copy else 0,
            )
        )
    return found


def api_calls(text: str) -> list[ApiCall]:
    """The CUDA API calls of a `cuda_api_trace` export, each name without its per-thread-stream suffix."""
    return [
        ApiCall(
            start_ns=_integer("cuda_api_trace", row, "Start"),
            name=_SUFFIXES.sub("", row["Name"]),
            correlation=_integer("cuda_api_trace", row, "CorrID"),
            thread=_integer("cuda_api_trace", row, "Tid"),
        )
        for row in _table("cuda_api_trace", text, API_COLUMNS)
    ]


def spans(text: str) -> list[Span]:
    """The NVTX push-pop ranges of the default domain in an `nvtx_pushpop_trace` export, each named by its message."""
    found: list[Span] = []
    for row in _table("nvtx_pushpop_trace", text, NVTX_COLUMNS):
        domain, _, message = row["Name"].partition(DOMAIN_SEPARATOR)
        if domain:
            continue
        found.append(
            Span(
                start_ns=_integer("nvtx_pushpop_trace", row, "Start"),
                end_ns=_integer("nvtx_pushpop_trace", row, "End"),
                name=message,
                thread=_integer("nvtx_pushpop_trace", row, "TID"),
            )
        )
    return found


def _owner(by_thread: Mapping[int, tuple[list[int], list[Span]]], call: ApiCall) -> int | None:
    """The index, among its thread's ranges by start, of the innermost range holding the call's start."""
    starts, ranges = by_thread.get(call.thread, ([], []))
    index = bisect.bisect_right(starts, call.start_ns) - 1
    while index >= 0 and not ranges[index].start_ns <= call.start_ns < ranges[index].end_ns:
        index -= 1
    return index if index >= 0 else None


def union_and_gaps(intervals: Iterable[tuple[int, int]]) -> tuple[int, list[int]]:
    """The length of the union of the intervals and the idle stretches between them, in time order."""
    busy, end = 0, None
    gaps: list[int] = []
    for start, stop in sorted(intervals):
        if end is None or start >= end:
            if end is not None and start > end:
                gaps.append(start - end)
            busy += stop - start
            end = stop
        elif stop > end:
            busy += stop - end
            end = stop
    return busy, gaps


def read_timeline(gpu: str, api: str, nvtx: str) -> Timeline:
    """Each NVTX range's totals, in the order the ranges started, and what ran outside every range, from the three
    exports. An activity whose correlation id no API call carries is refused by that id."""
    ranges = sorted(spans(nvtx), key=lambda span: (span.thread, span.start_ns))
    by_thread: dict[int, tuple[list[int], list[Span]]] = {}
    for span in ranges:
        starts, held = by_thread.setdefault(span.thread, ([], []))
        starts.append(span.start_ns)
        held.append(span)
    owner: dict[int, Span | None] = {}
    syncs: dict[Span, int] = {}
    calls_outside = 0
    for call in api_calls(api):
        index = _owner(by_thread, call)
        span = None if index is None else by_thread[call.thread][1][index]
        owner[call.correlation] = span
        if span is None:
            calls_outside += 1
        else:
            syncs[span] = syncs.get(span, 0) + (call.name in SYNCHRONISING)
    held_by: dict[Span, list[Activity]] = {}
    activities_outside = 0
    for activity in activities(gpu):
        if activity.correlation not in owner:
            at = f"the GPU activity at {activity.start_ns} ns"
            raise TraceError("cuda_api_trace", f"no call has correlation id {activity.correlation}, which {at} has")
        span = owner[activity.correlation]
        if span is None:
            activities_outside += 1
        else:
            held_by.setdefault(span, []).append(activity)
    ordered = sorted(ranges, key=lambda span: span.start_ns)
    return Timeline(
        ranges=tuple(_totals(span, held_by.get(span, []), syncs.get(span, 0)) for span in ordered),
        calls_outside=calls_outside,
        activities_outside=activities_outside,
    )


def _totals(span: Span, held: Sequence[Activity], syncs: int) -> RangeTotals:
    busy, gaps = union_and_gaps((activity.start_ns, activity.end_ns) for activity in held)
    copies: dict[str, int] = {}
    copy_bytes: dict[str, int] = {}
    kernel_ns: dict[str, int] = {}
    kernel_count: dict[str, int] = {}
    for activity in held:
        if activity.copy is not None:
            copies[activity.copy] = copies.get(activity.copy, 0) + 1
            copy_bytes[activity.copy] = copy_bytes.get(activity.copy, 0) + activity.copy_bytes
        elif activity.is_kernel:
            kernel_ns[activity.name] = kernel_ns.get(activity.name, 0) + activity.end_ns - activity.start_ns
            kernel_count[activity.name] = kernel_count.get(activity.name, 0) + 1
    return RangeTotals(
        name=span.name,
        wall_ns=span.end_ns - span.start_ns,
        kernels=sum(kernel_count.values()),
        busy_ns=busy,
        gaps=len(gaps),
        gap_ns=sum(gaps),
        gap_max_ns=max(gaps, default=0),
        syncs=syncs,
        copies=copies,
        copy_bytes=copy_bytes,
        kernel_ns=kernel_ns,
        kernel_count=kernel_count,
    )


def group_of(name: str) -> str:
    """The group a range belongs to, its name up to the first colon."""
    return name.split(GROUP_SEPARATOR, 1)[0]


def summarize(totals: Sequence[RangeTotals]) -> list[GroupSummary]:
    """One summary per group, in the order each group's first range started."""
    groups: dict[str, list[RangeTotals]] = {}
    for range_total in totals:
        groups.setdefault(group_of(range_total.name), []).append(range_total)
    return [_group(name, members) for name, members in groups.items()]


def _group(name: str, members: Sequence[RangeTotals]) -> GroupSummary:
    kernels = [member.kernels for member in members]
    wall = sum(member.wall_ns for member in members)
    busy = sum(member.busy_ns for member in members)
    return GroupSummary(
        name=name,
        instances=len(members),
        kernels_min=min(kernels),
        kernels_median=statistics.median(kernels),
        kernels_max=max(kernels),
        wall_us=statistics.median(member.wall_ns for member in members) / 1e3,
        busy_us=statistics.median(member.busy_ns for member in members) / 1e3,
        busy_pct=100.0 * busy / wall if wall else 0.0,
        gaps=statistics.median(member.gaps for member in members),
        gap_us=statistics.median(member.gap_ns for member in members) / 1e3,
        gap_max_us=max(member.gap_max_ns for member in members) / 1e3,
        syncs=statistics.median(member.syncs for member in members),
        copies=statistics.median(sum(member.copies.values()) for member in members),
        copy_bytes=statistics.median(sum(member.copy_bytes.values()) for member in members),
        top_kernels=_top_kernels(members),
    )


def _top_kernels(members: Sequence[RangeTotals]) -> tuple[tuple[str, float, float], ...]:
    """The group's kernels by GPU time, the most first, each name with its launches and microseconds per instance."""
    time_ns: dict[str, int] = {}
    count: dict[str, int] = {}
    for member in members:
        for name, value in member.kernel_ns.items():
            time_ns[name] = time_ns.get(name, 0) + value
            count[name] = count.get(name, 0) + member.kernel_count[name]
    ranked = sorted(time_ns, key=lambda name: (-time_ns[name], name))[:TOP_KERNELS]
    instances = len(members)
    return tuple((name, count[name] / instances, time_ns[name] / instances / 1e3) for name in ranked)
