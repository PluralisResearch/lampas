"""The profile's records and its Markdown. Each tool step writes its record, the kernels' rows or the sequence's
groups, and the summary step merges them with the gpu lane's facts into `profile.json` and renders the tables of
`profile.md`, which a reader loads first.

A record names the run that wrote it and the commit it profiled. The summary takes a record only from its own run and
of the commit the lane's facts name, so no measurement reads as the run's or the commit's unless it is. It refuses any
other record and keeps why in that step's outcome, with the measurements left out.

Numbers keep three significant figures, which holds the record to a few KB and drops nothing a decision rests on; the
raw reports beside it keep every digit. A step that took no profile keeps its outcome in the record and in the
Markdown, so a refused step reads as refused, never as missing. The records are msgspec structs, so the summary step
reads back exactly the types the steps wrote.
"""

import json
import math
import re
from collections.abc import Sequence
from typing import Final, cast

import msgspec

from pluralis.testing.profiling.kernels import KernelRow, Peaks
from pluralis.testing.profiling.timeline import GroupSummary

SCHEMA_VERSION: Final = 1
PROFILED: Final = "profiled"
REFUSED: Final = "refused"
SIGNIFICANT: Final = 3
# why: kernel names from the trace carry template arguments and parameter lists hundreds of characters long
NAME_CHARS: Final = 64
_DETAIL: Final = re.compile(r"(?P<functor>\w+Functor)<(?P<type>[\w:]+)>|(?P<function>\w+)\(at::TensorIteratorBase")
# units: the record's rates are GB/s for DRAM and T op/s for operations
GIGA: Final = 1e9
TERA: Final = 1e12
PATH_LABELS: Final = {
    "src_bf16_dst_fp32": "bf16>fp32",
    "src_fp16_dst_fp32": "fp16>fp32",
    "src_fp16_dst_fp16": "fp16>fp16",
    "src_tf32_dst_fp32": "tf32>fp32",
    "src_fp8_dst_fp32_sparsity_off": "fp8>fp32",
    "src_fp8_dst_fp16_sparsity_off": "fp8>fp16",
    "src_fp4_dst_fp32_sparsity_off": "fp4>fp32",
    "src_fp4_fp6_dst_fp32_sparsity_off": "fp4/fp6>fp32",
    "fp32": "fp32",
}
KERNEL_TABLE_UNVERIFIED: Final = (
    "The kernel table is unverified. Its parsing and derivations are checked against an export built from NVIDIA's "
    "raw-page format, not yet against one recorded on a box that gives the performance counters"
)
PEAK_SOURCE: Final = (
    "Nsight Compute on this device during the profile, clocks at base. DRAM is dram__bytes.sum.peak_sustained "
    "times dram__cycles_elapsed.avg.per_second; a tensor path is sm__ops_path_tensor_<path>.sum.peak_sustained "
    "times sm__cycles_elapsed.avg.per_second; FP32 is twice "
    "sm__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained times that clock"
)
type Number = float | None


class PeaksEntry(msgspec.Struct, frozen=True, kw_only=True):
    """The device's peaks, DRAM in GB/s and each path that has a peak in T op/s, with where the numbers come from."""

    dram_gbps: Number
    tops: dict[str, Number]
    source: str


class KernelEntry(msgspec.Struct, frozen=True, kw_only=True):
    """One case's kernel, with rates in GB/s and T op/s, shares in percent, pairs as (theoretical, achieved), (static,
    dynamic) and (load, store), the top stalls with their share of all stalls, and the case's other launches with
    their microseconds."""

    case: str
    kernel: str
    grid: int
    block: int
    us: Number
    dram_read_bytes: int
    dram_write_bytes: int
    dram_gbps: Number
    dram_pct: Number
    sm_pct: Number
    memory_pct: Number
    path: str
    tops: Number
    ops_pct: Number
    ops_per_byte: Number
    ridge: Number
    bound: str
    roofline_pct: Number
    latency_bound: bool
    occupancy_pct: tuple[Number, Number]
    occupancy_limit: str
    registers: int
    shared_bytes: tuple[int, int]
    local_ld_st: tuple[int, int]
    bank_conflict_pct: tuple[Number, Number]
    l2_hit_pct: Number
    stalls: tuple[tuple[str, Number], ...]
    other_launches: tuple[tuple[str, Number], ...] = ()


class GroupEntry(msgspec.Struct, frozen=True, kw_only=True):
    """One group of ranges, with kernels as (fewest, median, most), times in microseconds as medians, gaps as (count,
    microseconds, longest), copies as (count, bytes), and the top kernels as (name, launches, microseconds) per
    range."""

    range: str
    n: int
    kernels: tuple[int, Number, int]
    wall_us: Number
    busy_us: Number
    busy_pct: Number
    gaps: tuple[Number, Number, Number]
    syncs: Number
    copies: tuple[Number, int]
    top_kernels: tuple[tuple[str, Number, Number], ...]


class KernelsRecord(msgspec.Struct, frozen=True, kw_only=True):
    """The kernels step's record, its outcome, tool, run and commit and, when it profiled, its settings, the peaks and
    the rows."""

    outcome: str
    tool: str | None
    run: str
    commit: str | None
    settings: str | None = None
    peaks: PeaksEntry | None = None
    rows: tuple[KernelEntry, ...] = ()


class SequenceRecord(msgspec.Struct, frozen=True, kw_only=True):
    """The sequence step's record, its outcome, tool, run and commit and, when it profiled, the workload, the groups,
    and the API calls and GPU activities outside every range."""

    outcome: str
    tool: str | None
    run: str
    commit: str | None
    workload: str | None = None
    groups: tuple[GroupEntry, ...] = ()
    calls_outside: int | None = None
    activities_outside: int | None = None


class Device(msgspec.Struct, frozen=True, kw_only=True):
    """A device as the lane's facts step records it."""

    name: str
    capability: tuple[int, int]


class Facts(msgspec.Struct, frozen=True, kw_only=True):
    """The commit, the devices and nvidia-smi's lines, which is what the summary reads of the lane's facts."""

    commit: str | None = None
    devices: tuple[Device, ...] = ()
    nvidia_smi: tuple[str, ...] = ()


class Profile(msgspec.Struct, frozen=True, kw_only=True):
    """The profile's record, `profile.json`."""

    schema_version: int
    run: str
    commit: str | None
    device: str
    kernels: KernelsRecord
    sequence: SequenceRecord


def significant(value: float) -> Number:
    """`value` to SIGNIFICANT figures; None for an infinity or a NaN, which JSON cannot hold."""
    if math.isinf(value) or math.isnan(value):
        return None
    return float(f"{value:.{SIGNIFICANT}g}")


def short_name(name: str) -> str:
    """A kernel's name without its return type, namespaces, template arguments and parameters, cut to NAME_CHARS; a
    torch elementwise kernel keeps, in brackets, the functor or the function it runs (`FillFunctor<BFloat16>`,
    `direct_copy_kernel_cuda`), since every one of them shares a base name."""
    bare = name.removeprefix("void ")
    base = bare.split("<", 1)[0].split("(", 1)[0].rsplit("::", 1)[-1]
    detail = _DETAIL.search(bare[len(base) :]) if bare.startswith("at::native::") else None
    if detail is None:
        return base[:NAME_CHARS]
    what = f"{detail['functor']}<{detail['type'].rsplit('::', 1)[-1]}>" if detail["functor"] else detail["function"]
    return f"{base}[{what}]"[:NAME_CHARS]


def peaks_entry(peaks: Peaks) -> PeaksEntry:
    """The device's peaks, DRAM in GB/s and each path with a peak in T op/s, with their source."""
    paths = {PATH_LABELS[path]: significant(rate / TERA) for path, rate in peaks.ops_per_s.items() if rate > 0}
    return PeaksEntry(dram_gbps=significant(peaks.dram_bytes_per_s / GIGA), tops=paths, source=PEAK_SOURCE)


def _maybe(value: float | None) -> Number:
    return None if value is None else significant(value)


def kernel_entry(row: KernelRow) -> KernelEntry:
    """One kernel's entry of the record."""
    return KernelEntry(
        case=row.case,
        kernel=short_name(row.kernel),
        grid=row.grid_blocks,
        block=row.block_threads,
        us=significant(row.duration_us),
        dram_read_bytes=row.dram_read_bytes,
        dram_write_bytes=row.dram_write_bytes,
        dram_gbps=significant(row.dram_bytes_per_s / GIGA),
        dram_pct=significant(row.dram_pct),
        sm_pct=significant(row.sm_pct),
        memory_pct=significant(row.memory_pct),
        path=PATH_LABELS[row.path],
        tops=significant(row.ops_per_s / TERA),
        ops_pct=significant(row.ops_pct),
        ops_per_byte=significant(row.intensity),
        ridge=significant(row.ridge),
        bound=row.bound,
        roofline_pct=significant(row.roofline_pct),
        latency_bound=row.latency_bound,
        occupancy_pct=(significant(row.occupancy_theoretical_pct), significant(row.occupancy_achieved_pct)),
        occupancy_limit=row.occupancy_limit,
        registers=row.registers_per_thread,
        shared_bytes=(row.shared_static_bytes, row.shared_dynamic_bytes),
        local_ld_st=(row.local_loads, row.local_stores),
        bank_conflict_pct=(_maybe(row.shared_load_conflict_pct), _maybe(row.shared_store_conflict_pct)),
        l2_hit_pct=significant(row.l2_hit_pct),
        stalls=tuple((reason, significant(share)) for reason, share in row.stalls),
        other_launches=tuple((short_name(name), significant(micros)) for name, micros in row.other_launches),
    )


def group_entry(group: GroupSummary) -> GroupEntry:
    """One group of ranges in the record."""
    return GroupEntry(
        range=group.name,
        n=group.instances,
        kernels=(group.kernels_min, significant(group.kernels_median), group.kernels_max),
        wall_us=significant(group.wall_us),
        busy_us=significant(group.busy_us),
        busy_pct=significant(group.busy_pct),
        gaps=(significant(group.gaps), significant(group.gap_us), significant(group.gap_max_us)),
        syncs=significant(group.syncs),
        copies=(significant(group.copies), round(group.copy_bytes)),
        top_kernels=tuple(
            (short_name(name), significant(count), significant(micros)) for name, count, micros in group.top_kernels
        ),
    )


def device_line(facts: Facts) -> str:
    """The first device and its driver, as the facts step recorded them (nvidia-smi's name, driver, memory)."""
    if not facts.devices:
        return "no device recorded"
    device = facts.devices[0]
    major, minor = device.capability
    smi = facts.nvidia_smi[0].split(", ") if facts.nvidia_smi else []
    driver = f", driver {smi[1]}" if len(smi) > 1 else ""
    return f"{device.name} (sm_{major}{minor}){driver}"


def current[R: (KernelsRecord, SequenceRecord)](
    record: R | None, kind: type[R], step: str, *, run: str, commit: str | None
) -> R:
    """The step's record when this run wrote it of `commit`, the commit the lane's facts name. Otherwise a record
    without measurements, whose outcome says the step wrote none, or why the summary refused the one it found."""
    if record is None:
        return kind(outcome=f"missing: the {step} step wrote no record", tool=None, run=run, commit=commit)
    if record.run != run:
        refusal = f"{REFUSED}: written by run {record.run}, not by this run, {run}"
    elif record.commit != commit:
        refusal = f"{REFUSED}: of commit {record.commit or 'none'}, not of the lane's commit, {commit or 'none'}"
    else:
        return record
    return kind(outcome=refusal, tool=record.tool, run=record.run, commit=record.commit)


def refused(profile: Profile) -> bool:
    """Whether the summary refused a step's record, which fails the summary step."""
    return any(record.outcome.startswith(f"{REFUSED}:") for record in (profile.kernels, profile.sequence))


def merge(kernels: KernelsRecord | None, sequence: SequenceRecord | None, facts: Facts, run: str) -> Profile:
    """The profile's record, the lane's facts followed by each step's record of this run and the facts' commit, or
    why a step has none."""
    commit = facts.commit
    return Profile(
        schema_version=SCHEMA_VERSION,
        run=run,
        commit=commit,
        device=device_line(facts),
        kernels=current(kernels, KernelsRecord, "kernels", run=run, commit=commit),
        sequence=current(sequence, SequenceRecord, "sequence", run=run, commit=commit),
    )


def profile_json(profile: Profile) -> str:
    """The record as JSON with its head, each kernel row and each group of ranges on a line of their own, so a reader
    that cuts long lines still sees every row whole."""
    head = cast("dict[str, object]", json.loads(msgspec.json.encode(profile)))
    kernels = cast("dict[str, object]", head.pop("kernels"))
    sequence = cast("dict[str, object]", head.pop("sequence"))
    rows, groups = kernels.pop("rows"), sequence.pop("groups")
    lines = ["{" + _members(head) + ","]
    lines += [' "kernels": {' + _members(kernels) + ', "rows": [', *_items(rows), " ]},"]
    lines += [' "sequence": {' + _members(sequence) + ', "groups": [', *_items(groups), " ]}", "}"]
    return "\n".join(lines) + "\n"


def _members(fields: dict[str, object]) -> str:
    return json.dumps(fields, ensure_ascii=False, separators=(", ", ": "))[1:-1]


def _items(values: object) -> list[str]:
    listed = cast("list[object]", values) if isinstance(values, list) else []
    encoded = [json.dumps(value, ensure_ascii=False, separators=(", ", ": ")) for value in listed]
    return [f"  {item}," for item in encoded[:-1]] + [f"  {item}" for item in encoded[-1:]]


def _cell(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _joined(values: Sequence[object]) -> str:
    return "/".join(_cell(value) for value in values)


def kernel_tables(rows: Sequence[KernelEntry]) -> list[str]:
    """Two tables of the kernels, where each sits on the roofline and then the resources and stalls that say why."""
    roofline = [
        (
            "| case | kernel | us | DRAM GB/s (% of peak) | SM % | path: T op/s (% of peak) | op/B (ridge) | bound "
            "| % of roofline |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    why = [
        (
            "| case | grid x block | occupancy % theoretical/achieved (limit) | registers | shared B static/dynamic "
            "| local ld/st | bank conflicts % ld/st | L2 hit % | top stalls, % of stalls | other launches, us |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        latency = ", latency" if row.latency_bound else ""
        roofline.append(
            f"| {row.case} | {row.kernel} | {_cell(row.us)} | {_cell(row.dram_gbps)} ({_cell(row.dram_pct)}) "
            f"| {_cell(row.sm_pct)} | {row.path}: {_cell(row.tops)} ({_cell(row.ops_pct)}) "
            f"| {_cell(row.ops_per_byte)} ({_cell(row.ridge)}) | {row.bound}{latency} | {_cell(row.roofline_pct)} |"
        )
        stalls = ", ".join(f"{reason} {_cell(share)}" for reason, share in row.stalls)
        others = ", ".join(f"{name} {_cell(micros)}" for name, micros in row.other_launches) or "-"
        why.append(
            f"| {row.case} | {row.grid} x {row.block} | {_joined(row.occupancy_pct)} ({row.occupancy_limit}) "
            f"| {row.registers} | {_joined(row.shared_bytes)} | {_joined(row.local_ld_st)} "
            f"| {_joined(row.bank_conflict_pct)} | {_cell(row.l2_hit_pct)} | {stalls} | {others} |"
        )
    return [*roofline, "", *why]


def sequence_table(groups: Sequence[GroupEntry]) -> list[str]:
    """One row per group of ranges, then the top kernels of the model's own ranges."""
    lines = [
        (
            "| range | n | kernels fewest/median/most | wall us | GPU busy us (% of wall) | gaps n/us/longest us "
            "| host syncs | copies n/bytes |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {group.range} | {group.n} | {_joined(group.kernels)} | {_cell(group.wall_us)} | {_cell(group.busy_us)} "
        f"({_cell(group.busy_pct)}) | {_joined(group.gaps)} | {_cell(group.syncs)} | {_joined(group.copies)} |"
        for group in groups
    ]
    for group in groups:
        if group.range in {"prefill", "decode"}:
            listed = "; ".join(
                f"{name} x{_cell(count)} {_cell(micros)} us" for name, count, micros in group.top_kernels
            )
            lines += ["", f"Top kernels per {group.range} range by GPU time: {listed}."]
    return lines


def markdown(profile: Profile) -> str:
    """The profile's Markdown, the device and then each step's outcome and, when it profiled, its tables."""
    kernels, sequence = profile.kernels, profile.sequence
    lines = ["# GPU profile", "", f"Commit {_cell(profile.commit)} on {profile.device}, run {profile.run}.", ""]
    lines += ["## Kernels", "", f"Nsight Compute {_cell(kernels.tool)}: {kernels.outcome}."]
    if kernels.outcome == PROFILED and kernels.peaks is not None:
        rates = ", ".join(f"{path} {_cell(rate)}" for path, rate in kernels.peaks.tops.items())
        lines += [
            "",
            f"{_cell(kernels.settings)} {KERNEL_TABLE_UNVERIFIED}.",
            "",
            f"Peaks: DRAM {_cell(kernels.peaks.dram_gbps)} GB/s; T op/s {rates}. {kernels.peaks.source}.",
        ]
        lines += ["", *kernel_tables(kernels.rows)]
    lines += ["", "## Sequence", "", f"Nsight Systems {_cell(sequence.tool)}: {sequence.outcome}."]
    if sequence.outcome == PROFILED:
        outside = (
            f"{_cell(sequence.calls_outside)} of the API calls and {_cell(sequence.activities_outside)} of the GPU "
            "activities ran outside every range."
        )
        lines += ["", f"{_cell(sequence.workload)} {outside}", "", *sequence_table(sequence.groups)]
    return "\n".join(lines) + "\n"
