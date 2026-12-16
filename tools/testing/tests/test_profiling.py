"""The gpu lane profile's parsers on exports in the tools' recorded formats and its record (PROFILE-1 to PROFILE-3).

The sequence's exports are `nsys stats` 2025.3.2 CSVs of the tiny model on an RTX 5090, recorded by `tools/check gpu
--profile` and cut to four of the workload's ranges. They are three decode positions, the first holding a CUB
reduction inside CCCL's own range, and the fp8 GEMM case's range with its first two calls. Each range keeps its first
calls, its last copy and synchronisation, and the activities those calls launched, and one launch before every range
stays too. Every expected value is worked out by hand from the rows, in the comments beside it. The malformed exports
are the recorded ones with one line or one column taken out.

No rented box has yet given Nsight Compute the performance counters, so its pair of raw-page exports is built, not
recorded. Their columns, units row, quoting and number format follow ncu 2025.3.1's export of NVIDIA's sample report,
and each metric's unit is ncu 2025.3.1's for gb202. They hold two of the workload's NVTX ranges on an RTX 5090 at base
clocks, the sparse attention at 128 rows and act_quant at one row, each a torch fill and then the case's kernel, and
act_quant's fill outlasts its kernel.
"""

import csv
import io
import json
import re
from pathlib import Path

import msgspec
import pytest

from pluralis.testing.profiling.kernels import RawPageError, kernel_rows, peaks, read_raw
from pluralis.testing.profiling.summary import (
    KERNEL_TABLE_UNVERIFIED,
    Facts,
    KernelsRecord,
    SequenceRecord,
    group_entry,
    kernel_entry,
    markdown,
    merge,
    peaks_entry,
    profile_json,
)
from pluralis.testing.profiling.timeline import TraceError, read_timeline, summarize

DATA = Path(__file__).parent / "data"
GPU = (DATA / "nsys_cuda_gpu_trace.csv").read_text(encoding="utf-8")
API = (DATA / "nsys_cuda_api_trace.csv").read_text(encoding="utf-8")
NVTX = (DATA / "nsys_nvtx_pushpop_trace.csv").read_text(encoding="utf-8")
NCU_PLAIN = (DATA / "ncu_raw.csv").read_text(encoding="utf-8")
NCU_BY_RANGE = (DATA / "ncu_raw_by_range.csv").read_text(encoding="utf-8")
# units: the device's peaks, the same in every result. DRAM 128 B/cycle at 14 GHz is 1,792 GB/s; at the SM's 2.01 GHz
# base clock bf16>fp32's 87,040 op/cycle is 174.9504 T op/s and FP32's 2 x 21,760 FFMA/cycle is 87.4752 T op/s
SPARSE_ROW = {
    "case": "sparse_attn-rows-128",
    "kernel": "sparse_attn_sm120_kernel__kernel",
    "grid_blocks": 512,
    "block_threads": 256,
    "duration_us": pytest.approx(230.0),
    # units: B and B/s. 9,895,936 read and 8,388,608 written, 18,284,544 in 230 us, is 79.498 GB/s
    "dram_read_bytes": 9_895_936,
    "dram_write_bytes": 8_388_608,
    "dram_bytes_per_s": pytest.approx(79_498_017_391.3),
    # units: op. 10,737,418,240 bf16 tensor ops in 230 us is 46.684 T op/s, 26.684% of 174.9504
    "path": "src_bf16_dst_fp32",
    "ops": pytest.approx(10_737_418_240),
    "ops_per_s": pytest.approx(46_684_427_130_434.8),
    "ops_pct": pytest.approx(26.684379),
    # units: op/B. 10,737,418,240 / 18,284,544 is 587.240, over the ridge 174.9504 / 1.792 = 97.6286, so the kernel is
    # compute-bound and its distance is its share of the tensor peak
    "intensity": pytest.approx(587.24014),
    "ridge": pytest.approx(97.628571),
    "bound": "compute",
    "roofline_pct": pytest.approx(26.684379),
    # units: %. SM 64.2 and memory 41.3 of their peaks, so not both under 60
    "latency_bound": False,
    "occupancy_theoretical_pct": pytest.approx(16.67),
    "occupancy_achieved_pct": pytest.approx(16.1),
    # why: registers and shared memory each allow one block of eight warps an SM, so both name the limit
    "occupancy_limit": "registers+shared_mem",
    "registers_per_thread": 168,
    "shared_static_bytes": 0,
    "shared_dynamic_bytes": 83_968,
    "local_loads": 384,
    "local_stores": 128,
    # units: %. 524,288 of 1,572,864 load wavefronts and 32,768 of 163,840 store wavefronts conflict
    "shared_load_conflict_pct": pytest.approx(33.333333),
    "shared_store_conflict_pct": pytest.approx(20.0),
    "l2_hit_pct": pytest.approx(41.5),
    # units: %. 6, 2 and 1 of 10 stall cycles an issued instruction
    "stalls": (
        ("long_scoreboard", pytest.approx(60.0)),
        ("barrier", pytest.approx(20.0)),
        ("short_scoreboard", pytest.approx(10.0)),
    ),
    "other_launches": (("fill", pytest.approx(6.2)),),
}
ACT_QUANT_ROW = {
    "case": "act_quant-rows-1",
    # why: the kernel ran 1.5 us and its fill 1.8 us, so the case's longest launch is the fill
    "kernel": "act_quant_kernel__kernel",
    "grid_blocks": 32,
    "block_threads": 128,
    "duration_us": pytest.approx(1.5),
    # units: B and B/s. 8,192 read and 4,128 written, 12,320 in 1.5 us, is 8.2133 GB/s
    "dram_read_bytes": 8_192,
    "dram_write_bytes": 4_128,
    "dram_bytes_per_s": pytest.approx(8_213_333_333.33),
    # units: op. No tensor path ran, so FP32's 2 x 1,024 FFMA + 2,048 FADD + 4,096 FMUL is 8,192 ops, 5.4613 G op/s in
    # 1.5 us and 0.0062433% of 87.4752 T op/s
    "path": "fp32",
    "ops": pytest.approx(8_192),
    "ops_per_s": pytest.approx(5_461_333_333.33),
    "ops_pct": pytest.approx(0.0062432933),
    # units: op/B. 8,192 / 12,320 is 0.664935, under the ridge 87.4752 / 1.792 = 48.8143, so the kernel is
    # memory-bound and its distance is its DRAM share, 8.2133 of 1,792 GB/s
    "intensity": pytest.approx(0.66493506),
    "ridge": pytest.approx(48.814286),
    "bound": "memory",
    "roofline_pct": pytest.approx(0.45833333),
    # units: %. SM 2.1 and memory 3.4 of their peaks, both under 60
    "latency_bound": True,
    "occupancy_theoretical_pct": pytest.approx(100.0),
    "occupancy_achieved_pct": pytest.approx(8.2),
    # why: 12 blocks of four warps fill the SM's 48 warps before registers (16), blocks or barriers (24) or shared
    # memory (98) would stop them
    "occupancy_limit": "warps",
    "registers_per_thread": 32,
    "shared_static_bytes": 1_024,
    "shared_dynamic_bytes": 0,
    "local_loads": 0,
    "local_stores": 0,
    # units: %. none of 64 load wavefronts and 8 of 40 store wavefronts conflict
    "shared_load_conflict_pct": pytest.approx(0.0),
    "shared_store_conflict_pct": pytest.approx(20.0),
    "l2_hit_pct": pytest.approx(50.0),
    # units: %. 4, 0.5 and 0.5 of 5 stall cycles an issued instruction; the tie goes by name
    "stalls": (
        ("long_scoreboard", pytest.approx(80.0)),
        ("barrier", pytest.approx(10.0)),
        ("wait", pytest.approx(10.0)),
    ),
    "other_launches": (("fill", pytest.approx(1.8)),),
}
PROFILED_KERNELS = KernelsRecord(
    outcome="profiled",
    tool="2025.3.1.0",
    run="r1",
    commit="3ea818f",
    settings="One launch per case.",
    peaks=peaks_entry(peaks(read_raw(NCU_PLAIN)[0])),
    rows=tuple(kernel_entry(row) for row in kernel_rows(NCU_PLAIN, NCU_BY_RANGE)),
)
REFUSED_KERNELS = KernelsRecord(
    outcome="not run: performance counters not permitted", tool="2025.3.1.0", run="r1", commit="3ea818f"
)


def without_line(text: str, needle: str) -> str:
    """The export without the line holding `needle`."""
    return "".join(line for line in text.splitlines(keepends=True) if needle not in line)


def without_column(text: str, column: str) -> str:
    """The export without the column named `column`, its unit aside."""
    rows = list(csv.reader(io.StringIO(text)))
    index = [header.split(" (")[0] for header in rows[0]].index(column)
    sink = io.StringIO()
    csv.writer(sink, lineterminator="\n").writerows([*row[:index], *row[index + 1 :]] for row in rows)
    return sink.getvalue()


FILL_LONG = (
    "void at::native::vectorized_elementwise_kernel<(int)2, at::native::FillFunctor<long>, std::array<char *, "
    "(unsigned long)1>, (bool)0>(int, T2, T3)"
)


@pytest.mark.unit
@pytest.mark.assertion("PROFILE-2")
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        pytest.param(
            "decode:20",
            # units: ns. Wall 589092315 - 563431492; a fill [563456256 +704), an 8 B copy in [563462560 +288),
            # CUB's reduction [565177611 +1024) launched inside CCCL's range, and the logits' 2,048 B copy out
            # [589081288 +384). Busy 704 + 288 + 1024 + 384, gaps 5600, 1714763 and 23902653, two stream syncs
            (25_660_823, 2, 2_400, 3, 25_623_016, 23_902_653, 2, {"Host-to-Device": 8, "Device-to-Host": 2_048}),
            id="a-decode-position-whose-library-range-kernel-counts-in-it",
        ),
        pytest.param(
            "decode:21",
            # units: ns. Wall 614790217 - 589093768; a fill [589119048 +736), an 8 B copy in [589126504 +256), the
            # logits out [614779183 +384). Busy 1376, gaps 6720 and 25652423
            (25_696_449, 1, 1_376, 2, 25_659_143, 25_652_423, 2, {"Host-to-Device": 8, "Device-to-Host": 2_048}),
            id="a-decode-position",
        ),
        pytest.param(
            "decode:22",
            # units: ns. Wall 640540267 - 614791660; a fill [614815727 +704), an 8 B copy in [614822095 +288), the
            # logits out [640528886 +384). Busy 1376, gaps 5664 and 25706503
            (25_748_607, 1, 1_376, 2, 25_712_167, 25_706_503, 2, {"Host-to-Device": 8, "Device-to-Host": 2_048}),
            id="a-later-decode-position",
        ),
        pytest.param(
            "fp8_gemm-rows-1",
            # units: ns. Wall 1309979389 - 1309723527; fill [1309736926 +640), GEMM [1309756222 +18080), fill
            # [1309775550 +640), GEMM [1309778654 +17951). Busy 37311, gaps 18656, 1248 and 2464, one device sync
            (255_862, 4, 37_311, 3, 22_368, 18_656, 1, {}),
            id="a-kernel-case-whose-fills-count-as-kernels",
        ),
    ],
)
def test_each_range_counts_what_its_own_calls_launched(name, expected):
    """A range holds the activities its API calls launched, joined by correlation id, including a kernel CUB launched
    inside CCCL's own nested range, and nothing launched before it. From them come its wall time, its kernels, the
    union of the GPU's activities, the idle gaps between them, its synchronising calls and its copies' bytes by
    direction. Counting a kernel in the library's range it was launched from, or a launch from before every range, or
    a copy or a non-blocking call as a synchronisation, changes a number."""
    totals = {total.name: total for total in read_timeline(GPU, API, NVTX).ranges}
    total = totals[name]
    counted = (
        total.wall_ns,
        total.kernels,
        total.busy_ns,
        total.gaps,
        total.gap_ns,
        total.gap_max_ns,
        total.syncs,
        dict(total.copy_bytes),
    )
    assert list(totals) == ["decode:20", "decode:21", "decode:22", "fp8_gemm-rows-1"]
    assert counted == expected


@pytest.mark.unit
@pytest.mark.assertion("PROFILE-2")
def test_ranges_group_by_the_name_before_the_colon_with_medians_and_top_kernels():
    """The three decode positions make one group of medians (wall, busy, gaps, syncs and copies) with the fewest and
    most kernels and the busy share over their summed wall times, and its kernels by GPU time per position; the case
    is a group of its own. A group keyed by the whole name, a mean in place of the median, or a busy share of the
    summed shares, changes a number."""
    decode, case = summarize(read_timeline(GPU, API, NVTX).ranges)
    assert (decode.name, decode.instances, decode.kernels_min, decode.kernels_median, decode.kernels_max) == (
        "decode",
        3,
        1,
        1,
        2,
    )
    # units: ns. The medians of 25660823, 25696449 and 25748607 wall, of 2400, 1376 and 1376 busy, of 3, 2 and 2 gaps
    # summing 25623016, 25659143 and 25712167 ns, the longest gap 25706503, and 2,056 copied bytes each
    assert (decode.wall_us, decode.busy_us, decode.gaps, decode.gap_us) == pytest.approx(
        (25_696.449, 1.376, 2, 25_659.143), rel=1e-9
    )
    assert (decode.gap_max_us, decode.syncs, decode.copies, decode.copy_bytes) == pytest.approx(
        (25_706.503, 2, 2, 2_056), rel=1e-9
    )
    # units: ns. 5152 busy of 77105879 summed wall
    assert decode.busy_pct == pytest.approx(0.006681721, rel=1e-6)
    # units: ns. The fills 704 + 736 + 704 over three positions, then CUB's 1024 once
    assert decode.top_kernels[0] == pytest.approx((FILL_LONG, 1.0, 0.714667), rel=1e-6)
    assert decode.top_kernels[1][1:] == pytest.approx((1 / 3, 0.341333), rel=1e-6)
    # units: ns. The case alone, 37311 of 255862 wall busy, its two GEMMs 18080 + 17951
    assert (case.name, case.instances, case.busy_pct) == ("fp8_gemm-rows-1", 1, pytest.approx(14.58247, rel=1e-6))
    assert case.top_kernels[0] == pytest.approx(("fp8_gemm_kernel__kernel", 2.0, 36.031), rel=1e-9)


@pytest.mark.unit
@pytest.mark.assertion("PROFILE-2")
def test_calls_and_activities_outside_every_range_are_counted():
    """The launch before every range, cudaLaunchKernel 130857 at 35267134 ns, and the fill it launched at 35281314 ns
    count as one call and one activity outside every range; every other call starts inside a range. A parser that
    drops them hides what ran outside the workload's ranges, and one that refuses them fails every real export (the
    first rental's held 109 such calls and 54 such activities)."""
    timeline = read_timeline(GPU, API, NVTX)
    assert (timeline.calls_outside, timeline.activities_outside) == (1, 1)


@pytest.mark.unit
@pytest.mark.assertion("PROFILE-2")
@pytest.mark.parametrize(
    ("gpu", "api", "nvtx", "refusal"),
    [
        pytest.param(
            GPU,
            without_line(API, ",741784,"),
            NVTX,
            "nsys stats cuda_api_trace: no call has correlation id 741784",
            id="an-activity-whose-call-the-export-lost",
        ),
        pytest.param(
            without_column(GPU, "Name"), API, NVTX, "nsys stats cuda_gpu_trace: no 'Name' column", id="no-kernel-names"
        ),
        pytest.param(
            GPU, without_column(API, "Tid"), NVTX, "nsys stats cuda_api_trace: no 'Tid' column", id="no-threads"
        ),
        pytest.param(
            GPU, API, without_column(NVTX, "End"), "nsys stats nvtx_pushpop_trace: no 'End' column", id="no-range-ends"
        ),
        pytest.param("", API, NVTX, "nsys stats cuda_gpu_trace: no header row", id="an-empty-export"),
        # why: the recorded GPU trace is a header and 15 rows, so the row added is line 17, under 21 columns
        pytest.param(
            GPU + "1309980000,640\n",
            API,
            NVTX,
            "nsys stats cuda_gpu_trace: line 17 has 2 cells under 21 columns",
            id="a-cut-row",
        ),
    ],
)
def test_an_export_missing_what_attribution_needs_is_refused_by_name(gpu, api, nvtx, refusal):
    """An export that lost an activity's API call, a column the attribution reads, its header or part of a row is
    refused with the report and what is missing named. Read on, it would drop CUB's reduction from decode:20, or turn
    every kernel's name into an empty string, and still report the sequence as profiled."""
    with pytest.raises(TraceError, match=re.escape(refusal)):
        read_timeline(gpu, api, nvtx)


@pytest.mark.unit
@pytest.mark.assertion("PROFILE-3")
@pytest.mark.parametrize(
    ("kernels", "kernel_lines"),
    [
        pytest.param(PROFILED_KERNELS, 2, id="profiled"),
        pytest.param(REFUSED_KERNELS, 0, id="refused"),
        pytest.param(None, 0, id="no-kernels-record"),
    ],
)
def test_the_profile_json_holds_the_whole_record_with_each_row_on_its_own_line(kernels, kernel_lines):
    """profile.json decodes to the record msgspec encodes, with each kernel row and each group of ranges on a line of
    its own. A missing comma or bracket makes the file unreadable to every reader of the summary, and a row spread over
    many lines or run into one long line is cut or buried by a reader that reads lines."""
    groups = tuple(group_entry(group) for group in summarize(read_timeline(GPU, API, NVTX).ranges))
    sequence = SequenceRecord(
        outcome="profiled",
        tool="2025.3.2.474-253236389321v0",
        run="r1",
        commit="3ea818f",
        workload="the sequence",
        groups=groups,
        calls_outside=1,
        activities_outside=1,
    )
    profile = merge(kernels, sequence, Facts(commit="3ea818f"), "r1")
    text = profile_json(profile)
    assert json.loads(text) == json.loads(msgspec.json.encode(profile))
    assert [line.startswith('  {"case": ') for line in text.splitlines()].count(True) == kernel_lines
    assert [line.startswith('  {"range": ') for line in text.splitlines()].count(True) == len(groups)


@pytest.mark.unit
@pytest.mark.assertion("PROFILE-1")
@pytest.mark.parametrize(
    ("index", "expected"),
    [
        pytest.param(0, SPARSE_ROW, id="sparse-attention-at-128-rows-compute-bound"),
        pytest.param(1, ACT_QUANT_ROW, id="act-quant-at-one-row-memory-and-latency-bound"),
    ],
)
def test_each_case_row_is_its_own_kernel_placed_on_the_roofline(index, expected):
    """Each case's row, in the order the cases launched, is its own kernel, the longest launch in the case's NVTX range
    that is not torch's fill, with the fill beside it. From the kernel's metrics come its DRAM and operation rates
    against the device's peaks, its bound by the ridge point and its distance from the roofline, the latency flag,
    occupancy and its limiter, its resources, the bank-conflict shares and the top stalls. A row taken from the wrong
    range or from the fill, or built on a wrong unit, peak or formula, changes a value."""
    rows = kernel_rows(NCU_PLAIN, NCU_BY_RANGE)
    assert [row.case for row in rows] == ["sparse_attn-rows-128", "act_quant-rows-1"]
    assert {name: getattr(rows[index], name) for name in expected} == expected


@pytest.mark.unit
@pytest.mark.assertion("PROFILE-1")
def test_the_peaks_are_each_units_peak_per_cycle_at_its_clock():
    """The record's peaks are each unit's peak per cycle times its clock during the profile, to three significant
    figures. DRAM's 128 B/cycle at 14 GHz is 1,792 GB/s, and at the SM's 2.01 GHz each tensor path's op/cycle (87,040
    for bf16>fp32, 174.95 T op/s) and FP32's two operations an FFMA (2 x 21,760, 87.475 T op/s). A peak on the wrong
    clock, or an FMA counted once, moves every share of peak in the table."""
    entry = peaks_entry(peaks(read_raw(NCU_PLAIN)[0]))
    assert entry.dram_gbps == 1790.0
    assert entry.tops == {
        "bf16>fp32": 175.0,
        "fp16>fp32": 175.0,
        "fp16>fp16": 350.0,
        "tf32>fp32": 87.5,
        "fp8>fp32": 350.0,
        "fp8>fp16": 700.0,
        "fp4>fp32": 700.0,
        "fp4/fp6>fp32": 350.0,
        "fp32": 87.5,
    }


@pytest.mark.unit
@pytest.mark.assertion("PROFILE-1")
@pytest.mark.parametrize(
    ("renamed", "refusal"),
    [
        pytest.param(
            NCU_BY_RANGE.replace(
                '"3","4242","python3.12","127.0.0.1","act_quant-rows-1"',
                '"3","4242","python3.12","127.0.0.1","act_quant_kernel__kernel"',
            ),
            "result 3, 'act_quant_kernel__kernel', was launched in no NVTX range",
            id="a-launch-in-no-range",
        ),
        pytest.param(
            without_line(NCU_BY_RANGE, '"3","4242"'),
            "the renamed export and the plain one hold different results",
            id="a-result-missing-from-the-renamed-export",
        ),
    ],
)
def test_a_launch_no_range_places_is_refused_by_name(renamed, refusal):
    """A launch in no NVTX range, which the renamed export leaves under its kernel's name, and a renamed export that
    lacks a result are refused by name, so no launch is reported under a case it did not run in."""
    with pytest.raises(RawPageError, match=re.escape(refusal)):
        kernel_rows(NCU_PLAIN, renamed)


@pytest.mark.unit
@pytest.mark.assertion("PROFILE-1")
@pytest.mark.parametrize(
    ("kernels", "shown"),
    [pytest.param(PROFILED_KERNELS, True, id="profiled"), pytest.param(REFUSED_KERNELS, False, id="refused")],
)
def test_profile_md_calls_the_kernel_table_unverified_whenever_it_shows_one(kernels, shown):
    """profile.md says the kernel table is checked only against an export built from NVIDIA's format whenever it shows
    the table's rows, and says neither when the step was refused. A page without the statement presents numbers no
    real export has confirmed as measured."""
    page = markdown(merge(kernels, None, Facts(commit="3ea818f"), "r1"))
    assert (KERNEL_TABLE_UNVERIFIED in page, "| sparse_attn-rows-128 |" in page, "| act_quant-rows-1 |" in page) == (
        shown,
        shown,
        shown,
    )
