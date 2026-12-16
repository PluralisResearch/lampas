"""The kernel width gate's verdict over a stage's records: each family and kernel held to its bar, records it cannot
judge refused, and an earlier attempt kept aside by a rerun (WIDTH-1)."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import msgspec
import pytest

from pluralis.testing.profiling import width_gate, width_verdict
from pluralis.testing.profiling.width_records import (
    CONTEXTS,
    EXPERTS,
    KERNELS,
    PROFILED,
    PROFILED_FRAMES,
    TIMED_FRAMES,
    TIMING,
    WIDTHS,
    Box,
    CountedCell,
    Experts,
    FrameKernels,
    Kernels,
    Stage,
    TimedCell,
    Timing,
    stage_file,
)

CONTEXT: Final = 4096
STAGE: Final = Stage(model="deepseek-ai/DeepSeek-V4-Flash-0731", stages=1, index=0, layers=(0, 43))
COMMIT: Final = "a" * 40
OTHER_COMMIT: Final = "b" * 40
BOX: Final = Box(commit=COMMIT, device="NVIDIA RTX PRO 6000", driver="595.91.07", cpu="EPYC", cores=16, torch="2.14")
GEMM: Final = "fp8_gemm_kernel__kernel"
GEMV: Final = "void gemv2T_kernel_val<int, int, float, float, float, float, 128, 16, 4, 4, false, false>"
ROUTED: Final = "void fused_experts::gemm_kernel<(bool)0, (int)256, (int)2>(fused_experts::Params)"
ASSERT: Final = "void at::native::_assert_async_cuda_kernel<bool>(const T1 *, at::native::Msg)"
NS_PER_MS: Final = 1_000_000

type Launched = dict[str, float | tuple[float, ...]]


@dataclass(frozen=True, slots=True, kw_only=True)
class Records:
    """What a case's records hold besides their kernels, the defaults being what measure writes for STAGE: the stage
    they name, K, the commit they ran, the stage and commit the profiled record names, the widths of the timing and
    profiled runs, the timed and profiled frames a cell and the counting run's commit."""

    stage: Stage = STAGE
    draft_length: int = 5
    commit: str = COMMIT
    kernels_stage: Stage | None = None
    kernels_commit: str | None = None
    timed_widths: tuple[int, ...] = WIDTHS
    profiled_widths: tuple[int, ...] = WIDTHS
    timed_frames: int = TIMED_FRAMES
    profiled_frames: int = PROFILED_FRAMES
    experts_commit: str | None = None


AS_MEASURED: Final = Records()


def write(
    folder: Path, kernel_ms: dict[int, Launched], *, picks: dict[int, int] | None = None, held: Records = AS_MEASURED
) -> None:
    """A stage's records as `held` says, over the protocol's grid by default: every cell launches `kernel_ms[1]`'s
    kernels but the cells of `kernel_ms`'s wider widths at C 4,096, which launch theirs, once a frame in each profiled
    frame, at its ms or, given one a frame, each frame's; the timed frames split between 10.0 and 10.2 ms, a 0.2 ms p10
    to p90 spread no bar may read; the counting run's distinct experts are `picks[1]` at every cell but the wider
    widths `picks` names, or no router; and the profiled run's own timing record, never judged."""
    stage = held.stage
    half = held.timed_frames // 2
    cells = tuple(
        TimedCell(
            context=context,
            width=width,
            frame_ms=(10.0,) * half + (10.2,) * (held.timed_frames - half),
            sm_clock_mhz=None,
        )
        for context in CONTEXTS
        for width in held.timed_widths
    )
    box = msgspec.structs.replace(BOX, commit=held.commit)
    timing = Timing(stage=stage, draft_length=held.draft_length, graphs=True, box=box, bindings=(), cells=cells)

    def launched(context: int, width: int) -> Launched:
        return kernel_ms.get(width, kernel_ms[1]) if context == CONTEXT else kernel_ms[1]

    frames = tuple(
        FrameKernels(
            context=context,
            width=width,
            frame=frame,
            kernel_ns={
                name: round((ms[frame] if isinstance(ms, tuple) else ms) * NS_PER_MS)
                for name, ms in launched(context, width).items()
            },
            kernel_count=dict.fromkeys(launched(context, width), 1),
        )
        for context in CONTEXTS
        for width in held.profiled_widths
        for frame in range(held.profiled_frames)
    )
    distinct = picks or {}
    counted = tuple(
        CountedCell(
            context=context,
            width=width,
            calls=14,
            slots=84 * width,
            distinct=distinct.get(width, distinct[1]) if context == CONTEXT else distinct[1],
        )
        for context in CONTEXTS
        for width in WIDTHS
        if distinct
    )
    router = None if picks is None else "moe.route"
    kernels = Kernels(
        stage=held.kernels_stage or stage,
        commit=held.kernels_commit or held.commit,
        tool="2025.3.2",
        frames=frames,
        activities_outside=0,
    )
    records = {
        TIMING: timing,
        PROFILED: timing,
        EXPERTS: Experts(stage=stage, commit=held.experts_commit or held.commit, router=router, cells=counted),
        KERNELS: kernels,
    }
    for kind, record in records.items():
        stage_file(folder, stage.index, kind).write_bytes(msgspec.json.encode(record))


def over(folder: Path) -> list[tuple[str, int]]:
    """Each family, then each kernel, the gate's record holds over its bar, with its width."""
    gate = json.loads((folder / "width-gate.json").read_text())
    families = [(row["family"], row["width"]) for stage in gate["stages"] for row in stage["families"] if row["over"]]
    return families + [(row["kernel"], row["width"]) for stage in gate["stages"] for row in stage["kernels"]]


@pytest.mark.unit
@pytest.mark.assertion("WIDTH-1")
@pytest.mark.parametrize(
    ("kernel_ms", "draft_length", "picks", "expected"),
    [
        ({1: {GEMM: 2.0}, 6: {GEMM: 2.8}}, 5, None, []),
        ({1: {GEMM: 1.0}, 6: {GEMM: 1.8}}, 5, None, [("dense GEMM", 6)]),
        ({1: {GEMM: 0.1}, 6: {GEMM: 0.165}}, 5, None, [("dense GEMM", 6)]),
        ({1: {GEMM: 1.0}, 32: {GEMM: 2.8}}, 5, None, []),
        ({1: {GEMM: 1.0}, 8: {GEMM: 2.0}}, 5, None, []),
        ({1: {GEMM: 1.0}, 8: {GEMM: 2.0}}, 7, None, [("dense GEMM", 8)]),
        ({1: {GEMM: 1.0}, 6: {GEMM: 2.0}}, 3, None, [("dense GEMM", 6)]),
        ({1: {ROUTED: 0.83}, 6: {ROUTED: 2.89}}, 5, {1: 84, 6: 318}, []),
        ({1: {ROUTED: 0.83}, 6: {ROUTED: 3.32}}, 5, {1: 84, 6: 168}, [("routed experts", 6)]),
        ({1: {ROUTED: 0.83}, 32: {ROUTED: 2.0}}, 5, {1: 84, 32: 92}, []),
        ({1: {ROUTED: 0.83}, 6: {ROUTED: 1.5}}, 5, {1: 84, 6: 109}, []),
        ({1: {GEMM: 1.0}, 6: {GEMM: 1.0, ASSERT: 0.5}}, 5, None, [("checks in graphs", 6)]),
        ({1: {GEMM: 3.5, GEMV: 0.144}, 6: {GEMM: 3.6, GEMV: 1.178}}, 5, None, [(GEMV, 6)]),
        ({1: {GEMM: 1.0}, 6: {GEMM: (3.0, 1.4, 1.4, 1.4, 1.0)}}, 5, None, []),
        ({1: {GEMM: 1.0}, 6: {GEMM: (1.6, 1.6, 1.0, 1.6, 1.6)}}, 5, None, [("dense GEMM", 6)]),
    ],
    ids=[
        "flat-family-at-1.4-times-under-the-verify-bar",
        "flat-family-past-the-verify-bar",
        "a-small-family-past-its-bar-by-0.015-ms",
        "chunk-width-allows-3-times",
        "width-past-6-and-k-plus-1-is-a-chunk",
        "width-within-k-plus-1-is-a-verify-frame",
        "width-6-is-a-verify-frame-at-any-k",
        "routed-experts-following-their-bytes",
        "routed-experts-past-1.5-times-their-bytes",
        "routed-bytes-under-1.2-times-held-as-flat",
        "routed-bytes-at-1.3-times-held-to-their-growth",
        "a-family-that-appears-with-the-rows",
        "a-per-row-kernel-inside-a-flat-family",
        "the-median-of-five-frames-under-one-slow-one",
        "the-median-past-its-bar-over-one-fast-frame",
    ],
)
def test_a_family_or_kernel_past_its_bar_fails_the_gate(tmp_path, capsys, kernel_ms, draft_length, picks, expected):
    """Each case one family at W = 1 and one wider W at 4,096 cached positions, worked by hand: 2.8 ms of a 2.0 ms GEMM
    is under its 1.5 times; 1.8 of 1.0 is past it, and so is 0.165 of 0.1, 0.015 ms past, inside the timed frames' 0.2
    ms spread; 2.8 of 1.0 at W 32 is under the chunks' 3 times; 2.0 of 1.0 at W 8 passes as a chunk at K = 5, fails as
    a verify frame at K = 7, and at W 6 fails at K = 3, where width 6 still holds the verify bar; the routed GEMM's
    2.89 of 0.83 ms over 84 to 318 experts is 3.5 times against 1.5 x 3.79; its 3.32 over 84 to 168 is 4 times against
    1.5 x 2; its 2.0 at W 32 over 84 to 92 experts, 1.10 times, is 2.41 times against the flat chunk bar of 3, not
    1.5 x 1.10; its 1.5 at W 6 over 84 to 109, 1.30 times, is 1.81 times against 1.5 x 1.30 = 1.95, not the flat 1.5;
    an assert that appears at W 6 is held to 0 ms; a GEMV going 0.144 to 1.178 ms, 8.2 times, fails inside a dense
    GEMM family that grows 1.31 times; five frames at W 6 of 3.0, 1.4, 1.4, 1.4 and 1.0 ms have a median of 1.4,
    under 1.5 times, where their mean or first frame is past it; and five of 1.6, 1.6, 1.0, 1.6 and 1.6 have a median
    of 1.6, past it, where their fastest frame and their mean are under it. A gate that adds the frame spread or any
    noise to a bar, ignores the bytes or their 1.2 line, K or width 6, holds a family absent at one row to nothing,
    judges only families, or reads frames other than by their median fails a case, and each one over its bar prints
    one line."""
    write(tmp_path, kernel_ms, picks=picks, held=Records(draft_length=draft_length))
    status = width_gate.main(["judge", str(tmp_path)])
    printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("failed: ")]
    expected_status = width_verdict.EXIT_OVER if expected else width_verdict.EXIT_PASSED
    assert (status, over(tmp_path), len(printed)) == (expected_status, expected, len(expected))


OTHER_STAGE: Final = Stage(model=STAGE.model, stages=3, index=1, layers=(14, 28))
TWO: Final = (
    Stage(model=STAGE.model, stages=2, index=0, layers=(0, 22)),
    Stage(model=STAGE.model, stages=2, index=1, layers=(22, 43)),
)
THREE: Final = (
    Stage(model=STAGE.model, stages=3, index=0, layers=(0, 14)),
    Stage(model=STAGE.model, stages=3, index=1, layers=(14, 28)),
    Stage(model=STAGE.model, stages=3, index=2, layers=(28, 43)),
)


@pytest.mark.unit
@pytest.mark.assertion("WIDTH-1")
@pytest.mark.parametrize(
    ("kernel_ms", "stages", "judged"),
    [
        ({1: {GEMM: 1.0}}, (Records(kernels_stage=OTHER_STAGE),), "."),
        ({1: {ROUTED: 0.83}}, (AS_MEASURED,), "."),
        ({1: {GEMM: 1.0}}, (Records(experts_commit=OTHER_COMMIT),), "."),
        ({1: {GEMM: 1.0}}, (Records(kernels_commit=OTHER_COMMIT),), "."),
        ({1: {GEMM: 1.0}}, (Records(stage=TWO[0]), Records(stage=TWO[1], commit=OTHER_COMMIT)), "."),
        ({1: {GEMM: 1.0}}, (Records(stage=TWO[0]), Records(stage=TWO[1], draft_length=7)), "."),
        ({1: {GEMM: 1.0}}, (Records(timed_widths=(1, 6)),), "."),
        ({1: {GEMM: 1.0}}, (Records(profiled_widths=(1, 2, 4, 8, 16, 32)),), "."),
        ({1: {GEMM: 1.0}}, (Records(timed_frames=4),), "."),
        ({1: {GEMM: 1.0}}, (Records(profiled_frames=4),), "."),
        ({1: {GEMM: 1.0}}, (Records(stage=THREE[0]), Records(stage=THREE[1])), "."),
        ({1: {GEMM: 1.0}}, (Records(stage=THREE[0]), Records(stage=THREE[2])), "."),
        ({1: {GEMM: 1.0}}, (Records(stage=THREE[1]), Records(stage=THREE[2])), "."),
        ({1: {GEMM: 1.0}}, (AS_MEASURED,), "not-copied-home"),
    ],
    ids=[
        "profiled-record-of-another-stage",
        "routed-experts-without-counted-picks",
        "counting-record-of-another-commit",
        "profiled-record-of-another-commit",
        "stages-of-two-commits",
        "stages-of-two-ks",
        "timing-run-short-of-the-grid",
        "a-cell-without-profiled-frames",
        "too-few-timed-frames",
        "too-few-profiled-frames",
        "a-cut-without-its-tail",
        "a-cut-without-its-body",
        "a-cut-without-its-head",
        "a-folder-not-copied-home",
    ],
)
def test_records_the_gate_cannot_judge_are_refused_and_change_nothing(tmp_path, capsys, kernel_ms, stages, judged):
    """Over a folder an earlier judge left a verdict in, the gate refuses with EXIT_REFUSED and leaves that verdict as
    it was: a profiled record of stage 1 beside stage 0's timing, which would judge one stage's kernels against
    another's frames; routed experts' kernels with no picks counted, which would hold them to flat bytes; a counting or
    a profiled record of another commit; a head and a tail measured at two commits, or at K = 5 and K = 7, which hold
    W 8 to different bars; a timing run of widths 1 and 6 alone, short of the protocol's grid; a timed cell with no
    profiled frame; 4 timed frames a cell, under 20, or 4 profiled ones, under 5; a three-stage cut missing only its
    tail, only its body or only its head; and a folder that isn't there. Each would otherwise pass, crash, or remove a
    verdict the folder's records still support."""
    verdicts = {name: f"{name} of an earlier judge\n" for name in ("width-gate.json", "width-gate.md")}
    for name, text in verdicts.items():
        (tmp_path / name).write_text(text)
    for held in stages:
        write(tmp_path, kernel_ms, held=held)
    status = width_gate.main(["judge", str(tmp_path / judged)])
    left = {path.name: path.read_text() for path in tmp_path.glob("width-gate.*")}
    refused = capsys.readouterr().out.startswith("refused: ")
    assert (status, refused, left) == (width_verdict.EXIT_REFUSED, True, verdicts)


@pytest.mark.unit
@pytest.mark.assertion("WIDTH-1")
def test_measure_keeps_each_earlier_attempt_and_its_verdict_aside(tmp_path):
    """Measuring stage 0 twice into a folder that holds stage 0's records and the verdict that judged them moves them,
    byte for byte, into `stage-0-attempt-1`, and the next attempt's into `stage-0-attempt-2`, before anything runs
    (here Nsight Systems is missing, exit 12): a rerun that removed or overwrote them would lose a failing attempt's
    evidence, and one that left them in place would be judged as the new attempt."""
    stage = ["--model", STAGE.model, "--stages", "1", "--stage", "0", "--draft-length", "5"]
    command = ["measure", *stage, "--tokens", str(tmp_path / "tokens.json"), "--out", str(tmp_path)]
    earlier: list[tuple[int, bytes, str]] = []
    for commit in (COMMIT, OTHER_COMMIT):
        write(tmp_path, {1: {GEMM: 1.0}}, held=Records(commit=commit))
        (tmp_path / "width-gate.md").write_text(f"verdict at {commit}\n")
        record = stage_file(tmp_path, 0, TIMING).read_bytes()
        status = width_gate.main([*command, "--nsys", str(tmp_path / "no-nsys")])
        earlier.append((status, record, f"verdict at {commit}\n"))
    kept = [tmp_path / f"stage-0-attempt-{number}" for number in (1, 2)]
    found = [
        (12, stage_file(folder, 0, TIMING).read_bytes(), (folder / "width-gate.md").read_text()) for folder in kept
    ]
    left = sorted(path.name for path in tmp_path.iterdir() if path.is_file())
    assert (found, left) == (earlier, [])
