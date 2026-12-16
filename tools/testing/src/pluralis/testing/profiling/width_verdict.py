"""The kernel width gate's verdict over the records `width_gate measure` writes: whether every kernel family of a real
stage stays flat in rows (the standing decision "kernels stay flat in rows" and the first launch's benchmark protocol,
its "Kernel width gate"). A decode step is bound by memory bandwidth, so a kernel's time follows the bytes it reads.

`judge` reads the three records of each stage in each folder given and decides, run as

    python -m pluralis.testing.profiling.width_gate judge DIR [DIR ...]

Each kernel goes to the first family of FAMILIES whose pattern its name matches. Per stage, context C and width W, a
family's time is the median over the profiled frames of its kernels' summed GPU time, and its growth is that time over
the same family's at W = 1 and the same C. The routed experts' bytes grow with the distinct experts the frame's rows
pick, summed over the stage's routed layers, since every routed layer's expert holds the same bytes; every other
family reads its weights and the cache once a frame, so its bytes stay flat. The bars, from the protocol: a family
whose bytes grow at least BYTES_GROWING times may grow in time up to 1.5 times its bytes' growth; any other family up
to 1.5 times up to width 6 and at every verify width, W up to K + 1, and up to 3 times past them, the prompt chunks;
at K = 5 those are phase5's bars of 1.5 at W 6 and 3 at W 32. A family past its bar's time fails; one absent at W = 1
is held to 0 ms. A kernel the stage launches at W = 1 is held to its family's bar on its own, so a per-row kernel
inside a family that stays within its bar fails all the same; a kernel absent at W = 1 is its family's to judge, since
a library may pick another kernel for another row count. It writes `width-gate.json` and `width-gate.md` into the
first folder in place of an earlier judge's, and prints the Markdown, then one line for each family or kernel over its
bar. It exits 0 when none is over its bar, EXIT_OVER when one is, and EXIT_REFUSED, changing no folder, when it refused
the records: a folder that isn't there; a missing or unreadable record; records of different stages or commits; a cut
whose head, tail or (past two stages) body is
missing, or whose stages ran different K; a stage short of the protocol's grid or frames; or routed experts' kernels
without counted picks.

Precedent: phase5's V4 Flash run, whose preregistration set these bars and whose tables classified kernels by name the
same way, and Nsight Systems' per-range kernel summaries. Changed: the stage is the plugin's own (`widths`), the
verdict is code, and the profiled frames sit in one range each. Left out: each width's bytes floor, which needs a
stage's non-routed bytes and an expert's, which no plugin declares and the verdict doesn't read; Nsight Compute's bound
per kernel at widths 1, K + 1 and 32, which no bar reads (`tools/check gpu --profile` profiles KERNEL-1's kernel cases,
not a stage at these widths); and any comparison of a verify row's bits with its decode row's, which the standing
decision against bit identity rules out.
"""

import re
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli.durable import flushed, replaced
from pluralis.testing.profiling.width_records import (
    CONTEXTS,
    EXPERTS,
    KERNELS,
    PROFILED_FRAMES,
    TIMED_FRAMES,
    TIMING,
    WIDTHS,
    Box,
    Experts,
    FrameKernels,
    Kernels,
    Stage,
    Timing,
    stage_file,
)

GATE: Final = "width-gate"
# why: statuses no Python failure exits with (1 is an uncaught exception, 2 argparse's usage error), so a caller tells
# a verdict from a crash; Nsight Systems' absence keeps nsight's 12
EXIT_PASSED, EXIT_OVER, EXIT_REFUSED, EXIT_FAILED = 0, 3, 4, 5
# why: the protocol's bars, the growth from one row a family may show at the verify widths and at the prompt chunks
VERIFY_BAR: Final = 1.5
CHUNK_BAR: Final = 3.0
# why: the protocol holds width 6 to the verify bar at every K; past it the verify bar holds each verify frame, K + 1
VERIFY_WIDTH: Final = 6
# why: the protocol's line between a family whose bytes grow with the rows and one whose bytes stay flat
BYTES_GROWING: Final = 1.2
_MS_PER_NS: Final = 1e-6
_GRID: Final[frozenset[tuple[int, int]]] = frozenset(product(CONTEXTS, WIDTHS))

type Cell = tuple[int, int]
type Times = dict[Cell, dict[str, tuple[float, float]]]


class FamilyCell(msgspec.Struct, frozen=True, kw_only=True):
    """One family at one context and width: its median GPU time a frame in ms and launches a frame, its growth from
    W = 1 (none when absent there) and its bytes' growth, the growth its bar allows, how far past that bar it is in
    ms, and whether it is over its bar. At W = 1 the growths are 1 and nothing is allowed or over."""

    family: str
    context: int
    width: int
    kernel_ms: float
    launches: float
    time_growth: float | None
    bytes_growth: float
    allowed_growth: float | None
    excess_ms: float
    over: bool


class KernelCell(msgspec.Struct, frozen=True, kw_only=True):
    """One kernel past its bar at one context and width inside a family within its own: the kernel's name and family,
    its median GPU time a frame in ms there and at W = 1, and the growth its bar allows."""

    kernel: str
    family: str
    context: int
    width: int
    kernel_ms: float
    base_ms: float
    allowed_growth: float


class StageVerdict(msgspec.Struct, frozen=True, kw_only=True):
    """One stage's verdict: the stage, the machine and commit of its timing run, K, each cell's median frame time in
    ms from the timing run, every family's cells and each kernel past its bar inside a family within its own."""

    stage: Stage
    box: Box
    draft_length: int
    frame_ms: dict[str, float]
    families: tuple[FamilyCell, ...]
    kernels: tuple[KernelCell, ...]


class Gate(msgspec.Struct, frozen=True, kw_only=True):
    """The gate's record: every stage's verdict and one line for each family or kernel over its bar."""

    stages: tuple[StageVerdict, ...]
    over: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Family:
    """A kernel family: its name, the pattern a kernel's name matches, ignoring case, and whether its bytes are the
    routed experts the rows pick."""

    name: str
    pattern: str
    routed: bool = False


# why: by what each kernel computes, read from the names Nsight Systems gives the kernels a V4 and a MiMo stage launch
# (the fused routed experts' two GEMMs, `fused_experts::gemm_kernel`, and DeepGEMM's MegaMoE; vLLM's, SGLang's and
# FlashInfer's kernels by their namespaces; torch's by their functors), first match wins, so a fused norm, rotary and
# quantiser is a norm and the catch-all is last
FAMILIES: Final = (
    Family(
        name="routed experts",
        pattern=r"fused_experts|routed_fp4|megamoe|_moe_|topk_reduce|fc2_combine",
        routed=True,
    ),
    Family(name="hyper-connections", pattern=r"mhc|hyper"),
    Family(name="dense GEMM", pattern=r"gemm|gemv|wmma|cutlass|cublas"),
    Family(name="attention", pattern=r"sparse_mla|sparse_attn|attention|attn|indexer|^combine_kernel$"),
    Family(name="norms, rotary and cache insert", pattern=r"norm|rope|insert"),
    Family(name="activation quantisation", pattern=r"quant"),
    Family(name="routing and top-k", pattern=r"router|topk|radix|sort"),
    Family(name="index, gather, scatter and copy", pattern=r"index|gather|scatter|copy"),
    Family(name="fills", pattern=r"fillfunctor"),
    Family(name="checks in graphs", pattern=r"assert"),
    Family(name="softmax and reductions", pattern=r"softmax|reduce|scan"),
    Family(name="other elementwise", pattern=r"."),
)
_COMPILED: Final = tuple((family, re.compile(family.pattern, re.IGNORECASE)) for family in FAMILIES)
ROUTED: Final = frozenset(family.name for family in FAMILIES if family.routed)


class RecordRefusedError(ValueError):
    """Records the gate cannot judge; the message is the operator's line, `detail` the reason and its action."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"refused: {detail}")


def family_of(kernel: str) -> Family:
    """The first family whose pattern the kernel's name matches; the last family matches every name."""
    return next(family for family, pattern in _COMPILED if pattern.search(kernel))


def allowed_growth(width: int, bytes_growth: float, draft_length: int) -> float:
    """The growth from one row a family or kernel may show at `width`: VERIFY_BAR times its bytes' growth once that
    reaches BYTES_GROWING, and otherwise VERIFY_BAR up to VERIFY_WIDTH and K + 1 rows and CHUNK_BAR past both."""
    if bytes_growth >= BYTES_GROWING:
        return VERIFY_BAR * bytes_growth
    return VERIFY_BAR if width <= max(VERIFY_WIDTH, draft_length + 1) else CHUNK_BAR


def _family_name(kernel: str) -> str:
    return family_of(kernel).name


def _kernel_name(kernel: str) -> str:
    return kernel


def _grouped(frames: Sequence[FrameKernels], group: Callable[[str], str]) -> Times:
    """Each cell's groups of kernels, each with its median GPU ms a frame and its median launches a frame over the
    cell's frames; a group a frame doesn't launch counts 0 in it."""
    by_cell: dict[Cell, list[FrameKernels]] = {}
    for frame in frames:
        by_cell.setdefault((frame.context, frame.width), []).append(frame)
    found: Times = {}
    for cell, held in by_cell.items():
        sums = [_summed(frame, group) for frame in held]
        names = {name for summed in sums for name in summed}
        found[cell] = {
            name: (
                statistics.median(summed.get(name, (0, 0))[0] for summed in sums) * _MS_PER_NS,
                statistics.median(summed.get(name, (0, 0))[1] for summed in sums),
            )
            for name in names
        }
    return found


def _summed(frame: FrameKernels, group: Callable[[str], str]) -> dict[str, tuple[int, int]]:
    """A frame's GPU time in ns and launches by group."""
    summed: dict[str, tuple[int, int]] = {}
    for kernel, time_ns in frame.kernel_ns.items():
        name = group(kernel)
        held_ns, held_count = summed.get(name, (0, 0))
        summed[name] = (held_ns + time_ns, held_count + frame.kernel_count.get(kernel, 0))
    return summed


def _bytes_growths(timing: Timing, experts: Experts, families: Times) -> dict[Cell, float]:
    """The routed experts' bytes growth at each cell, the distinct experts its frame's rows pick over those at W = 1 of
    the same context, or nothing when no routed kernel ran; a routed kernel without counted picks is refused."""
    if not any(name in ROUTED for held in families.values() for name in held):
        return {}
    counted = {(cell.context, cell.width): cell.distinct for cell in experts.cells}
    growths: dict[Cell, float] = {}
    for cell in timing.cells:
        key, base = (cell.context, cell.width), (cell.context, 1)
        if key not in counted or not counted.get(base):
            detail = f"stage {timing.stage.index}'s routed experts ran at C {key[0]}, W {key[1]} with no picks counted"
            reason = f"{detail} against W 1; run measure again for the stage"
            raise RecordRefusedError(reason)
        growths[key] = counted[key] / counted[base]
    return growths


def _checked(timing: Timing, experts: Experts, kernels: Kernels) -> None:
    """Refuse a stage's records of different stages or commits."""
    if not timing.stage == experts.stage == kernels.stage:
        named = ", ".join(f"{record.stage.model} stage {record.stage.index}" for record in (timing, experts, kernels))
        reason = f"the timing, counting and profiled records name different stages ({named}); measure again"
        raise RecordRefusedError(reason)
    if not timing.box.commit == experts.commit == kernels.commit:
        commits = ", ".join(commit[:12] for commit in (timing.box.commit, experts.commit, kernels.commit))
        detail = f"stage {timing.stage.index}'s timing, counting and profiled records ran different commits"
        reason = f"{detail} ({commits}); measure again"
        raise RecordRefusedError(reason)


def _sampled(timing: Timing, kernels: Kernels) -> None:
    """Refuse a stage whose timing or profiled run is short of the protocol's grid or frames."""
    index = timing.stage.index
    profiled: dict[Cell, int] = {}
    for frame in kernels.frames:
        profiled[frame.context, frame.width] = profiled.get((frame.context, frame.width), 0) + 1
    timed = {(cell.context, cell.width): len(cell.frame_ms) for cell in timing.cells}
    for run, cells, least in (("timing", timed, TIMED_FRAMES), ("profiled", profiled, PROFILED_FRAMES)):
        if frozenset(cells) != _GRID:
            context, width = min(_GRID ^ frozenset(cells))
            detail = f"stage {index}'s {run} run doesn't hold the protocol's cells (C {context}, W {width})"
            reason = f"{detail}; measure again with tools/width-gate measure"
            raise RecordRefusedError(reason)
        short = [cell for cell, count in cells.items() if count < least]
        if short:
            context, width = min(short)
            detail = f"stage {index}'s {run} run holds {cells[context, width]} frames at C {context}, W {width}"
            reason = f"{detail}, under {least}; measure again with tools/width-gate measure"
            raise RecordRefusedError(reason)


def _complete(stages: Sequence[StageVerdict]) -> None:
    """Refuse stages of different commits, and a cut whose stages ran different K or that misses its head, its tail
    or, past two stages, every body stage."""
    commits = sorted({stage.box.commit for stage in stages})
    if len(commits) > 1:
        detail = f"the stages ran different commits ({', '.join(commit[:12] for commit in commits)})"
        reason = f"{detail}; measure every stage at the benchmark commit"
        raise RecordRefusedError(reason)
    cuts: dict[tuple[str, int], list[StageVerdict]] = {}
    for stage in stages:
        cuts.setdefault((stage.stage.model, stage.stage.stages), []).append(stage)
    for (model, count), held in cuts.items():
        if len({stage.draft_length for stage in held}) > 1:
            reason = f"{model}'s stages ran different K; measure every stage at the session's K"
            raise RecordRefusedError(reason)
        indices = {stage.stage.index for stage in held}
        body = set(range(1, count - 1))
        kinds = {"head": 0 in indices, "tail": count - 1 in indices, "body": not body or bool(indices & body)}
        missing = [kind for kind, present in kinds.items() if not present]
        if missing:
            reason = (
                f"{model}'s cut into {count} stages has no {' or '.join(missing)} stage measured; measure each kind"
            )
            raise RecordRefusedError(reason)


def _family_cells(key: Cell, families: Times, routed_growth: float, draft_length: int) -> list[FamilyCell]:
    """Every family at one cell against its bar."""
    context, width = key
    held, base = families[key], families[context, 1]
    rows: list[FamilyCell] = []
    for name in sorted(set(held) | set(base)):
        kernel_ms, launches = held.get(name, (0.0, 0.0))
        base_ms = base.get(name, (0.0, 0.0))[0]
        bytes_growth = routed_growth if name in ROUTED else 1.0
        allowed = None if width == 1 else allowed_growth(width, bytes_growth, draft_length)
        excess = 0.0 if allowed is None else kernel_ms - allowed * base_ms
        growth = 1.0 if allowed is None else (kernel_ms / base_ms if base_ms else None)
        rows.append(
            FamilyCell(
                family=name,
                context=context,
                width=width,
                kernel_ms=kernel_ms,
                launches=launches,
                time_growth=growth,
                bytes_growth=bytes_growth,
                allowed_growth=allowed,
                excess_ms=excess,
                over=excess > 0,
            )
        )
    return rows


def _kernel_cells(key: Cell, kernels: Times, routed_growth: float, draft_length: int) -> list[KernelCell]:
    """Every kernel the stage launches at W = 1 that is past its bar at a wider cell."""
    context, width = key
    base = kernels[context, 1]
    found: list[KernelCell] = []
    for kernel, (kernel_ms, _) in sorted(kernels[key].items()):
        base_ms = base.get(kernel, (0.0, 0.0))[0]
        family = family_of(kernel)
        allowed = allowed_growth(width, routed_growth if family.routed else 1.0, draft_length)
        if base_ms and kernel_ms > allowed * base_ms:
            found.append(
                KernelCell(
                    kernel=kernel,
                    family=family.name,
                    context=context,
                    width=width,
                    kernel_ms=kernel_ms,
                    base_ms=base_ms,
                    allowed_growth=allowed,
                )
            )
    return found


def verdict(timing: Timing, experts: Experts, kernels: Kernels) -> StageVerdict:
    """One stage's families and kernels against their bars, from its three records."""
    _checked(timing, experts, kernels)
    _sampled(timing, kernels)
    families = _grouped(kernels.frames, _family_name)
    by_kernel = _grouped(kernels.frames, _kernel_name)
    growths = _bytes_growths(timing, experts, families)
    rows: list[FamilyCell] = []
    inside: list[KernelCell] = []
    for cell in timing.cells:
        key = (cell.context, cell.width)
        found = _family_cells(key, families, growths.get(key, 1.0), timing.draft_length)
        over = {row.family for row in found if row.over}
        rows += found
        if cell.width > 1:
            held = _kernel_cells(key, by_kernel, growths.get(key, 1.0), timing.draft_length)
            inside += [row for row in held if row.family not in over]
    return StageVerdict(
        stage=timing.stage,
        box=timing.box,
        draft_length=timing.draft_length,
        frame_ms={f"c{cell.context}-w{cell.width}": statistics.median(cell.frame_ms) for cell in timing.cells},
        families=tuple(rows),
        kernels=tuple(inside),
    )


def over_lines(stages: Sequence[StageVerdict]) -> tuple[str, ...]:
    """One line for each family over its bar, then each kernel over its bar inside a family within its own, in the
    stages' order."""
    lines: list[str] = []
    for stage in stages:
        index = stage.stage.index
        for row in stage.families:
            if not row.over:
                continue
            grows = "appears" if row.time_growth is None else f"grows {row.time_growth:.2f} times"
            lines.append(
                f"failed: stage {index}'s {row.family} {grows} from 1 to {row.width} rows at {row.context:,} cached "
                f"positions, {row.excess_ms:.3f} ms past its bar of {row.allowed_growth:.2f} times; fix or swap it "
                "before the benchmark session"
            )
        lines += [
            f"failed: stage {index}'s kernel {row.kernel} ({row.family}) grows {row.kernel_ms / row.base_ms:.2f} "
            f"times from 1 to {row.width} rows at {row.context:,} cached positions, past its bar of "
            f"{row.allowed_growth:.2f} times; fix or swap it before the benchmark session"
            for row in stage.kernels
        ]
    return tuple(lines)


def markdown(gate: Gate) -> str:
    """The gate as one table a stage and context: a family a row, a width a column, each cell its GPU ms a frame and
    launches, and past W = 1 its growth against the growth its bar allows."""
    out = ["# Kernel width gate", ""]
    for stage in gate.stages:
        start, end = stage.stage.layers
        box = stage.box
        head = f"## {stage.stage.model}, stage {stage.stage.index} of {stage.stage.stages}, layers [{start}, {end})"
        ran = f"Measured at {box.commit[:12]} on {box.device} (driver {box.driver}), K = {stage.draft_length}."
        legend = "W is W rows of one sequence. Each cell: ms a frame (launches), growth / bar."
        out += [head, "", f"{ran} {legend}", ""]
        for context in sorted({row.context for row in stage.families}):
            held = [row for row in stage.families if row.context == context]
            widths = sorted({row.width for row in held})
            out += [f"C = {context:,}:", "", "| family | " + " | ".join(f"W {width}" for width in widths) + " |"]
            out.append("|---|" + "---|" * len(widths))
            frames = [f"{stage.frame_ms[f'c{context}-w{width}']:.2f}" for width in widths]
            out.append("| frame wall ms (timing run) | " + " | ".join(frames) + " |")
            for name in [family.name for family in FAMILIES if any(row.family == family.name for row in held)]:
                cells = {row.width: row for row in held if row.family == name}
                out.append(f"| {name} | " + " | ".join(_text(cells.get(width)) for width in widths) + " |")
            out.append("")
    out += list(gate.over) or ["passed: every kernel family and kernel stays within its bar"]
    return "\n".join(out) + "\n"


def _text(row: FamilyCell | None) -> str:
    if row is None:
        return ""
    text = f"{row.kernel_ms:.3f} ({row.launches:g})"
    if row.allowed_growth is None:
        return text
    growth = "new" if row.time_growth is None else f"{row.time_growth:.2f}"
    return f"{text}, {growth} / {row.allowed_growth:.2f}" + (" **over**" if row.over else "")


def _read[R: msgspec.Struct](path: Path, kind: type[R]) -> R:
    if not path.is_file():
        reason = f"no record at {path}; run measure for the stage"
        raise RecordRefusedError(reason)
    return msgspec.json.decode(path.read_bytes(), type=kind)


def _verdicts(folders: Sequence[Path]) -> list[StageVerdict]:
    """Every stage whose timing record is in `folders`, judged, once the stages together are complete; none found is
    refused."""
    stages: list[StageVerdict] = []
    for folder in folders:
        for path in sorted(folder.glob(f"stage-*-{TIMING}.json")):
            timing = _read(path, Timing)
            index = timing.stage.index
            experts = _read(stage_file(folder, index, EXPERTS), Experts)
            stages.append(verdict(timing, experts, _read(stage_file(folder, index, KERNELS), Kernels)))
    if not stages:
        reason = f"no stage-*-{TIMING}.json in {', '.join(map(str, folders))}; run measure first"
        raise RecordRefusedError(reason)
    _complete(stages)
    return stages


def judge(folders: Sequence[Path]) -> int:
    """Judge every stage whose timing record is in `folders`, write the gate's record and Markdown into the first in
    place of the ones an earlier judge left, and print the Markdown and the lines of each family or kernel over its
    bar. A refusal changes nothing in any folder, so a verdict the folder's records still support stays."""
    absent = [folder for folder in folders if not folder.is_dir()]
    if absent:
        print(f"refused: no folder at {absent[0]}; copy the box's records home first")
        return EXIT_REFUSED
    try:  # boundary: the records come home from a rented box, and one the gate cannot judge is refused in one line
        stages = _verdicts(folders)
    except RecordRefusedError as error:
        print(error)
        return EXIT_REFUSED
    except (msgspec.DecodeError, OSError) as error:
        print(
            f"refused: a record in {', '.join(map(str, folders))} can't be read as the gate's ({error}); measure again"
        )
        return EXIT_REFUSED
    gate = Gate(stages=tuple(stages), over=over_lines(stages))
    first = folders[0]
    record, text = first / f"{GATE}.json", markdown(gate)
    # why: both earlier files go before either new one is written, so a crash between the two writes leaves a record
    # without its Markdown, never this verdict's record beside an earlier verdict's Markdown
    for earlier in (record, first / f"{GATE}.md"):
        earlier.unlink(missing_ok=True)
    flushed(first)
    replaced(record, msgspec.json.encode(gate).decode() + "\n")
    replaced(first / f"{GATE}.md", text)
    print(text, end="")
    return EXIT_OVER if gate.over else EXIT_PASSED
