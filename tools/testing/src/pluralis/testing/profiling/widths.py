"""How one real stage's frame time grows with the rows of one session a frame carries, and which experts those rows
pick: the measuring process of the kernel width gate (`width_gate`), which runs it three times a stage.

    python -m pluralis.testing.profiling.widths {time,count} --model ID [--folder DIR] --stages N --stage INDEX
        --draft-length K --tokens FILE --record FILE [--hidden-in FILE] [--hidden-out FILE] [--contexts C ...]
        [--widths W ...] [--frames N] [--profile]

The stage is built as a node builds it: the plugin the registry gives the model (`registry.model_plugin`, which reads
a pinned checkpoint from `--folder` and draws a tiny model's weights), its kernels bound, and `load_stage` over a
manifest of the model's cut into `--stages` stages (`ring_cut.ring_model`) at K = `--draft-length`, on `--device`,
the first CUDA device unless the caller names another, with graphs where the plugin's spec has graph steps. The one
change from a node is the backend's live-graph bound, GRAPHS, since every width keeps its own slot and its graphs for
the whole run.

A width W is W positions of one session in one frame, run on a slot of K = W - 1, so widths up to K + 1 are the verify
frames a ring at K serves and wider ones run the same verify step a prompt chunk of that width would. Rows of several
sessions in one frame don't exist in this engine, so no width means them. For each context C and width W a new
session prefills C positions in the profile's prompt chunks (`ring_cut.prefill_chunk`), as a node does, then runs
the frame of positions C to C + W - 1 again and again from position C, as a round whose drafts were all rejected, so
every frame reads the same cache. The tokens are real text, a JSON list of ids (`--tokens`), so the gate routes as it
does in serving; a stage after the head reads its rows from `--hidden-in`, the previous stage's `--hidden-out` over
the same tokens, a [positions, *position_shape] tensor saved by `torch.save`.

`time` runs WARM frames, which capture the frame's graphs, then `--frames` frames, each timed by the host's clock
through a device synchronise, and keeps every frame's time and the SM clock before and after the cell. With
`--profile`, each cell's timed frames run between `cudaProfilerStart` and `cudaProfilerStop`, each frame in its own
NVTX range `c<C>-w<W>:<frame>`, for Nsight Systems' capture ranges. With `--hidden-out` it first saves the stage's
rows over every token, from one session of K = `--draft-length`. `count` runs the stage eagerly, through a wrapper of
the plugin's router (ROUTERS), the function each routed layer calls for a frame's rows, and over one frame a cell
records the router's calls, the slots they routed, and each routed layer's distinct experts, the layer told by its gate
weight, summed over the layers; eager frames run slower than graphed ones, so the counting run's times are not the
ones to read. A plugin ROUTERS doesn't hold routes no experts, and its record holds no cell. Either mode writes its
record after each cell, so a run cut short keeps the cells it measured.

Exit 0 when the record is written, 2 when the run is refused before any stage is built: a context, width or frame
count that is not positive, widths without 1, which every growth is read against, too few tokens or hidden rows for the
widest frame, a stage after the head without `--hidden-in`, or `--hidden-out` on the tail, which passes no rows. The
defaults are the protocol's (`width_records`).

Precedent: `chunk_cost` here, which times a stage's frames the same way at widths 1 and K + 1, and
phase5's V4 Flash run, which this tool's first form measured.
"""

import argparse
import functools
import importlib
import platform
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Final

import msgspec
import torch
from torch import Tensor

from pluralis.cli.durable import made, replaced
from pluralis.cli.ring_cut import prefill_chunk, ring_model
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import mimo_layer
from pluralis.engine.plugins.deepseek_v4 import moe as deepseek_v4_moe
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.registry import model_plugin
from pluralis.engine.ports import ExecutionBackendPort, StageModelPort, StageOutput
from pluralis.testing.manifests import RingStage, manifest, profile
from pluralis.testing.profiling.tail_round import cores, head
from pluralis.testing.profiling.width_records import (
    CONTEXTS,
    TIMED_FRAMES,
    WIDTHS,
    Binding,
    Box,
    CountedCell,
    Experts,
    Stage,
    TimedCell,
    Timing,
)

WARM: Final = 3
NVTX: Final = "torch.cuda.nvtx"
# why: no live-graph bound here, since every width and context keeps its own slot and its graphs for the whole run
GRAPHS: Final = 4096
EXIT_WRITTEN, EXIT_REFUSED = 0, 2
_MS_PER_S: Final = 1_000
# why: a manifest names an address for each stage, and this process binds none of them
_FIRST_PORT: Final = 9_000
# units: seconds nvidia-smi may take to answer one query; a card past an Xid can leave it hanging
SMI_BOUND_S: Final = 30.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Router:
    """Where a plugin's routed layers pick their experts: the module and the function each routed layer calls for a
    frame's rows, the place of its positional argument that is the layer's own gate weight, which tells one layer's
    calls from another's, and the item of its result that holds the expert ids, [rows, picks]."""

    module: ModuleType
    function: str
    gate: int
    ids: int


# why: the one place each plugin's layers pick their experts, so the count follows the model's own routing; V4's
# hash-routed and learned layers both route through `moe.route(x, gate, ...)`, MiMo's routed layers through
# `mimo_layer.route(h, gate, bias, picks)`
ROUTERS: Final[Mapping[type[object], Router]] = MappingProxyType(
    {
        DeepSeekV4Plugin: Router(module=deepseek_v4_moe, function="route", gate=1, ids=1),
        MiMoV2Plugin: Router(module=mimo_layer, function="route", gate=1, ids=0),
    }
)


@dataclass(slots=True)
class Picks:
    """What the wrapped router saw since the last reset: its calls, the slots they routed, and each layer's expert ids,
    by its gate weight's storage, so a frame a stage runs a position at a time (V4 on the CPU) or all at once
    counts the same distinct experts."""

    calls: int = 0
    slots: int = 0
    _ids: dict[int, list[Tensor]] = field(default_factory=dict[int, list[Tensor]])

    def seen(self, layer: int, ids: Tensor) -> None:
        """Keep one call's expert ids under its layer's key."""
        self.calls += 1
        self.slots += ids.numel()
        self._ids.setdefault(layer, []).append(ids.flatten())

    @property
    def distinct(self) -> int:
        """Each layer's distinct experts, summed: in each layer's sorted ids, each change between neighbours is one
        more expert past the first."""
        found = 0
        for held in self._ids.values():
            ordered = torch.cat(held).sort().values
            found += int(ordered.diff().count_nonzero()) + 1
        return found

    def reset(self) -> None:
        """Forget every call counted."""
        self.calls = self.slots = 0
        self._ids.clear()


def counted(router: Router, picks: Picks) -> None:
    """Wrap `router`'s function, for the rest of this process, so every call counts its expert ids into `picks`. A
    function the module no longer holds raises its AttributeError here, before any stage is built."""
    original: Callable[..., tuple[Tensor, Tensor]] = getattr(router.module, router.function)

    @functools.wraps(original)
    def wrapper(*args: Tensor, **kwargs: object) -> tuple[Tensor, Tensor]:
        result = original(*args, **kwargs)
        picks.seen(args[router.gate].data_ptr(), result[router.ids])
        return result

    setattr(router.module, router.function, wrapper)


@dataclass(frozen=True, slots=True, kw_only=True)
class Built:
    """A stage built as a node builds it, the kernels its plugin bound, whether it runs on graphs, and its prompt
    chunk in positions."""

    stage: StageModelPort
    bindings: tuple[Binding, ...]
    graphs: bool
    chunk: int


def named(arguments: argparse.Namespace) -> Stage:
    """The stage `arguments` name, its layers from the model's cut."""
    index: int = arguments.stage
    _, start, end = ring_model(arguments.model, arguments.stages).partition[index]
    return Stage(model=arguments.model, stages=arguments.stages, index=arguments.stage, layers=(start, end))


def build(arguments: argparse.Namespace, device: torch.device, *, graphs: bool) -> Built:
    """The stage of `arguments` on `device`, with graphs when `graphs` and the plugin's spec has graph steps."""
    model: str = arguments.model
    plugin = model_plugin(model, arguments.folder)
    ring = ring_model(model, arguments.stages)
    stages = [
        RingStage(node_id=role, address=f"127.0.0.1:{_FIRST_PORT + index}", layer_start=start, layer_end=end)
        for index, (role, start, end) in enumerate(ring.partition)
    ]
    chunk = prefill_chunk(model)
    plan = manifest(
        stages,
        execution=profile(model_id=model, draft_length=arguments.draft_length, prefill_chunk_positions=chunk),
        model=ring,
    )
    stepped = graphs and device.type == "cuda" and plugin.spec(model).graph_steps
    backend: ExecutionBackendPort = (
        CudaBackend(device, graphs=stepped, graph_bound=GRAPHS) if device.type == "cuda" else CpuBackend()
    )
    bound = plugin.bind_kernels(model, device)
    return Built(
        stage=plugin.load_stage(plan, arguments.stage, backend),
        bindings=tuple(Binding(operator=item.operator, kernel=item.kernel, config=item.config) for item in bound),
        graphs=stepped,
        chunk=chunk,
    )


def _nvtx() -> ModuleType:
    """torch's NVTX bindings, which name the ranges Nsight Systems reads."""
    return importlib.import_module(NVTX)


def _synchronised(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed_ms(call: Callable[[], object], device: torch.device) -> float:
    _synchronised(device)
    began = time.perf_counter()
    call()
    _synchronised(device)
    return (time.perf_counter() - began) * _MS_PER_S


def _rows(hidden: Tensor | None, start: int, end: int, device: torch.device) -> Tensor | None:
    return None if hidden is None else hidden[start:end].to(device)


def _prefill(
    built: Built, state: object, end: int, tokens: Sequence[int], hidden: Tensor | None, device: torch.device
) -> list[Tensor]:
    """Positions 0 to `end` - 1 of `state` in the stage's prompt chunks, as a node prefills a prompt, and each chunk's
    rows for the next stage, on the host; none on the tail."""
    passed: list[Tensor] = []
    for start in range(0, end, built.chunk):
        stop = min(start + built.chunk, end)
        output = built.stage.prefill(state, start, list(tokens[start:stop]), _rows(hidden, start, stop, device))
        if output.hidden is not None:
            passed.append(output.hidden.cpu())
    return passed


def _frames(
    built: Built, arguments: argparse.Namespace, tokens: Sequence[int], hidden: Tensor | None, device: torch.device
) -> Iterator[tuple[int, int, Callable[[], StageOutput]]]:
    """Each context and width, in order, with the call that runs its frame from position C on a session that
    prefilled C positions; the session's slot goes back once the caller asks for the next cell."""
    for context in arguments.contexts:
        for width in arguments.widths:
            state = built.stage.new_state(width - 1)
            _prefill(built, state, context, tokens, hidden, device)
            rows = _rows(hidden, context, context + width, device)
            frame = functools.partial(built.stage.run, state, context, list(tokens[context : context + width]), rows)
            yield context, width, frame
            built.stage.release_state(state)


def _smi(device: torch.device, query: str) -> str | None:
    """nvidia-smi's value of `query` for `device`, none off a CUDA device or without nvidia-smi; a query past
    SMI_BOUND_S raises `subprocess.TimeoutExpired`, which ends the run."""
    smi = shutil.which("nvidia-smi")
    if device.type != "cuda" or smi is None:
        return None
    index = device.index or 0
    command = (smi, f"--id={index}", f"--query-gpu={query}", "--format=csv,noheader,nounits")
    return subprocess.run(command, capture_output=True, text=True, check=True, timeout=SMI_BOUND_S).stdout.strip()


def _sm_clock(device: torch.device) -> int | None:
    found = _smi(device, "clocks.sm")
    return None if found is None else int(found)


def _box(device: torch.device) -> Box:
    """The machine this process runs on."""
    cpuinfo = Path("/proc/cpuinfo")
    lines = cpuinfo.read_text(encoding="utf-8").splitlines() if cpuinfo.is_file() else []
    cpu = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), platform.machine())
    return Box(
        commit=head(),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        driver=_smi(device, "driver_version"),
        cpu=cpu,
        cores=cores(),
        torch=str(torch.__version__),
    )


def _write(path: Path, record: msgspec.Struct) -> None:
    made(path.parent)
    replaced(path, msgspec.json.encode(record).decode() + "\n")


def timed(arguments: argparse.Namespace, tokens: Sequence[int], hidden: Tensor | None, device: torch.device) -> None:
    """The timing run: the stage's rows over every token first with `--hidden-out`, then every cell's frames."""
    built = build(arguments, device, graphs=True)
    if arguments.hidden_out is not None:
        state = built.stage.new_state(arguments.draft_length)
        rows = torch.cat(_prefill(built, state, len(tokens), tokens, hidden, device))
        made(arguments.hidden_out.parent)
        torch.save(rows, arguments.hidden_out)
        built.stage.release_state(state)
    record = Timing(
        stage=named(arguments),
        draft_length=arguments.draft_length,
        graphs=built.graphs,
        box=_box(device),
        bindings=built.bindings,
        cells=(),
    )
    profiled = arguments.profile and device.type == "cuda"
    for context, width, frame in _frames(built, arguments, tokens, hidden, device):
        for _ in range(WARM):
            frame()
        before = _sm_clock(device)
        times: list[float] = []
        with torch.cuda.profiler.profile() if profiled else nullcontext():
            for index in range(arguments.frames):
                with _nvtx().range(f"c{context}-w{width}:{index}") if profiled else nullcontext():
                    times.append(_timed_ms(frame, device))
        after = _sm_clock(device)
        clocks = None if before is None or after is None else (before, after)
        cell = TimedCell(context=context, width=width, frame_ms=tuple(times), sm_clock_mhz=clocks)
        record = msgspec.structs.replace(record, cells=(*record.cells, cell))
        _write(arguments.record, record)
        print(f"timed: C {context}, W {width}, {statistics.median(times):.3f} ms a frame over {len(times)} frames")


def count(arguments: argparse.Namespace, tokens: Sequence[int], hidden: Tensor | None, device: torch.device) -> None:
    """The counting run: every cell's one frame, eagerly, through the wrapped router."""
    router = ROUTERS.get(type(model_plugin(arguments.model, arguments.folder)))
    record = Experts(
        stage=named(arguments),
        commit=head(),
        router=None if router is None else f"{router.module.__name__}.{router.function}",
        cells=(),
    )
    _write(arguments.record, record)
    if router is None:
        print(f"counted: {arguments.model}'s plugin routes no experts")
        return
    picks = Picks()
    counted(router, picks)
    built = build(arguments, device, graphs=False)
    for context, width, frame in _frames(built, arguments, tokens, hidden, device):
        picks.reset()
        frame()
        cell = CountedCell(context=context, width=width, calls=picks.calls, slots=picks.slots, distinct=picks.distinct)
        record = msgspec.structs.replace(record, cells=(*record.cells, cell))
        _write(arguments.record, record)
        print(f"counted: C {context}, W {width}, {picks.distinct} distinct experts of {picks.slots} slots")


def refusal(arguments: argparse.Namespace, tokens: Sequence[int], hidden: Tensor | None) -> str | None:
    """Why the run cannot measure what `arguments` ask for, the first reason in order, or none."""
    needed = max(arguments.contexts) + max(arguments.widths)
    rows = None if hidden is None else hidden.size(0)
    reasons = (
        (
            min(*arguments.contexts, *arguments.widths, arguments.frames) < 1,
            "refused: a context, width or frame count below 1; give positive ones",
        ),
        (1 not in arguments.widths, "refused: no width 1, which every growth is read against; add it to --widths"),
        (
            len(tokens) < needed,
            f"refused: {len(tokens)} tokens in {arguments.tokens}, and the widest frame needs {needed}; give more",
        ),
        (
            rows is not None and rows < len(tokens),
            f"refused: {arguments.hidden_in} holds {rows} rows for {len(tokens)} tokens; save them again",
        ),
        (
            rows is None and arguments.stage > 0,
            f"refused: stage {arguments.stage} reads the previous stage's rows; give its --hidden-out as --hidden-in",
        ),
        (
            arguments.hidden_out is not None and arguments.stage == arguments.stages - 1,
            "refused: --hidden-out on the tail, which passes no rows; leave it out",
        ),
    )
    return next((reason for refused, reason in reasons if refused), None)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.profiling.widths", description=__doc__)
    parser.add_argument("mode", choices=("time", "count"))
    parser.add_argument("--model", required=True, help="the model id, as the plugins' registry names it")
    parser.add_argument("--folder", type=Path, help="the checkpoint's folder; a tiny model draws its weights")
    parser.add_argument("--stages", type=int, required=True, help="the stages of the model's cut")
    parser.add_argument("--stage", type=int, required=True, help="the stage's index in the cut, 0 for the head")
    parser.add_argument("--draft-length", type=int, required=True, help="K of the benchmark session")
    parser.add_argument("--tokens", type=Path, required=True, help="a JSON list of token ids of real text")
    parser.add_argument("--record", type=Path, required=True, help="the JSON record to write")
    parser.add_argument("--hidden-in", type=Path, help="the previous stage's rows over the tokens")
    parser.add_argument("--hidden-out", type=Path, help="where to save this stage's rows over the tokens")
    parser.add_argument("--contexts", type=int, nargs="+", default=list(CONTEXTS))
    parser.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    parser.add_argument("--frames", type=int, default=TIMED_FRAMES, help="timed frames a cell")
    parser.add_argument("--profile", action="store_true", help="each cell in a capture range, each frame a range")
    parser.add_argument("--device", default="cuda", help="the device the stage computes on")
    return parser


def main(argv: Sequence[str]) -> int:
    """Run one mode and write its record."""
    arguments = _parser().parse_args(argv)
    tokens = msgspec.json.decode(arguments.tokens.read_bytes(), type=list[int])
    hidden = None if arguments.hidden_in is None else torch.load(arguments.hidden_in, weights_only=True)
    refused = refusal(arguments, tokens, hidden)
    if refused is not None:
        print(refused)
        return EXIT_REFUSED
    named_device = torch.device(arguments.device)
    # why: as the composition root names a GPU, `cuda` alone the first
    device = torch.device("cuda", named_device.index or 0) if named_device.type == "cuda" else named_device
    (count if arguments.mode == "count" else timed)(arguments, tokens, hidden, device)
    return EXIT_WRITTEN


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
