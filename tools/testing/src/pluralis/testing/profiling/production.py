"""The production frame path's cost on one GPU, a backend with graphs against its eager twin: frames decoded from
page-locked links, run through `Stage.execute` with its stream handoffs, their rows written into the next link's send
buffer, and a second session's first frame, which makes, warms and captures a new slot while the first holds slot 0.

`python -m pluralis.testing.profiling.production OUT` runs the tiny V4 in V4 Flash's weight formats as the ring lane's
three stages, head [0, 3), body [3, 5) and tail [5, 8), on the first CUDA device, once on a backend without graphs and
once on one with them. Each stage has its state pool as the composition root builds it and its codec, and the frames
cross memory links whose sides the backend pins, as the engine pins its links: the plan reaches the head with no
tensor, the head's and the body's rows go into the next link's send buffer through the backend's row copy, and the
tail's logits go to the host, as the tail's sampler reads them. Session A's prompt goes in one prefill frame, then
DECODE_FRAMES decode frames of one position and VERIFY_FRAMES verify frames of K + 1, then session B's prompt arrives
while A holds its slot, so each stage makes slot 1 in that frame, then B decodes. Each stage's time in a frame is split
into `execute`, the received rows' copy, the stream handoffs and the layers, and `write`, the rows' copy into the send
buffer, which waits for the frame's stream, or on the tail the logits' copy to the host. The handoff alone and the row
copies at V4 Flash's position, a 6-position verify frame of 4 x 4,096 bf16 values a position, are timed apart. Every
time is the host's clock, the median over a kind's frames. The budgets are the 538 ms round of V4 Pro's modelled ring
and its 1% copy budget, 5.38 ms over 11 hops, and the round's compute share of 1.92 ms a layer. OUT receives one JSON
object with each mode's medians, the budgets, the ratios against them, the engine build and the device, and the frames'
bytes are compared between the modes, which must agree byte for byte. The gpu lane's GRAPH-6 runs the same measurement
and records it.

Precedent: the phase-3 frame-cost method (the median of many frames over a memory link) and the sequence workload
beside it, which runs a stage model directly. Left out: the transport between machines, whose latency the round's hops
hold, and the drafter, which the tail runs after the frame.
"""

import argparse
import dataclasses
import json
import statistics
import sys
import time
import uuid
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, RingModel
from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.config import ENGINE_BUILD, MAX_SESSIONS
from pluralis.engine.frames.codec import FrameCodec
from pluralis.engine.plugins.deepseek_v4.config import CONFIGS
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.stage.stage import Stage
from pluralis.engine.state.pool import StatePool
from pluralis.testing.frames import build_frame
from pluralis.testing.manifests import RingStage, manifest, ring_graph_bound
from pluralis.testing.profiling.frame_hops import FLASH
from pluralis.transport import Inbound, Outbound, Transport

CUDA: Final = torch.device("cuda", 0)
MODEL: Final = RingModel(
    model_id="deepseek-v4-tiny-quantised", layers=DEEPSEEK_V4_TINY.layers, partition=DEEPSEEK_V4_TINY.partition
)
DRAFT_LENGTH: Final = 3
PROMPT: Final = 16
DECODE_FRAMES: Final = 16
VERIFY_FRAMES: Final = 8
SECOND_DECODE_FRAMES: Final = 8
PATIENCE_S: Final = 10.0
# why: two buffers a priority each side, so a frame's send never waits for the receiver's take of the one before
WINDOW: Final = 2
# units: priority contexts opened and closed for the handoff's median, and row copies for each copy's
HANDOFFS: Final = 1_000
COPIES: Final = 50
# why: the verify frame of V4 Flash at K = 5, the phase-4 plan's frame for step 4.7, at V4 Flash's position
FLASH_FRAME_POSITIONS: Final = 6
# units: milliseconds; V4 Pro's modelled round, its 11 hops, and the round's compute share per layer, and the copy
# budget at 1% of the round, the frame path's since step 4.7
ROUND_MS: Final = 538.0
HOPS: Final = 11
LAYER_SHARE_MS: Final = 1.92
COPY_BUDGET_MS: Final = ROUND_MS / 100
_NS_PER_MS: Final = 1_000_000
_NS_PER_US: Final = 1_000
_US_PER_MS: Final = 1_000
# why: the frame kind of session B's first frame, which makes and captures slot 1 while A holds slot 0
CAPTURE_DURING_SERVING: Final = "capture-during-serving"


@dataclass(frozen=True, slots=True, kw_only=True)
class Link:
    """One memory link, its two endpoints kept alive beside its two sides."""

    endpoints: tuple[Transport, Transport]
    outbound: Outbound
    inbound: Inbound


@dataclass(frozen=True, slots=True, kw_only=True)
class Ring:
    """The three stages in ring order, each with its codec, the link into it and the link out of it, the tail's
    none."""

    stages: tuple[Stage, ...]
    codecs: tuple[FrameCodec, ...]
    links: tuple[Link, ...]
    layers: tuple[int, ...]


@dataclass(slots=True, kw_only=True)
class Frames:
    """What the frames of one mode gave: each stage's times in milliseconds by frame kind, and every frame's bytes,
    each stage's send buffer payload or the tail's logits, in order."""

    execute_ms: dict[str, list[list[float]]] = field(default_factory=dict[str, list[list[float]]])
    write_ms: dict[str, list[list[float]]] = field(default_factory=dict[str, list[list[float]]])
    outputs: list[bytes] = field(default_factory=list[bytes])


class MissingOutputError(RuntimeError):
    """A stage gave neither rows for the next stage nor the tail's logits, so it broke its port's contract."""

    def __init__(self, stage: int) -> None:
        super().__init__(f"stage {stage} returned neither hidden rows nor logits")


def _link(name: str) -> Link:
    sender = Transport("memory", f"{name}-s", decode_window=WINDOW, prefill_window=WINDOW)
    receiver = Transport("memory", f"{name}-r", decode_window=WINDOW, prefill_window=WINDOW)
    outbound = sender.open(receiver.address, PATIENCE_S)
    return Link(endpoints=(sender, receiver), outbound=outbound, inbound=receiver.accept(PATIENCE_S))


def _manifest() -> EpochManifest:
    """The three stages' manifest, each stage at an address of the memory adapter of its own."""
    stages = [
        RingStage(node_id=name, address=f"memory-{uuid.uuid4().hex}:1", layer_start=start, layer_end=end)
        for name, start, end in MODEL.partition
    ]
    return manifest(stages, model=MODEL)


@contextmanager
def ring(backend: CudaBackend) -> Generator[Ring]:
    """The three stages on `backend`, each with its state pool and codec, and the links into each, coordinator to
    head, head to body and body to tail, every side pinned by the backend for as long as the context is open."""
    plan_of_the_ring = _manifest()
    stages = plan_of_the_ring.stages
    plugin = DeepSeekV4Plugin()
    spec = plugin.spec(MODEL.model_id)
    models = [plugin.load_stage(plan_of_the_ring, index, backend) for index in range(len(stages))]
    links = tuple(_link(uuid.uuid4().hex) for _ in models)
    with ExitStack() as pins:
        for link in links:
            pins.enter_context(backend.pin(link.outbound))
            pins.enter_context(backend.pin(link.inbound))
        yield Ring(
            stages=tuple(
                Stage(model, StatePool(model, DRAFT_LENGTH, MAX_SESSIONS.value, recurrent=False), backend)
                for model in models
            ),
            codecs=tuple(FrameCodec(spec, head=index == 0, copies=backend) for index in range(len(models))),
            links=links,
            layers=tuple(end - start for _, start, end in MODEL.partition),
        )


def _plan(plan_id: int, operation: Operation, session: str, start: int, tokens: Sequence[int]) -> Plan:
    row = PlanRow(
        session_id=session,
        session_epoch=1,
        start_position=start,
        position_count=len(tokens),
        tap_count=len(tokens),
        token_ids=tuple(tokens),
    )
    return Plan(ring_epoch=1, fencing_token=1, plan_id=plan_id, operation=operation, rows=(row,), released_sessions=())


def _send(outbound: Outbound, operation: Operation, data: bytes) -> None:
    buffer = outbound.acquire_buffer(operation.value, len(data), PATIENCE_S)
    with memoryview(buffer) as view:
        view[:] = data
    outbound.send(buffer).wait(PATIENCE_S)


def run_frame(ring_of: Ring, plan: Plan, kind: str, frames: Frames) -> None:
    """One frame through the three stages, each stage's `execute` and `write` timed under `kind`."""
    _send(ring_of.links[0].outbound, plan.operation, build_frame(plan, None, ()))
    execute_ms: list[float] = []
    write_ms: list[float] = []
    for index, (stage, codec) in enumerate(zip(ring_of.stages, ring_of.codecs, strict=True)):
        work = codec.decode(ring_of.links[index].inbound.receive(PATIENCE_S), 0)
        started = time.perf_counter_ns()
        output = stage.execute(work)
        executed = time.perf_counter_ns()
        if output.hidden is None:
            if output.logits is None:
                raise MissingOutputError(index)
            frames.outputs.append(output.logits.cpu().numpy().tobytes())
            written = time.perf_counter_ns()
        else:
            outbound = ring_of.links[index + 1].outbound
            payload = codec.encode_rows(output.hidden, output.taps, plan)
            head = codec.head(plan, payload, ())
            buffer = outbound.acquire_buffer(plan.operation.value, head.length, PATIENCE_S)
            with memoryview(buffer) as view:
                codec.write(view, head, payload)
                written = time.perf_counter_ns()
                frames.outputs.append(bytes(view[head.payload_offset :]))
            outbound.send(buffer).wait(PATIENCE_S)
        execute_ms.append((executed - started) / _NS_PER_MS)
        write_ms.append((written - executed) / _NS_PER_MS)
    frames.execute_ms.setdefault(kind, []).append(execute_ms)
    frames.write_ms.setdefault(kind, []).append(write_ms)


def _schedule() -> Iterator[tuple[str, Operation, str, int, int]]:
    """Each frame as its kind, operation, session, first position and position count, in serving order."""
    yield "prefill", Operation.PREFILL, "a", 0, PROMPT
    for frame in range(DECODE_FRAMES):
        yield "decode-1", Operation.DECODE, "a", PROMPT + frame, 1
    verify_start = PROMPT + DECODE_FRAMES
    for frame in range(VERIFY_FRAMES):
        yield "verify-4", Operation.DECODE, "a", verify_start + frame * (DRAFT_LENGTH + 1), DRAFT_LENGTH + 1
    yield CAPTURE_DURING_SERVING, Operation.PREFILL, "b", 0, PROMPT
    for frame in range(SECOND_DECODE_FRAMES):
        yield "decode-1-slot-1", Operation.DECODE, "b", PROMPT + frame, 1


def serve(ring_of: Ring, tokens: Sequence[int]) -> Frames:
    """The schedule through the ring, both sessions on `tokens`."""
    frames = Frames()
    for plan_id, (kind, operation, session, start, count) in enumerate(_schedule(), start=1):
        run_frame(ring_of, _plan(plan_id, operation, session, start, tokens[start : start + count]), kind, frames)
    return frames


def _median_us(call: Callable[[], object], times: int) -> float:
    taken: list[int] = []
    for _ in range(times):
        started = time.perf_counter_ns()
        call()
        taken.append(time.perf_counter_ns() - started)
    return statistics.median(taken) / _NS_PER_US


def handoff_us(backend: CudaBackend) -> float:
    """The median host time of one decode priority context opened and closed around no work, its two stream waits."""

    def handoff() -> None:
        with backend.priority(Operation.DECODE):
            pass

    return _median_us(handoff, HANDOFFS)


def _medians(by_kind: dict[str, list[list[float]]]) -> dict[str, list[float]]:
    """Each kind's per-stage medians over its frames."""
    return {
        kind: [statistics.median(stage) for stage in zip(*frames, strict=True)] for kind, frames in by_kind.items()
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class FlashCopies:
    """The median host times in microseconds of a V4 Flash verify frame's row copies, out of the GPU and into it, and
    the frame's bytes."""

    bytes: int
    write_us: float
    read_us: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Mode:
    """One mode's medians: each stage's `execute` and `write` and their sum in milliseconds by frame kind, the
    frame's sum over the stages, each stage's time a layer, the handoff, the copies at V4 Flash's position, and the
    graphs that lived once the frames had run."""

    graphs: bool
    live_graphs_after: int
    execute_ms: dict[str, list[float]]
    write_ms: dict[str, list[float]]
    stage_ms: dict[str, list[float]]
    frame_ms: dict[str, float]
    ms_per_layer: dict[str, list[float]]
    handoff_us: float
    flash_copies: FlashCopies


def flash_copies(backend: CudaBackend) -> FlashCopies:
    """The row copies of one 6-position V4 Flash verify frame between the GPU and a pinned host buffer, out (the
    egress's write) and in (the worker's take)."""
    rows = torch.zeros(FLASH_FRAME_POSITIONS, *FLASH.position_shape, dtype=torch.bfloat16, device=CUDA)
    host = torch.empty(rows.nbytes, dtype=torch.uint8, pin_memory=True)
    view = memoryview(host.numpy())
    write = _median_us(lambda: backend.write_rows(rows, view, 0), COPIES)
    read = _median_us(lambda: backend.read_rows(view, torch.bfloat16, tuple(rows.shape)), COPIES)
    return FlashCopies(bytes=rows.nbytes, write_us=write, read_us=read)


def measure_mode(*, graphs: bool, tokens: Sequence[int]) -> tuple[Mode, list[bytes]]:
    """One mode's medians and every frame's bytes."""
    # why: the ring's three stages share the backend
    backend = CudaBackend(CUDA, graphs=graphs, graph_bound=ring_graph_bound(_manifest()))
    with ring(backend) as ring_of:
        frames = serve(ring_of, tokens)
        live = len(backend.report().graphs)
        layers = ring_of.layers
    execute, write = _medians(frames.execute_ms), _medians(frames.write_ms)
    stage_ms = {kind: [one + other for one, other in zip(execute[kind], write[kind], strict=True)] for kind in execute}
    mode = Mode(
        graphs=graphs,
        live_graphs_after=live,
        execute_ms=execute,
        write_ms=write,
        stage_ms=stage_ms,
        frame_ms={kind: sum(stages) for kind, stages in stage_ms.items()},
        ms_per_layer={
            kind: [ms / count for ms, count in zip(stages, layers, strict=True)] for kind, stages in stage_ms.items()
        },
        handoff_us=handoff_us(backend),
        flash_copies=flash_copies(backend),
    )
    return mode, frames.outputs


@dataclass(frozen=True, slots=True, kw_only=True)
class Measurement:
    """Both modes, the frames they ran and those whose bytes differ between them, the budgets, and the graphed path
    against them: a V4 Flash verify frame's two copies as a share of a hop's copy budget, a frame's two stream
    handoffs as a share of the round, and the frame that captures a new slot while serving in rounds."""

    engine_build: str
    device: str
    model: str
    draft_length: int
    frames_compared: int
    frames_differing: list[int]
    eager: Mode
    graphed: Mode
    round_ms: float
    hops: int
    layer_share_ms: float
    copy_budget_ms: float
    copies_share_of_hop_budget: float
    handoffs_share_of_round: float
    capture_during_serving_rounds: float


def measure() -> Measurement:
    """Both modes, their frames compared byte for byte, and the graphed path against the budgets."""
    config = CONFIGS[MODEL.model_id]
    drawn = torch.randint(0, config.vocab_size, (config.max_positions,), generator=torch.Generator().manual_seed(9))
    tokens = [int(token) for token in drawn]
    eager, eager_outputs = measure_mode(graphs=False, tokens=tokens)
    graphed, graphed_outputs = measure_mode(graphs=True, tokens=tokens)
    pairs = zip(eager_outputs, graphed_outputs, strict=True)
    copies = graphed.flash_copies
    return Measurement(
        engine_build=ENGINE_BUILD.value,
        device=torch.cuda.get_device_name(CUDA),
        model=MODEL.model_id,
        draft_length=DRAFT_LENGTH,
        frames_compared=len(eager_outputs),
        frames_differing=[index for index, (one, other) in enumerate(pairs) if one != other],
        eager=eager,
        graphed=graphed,
        round_ms=ROUND_MS,
        hops=HOPS,
        layer_share_ms=LAYER_SHARE_MS,
        copy_budget_ms=COPY_BUDGET_MS,
        copies_share_of_hop_budget=(copies.write_us + copies.read_us) / _US_PER_MS / (COPY_BUDGET_MS / HOPS),
        handoffs_share_of_round=2 * graphed.handoff_us / _US_PER_MS / ROUND_MS,
        capture_during_serving_rounds=graphed.frame_ms[CAPTURE_DURING_SERVING] / ROUND_MS,
    )


def main(argv: Sequence[str]) -> int:
    """Write the measurement to OUT as JSON, and exit 1 when the modes' frames differ."""
    parser = argparse.ArgumentParser(description="The production frame path's cost, eager against graphed.")
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    result = measure()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dataclasses.asdict(result), indent=1) + "\n", encoding="utf-8")
    summary = {
        "frames_differing": result.frames_differing,
        "copies_share_of_hop_budget": result.copies_share_of_hop_budget,
        "handoffs_share_of_round": result.handoffs_share_of_round,
        "capture_during_serving_rounds": result.capture_during_serving_rounds,
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    return 1 if result.frames_differing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
