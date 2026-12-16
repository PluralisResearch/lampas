"""The frame digest record's cost on a stage's frame threads, with the record off and on, at V4 Flash's two frames.

`python -m pluralis.testing.profiling.digest_cost OUT` times what a link's frame thread runs for the record
(`pluralis.engine.frames.links`) on a 6-position verify frame and a 256-position prefill chunk of V4 Flash 0731
(`frame_hops.POSITIONS`), each frame's bytes the codec's for a wide hop (`placement.frame`): with the record off, the
link's look that it holds none; with it on, the ingress's `received` and the egress's `sent`, each the frame's SHA-256
and one append to the writer's queue (`frames.digests`); and the hash alone. `received` is timed alone and again while
the stage's other three frame threads record at once, as a stage serving both priorities does, since hashlib releases
the GIL over a large buffer. It also counts the bytes one call holds allocated (`tracemalloc`), which stay far under
the frame's, so the record copies no payload, and the writer's time a line: a full queue of DIGEST_QUEUE_LINES lines,
timed from before the first is queued to the record's close, its poll's wait included. A hop's cost is one `sent` and
one `received`, against production's budgets: the 538 ms round and its 1% copy budget over 11 hops. OUT receives one
JSON object with each time's median and 90th percentile in microseconds, a hop's shares of both budgets, the writer's
time a line, the machine and the engine build.

Precedent: the production path's measurement beside it (`profiling.production`), the median of many calls.
"""

import argparse
import hashlib
import os
import platform
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
from collections.abc import Buffer, Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli.lines import say
from pluralis.cli.placement.frame import frame_sizes
from pluralis.cli.quantities import at_least
from pluralis.engine.config import DIGEST_QUEUE_LINES, ENGINE_BUILD
from pluralis.engine.frames.digests import FrameDigests
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.testing.profiling.frame_hops import POSITIONS
from pluralis.testing.profiling.production import COPY_BUDGET_MS, HOPS, ROUND_MS

# why: the calls timed at each position count: enough verify frames that the median holds under a laptop's noise, and
# fewer prefill chunks, each a few milliseconds of hashing
REPS: Final = {6: 2000, 256: 60}
# why: a stage's frame threads that record: the ingress of each priority and the egress of each
THREADS: Final = 4
# why: the ring the frames' headers are sized for, the phase-4 plan's three stages
STAGES: Final = 3
_NS_PER_US: Final = 1_000
_US_PER_MS: Final = 1_000


class Spread(msgspec.Struct, frozen=True, kw_only=True):
    """The median and 90th percentile of a call's times, in microseconds."""

    median_us: float
    p90_us: float


class FrameCost(msgspec.Struct, frozen=True, kw_only=True):
    """The record's cost on one frame thread at one frame, and a hop's: one `sent` and one `received`."""

    positions: int
    frame_bytes: int
    off: Spread
    received: Spread
    sent: Spread
    hash_alone: Spread
    received_with_three_more_threads: Spread
    allocated_bytes: int
    hop_us: float
    hop_share_of_round: float
    hop_share_of_copy_budget: float


class DigestCost(msgspec.Struct, frozen=True, kw_only=True):
    """What `main` writes to OUT."""

    engine_build: str
    machine: str
    python: str
    cpus: int | None
    round_ms: float
    hops: int
    copy_budget_ms: float
    hop_copy_budget_us: float
    frames: tuple[FrameCost, ...]
    writer_us_per_line: float


def spread(samples: Sequence[float]) -> Spread:
    """The median and 90th percentile of `samples`."""
    ordered = sorted(samples)
    return Spread(median_us=statistics.median(ordered), p90_us=ordered[int(0.9 * (len(ordered) - 1))])


def timed(call: Callable[[], object], reps: int) -> list[float]:
    """Each of `reps` calls of `call`, in microseconds by the host's clock."""
    times: list[float] = []
    for _ in range(reps):
        start = time.perf_counter_ns()
        call()
        times.append((time.perf_counter_ns() - start) / _NS_PER_US)
    return times


def ingress_step(record: FrameDigests | None, frame: Buffer) -> None:
    """What a link's ingress runs for the record on a frame (`links.Ingress`): only its look, when it holds none."""
    if record is not None:
        record.received("decode", frame)


def together(record: FrameDigests, frame: Buffer, reps: int) -> list[float]:
    """`received`'s times on one thread while THREADS - 1 others record the same frame at once, each its own calls."""
    start = threading.Barrier(THREADS)
    found: list[list[float]] = [[] for _ in range(THREADS)]

    def one(index: int) -> None:
        start.wait()
        found[index] = timed(partial(ingress_step, record, frame), reps)

    threads = [threading.Thread(target=one, args=(index,)) for index in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return found[0]


def allocated(record: FrameDigests, frame: Buffer) -> int:
    """The most bytes one `received` call holds allocated at once beyond what was allocated before it."""
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        record.received("decode", frame)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak - before


def frame_cost(folder: Path, positions: int, reps: int) -> FrameCost:
    """The record's cost at a V4 Flash frame of `positions` positions, `reps` calls a time."""
    size = frame_sizes(FLASH_0731_ID, positions - 1, STAGES).verify_bytes
    # why: a writable buffer, as a link's receive and send buffers are, so a copy of it would allocate its bytes again
    frame = bytearray(os.urandom(size))
    off = timed(partial(ingress_step, None, frame), reps)
    record = FrameDigests(folder / f"record-{positions}.jsonl")
    try:
        received = timed(partial(ingress_step, record, frame), reps)
        sent = timed(partial(record.sent, "decode", 1, frame), reps)
        hashed = timed(lambda: hashlib.sha256(frame).hexdigest(), reps)
        crowded = together(record, frame, reps)
        held = allocated(record, frame)
    finally:
        record.close()
    hop_us = statistics.median(received) + statistics.median(sent)
    return FrameCost(
        positions=positions,
        frame_bytes=size,
        off=spread(off),
        received=spread(received),
        sent=spread(sent),
        hash_alone=spread(hashed),
        received_with_three_more_threads=spread(crowded),
        allocated_bytes=held,
        hop_us=hop_us,
        hop_share_of_round=hop_us / (ROUND_MS * _US_PER_MS),
        hop_share_of_copy_budget=hop_us / (COPY_BUDGET_MS / HOPS * _US_PER_MS),
    )


def writer_us_per_line(folder: Path, lines: int) -> float:
    """The writer's time a line: from before the first of `lines` one-byte frames is queued to the close's return,
    once the writer has written them and ended the record, so every write falls inside it, whenever the writer takes
    it; the queueing on this thread is inside it too, so the time a line is the most the writer can have taken. The
    time is divided by the lines the record holds, its end line aside, since a line that found the queue full was
    counted lost and never written."""
    path = folder / "writer.jsonl"
    record = FrameDigests(path)
    start = time.perf_counter_ns()
    for _ in range(lines):
        record.received("decode", b"x")
    record.close()
    elapsed_us = (time.perf_counter_ns() - start) / _NS_PER_US
    return elapsed_us / (len(path.read_bytes().splitlines()) - 1)


def measure(reps: Mapping[int, int] = REPS, writer_lines: int = DIGEST_QUEUE_LINES.value) -> DigestCost:
    """The record's costs at each position count `reps` names, that many calls a time, and the writer's over
    `writer_lines` lines."""
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        frames = tuple(frame_cost(folder, positions, count) for positions, count in reps.items())
        writer = writer_us_per_line(folder, writer_lines)
    return DigestCost(
        engine_build=ENGINE_BUILD.value,
        machine=f"{platform.system()} {platform.machine()}",
        python=platform.python_version(),
        cpus=os.cpu_count(),
        round_ms=ROUND_MS,
        hops=HOPS,
        copy_budget_ms=COPY_BUDGET_MS,
        hop_copy_budget_us=COPY_BUDGET_MS / HOPS * _US_PER_MS,
        frames=frames,
        writer_us_per_line=writer,
    )


def main(argv: Sequence[str]) -> int:
    """Measure at the positions `frame_hops.POSITIONS` names, REPS calls a time or `--calls`, write the result to OUT
    and print each frame's hop; exit 0."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.profiling.digest_cost")
    parser.add_argument("out", type=Path, help="the JSON file the measurement is written to")
    parser.add_argument(
        "--calls", type=at_least(1), help="calls a time at each frame, for a quick look; REPS by default"
    )
    args = parser.parse_args(argv)
    out: Path = args.out
    result = measure({positions: args.calls or REPS[positions] for positions in POSITIONS})
    out.write_bytes(msgspec.json.format(msgspec.json.encode(result), indent=2) + b"\n")
    for frame in result.frames:
        share = f"{frame.hop_share_of_round:.4%} of the round, {frame.hop_share_of_copy_budget:.2%} of a hop's copies"
        say(f"{frame.positions} positions ({frame.frame_bytes:,} B): a hop {frame.hop_us:.1f} us, {share}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
