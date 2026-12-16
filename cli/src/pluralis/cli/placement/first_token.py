"""The first-token model ring placement's choice reads: a ring's p95 time to first token (TTFT) at 1,024 uncached
tokens, from each hop's one-way latency and each wide hop's span, a prompt chunk's time on that hop's stream; each
model's budget that p95 is held within; the lowest stream one wide hop may run at; and lower bounds on the p95 that an
exact choose can hold as linear rows.

A model's budget sits a little above the ring its benchmark ran on: that ring's p95 as this model gives it on the
ring's measured hops, times one headroom, the gate over the p95 MiMo's benchmark ring measured (about 1.2), so MiMo's
budget is the gate over its ring's measured-over-modelled factor. It's per model since that factor depends on the
ring's cards, about 2.1 on V4 Pro's benchmark ring against 1.2 on MiMo's, and Pro's factor would hold every model to
1.46 s, which MiMo's own benchmark ring, modelled at 2.05 s, misses.

It's our analytical model of a ring's first token, ported: its chunk simulation, read at the p95 over the predictor's
20 prompts of 1,024 tokens, and the floor and the bounds of the placement search's prototype (`floor_mbit_s`,
`bound_terms`). Each chunk's ids cross the closing hop to the head, and a prompt's chunks flow through the stages in
order with at most one more chunk in flight than the ring has stages, each stage serving one chunk at a time and each
wide hop sending one at a time; the tail adds its drafter's commit to every chunk and its sampler once. Every hop adds
the transport's own time to its latency, and the ring adds TLS's time for one chunk each way on every wide hop, once.

FIRST_TOKEN_FILE beside this module holds the data: each model's measured chunk and commit times, sampler time, stage
count and benchmark ring's hops, the overheads, the gate, and MiMo's measured p95. It's written from the stage-compute
records and the benchmarks' records, with each source's SHA-256, and it holds no address. A chunk's bytes come from the
frame codec (`frame.wide_head`), as every frame size here does.
"""

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import msgspec
import numpy as np
import numpy.typing as npt

from pluralis.cli.placement.frame import wide_head
from pluralis.contracts.plan import Operation

FIRST_TOKEN_FILE: Final = Path(__file__).with_name("first_token.json")
# why: the floor's search ceiling, 100 Gbit/s, over any card's listed uplink, as the prototype searched
MOST_MBIT_S: Final = 100_000

type Times = npt.NDArray[np.float64]


class Prompt(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One 1,024-token prompt as the predictor's stage records time it, in ms: each chunk's compute at every stage,
    chunk by chunk, and the tail's drafter commit after each chunk."""

    id: str
    chunk_ms: tuple[tuple[float, ...], ...]
    commit_ms: tuple[float, ...]


class BenchmarkRing(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The ring a model's benchmark ran on, whose modelled p95 its budget is fit to: each hop's median round trip in
    ms in ring order, the closing hop's last, and each wide hop's stream in Mbit/s, with the records they came from."""

    rtt_ms: tuple[float, ...]
    stream_mbit_s: tuple[float, ...]
    source: str


class ModelTimes(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One model's ring as the predictor times it: its stages, the tail's sampler in ms, once a prompt, and its
    prompts; and the ring its benchmark ran on."""

    stages: int
    sampler_ms: float
    benchmark: BenchmarkRing
    prompts: tuple[Prompt, ...]


class Headroom(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The ring the headroom is read on, MiMo's benchmark ring: its p95 TTFT in seconds at 1,024 uncached tokens as
    its benchmark measured it, with the record it came from."""

    measured_p95_s: float
    measured_from: str


class Source(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A file the data was written from: its name and the SHA-256 of its bytes."""

    name: str
    sha256: str


class Table(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The data file: the gate in seconds and the quantile of the prompts it's read at; the ring the headroom is read
    on; the transport's own time a hop and the closing hop's ids frame, in ms; TLS's rate each way in bytes a second;
    the rows of a chunk; every source in the order it was read; and each model's times by its id."""

    gate_s: float
    quantile: float
    headroom: Headroom
    hop_overhead_ms: float
    closing_frame_ms: float
    tls_bytes_per_s: float
    chunk_rows: int
    sources: tuple[Source, ...]
    models: dict[str, ModelTimes]


class RingLengthError(ValueError):
    """A ring whose hops don't match its model's stages."""

    def __init__(self, model_id: str, stages: int, hops: int, wide: int) -> None:
        super().__init__(
            f"{model_id} is timed on {stages} stages, so {stages} hops and {stages - 1} wide ones, not "
            f"{hops} and {wide}"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Bounds:
    """Three lower bounds on a ring's p95 TTFT, in ms, each holding in every order of the ring's hops and under every
    share of an uplink. Each is on the chunk pipeline's path L, every hop's latency plus every wide hop's span, and
    with B the budget in ms a ring within it holds `traversals` * L <= B - `window_ms`, since the window of chunks in
    flight holds the path back that many times; L <= B - `stage_ms`, since the slowest stage serves every chunk; and,
    for any one wide hop of span τ, L + (`chunks` - 1) * τ <= B - `hop_ms`, since that hop sends every chunk. Each
    constant is a p95 over the prompts with the hops' own time and TLS in it. `chunk_bytes` is a chunk's frame, which
    `span_ms` prices on a stream."""

    window_ms: float
    stage_ms: float
    hop_ms: float
    traversals: int
    chunks: int
    chunk_bytes: int

    def span_ms(self, stream_mbit_s: float) -> float:
        """A chunk's time in ms on a stream of `stream_mbit_s`."""
        return _span_ms(self.chunk_bytes, stream_mbit_s)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Ring:
    """A model's times as the simulation reads them: each chunk's time at each stage in ms, by prompt, chunk and stage,
    the tail's with its commit; the sampler; a chunk's bytes; and TLS's time for the ring, in ms."""

    stages: int
    work_ms: Times
    sampler_ms: float
    chunk_bytes: int
    tls_ms: float


def gate_s() -> float:
    """The time in seconds a ring's measured p95 TTFT is held to, the gate `budget_s` holds its modelled one under."""
    return _table().gate_s


@functools.cache
def budget_s(model_id: str) -> float | None:
    """The time in seconds a ring of `model_id`'s modelled p95 TTFT is held within, None for a model the data holds no
    times for: the modelled p95 of the ring its benchmark ran on, each hop at half its round trip and each wide hop's
    chunk on its stream, times the headroom, the gate over the p95 MiMo's benchmark ring measured."""
    table, ring = _table(), _ring(model_id)
    if ring is None:
        return None
    benchmark = table.models[model_id].benchmark
    lat_ms = [rtt / 2 for rtt in benchmark.rtt_ms]
    span_ms = [_span_ms(ring.chunk_bytes, stream) for stream in benchmark.stream_mbit_s]
    return _ring_ttft_s(model_id, ring, lat_ms, span_ms) * table.gate_s / table.headroom.measured_p95_s


def ttft_s(model_id: str, lat_ms: Sequence[float], span_ms: Sequence[float]) -> float | None:
    """The p95 TTFT in seconds at 1,024 uncached tokens of a ring of `model_id`, from each hop's one-way latency in ms
    in ring order, the closing hop's last, and each wide hop's span in ms in the same order; None for a model the data
    holds no times for. `RingLengthError` for a ring of another stage count than the model's times."""
    ring = _ring(model_id)
    return None if ring is None else _ring_ttft_s(model_id, ring, lat_ms, span_ms)


def stages(model_id: str) -> int | None:
    """The stage count `model_id`'s times are for, None for a model the data holds no times for."""
    ring = _ring(model_id)
    return None if ring is None else ring.stages


@functools.cache
def floor_mbit_s(model_id: str) -> int | None:
    """The lowest stream in whole Mbit/s one wide hop may run at alone on a ring with no other delay, its p95 TTFT
    within the model's budget, at the wide place where that stream is lowest, so a prefilter at it drops no hop that
    some order of a ring could hold; MOST_MBIT_S when no stream up to it keeps the budget, and None for a model with no
    times. Each place's floor is the prototype's bisection over 1 to MOST_MBIT_S, run for every place at once."""
    ring, budget = _ring(model_id), budget_s(model_id)
    if ring is None or budget is None:
        return None
    places = np.arange(ring.stages - 1)
    lat_ms = [0.0] * ring.stages

    def kept(mbit: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
        span_ms = np.zeros((places.size, places.size))
        span_ms[places, places] = [_span_ms(ring.chunk_bytes, float(rate)) for rate in mbit]
        return _p95_s(ring, lat_ms, span_ms) <= budget

    low, high = np.ones_like(places), np.full_like(places, MOST_MBIT_S)
    while (open_ := low < high).any():
        middle = (low + high) // 2
        holds = kept(middle)
        high = np.where(open_ & holds, middle, high)
        low = np.where(open_ & ~holds, middle + 1, low)
    return int(low.min())


@functools.cache
def bounds(model_id: str) -> Bounds | None:
    """The three lower bounds on a ring of `model_id`, as the prototype's `bound_terms` gives them, with the chunk
    count and a chunk's bytes; None for a model with no times."""
    ring = _ring(model_id)
    if ring is None:
        return None
    table, work, sampler = _table(), ring.work_ms, ring.sampler_ms
    chunks = work.shape[1]
    # why: the chunks the window holds back, the last chunk's and every n + 1 before it
    chain = list(range(chunks - 1, -1, -(ring.stages + 1)))
    fastest = work.min(axis=1)
    window = work[:, chain, :].sum(axis=(1, 2)) + sampler
    hop = fastest.sum(axis=1) + sampler
    stage = (work.sum(axis=1) + fastest.sum(axis=1, keepdims=True) - fastest).max(axis=1) + sampler
    overhead = ring.stages * table.hop_overhead_ms + table.closing_frame_ms
    return Bounds(
        window_ms=float(_p95(window)) + len(chain) * overhead + ring.tls_ms,
        stage_ms=float(_p95(stage)) + overhead + ring.tls_ms,
        hop_ms=float(_p95(hop)) + overhead + ring.tls_ms,
        traversals=len(chain),
        chunks=chunks,
        chunk_bytes=ring.chunk_bytes,
    )


@functools.cache
def _table() -> Table:
    """The data file, read and decoded the first time it's asked for."""
    return msgspec.json.decode(FIRST_TOKEN_FILE.read_bytes(), type=Table)


@functools.cache
def _ring(model_id: str) -> _Ring | None:
    """`model_id`'s times as arrays, None for a model the data holds none for."""
    table = _table()
    times = table.models.get(model_id)
    if times is None:
        return None
    work = np.array([prompt.chunk_ms for prompt in times.prompts], dtype=np.float64)
    work[:, :, -1] += np.array([prompt.commit_ms for prompt in times.prompts], dtype=np.float64)
    chunk_bytes = wide_head(model_id, Operation.PREFILL, table.chunk_rows, times.stages).length
    tls_ms = (times.stages - 1) * 2 * chunk_bytes / table.tls_bytes_per_s * 1e3
    return _Ring(
        stages=times.stages, work_ms=work, sampler_ms=times.sampler_ms, chunk_bytes=chunk_bytes, tls_ms=tls_ms
    )


def _ring_ttft_s(model_id: str, ring: _Ring, lat_ms: Sequence[float], span_ms: Sequence[float]) -> float:
    """`ttft_s` of one ring of `model_id`, whose times are `ring`; `RingLengthError` for another stage count."""
    if len(lat_ms) != ring.stages or len(span_ms) != ring.stages - 1:
        raise RingLengthError(model_id, ring.stages, len(lat_ms), len(span_ms))
    return float(_p95_s(ring, lat_ms, np.asarray(span_ms, dtype=np.float64)))


def _p95_s(ring: _Ring, lat_ms: Sequence[float], span_ms: Times) -> Times:
    """The p95 TTFT in seconds of rings that share `lat_ms` and differ in `span_ms`, whose last axis holds each wide
    hop's span and whose leading axes, any or none, are the rings."""
    return _p95(_first_token_ms(ring, lat_ms, span_ms) / 1e3) + ring.tls_ms / 1e3


def _first_token_ms(ring: _Ring, lat_ms: Sequence[float], span_ms: Times) -> Times:
    """Each prompt's first token in ms, the predictor's `ttft` in the order it adds each term, with a prompt axis
    after `span_ms`'s rings: chunk j is issued once chunk j - (n + 1) has finished, crosses the closing hop, then waits
    at each stage for the chunk before it and at each wide hop for the frame before it."""
    table = _table()
    stages, (prompts, chunks, _) = ring.stages, ring.work_ms.shape
    shape = (*span_ms.shape[:-1], prompts)
    stage_free, link_free = np.zeros((stages, *shape)), np.zeros((stages - 1, *shape))
    done = np.zeros((chunks, *shape))
    window = stages + 1
    for j in range(chunks):
        issued = done[j - window] if j >= window else np.zeros(shape)
        at = issued + lat_ms[-1] + table.closing_frame_ms + table.hop_overhead_ms
        for s in range(stages):
            stage_free[s] = np.maximum(at, stage_free[s]) + ring.work_ms[:, j, s]
            at = stage_free[s]
            if s < stages - 1:
                link_free[s] = np.maximum(at, link_free[s]) + span_ms[..., s, None]
                at = link_free[s] + lat_ms[s] + table.hop_overhead_ms
        done[j] = at
    return done[-1] + ring.sampler_ms


def _p95(values: Times) -> Times:
    """The quantile the gate reads along the last axis, picked as the predictor's `q` picks it: the value at the
    rounded rank, the 19th of 20 at 0.95."""
    count = values.shape[-1]
    rank = min(count - 1, max(0, round(_table().quantile * (count - 1))))
    return np.sort(values, axis=-1)[..., rank]


def _span_ms(chunk_bytes: int, stream_mbit_s: float) -> float:
    """A frame of `chunk_bytes` bytes on a stream of `stream_mbit_s`, in ms, as the predictor's `xfer_ms` prices it."""
    return 8 * chunk_bytes / (stream_mbit_s * 1e6) * 1e3
