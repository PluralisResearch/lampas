"""The CUDA backend's graphs. Each `GraphVariant`'s step is captured once, as CUDA graph parts with the eager calls
between them, and replayed at every later call, up to a bound on the backend's live graphs.

Precedent: vLLM's breakable capture (`vllm/compilation/breakable_cudagraph.py` at 9f0893f, Apache-2.0, after SGLang's
#19102), whose `BreakableCUDAGraphCapture` is ported here as `_Parts`. One capture drives the whole step. A call the
step makes for an eager family inside it ends the graph part captured so far, runs eagerly on the capture stream, is
recorded, and the next part begins; a replay walks the parts and the eager calls in order. The eager call must write
into buffers its caller made, since a value it returned would sit at another address at each replay. The warm-up is
three runs on a side
stream before the capture, the first of which compiles tilelang's kernels, then the capture on the same stream, in the
stage's device, since a capture on another device's stream records nothing. Changed from vLLM: the break is the port's
own `forward` with an eager variant, not a decorator on an operator; the eager call takes no argument, returns None and
is held by a weak reference, as the step itself is, so a captured step never keeps its stage model alive; the capture
runs in `thread_local` mode, so another thread's copy during a capture made mid-serve is not an error; one private pool
serves every live graph of the backend, which is safe while no two replay at once, and the priority context orders
every frame after the one before; a capture made when no graph lives takes a new pool, since torch drops a pool with
its last graph; and each graph part is captured with torch's fills of new tensors off, as the sampler's graphs are
(`sampling/graphs.py`). Under deterministic algorithms torch fills each tensor `torch.empty` makes, so a read before a
write shows as NaN; a V4 Flash verify chunk makes about 380 such tensors a layer, each fill a kernel a replay would
run, 2.5 to 2.9 ms of a 14- or 15-layer frame on an RTX PRO 6000. Every tensor a captured step makes is written before
it is read, and the eager twin keeps the fills, so GRAPH-1, which holds each replay to the twin's bits, shows a
captured read before a write. The warm-up runs and the eager calls between graph parts run under the process's own
setting. A capture past the bound raises `GraphBoundError` and serves nothing, rather than serving the step eagerly;
the bound counts the graphs that live, not every capture made, so a dropped stage model's graphs
leave the count. Left out: vLLM's weak references to the eager call's tensor arguments, since the call takes none, and
SGLang's executable dedup.
"""

import gc
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

import torch

from pluralis.engine.ports import BoundGraph, GraphVariant

# why: three warm-up runs before a capture: the first compiles each tilelang kernel's configuration, which
# must not happen inside a capture, and the field runs one to three
WARMUP_RUNS: Final = 3
# why: a capture made mid-serve, a second slot's, runs while the egress thread copies rows, and the default `global`
# mode would fail that thread's synchronising copy; `thread_local` fails only this thread's own
CAPTURE_MODE: Final = "thread_local"
# units: nanoseconds per microsecond
_NS_PER_US: Final = 1_000
# why: torch makes `fill_uninitialized_memory` a property by swapping this module's class, which its stubs don't show
_DETERMINISTIC: Final[Any] = torch.utils.deterministic


class GraphBoundError(RuntimeError):
    """A capture past the backend's bound on live graphs. The stage stops instead of serving the step eagerly, whose
    cost would enter every measurement as a graphed step's."""

    def __init__(self, bound: int, live: int, variant: GraphVariant) -> None:
        super().__init__(
            f"capturing {variant.family} {variant.key} would make {live + 1} live graphs, past the bound of {bound}"
        )


class GraphStepError(RuntimeError):
    """A graph step that breaks `GraphVariant`'s contract: another `fn` with a variant already captured, an argument
    or a return value where a replay can carry none, or an eager call whose owner let it go."""

    def __init__(self, variant: GraphVariant | None, detail: str) -> None:
        name = "an eager call" if variant is None else f"{variant.family} {variant.key}"
        super().__init__(f"{name}: {detail}")


@dataclass(frozen=True, slots=True)
class _Eager:
    """An eager call between two graph parts, held by a weak reference."""

    fn: weakref.ref[Callable[[], object]]

    def __call__(self) -> None:
        fn = self.fn()
        if fn is None:
            raise GraphStepError(None, "its owner let it go while its graph lives")
        fn()


class _Parts:
    """vLLM's `BreakableCUDAGraphCapture`: the graph parts and eager calls of one capture, in order."""

    def __init__(self, pool: torch.cuda._POOL_HANDLE) -> None:
        self.parts: list[Callable[[], None]] = []
        self.graphs: list[torch.cuda.CUDAGraph] = []
        self._pool = pool
        self._graph: torch.cuda.CUDAGraph | None = None
        self._filling = False

    def begin(self) -> None:
        """Start capturing the next graph part on the current stream, with torch's fills of new tensors off."""
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(pool=self._pool, capture_error_mode=CAPTURE_MODE)
        self._graph = graph
        self._filling = _DETERMINISTIC.fill_uninitialized_memory
        _DETERMINISTIC.fill_uninitialized_memory = False

    def end(self) -> None:
        """End the graph part being captured, record it, and put the process's fill setting back."""
        graph, self._graph = self._graph, None
        if graph is None:
            return
        try:
            graph.capture_end()
        finally:
            _DETERMINISTIC.fill_uninitialized_memory = self._filling
        self.graphs.append(graph)
        self.parts.append(graph.replay)

    def eager(self, fn: Callable[[], object]) -> None:
        """End the graph part, run `fn` eagerly on the capture stream, record it, and begin the next part."""
        self.end()
        if fn() is not None:
            raise GraphStepError(None, "it returned a value, which a replay would throw away")
        self.parts.append(_Eager(weakref.ref(fn)))
        self.begin()


@dataclass(frozen=True, slots=True, kw_only=True)
class _Captured:
    """One variant's capture: its parts in replay order, the CUDA graphs among them, the step it was captured from,
    held weakly, and how long its warm-up and capture took."""

    parts: tuple[Callable[[], None], ...]
    graphs: tuple[torch.cuda.CUDAGraph, ...]
    fn: weakref.ref[Callable[[], object]]
    capture_us: int

    def replay(self) -> None:
        for part in self.parts:
            part()


class CudaGraphs:
    """The graphs of one backend on `device`: a cache keyed weakly by variant, a capture stream, one private pool and
    the bound on live graphs."""

    def __init__(self, device: torch.device, *, bound: int) -> None:
        self._device = device
        self._bound = bound
        self._cache: weakref.WeakKeyDictionary[GraphVariant, _Captured] = weakref.WeakKeyDictionary()
        self._stream = torch.cuda.Stream(device)
        self._pool: torch.cuda._POOL_HANDLE | None = None
        self._local = threading.local()

    def run(self, variant: GraphVariant, fn: Callable[[], object]) -> None:
        """Replay `variant`'s capture, capturing `fn` first when the variant has none."""
        captured = self._cache.get(variant)
        if captured is None:
            captured = self._capture(variant, fn)
        elif captured.fn() is not fn:
            raise GraphStepError(variant, "it came with another fn than the one captured")
        captured.replay()

    def breaking(self) -> _Parts | None:
        """The capture this thread is making, whose eager calls end its graph parts, or None."""
        return getattr(self._local, "parts", None)

    def bound(self) -> tuple[BoundGraph, ...]:
        """Every live graph, by its variant's family and key, its graph parts and its capture time."""
        return tuple(
            BoundGraph(
                family=variant.family, key=variant.key, parts=len(captured.graphs), capture_us=captured.capture_us
            )
            for variant, captured in list(self._cache.items())
        )

    def _capture(self, variant: GraphVariant, fn: Callable[[], object]) -> _Captured:
        """Warm `fn` up and capture it on the capture stream, after the current stream's work and before its next."""
        live = len(self._cache)
        if live >= self._bound:
            raise GraphBoundError(self._bound, live, variant)
        started = time.monotonic_ns()
        current = torch.cuda.current_stream(self._device)
        self._stream.wait_stream(current)
        with torch.cuda.stream(self._stream):
            for _ in range(WARMUP_RUNS):
                fn()
            # invariant: only the capture stream is waited for, since a device-wide synchronisation would end another
            # backend's capture in the same process, as when the test kit's one-process ring runs three stages on one
            # GPU
            self._stream.synchronize()
            # why: a collection inside the capture can free a dropped stage model's graphs and pinned buffers, calls a
            # capture refuses; collecting first and pausing the collector keeps them outside it, as vLLM's capture does
            collecting = gc.isenabled()
            gc.collect()
            gc.disable()
            if self._pool is None or not self._cache:
                # why: torch's device and host caching allocators drop a pool once its last graph is gone, and a
                # capture into it then fails their assertion on its use count, so a capture with no graph alive takes
                # a new pool; decided after the collection, which can free a dropped stage model's last graphs
                self._pool = torch.cuda.graph_pool_handle()
            parts = _Parts(self._pool)
            self._local.parts = parts
            try:
                parts.begin()
                fn()
            finally:
                try:
                    parts.end()
                finally:
                    self._local.parts = None
                    if collecting:
                        gc.enable()
        current.wait_stream(self._stream)
        captured = _Captured(
            parts=tuple(parts.parts),
            graphs=tuple(parts.graphs),
            fn=weakref.ref(fn),
            capture_us=(time.monotonic_ns() - started) // _NS_PER_US,
        )
        self._cache[variant] = captured
        return captured
