"""The sampler's three calls on a GPU, a slot's proposal, a round's verification and a draw table's window, each
captured once a shape as a CUDA graph, so a call queues as one replay instead of 40 to 70 kernel launches.

Eager torch launches about 40 kernels a top-p proposal at V4's 129,280 tokens and 70 a verification, and on an RTX PRO
6000 the host queued them slower than the GPU ran them: a top-p 0.95 proposal took 270 microseconds eager and 181
replayed, its verification 490 and 386, and the eager round at K = 5 2.19 ms against its bound of 1.44 ms, 2% of V4
Flash's 72 ms round. A window of draws, every 16 to 64 rounds, is about 60 small kernels, 350 microseconds of launches
eager on a Ryzen 7 7800X3D and 85 replayed. A graph runs the eager call's own kernels on the same shapes, so a replay
gives the eager call's bits (SAMPLER-14).

A capture leaves out torch's fills of uninitialized memory. Under deterministic algorithms torch fills a new tensor
before its kernel writes it, so a fill is work on no result: 21 of a top-p proposal's 87 kernels, about 10% of a K =
5 round at top-p 0.95 on an RTX 5090. The flag is process-wide, so it's off only for a capture, and a thread that
allocates meanwhile only skips its own fills; the eager calls and the stage's layers keep them.

A graph holds the call's inputs as tensors of its own. A call copies its tensors into them, fills the temperature and
top-p, float64 [] tensors on the device, only when they differ from the last call's, replays, and returns the graph's
outputs, which the next call of the same shape overwrites, so the caller copies what it keeps before then. A graph is
captured and replayed under its inputs' device, whatever the calling thread's current device is. The engine's worker
steps the tail outside the backend's forward, where a fresh thread's current device is the first GPU, and a capture
on another device's stream than its kernels' records none of them, so its replays would hand back the first call's
outputs (TAIL-3). The replay runs on the device's current stream, after the work queued there. The first call of a
shape captures it on the sampler's own stream on that device: three eager runs there, as torch's capture asks, a wait
for that stream alone, and the capture on it with the collector paused. A device-wide wait would end a capture another
backend makes on the same GPU, and a collection inside the capture could free a graph or page-locked memory, which a
capture refuses. Its error mode is the capturing thread's own, so the frame path's copy threads go on while the
worker captures. One sampler serves one tail's worker thread, whose sessions share its graphs: at most a proposal
graph for each drafting rule and cut, a verification graph for each cut and row count, 1 for a round without drafts
and K + 1 for one with them, and at temperature 0 a greedy graph of each in place of the cut's, and a window's graph
for each K.

Precedent: vLLM's CUDA graphs of its model's decode steps (`vllm/v1/worker/gpu_model_runner.py` and
`vllm/compilation/cuda_graph.py`, v0.32.0, Apache-2.0), captured once a batch shape, replayed with each step's inputs
copied into the captured buffers; each graph is warmed up and captured on one side stream in the stage's device. Kept:
one graph a shape, inputs copied in, outputs read before the next replay, the warm-up and the capture on one stream of
the inputs' device. Left out: the backend's bounded graph cache keyed by variant (`backends.cuda_graphs`), since the
sampler holds its own graphs, and vLLM's capture of the sampler, which it leaves eager.
"""

import gc
from collections.abc import Callable, Hashable, Sequence
from typing import Any, Final

import torch
from torch import Tensor

from pluralis.contracts.profile import DraftingRule
from pluralis.engine.sampling.device import proposal, rows_under, table_rows, verify_round
from pluralis.engine.sampling.rows import SamplingParams

# why: torch's capture asks for a few eager calls on the capture stream first, so lazily made state such as a
# library's workspace exists before the capture records its addresses
WARMUP_CALLS: Final = 3
# why: the frame path's copy threads go on while the worker captures, and the default `global` mode would fail their
# synchronising calls; `thread_local` fails only the capturing thread's own
CAPTURE_MODE: Final = "thread_local"
# why: torch makes `fill_uninitialized_memory` a property by swapping this module's class, which its stubs don't show
_DETERMINISTIC: Final[Any] = torch.utils.deterministic


def _captured(graph: torch.cuda.CUDAGraph, call: Callable[[], tuple[Tensor, ...]]) -> tuple[Tensor, ...]:
    """`call()`'s outputs, its kernels captured into `graph` on the current stream with the collector paused and
    torch's fills of new tensors off."""
    collecting = gc.isenabled()
    filling = _DETERMINISTIC.fill_uninitialized_memory
    gc.collect()
    gc.disable()
    _DETERMINISTIC.fill_uninitialized_memory = False
    try:
        graph.capture_begin(capture_error_mode=CAPTURE_MODE)
        try:
            return call()
        finally:
            graph.capture_end()
    finally:
        _DETERMINISTIC.fill_uninitialized_memory = filling
        if collecting:
            gc.enable()


class _Graph:
    """One call captured on its inputs' device and shapes, with its tensor inputs and its float64 [] scalars."""

    def __init__(
        self,
        call: Callable[..., tuple[Tensor, ...]],
        tensors: Sequence[Tensor],
        scalars: Sequence[float],
        stream: torch.cuda.Stream,
    ) -> None:
        self._device = stream.device
        with torch.cuda.device(self._device):
            self._graph = torch.cuda.CUDAGraph()
            self._tensors = [tensor.clone() for tensor in tensors]
            self._scalars = [torch.full((), value, dtype=torch.float64, device=self._device) for value in scalars]
            self._filled = list(scalars)
            current = torch.cuda.current_stream(self._device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(WARMUP_CALLS):
                    call(*self._tensors, *self._scalars)
                stream.synchronize()
                self._outputs = _captured(self._graph, lambda: call(*self._tensors, *self._scalars))
            current.wait_stream(stream)

    def run(self, tensors: Sequence[Tensor], scalars: Sequence[float]) -> tuple[Tensor, ...]:
        """The call's outputs on `tensors` and `scalars`, valid until the next run."""
        with torch.cuda.device(self._device):
            for captured, tensor in zip(self._tensors, tensors, strict=True):
                captured.copy_(tensor)
            for index, (captured, value) in enumerate(zip(self._scalars, scalars, strict=True)):
                if value != self._filled[index]:
                    captured.fill_(value)
                    self._filled[index] = value
            self._graph.replay()
        return self._outputs


def _proposal_call(rule: DraftingRule, cut: bool, greedy: bool) -> Callable[..., tuple[Tensor, ...]]:
    """A slot's proposal on (logits [V], draw [], temperature []) and a top-p [] when `cut`; when `greedy`, at
    temperature 0, whose point mass reads neither scalar."""

    def call(logits: Tensor, draw: Tensor, temperature: Tensor, top_p: Tensor | None = None) -> tuple[Tensor, ...]:
        if greedy:
            return proposal(logits, draw, rule, 0.0, None)
        return proposal(logits, draw, rule, temperature, top_p if cut else None)

    return call


def _verify_call(cut: bool, greedy: bool) -> Callable[..., tuple[Tensor, ...]]:
    """A round's verification on (logits, laws, drafts, acceptance, finals, temperature []), and a top-p [] when
    `cut`; when `greedy`, at temperature 0, whose point masses read neither scalar."""

    def call(
        logits: Tensor,
        laws: Tensor,
        drafts: Tensor,
        acceptance: Tensor,
        finals: Tensor,
        temperature: Tensor,
        top_p: Tensor | None = None,
    ) -> tuple[Tensor, ...]:
        if greedy:
            rows, nonfinite = rows_under(logits, 0.0, None)
        else:
            rows, nonfinite = rows_under(logits, temperature, top_p if cut else None)
        return (verify_round(rows, nonfinite, laws, drafts, acceptance, finals),)

    return call


def _table_call(width: int) -> Callable[..., tuple[Tensor, ...]]:
    """A draw table's window on (start, head, offsets, roles) at K = `width`."""

    def call(start: Tensor, head: Tensor, offsets: Tensor, roles: Tensor) -> tuple[Tensor, ...]:
        return table_rows(start, head, offsets, roles, width)

    return call


def _kind(params: SamplingParams) -> tuple[bool, bool]:
    """Whether a call under `params` cuts by top-p and whether it is greedy, at temperature 0, whose point mass takes
    no cut whatever the top-p; each pair has graphs of its own."""
    greedy = params.temperature == 0
    return params.top_p < 1 and not greedy, greedy


def _scalars(params: SamplingParams, cut: bool) -> tuple[float, ...]:
    """The scalars a captured call reads: the temperature, and top-p when it cuts."""
    return (params.temperature, params.top_p) if cut else (params.temperature,)


class SamplerGraphs:
    """One tail's captured sampler calls, a graph a kind, device and shape, made at each one's first call, and a
    capture stream a device, made at its first capture there."""

    def __init__(self) -> None:
        self._graphs: dict[Hashable, _Graph] = {}
        self._streams: dict[torch.device, torch.cuda.Stream] = {}

    def proposal(
        self, logits: Tensor, draw: Tensor, rule: DraftingRule, params: SamplingParams
    ) -> tuple[Tensor, Tensor, Tensor]:
        """`device.proposal` on a GPU's logits [V] and draw []: the law, its non-finite count and the draft, valid
        until the next proposal of the same shape."""
        cut, greedy = _kind(params)
        key = ("proposal", logits.device, logits.shape, logits.dtype, rule, cut, greedy)
        tensors, scalars = (logits, draw), _scalars(params, cut)
        graph = self._graphs.get(key) or self._capture(key, _proposal_call(rule, cut, greedy), tensors, scalars)
        law, nonfinite, draft = graph.run(tensors, scalars)
        return law, nonfinite, draft

    def verify(
        self,
        logits: Tensor,
        laws: Tensor,
        drafts: Tensor,
        acceptance: Tensor,
        finals: Tensor,
        params: SamplingParams,
    ) -> Tensor:
        """`device.verify_round` on a GPU's logits processed under `params`: the round's outcome, valid until the next
        verification of the same shape."""
        cut, greedy = _kind(params)
        key = ("verify", logits.device, logits.shape, logits.dtype, cut, greedy)
        tensors, scalars = (logits, laws, drafts, acceptance, finals), _scalars(params, cut)
        graph = self._graphs.get(key) or self._capture(key, _verify_call(cut, greedy), tensors, scalars)
        (outcome,) = graph.run(tensors, scalars)
        return outcome

    def table_rows(
        self, start: Tensor, head: Tensor, offsets: Tensor, roles: Tensor, width: int
    ) -> tuple[Tensor, Tensor]:
        """`device.table_rows` on a GPU's tensors, valid until the next call of the same K."""
        key = ("table", start.device, width)
        tensors = (start, head, offsets, roles)
        graph = self._graphs.get(key) or self._capture(key, _table_call(width), tensors, ())
        draws, uniforms = graph.run(tensors, ())
        return draws, uniforms

    def _capture(
        self,
        key: Hashable,
        call: Callable[..., tuple[Tensor, ...]],
        tensors: Sequence[Tensor],
        scalars: Sequence[float],
    ) -> _Graph:
        """The new graph of `key`, captured from `call` on the capture stream of the tensors' device."""
        device = tensors[0].device
        stream = self._streams.get(device)
        if stream is None:
            stream = self._streams[device] = torch.cuda.Stream(device)
        graph = self._graphs[key] = _Graph(call, tensors, scalars, stream)
        return graph
