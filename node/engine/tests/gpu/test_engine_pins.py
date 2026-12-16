"""A stage cancelled while it page-locks one of its links, on one CUDA device (PIN-2 in the gpu lane).

The stage holds every layer of the tiny DeepSeek V4 on the GPU through the CUDA backend and links to itself over the
memory adapter, as the one-process ring's node does. `Engine.serve` pins its successor's link before the stage's
threads start, and the ingress thread pins its predecessor's link once it has accepted it. Each pin page-locks the
link side's buffers, one registration with the CUDA runtime per buffer, through torch's binding of the runtime
(`torch.cuda.cudart`). That binding is the one part replaced. Its stand-in passes every call on to the runtime and
keeps the runtime's answers, so the regions it has locked and not unlocked are the ones still page-locked. It also
holds one link side's first registration until the test releases it, as the runtime holds the thread that asked while
it locks a production link side's 64 MiB. The engine, the backend, the links and the locking itself are real.
"""

import asyncio
import itertools
import threading
import uuid
from pathlib import Path
from typing import Any, Final

import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.contracts.transports import dial_address
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.config import MAX_SESSIONS
from pluralis.engine.engine import Engine
from pluralis.engine.frames.codec import FrameCodec
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.stage.stage import Stage
from pluralis.engine.state.pool import StatePool
from pluralis.telemetry.sink import EVENTS_FILE, open_sink
from pluralis.testing.manifests import RingStage, manifest
from pluralis.transport import Transport

CUDA: Final = torch.device("cuda", 0)
PATIENCE_S: Final = 10.0
# units: frames in each priority's window of the stage's links, one buffer per frame
DECODE_WINDOW: Final = 1
PREFILL_WINDOW: Final = 1
# why: a link side reports one region per buffer, decode's then prefill's, and its pin locks them in that order
REGIONS: Final = DECODE_WINDOW + PREFILL_WINDOW
# why: `serve` pins its successor's link before the stage's threads start and the ingress thread pins its
# predecessor's after, so the successor's regions are locked first
PIN_ORDER: Final = ("successor", "predecessor")


class HeldRuntime:
    """torch's binding of the CUDA runtime with the pin of the `held` link side held. Every call goes on to the
    runtime, and the regions it has locked and not unlocked are kept from its answers. The held side's first
    registration waits until `released` is set, for PATIENCE_S at most, and `held_until_released` says whether the
    release ended that wait. `opened` is set once the side's last registration has succeeded, which opens its pin."""

    def __init__(self, runtime: Any, held: str) -> None:
        self._runtime = runtime
        self._first = PIN_ORDER.index(held) * REGIONS
        self._calls = itertools.count()
        self._locked: list[int] = []
        self.holding = threading.Event()
        self.released = threading.Event()
        self.opened = threading.Event()
        self.held_until_released = False

    def cudaHostRegister(self, address: int, length: int, flags: int) -> Any:
        """The runtime's registration of `length` bytes from `address`, after the hold when it is the held side's
        first."""
        call = next(self._calls)
        if call == self._first:
            self.holding.set()
            self.held_until_released = self.released.wait(PATIENCE_S)
        status = self._runtime.cudaHostRegister(address, length, flags)
        succeeded = status == self._runtime.cudaError.success
        if succeeded:
            self._locked.append(address)
        if succeeded and call == self._first + REGIONS - 1:
            self.opened.set()
        return status

    def cudaHostUnregister(self, address: int) -> Any:
        """The runtime's unregistration of the region at `address`."""
        status = self._runtime.cudaHostUnregister(address)
        # why: a pin that a stage of an earlier case leaked closes when that stage is collected, which can happen while
        # this stand-in is installed, and the region it unlocks was never this stage's
        if status == self._runtime.cudaError.success and address in self._locked:
            self._locked.remove(address)
        return status

    def __getattr__(self, name: str) -> Any:
        """Every other name of the binding from the runtime itself, its error codes and their strings among them."""
        return getattr(self._runtime, name)

    def locked(self) -> tuple[int, ...]:
        """The addresses of the regions the runtime has locked and not unlocked, in the order they were locked."""
        return tuple(self._locked)


def stage_engine(backend: CudaBackend, record_dir: Path) -> Engine:
    """One stage of every layer of the tiny V4 on `backend`, linked to itself over the memory adapter at windows of
    one frame. It runs no coordinator role, since no frame flows before the cancellation."""
    ring = manifest(
        [
            RingStage(
                node_id="node-0",
                address=f"memory-{uuid.uuid4().hex}:1",
                layer_start=0,
                layer_end=DEEPSEEK_V4_TINY.layers,
            )
        ]
    )
    plugin = DeepSeekV4Plugin()
    model = plugin.load_stage(ring, 0, backend)
    spec = plugin.spec(ring.model_id)
    pool = StatePool(model, ring.profile.draft_length, MAX_SESSIONS.value, recurrent=spec.recurrent_state)
    transport = Transport(
        "memory",
        dial_address(ring.stages[0].address),
        decode_window=DECODE_WINDOW,
        prefill_window=PREFILL_WINDOW,
    )
    return Engine(
        manifest=ring,
        stage_index=0,
        transport=transport,
        stage=Stage(model, pool, backend),
        codec=FrameCodec(spec, head=True, copies=backend),
        backend=backend,
        sink=open_sink(record_dir / EVENTS_FILE),
        clock=SystemClock(),
    )


async def cancelled_while_held(engine: Engine, runtime: HeldRuntime) -> tuple[bool, bool]:
    """Serve, cancel the serving once the held registration waits, and wait for the serving to end and for the held
    side's pin to open. Returns whether the serving ended cancelled and whether that pin opened."""
    serving = asyncio.create_task(engine.serve(asyncio.Event(), asyncio.Event()))
    await asyncio.to_thread(runtime.holding.wait, PATIENCE_S)
    # why: the cancel reaches `serve` through a callback that the cancel schedules after this one, and callbacks run in
    # the order they were scheduled, so the hold ends in the loop pass that throws the cancellation into `serve`, just
    # before the throw, however late this coroutine runs
    asyncio.get_running_loop().call_soon(runtime.released.set)
    serving.cancel()
    await asyncio.wait([serving], timeout=PATIENCE_S)
    opened = await asyncio.to_thread(runtime.opened.wait, PATIENCE_S)
    return serving.cancelled(), opened


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, bounded at the graphs of the stage of every layer a test's engine loads."""
    ring = manifest(
        [RingStage(node_id="node-0", address="127.0.0.1:9", layer_start=0, layer_end=DEEPSEEK_V4_TINY.layers)]
    )
    return CudaBackend(CUDA, graphs=True, graph_bound=DeepSeekV4Plugin().graph_count(ring, 0))


@pytest.mark.assertion("PIN-2")
@pytest.mark.parametrize(
    "held",
    [
        pytest.param("successor", id="the-successor-pin-held"),
        pytest.param("predecessor", id="the-predecessor-pin-held"),
    ],
)
def test_a_stage_cancelled_while_it_pins_a_link_leaves_no_buffer_page_locked(backend, monkeypatch, tmp_path, held):
    """A stage whose serving is cancelled while the CUDA runtime is still page-locking one of its link sides ends
    cancelled once that side's pin has opened, with no buffer of either link left page-locked. The held side is the
    successor's, pinned before any thread starts, or the predecessor's, pinned in the ingress thread. A stage that
    closed its pins before that registration finished would leave the link's buffers page-locked after it stopped,
    64 MiB per link side at the production windows for as long as the process lives, and one that swallowed the
    cancellation would serve on."""
    runtime = HeldRuntime(torch.cuda.cudart(), held)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    engine = stage_engine(backend, tmp_path)
    cancelled, opened = asyncio.run(cancelled_while_held(engine, runtime))
    assert (runtime.held_until_released, opened, cancelled, runtime.locked()) == (True, True, True, ())
