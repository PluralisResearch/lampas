"""A frame's work on the CUDA backend's decode and prefill streams, and its order with the work around it (STREAM-1),
and the device memory the backend holds beyond its stage's tensors against what it declares (HELD-1).

`CudaBackend.priority` runs a frame's work on its operation's stream, decode at the device's greatest priority and
prefill at its least. Opening it makes that stream wait for the stream then current, and closing it makes the current
stream wait for the work stream, so a frame runs after the work before it, and the work after it sees its results: the
tail's step on the worker thread, and the egress's copy of the rows to the host, which waits for the default stream
(`backends.cuda_frames`). The ordering cases hold one stream busy with a GPU spin (`torch.cuda._sleep`, which torch's
own stream tests use) right before the write the other side must wait for, so work that ran out of order would read
the values from before the spin. The spin sits inside the case, not before a stage's frame, because DeepSeek V4's
mixture of experts reads the host to route, so a frame's `execute` waits out a spin queued before it on its stream.
The stage case runs a body stage's frame of four positions, decoded by the codec from a page-locked link as the
ingress decodes it, through `Stage.execute`, and reads the stream the frame's rows were allocated for from the CUDA
caching allocator's snapshot, since the allocator keeps each stream's blocks apart. No part of the engine is replaced.
"""

import subprocess
import sys
import uuid
from typing import Final

import pytest
import torch

from pluralis.cli import models
from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.backends.memory import WORKSPACE_VARIABLE, backend_bytes, cublas_workspace_bytes
from pluralis.engine.backends.side_streams import CHAIN_STREAMS, ChainBoundError, ForkedPieces
from pluralis.engine.config import MAX_SESSIONS
from pluralis.engine.frames.codec import FrameCodec
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.stage.stage import Stage
from pluralis.engine.state.pool import StatePool
from pluralis.testing.frames import build_frame
from pluralis.testing.manifests import MODEL_ID, RingStage, manifest
from pluralis.transport import Transport

CUDA: Final = torch.device("cuda", 0)
SPEC = DeepSeekV4Plugin().spec(MODEL_ID)
PATIENCE_S = 10.0
# units: GPU clock cycles torch.cuda._sleep spins for, 0.1 to 0.3 s at the 1 to 3 GHz an RTX 5090 or RTX PRO 6000 runs
# at, far longer than the host takes to issue what follows
SPIN_CYCLES = 300_000_000
# why: a frame of four positions, the verify frame of K = 3
POSITIONS = 4
# why: the ring lane's body stage of the tiny V4, layers 3 and 4, a plain compressor and an indexer, neither the
# embedding nor the output head, so its frame carries hidden rows each way
BODY: Final = 1
RING: Final = manifest(
    [
        RingStage(node_id=name, address="127.0.0.1:9", layer_start=start, layer_end=end)
        for name, start, end in DEEPSEEK_V4_TINY.partition
    ]
)


def seeded_rows(seed: int) -> torch.Tensor:
    """A frame's hidden rows of the tiny model on the host, [4, 4, 256] in bf16, drawn from `seed` with the sign and
    the exponent's top bit cleared, so every value is finite and below 2."""
    count = POSITIONS * SPEC.position_shape[0] * SPEC.position_shape[1]
    drawn = torch.randint(0, 2**15, (count,), dtype=torch.int16, generator=torch.Generator().manual_seed(seed))
    return (drawn & 0x3FFF).view(torch.bfloat16).reshape(POSITIONS, *SPEC.position_shape)


def bits(rows: torch.Tensor) -> bytes:
    """The bytes of `rows`, wherever they are, in row-major order."""
    return rows.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def copied_to_host(backend: CudaBackend, rows: torch.Tensor) -> bytes:
    """The bytes the backend's row copy, the egress's, puts into page-locked host memory from `rows` on the GPU."""
    host = torch.empty(rows.nbytes, dtype=torch.uint8, pin_memory=True)
    backend.write_rows(rows, memoryview(host.numpy()), 0)
    return host.numpy().tobytes()


def written_behind_a_spin(backend: CudaBackend, operation: Operation, source: torch.Tensor) -> bytes:
    """`source` written on the operation's stream behind a spin inside the context, then copied to the host by the
    egress's copy as soon as the context closes."""
    rows = torch.zeros_like(source)
    torch.cuda.synchronize(CUDA)
    with backend.priority(operation):
        torch.cuda._sleep(SPIN_CYCLES)
        rows.copy_(source)
    return copied_to_host(backend, rows)


def read_inside_after_a_spin(backend: CudaBackend, operation: Operation, source: torch.Tensor) -> bytes:
    """`source` written on the current stream behind a spin, then read inside the context on the operation's stream,
    the read's result taken once the device is idle."""
    rows, seen = torch.zeros_like(source), torch.zeros_like(source)
    torch.cuda.synchronize(CUDA)
    torch.cuda._sleep(SPIN_CYCLES)
    rows.copy_(source)
    with backend.priority(operation):
        seen.copy_(rows)
    torch.cuda.synchronize(CUDA)
    return bits(seen)


def allocation_stream(tensor: torch.Tensor) -> int:
    """The stream, as its CUDA handle, that the caching allocator made the segment holding `tensor` for."""
    address = tensor.data_ptr()
    for segment in torch.cuda.memory_snapshot():
        if segment["address"] <= address < segment["address"] + segment["total_size"]:
            return segment["stream"]
    raise LookupError(address)


def frame_plan(operation: Operation) -> Plan:
    """A plan of one row of four positions from position 0 for a new session."""
    row = PlanRow(
        session_id=f"s-{operation.value}",
        session_epoch=1,
        start_position=0,
        position_count=POSITIONS,
        tap_count=POSITIONS,
        token_ids=tuple(range(1, POSITIONS + 1)),
    )
    return Plan(ring_epoch=1, fencing_token=1, plan_id=1, operation=operation, rows=(row,), released_sessions=())


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with its decode and prefill streams, bounded at the body stage's graphs."""
    return CudaBackend(CUDA, graphs=True, graph_bound=DeepSeekV4Plugin().graph_count(RING, BODY))


@pytest.fixture(scope="module")
def body(backend: CudaBackend) -> tuple[Stage, FrameCodec]:
    """The ring lane's body stage on the GPU, its state pool built as the composition root builds it, and its codec."""
    model = DeepSeekV4Plugin().load_stage(RING, BODY, backend)
    pool = StatePool(model, RING.profile.draft_length, MAX_SESSIONS.value, recurrent=SPEC.recurrent_state)
    return Stage(model, pool, backend), FrameCodec(SPEC, head=False, copies=backend)


OPERATIONS = (pytest.param(Operation.DECODE, id="decode"), pytest.param(Operation.PREFILL, id="prefill"))


@pytest.mark.assertion("STREAM-1")
@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize(
    "ordered",
    [
        pytest.param(written_behind_a_spin, id="the-egress-copy-after-the-frame"),
        pytest.param(read_inside_after_a_spin, id="the-frame-after-the-work-before-it"),
    ],
)
def test_a_frames_stream_is_ordered_with_the_work_before_and_after_it(backend, operation, ordered):
    """Rows a frame writes on its stream reach the host through the egress's copy as written, and a frame reads what
    the current stream wrote before the context opened, though the writer sat behind a spin. A context that left out
    its closing wait would let the egress copy, and the tail's step read, rows the frame's stream had not yet written,
    and one that left out its opening wait would run a frame before the state resets and copies issued ahead of it."""
    source = seeded_rows(seed=11).to(CUDA)
    assert ordered(backend, operation, source) == bits(source)


@pytest.mark.assertion("STREAM-1")
@pytest.mark.parametrize("operation", OPERATIONS)
def test_a_body_stages_frame_computes_on_a_stream_of_its_operations_priority(backend, body, operation):
    """A body stage's frame of four positions, decoded from a page-locked link, comes out of `Stage.execute` in
    memory the allocator made for a stream other than the default one, at the device's greatest priority for decode
    and its least for prefill. A stage that ran a frame outside the backend's priority, or under the other operation's,
    would compute decode and prefill on one stream, and a prompt chunk would hold a decode frame back once frames
    overlap."""
    stage, codec = body
    least, greatest = torch.cuda.default_stream(CUDA).priority_range()
    name = uuid.uuid4().hex
    sender = Transport("memory", f"s-{name}", decode_window=1, prefill_window=1)
    receiver = Transport("memory", f"r-{name}", decode_window=1, prefill_window=1)
    outbound = sender.open(receiver.address, PATIENCE_S)
    inbound = receiver.accept(PATIENCE_S)
    frame = build_frame(frame_plan(operation), seeded_rows(seed=12), ())
    with backend.pin(outbound), backend.pin(inbound):
        buffer = outbound.acquire_buffer(operation.value, len(frame), PATIENCE_S)
        with memoryview(buffer) as view:
            view[:] = frame
        outbound.send(buffer).wait(PATIENCE_S)
        output = stage.execute(codec.decode(inbound.receive(PATIENCE_S), 0))
    assert output.hidden is not None
    stream = allocation_stream(output.hidden)
    priority = torch.cuda.ExternalStream(stream, device=CUDA).priority
    expected = greatest if operation is Operation.DECODE else least
    assert (stream != torch.cuda.default_stream(CUDA).cuda_stream, priority) == (True, expected)


# why: a fresh process, so no workspace an earlier test's streams took is counted: the tiny V4's head stage at K = 7,
# whose ratio-4 layer spawns both compressor chains in a verify chunk, loads and warms its first slot on the main
# thread, then a worker thread makes a second session's slot, capturing its decode steps, and serves a prefill frame
# and decode frames one position at a time on their streams and a verify chunk of 8 rows with graphs on each slot; the
# stage is freed and the bytes the allocator still holds are printed
# why: the (thread, stream) pairs the probe runs matrix products on: the main thread warms the first slot on the
# default stream, captures its decode steps and every chunk the slot can meet on the capture stream, and runs each
# chunk's compressor chains on its own chain stream (2 + CHAIN_STREAMS); the worker warms the second slot on the
# default stream, captures its decode steps and the verify chunk, whose batched kernels take every row at once, on the
# capture stream, and runs each of the chunk's compressor chains on its own chain stream (2 + CHAIN_STREAMS); the
# prefill and decode streams only replay graphs and copy rows
HELD_PAIRS: Final = 2 * (2 + CHAIN_STREAMS)
HELD_PROBE: Final = """
import gc
import threading
import torch
from pluralis.contracts.plan import Operation
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.testing.manifests import DEEPSEEK_V4_TINY, RingStage, manifest, profile

DRAFTS = 7
stages = [RingStage(node_id=name, address="127.0.0.1:9", layer_start=start, layer_end=end)
          for name, start, end in DEEPSEEK_V4_TINY.partition]
ring = manifest(stages, execution=profile(draft_length=DRAFTS))
backend = CudaBackend(torch.device("cuda", 0), graphs=True, graph_bound=DeepSeekV4Plugin().graph_count(ring, 0))
stage = DeepSeekV4Plugin().load_stage(ring, 0, backend)
held = []


def serve():
    first, second = stage.new_state(DRAFTS), stage.new_state(DRAFTS)
    for state in (first, second):
        with backend.priority(Operation.PREFILL):
            stage.run(state, 0, list(range(1, 17)), None)
        with backend.priority(Operation.DECODE):
            for position in range(16, 20):
                stage.run(state, position, [position], None)
            stage.run(state, 20, list(range(1, DRAFTS + 2)), None)
        held.append(state)
    torch.cuda.synchronize()


worker = threading.Thread(target=serve)
worker.start()
worker.join()
del stage, held
gc.collect()
torch.cuda.empty_cache()
print(torch.cuda.memory_allocated())
"""


@pytest.mark.assertion("HELD-1")
def test_a_backend_holds_no_more_than_it_declares_once_its_stage_is_gone():
    """Once a stage loaded on one thread and served on another, prefill, decode and a verify chunk with both
    compressor chains on two slots, is freed, its backend still holds exactly one cuBLAS workspace for each (thread,
    stream) pair the workload ran a matrix product on, HELD_PAIRS of them, and no more than `backend_bytes` declares
    for the workspace config the gpu lane gives every stage process (`tools/lanes.toml`). A backend that ran products
    on a thread or stream the count leaves out, such as a stream made per call, one more chain or the sampler's
    stream, would hold more, and a stage budgeted by the declaration could run out of memory on its card."""
    probe = subprocess.run([sys.executable, "-c", HELD_PROBE], check=True, capture_output=True, text=True)
    held = int(probe.stdout.split()[-1])
    config = models.table().gpu_environment[WORKSPACE_VARIABLE]
    assert held == HELD_PAIRS * cublas_workspace_bytes(config)
    assert held <= backend_bytes("cuda", side_streams=True, workspace_config=config)


@pytest.mark.assertion("HELD-1")
def test_a_chain_past_the_bound_is_refused_before_its_stream_runs_anything():
    """With CHAIN_STREAMS chains held, a chain of another name is refused, its piece never run, since its stream's
    workspace would sit outside the backend's declaration; a held chain's name runs again on its stream."""
    pieces = ForkedPieces(CUDA)
    ran: list[str] = []
    for chain in range(CHAIN_STREAMS):
        pieces.spawn(f"chain-{chain}", lambda chain=chain: ran.append(f"chain-{chain}"))
    with pytest.raises(ChainBoundError, match=r"chain 'one-more' would be a stream past the"):
        pieces.spawn("one-more", lambda: ran.append("one-more"))
    pieces.spawn("chain-0", lambda: ran.append("chain-0 again"))
    assert ran == [*(f"chain-{chain}" for chain in range(CHAIN_STREAMS)), "chain-0 again"]
