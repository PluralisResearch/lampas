"""The frame path on a CUDA device, which page-locks each link's transport buffers once and copies a frame's rows
between the GPU and those buffers on copy streams, waiting on an event recorded after each copy.

Precedent: vLLM's CPU offload of the KV cache (`vllm/v1/kv_offload/cpu/host_register.py` and `gpu_worker.py` at
v0.32.0, Apache-2.0), which page-locks memory another owner allocated with `cudaHostRegister`, undoes its registrations
when one fails, and copies on streams of its own with an event per copy. Here the registration goes through torch's
own binding of the CUDA runtime (`torch.cuda.cudart()`), so no package joins the lock, and each transport buffer, at
most 16 MiB, is registered whole. Left out: vLLM's pageable fallback, since a pageable copy would then stand in for a
pinned one unseen. A registration the runtime refuses ends the link's setup with `PinningRefusedError` instead, and a
copy through a buffer that is not page-locked raises `UnpinnedBufferError`.

The hand-off contract between the stage's compute and these copies. The compute stream is the device's default stream.
A frame's kernels run on its operation's stream inside `CudaBackend.priority`, which waits for the default stream when
it opens and makes the default stream wait for it when it closes, so what is said here of the compute stream holds for
every frame's work:

- A frame's rows go to the host on the to-host stream, which first waits for the compute stream, so every kernel the
  worker issued before it handed the rows to the egress has finished. The egress releases the send buffer's view, and
  so lets the transport send the buffer, only after the copy's event. Waiting for the whole compute stream also waits
  for work issued after the rows; an event after each frame's rows, for the copy to wait on alone, is left out.
- A received frame's rows are copied onto the device on the to-device stream, into memory allocated on that stream.
  The compute stream waits for the copy's event before its first read, and the allocator keeps that memory from the
  to-device stream until the compute stream's work on it is done. The received frame, and with it its buffer and its
  credit, goes back to the transport only after the copy's event.
- Each copy blocks only the thread that asked for it until its own event has passed, the egress for the frame it is
  about to send and the worker for the rows it is about to compute on. No copy holds a stream back on the host.
"""

import threading
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Final

import torch
from torch import Tensor

from pluralis.engine.ports import LinkBuffers

# why: the CUDA runtime's cudaHostRegisterPortable, which makes a registration count as page-locked for every CUDA
# context of the process, so a copy sees the buffer pinned whichever context issues it
REGISTER_PORTABLE: Final = 1


class PinningRefusedError(RuntimeError):
    """The CUDA runtime refused to page-lock a transport buffer, so the link could carry frames to and from the GPU
    only through pageable copies, or refused to unlock one; the stage stops instead."""

    def __init__(self, call: str, address: int, length: int, reason: str) -> None:
        super().__init__(f"{call} refused the {length}-byte buffer at {address:#x}: {reason}")


class UnpinnedBufferError(RuntimeError):
    """A frame's bytes in memory that is not page-locked. Every link the engine serves is pinned before its first
    frame, so this is a link that was never pinned, and its copy would be pageable."""

    def __init__(self, address: int) -> None:
        super().__init__(f"the frame's bytes at {address:#x} are not page-locked; its link was never pinned")


def _cuda_runtime() -> Any:
    """torch's binding of the CUDA runtime. `torch.cuda.cudart` initialises CUDA first and raises where the binding is
    missing, so it never returns the None that torch's optional import lets its type carry."""
    return torch.cuda.cudart()


def _register(address: int, length: int) -> None:
    """Page-lock `length` bytes from `address`, or raise `PinningRefusedError` with the runtime's reason."""
    runtime = _cuda_runtime()
    status = runtime.cudaHostRegister(address, length, REGISTER_PORTABLE)
    if status != runtime.cudaError.success:
        raise PinningRefusedError("cudaHostRegister", address, length, runtime.cudaGetErrorString(status))


def _unregister(address: int, length: int) -> None:
    """Unlock what `_register` locked at `address`; a refusal means the engine's own bookkeeping broke."""
    runtime = _cuda_runtime()
    status = runtime.cudaHostUnregister(address)
    if status != runtime.cudaError.success:
        raise PinningRefusedError("cudaHostUnregister", address, length, runtime.cudaGetErrorString(status))


def _pinned(bytes_view: Tensor) -> Tensor:
    """`bytes_view`, a tensor over a transport buffer, once the CUDA runtime confirms its memory is page-locked."""
    if not bytes_view.is_pinned():
        raise UnpinnedBufferError(bytes_view.data_ptr())
    return bytes_view


@dataclass(frozen=True, slots=True)
class _Events:
    """One thread's two events. `ready` is recorded on the compute stream before a copy to the host waits for it,
    and `copied` is recorded after the thread's copy. A thread has one copy in flight at most and waits for `copied`
    before its next copy, so it records the same two events again for every copy."""

    ready: torch.cuda.Event = field(default_factory=torch.cuda.Event)
    copied: torch.cuda.Event = field(default_factory=torch.cuda.Event)


class FrameCopies:
    """A stage's frame copies on `device`, with the compute stream its forwards run on and one copy stream each way."""

    def __init__(
        self,
        device: torch.device,
        *,
        compute: torch.cuda.Stream,
        to_host: torch.cuda.Stream,
        to_device: torch.cuda.Stream,
    ) -> None:
        self._device = device
        self._compute = compute
        self._to_host = to_host
        self._to_device = to_device
        # why: an event made and destroyed per copy cost two CUDA calls and a Python object each, more than the copy of
        # a decode frame saved; each thread keeps its own, so no thread waits on another's copy
        self._threads = threading.local()

    @property
    def zeroed_send_buffers(self) -> bool:
        """False, since a frame's head and its device-to-host copy write every byte of the frame, which COPY-3 holds
        byte for byte, so the send buffer is not zeroed first."""
        return False

    @contextmanager
    def pin(self, link: LinkBuffers) -> Generator[None]:
        """Page-lock every buffer of `link` while the context is open; a refusal unlocks the buffers locked before it
        and raises `PinningRefusedError`. The context holds `link`, so its buffers stay in place until it closes."""
        with ExitStack() as locked:
            for address, length in link.buffer_regions():
                _register(address, length)
                locked.callback(_unregister, address, length)
            yield

    def write_rows(self, rows: Tensor, target: memoryview, offset: int) -> None:
        """The rows' bytes into the page-locked `target` from `offset` on, copied by the GPU after the compute stream's
        work so far, returning once the copy's event has passed."""
        events = self._events()
        payload = _pinned(torch.frombuffer(target, dtype=torch.uint8, offset=offset, count=rows.nbytes))
        with torch.cuda.stream(self._to_host):
            events.ready.record(self._compute)
            self._to_host.wait_event(events.ready)
            payload.copy_(rows.contiguous().view(torch.uint8).reshape(-1), non_blocking=True)
            events.copied.record(self._to_host)
        # invariant: `rows` and the tensor over the send buffer outlive the copy, which has finished once the event
        # has passed, so the allocator never hands the rows' memory on and the transport never sends early
        events.copied.synchronize()

    def read_rows(self, payload: memoryview, dtype: torch.dtype, shape: tuple[int, ...]) -> Tensor:
        """The rows in the page-locked `payload`, copied by the GPU into memory of their own on the device, returned
        once the copy's event has passed; the compute stream waits for that event before its first read."""
        # why: the tensor reads the received frame through its read-only export, which torch warns about once per
        # process; nothing writes through it, and it holds the frame until the copy has finished
        copied = self._events().copied
        source = _pinned(torch.frombuffer(payload, dtype=torch.uint8))
        with torch.cuda.stream(self._to_device):
            rows = torch.empty(source.numel(), dtype=torch.uint8, device=self._device)
            rows.copy_(source, non_blocking=True)
            copied.record(self._to_device)
        self._compute.wait_event(copied)
        rows.record_stream(self._compute)
        copied.synchronize()
        return rows.view(dtype).reshape(shape)

    def _events(self) -> _Events:
        """The calling thread's events, made at its first copy."""
        events: _Events | None = getattr(self._threads, "events", None)
        if events is None:
            events = _Events()
            self._threads.events = events
        return events
