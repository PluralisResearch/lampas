"""The cyclic garbage of a scenario: what reference cycles keep alive once the scenario is done with it.

CPython frees an object when its last reference goes, unless a reference cycle reaches it; then the object waits for
the cycle collector (the `gc` module), whose full collections run rarely in a long-lived process. A tensor that such a
cycle reaches outlives its last use until then, and on a GPU that is device memory no stage's measured headroom plans
for. `cyclic_garbage` runs a scenario with the collector off, so no collection the scenario would trigger frees a cycle
before it is counted, and then runs one collection that keeps what it finds instead of freeing it
(`gc.DEBUG_SAVEALL`). It counts the tensors in that garbage and their storages' bytes, then frees the garbage and reads
how far the CUDA caching allocator's requested bytes fell, which is 0 in a process that has not initialised CUDA. The
collection that frees it runs without `gc.DEBUG_SAVEALL`, even when the caller had set it to hunt a leak, since the
flag would save the garbage back into `gc.garbage`; the caller's flags come back after that collection.

Before the scenario it calls `torch.use_deterministic_algorithms` with the process's own settings, since the first
such call in a process imports `torch._inductor`, and every execution backend makes that call when it is built. The
import runs `torch.fx.wrap`, whose frame keeps itself in a local and, through `f_back`, every frame below it. Made
inside the scenario, the import would keep the stage being built alive until a collection, through a cycle that is
torch's own, which no stage object closes and no later stage makes again.

Precedent: CPython's `gc.DEBUG_SAVEALL`, which its documentation gives for debugging a leaking program, and PyTorch's
CUDA leak check (`torch.testing._internal.common_utils.CudaMemoryLeakCheck`), which collects and compares the caching
allocator's bytes around a test. Left out: naming the members of each cycle. A failure names the kinds of object the
garbage holds, and `gc.get_referrers` on one of them, under `gc.DEBUG_SAVEALL`, walks the cycle by hand.
"""

import gc
import types
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import torch

# why: the CUDA caching allocator's count of the bytes the code asked for, before it rounds them into blocks
REQUESTED: Final = "requested_bytes.all.current"
# why: the modules whose objects a failure names, beside frames and exceptions: asyncio's tasks, futures and timeouts,
# which a cancelled task's traceback holds, and every object of ours
NAMED_MODULES: Final = ("pluralis.", "asyncio.", "_asyncio")


@dataclass(frozen=True, slots=True, kw_only=True)
class CyclicGarbage:
    """What reference cycles kept alive once a scenario had returned: the tensors among it, the bytes of their
    storages, each storage counted once, the CUDA caching allocator's requested bytes that freeing it gave back, and
    the kinds of frame, exception, asyncio object and object of ours among it, sorted and comma-separated, which name
    the cycle a failure points at."""

    tensors: int
    tensor_bytes: int
    freed_device_bytes: int
    kinds: str


def cyclic_garbage[**P](scenario: Callable[P, object], /, *args: P.args, **kwargs: P.kwargs) -> CyclicGarbage:
    """Run `scenario(*args, **kwargs)` with the cycle collector off and return what reference cycles kept alive once
    it had returned; that garbage is freed before this returns, under a caller's `gc.DEBUG_SAVEALL` too, and the
    collector is on or off with the flags it had, however the scenario ended."""
    # why: the first call in a process imports torch._inductor, whose import keeps every frame below it alive through
    # torch.fx.wrap's frame; made here, those frames are this call's callers, which hold no stage, and the collection
    # below frees them before the scenario starts. The call keeps the process's settings as they are
    torch.use_deterministic_algorithms(
        torch.are_deterministic_algorithms_enabled(), warn_only=torch.is_deterministic_algorithms_warn_only_enabled()
    )
    gc.collect()
    collecting, flags, start = gc.isenabled(), gc.get_debug(), len(gc.garbage)
    gc.disable()
    try:
        scenario(*args, **kwargs)
        gc.set_debug(flags | gc.DEBUG_SAVEALL)
        gc.collect()
        found = gc.garbage[start:]
        del gc.garbage[start:]
        # why: a caller's own DEBUG_SAVEALL would make the collection that frees the garbage save it back into
        # gc.garbage, so that collection runs without the flag, and the caller's flags come back once it has run
        gc.set_debug(flags & ~gc.DEBUG_SAVEALL)
        storages = {
            (value.device, value.untyped_storage().data_ptr()): value.untyped_storage().nbytes()
            for value in found
            if isinstance(value, torch.Tensor)
        }
        tensors = sum(isinstance(value, torch.Tensor) for value in found)
        kinds = ", ".join(sorted({kind for kind in map(_kind, found) if kind is not None}))
        before = _requested_bytes()
        del found
        gc.collect()
        freed = before - _requested_bytes()
    finally:
        del gc.garbage[start:]
        gc.set_debug(flags)
        if collecting:
            gc.enable()
    return CyclicGarbage(tensors=tensors, tensor_bytes=sum(storages.values()), freed_device_bytes=freed, kinds=kinds)


def _kind(value: object) -> str | None:
    """The name a failure gives one object of the garbage: a frame by its function's qualified name, an exception,
    an asyncio object or an object of ours by its type's; None for anything else, containers, functions and tensors
    among them."""
    if isinstance(value, types.FrameType):
        return f"frame {value.f_code.co_qualname}"
    kind = type(value)
    if issubclass(kind, BaseException) or kind.__module__.startswith(NAMED_MODULES):
        return kind.__qualname__
    return None


def _requested_bytes() -> int:
    """The bytes the CUDA caching allocator holds as requested, summed over the devices; 0 before the process
    initialises CUDA, when no tensor can be on a device."""
    if not torch.cuda.is_initialized():
        return 0
    return sum(int(torch.cuda.memory_stats(device).get(REQUESTED, 0)) for device in range(torch.cuda.device_count()))
