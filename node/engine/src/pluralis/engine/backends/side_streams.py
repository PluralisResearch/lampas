"""How a verify chunk's independent chains run beside its other kernels on CUDA streams inside a capture
(`ports.SERIAL` is the one-after-another form).

Precedent: stream capture across streams in CUDA's programming guide, where an event recorded on the capturing stream
forks a second stream into the capture and an event recorded on the second joins it back. A chain, such as DeepSeek
V4's attention compressor or indexer compressor, reads nothing the kernels issued after its spawn write before its
join, so on its own stream, forked from the stream current at the spawn and joined back before the kernel that reads
it, a replay runs it beside the rest. A chain is the same kernels on the same inputs as in one stream, so the bits are
the same. The streams are this adapter's, since CUDA synchronisation stays in the backend. Left out: a stream for each
position of a frame, since a frame's rows run as batched kernels over all its rows at once, and the fork outside a
capture, the eager twin's serial chains being what a replay is held to. Each thread that runs a matrix product on a
stream holds a cuBLAS workspace for that stream for the process's life, so the chains are bounded at CHAIN_STREAMS and
the backend declares a workspace for every thread and stream it may hold (`memory.backend_bytes`).
"""

from collections.abc import Callable
from typing import Final, override

import torch

from pluralis.engine.ports import SideStreams

# why: DeepSeek V4's two compressor chains, the attention's and the indexer's, the most any plugin spawns; each chain's
# stream keeps a cuBLAS workspace, which the backend's declaration counts (`memory.backend_bytes`)
CHAIN_STREAMS: Final = 2


class ChainBoundError(RuntimeError):
    """A chain past CHAIN_STREAMS, whose stream's cuBLAS workspace the backend's declared bytes don't cover."""

    def __init__(self, chain: str, held: tuple[str, ...]) -> None:
        super().__init__(f"chain {chain!r} would be a stream past the {CHAIN_STREAMS} chains {held} already hold")


class ForkedPieces(SideStreams):
    """The chains on side streams of `device`: `spawn` starts a chain on its own stream, forked from the current
    stream, at most CHAIN_STREAMS chains, and `join` makes the current stream wait for it. A chain's stream is made at
    its first spawn and kept for the backend's life."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._chains: dict[str, torch.cuda.Stream] = {}

    @override
    def spawn(self, chain: str, fn: Callable[[], None]) -> None:
        if chain not in self._chains and len(self._chains) >= CHAIN_STREAMS:
            raise ChainBoundError(chain, tuple(self._chains))
        stream = self._chains.setdefault(chain, torch.cuda.Stream(self._device))
        stream.wait_stream(torch.cuda.current_stream(self._device))
        with torch.cuda.stream(stream):
            fn()

    @override
    def join(self, chain: str) -> None:
        torch.cuda.current_stream(self._device).wait_stream(self._chains[chain])
