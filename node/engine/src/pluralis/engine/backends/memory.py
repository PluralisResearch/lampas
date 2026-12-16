"""The device memory a stage's backend holds beyond the stage's tensors, read without a GPU, so admission and a stage's
memory budget can count it on the laptop and in CI.

torch keeps a cuBLAS workspace, of the size the CUBLAS_WORKSPACE_CONFIG variable names, for each pair of a thread's
cuBLAS handle and a stream it ran a matrix product on, beside the stage's weights and state: for the process's life,
except on a graph capture's stream, whose workspaces torch drops when the graph is reset. Each host thread takes its
own handle. `backend_bytes` declares the most a backend holds: none on the CPU; on a CUDA device one workspace for each
thread that runs a stage's matrix products (`config.MATMUL_THREADS`) on each stream it may run them on, the default
stream and each work stream, and with side streams, which a backend with graphs runs a verify chunk's chains on, the
capture stream and each chain stream (`side_streams`). The stream counts come from the streams
the backend makes and the size from the config as torch parses it (`parseChosenWorkspaceSize` in ATen's
CublasHandlePool.cpp), so neither is a literal here.
The config is an argument, since whoever starts a stage process sets it and the engine reads no environment; the gpu
lane's table, `tools/lanes.toml`, gives every stage process its value, the one source a caller reads. Precedent:
vLLM's memory profiling, which counts the bytes a worker holds outside its weights and cache before it sizes the
cache. Left out: the CUDA context and the loaded kernels' code, which sit outside the allocator and are measured on
each card (`plugins.contexts`), and the graphs' private memory pool, which grows with the graphs a stage captures and
which the measured headroom's residual holds.
"""

import re
from typing import Final

from pluralis.engine.backends.cuda import WORK_OPERATIONS
from pluralis.engine.backends.side_streams import CHAIN_STREAMS
from pluralis.engine.config import MATMUL_THREADS

# why: the environment variable cuBLAS reads its workspace sizes from, which whoever starts the process sets
WORKSPACE_VARIABLE: Final = "CUBLAS_WORKSPACE_CONFIG"
# why: torch's parse of the variable: each `:SIZE:COUNT` pair is COUNT buffers of SIZE KiB
_WORKSPACE_PAIR: Final = re.compile(r":([0-9]+):([0-9]+)")
_KIB: Final = 1024
# why: torch's names for the device types a stage's backend runs on
CPU: Final = "cpu"
CUDA: Final = "cuda"


class WorkspaceConfigError(ValueError):
    """A workspace config with no `:SIZE:COUNT` pair, for which torch would take a default this module can't name."""

    def __init__(self, config: str) -> None:
        super().__init__(f"{WORKSPACE_VARIABLE}={config!r} holds no :SIZE:COUNT pair")


class UnknownDeviceTypeError(ValueError):
    """A device type no stage backend runs on, so no declaration is known for it."""

    def __init__(self, device_type: str) -> None:
        super().__init__(f"no stage backend runs on {device_type!r}; the backends run on {CPU!r} and {CUDA!r}")


def cublas_workspace_bytes(config: str) -> int:
    """The bytes of one stream's cuBLAS workspace under `config`, the value of CUBLAS_WORKSPACE_CONFIG, as torch reads
    it: the sum over its `:SIZE:COUNT` pairs of COUNT buffers of SIZE KiB. A value with no pair is refused."""
    pairs = _WORKSPACE_PAIR.findall(config)
    if not pairs:
        raise WorkspaceConfigError(config)
    return sum(int(size) * _KIB * int(count) for size, count in pairs)


def backend_bytes(device_type: str, *, side_streams: bool, workspace_config: str) -> int:
    """The most device memory a stage's backend on `device_type` holds beyond the stage's tensors: none on the CPU; on
    a CUDA device one cuBLAS workspace under `workspace_config` for each of MATMUL_THREADS threads on each stream it
    may run a matrix product on, the default stream and each work stream, and with `side_streams` (a backend with
    graphs) the capture stream and the chain streams. Another device type is refused by name."""
    if device_type == CPU:
        return 0
    if device_type != CUDA:
        raise UnknownDeviceTypeError(device_type)
    streams = 1 + len(WORK_OPERATIONS) + (1 + CHAIN_STREAMS if side_streams else 0)
    return MATMUL_THREADS.value * streams * cublas_workspace_bytes(workspace_config)
