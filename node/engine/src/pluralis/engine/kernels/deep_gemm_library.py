"""DeepGEMM on a CUDA device: vLLM's fork at the commit vLLM 0.33.0 bundles (github.com/vllm-project/DeepGEMM at
0820030756945b2daec208e8e8255268360f337d, MIT), which `tools/gpu-setup` builds from source against the engine's torch,
with its JIT cache in a folder of the environment's own.

DeepGEMM compiles each kernel with nvcc at its first call of a shape and keeps it in that cache, so a stage runs each
kernel it serves once when it binds its kernels, at every row count its frames take (`fp8_wo_a.bind`,
`deep_gemm_fp8.bind`), and no request waits on nvcc. The engine launches
every DeepGEMM kernel with programmatic dependent launch off (`set_pdl(False)`), so a kernel starts only after the one
before it on the stream has finished, as the engine's own kernels do and as the released-kernel bake-off checked
DeepGEMM's. The setting is DeepGEMM's own process-wide flag, set once at the import.
"""

import functools
import importlib
from types import ModuleType
from typing import Final

MODULE: Final = "deep_gemm"


@functools.cache
def library() -> ModuleType:
    """DeepGEMM, imported at its first use, with programmatic dependent launch off for every kernel it launches."""
    deep_gemm = importlib.import_module(MODULE)
    deep_gemm.set_pdl(False)
    return deep_gemm
