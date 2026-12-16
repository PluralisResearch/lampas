"""The matrix product on a CUDA device whose rows don't depend on the call's row count, thinking-machines'
`matmul_persistent` behind a typed wrapper.

Precedent: `batch_invariant_ops/batch_invariant_ops.py` of thinking-machines-lab/batch_invariant_ops (MIT), vendored
byte for byte in `vendor/batch_invariant_ops/` (VENDOR-1), the original of vLLM's and SGLang's batch-invariant modes.
Its persistent Triton GEMM computes every output tile with one tile shape per dtype and adds the reduction's blocks in
order, so each row's result is the same whatever number of rows the call holds. Qwen3.5's stages run it so a verify
frame's K + 1 rows give each row the bits a frame of one row gives it. The wrapper computes x times the weight
transposed, as `F.linear` does, its leading dims flattened into the GEMM's rows, the weight read through a transposed
view with no copy. Left out: the file's batch-invariant mode, which replaces torch's `aten::mm` and three other
operators for every CUDA call in the process; the engine calls the GEMM where its layer code multiplies and leaves
every other caller in the process on torch's own kernels. The module loads when a stage starts (`bindings`), or at the
first call outside a stage, since Triton comes only with the CUDA build of torch.
"""

import functools
import importlib
from types import ModuleType
from typing import Final

from torch import Tensor

from pluralis.engine.kernels.binding import KernelBinding

BATCH_INVARIANT_OPS: Final = "pluralis.engine.kernels.vendor.batch_invariant_ops.batch_invariant_ops"
# why: the operator of `pluralis.engine.kernels` this GEMM computes, and the vendored function the wrapper calls
LINEAR: Final = "linear"
GEMM_FUNCTION: Final = "batch_invariant_ops.matmul_persistent"


@functools.cache
def _ops() -> ModuleType:
    """thinking-machines' batch-invariant ops, imported at the first product on a CUDA device."""
    return importlib.import_module(BATCH_INVARIANT_OPS)


def bindings() -> tuple[KernelBinding, ...]:
    """The GEMM, loaded now as a stage loads it before it serves; `matmul_persistent` fixes its tile for each dtype in
    its code, so it has no configuration to report."""
    _ops()
    return (KernelBinding(operator=LINEAR, kernel=GEMM_FUNCTION, config=""),)


def linear(x: Tensor, weight: Tensor) -> Tensor:
    """x [..., k] times weight [n, k] transposed, [..., n] in x's dtype, each row the same bits at any row count
    (`matmul_persistent` at its tile for x's dtype)."""
    width = x.size(-1)
    product = _ops().matmul_persistent(x.reshape(-1, width), weight.t())
    return product.view(*x.shape[:-1], weight.size(0))
