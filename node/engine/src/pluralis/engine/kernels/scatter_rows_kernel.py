"""The state writes on a CUDA device: a frame's rows written into the rows of a state tensor that an index names,
dst[0, index[i]] = src[0, i], in one Triton launch (`kernels.scatter_rows`).

Precedent: vLLM's `concat_and_cache_mla` (`csrc/cache_kernels.cu` in vLLM 0.33.0, Apache-2.0), which copies each
token's latent into the cache row its slot names, one block a token, with no sort and no bounds check. No released
kernel takes the state's layout as it is, [1, rows, width] tensors and an int64 row index, so this is the same copy in
Triton, one program for each row and block of up to 1,024 values. The rows a call writes are distinct, so no two
programs store to one place and the result doesn't depend on the order they run in. It replaces `index_copy_`, which
under the deterministic algorithms the CUDA backend turns on runs as a sorted `index_put_` of about 15 launches a
write. Triton loads through `importlib` at the first call, since only the `cuda` extra installs it.
"""

# why: Triton reads a parameter's `tl.constexpr` annotation at runtime to compile it as a constant, which pyright can't
# read as a type on a module loaded through importlib; the module holds only the kernel and its launch
# pyright: reportInvalidTypeForm=false

import functools
import importlib
from typing import Any, Final

from torch import Tensor

# why: a program copies up to 1,024 values of one row, so each row of the widest state write, a compressor's 1,024
# fp32 values, is one program
BLOCK_MAX: Final = 1024


def launch(dst: Tensor, index: Tensor, src: Tensor) -> None:
    """Write src [1, s, w] into the rows `index` [s] int64 of dst [1, n, w] in place; both are dense in their last
    dim, the index is contiguous, and the indices are distinct and below n."""
    rows, width = src.size(1), src.size(2)
    block = min(BLOCK_MAX, 1 << (width - 1).bit_length())
    _kernel()[rows, -(-width // block)](dst, src, index, dst.stride(1), src.stride(1), width, BLOCK=block)


@functools.cache
def _kernel() -> Any:
    """The Triton kernel, which Triton compiles at its first launch for each dtype and block."""
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

    @triton.jit
    def scatter_rows(dst, src, index, dst_row_stride, src_row_stride, width, BLOCK: tl.constexpr):
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        keep = cols < width
        target = tl.load(index + tl.program_id(0))
        values = tl.load(src + tl.program_id(0) * src_row_stride + cols, mask=keep)
        tl.store(dst + target * dst_row_stride + cols, values, mask=keep)

    return scatter_rows
