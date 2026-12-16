"""The writes into an fp8 attention state on a CUDA device: a frame's bf16 rows quantised into the 584-byte rows of
`fp8_ds_mla` pages that an index names, in one Triton launch (`fp8_ds_mla.store_rows`).

Precedent: vLLM's `fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`, in vLLM 0.33.0's
`csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu` (Apache-2.0, vendored in `vendor/vllm/`), which writes a row of
this layout from the key-value it rotates, and `scatter_rows_kernel`, the bf16 state's write. The compressor's entries
are rotated before they're written, so vLLM's insert, which rotates, doesn't take them; this is its store of one row,
in Triton, one program a row: the 448 non-rotary values in seven blocks of 64, each block's largest magnitude floored
at 1e-4, its scale the power of two at or above that over 448 taken exactly from the fp32 bits as `act_quant` takes it,
each value times the scale's inverse rounded to e4m3; the 64 rotary bf16 values copied; the seven scale exponents and a
zero pad byte into the page's footer. The rows a call writes are distinct, so no two programs store to one place.
"""

# why: Triton reads a parameter's `tl.constexpr` annotation at runtime to compile it as a constant, which pyright can't
# read as a type on a module loaded through importlib; the module holds only the kernel and its launch
# pyright: reportInvalidTypeForm=false

import functools
import importlib
from typing import Any, Final

from torch import Tensor

# units: rows a page holds; values a row has before its rotary part; rotary values; values a scale block covers
PAGE_ROWS: Final = 64
NOPE: Final = 448
ROPE: Final = 64
BLOCK: Final = 64
# units: data bytes a row takes in its page (448 codes, 64 bf16 values), footer bytes a row takes, bytes a page takes
ROW_DATA: Final = NOPE + 2 * ROPE
ROW_FOOTER: Final = 8
PAGE_BYTES: Final = PAGE_ROWS * (ROW_DATA + ROW_FOOTER)
# why: the largest e4m3 magnitude and the floor `act_quant` puts under a block's largest magnitude
FP8_MAX: Final = 448.0
AMAX_FLOOR: Final = 1e-4


def launch(state: Tensor, index: Tensor, rows: Tensor, offset: int) -> None:
    """Write rows [1, n, 512] bf16, dense in their last dim, into the rows `offset` + `index` [n] int64 (contiguous,
    distinct) of the state [pages, 64, 584] uint8."""
    count = rows.size(1)
    _kernel()[(count,)](
        state,
        rows,
        index,
        offset,
        rows.stride(1),
        PAGE_ROWS=PAGE_ROWS,
        PAGE_BYTES=PAGE_BYTES,
        ROW_DATA=ROW_DATA,
        ROW_FOOTER=ROW_FOOTER,
        NOPE=NOPE,
        ROPE=ROPE,
        BLOCK=BLOCK,
        FP8_MAX=FP8_MAX,
        AMAX_FLOOR=AMAX_FLOOR,
    )


@functools.cache
def _kernel() -> Any:
    """The Triton kernel, which Triton compiles at its first launch."""
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

    @triton.jit
    def store_rows(  # noqa: PLR0913, PLR0917  # why: Triton passes a kernel's sizes as compile-time arguments
        state,
        rows,
        index,
        offset,
        row_stride,
        PAGE_ROWS: tl.constexpr,
        PAGE_BYTES: tl.constexpr,
        ROW_DATA: tl.constexpr,
        ROW_FOOTER: tl.constexpr,
        NOPE: tl.constexpr,
        ROPE: tl.constexpr,
        BLOCK: tl.constexpr,
        FP8_MAX: tl.constexpr,
        AMAX_FLOOR: tl.constexpr,
    ):
        row = tl.program_id(0)
        target = tl.load(index + row) + offset
        page = state + (target // PAGE_ROWS) * PAGE_BYTES
        slot = target % PAGE_ROWS
        source = rows + row * row_stride
        blocks = tl.arange(0, ROW_FOOTER)
        within = tl.arange(0, BLOCK)
        nope = blocks[:, None] < NOPE // BLOCK
        offsets = blocks[:, None] * BLOCK + within[None, :]
        values = tl.load(source + offsets, mask=nope, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(values), axis=1), AMAX_FLOOR)
        bits = (amax * (1.0 / FP8_MAX)).to(tl.int32, bitcast=True)
        exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        inverse = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
        codes = tl.clamp(values * inverse[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        data = page + slot * ROW_DATA
        tl.store(data + offsets, codes.to(tl.uint8, bitcast=True), mask=nope)
        rotary = tl.arange(0, ROPE)
        tl.store((data + NOPE).to(tl.pointer_type(tl.bfloat16)) + rotary, tl.load(source + NOPE + rotary))
        footer = page + PAGE_ROWS * ROW_DATA + slot * ROW_FOOTER
        tl.store(footer + blocks, tl.where(blocks < NOPE // BLOCK, exponent, 0).to(tl.uint8))

    return store_rows
