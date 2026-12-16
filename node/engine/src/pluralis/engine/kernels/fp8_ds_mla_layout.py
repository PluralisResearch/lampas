"""The parts of the fp8 attention state's kernel (`fp8_ds_mla`) that run without a GPU: the page layout a layer's state
is allocated in, the pages a state of n rows takes, and the attention shapes the kernel was measured at, which a
layer's state and a stage's memory declaration read on any device (`plugins.deepseek_v4.state`, `memory`).

A row is FlashInfer's 584-byte `fp8_ds_mla` row, the layout vLLM's DeepSeek V4 keeps its cache in and FlashInfer's
`FooterScaleLayout` reads: the 448 non-rotary values as e4m3 codes, the 64 rotary values in bf16, then in the page's
footer the 7 scale exponents as UE8M0 bytes and a zero pad. Rows come in pages of 64, [pages, 64, 584] uint8, and row n
sits at page n // 64, slot n % 64. `fp8_ds_mla` holds the CUDA kernel, its launcher and its binding, which run only on
a CUDA device.
"""

from typing import Final

# why: the kernel is written for V4's attention head, 512 values with the last 64 rotated and the first 448 in seven
# scale blocks of 64 (`KVCacheTraits<DSV4>`), and the bake-off ran V4 Flash's 64 heads and V4 Pro's 128
HEAD_DIM: Final = 512
ROPE_DIM: Final = 64
MEASURED_HEADS: Final = frozenset({64, 128})
# units: rows a page holds, and bytes a row takes (448 e4m3 codes, 64 bf16 rotary values, 7 scale bytes and a pad)
PAGE_ROWS: Final = 64
ROW_BYTES: Final = 584


def measured_shape(heads: int, head_dim: int, rope_dim: int) -> bool:
    """Whether the bake-off ran an attention of `heads` heads of `head_dim` values with `rope_dim` rotary dims, V4
    Flash's or V4 Pro's; a layer's state and a stage's memory declaration read it with no device, and
    `fp8_ds_mla.bind` refuses an architecture the bake-off didn't measure."""
    return head_dim == HEAD_DIM and rope_dim == ROPE_DIM and heads in MEASURED_HEADS


def pages(rows: int) -> int:
    """The pages a state of `rows` rows takes, its rows rounded up to whole pages."""
    return -(-rows // PAGE_ROWS)
