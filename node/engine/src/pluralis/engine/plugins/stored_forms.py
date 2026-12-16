"""How a tensor a checkpoint stores becomes the parameter a stage serves: the closed table of plain conversions, from
the dtype a file stores to the dtype a parameter takes, and the compound forms: fp8 values with their block scales,
and a fused projection stored in chunks that each pad to whole blocks.

Precedent: transformers' `from_pretrained` and vLLM's weight loaders split the dtype a file stores from the dtype a
parameter takes. transformers makes each parameter at the configuration's dtype, its keep-in-fp32 modules aside, and
casts each stored tensor into it at load; vLLM's layers declare each parameter's dtype, a quantisation method declares
the stored forms it reads (fp8 values and their scales), and `default_weight_loader` copies a stored tensor into its
parameter. Here each plugin's weight specs name the dtype and shape a parameter serves; a stored tensor of that dtype
and shape is served as it is, one whose (stored, served) pair the table holds is converted, and any other is refused
by name (`checkpoint_tensor_format`). The table is closed: a pair joins it with the reason the conversion is right for
every plugin that meets it. A compound form reads several stored tensors into one parameter, each part held to its
own dtype and shape first.
"""

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

import torch
from torch import Tensor

from pluralis.engine.plugins.checkpoint import CheckpointError, CheckpointFault


def _upcast(tensor: Tensor) -> Tensor:
    return tensor.float()


def _to_int32(tensor: Tensor) -> Tensor:
    return tensor.to(torch.int32)


def _packed_fp4(tensor: Tensor) -> Tensor:
    return tensor.view(torch.float4_e2m1fn_x2)


def _round_to_bf16(tensor: Tensor) -> Tensor:
    return tensor.to(torch.bfloat16)


def _e8m0(tensor: Tensor) -> Tensor:
    return tensor.view(torch.float8_e8m0fnu)


# why: bf16 to fp32, int64 to int32 and int8 to packed fp4 are exact, since a bf16 value is an fp32 value, an expert
# id fits in 32 bits, and DeepSeek's convert.py reads an int8 expert byte as two fp4 codes. fp32 to bf16 rounds, and
# is the reference's own load: transformers' `from_pretrained` casts a stored tensor into its parameter's dtype, which
# is the configuration's for every parameter its keep-in-fp32 list leaves out (Qwen3.5-4B stores each Gated DeltaNet's
# A_log and gated norm weight in fp32, and transformers serves them in bf16). uint8 to packed fp4 and to e8m0 are views
# of the same bytes: MiMo-V2.6-Pro-RL stores its MXFP4 experts' codes, two a byte, and their power-of-two scales, one a
# byte, as U8
CONVERSIONS: Final[Mapping[tuple[torch.dtype, torch.dtype], Callable[[Tensor], Tensor]]] = MappingProxyType(
    {
        (torch.bfloat16, torch.float32): _upcast,
        (torch.int64, torch.int32): _to_int32,
        (torch.int8, torch.float4_e2m1fn_x2): _packed_fp4,
        (torch.float32, torch.bfloat16): _round_to_bf16,
        (torch.uint8, torch.float4_e2m1fn_x2): _packed_fp4,
        (torch.uint8, torch.float8_e8m0fnu): _e8m0,
    }
)


def served(name: str, tensor: Tensor, dtype: torch.dtype, shape: tuple[int, ...]) -> Tensor:
    """The stored tensor `name` as the parameter of `dtype` and `shape` takes it: as it is when stored so, converted
    when the table holds its (stored, served) pair, and refused by name otherwise."""
    convert = CONVERSIONS.get((tensor.dtype, dtype))
    if tuple(tensor.shape) != shape or (tensor.dtype != dtype and convert is None):
        raise CheckpointError(CheckpointFault.TENSOR_FORMAT, format_detail(name, tensor, dtype, shape))
    return tensor if convert is None else convert(tensor)


def checked(name: str, tensor: Tensor, dtype: torch.dtype, shape: tuple[int, ...]) -> Tensor:
    """The stored tensor `name`, one part of a compound form, refused by name unless it is `dtype` in `shape`."""
    if tensor.dtype != dtype or tuple(tensor.shape) != shape:
        raise CheckpointError(CheckpointFault.TENSOR_FORMAT, format_detail(name, tensor, dtype, shape))
    return tensor


def format_detail(name: str, tensor: Tensor, dtype: torch.dtype, shape: tuple[int, ...]) -> str:
    """Why a stored tensor is refused: its stored dtype and shape beside those its parameter takes."""
    return (
        f"{name} is stored as {tensor.dtype} of shape {list(tensor.shape)}, and the model takes {dtype} of shape "
        f"{list(shape)}"
    )


def bf16_from_fp8(values: Tensor, scales: Tensor, block: int) -> Tensor:
    """An fp8 projection's values [out, in] and its scales, one per `block` x `block` tile, [out / block, in / block],
    as bf16, by DeepSeek's convert.py rule for `wo_a`: each tile times its scale in fp32, then cast to bf16."""
    tiles = values.unflatten(0, (-1, block)).unflatten(-1, (-1, block)).float()
    return (tiles * scales[:, None, :, None].float()).flatten(2, 3).flatten(0, 1).bfloat16()


def fp8_blocks(  # why: the two stored parts by name, the parameter's shape, the tile and the scale dtype
    name: str,
    values: Tensor,
    scale_name: str,
    scales: Tensor,
    shape: tuple[int, int],
    block: int,
    scale_dtype: torch.dtype,
) -> Tensor:
    """The bf16 parameter `name` of `shape` from its compound stored form: e4m3 values in `shape` and one scale of
    `scale_dtype` per `block` x `block` tile, stored as `scale_name`; each part refused by name unless it is stored
    so."""
    rows, cols = shape
    checked(name, values, torch.float8_e4m3fn, shape)
    checked(scale_name, scales, scale_dtype, (rows // block, cols // block))
    return bf16_from_fp8(values, scales, block)


def padded_chunks(  # why: the stored part by name, its dtype, and the chunk count and its two heights
    name: str, values: Tensor, dtype: torch.dtype, chunks: int, rows: int, padded_rows: int
) -> Tensor:
    """A fused projection stored as `chunks` chunks of `rows` rows each, served with each chunk padded by zero rows to
    `padded_rows`, so a scale grid that counts each chunk's blocks from its own first row covers whole blocks. The
    stored part is refused by name unless it is `dtype` with `chunks` x `rows` rows, and so is a padding shorter than a
    chunk."""
    stored = (chunks * rows, *values.shape[1:])
    if rows > padded_rows:
        detail = f"{name}'s chunks of {rows} rows don't fit {padded_rows} rows each"
        raise CheckpointError(CheckpointFault.TENSOR_FORMAT, detail)
    checked(name, values, dtype, stored)
    served = values.new_zeros((chunks, padded_rows, *values.shape[1:]))
    served[:, :rows] = values.unflatten(0, (chunks, rows))
    return served.flatten(0, 1)
