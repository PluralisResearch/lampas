"""DeepSeek V4's hyper-connection mixes over a frame's rows on a CUDA device: vLLM's and SGLang's released tilelang
kernels behind typed wrappers.

Precedent: vLLM 0.33.0's `MhcPreBigFuseTileLangKernel`, `MhcPostTileLangKernel` and `HcPrenormGemmTileLangKernel`
(`vllm/model_executor/kernels/mhc/tilelang_kernels.py`, Apache-2.0) and SGLang 0.5.23's `mhc_fused_post_pre` dispatch
(`python/sglang/kernels/ops/layernorm/mhc.py`, Apache-2.0), whose four kernels are vendored in
`vendor/hyper_connections/` (VENDOR-1). Each wrapper passes what its engine passes. A frame of at most FUSED_ROWS rows
mixes a sub-layer's output back into the streams and computes the next mix's fp32 product and mean square in one launch
of SGLang's fused kernel, at SGLang's tile and split for the row count; a wider frame runs vLLM's post, then its fp32
prenorm GEMM at vLLM's tile for the row count. Either way vLLM's big fuse then runs the Sinkhorn split, the sum over
the streams and the sub-layer's RMSNorm in one launch. The choice is the released-kernel bake-off's, which timed these
against the engine's own path at V4 Flash's and V4 Pro's widths: fp32 throughout, since SGLang's TF32 product fails
MARGIN-1 at 128 and 512 rows. A row may round differently by the frame's row count, which picks the tile and the split.
tilelang compiles a kernel at its first call with each new configuration, its row count aside, so `bind` runs every
configuration a stage's frames take before the stage serves, and no frame compiles one, inside a graph capture or out.
Changed from vLLM's call: the norm weight stays fp32, the checkpoint's dtype (the extract's docstring). Changed from
SGLang's call: a width its split leaves ragged in the fused kernel's passes takes fewer splits, since the kernel reads
a ragged split's overrun from the next split's columns and counts them twice; V4 Flash's and V4 Pro's widths keep
SGLang's split. Left out: the pre weights, which no caller reads; vLLM's block-m GEMM, which it takes from 1,024 rows,
wider than a stage's frames; and both engines' DeepGEMM paths."""

import functools
import importlib
from types import ModuleType
from typing import Final

import torch
from torch import Tensor

from pluralis.engine.kernels.binding import KernelBinding, KernelMismatchError
from pluralis.engine.kernels.reference import HyperMix

MODULE: Final = "pluralis.engine.kernels.vendor.hyper_connections.mhc"
OPERATOR: Final = "hyper_connection_rows"
FUSED: Final = "hyper_connections.mhc.mhc_fused_post_pre_fma_tilelang"
POST: Final = "hyper_connections.mhc.mhc_post_tilelang"
GEMM: Final = "hyper_connections.mhc.hc_prenorm_gemm_tilelang"
BIG_FUSE: Final = "hyper_connections.mhc.mhc_pre_big_fuse_with_norm_tilelang"
# why: DeepSeek's post weights are 2 * sigmoid (`reference.hc_split_sinkhorn`); vLLM's big fuse takes the factor
POST_MULTIPLIER: Final = 2.0
# why: SGLang's fused post-and-pre kernel serves up to 32 rows (`fma_token_threshold`), as the bake-off timed it
FUSED_ROWS: Final = 32
# why: SGLang tiles 2 mix outputs a block under 8 rows and 3 from 8, and splits the width 8 ways under 8 rows at most
# 4096 wide, 4 ways otherwise
FEW_ROWS: Final = 8
NARROW_WIDTH: Final = 4096
# why: SGLang's fused kernel runs 256 threads a block (`n_thr`, which its caller leaves at the default) and each thread
# steps through its split 256 columns at a time without stopping at the split's end, so a split must be a whole number
# of those passes; the widths SGLang serves, 4096 and 7168, are at its splits, and the tiny models' 256 isn't
FUSED_THREADS: Final = 256
# why: vLLM's GEMM runs 1024 threads on 4 outputs a block under 128 rows where the streams' width divides by 1024, and
# 512 on 12 otherwise (`HcPrenormGemmTileLangKernel.dispatch`); a width must divide by the threads
SMALL_GEMM_ROWS: Final = 128
SMALL_GEMM: Final = (1024, 4)
LARGE_GEMM: Final = (512, 12)
# why: one row count on each side of every row bound above, so `bind` compiles each tile, split and path a frame takes
WARM_ROWS: Final = (1, FEW_ROWS, FUSED_ROWS + 1, SMALL_GEMM_ROWS)


def pre(streams: Tensor, mix: HyperMix) -> tuple[Tensor, Tensor, Tensor]:
    """`reference.hc_pre_rows` of the streams [1, s, hc, dim] in bf16: vLLM's GEMM, then its big fuse."""
    rows = streams.view(streams.shape[1:])
    product, squares = _gemm(rows, mix.fn)
    return _big_fuse(rows, product, squares, mix)


def post_pre(
    x: Tensor, residual: Tensor, post: Tensor, comb: Tensor, out: Tensor, mix: HyperMix
) -> tuple[Tensor, Tensor, Tensor]:
    """`reference.hc_post_pre_rows`: SGLang's fused post and product up to FUSED_ROWS rows, vLLM's post and GEMM above,
    then vLLM's big fuse over the streams written into `out`."""
    rows = out.view(out.shape[1:])
    if rows.size(0) <= FUSED_ROWS:
        product, squares = _fused(x, residual, post, comb, rows, mix.fn)
    else:
        _post(x, residual, post, comb, rows)
        product, squares = _gemm(rows, mix.fn)
    return _big_fuse(rows, product, squares, mix)


def post_rows(x: Tensor, residual: Tensor, post: Tensor, comb: Tensor, out: Tensor) -> None:
    """`reference.hc_post_rows`: vLLM's post into `out`."""
    _post(x, residual, post, comb, out.view(out.shape[1:]))


def bind(
    hc: int, dim: int, *, iterations: int, norm_eps: float, hc_eps: float, device: torch.device
) -> tuple[KernelBinding, ...]:
    """Compile on `device` every configuration a frame of `hc` streams `dim` wide takes, at the model's Sinkhorn
    rounds and epsilons, which tilelang compiles in, and name each kernel; refused where the GEMM's threads don't
    divide the streams' width."""
    if (hc * dim) % LARGE_GEMM[0]:
        detail = f"the hyper-connection GEMM needs a streams' width divisible by {LARGE_GEMM[0]}, not {hc * dim}"
        raise KernelMismatchError(detail)
    mix = HyperMix(
        fn=torch.zeros(hc * (hc + 2), hc * dim, device=device),
        scale=torch.zeros(3, device=device),
        base=torch.zeros(hc * (hc + 2), device=device),
        norm=torch.zeros(dim, device=device),
        iterations=iterations,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
    )
    with torch.cuda.device(device):
        for count in WARM_ROWS:
            streams = torch.zeros(1, count, hc, dim, dtype=torch.bfloat16, device=device)
            out = torch.empty_like(streams)
            x, post, comb = pre(streams, mix)
            post_pre(x, streams, post, comb, out, mix)
            post_rows(x, streams, post, comb, out)
    return (
        KernelBinding(operator=OPERATOR, kernel=FUSED, config=f"rows<={FUSED_ROWS}"),
        KernelBinding(operator=OPERATOR, kernel=POST, config=f"rows>{FUSED_ROWS}"),
        KernelBinding(operator=OPERATOR, kernel=GEMM, config="product=fp32"),
        KernelBinding(operator=OPERATOR, kernel=BIG_FUSE, config="norm=fp32"),
    )


def _fused(x: Tensor, residual: Tensor, post: Tensor, comb: Tensor, out: Tensor, fn: Tensor) -> tuple[Tensor, Tensor]:
    """SGLang's post into `out` [s, hc, dim] and the next mix's product and mean square partials, one launch."""
    s, hc, dim = out.shape
    splits = _fused_splits(s, dim)
    product = torch.empty(splits, s, fn.size(0), dtype=torch.float32, device=out.device)
    squares = torch.empty(splits, s, dtype=torch.float32, device=out.device)
    _module().mhc_fused_post_pre_fma_tilelang(
        comb.view(s, hc, hc),
        residual.view(s, hc, dim),
        post.view(s, hc),
        x.view(s, dim),
        fn.view(fn.size(0), hc, dim),
        product,
        squares,
        out,
        hc,
        dim,
        fn.size(0),
        tile_mix_outputs=_fused_tile(s),
        split_k=splits,
    )
    return product, squares


def _fused_tile(rows: int) -> int:
    return 2 if rows < FEW_ROWS else 3


def _fused_splits(rows: int, dim: int) -> int:
    """SGLang's split of the width for the row count, halved until each split is a whole number of the fused kernel's
    passes; one split always is, since the kernel stops at the width's end."""
    splits = 8 if rows < FEW_ROWS and dim <= NARROW_WIDTH else 4
    while splits > 1 and dim % (splits * FUSED_THREADS):
        splits //= 2
    return splits


def _post(x: Tensor, residual: Tensor, post: Tensor, comb: Tensor, out: Tensor) -> None:
    """vLLM's post into `out` [s, hc, dim]."""
    s, hc, dim = out.shape
    _module().mhc_post_tilelang(
        comb.view(s, hc, hc), residual.view(s, hc, dim), post.view(s, hc), x.view(s, dim), out, hc, dim
    )


def _gemm(rows: Tensor, fn: Tensor) -> tuple[Tensor, Tensor]:
    """vLLM's fp32 prenorm GEMM of the streams [s, hc, dim], one split: the product [1, s, mix] and the sum of
    squares [1, s]."""
    s, hc, dim = rows.shape
    small = s < SMALL_GEMM_ROWS and (hc * dim) % SMALL_GEMM[0] == 0
    threads, tile = SMALL_GEMM if small else LARGE_GEMM
    product = torch.empty(1, s, fn.size(0), dtype=torch.float32, device=rows.device)
    squares = torch.empty(1, s, dtype=torch.float32, device=rows.device)
    _module().hc_prenorm_gemm_tilelang(
        rows.view(s, hc * dim), fn, product, squares, dim, hc, fn.size(0), threads, tile, 1
    )
    return product, squares


def _big_fuse(rows: Tensor, product: Tensor, squares: Tensor, mix: HyperMix) -> tuple[Tensor, Tensor, Tensor]:
    """vLLM's big fuse with the norm over the streams [s, hc, dim] and the product's partials: the sub-layer's
    normalised input [1, s, dim], the post weights [1, s, hc] and the combination [1, s, hc, hc]. The post weights
    stand in for the unused pre-weight buffers and the input for the unused aux buffer, as vLLM passes them."""
    s, hc, dim = rows.shape
    post = torch.empty(s, hc, dtype=torch.float32, device=rows.device)
    comb = torch.empty(s, hc * hc, dtype=torch.float32, device=rows.device)
    normalised = torch.empty(s, dim, dtype=torch.bfloat16, device=rows.device)
    _module().mhc_pre_big_fuse_with_norm_tilelang(
        product,
        squares,
        mix.scale,
        mix.base,
        rows,
        post,
        comb,
        normalised,
        mix.norm,
        post,
        post,
        normalised,
        dim,
        mix.norm_eps,
        mix.hc_eps,
        mix.hc_eps,
        POST_MULTIPLIER,
        mix.iterations,
        mix.norm_eps,
        product.size(0),
        hc,
    )
    return normalised.view(1, s, dim), post.view(1, s, hc), comb.view(1, s, hc, hc)


@functools.cache
def _module() -> ModuleType:
    """The vendored extract, imported at the first call on a CUDA device, since it imports tilelang at module scope."""
    return importlib.import_module(MODULE)
