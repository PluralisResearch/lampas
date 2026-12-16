"""V4's compressor projections on a CUDA device (KERNEL-1), in the gpu lane: a stage binds, at each joined compressor
shape, one cuBLAS bf16 product over the joined [wkv; wgate] weight up to the rows the bake-off's cells serve and ours,
DeepSeek's two fp32 products, past them and at every shape the bake-off didn't run, and V4's own compressor write
launches the path its binding names, found by its CUDA kernels in the profiler's record. The product's keys and
scores against ours are KERNEL-1's and MARGIN-1's cases (`pluralis.testing.kernel_cases`, `test_frame_margins.py`).
"""

import itertools
from collections import Counter
from collections.abc import Callable
from typing import Final

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.profiler import DeviceType

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.deepseek_v4.attention import rope_table
from pluralis.engine.plugins.deepseek_v4.compressor import BF16_PRODUCT, FP32_PRODUCTS, Compressor, bind_projections
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, OVERLAP_RATIO, PRO_0813, TINY, V4Config
from pluralis.engine.plugins.deepseek_v4.state import CompressorState
from pluralis.engine.plugins.deepseek_v4.variants import LayerKey
from pluralis.engine.plugins.deepseek_v4.weights import COMPRESSOR_PROJECTIONS, joined_rows
from pluralis.testing.drawn_weights import DrawnOnce

CUDA: Final = torch.device("cuda", 0)
# why: a frame's widths, 1 (decode), 4 and 6 (K + 1 at K = 3 and 5) and 32 (a prompt chunk)
FRAME_ROWS: Final = (1, 4, 6, 32)


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32 for the whole process."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


def compressors(config: V4Config) -> dict[tuple[int, int], tuple[str, int, int]]:
    """A compressor of `config` at each joined shape [2 * width, dim] (`weights.compressor_shapes`), as its prefix,
    ratio and head width: the attention's overlap and plain compressors and the indexer's."""
    overlap = config.compress_ratios.index(OVERLAP_RATIO)
    plain = next(layer for layer, ratio in enumerate(config.compress_ratios) if ratio > OVERLAP_RATIO)
    parts = (
        (overlap, "compressor.", config.head_dim),
        (plain, "compressor.", config.head_dim),
        (overlap, "indexer.compressor.", config.index_head_dim),
    )
    found = {}
    for layer, part, head_dim in parts:
        ratio = config.compress_ratios[layer]
        width = head_dim * (2 if ratio == OVERLAP_RATIO else 1)
        found[(2 * width, config.dim)] = (f"layers.{layer}.attn.{part}", ratio, head_dim)
    return found


def cuda_kernels(call: Callable[[], object]) -> Counter[str]:
    """The CUDA kernels one `call` launches, by the names the profiler records, each with its count."""
    # why: the first call creates cuBLAS's handle and compiles the state write, which launch what the profile shouldn't
    # see
    call()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiled:
        call()
        torch.cuda.synchronize(CUDA)
    # why: the runtime calls that launch kernels are recorded too, on the host, and differ by library, not by path
    return Counter(event.name for event in profiled.events() or () if event.device_type == DeviceType.CUDA)


def launched_projection(config: V4Config, shape: tuple[int, int], rows: int) -> str:
    """The path V4's compressor of `config` at the joined `shape` takes in a write of `rows` positions
    (`Compressor.write_rows`), by the kernels each path launches called bare on the same rows and weight: the bf16
    product's own kernels each as often as the bare product launches them, or ours'. A write that launches both
    paths' own kernels, neither, or one path's a different number of times fails."""
    weights = DrawnOnce(config=config, device=CUDA)
    prefix, ratio, head_dim = compressors(config)[shape]
    rope = rope_table(config, compressed=True, device=CUDA)
    compressor = Compressor(config, weights, prefix, ratio, head_dim, rotate="indexer" in prefix, rope=rope)
    width = shape[0] // 2
    state = CompressorState(
        kv_rows=torch.zeros(1, rows, width, device=CUDA),
        score_rows=torch.zeros(1, rows, width, device=CUDA),
        entries=torch.empty(0, device=CUDA),
    )
    x = torch.randn(1, rows, config.dim, generator=torch.Generator(device=CUDA).manual_seed(rows), device=CUDA)
    names = tuple(f"{prefix}{name}.weight" for name in COMPRESSOR_PROJECTIONS)
    x, (weight, _) = x.bfloat16(), joined_rows(weights, names)
    positions, keys = torch.arange(rows, device=CUDA), [LayerKey(read_width=0, compress=False)] * rows

    def ours() -> tuple[Tensor, Tensor]:
        upcast = x.float()
        return F.linear(upcast, weight[:width].float()), F.linear(upcast, weight[width:].float())

    product = cuda_kernels(lambda: torch.mm(x[0], weight.t(), out_dtype=torch.float32))
    fp32 = cuda_kernels(ours)
    own = {
        BF16_PRODUCT: Counter({name: count for name, count in product.items() if name not in fp32}),
        FP32_PRODUCTS: Counter({name: count for name, count in fp32.items() if name not in product}),
    }
    assert all(own.values()), own
    written = cuda_kernels(lambda: compressor.write_rows(x, positions, state, keys))

    def runs(path: str, other: str) -> bool:
        return all(written[name] == count for name, count in own[path].items()) and not any(
            written[name] for name in own[other]
        )

    launched = [path for path, other in itertools.permutations(own) if runs(path, other)]
    assert len(launched) == 1, (written, own)
    return launched[0]


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("config", "served"),
    [
        pytest.param(
            FLASH_0731,
            {
                (2048, 4096): (512, "unmeasured-rows"),
                (1024, 4096): (512, "unmeasured-rows"),
                (512, 4096): (512, "unmeasured-rows"),
            },
            id="flash",
        ),
        pytest.param(
            PRO_0813,
            {
                (2048, 7168): (128, "margin-1-fails-at-512-rows"),
                (1024, 7168): (128, "margin-1-fails-at-512-rows"),
                (512, 7168): (512, "unmeasured-rows"),
            },
            id="pro",
        ),
        pytest.param(TINY, {(512, 256): None, (256, 256): None}, id="tiny"),
    ],
)
def test_a_stage_names_and_launches_the_compressors_bf16_product_where_its_cells_serve(config, served):
    """A V4 stage binds, at each joined compressor shape, the bf16 product up to the rows the bake-off's cells serve
    and ours past them, and ours at every row count at a shape the bake-off didn't run (the tiny model's), and V4's
    own write (`Compressor.write_rows`) launches one bf16 product at each frame width (1, 4, 6 and 32 rows) and at the
    last served row count, and ours' two fp32 products one row past it, each found by its CUDA kernels in the
    profiler's record. Dropping the adoption leaves the stage on two fp32 products where its cells serve; a row rule
    drifted from the bake-off's runs the bf16 product on V4 Pro's attention past 128 rows, where its rows fail
    MARGIN-1, or keeps ours at a width its cells serve; and a binding whose rule differs from the call's names a path
    other than the one that runs."""
    bindings = bind_projections(config, CUDA)
    expected, paths = {}, {}
    for (joined, dim), boundary in served.items():
        named = f"shape={joined}x{dim}"
        if boundary is None:
            expected[f"{named},unmeasured-shape"] = FP32_PRODUCTS
            paths[(joined, dim), 1] = FP32_PRODUCTS
            continue
        rows, past = boundary
        expected[f"{named},rows<={rows}"] = BF16_PRODUCT
        expected[f"{named},rows>{rows},{past}"] = FP32_PRODUCTS
        paths |= {((joined, dim), width): BF16_PRODUCT for width in (*FRAME_ROWS, rows)}
        paths[(joined, dim), rows + 1] = FP32_PRODUCTS
    assert {binding.config: binding.kernel for binding in bindings} == expected
    assert {binding.operator for binding in bindings} == {"compressor_projections"}
    assert {key: launched_projection(config, *key) for key in paths} == paths
