"""The oracle's sparse attention on the GPU (ORACLE-4), in the gpu lane.

DeepSeek's `sparse_attn` declares 204,800 B of shared memory a block at V4 Flash's 64 heads of 512 and 344,064 B at V4
Pro's 128 (`tilelang_v4.deepseek_shared_bytes`), and sm_120 (an RTX 5090 or an RTX PRO 6000) allows 101,376 B, so
DeepSeek's kernel can't start there. The oracle runs DeepSeek's kernel wherever it fits, by the engine's own test
(`tilelang_v4.deepseek_fits`), and the test kit's plain-torch transcription of it elsewhere
(`deepseek_v4_kernels.sparse_attn`), on the GPU (`pluralis.testing.reference.deepseek_v4`). The plugin's stages at
those heads attend over an fp8 state with FlashInfer's kernel, so the oracle never runs the plugin's attention kernel
and MODEL-1 checks it. The oracle's attention is held within MARGIN-1 of the sparse attention's formula in fp64
(`formulas64.sparse_attention64`), the kernel it should run the reference. The operands are KERNEL-1's, from
`pluralis.testing.kernel_cases`.
"""

import importlib
from typing import Final

import pytest
import torch

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, PRO_0813, TINY
from pluralis.testing.formulas64 import sparse_attention64
from pluralis.testing.kernel_cases import sparse_operands
from pluralis.testing.reference import deepseek_v4_kernels, outside_margins
from pluralis.testing.reference.deepseek_v4 import load_reference

CUDA: Final = torch.device("cuda", 0)
DEEPSEEK_KERNELS: Final = "pluralis.engine.kernels.vendor.deepseek_v4.kernel"
# why: on sm_120 DeepSeek's kernel fits the tiny model's heads and not V4 Flash's or V4 Pro's
SHAPES: Final = (
    pytest.param(TINY.n_heads, TINY.head_dim, "deepseek", id="the-tiny-models-4-heads-of-128-on-deepseeks-kernel"),
    pytest.param(FLASH_0731.n_heads, FLASH_0731.head_dim, "torch", id="v4-flashs-64-heads-of-512-in-plain-torch"),
    pytest.param(PRO_0813.n_heads, PRO_0813.head_dim, "torch", id="v4-pros-128-heads-of-512-in-plain-torch"),
)


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32 for the whole process."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


@pytest.mark.assertion("ORACLE-4")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("rows", [1, 6], ids=["a-decode-position", "a-verify-frame-of-six"])
@pytest.mark.parametrize(("heads", "head_dim", "expected"), SHAPES)
def test_the_oracles_sparse_attention_starts_within_the_error_margins_where_deepseeks_kernel_fits_and_elsewhere(
    heads, head_dim, expected, rows
):
    """On the RTX PRO 6000 the oracle's sparse attention starts and each head's row is within MARGIN-1 of the
    attention's formula in fp64, at most 4 times the error of the kernel it should run, both floored at 4 bf16 ulps,
    and within KERNEL-1's gate of it: DeepSeek's kernel at the tiny model's 4 heads of 128, where it fits a block's
    shared memory, and the test kit's plain-torch transcription of it, run on the GPU, at V4 Flash's 64 and V4 Pro's
    128 heads of 512, where it doesn't. An oracle that kept DeepSeek's kernel at those heads fails at the first
    attention of a real stage; one that ran the plugin's kernel there is refused by name (KERNEL-2)."""
    generator = torch.Generator().manual_seed(rows)
    operands = sparse_operands(
        lambda *shape: torch.randn(*shape, generator=generator), generator, rows, heads=heads, head_dim=head_dim
    )
    query, cache, sink, lanes = (operand.to(CUDA) for operand in operands)
    scale = head_dim**-0.5
    by = {"deepseek": importlib.import_module(DEEPSEEK_KERNELS).sparse_attn, "torch": deepseek_v4_kernels.sparse_attn}

    oracle = load_reference("cuda").sparse_attn(query, cache, sink, lanes, scale)

    reference = by[expected](query, cache, sink, lanes, scale)
    truth = sparse_attention64(query, cache, sink, lanes, scale)
    assert outside_margins(*(tensor.cpu().flatten(0, -2) for tensor in (oracle, reference, truth))) is None
