"""The oracle's indexer at V4 Flash's indexer shape on a CUDA device (ORACLE-2).

cuBLAS gives a visible entry's indexer score other bits when the read's width changes at V4 Flash's shape, so the
oracle's indexer reads the plugin's width at decode (`pluralis.testing.reference.deepseek_v4`). The tiny shapes cannot
show it, since there a narrow read and a padded one give the same bits on the CPU and on the GPU. This test holds the
choice at the shape where it matters. A model with V4 Flash's indexer (model width 4,096, query latent 1,024, 64 heads
of 128, the top 512 of 2,048 entries at 8,192 positions) and the tiny model's other parts, cut to three layers, is
built by the driver as MODEL-1 builds the tiny one, and its layer-2 indexer and the plugin's run on the same seeded
weights and the same inputs, one position at a time."""

from dataclasses import replace
from typing import Final

import pytest
import torch

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.deepseek_v4.attention import rope_table
from pluralis.engine.plugins.deepseek_v4.compressor import Indexer
from pluralis.engine.plugins.deepseek_v4.config import OVERLAP_RATIO, TINY, V4Config
from pluralis.engine.plugins.deepseek_v4.frame_index import FrameIndex
from pluralis.engine.plugins.deepseek_v4.state import allocate_layer, require
from pluralis.engine.plugins.deepseek_v4.variants import key, layer_plan
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.ports import SERIAL
from pluralis.testing.reference.deepseek_v4 import ReferenceV4, load_reference

CUDA: Final = torch.device("cuda", 0)
DRAFT_LENGTH = 3
# why: V4 Flash's indexer, from `inference/config.json` at revision 7872f01b of `deepseek-ai/DeepSeek-V4-Flash-0731`,
# at the served 8,192 positions; three layers keep one indexer layer, the tiny model's layer 2, and the drafter's taps
FLASH_INDEXER: Final = replace(
    TINY,
    n_layers=3,
    compress_ratios=(0, 0, OVERLAP_RATIO, *(0,) * TINY.n_mtp_layers),
    dspark_target_layer_ids=(0, 1, 2),
    dim=4096,
    q_lora_rank=1024,
    index_n_heads=64,
    index_head_dim=128,
    index_topk=512,
    max_positions=8192,
)
LAYER = 2
# why: 1,100 positions see up to 275 entries; on an RTX 5090 an oracle reading only the visible entries first picked
# otherwise at position 647, with 162 entries visible
POSITIONS = 1100


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32 for the whole process."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


def first_differing_position(config: V4Config, backend: CudaBackend) -> int | None:
    """The first position at which the oracle's indexer and the plugin's pick other visible entries or the same ones in
    other lanes, or None. Every position's attention input and query latent are drawn on the CPU from one seeded
    generator before the oracle runs under CUDA as torch's default device, which would place a draw on the GPU."""
    weights = SeededWeights(config, device=CUDA)
    model = ReferenceV4(config, weights, device=CUDA).build()
    attention = model.layers[LAYER].attn
    oracle = attention.indexer
    oracle.freqs_cis = attention.freqs_cis
    rope = rope_table(config, compressed=True, device=CUDA)
    plugin = Indexer(config, weights, f"layers.{LAYER}.attn.indexer.", rope, deep_gemm=False)
    state = require(allocate_layer(config, LAYER, DRAFT_LENGTH, backend.alloc, prompt_chunk=1).indexer, "indexer")
    plan = layer_plan(config, LAYER)
    frame_index = FrameIndex(config, [(plan, rope)], DRAFT_LENGTH + 1, backend.alloc)
    generator = torch.Generator().manual_seed(13)
    inputs = torch.randn(POSITIONS, 1, 1, config.dim, generator=generator).to(torch.bfloat16).to(CUDA)
    latents = torch.randn(POSITIONS, 1, 1, config.q_lora_rank, generator=generator).to(torch.bfloat16).to(CUDA)
    device_position = torch.empty(1, dtype=torch.int64, device=CUDA)
    with torch.no_grad(), torch.device(CUDA), load_reference(CUDA.type).set_dtype(torch.bfloat16):
        for position in range(POSITIONS):
            x, qr = inputs[position], latents[position]
            device_position.fill_(position)
            keys = (key(plan, position),)
            frame_index.write(device_position, {plan: keys})
            picked = plugin.select(x, qr, frame_index.layer(plan, keys, device_position), state, keys, 0, SERIAL)
            expected = oracle(x, qr, position, 0)
            visible = min(config.index_topk, (position + 1) // OVERLAP_RATIO)
            if picked is None or not torch.equal(picked[..., :visible], expected[..., :visible]):
                return position
    return None


@pytest.mark.assertion("ORACLE-2")
def test_the_oracles_indexer_picks_the_plugins_entries_in_its_lanes_at_v4_flash_shape(backend):
    """At every position up to 1,100, the oracle's indexer picks the visible entries the plugin's picks, in the same
    lanes. An oracle that read only the visible entries, as DeepSeek's code does, scores them with other bits and on an
    RTX 5090 orders its picks otherwise from position 647 on, so it would fail MODEL-1 on V4 Flash's real stages for a
    choice of read width rather than a port error."""
    assert first_differing_position(FLASH_INDEXER, backend) is None
