"""LEVER-1 for DSpark's mixture of experts on V4 Flash 0731's real drafter, in the gpu lane's checkpoint step
(`tools/check gpu --checkpoint-folder DIR`, DIR holding the checkpoint's files).

The drafter's weights, its three blocks, the shared embedding and output head, load onto the GPU with the last layer
from the pinned files. One drafter runs each block's mixture of experts on the reference's loop, eagerly, and one on
the levers the plugin serves it (`moe.fastest_levers`: the grouped dispatch on the fused kernel inside a graph) on a
backend with graphs, so its commit and draft steps replay as CUDA graphs, each over fp8 windows as the plugin's V4
Flash drafter holds them (`state.holds_fp8_state`), over the same seeded taps committed in the sizes a round commits,
and each drafts K = 5 at anchors in a filling window and past its wrap at 128, with point-mass proposals. Every slot's
Markov-biased logits on the served levers are held within KERNEL-1's gate of the loop's, row by row: the two arms may
round apart, and no float64 oracle of the real drafter exists, since the reference can't build V4 Flash. No draft is
compared, since a correct drafter may flip a near tie. One graph serves every anchor, below the window's wrap too,
where its lanes are padded with -1 to the wrapped window's count. The fused kernel's error against fp64 at V4 Flash's
shapes is ROUTED-2 (`test_fused_experts.py`).

Precedent: the tiny model's dispatch check on the CPU (`tests/ring/test_moe_levers.py`) and the real stages' checks
(`test_flash_verify.py`). Left out: the drafter against DeepSeek's `forward_spec` on the real weights (MODEL-3 holds it
on the tiny model)."""

from pathlib import Path
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.config import MAX_SESSIONS
from pluralis.engine.plugins.deepseek_v4 import checkpoints
from pluralis.engine.plugins.deepseek_v4.checkpoint_weights import CheckpointWeights, load_stage_weights
from pluralis.engine.plugins.deepseek_v4.config import (
    FLASH_0731,
    FLASH_0731_ID,
    keeps_attention_state_in_fp8,
    keeps_wo_a_in_fp8,
)
from pluralis.engine.plugins.deepseek_v4.drafter import STEP_FAMILIES, DSparkDrafter
from pluralis.engine.plugins.deepseek_v4.moe import fastest_levers
from pluralis.engine.plugins.deepseek_v4.state import holds_fp8_state
from pluralis.testing.reference import outside_gate

pytestmark = pytest.mark.checkpoint(FLASH_0731_ID)

CUDA: Final = torch.device("cuda", 0)
K: Final = FLASH_0731.dspark_block_size
# why: commits of a prompt and then of 1 to 6 positions, as rounds commit them, anchoring blocks in the filling window
# and past its wrap at 128
ANCHORS: Final = (40, 41, 43, 46, 50, 55, 61, 126, 127, 128, 129, 131, 134, 138, 143, 149)
TOKENS: Final = tuple(
    torch.randint(0, FLASH_0731.vocab_size, (ANCHORS[-1] + 1,), generator=torch.Generator().manual_seed(9)).tolist()
)


def drafted(drafter: DSparkDrafter) -> list[Tensor]:
    """Each block's logits [K, vocab] on the host, each draft the argmax, at every anchor of ANCHORS."""
    width = len(FLASH_0731.dspark_target_layer_ids) * FLASH_0731.dim
    taps = torch.randn(ANCHORS[-1], width, generator=torch.Generator().manual_seed(8)).to(CUDA, torch.bfloat16)
    state = drafter.new_state()
    blocks: list[Tensor] = []
    committed = 0
    for anchor in ANCHORS:
        drafter.commit(state, committed, taps[committed:anchor], TOKENS[committed:anchor])
        committed = anchor
        seen: list[Tensor] = []

        def propose(slot: int, logits: Tensor, seen: list[Tensor] = seen) -> Tensor:
            del slot
            seen.append(logits.clone())
            return logits.argmax()

        drafter.draft(state, anchor, TOKENS[anchor], K, propose)
        blocks.append(torch.stack(seen).cpu())
    return blocks


@pytest.mark.assertion("LEVER-1")
def test_the_real_drafter_on_its_served_levers_gives_the_loops_logits_within_the_kernel_gate(checkpoint_folder: Path):
    """The drafter on the levers the plugin serves it, in CUDA graphs, against the eager drafter on the loop, on the
    real weights: every slot's logits at each anchor within KERNEL-1's gate of the loop's, a relative error of at most
    0.02 and a cosine of at least 0.9999. A replay that reads another anchor's position or lanes moves a slot's
    logits past it."""
    layers = range(FLASH_0731.n_layers - 1, FLASH_0731.n_layers)
    checkpoint = checkpoints.FLASH_0731
    served = fastest_levers(FLASH_0731, CUDA)
    fp8 = holds_fp8_state(FLASH_0731, CUDA, switch=keeps_attention_state_in_fp8(FLASH_0731_ID))

    def loaded() -> CheckpointWeights:
        return load_stage_weights(
            FLASH_0731,
            checkpoint,
            checkpoint_folder,
            layers,
            drafter=True,
            device=CUDA,
            fp8_wo_a=keeps_wo_a_in_fp8(FLASH_0731_ID),
        )

    # why: a load each, since the served levers' fused kernel rewrites the blocks' banks in place, which the weights
    # refuse once the loop has read them row-major
    eager = CudaBackend(CUDA, graphs=False, graph_bound=0)
    expected = drafted(DSparkDrafter(FLASH_0731, loaded(), eager, fp8_windows=fp8))
    graphed = CudaBackend(CUDA, graphs=True, graph_bound=MAX_SESSIONS.value * len(STEP_FAMILIES))
    found = drafted(DSparkDrafter(FLASH_0731, loaded(), graphed, served, fp8_windows=fp8))
    outside = {
        anchor: [outside_gate(row, want) for row, want in zip(logits, want_logits, strict=True)]
        for anchor, logits, want_logits in zip(ANCHORS, found, expected, strict=True)
    }
    assert outside == {anchor: [None] * K for anchor in ANCHORS}
