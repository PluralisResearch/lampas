"""A MiMo-V2 stage on a CUDA device keeps a row exact when the drafts after it change (DRAFTS-1) and keeps no rejected
draft's state through a rewind (MSLOT-1), in the gpu lane.

The tiny MiMo's whole model, layers 0 to 7, loads as one stage on the GPU with graphs as a stage process loads it, and
two sessions run the ring lane's MSLOT-1 sequence through it: a 70-token prompt in chunks of 32, 32 and 6, then
fourteen frames of K + 1 = 4, one session with each frame's last tokens replaced and the other with the true tokens,
each next frame from the first replaced position, so every rewind depth from 1 to K + 1 leads into a frame with kept
rows and the window layers' 40-slot rings wrap twice. The clean session takes the slot the load warmed, every width
captured, and the other a second slot, whose step of a width captures at its first frame of that width, in mid-session,
after the backend's three warm-up runs over the frame's own rows. On the GPU a frame's rows run through the layer's
fused Triton kernels, the routed experts' grouping by the frame's routing, cuBLAS at the frame's width and the
attention's packed tiles, which read every key of a tile for all of its rows and mask each row's own, so a later row's
key or value reaches an earlier row's arithmetic there as it doesn't on the CPU.
"""

from typing import Final

import pytest
import torch

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID, TINY
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.mimo_v2.state import PROMPT_CHUNK
from pluralis.engine.ports import StageOutput
from pluralis.testing.manifests import profile

CUDA: Final = torch.device("cuda", 0)
K: Final = 3
PROMPT_CHUNKS: Final = (32, 32, 6)
# why: each frame after the prompt is K + 1 wide with its last 4, 1, 1, 2, 2, 3 and 3 tokens rejected, twice over,
# which takes the kept rows to position 94, past the window rings' second wrap at 80
REJECTED: Final = (4, 1, 1, 2, 2, 3, 3) * 2
# why: every frame's tokens, the prompt's and K + 1 for each frame after it
LENGTH: Final = sum(PROMPT_CHUNKS) + (K + 1) * len(REJECTED)
SEQUENCE: Final = tuple(
    torch.randint(0, TINY.vocab_size, (LENGTH,), generator=torch.Generator().manual_seed(7)).tolist()
)


def logits_of(output: StageOutput) -> torch.Tensor:
    """The tail's logits of a frame."""
    assert output.logits is not None
    return output.logits


@pytest.mark.assertion("DRAFTS-1")
@pytest.mark.assertion("MSLOT-1")
def test_a_rewound_mimo_session_on_cuda_keeps_a_clean_sessions_rows_exactly():
    """Every kept row's logits, in each frame with replaced drafts and in every frame after a rewind, equal the
    true-token session's bit for bit. A kernel whose row reads a later row of its frame unmasked, or whose arithmetic
    for a row follows the frame's other rows' values (a frame-wide activation scale, a routed expert's sums in an order
    its other tokens set), fails in the frame itself; a rejected key or value left in a global row or a window slot,
    or a key range read from the frame's stale positions, fails in a frame after the rewind; and a capture whose
    warm-up runs leave a row the frame's own run would not leave, on the second slot, whose widths 32, 6 and 4 capture
    at their first frame, fails in a later frame that reads the row."""
    ring = EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=MIMO_V2_TINY_ID,
        model_layer_count=TINY.num_hidden_layers,
        stages=(
            Stage(
                node_id="node-0",
                layer_start=0,
                layer_end=TINY.num_hidden_layers,
                address=TcpAddress(host="127.0.0.1", port=29_700),
            ),
        ),
        coordinator_stage=0,
        profile=profile(draft_length=K, prefill_chunk_positions=PROMPT_CHUNK),
    )
    stage = MiMoV2Plugin().load_stage(
        ring, 0, CudaBackend(CUDA, graphs=True, graph_bound=MiMoV2Plugin().graph_count(ring, 0))
    )
    clean, dirty = stage.new_state(K), stage.new_state(K)
    start = 0
    for count in PROMPT_CHUNKS:
        stage.prefill(clean, start, SEQUENCE[start : start + count], None)
        stage.prefill(dirty, start, SEQUENCE[start : start + count], None)
        start += count
    differing = []
    for rejected in REJECTED:
        tokens = list(SEQUENCE[start : start + K + 1])
        kept = K + 1 - rejected
        replaced = tokens[:kept] + [(token + 1) % TINY.vocab_size for token in tokens[kept:]]
        expected = logits_of(stage.run(clean, start, tokens, None))
        actual = logits_of(stage.run(dirty, start, replaced, None))
        if not torch.equal(actual[:kept], expected[:kept]):
            differing.append(f"the frame at position {start}, {rejected} rejected")
        start += kept
    assert differing == []
