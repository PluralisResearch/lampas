"""One process's tiny Qwen3.5 on a CUDA device for QDETERMINISM-1, which writes the rows and the state a prompt and
the decode frames after it leave to a file, so a test can hold two processes' runs to the same bits.

Usage: python -m pluralis.testing.qwen_rows --out FILE

The process builds the plugin's one stage of every layer on the CUDA backend of the first GPU, as a stage process does,
prefills a 130-position prompt in chunks of 64, 64 and 2 through the chunk kernels, decodes 24 positions in frames of K
+ 1 through the recurrent kernel and the row-invariant GEMM, and saves every frame's logits, each Gated DeltaNet
layer's recurrent slots and convolution window, and the configuration each autotuned kernel ran, with `torch.save` and
the tensors on the CPU. Two processes that tuned a kernel each for itself would pick their configurations by their own
timings, and two configurations compute a tile in another order. Precedent: the engine's stage process (`python -m
pluralis.engine`), which builds its stage the same way. Left out: the transport and the ring, which RING-1 runs.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import torch

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.config import ENGINE_BUILD
from pluralis.engine.kernels import triton_gated_delta
from pluralis.engine.plugins.qwen3_5.config import CHUNK_TILE, TINY
from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin
from pluralis.engine.plugins.qwen3_5.state import LinearState, StageState

CUDA: Final = torch.device("cuda", 0)
MODEL_ID: Final = "qwen3.8-tiny"
DRAFT_LENGTH: Final = 3
# why: two full prefill chunks and two positions of a third, then six decode frames of K + 1 positions
PROMPT_CHUNKS: Final = (CHUNK_TILE, CHUNK_TILE, 2)
DECODED: Final = 24
TOKEN_SEED: Final = 11


class NoLogitsError(RuntimeError):
    """The stage holding every layer, the tail, returned no logits, so the plugin broke its port's contract."""


class UnexpectedStateError(TypeError):
    """The Qwen3.5 stage made a state of another type than its own, so the plugin broke its own contract."""

    def __init__(self, state: object) -> None:
        super().__init__(f"the Qwen3.5 stage made a {type(state).__name__}")


def manifest() -> EpochManifest:
    """One stage holding every layer, the coordinator on it; no address is ever dialled."""
    profile = ExecutionProfile(
        sampling=SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=DRAFT_LENGTH,
        prefill_chunk_positions=CHUNK_TILE,
        engine_build=ENGINE_BUILD.value,
        test_ring_greedy=False,
        code_prefill_frames=False,
        code_decode_frames=False,
    )
    stage = Stage(
        node_id="node-0",
        layer_start=0,
        layer_end=TINY.num_hidden_layers,
        address=TcpAddress(host="127.0.0.1", port=29_900),
    )
    return EpochManifest(
        version=1,
        ring_id="determinism",
        ring_epoch=1,
        model_id=MODEL_ID,
        model_layer_count=TINY.num_hidden_layers,
        stages=(stage,),
        coordinator_stage=0,
        profile=profile,
    )


def rows(tokens: Sequence[int]) -> dict[str, object]:
    """The logits of every frame, prompt then decode, each layer's slots and window, and the kernels' configurations,
    all on the CPU."""
    stage = Qwen35Plugin().load_stage(manifest(), 0, CudaBackend(CUDA, graphs=False, graph_bound=0))
    state = stage.new_state(DRAFT_LENGTH)
    logits: list[torch.Tensor] = []
    start = 0
    for count in PROMPT_CHUNKS:
        output = stage.prefill(state, start, tokens[start : start + count], None)
        logits.append(_logits(output.logits))
        start += count
    while start < sum(PROMPT_CHUNKS) + DECODED:
        output = stage.run(state, start, tokens[start : start + DRAFT_LENGTH + 1], None)
        logits.append(_logits(output.logits))
        start += DRAFT_LENGTH + 1
    if not isinstance(state, StageState):
        raise UnexpectedStateError(state)
    layers = [layer for layer in state.layers if isinstance(layer, LinearState)]
    return {
        "logits": torch.cat(logits),
        "slots": [layer.recurrent.cpu() for layer in layers],
        "windows": [layer.window.cpu() for layer in layers],
        "configs": {kernel: str(config) for kernel, config in triton_gated_delta.load(CUDA).configs.items()},
    }


def _logits(logits: torch.Tensor | None) -> torch.Tensor:
    """A frame's logits on the CPU; the stage holding every layer is the tail, which always computes them."""
    if logits is None:
        raise NoLogitsError
    return logits.cpu()


def main(argv: Sequence[str]) -> int:
    """Run the tiny model once and save what it computed."""
    parser = argparse.ArgumentParser(description="One process's tiny Qwen3.5 rows on a CUDA device.")
    parser.add_argument("--out", type=Path, required=True, help="where the rows are written with torch.save")
    args = parser.parse_args(argv)
    drawn = torch.randint(
        0, TINY.vocab_size, (TINY.max_positions,), generator=torch.Generator().manual_seed(TOKEN_SEED)
    )
    torch.save(rows([int(token) for token in drawn]), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
