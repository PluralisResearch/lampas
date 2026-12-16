"""A finished ring leaves no reference cycle that holds a tensor (CYCLE-1).

CPython frees an object that only reference cycles reach when its cycle collector runs, not when its last use ends, so
a stage's tensors that such a cycle holds outlive the stage until then; on a GPU that is device memory no measured
headroom plans for. The test serves RING-1's four sessions, a few tokens each, through the lane's two rings built in
this process, the one-process ring and the three-stage ring, whose tail runs here with the coordinator over TCP. It
serves them for the tiny DeepSeek V4 and the tiny Qwen3.5 with the cycle collector off, and once both rings are
dropped it counts the tensors among what one collection then finds (`pluralis.testing.cyclic_garbage`). The head and
the body run as stage processes, whose objects end with them. The gpu lane holds the same rings on the GPU to the
device bytes that collection frees.

CYCLE-2 holds the helper itself to freeing what it found under a caller's `gc.DEBUG_SAVEALL`, which a leak hunt sets,
so the collection that frees the garbage never saves it back and a GPU run reads the bytes that collection gives back.
"""

import asyncio
import gc
import weakref
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, QWEN_TINY, RingModel
from pluralis.contracts.profile import DraftingRule
from pluralis.engine.coordinator.endpoint import Request
from pluralis.engine.plugins.deepseek_v4.config import TINY as V4_TINY
from pluralis.engine.plugins.qwen3_5.config import TINY as QWEN_TINY_CONFIG
from pluralis.testing.cyclic_garbage import cyclic_garbage
from pluralis.testing.manifests import profile
from pluralis.testing.ring import Ring, one_process_ring, outcome, three_stage_ring

# why: RING-1's four prompts, which split into prompt chunks and cross the tiny V4's compression boundaries; a few
# tokens a session give each ring decode rounds with drafts, which is every path a stage object takes
PROMPT_LENGTHS: Final = (5, 17, 33, 40)
NEW_TOKENS: Final = 8
SEED: Final = 80


@dataclass(frozen=True)
class Case:
    """One model's rings: the tiny model, its vocabulary and the prompt chunk its plugin takes."""

    model: RingModel
    vocab_size: int
    prefill_chunk_positions: int


def requests(vocab_size: int) -> list[Request]:
    """The four requests, their prompts uniform over the vocabulary from one fixed stream, at the card's sampling."""
    generator = np.random.default_rng(SEED)
    return [
        Request(
            prompt=tuple(int(token) for token in generator.integers(0, vocab_size, size=length)),
            max_new_tokens=NEW_TOKENS,
            seed=SEED + index,
        )
        for index, length in enumerate(PROMPT_LENGTHS)
    ]


async def serve(ring: Ring, vocab_size: int) -> None:
    """Serve the four requests one after another, each submitted once the one before has finished."""
    async with ring:
        for asked in requests(vocab_size):
            await outcome(ring.endpoint.submit(asked))


def serve_both_rings(case: Case, record_dir: Path) -> None:
    """Serve the requests through the one-process ring and then the three-stage ring, each on its own event loop and
    dropped once it has served."""
    execution = profile(
        draft_length=3, drafting_rule=DraftingRule.SAMPLED, prefill_chunk_positions=case.prefill_chunk_positions
    )
    asyncio.run(serve(one_process_ring(execution, record_dir / "reference", model=case.model), case.vocab_size))
    asyncio.run(serve(three_stage_ring("tcp", execution, record_dir / "ring", model=case.model), case.vocab_size))


@pytest.mark.slow
@pytest.mark.assertion("CYCLE-1")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Case(DEEPSEEK_V4_TINY, V4_TINY.vocab_size, 16), id="deepseek-v4-tiny"),
        pytest.param(Case(QWEN_TINY, QWEN_TINY_CONFIG.vocab_size, 64), id="qwen-tiny"),
    ],
)
def test_a_finished_ring_leaves_no_reference_cycle_holding_a_tensor(tmp_path: Path, case: Case):
    """Once the one-process ring and the three-stage ring have served and been dropped, the cycle collector finds no
    tensor, so no reference cycle holds a weight, a state slot or a buffer of a stage built in this process. A stage
    object that a cycle holds keeps every tensor it reaches alive until the collector runs, and three such cycles fail
    the test: a stage model whose slot table keeps the model's own slot maker, a coordinator whose reader, cancelled
    at the stop, keeps a traceback whose frame holds the wait that holds the reader's task, and an engine whose prefill
    outbox wakes the coordinator through one of the engine's own methods."""
    garbage = cyclic_garbage(serve_both_rings, case, tmp_path)
    assert (garbage.tensors, garbage.tensor_bytes) == (0, 0), garbage.kinds


def leave_a_tensor_to_a_cycle(watched: list[weakref.ref[np.ndarray]]) -> None:
    """Leave a tensor over a numpy array of 1,024 float32 values, 4,096 B, that only a list holding itself and the
    tensor reaches, and watch the array through a weak reference. The tensor's storage holds the array, and no
    collection sees that reference, so the array goes exactly when the storage is freed."""
    array = np.zeros(1024, dtype=np.float32)
    watched.append(weakref.ref(array))
    cycle: list[object] = [torch.from_numpy(array)]
    cycle.append(cycle)


@pytest.fixture
def saving_collector() -> Iterator[int]:
    """The cycle collector with `gc.DEBUG_SAVEALL` set, as a caller debugging a leak sets it; it yields the debug flags
    the caller then has. The test's flags come back after it, and what the flag saved meanwhile leaves `gc.garbage`."""
    flags, start = gc.get_debug(), len(gc.garbage)
    gc.set_debug(flags | gc.DEBUG_SAVEALL)
    yield flags | gc.DEBUG_SAVEALL
    gc.set_debug(flags)
    del gc.garbage[start:]


@pytest.mark.assertion("CYCLE-2")
def test_the_cycle_helper_frees_what_it_found_under_the_callers_debug_saveall(saving_collector: int):
    """Under the caller's `gc.DEBUG_SAVEALL`, the helper still counts the tensor that only a cycle keeps, frees its
    storage before it returns and hands the caller's flags back. A helper that set the caller's flags again before its
    last collection would save the cycle back into `gc.garbage`, and one that left the cycle in `gc.garbage` through
    that collection would leave it to the next; either way the storage outlives the helper and a GPU run reads no
    freed byte. A weak reference to the tensor itself cannot tell: the collection that finds the cycle clears it."""
    watched: list[weakref.ref[np.ndarray]] = []

    garbage = cyclic_garbage(leave_a_tensor_to_a_cycle, watched)

    assert (garbage.tensors, garbage.tensor_bytes, watched[0]() is None, gc.get_debug()) == (
        1,
        4096,
        True,
        saving_collector,
    )
