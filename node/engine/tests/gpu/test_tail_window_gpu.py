"""The tail writes only the prompt positions a draft reads into DSpark's window (TAIL-5), on one CUDA device with its
steps replayed from graphs, as a served tail's are. The quantised tiny DeepSeek V4 (fp8 weights, fp4 experts) takes
the levers V4 Flash takes, which run DSpark's commit and draft steps inside graphs, one capture a slot; the bf16 tiny
runs them eagerly. Each committed position runs the commit step's graph once, so the tail's 16 committed positions
are 16 runs where the twin's every position makes 40. The case and its twin state are `pluralis.testing.tail_window`'s,
which the ring lane runs on the CPU."""

import dataclasses
from collections import Counter
from collections.abc import Callable, Hashable
from typing import Final, override

import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.deepseek_v4.drafter import COMMIT_STEP
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.ports import GraphVariant
from pluralis.testing.manifests import manifest, profile
from pluralis.testing.tail_window import ONE_STAGE, K, WindowCase, window_case

CUDA: Final = torch.device("cuda", 0)
QUANTISED: Final = dataclasses.replace(DEEPSEEK_V4_TINY, model_id="deepseek-v4-tiny-quantised")


class _Counted(CudaBackend):
    """The CUDA backend, counting the runs of each drafter slot's commit-step graph, a capture or a replay."""

    def __init__(self, *, graph_bound: int) -> None:
        super().__init__(CUDA, graphs=True, graph_bound=graph_bound)
        self.commit_steps: Counter[int | bool | str] = Counter()

    @override
    def forward[**P, R](self, variant: Hashable, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        if isinstance(variant, GraphVariant) and variant.family == COMMIT_STEP:
            self.commit_steps[variant.key[0]] += 1
        return super().forward(variant, fn, *args, **kwargs)


# why: typed CudaBackend, since pyright matches the backend port against CudaBackend's own forward and refuses a
# subclass's override of the generic method, the same signature
def quantised_case(backend: CudaBackend, chunk: int) -> WindowCase:
    """TAIL-5's case on the quantised tiny at prompt chunks of `chunk` positions, on `backend`."""
    return window_case(backend, chunk, QUANTISED)


@pytest.mark.assertion("TAIL-5")
@pytest.mark.parametrize(
    ("chunk", "calls"),
    [
        pytest.param(
            16,
            (("advance", 0, 16), ("advance", 16, 8), ("commit", 24, 8), ("commit", 32, 8)),
            id="the-lanes-16-split-mid-prompt",
        ),
        pytest.param(
            10,
            (("advance", 0, 10), ("advance", 10, 10), ("advance", 20, 4), ("commit", 24, 6), ("commit", 30, 10)),
            id="10-split-mid-prompt",
        ),
        pytest.param(20, (("advance", 0, 20), ("advance", 20, 4), ("commit", 24, 16)), id="20-split-in-the-last"),
    ],
)
def test_a_prompt_writes_only_the_window_and_drafts_what_writing_every_position_drafts_on_the_gpu(chunk, calls):
    """A 40-token prompt prefilled in chunks of 16, 10 or 20 positions through the quantised tiny's tail on graphs
    advances positions 0 to 23 and commits 24 to 39, the 16 DSpark's window keeps. Its state then counts 40 committed
    positions, its slot runs the commit step's graph 16 times where the twin's runs it 40, and the windows of DSpark's
    three layers and the first block's three slots of logits equal by bits those of the twin state that committed
    every position, the kept ones in calls of the same widths, each replaying the same captured steps. A tail that
    wrote every position fails the calls, an advance that ran the commit step fails the runs, and one that sliced a
    split chunk's taps at the wrong offset, or advanced the wrong count, fails a window or the count."""
    ring = manifest(ONE_STAGE, execution=profile(draft_length=K), model=QUANTISED)
    counted = _Counted(graph_bound=DeepSeekV4Plugin().graph_count(ring, 0))
    case = quantised_case(counted, chunk)
    # why: slot 0 is the one the drafter warms on at its load, one commit, then the tail's session's; slot 1 the twin's
    runs = {0: 1 + 16, 1: 40}
    assert (case.calls, case.committed, dict(counted.commit_steps), case.windows, case.logits) == (
        calls,
        40,
        runs,
        (None, None, None),
        (None, None, None),
    )
