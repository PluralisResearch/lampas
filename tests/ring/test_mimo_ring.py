"""Three stage processes of the tiny MiMo-V2 against the same three stages built in one process, round by round
(RING-1's MiMo row).

The ring lane's cut of the tiny MiMo-V2 runs as an operator would run it. The head [0, 3) and the body [3, 6) run as
`python -m pluralis.engine` processes, and the tail [6, 8), with DFlash and the coordinator, runs in the test process
(`pluralis.testing.ring.three_stage_ring`), over TCP. Each frame carries the residual rows and the running sum of the
taps, and the tail's drafter reads that sum, whose roundings depend on where the ring is cut. So the reference is the
same three stages built in the test process and linked over the memory adapter
(`pluralis.testing.ring.one_process_three_stage_ring`), never the one-process ring: the two compute the same
arithmetic, and only the processes, the transport and the frames' bytes between them differ. Both serve the same four
requests one after another on the same draw addresses, and the test compares each session's stream and every round
record with its stamps and durations aside, as RING-1 does for DeepSeek V4. The ring's own records witness a rejection
at each of DFlash's seven draft indices and a round that kept every draft. Nothing of ours is faked.
"""

import asyncio
from collections.abc import Coroutine, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from pluralis.cli.ring_cut import prefill_chunk, ring_model
from pluralis.contracts.plan import Operation
from pluralis.contracts.profile import DraftingRule
from pluralis.contracts.round_record import RoundRecord
from pluralis.engine.coordinator.endpoint import Request
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID, TINY
from pluralis.testing.manifests import profile
from pluralis.testing.ring import Outcome, Ring, one_process_three_stage_ring, outcome, three_stage_ring

MIMO_TINY: Final = ring_model(MIMO_V2_TINY_ID, 3)
K: Final = TINY.drafter.block_size - 1
# why: a prompt inside one chunk, ones that cross one and two chunk boundaries, and one that wraps the window layers'
# 8-position window before the first draft
PROMPT_LENGTHS: Final = (5, 17, 33, 40)
SEED: Final = 70
EVERY_PATH: Final = frozenset({*(f"rejected-at-{index}" for index in range(K)), "fully-kept"})


@dataclass(frozen=True)
class Case:
    """One row: the drafting rule, K, whether the ring is a greedy test ring, the requests' temperature (the ring's
    when None), each session's new tokens, and the paths its records witness."""

    rule: DraftingRule
    draft_length: int
    greedy: bool
    temperature: float | None
    new_tokens: int
    witnessed: frozenset[str]


def requests(new_tokens: int, temperature: float | None) -> list[Request]:
    """The four requests, their prompts uniform over the vocabulary from one fixed stream, at `temperature`, or at the
    ring's when None."""
    generator = np.random.default_rng(SEED)
    return [
        Request(
            prompt=tuple(int(token) for token in generator.integers(0, TINY.vocab_size, size=length)),
            max_new_tokens=new_tokens,
            seed=SEED + index,
            temperature=temperature,
        )
        for index, length in enumerate(PROMPT_LENGTHS)
    ]


@dataclass(frozen=True)
class Served:
    """What a ring served: each session's stream and its round records."""

    outcomes: list[Outcome]
    records: list[RoundRecord]


def run[T](scenario: Coroutine[object, object, T]) -> T:
    """Run one ring's scenario on its own event loop, as each ring has its own client."""
    return asyncio.run(scenario)


async def serve(ring: Ring, case: Case) -> Served:
    """Serve the case's four requests one after another, each submitted once the one before has finished."""
    async with ring:
        outcomes = [
            await outcome(ring.endpoint.submit(asked)) for asked in requests(case.new_tokens, case.temperature)
        ]
    return Served(outcomes, ring.round_records())


def rounds(records: Sequence[RoundRecord]) -> list[tuple[object, ...]]:
    """Each record's identity, operation and rows, in plan order."""
    ordered = sorted(records, key=lambda record: record.plan_id)
    return [(r.plan_id, r.operation, r.ring_epoch, r.fencing_token, r.rows) for r in ordered]


def witnesses(records: Sequence[RoundRecord]) -> set[str]:
    """The paths the records show: `rejected-at-<j>` for a round whose draft j was the first rejected and `fully-kept`
    for a round that kept every draft."""
    rows = [row for record in records if record.operation is Operation.DECODE for row in record.rows]
    return {
        "fully-kept" if row.accepted_count == row.draft_count else f"rejected-at-{row.accepted_count}"
        for row in rows
        if row.draft_count
    }


# why: the tiny MiMo-V2's seeded drafter is unrelated to its target. At temperature 1.0 about half of its first drafts
# are rejected and a round keeps all seven about once in a hundred, so the sampled row asks for temperature 2.0, where
# both laws are flatter; at request seeds 70 to 77 its 80 tokens a session took 84 to 103 rounds on Apple silicon
# (torch 2.14.1), each showing every path, the rarest (a rejection at the last draft) 1 to 7 times. At temperature 0
# the target's argmax is rarely DFlash's, so those rounds reject at the first draft, rewind seven positions and commit
# one token each, and 16 tokens a session keep the greedy rows near the sampled row's cost
CASES: Final = [
    pytest.param(Case(DraftingRule.SAMPLED, K, False, 2.0, 80, EVERY_PATH), id="sampled-k7"),
    pytest.param(Case(DraftingRule.POINT_MASS, K, True, None, 16, frozenset({"rejected-at-0"})), id="greedy-k7"),
    pytest.param(Case(DraftingRule.SAMPLED, 0, True, None, 16, frozenset()), id="greedy-k0"),
]


@pytest.mark.slow
@pytest.mark.assertion("RING-1")
@pytest.mark.parametrize("case", CASES)
def test_three_mimo_stage_processes_commit_the_in_process_stages_tokens_round_by_round(tmp_path: Path, case: Case):
    """Four sessions served by three MiMo-V2 stage processes over TCP deliver the tokens of the same three stages
    built in the test process, and every round has its plan, operation, start, positions, drafts, kept and committed
    counts, with each stage's stamp. A ring that serves only V4's or Qwen's shapes (a frame of hidden rows and taps, a
    tail whose drafter reads summed taps, a block of seven drafts) fails to serve; a TCP link that delivers other
    bytes of a frame than the memory adapter does, a stage process built unlike the stage in the test process, or a
    draw address that depends on the process commits other tokens or other counts. Both rings encode frames through
    the same codec, so the codec's own layout of the hidden rows and taps is not what this test holds."""
    execution = profile(
        draft_length=case.draft_length,
        drafting_rule=case.rule,
        prefill_chunk_positions=prefill_chunk(MIMO_V2_TINY_ID),
        test_ring_greedy=case.greedy,
    )
    reference = run(serve(one_process_three_stage_ring(execution, tmp_path / "reference", model=MIMO_TINY), case))
    ring = run(serve(three_stage_ring("tcp", execution, tmp_path / "ring", model=MIMO_TINY), case))
    assert ring.outcomes == reference.outcomes
    assert rounds(ring.records) == rounds(reference.records)
    assert {len(record.stage_stamps) for record in ring.records} == {3}
    assert witnesses(ring.records) >= case.witnessed
