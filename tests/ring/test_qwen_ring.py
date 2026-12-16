"""Three stage processes of the tiny Qwen3.5 against its one-process ring, round by round (QRING-1).

The partition is the phase-4 plan's row 17. The head [0, 3) holds Gated DeltaNet layers only, the body [3, 6) runs as
`python -m pluralis.engine` processes, and the tail [6, 8), with the MTP drafter and the coordinator, runs in the test
process (`pluralis.testing.ring.three_stage_ring` with `QWEN_TINY`), over TCP. The reference is the one-process ring,
one stage holding every layer (`one_process_ring`). Both serve the same four requests one after another on the same
draw addresses, with prompts in 64-position chunks, and the test compares what a client and an operator read. Each
session's stream is compared, and so is every round record with its stamps and durations aside, as RING-1 does for
DeepSeek V4. Every stage restarts each round from the recurrent slot and the convolution columns its start position
names, so a stage that derives another slot, or reuses one a round still reads, commits other tokens than the
reference's. The ring's own records witness the paths: a rejection at each draft index, a round that kept every draft,
and a prompt split into chunks. Nothing of ours is faked.
"""

import asyncio
from collections.abc import Coroutine, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from pluralis.cli.ring_cut import QWEN_TINY
from pluralis.contracts.plan import Operation
from pluralis.contracts.profile import DraftingRule, ExecutionProfile
from pluralis.contracts.round_record import RoundRecord, RoundRow
from pluralis.engine.coordinator.endpoint import Request
from pluralis.engine.plugins.qwen3_5.config import TINY
from pluralis.testing.manifests import profile
from pluralis.testing.ring import Outcome, Ring, one_process_ring, outcome, three_stage_ring

CHUNK: Final = 64
# why: a prompt inside one chunk, one that crosses a chunk boundary, one that crosses two and ends inside a third, and
# one of exactly one chunk; each with 48 new tokens and K = 3 inside the 256-position context
PROMPT_LENGTHS: Final = (5, 70, 130, 64)
NEW_TOKENS: Final = 48
SEED: Final = 90
EVERY_PATH: Final = frozenset({"rejected-at-0", "rejected-at-1", "rejected-at-2", "fully-kept", "prompt-in-chunks"})


def requests(new_tokens: int) -> list[Request]:
    """The four requests, their prompts uniform over the vocabulary from one fixed stream, at the card's sampling."""
    generator = np.random.default_rng(SEED)
    return [
        Request(
            prompt=tuple(int(token) for token in generator.integers(0, TINY.vocab_size, size=length)),
            max_new_tokens=new_tokens,
            seed=SEED + index,
        )
        for index, length in enumerate(PROMPT_LENGTHS)
    ]


@dataclass(frozen=True)
class Served:
    """What a ring served is each session's stream and its round records."""

    outcomes: list[Outcome]
    records: list[RoundRecord]


def run[T](scenario: Coroutine[object, object, T]) -> T:
    """Run one ring's scenario on its own event loop, as each ring has its own client."""
    return asyncio.run(scenario)


async def serve(ring: Ring, new_tokens: int) -> Served:
    """Serve the four requests one after another, each submitted once the one before has finished."""
    async with ring:
        outcomes = [await outcome(ring.endpoint.submit(asked)) for asked in requests(new_tokens)]
    return Served(outcomes, ring.round_records())


def rounds(records: Sequence[RoundRecord]) -> list[tuple[object, ...]]:
    """Each record's identity, operation and rows, in plan order, which must not depend on where the ring is cut."""
    ordered = sorted(records, key=lambda record: record.plan_id)
    return [(r.plan_id, r.operation, r.ring_epoch, r.fencing_token, r.rows) for r in ordered]


def rows_of(records: Sequence[RoundRecord], operation: Operation) -> list[RoundRow]:
    """Every row of the records of one operation, in plan order."""
    ordered = sorted(records, key=lambda record: record.plan_id)
    return [row for record in ordered if record.operation is operation for row in record.rows]


def witnesses(records: Sequence[RoundRecord]) -> set[str]:
    """The paths the records show: `rejected-at-<j>` for a round whose draft j was the first rejected, `fully-kept` for
    a round that kept every draft, and `prompt-in-chunks` for a prompt chunk that starts after position 0."""
    found: set[str] = set()
    for row in rows_of(records, Operation.DECODE):
        if row.draft_count:
            kept = row.accepted_count == row.draft_count
            found.add("fully-kept" if kept else f"rejected-at-{row.accepted_count}")
    if any(row.start_position > 0 for row in rows_of(records, Operation.PREFILL)):
        found.add("prompt-in-chunks")
    return found


@dataclass(frozen=True)
class Case:
    """One QRING-1 row: the drafting rule and K, the new tokens of each session, and the paths its records witness."""

    rule: DraftingRule
    draft_length: int
    new_tokens: int
    witnessed: frozenset[str]


# why: the tiny Qwen3.5's seeded MTP layer is unrelated to its target, whose logits at the card's temperature are
# nearly flat, so a sampled draft is kept often and 48 tokens a session give every path; a point-mass draft, the
# MTP's argmax, is rarely the target's, so those rounds mostly reject at the first draft and commit one token each,
# and 16 tokens a session keep the case near the sampled row's cost
QRING_1 = [
    pytest.param(Case(DraftingRule.SAMPLED, 3, NEW_TOKENS, EVERY_PATH), id="sampled"),
    pytest.param(
        Case(DraftingRule.POINT_MASS, 3, NEW_TOKENS // 3, frozenset({"rejected-at-0", "prompt-in-chunks"})),
        id="point-mass",
    ),
    pytest.param(Case(DraftingRule.SAMPLED, 0, NEW_TOKENS, frozenset({"prompt-in-chunks"})), id="k0"),
]


@pytest.mark.slow
@pytest.mark.assertion("QRING-1")
@pytest.mark.parametrize("case", QRING_1)
def test_three_qwen_stage_processes_commit_the_one_process_rings_tokens_round_by_round(tmp_path: Path, case: Case):
    """Four sessions served by three stage processes over TCP deliver the one-process ring's tokens, and every round
    has its plan, operation, start, positions, drafts, kept and committed counts, with each stage's stamp where the
    reference has its one. A stage that derives the wrong recurrent slot or convolution columns from a frame's start
    position, that frees a slot a round still reads, or that carries a prompt chunk's state wrongly to the next chunk
    commits other tokens or other counts."""
    execution: ExecutionProfile = profile(
        draft_length=case.draft_length, drafting_rule=case.rule, prefill_chunk_positions=CHUNK
    )
    reference = run(serve(one_process_ring(execution, tmp_path / "reference", model=QWEN_TINY), case.new_tokens))
    ring = run(serve(three_stage_ring("tcp", execution, tmp_path / "ring", model=QWEN_TINY), case.new_tokens))
    assert ring.outcomes == reference.outcomes
    assert rounds(ring.records) == rounds(reference.records)
    assert {len(record.stage_stamps) for record in ring.records} == {3}
    assert {len(record.stage_stamps) for record in reference.records} == {1}
    assert witnesses(ring.records) >= case.witnessed
