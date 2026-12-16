"""Three stage processes against the one-process ring, round by round (RING-1, RING-2), a prompt's chunks in flight
together up to the ring's depth and a stage killed under them (PIPE-1), and speculative decoding against plain
decoding on a greedy test ring (IDENTITY-3).

The ring lane's partition runs as an operator would run it. The head [0, 3) and the body [3, 5) run as `python -m
pluralis.engine` processes, and the tail [5, 8) runs in the test process with the coordinator
(`pluralis.testing.ring.three_stage_ring`), over TCP and over Iroh QUIC. The reference is the one-process ring, one
stage holding every layer (`pluralis.testing.ring.one_process_ring`). Both serve the same four requests one after
another on the same draw addresses, and the test compares what a client and an operator read. That is each session's
stream, and every round record with its stamps and durations aside. Session ids and plan ids run from 1 in each ring,
and the plan that only releases a finished session writes no record in either. The gpu lane's reference, the same three
stages built in the test process (`pluralis.testing.ring.one_process_three_stage_ring`), is held to the one-process
ring here, where a cut changes no bit. The ring's own records witness that the run took the paths a distributed fault
shows on. Those paths are a rejection at each draft index, a round that kept every draft, and a rewind across a
position where a compressed entry completes. On a greedy test ring, whose profile holds temperature 0 and whose stages
the launcher starts with `--test-ring`, the identity check serves its requests drafted on the three stages and
plain (K = 0) on the one-process ring, and the tokens must match one for one. It runs on the tiny V4 at eight tokens
(`deepseek-v4-tiny-vocab-8`), whose seeded drafter's argmax meets its target's often enough that the drafted runs keep
drafts, reject them at each index and add a bonus, at K = 3 and at K = 1. Nothing of ours is faked."""

import asyncio
import itertools
from collections import Counter
from collections.abc import Coroutine, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from pluralis.contracts.manifest import EpochManifest, IrohAddress
from pluralis.contracts.plan import Operation
from pluralis.contracts.profile import DraftingRule, ExecutionProfile
from pluralis.contracts.round_record import RoundRecord, RoundRow
from pluralis.engine.coordinator.endpoint import CoordinatorStoppedError, FinishReason, Request
from pluralis.engine.plugins.deepseek_v4.config import TINY, TINY_VOCAB_8
from pluralis.telemetry.catalog import EventName
from pluralis.testing.manifests import DEEPSEEK_V4_TINY_VOCAB_8, profile
from pluralis.testing.ring import (
    Outcome,
    Ring,
    one_process_ring,
    one_process_three_stage_ring,
    outcome,
    three_stage_ring,
)
from pluralis.testing.stage_process import Adapter, StageProcess

# why: the ring lane's 16-position chunks split all but the first prompt, and the 40-token prompt crosses the
# ratio-4 and ratio-8 compression boundaries and wraps the 16-slot window before the first draft
PROMPT_LENGTHS = (5, 17, 33, 40)
NEW_TOKENS = 48
SEED = 80
# why: a compressed entry completes at position p when p + 1 is a multiple of a layer's ratio
RATIOS = frozenset(ratio for ratio in TINY.compress_ratios[: TINY.n_layers] if ratio)
EVERY_PATH = frozenset({"rejected-at-0", "rejected-at-1", "rejected-at-2", "fully-kept", "rewound-across-a-boundary"})


def requests(
    new_tokens: int, vocab_size: int = TINY.vocab_size, lengths: tuple[int, ...] = PROMPT_LENGTHS
) -> list[Request]:
    """A request for each prompt length, their prompts uniform over the vocabulary from one fixed stream, at the card's
    sampling."""
    generator = np.random.default_rng(SEED)
    return [
        Request(
            prompt=tuple(int(token) for token in generator.integers(0, vocab_size, size=length)),
            max_new_tokens=new_tokens,
            seed=SEED + index,
        )
        for index, length in enumerate(lengths)
    ]


@dataclass(frozen=True)
class Served:
    """What a ring served. It holds each session's stream, its round records, every stage's event record and its
    manifest."""

    outcomes: list[Outcome]
    records: list[RoundRecord]
    stage_events: list[list[dict[str, object]]]
    manifest: EpochManifest


def run[T](scenario: Coroutine[object, object, T]) -> T:
    """Run one ring's scenario on its own event loop, as each ring has its own client."""
    return asyncio.run(scenario)


async def serve(
    ring: Ring, new_tokens: int, vocab_size: int = TINY.vocab_size, lengths: tuple[int, ...] = PROMPT_LENGTHS
) -> Served:
    """Serve the requests one after another, each submitted once the one before has finished."""
    async with ring:
        outcomes = [await outcome(ring.endpoint.submit(asked)) for asked in requests(new_tokens, vocab_size, lengths)]
    return Served(outcomes, ring.round_records(), ring.stage_events(), ring.manifest)


def both(tmp_path: Path, adapter: Adapter, execution: ExecutionProfile, new_tokens: int) -> tuple[Served, Served]:
    """The reference's service and the three-stage ring's, of the same requests under the same profile."""
    reference = run(serve(one_process_ring(execution, tmp_path / "reference"), new_tokens))
    ring = run(serve(three_stage_ring(adapter, execution, tmp_path / "ring"), new_tokens))
    return reference, ring


def rounds(records: Sequence[RoundRecord]) -> list[tuple[object, ...]]:
    """Each record's identity, operation and rows, in plan order, is what must not depend on where the ring is cut."""
    ordered = sorted(records, key=lambda record: record.plan_id)
    return [(r.plan_id, r.operation, r.ring_epoch, r.fencing_token, r.rows) for r in ordered]


def decode_rows(records: Sequence[RoundRecord]) -> list[list[RoundRow]]:
    """Each session's decode rows, in plan order."""
    by_session: dict[str, list[RoundRow]] = {}
    for record in sorted(records, key=lambda record: record.plan_id):
        if record.operation is Operation.DECODE:
            for row in record.rows:
                by_session.setdefault(row.session_id, []).append(row)
    return list(by_session.values())


def witnesses(records: Sequence[RoundRecord]) -> set[str]:
    """The paths the records show are `rejected-at-<j>` for a round whose draft j was the first rejected, `fully-kept`
    for a round that kept every draft, and `rewound-across-a-boundary` for a next round starting before a position,
    written from a rejected draft, at which a compressed entry completes."""
    found: set[str] = set()
    for rows in decode_rows(records):
        for row in rows:
            if row.draft_count:
                kept = row.accepted_count == row.draft_count
                found.add("fully-kept" if kept else f"rejected-at-{row.accepted_count}")
        for row, later in itertools.pairwise(rows):
            rewritten = range(later.start_position, row.start_position + row.position_count)
            if any((position + 1) % ratio == 0 for position in rewritten for ratio in RATIOS):
                found.add("rewound-across-a-boundary")
    return found


def stamp_counts(records: Sequence[RoundRecord]) -> set[int]:
    """How many stage stamps the records carry."""
    return {len(record.stage_stamps) for record in records}


@dataclass(frozen=True)
class Case:
    """One RING-1 row, with the drafting rule and K, the new tokens of each session, and the paths its records
    witness."""

    rule: DraftingRule
    draft_length: int
    new_tokens: int
    witnessed: frozenset[str]


# why: the tiny V4's seeded drafter is unrelated to its target, so at the card's temperature 1.0 a sampled draft is
# kept about four times in five, and 48 tokens a session give about 59 rounds with every path. The target almost never
# gives its drafter's argmax, a point-mass draft, enough mass to keep it. Those rounds reject at the first draft,
# rewind three positions and commit one token each, so 16 tokens a session give about 64 rounds at the sampled row's
# cost, which keeps each case near a minute on a 2-CPU runner under coverage.
RING_1 = [
    pytest.param(Case(DraftingRule.SAMPLED, 3, NEW_TOKENS, EVERY_PATH), id="sampled"),
    pytest.param(
        Case(DraftingRule.POINT_MASS, 3, NEW_TOKENS // 3, frozenset({"rejected-at-0", "rewound-across-a-boundary"})),
        id="point-mass",
    ),
    pytest.param(Case(DraftingRule.SAMPLED, 0, NEW_TOKENS, frozenset()), id="k0"),
]


@pytest.mark.slow
@pytest.mark.assertion("RING-1")
@pytest.mark.parametrize("case", RING_1)
def test_over_tcp_three_stage_processes_commit_the_one_process_rings_tokens_round_by_round(tmp_path, case):
    """Four sessions served by three stage processes over TCP deliver the reference's tokens, and every round has the
    reference's plan, operation, start, positions, drafts, kept and committed counts, with each stage's stamp where
    the reference has its one. A frame relayed with the wrong plan, a stage running stale state after a rewind, a
    draw address that depends on the process, or a hop that loses or reorders bits fails."""
    execution = profile(draft_length=case.draft_length, drafting_rule=case.rule)
    reference, ring = both(tmp_path, "tcp", execution, case.new_tokens)
    assert ring.outcomes == reference.outcomes
    assert rounds(ring.records) == rounds(reference.records)
    assert (stamp_counts(ring.records), stamp_counts(reference.records)) == ({3}, {1})
    assert witnesses(ring.records) >= case.witnessed


@pytest.mark.slow
@pytest.mark.assertion("RING-1")
def test_the_three_stages_built_in_one_process_commit_the_one_process_rings_tokens_round_by_round(tmp_path):
    """The gpu lane's RING-1 reference, the head and the body served on threads of the test process and linked to the
    tail over the memory adapter, delivers the one-process ring's tokens and rounds on the CPU, with each stage's
    stamp. A stage linked to the wrong neighbour, built unlike its stage process, or a thread that never serves or
    never stops when the ring closes fails here, not on a rented GPU."""
    execution = profile(draft_length=3, drafting_rule=DraftingRule.SAMPLED)
    reference = run(serve(one_process_ring(execution, tmp_path / "reference"), NEW_TOKENS))
    chained = run(serve(one_process_three_stage_ring(execution, tmp_path / "chained"), NEW_TOKENS))
    assert chained.outcomes == reference.outcomes
    assert rounds(chained.records) == rounds(reference.records)
    assert stamp_counts(chained.records) == {3}


# why: one chunk more than the depth of the three-stage ring, the stage count plus one, at the ring lane's 16-position
# chunks, so the scheduler must hold the fifth chunk back until a result comes
DEPTH = 4
DEEP_PROMPT = tuple(range(1, 16 * (DEPTH + 1) + 1))
DEEP_TOKENS = 4
CLOCK32 = 2**32


def peak_in_flight(records: Sequence[RoundRecord]) -> int:
    """The most prompt chunks in flight at once: at each chunk's issue, how many chunks issued by then had no result
    back, each stamp on the tail's clock counted from the first chunk's issue, modulo its 32 bits."""
    chunks = [record for record in records if record.operation is Operation.PREFILL]
    first = min(chunks, key=lambda record: record.plan_id).issued_us
    spans = [((r.issued_us - first) % CLOCK32, (r.completed_us - first) % CLOCK32) for r in chunks]
    return max(sum(start <= issued < end for start, end in spans) for issued, _ in spans)


@pytest.mark.slow
@pytest.mark.assertion("PIPE-1")
def test_a_prompt_longer_than_the_depth_flies_that_many_chunks_together_and_applies_them_in_order(tmp_path):
    """An 80-token prompt of five 16-position chunks, admitted before three stage processes over TCP serve it. The
    role's first scheduling runs loop passes before the tail's egress thread starts, so it fills the two-frame prefill
    outbox with the first two chunks and holds the third back for want of room, under the depth of four; the third
    goes once a frame leaves the outbox, before the first chunk's result comes back. At the peak four chunks, the
    stage count plus one, are in flight together; the round records, written as results are applied, hold each chunk
    once, in position order with no gap; and the client receives the 4 tokens it asked for, then the end at the token
    limit. A role that issues a held chunk only once a result comes (the third issued after the first result), a
    scheduler that ignores the outbox's room (more than two chunks at the first scheduling), stops short of the depth
    or passes it (a peak other than 4), or a coordinator that applies a chunk twice, out of order or past a gap,
    fails."""
    asked = Request(prompt=DEEP_PROMPT, max_new_tokens=DEEP_TOKENS, seed=SEED)

    async def scenario() -> tuple[list[int], Outcome, list[RoundRecord]]:
        ring = three_stage_ring("tcp", profile(), tmp_path)
        handle = ring.endpoint.submit(asked)
        async with ring:
            # why: the block begins at most one loop pass after the role's first scheduling, and the tail's egress
            # thread starts passes later, once its link is open and pinned, so no frame has left the outbox yet
            first_scheduled = [plan.rows[0].start_position for plan in ring.coordinator.in_flight]
            served = await outcome(handle)
        return first_scheduled, served, ring.round_records()

    first_scheduled, served, records = run(scenario())
    chunks = [record for record in records if record.operation is Operation.PREFILL]
    applied = [(record.rows[0].start_position, record.rows[0].position_count) for record in chunks]
    first, third = chunks[0], chunks[2]
    third_issued = (third.issued_us - first.issued_us) % CLOCK32
    first_back = (first.completed_us - first.issued_us) % CLOCK32
    assert applied == [(0, 16), (16, 16), (32, 16), (48, 16), (64, 16)]
    assert (first_scheduled, third_issued < first_back, peak_in_flight(records)) == ([0, 16], True, DEPTH)
    assert (served.offsets, served.reason) == ((0, 1, 2, 3), FinishReason.MAX_TOKENS)


# why: a request that goes round first opens every link, so the kill closes open links; its prompt is one chunk
WARM = Request(prompt=DEEP_PROMPT[:8], max_new_tokens=2, seed=SEED)
# units: seconds for the prompt's stream to end once the body is killed, and for its chunks to fly: the links' QUIC
# idle timeout (3 s) closes the dead stage's links, and a ring that ignored the close would wait out the oldest
# chunk's RESULT_DEADLINE_S (300 s)
LINK_CLOSED_S = 10.0


async def chunks_flying(ring: Ring) -> list[int]:
    """The start positions of the plans in flight once a prompt chunk is among them; `TimeoutError` past
    LINK_CLOSED_S."""
    async with asyncio.timeout(LINK_CLOSED_S):
        while not any(plan.operation is Operation.PREFILL for plan in ring.coordinator.in_flight):  # noqa: ASYNC110  # why: the role signals no issue to wait on
            await asyncio.sleep(0)
    return [plan.rows[0].start_position for plan in ring.coordinator.in_flight]


@pytest.mark.slow
@pytest.mark.assertion("PIPE-1")
def test_a_stage_killed_while_a_prompts_chunks_fly_stops_the_ring_before_the_deadline(tmp_path):
    """Three stage processes over QUIC serve a request, then an 80-token prompt whose first two chunks are in flight
    when the body's process is killed with SIGKILL, as the kernel's out-of-memory killer ends one. The body sends no
    close, so its neighbours' QUIC idle timeout closes its links; the tail's engine stops on its closed link and the
    role with it, and the prompt's stream ends with CoordinatorStoppedError within 10 s, long before the oldest
    chunk's 300 s deadline. An engine that serves on past a closed link, or a node that leaves the role serving once
    its engine has stopped, waits out the deadline instead."""

    async def scenario() -> list[int]:
        ring = three_stage_ring("quic", profile(), tmp_path)
        async with ring:
            await outcome(ring.endpoint.submit(WARM))
            handle = ring.endpoint.submit(Request(prompt=DEEP_PROMPT, max_new_tokens=DEEP_TOKENS, seed=SEED))
            flying = await chunks_flying(ring)
            cast("StageProcess", ring.processes[1]).kill()
            async with asyncio.timeout(LINK_CLOSED_S):
                with pytest.raises(CoordinatorStoppedError, match="'s-2'"):
                    await handle.next()
        return flying

    assert run(scenario())[:2] == [0, 16]


def drafted_counts(records: Sequence[RoundRecord]) -> set[int]:
    """How many drafts each decode row of the records verified."""
    return {row.draft_count for rows in decode_rows(records) for row in rows}


def greedy_paths(served: Served, lengths: tuple[int, ...]) -> Counter[str]:
    """How many decode rows of a run took each path of the accept rule: `kept-<a>-of-<K>` for a row that kept its
    first a of K drafts, and `bonus-unlike-last` for a row that kept all its drafts and whose bonus differs from the
    last of them. A row's committed tokens hold the positions after its start, so the bonus at `start + K + 1` is the
    session's token `start + K + 1 - m` after an m-token prompt."""
    paths: Counter[str] = Counter()
    asked = requests(GREEDY_TOKENS, TINY_VOCAB_8.vocab_size, lengths)
    for rows, request, delivered in zip(decode_rows(served.records), asked, served.outcomes, strict=True):
        for row in rows:
            paths[f"kept-{row.accepted_count}-of-{row.draft_count}"] += 1
            if row.accepted_count == row.draft_count == row.committed_count - 1:
                bonus = row.start_position + row.draft_count + 1 - len(request.prompt)
                if delivered.tokens[bonus] != delivered.tokens[bonus - 1]:
                    paths["bonus-unlike-last"] += 1
    return paths


@dataclass(frozen=True)
class Greedy:
    """One IDENTITY-3 case: K, the prompts' lengths, and the fewest decode rows of each accept-rule path that the
    drafted run must show."""

    draft_length: int
    lengths: tuple[int, ...]
    fewest: Counter[str]


# why: an unrelated seeded drafter matches its target's argmax only by chance. At the tiny V4's 512 tokens, weight
# seed 0, the four prompts and 32 tokens a session, it kept none of 372 drafts at temperature 0 and K = 3. Over a few
# tokens chance agreement is common, so the case runs on the tiny V4 at eight tokens, at a weight seed found by a
# search over the four prompts: seeds 0 to 47 at 32 tokens a session, at K = 3 and K = 1, for the most rows keeping 1,
# 2 and 3 of 3 drafts and keeping a draft whose bonus differs from it, the row where a bonus taken from the wrong row
# commits another token. Seed 10 led. Its streams turn on near ties that the CPU's bf16 products break: on a Zen 5,
# capping oneDNN's instruction set at AVX2, AVX-512 or AVX-512 BF16 moves its rows at K = 3 that keep 2 of 3 drafts
# from 3 to 1, 0 and 0, and GitHub's runner kept none either. Longer sessions settle into cycles that keep nothing, so
# K = 3 repeats the four lengths four times; under the Zen 5's own set and those caps plus AVX-512 VNNI, its 16 prompts
# keep 0 to 3 drafts at least 255, 83, 2 and 13 times. At K = 1 the four prompts keep none at least 52 times and their
# draft at least 35, 5 of them with a bonus unlike it, under the Zen 5's set and the three caps. Each case asks for
# about half the fewest it measured, and at least one of each path
GREEDY_TOKENS = 32
GREEDY = [
    pytest.param(
        Greedy(
            3,
            PROMPT_LENGTHS * 4,
            Counter({"kept-0-of-3": 127, "kept-1-of-3": 41, "kept-2-of-3": 1, "kept-3-of-3": 6}),
        ),
        id="k3",
    ),
    pytest.param(
        Greedy(1, PROMPT_LENGTHS, Counter({"kept-0-of-1": 26, "kept-1-of-1": 17, "bonus-unlike-last": 2})), id="k1"
    ),
]


@pytest.mark.slow
@pytest.mark.assertion("IDENTITY-3")
@pytest.mark.parametrize("case", GREEDY)
def test_on_a_greedy_test_ring_speculative_decoding_commits_plain_decodings_tokens(tmp_path, case):
    """On a greedy test ring of the tiny V4 at eight tokens, the case's sessions (16 at K = 3, 4 at K = 1) drafted at
    K by three stage processes over TCP, each started with --test-ring, deliver the tokens that plain decoding (K = 0)
    delivers on the one-process ring, one for one; every decode row of the drafted run verifies K drafts, its rows keep
    each number of drafts, and keep a draft followed by a bonus unlike it, at least as often as the case asks, and a
    next round rewinds across a position where a compressed entry completes. A verifier that keeps a draft off the
    target's argmax, a residual off it, a bonus from another row than the last, a verify row whose argmax is not the
    decode row's, or a stage running stale state after a rewind of 1, 2 or 3 positions fails."""
    vocab = TINY_VOCAB_8.vocab_size
    plain_ring = one_process_ring(
        profile(draft_length=0, test_ring_greedy=True), tmp_path / "plain", model=DEEPSEEK_V4_TINY_VOCAB_8
    )
    plain = run(serve(plain_ring, GREEDY_TOKENS, vocab, case.lengths))
    drafted_ring = three_stage_ring(
        "tcp",
        profile(draft_length=case.draft_length, test_ring_greedy=True),
        tmp_path / "drafted",
        model=DEEPSEEK_V4_TINY_VOCAB_8,
    )
    drafted = run(serve(drafted_ring, GREEDY_TOKENS, vocab, case.lengths))
    assert drafted.outcomes == plain.outcomes
    assert drafted_counts(drafted.records) == {case.draft_length}
    assert greedy_paths(drafted, case.lengths) >= case.fewest
    assert "rewound-across-a-boundary" in witnesses(drafted.records)


def inbound_peers(served: Served) -> list[list[object]]:
    """The peer of every inbound link each stage opened, in ring order."""
    opened = EventName.TRANSPORT_LINK_OPENED.value
    return [
        [event["peer"] for event in events if event["event_name"] == opened and event["direction"] == "inbound"]
        for events in served.stage_events
    ]


@pytest.mark.slow
@pytest.mark.assertion("RING-2")
def test_over_quic_three_stage_processes_commit_the_one_process_rings_tokens_and_each_link_names_its_predecessor(
    tmp_path,
):
    """Over Iroh QUIC the ring delivers the reference's tokens round by round as over TCP, and each stage's inbound
    link names its predecessor's endpoint id from the manifest. The production transport behaving differently from
    TCP in a ring, or a stage serving a link from an endpoint other than its predecessor, fails."""
    reference, ring = both(tmp_path, "quic", profile(), NEW_TOKENS)
    stages = ring.manifest.stages
    predecessors = [stages[index - 1].address for index in range(len(stages))]
    endpoint_ids = [address.endpoint_id for address in predecessors if isinstance(address, IrohAddress)]
    assert ring.outcomes == reference.outcomes
    assert rounds(ring.records) == rounds(reference.records)
    assert witnesses(ring.records) >= EVERY_PATH
    assert len(endpoint_ids) == len(stages)
    assert inbound_peers(ring) == [[endpoint_id] for endpoint_id in endpoint_ids]
