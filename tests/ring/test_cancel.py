"""A session cancelled while its prompt chunks are in flight, in the three-stage ring (CANCEL-2, FENCE-2).

The ring lane's partition runs as in `test_ring_identity.py`. The head and the body run as stage processes, and the
tail runs with the coordinator in the test process. The cancelled session's prompt takes two 16-position chunks, and
the client cancels it while the second, the chunk that ends the prompt and would commit the first token, flies, the
first beside it unless its result is already back. A release travels at decode priority and so overtakes a prefill
frame at any stage where both wait, and that stage would then fence the frame as a row of a session it no longer holds;
the release must therefore wait until every plan of the session is back. The next session, submitted at once behind the
cancel, must still deliver what the one-process ring delivers for it alone. The test reads what a client and an
operator would read. That is the streams, the coordinator's plans in flight, every stage's event record and the round
records. Nothing of ours is faked."""

import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass
from typing import Final

import numpy as np
import pytest

from pluralis.contracts.plan import Operation, Plan
from pluralis.contracts.round_record import RoundRecord
from pluralis.engine.coordinator.endpoint import FinishReason, Request
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.telemetry.catalog import EventName
from pluralis.testing.manifests import profile
from pluralis.testing.ring import Outcome, Ring, one_process_ring, outcome, three_stage_ring

CHUNK: Final = profile().prefill_chunk_positions
GENERATOR = np.random.default_rng(41)
# why: two chunks, [0, 16) and [16, 24), so the cancel can land while the chunk that ends the prompt flies; a frame
# that does not start at 0 is fenced at any stage the release reached first
CANCELLED = Request(
    prompt=tuple(int(token) for token in GENERATOR.integers(0, TINY.vocab_size, size=CHUNK + CHUNK // 2)),
    max_new_tokens=8,
    seed=41,
)
FOLLOWING = Request(
    prompt=tuple(int(token) for token in GENERATOR.integers(0, TINY.vocab_size, size=12)), max_new_tokens=12, seed=42
)
PATIENCE_S: Final = 30.0
# units: seconds between two looks at the coordinator's plans in flight; the chunk's round trip takes tens of
# milliseconds of layer time at the least, so no look misses it
POLL_S: Final = 0.005


def run[T](scenario: Coroutine[object, object, T]) -> T:
    """Run one ring's scenario on its own event loop, as each ring has its own client."""
    return asyncio.run(scenario)


def runs_from(ring: Ring, start: int) -> bool:
    """Whether a plan in flight runs a row from position `start`."""
    return any(row.start_position == start for plan in ring.coordinator.in_flight for row in plan.rows)


async def flying_from(ring: Ring, start: int) -> tuple[Plan, ...]:
    """The plans in flight once one of them runs a row from position `start`; `TimeoutError` past PATIENCE_S."""
    async with asyncio.timeout(PATIENCE_S):
        while not runs_from(ring, start):  # noqa: ASYNC110  # why: plans in flight are state, and no event marks one
            await asyncio.sleep(POLL_S)
    return ring.coordinator.in_flight


@dataclass(frozen=True)
class Cancelled:
    """The evidence of one cancel is the plans in flight just before and just after it, the two sessions' streams, the
    ring's records and every stage's events, and the following request served alone by the one-process ring."""

    at_the_cancel: tuple[Plan, ...]
    after_the_cancel: tuple[Plan, ...]
    cancelled: Outcome
    following: Outcome
    records: list[RoundRecord]
    stage_events: list[list[dict[str, object]]]
    tail_events: list[dict[str, object]]
    alone: Outcome
    alone_records: list[RoundRecord]


@pytest.fixture(scope="module")
def cancelled(tmp_path_factory) -> Cancelled:
    """Cancel the first session while its last prompt chunk flies, submit the next at once, and serve both out."""

    async def scenario(ring: Ring) -> tuple[tuple[Plan, ...], tuple[Plan, ...], Outcome, Outcome]:
        async with ring:
            handle = ring.endpoint.submit(CANCELLED)
            at_the_cancel = await flying_from(ring, CHUNK)
            ring.endpoint.cancel(handle.session.session_id)
            after_the_cancel = ring.coordinator.in_flight
            following = ring.endpoint.submit(FOLLOWING)
            return at_the_cancel, after_the_cancel, await outcome(handle), await outcome(following)

    async def alone(ring: Ring) -> Outcome:
        async with ring:
            return await outcome(ring.endpoint.submit(FOLLOWING))

    ring = three_stage_ring("tcp", profile(), tmp_path_factory.mktemp("cancelled"))
    at_the_cancel, after_the_cancel, cancelled_outcome, following = run(scenario(ring))
    reference = one_process_ring(profile(), tmp_path_factory.mktemp("alone"))
    served_alone = run(alone(reference))
    return Cancelled(
        at_the_cancel=at_the_cancel,
        after_the_cancel=after_the_cancel,
        cancelled=cancelled_outcome,
        following=following,
        records=ring.round_records(),
        stage_events=ring.stage_events(),
        tail_events=ring.events(),
        alone=served_alone,
        alone_records=reference.round_records(),
    )


def session_events(events: list[dict[str, object]], name: EventName, session_id: str) -> list[dict[str, object]]:
    """The events of one name that a session's scope carries, in record order."""
    return [event for event in events if event["event_name"] == name.value and event.get("session_id") == session_id]


def named(events: list[dict[str, object]], name: EventName) -> list[dict[str, object]]:
    """The events of one name, in record order."""
    return [event for event in events if event["event_name"] == name.value]


def rows_of(records: list[RoundRecord], session_id: str) -> list[tuple[object, ...]]:
    """A session's rows in plan order, as operation, start, positions, drafts, kept and committed counts."""
    return [
        (
            record.operation,
            row.start_position,
            row.position_count,
            row.draft_count,
            row.accepted_count,
            row.committed_count,
        )
        for record in sorted(records, key=lambda record: record.plan_id)
        for row in record.rows
        if row.session_id == session_id
    ]


@pytest.mark.slow
@pytest.mark.assertion("CANCEL-2")
def test_a_cancel_while_a_prompt_chunk_flies_releases_the_session_only_after_the_chunk(cancelled):
    """At the cancel the plans in flight are the session's prompt chunks, its last among them, and the cancel issues
    nothing while they fly; the session delivers nothing and ends cancelled; every stage frees all 24 of its positions
    once and fences nothing; and the next session delivers what it delivers alone. A release that overtakes a frame of
    the session, which that stage would fence, or a cancelled session that still delivers, fails."""
    flying = cancelled.at_the_cancel
    released = [
        [event["positions_count"] for event in session_events(events, EventName.STAGE_STATE_RELEASED, "s-1")]
        for events in cancelled.stage_events
    ]
    fenced = [named(events, EventName.STAGE_FRAME_FENCED) for events in cancelled.stage_events]
    assert {(plan.operation, row.session_id) for plan in flying for row in plan.rows} == {(Operation.PREFILL, "s-1")}
    assert CHUNK in {row.start_position for plan in flying for row in plan.rows}
    assert cancelled.after_the_cancel == cancelled.at_the_cancel
    assert cancelled.cancelled == Outcome(offsets=(), tokens=(), reason=FinishReason.CANCELLED)
    assert released == [[len(CANCELLED.prompt)]] * 3
    assert fenced == [[], [], []]
    assert cancelled.following == cancelled.alone


@pytest.mark.slow
@pytest.mark.assertion("FENCE-2")
def test_the_result_in_flight_at_a_cancel_is_dropped_and_changes_nothing(cancelled):
    """Each chunk's result in flight at the cancel comes back after it and is dropped with reason session_ended. No
    round record names their plans, the session's records hold only its chunks whose results came back before the
    cancel, and the next session's results commit the rows it commits alone. A stale result that commits tokens or
    moves a record fails."""
    flying = cancelled.at_the_cancel
    starts = {row.start_position for plan in flying for row in plan.rows}
    dropped = [
        (event["plan_id"], event["reason"])
        for event in named(cancelled.tail_events, EventName.COORDINATOR_RESULT_DROPPED)
    ]
    assert dropped == [(plan.plan_id, "session_ended") for plan in flying]
    assert {plan.plan_id for plan in flying}.isdisjoint(record.plan_id for record in cancelled.records)
    applied = [(Operation.PREFILL, start, CHUNK, 0, 0, 0) for start in (0,) if start not in starts]
    assert rows_of(cancelled.records, "s-1") == applied
    assert rows_of(cancelled.records, "s-2") == rows_of(cancelled.alone_records, "s-1")
