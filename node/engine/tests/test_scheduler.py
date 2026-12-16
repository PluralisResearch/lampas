"""The scheduler's prompt chunks in flight together (PIPE-2): what it issues beside chunks already in flight; and the
positions of each row it issues whose drafter taps a draft reads (TAPS-1)."""

import pytest

from pluralis.contracts.plan import Operation, PlanRow, SessionRef
from pluralis.contracts.profile import DraftingRule
from pluralis.engine.coordinator.scheduler import Scheduler, tap_count
from pluralis.engine.coordinator.session import Session, SessionTable
from pluralis.engine.executor import SessionPolicy
from pluralis.engine.sampling.rows import SamplingParams
from pluralis.testing.manifests import profile


def policy(prompt_length: int, draft_length: int = 3) -> SessionPolicy:
    """The policy of a session of `prompt_length` prompt tokens at K = `draft_length`."""
    return SessionPolicy(
        seed=7,
        namespace=1,
        params=SamplingParams(temperature=1.0, top_p=1.0),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=draft_length,
        prompt_length=prompt_length,
        max_new_tokens=8,
        stop_token_ids=(),
    )


def session(name: str, prompt_length: int, draft_length: int = 3) -> Session:
    """A session of `prompt_length` prompt tokens at K = `draft_length`."""
    ref = SessionRef(session_id=name, session_epoch=1)
    return Session(ref=ref, policy=policy(prompt_length, draft_length), prompt=(5,) * prompt_length)


def rows_issued(scheduler: Scheduler, table: SessionTable, *, room: bool) -> list[PlanRow]:
    """The rows issued by scheduling until the scheduler gives nothing, as the role does."""
    rows: list[PlanRow] = []
    while plans := scheduler.next_plans(table, room=room):
        rows += [row for plan in plans for row in plan.rows]
    return rows


def issued(scheduler: Scheduler, table: SessionTable, *, room: bool) -> list[int]:
    """The start of each row issued by scheduling until the scheduler gives nothing."""
    return [row.start_position for row in rows_issued(scheduler, table, room=room)]


@pytest.mark.unit
@pytest.mark.assertion("PIPE-2")
@pytest.mark.parametrize(
    ("prompt_length", "depth", "room", "starts"),
    [
        (40, 4, True, [0, 16, 32]),
        (100, 4, True, [0, 16, 32, 48]),
        (40, 4, False, [0]),
        (40, 1, True, [0]),
    ],
    ids=["every-chunk-of-the-prompt", "up-to-the-depth", "no-room-in-the-outbox", "depth-one-is-serial"],
)
def test_a_prompts_chunks_fly_together_up_to_the_depth_while_the_outbox_has_room(prompt_length, depth, room, starts):
    """With 16-position chunks, the scheduler issues a prompt's chunks one after another without waiting for their
    results, in position order, until the prompt is issued, the depth is reached or the outbox has no room; the first
    chunk goes whatever the room, since nothing is in flight. A scheduler that waited for each result, issued past
    the depth, or issued into a full outbox and blocked, gives other starts."""
    table = SessionTable()
    table.add(session("s-1", prompt_length))
    scheduler = Scheduler(profile(prefill_chunk_positions=16), ring_epoch=1, depth=depth, tap_window=None)
    assert issued(scheduler, table, room=room) == starts


@pytest.mark.unit
@pytest.mark.assertion("PIPE-2")
def test_nothing_starts_while_an_ended_sessions_chunks_fly_and_its_release_goes_after_them():
    """A session ended while its two chunks fly blocks a queued session and its own release until both are back; then
    one plan releases it and starts the queued session's prompt. A scheduler that started the next session at the
    cancel would let a release overtake a chunk of the ended session, which a stage would fence."""
    table = SessionTable()
    table.add(session("s-1", 24))
    scheduler = Scheduler(profile(prefill_chunk_positions=16), ring_epoch=1, depth=4, tap_window=None)
    flying = issued(scheduler, table, room=True)
    first = table.session("s-1")
    table.end(first)
    table.add(session("s-2", 8))
    while_flying = issued(scheduler, table, room=True)
    for plan_id in list(table.in_flight):
        table.retire(plan_id)
    (after,) = scheduler.next_plans(table, room=True)
    assert (flying, while_flying) == ([0, 16], [])
    assert ([ref.session_id for ref in after.released_sessions], [row.session_id for row in after.rows]) == (
        ["s-1"],
        ["s-2"],
    )


@pytest.mark.unit
@pytest.mark.assertion("PIPE-2")
def test_a_result_applied_while_the_outbox_is_full_holds_the_next_chunk_until_there_is_room():
    """A 100-position prompt at depth 4 has its chunks from 0 to 48 in flight; the first one's result frees a place
    under the depth, yet with the outbox full the scheduler issues nothing, and once the outbox has room it issues the
    chunk from 64. A scheduler that read the depth alone would submit into a full outbox and block the loop that
    applies results; one that issued nothing more would stall the prompt."""
    table = SessionTable()
    table.add(session("s-1", 100))
    scheduler = Scheduler(profile(prefill_chunk_positions=16), ring_epoch=1, depth=4, tap_window=None)
    flying = issued(scheduler, table, room=True)
    table.retire(min(table.in_flight))
    full = issued(scheduler, table, room=False)
    room = issued(scheduler, table, room=True)
    assert (flying, full, room) == ([0, 16, 32, 48], [], [64])


@pytest.mark.unit
@pytest.mark.assertion("TAPS-1")
@pytest.mark.parametrize(
    ("operation", "start", "count", "window", "expected"),
    [
        (Operation.PREFILL, 0, 16, 16, 0),
        (Operation.PREFILL, 8, 16, 16, 0),
        (Operation.PREFILL, 16, 16, 16, 8),
        (Operation.PREFILL, 24, 16, 16, 16),
        (Operation.PREFILL, 0, 40, 64, 40),
        (Operation.PREFILL, 0, 16, None, 16),
        (Operation.DECODE, 40, 4, 16, 4),
    ],
    ids=[
        "before-the-window",
        "ends-where-the-window-starts",
        "straddles-the-window",
        "starts-where-the-window-starts",
        "prompt-inside-the-window",
        "drafter-reads-every-position",
        "decode-row",
    ],
)
def test_a_row_marks_the_positions_from_the_prompts_length_less_the_window(operation, start, count, window, expected):
    """A 40-token prompt at K = 3 under a 16-position window marks the positions from 24 on, a whole prompt shorter
    than its window, every position where the drafter reads them all, and every position of a decode row. A rule that
    counted from the chunk's start, put the window a position early or late, took a missing window for 0 or cut a
    decode row, which would only lower the acceptance, gives another count."""
    assert tap_count(policy(40), operation, start, count, window) == expected


@pytest.mark.unit
@pytest.mark.assertion("TAPS-1")
@pytest.mark.parametrize(
    ("draft_length", "counts"),
    [(3, [0, 8, 8, 4]), (0, [0, 0, 0, 0])],
    ids=["k-3", "k-0-drafts-nothing"],
)
def test_the_scheduler_marks_each_rows_positions_a_draft_reads(draft_length, counts):
    """A 40-token session in 16-position chunks under a 16-position window gets counts of 0, 8 and 8 on its chunks and
    4 on its decode row of a first token and 3 drafts at K = 3, and 0 on every row at K = 0, where the tail drafts
    nothing. A scheduler that marked every position, or marked a session that drafts nothing, sends taps no draft
    reads; one that read another window or the chunk's own length marks other positions."""
    table = SessionTable()
    table.add(session("s-1", 40, draft_length))
    scheduler = Scheduler(profile(prefill_chunk_positions=16), ring_epoch=1, depth=4, tap_window=16)
    prompt = rows_issued(scheduler, table, room=True)
    for plan_id in list(table.in_flight):
        table.retire(plan_id)
    first = table.session("s-1")
    first.committed.append(9)
    first.next_drafts = (6,) * draft_length
    decode = rows_issued(scheduler, table, room=True)
    assert [row.tap_count for row in (*prompt, *decode)] == counts
