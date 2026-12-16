"""The serving footer's numbers (UP-8): the benchmark's tok/s per sequence, each request's committed tokens after its
first delivery over the seconds from its first delivery to its last, its median over the requests with two deliveries,
read from the round records the minute pulls bring home, a delivery being a round's committed tokens for one session at
the coordinator's completion stamp, unwrapped from Clock32 per session; and E[C] and the share of drafts accepted over
the decode rounds. Real round records, encoded as the coordinator writes them. And the lines that say when the ring
stalled and when it caught up (STALL-2), from event lines in the envelope the sink writes."""

import json

import pytest

from pluralis.cli.part_pull import SO_FAR
from pluralis.cli.part_watch import part_stalls
from pluralis.cli.serve_loop import RESUMED, SERVE, STALLED, Deliveries
from pluralis.contracts.plan import Operation
from pluralis.contracts.round_record import RoundRecord, RoundRow, encode_round_record
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.coordinator.records import ROUND_RECORDS_FILE
from pluralis.telemetry.sink import EVENTS_FILE

WRAP = 2**32
SECOND = 1_000_000
STAMP = StageStamp(arrival_us=0, started_us=0, departure_us=0)


def round_line(operation: Operation, rows: dict[str, tuple[int, int, int]], completed_us: int) -> bytes:
    """One round record's line, completed at `completed_us`: `rows` by session as (drafted, accepted, committed)
    each."""
    record = RoundRecord(
        version=1,
        ring_epoch=1,
        fencing_token=1,
        plan_id=1,
        operation=operation,
        rows=tuple(
            RoundRow(
                session_id=session,
                session_epoch=1,
                start_position=0,
                position_count=drafted + 1,
                draft_count=drafted,
                accepted_count=accepted,
                committed_count=committed,
            )
            for session, (drafted, accepted, committed) in rows.items()
        ),
        stage_stamps=(STAMP,),
        issued_us=0,
        completed_us=completed_us,
        verify_us=0,
        draft_us=0,
    )
    return encode_round_record(record)


def served_folder(tmp_path):
    """The serving part's records-so-far folder in the ring folder `tmp_path`, made."""
    folder = tmp_path / "parts" / SERVE / SO_FAR / "main"
    folder.mkdir(parents=True)
    return folder


@pytest.mark.unit
@pytest.mark.assertion("UP-8")
def test_the_footer_rate_is_each_requests_delivery_interval_rate_and_their_median(tmp_path):
    """Request a's prompt delivers its first token at 0 s, then rounds deliver 4 at 1 s and 4 at 11 s after a stall, so
    its rate is (9 - 1) / 11 s; request c delivers 2 half a second before the Clock32 wrap and 3 a second later, past
    it, so 3 tok/s; request b's answer is its prompt's one token and has no rate. The median of a and c is
    (8 / 11 + 3) / 2, over 2 requests; E[C] is the 13 tokens the four decode rows committed over 4, and 9 of 12 drafts
    were kept. A rate of the rounds' own time would leave out a's 10 s stall, one that took the first delivery's
    tokens would count a's prompt token, a span clamped at the wrap would lose c's second, and a median that took b
    would invent a rate."""
    lines = [
        round_line(Operation.PREFILL, {"a": (0, 0, 1)}, 0),
        round_line(Operation.PREFILL, {"b": (0, 0, 1)}, SECOND),
        round_line(Operation.DECODE, {"a": (3, 3, 4)}, SECOND),
        round_line(Operation.DECODE, {"a": (3, 3, 4)}, 11 * SECOND),
        round_line(Operation.DECODE, {"c": (3, 1, 2)}, WRAP - SECOND // 2),
        round_line(Operation.DECODE, {"c": (3, 2, 3)}, SECOND // 2),
    ]
    (served_folder(tmp_path) / ROUND_RECORDS_FILE).write_bytes(b"\n".join(lines) + b"\n")
    deliveries = Deliveries()

    deliveries.take(tmp_path)

    assert deliveries.rate() == (pytest.approx((8 / 11 + 3) / 2), 2)
    assert (deliveries.committed, deliveries.rows, deliveries.accepted, deliveries.drafted) == (13, 4, 9, 12)


@pytest.mark.unit
@pytest.mark.assertion("UP-8")
def test_a_round_record_cut_short_by_the_pull_counts_once_it_comes_home_whole(tmp_path):
    """A pull brings a's first round whole and its second cut short, as a file still being written comes, so a's one
    delivery has no rate. The next pull brings the second line whole and a third, and a's rate is (3 + 3) / 2 s over
    3 rounds, each line read once. A reader that took the cut line would lose that round, and one that read the file
    again from its start would count a's first round twice."""
    path = served_folder(tmp_path) / ROUND_RECORDS_FILE
    first = round_line(Operation.DECODE, {"a": (3, 3, 4)}, SECOND)
    second = round_line(Operation.DECODE, {"a": (3, 2, 3)}, 2 * SECOND)
    third = round_line(Operation.DECODE, {"a": (3, 2, 3)}, 3 * SECOND)
    path.write_bytes(first + b"\n" + second[:20])
    deliveries = Deliveries()

    deliveries.take(tmp_path)
    cut = deliveries.rate()
    path.write_bytes(first + b"\n" + second + b"\n" + third + b"\n")
    deliveries.take(tmp_path)

    assert (cut, deliveries.rate(), deliveries.rows) == ((None, 0), (pytest.approx(3.0), 1), 3)


def event_line(name: str, at: str, **fields: int) -> bytes:
    """One event line of the tail's record, as the sink writes it, at `at` on 1 Jan 2030 (UTC)."""
    envelope = {"schema_version": 2, "ts": f"2030-01-01T{at}.000000+00:00", "event_name": name, "level": "INFO"}
    return json.dumps({**envelope, "subsystem": "engine", "phase": "serve", "epoch": "1", **fields}).encode() + b"\n"


@pytest.mark.unit
@pytest.mark.assertion("STALL-2")
def test_a_rings_stall_is_said_while_it_waits_and_once_it_catches_up(tmp_path):
    """A part's tail records a stall at 14:05:42, its oldest plan then 30 s old and the bound 300 s: the next look says
    the ring has returned nothing since 14:05 and waits until 14:10. A later look brings its resume after 130 s, said
    as a 2 min 10 s stall, and a third brings a second stall that began and ended between two looks, said by its
    resume alone. A reader that said nothing would leave the user five silent minutes, one that read the file again
    would say the first stall twice, and one that said a stall already over would ask the user to wait for a ring that
    serves."""
    path = served_folder(tmp_path) / EVENTS_FILE
    stalls = part_stalls()

    path.write_bytes(event_line(STALLED, "14:05:42", waited_ms=30_000, deadline_ms=300_000, in_flight_count=2))
    first = stalls.take(tmp_path)
    with path.open("ab") as record:
        record.write(event_line(RESUMED, "14:07:22", stalled_ms=130_000))
    second = stalls.take(tmp_path)
    with path.open("ab") as record:
        record.write(event_line(STALLED, "14:30:30", waited_ms=30_000, deadline_ms=300_000, in_flight_count=1))
        record.write(event_line(RESUMED, "14:30:45", stalled_ms=45_000))
    third = stalls.take(tmp_path)

    assert [word for word, _ in first] == ["waiting"]
    assert ("14:05 UTC" in first[0][1], "until Tue 1 Jan, 14:10 UTC" in first[0][1]) == (True, True)
    assert [word for word, _ in second] == ["resumed"]
    assert "after a 2 min 10 s stall" in second[0][1]
    assert [word for word, _ in third] == ["resumed"]
    assert "after a 45 s stall" in third[0][1]
