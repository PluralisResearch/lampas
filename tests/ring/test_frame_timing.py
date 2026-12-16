"""A test ring's stage started with --profile emits six durations for every frame it handles (TIMING-1), a stage
without it reads no clock beyond its header stamps (TIMING-2), and a stage not started as a test ring's refuses it
(TIMING-3).

TIMING-1 serves one request on the ring lane's three stages of the tiny V4 over TCP, every stage profiled, with two
sleeps planted in the tail's transport, which runs in this process: each send buffer it lends waits SLOW_ENCODE_S
before it gives a view, so that wait lands where a frame is written into it, in the encode of each plan the coordinator
issues, and each send call waits SLOW_SEND_S, which hands the buffer to the transport and so lands in the hop. The
three stages run on one machine, whose monotonic clock every process reads, so each event can be held against the round
record's stamps and the other stages' events. TIMING-2 builds the body stage in this process on a clock that counts its
readings, between two endpoints of the test, as `test_frame_payloads.py` drives the body as a process. TIMING-3 runs
the body as a process, as PAYLOADS-2 does. The transport's wrappers are the test's port fakes; nothing else of ours is
faked."""

import asyncio
import itertools
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from typing import Any, Final, cast

import pytest
import torch

from pluralis.contracts.limits import CLOCK32_MAX
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.coordinator.endpoint import Request
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.telemetry.catalog import EventName
from pluralis.testing import bench
from pluralis.testing.frames import build_frame, send_frame
from pluralis.testing.manifests import RingStage, manifest, profile, write_manifest
from pluralis.testing.ring import outcome, stage_node, three_stage_ring
from pluralis.testing.stage_process import LOCALHOST, StageProcess, record_lines
from pluralis.transport import Outbound, SendBuffer, SendTicket, Transport

# units: seconds the two planted sleeps hold each send buffer's view and each send call of the tail: the first over any
# tiny stage's compute, receive or queue, which took up to 0.34 s a prompt chunk on a GitHub Actions runner, the second
# over a hop and the coordinator's own handling on loopback, and both far under the ring lane's bounds
SLOW_ENCODE_S: Final = 1.0
SLOW_SEND_S: Final = 0.5
ENCODE_US: Final = int(SLOW_ENCODE_S * 1_000_000)
SEND_US: Final = int(SLOW_SEND_S * 1_000_000)
# units: microseconds between two clock readings a thread takes one after the other, the departure stamp right after
# the `computed` mark, with room for a loaded runner to switch threads between them
SLACK_US: Final = 2_000
PARTS: Final = ("receive_us", "queue_us", "compute_us", "encode_us", "credit_wait_us", "egress_us")
TIMING: Final = EventName.STAGE_FRAME_TIMING.value
ENDED: Final = EventName.STAGE_FRAME_TIMINGS_ENDED.value
PATIENCE_S: Final = 10.0
QUIET_S: Final = 2.0
PROMPT: Final = (17, 3, 401, 88, 250, 9, 133, 61, 7, 302, 45, 211, 5, 76, 19, 400, 23, 8)
DRAFTS: Final = (12, 499, 300, 2)
# why: one prompt chunk, so no frame of TIMING-1's request waits at a stage behind another of its frames, which a
# prompt's chunks in flight together would, and each planted sleep lands in its own part alone
ONE_CHUNK: Final = PROMPT[: profile().prefill_chunk_positions]
HEAD_STAMP: Final = StageStamp(arrival_us=7, started_us=8, departure_us=9)
# why: by hand from the relay path with no timing record: the arrival stamp, the worker's start, the departure stamp
# and the send's deadline, one reading each
READS_A_FRAME: Final = 4


class SlowBuffer:
    """A send buffer whose every view waits SLOW_ENCODE_S first."""

    def __init__(self, buffer: SendBuffer) -> None:
        self.buffer = buffer

    def __buffer__(self, flags: int, /) -> memoryview:
        time.sleep(SLOW_ENCODE_S)
        return memoryview(self.buffer)

    def __release_buffer__(self, view: memoryview, /) -> None:
        view.release()


class SlowOutbound:
    """An outbound link that lends slow send buffers and waits SLOW_SEND_S in each send before the link's own."""

    def __init__(self, outbound: Outbound) -> None:
        self._outbound = outbound

    def acquire_buffer(self, *args: Any, **kwargs: Any) -> SlowBuffer:  # why: the bridge's own arguments, passed on
        return SlowBuffer(self._outbound.acquire_buffer(*args, **kwargs))

    def send(self, buffer: SlowBuffer) -> SendTicket:
        time.sleep(SLOW_SEND_S)
        return self._outbound.send(buffer.buffer)

    def __getattr__(self, name: str) -> object:
        return getattr(self._outbound, name)


class SlowSends:
    """A transport whose outbound links are slow, the test's port fake; everything else is its own."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    def open(self, address: str, timeout_s: float) -> SlowOutbound:
        return SlowOutbound(self._transport.open(address, timeout_s))

    def __getattr__(self, name: str) -> object:
        return getattr(self._transport, name)


def timings(events: list[dict[str, object]]) -> dict[int, dict[str, int]]:
    """A stage's timing events by plan id, after checking it emitted one for each plan and ended losing none."""
    found = [event for event in events if event["event_name"] == TIMING]
    assert max(Counter(event["plan_id"] for event in found).values()) == 1
    assert [event["lost_count"] for event in events if event["event_name"] == ENDED] == [0]
    return {
        cast("int", event["plan_id"]): {key: cast("int", value) for key, value in event.items() if key.endswith("_us")}
        for event in found
    }


def since(earlier: int, later: int) -> int:
    """Microseconds from one stamp value to a later one, modulo 2^32."""
    return (later - earlier) & CLOCK32_MAX


@pytest.mark.assertion("TIMING-1")
def test_a_profiled_rings_stages_time_every_frame_and_each_planted_sleep_lands_in_its_part(tmp_path):
    """Every stage of a profiled ring emits exactly one timing event for each plan the coordinator issued, release
    plans included, and ends its timings with none lost. Against the round records on the machine's one clock: a
    relaying stage's event starts at its stamp's arrival and its receive, queue and compute sum to its stamp's
    departure less arrival within SLACK_US; the tail's receive and compute fit inside its frame's arrival to the end
    of its layers, with its queue taking up the rest; the events follow the ring's order inside the round, the
    tail's plan from its issue, then the head, the body and the tail's frame, whose layers end before its step and the
    round's completion; and some plan, the session's release, has events and no round record. The sleep planted in
    the tail's send buffers lands in each tail event's encode and no other part; the one planted in its send calls,
    which hand the buffer to the transport, lands in no part, so the round less every stage's parts holds it, as a
    hop's time. A mark taken in the wrong place, a part that misses an interval or overlaps the next stage, or a frame
    recorded twice or not at all fails."""
    tail = cast("Transport", SlowSends(Transport("tcp", LOCALHOST)))
    ring = three_stage_ring("tcp", profile(), tmp_path, profile=True, tail_transport=tail)

    async def serve() -> None:
        async with ring:
            await outcome(ring.endpoint.submit(Request(prompt=ONE_CHUNK, max_new_tokens=6, seed=3)))
            # why: the session's release plan comes back before the ring stops, so no stage stops with a frame open
            await bench.drained(ring)

    asyncio.run(serve())
    head_events, body_events, tail_events = (timings(events) for events in ring.stage_events())
    assert head_events.keys() == body_events.keys() == tail_events.keys()
    records = ring.round_records()
    assert len(records) >= 3
    assert set(tail_events) - {record.plan_id for record in records}
    for record in records:
        head_stamp, body_stamp, tail_stamp = record.stage_stamps
        stages = [(head_events[record.plan_id], head_stamp), (body_events[record.plan_id], body_stamp)]
        for event, stamp in stages:
            assert event["first_us"] == stamp.arrival_us
            ingress = event["receive_us"] + event["queue_us"] + event["compute_us"]
            assert abs(ingress - since(stamp.arrival_us, stamp.departure_us)) <= SLACK_US
        last = tail_events[record.plan_id]
        layers = since(tail_stamp.arrival_us, last["last_us"])
        assert last["receive_us"] + last["compute_us"] <= layers
        assert layers <= last["receive_us"] + last["queue_us"] + last["compute_us"] + SLACK_US
        parts = sum(
            events[record.plan_id][part] for events in (head_events, body_events, tail_events) for part in PARTS
        )
        assert since(record.issued_us, record.completed_us) - parts >= SEND_US
        marks = [record.issued_us, last["first_us"]]
        for event, _ in stages:
            marks += [event["first_us"], event["first_us"] + sum(event[part] for part in PARTS[:5])]
        marks += [tail_stamp.arrival_us, last["last_us"], tail_stamp.departure_us, record.completed_us]
        assert all(since(marks[0], earlier) <= since(marks[0], later) for earlier, later in itertools.pairwise(marks))
        assert since(record.issued_us, record.completed_us) < CLOCK32_MAX // 2
    for plan_id, event in tail_events.items():
        assert event["encode_us"] >= ENCODE_US, plan_id
    planted = {(tail_id, "encode_us") for tail_id in tail_events}
    others = [
        event[part]
        for stage, events in (("head", head_events), ("body", body_events), ("tail", tail_events))
        for plan_id, event in events.items()
        for part in PARTS
        if stage != "tail" or (plan_id, part) not in planted
    ]
    assert max(others) < ENCODE_US


class CountingClock:
    """The system's clocks, counting each monotonic reading."""

    def __init__(self) -> None:
        self.reads = 0

    def wall(self) -> datetime:
        return datetime.now(UTC)

    def monotonic_ns(self) -> int:
        self.reads += 1
        return time.monotonic_ns()


def frame(operation: Operation, start: int, tokens: tuple[int, ...], plan_id: int) -> Plan:
    row = PlanRow(
        session_id="s-1",
        session_epoch=1,
        start_position=start,
        position_count=len(tokens),
        tap_count=len(tokens),
        token_ids=tokens,
    )
    return Plan(ring_epoch=1, fencing_token=2, plan_id=plan_id, operation=operation, rows=(row,), released_sessions=())


@pytest.mark.assertion("TIMING-2")
def test_a_stage_without_the_profiling_flag_reads_no_clock_beyond_its_stamps(tmp_path):
    """A body stage built without --profile reads its monotonic clock four times for each frame it relays, for its
    arrival, its start, its departure and the send's deadline, on a prompt chunk and two decodes after the first
    chunk, whose count also holds the readings of the stage's wait for its predecessor's link, and emits no timing
    event. A mark taken with the record off would add a reading to every frame of every production stage."""
    head, tail, body = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    ring = manifest(
        [
            RingStage(node_id="head", address=head.address, layer_start=0, layer_end=3),
            RingStage(node_id="body", address=body.address, layer_start=3, layer_end=5),
            RingStage(node_id="tail", address=tail.address, layer_start=5, layer_end=8),
        ]
    )
    write_manifest(ring, tmp_path / "manifest.json")
    clock = CountingClock()
    node = stage_node(ring, "body", body, tmp_path / "body", clock=clock)
    serving = threading.Thread(target=lambda: asyncio.run(node.serve(asyncio.Event())))
    serving.start()
    to_stage = head.open(body.address, PATIENCE_S)
    from_stage = tail.accept(PATIENCE_S)
    reads = []
    for plan in (
        frame(Operation.PREFILL, 0, PROMPT[:9], 1),
        frame(Operation.PREFILL, 9, PROMPT[9:], 2),
        frame(Operation.DECODE, len(PROMPT), DRAFTS, 3),
        frame(Operation.DECODE, len(PROMPT) + 1, DRAFTS, 4),
    ):
        hidden = torch.randn(plan.rows[0].position_count, TINY.hc_mult, TINY.dim).to(torch.bfloat16)
        before = clock.reads
        send_frame(to_stage, build_frame(plan, hidden, (HEAD_STAMP,)), plan.operation)
        from_stage.receive(PATIENCE_S)
        reads.append(clock.reads - before)
    to_stage.close(PATIENCE_S)
    from_stage.close(PATIENCE_S)
    serving.join(PATIENCE_S)
    assert reads[1:] == [READS_A_FRAME] * 3
    assert not [event for event in record_lines(tmp_path / "body" / "events.jsonl") if event["event_name"] == TIMING]


@pytest.mark.assertion("TIMING-3")
def test_a_stage_not_started_as_a_test_rings_refuses_the_profiling_flag(tmp_path):
    """A stage started with --profile and without --test-ring writes exactly one event, engine.process.failed with
    reason profile_not_allowed, and exits with status 1 before it opens any link or emits a timing event. A production
    stage that profiled would read the clock nine more times a frame."""
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    with StageProcess.start("body", "tcp", tmp_path / "body", test_ring=False, profile=True) as stage:
        ring = manifest(
            [
                RingStage(node_id="head", address=head.address, layer_start=0, layer_end=3),
                RingStage(node_id="body", address=stage.address, layer_start=3, layer_end=5),
                RingStage(node_id="tail", address=tail.address, layer_start=5, layer_end=8),
            ]
        )
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        status = stage.wait()
        with pytest.raises(TimeoutError, match="no answer within the deadline"):
            tail.accept(QUIET_S)
    events = stage.events()
    assert status == 1
    assert [event["reason"] for event in events if event["event_name"] == EventName.ENGINE_PROCESS_FAILED.value] == [
        "profile_not_allowed"
    ]
    assert len(events) == 1
