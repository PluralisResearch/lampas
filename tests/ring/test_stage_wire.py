"""One stage as its own process, between two endpoints of the test (STAGE-1, FENCE-1, RELEASE-1, REFUSE-1, PEER-2,
PATH-4, PATH-5, BUILD-1, TESTRING-1, DEVICE-1, TELEMETRY-1, STOP-1, LAUNCH-1).

The body stage, layers [3, 5) of the tiny DeepSeek V4, runs as `python -m pluralis.engine` from a manifest the test
writes; the test plays its predecessor (the head) and its successor (the tail) over real sockets. The rows a frame
carries in are the head's own, computed by the plugin in the test process, and the rows the stage must carry out are
the plugin's layers [3, 5) on those rows, computed beside them, so every comparison of rows is of raw bits. Frames are
built and read by the test kit (`pluralis.testing.frames`), independently of the engine's codec. Nothing of ours is
faked.
"""

import json
import os
import re
import secrets
import shutil
import string
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, RingModel
from pluralis.cli.stage_records import StageStartError
from pluralis.contracts.frame import PREFIX_BYTES, FrameHeader
from pluralis.contracts.manifest import EpochManifest, IrohAddress
from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.contracts.profile import ExecutionProfile
from pluralis.contracts.stamps import StageStamp
from pluralis.contracts.transports import manifest_address, peer_key
from pluralis.engine import config
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.composition_root import StartRefusedError, execution_backend
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, FLASH_0731_ID, TINY
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.ports import StageModelPort
from pluralis.telemetry.catalog import EVENTS, EventName
from pluralis.telemetry.sink import EVENTS_FILE, MASK, open_sink
from pluralis.testing.frames import build_frame, closed_within, read_frame, send_frame
from pluralis.testing.manifests import RingStage, manifest, profile, write_manifest
from pluralis.testing.reference import first_difference
from pluralis.testing.stage_process import LOCALHOST, Adapter, StageProcess, read_line
from pluralis.transport import Inbound, Outbound, Transport, TransportError

PATIENCE_S = 10.0
QUIET_S = 0.5
# why: an idle egress looks at its link every WAIT_POLL_S (0.1 s), then the stage closes its two links, each in
# milliseconds on localhost; 5 s leaves room for a loaded runner and stays far below a stage that never stops
STOP_WITHIN_S = 5.0
K = 3
# why: a stamp the head would have written, on the head's clock; the body appends its own after it
HEAD_STAMP = StageStamp(arrival_us=7, started_us=8, departure_us=9)
# units: microseconds; a stage's residence on the CPU ring is milliseconds, and a stamp out of order wraps past 2^31
RESIDENCE_BOUND_US = 10_000_000
CLOCK32 = 2**32
PROMPT = (17, 3, 401, 88, 250, 9, 133, 61, 7, 302, 45, 211)
# why: the review's sequence writes 40 positions, rewinds to 36, then sends a row at 33. Within K + 1 of the end, the
# short rewind left (37), 7 behind the furthest position written (40), so the rings no longer hold what 33 reads.
FORTY = (PROMPT * 4)[:40]
DRAFTS = (12, 499, 300, 2)
REDRAFTS = (499, 77, 31, 450)
VALID_TOKEN = 2
NOISE = torch.Generator().manual_seed(11)
# why: the envelope's fields in order, spelled here independently of the sink
ENVELOPE = ["schema_version", "ts", "event_name", "level", "outcome", "subsystem", "phase", "evidence_kind", "offset"]
PROCESS_IDS = {"node_run_id", "ring_id", "epoch"}
STAGE_SUBSYSTEMS = {"engine", "transport", "stage"}


@dataclass
class Wire:
    """A body stage process and the test's two links to it, `to_stage` from the head and `from_stage` to the tail."""

    stage: StageProcess
    ring: EpochManifest
    head: Transport
    to_stage: Outbound
    from_stage: Inbound


@dataclass
class Reference:
    """The head's and the body's layers in this process, with one state pair per session. `rows` gives the head's rows
    a frame carries in and the body's rows it must carry out."""

    head: StageModelPort
    body: StageModelPort
    states: dict[str, tuple[object, object]] = field(default_factory=dict)

    def rows(self, row: PlanRow) -> tuple[torch.Tensor, torch.Tensor]:
        """The head's rows for `row` and the body's rows on them, each state rewound to the row's start."""
        if row.session_id not in self.states:
            self.states[row.session_id] = (self.head.new_state(K), self.body.new_state(K))
        head_state, body_state = self.states[row.session_id]
        sent = self.head.run(head_state, row.start_position, row.token_ids, None).hidden
        assert sent is not None
        expected = self.body.run(body_state, row.start_position, row.token_ids, sent).hidden
        assert expected is not None
        return sent, expected

    def release(self) -> None:
        """Hand every session's states back to the module's layers, so the next test reuses their slots."""
        for head_state, body_state in self.states.values():
            self.head.release_state(head_state)
            self.body.release_state(body_state)
        self.states.clear()


@pytest.fixture(scope="module")
def models() -> tuple[StageModelPort, StageModelPort]:
    """The head's layers [0, 3) and the body's [3, 5) of the tiny V4, on the CPU backend of this process."""
    backend = CpuBackend()
    ranges = ((0, 3), (3, 5), (5, 8))
    stages = [
        RingStage(node_id=f"n-{index}", address=f"127.0.0.1:{9 + index}", layer_start=start, layer_end=end)
        for index, (start, end) in enumerate(ranges)
    ]
    ring = manifest(stages)
    plugin = DeepSeekV4Plugin()
    return plugin.load_stage(ring, 0, backend), plugin.load_stage(ring, 1, backend)


@pytest.fixture
def reference(models) -> Iterator[Reference]:
    """Fresh in-process states for one test, over the module's layers, handed back when the test ends."""
    head, body = models
    reference = Reference(head=head, body=body)
    yield reference
    reference.release()


def row(session_id: str, start: int, tokens: tuple[int, ...], *, epoch: int = 1) -> PlanRow:
    return PlanRow(
        session_id=session_id,
        session_epoch=epoch,
        start_position=start,
        position_count=len(tokens),
        tap_count=len(tokens),
        token_ids=tokens,
    )


def plan(
    operation: Operation,
    rows: tuple[PlanRow, ...],
    *,
    plan_id: int,
    ring_epoch: int = 1,
    fencing_token: int = VALID_TOKEN,
    released: tuple[SessionRef, ...] = (),
) -> Plan:
    return Plan(
        ring_epoch=ring_epoch,
        fencing_token=fencing_token,
        plan_id=plan_id,
        operation=operation,
        rows=rows,
        released_sessions=released,
    )


def noise(positions: int) -> torch.Tensor:
    """Hidden rows of the right shape that no stage computed, for frames whose rows nothing compares."""
    return torch.randn(positions, TINY.hc_mult, TINY.dim, generator=NOISE).to(torch.bfloat16)


def three_stages(adapter: Adapter, head: str, body: str, tail: str) -> list[RingStage]:
    """The tiny V4's three stages at the addresses of the endpoints bound on `adapter`, each read as the manifest's
    address under the adapter's name: the head [0, 3), the body [3, 5) and the tail [5, 8)."""
    return [
        RingStage(node_id="head", address=manifest_address(adapter, head), layer_start=0, layer_end=3),
        RingStage(node_id="body", address=manifest_address(adapter, body), layer_start=3, layer_end=5),
        RingStage(node_id="tail", address=manifest_address(adapter, tail), layer_start=5, layer_end=8),
    ]


@contextmanager
def wire(
    tmp_path: Path, adapter: Adapter, *, execution: ExecutionProfile | None = None, test_ring: bool = True
) -> Iterator[Wire]:
    """A body stage process, a test ring's unless `test_ring` is False, with the test's endpoints as its head and its
    tail, its links up; on exit the test's links close first, then the stage stops."""
    head, tail = Transport(adapter, LOCALHOST), Transport(adapter, LOCALHOST)
    with StageProcess.start("body", adapter, tmp_path / "body", test_ring=test_ring) as stage:
        ring = manifest(three_stages(adapter, head.address, stage.address, tail.address), execution=execution)
        if peer_key(ring.stages[1].address) is not None:
            # why: a TLS acceptor takes no connection before it expects its peer, as the body's own successor would
            tail.expect(stage.address)
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        to_stage = head.open(stage.address, PATIENCE_S)
        from_stage = tail.accept(PATIENCE_S)
        try:
            yield Wire(stage=stage, ring=ring, head=head, to_stage=to_stage, from_stage=from_stage)
        finally:
            to_stage.close(PATIENCE_S)
            from_stage.close(PATIENCE_S)


def send(w: Wire, frame_plan: Plan, hidden: torch.Tensor | None) -> None:
    send_frame(w.to_stage, build_frame(frame_plan, hidden, (HEAD_STAMP,)), frame_plan.operation)


def relay(w: Wire, frame_plan: Plan, hidden: torch.Tensor | None) -> tuple[FrameHeader, torch.Tensor | None]:
    """Send a frame as the head and read the next frame the stage forwards to the tail."""
    send(w, frame_plan, hidden)
    return read_frame(w.from_stage.receive(PATIENCE_S))


def named(events: list[dict[str, object]], name: EventName, *fields: str) -> list[tuple[object, ...]]:
    """The given fields of every event of one name, in record order."""
    return [tuple(event[key] for key in fields) for event in events if event["event_name"] == name.value]


def ordered_on_one_clock(stamp: StageStamp) -> bool:
    """Whether arrival, start and departure follow each other within the bound on one 32-bit clock."""
    waited = (stamp.started_us - stamp.arrival_us) % CLOCK32
    computed = (stamp.departure_us - stamp.started_us) % CLOCK32
    return waited < RESIDENCE_BOUND_US and computed < RESIDENCE_BOUND_US


def assert_forwards_each_frame(w: Wire, reference: Reference) -> None:
    """A prefill, a decode and a decode that rewinds three positions each come back with the plan unchanged, the head's
    stamp then the stage's own, ordered on its clock, and rows equal bit for bit to layers [3, 5) on the head's
    rows."""
    frames = (
        plan(Operation.PREFILL, (row("s-1", 0, PROMPT),), plan_id=1),
        plan(Operation.DECODE, (row("s-1", len(PROMPT), DRAFTS),), plan_id=2),
        plan(Operation.DECODE, (row("s-1", len(PROMPT) + 1, REDRAFTS),), plan_id=3),
    )
    for sent_plan in frames:
        sent, expected = reference.rows(sent_plan.rows[0])
        header, hidden = relay(w, sent_plan, sent)
        assert header.plan == sent_plan
        assert len(header.stage_stamps) == 2
        assert header.stage_stamps[0] == HEAD_STAMP
        assert ordered_on_one_clock(header.stage_stamps[1])
        assert hidden is not None
        assert first_difference(hidden, expected) is None


@pytest.mark.assertion("STAGE-1")
@pytest.mark.parametrize("adapter", ["tcp", "tls", "quic"])
def test_a_stage_forwards_each_frame_with_its_plan_its_stamp_and_its_own_layers_rows(tmp_path, reference, adapter):
    """A prefill, a decode and a decode that rewinds three positions each come back with the plan unchanged, the head's
    stamp then the stage's own, ordered on its clock, and rows equal bit for bit to layers [3, 5) on the head's
    rows. A stage that runs the wrong layers or state, loses bits in the codec, or alters the plan it relays fails."""
    with wire(tmp_path, adapter) as w:
        assert_forwards_each_frame(w, reference)


@pytest.mark.assertion("FENCE-1")
def test_frames_from_a_retired_authority_or_an_unplaced_session_are_dropped_before_any_state_changes(
    tmp_path, reference
):
    """After a prefill under fencing token 2, a frame of ring epoch 2, one under token 1, a row of the session under
    epoch 2 and a row of a session never begun are dropped by name with nothing forwarded, and the next valid frame
    comes back with the rows of a state they did not touch. A stage that ran work from a retired authority, or made
    state from the middle of a session, fails."""
    prefill = plan(Operation.PREFILL, (row("s-1", 0, PROMPT),), plan_id=1)
    decode = row("s-1", len(PROMPT), DRAFTS)
    stale = (
        plan(Operation.DECODE, (decode,), plan_id=2, ring_epoch=2),
        plan(Operation.DECODE, (decode,), plan_id=3, fencing_token=1),
        plan(Operation.DECODE, (row("s-1", len(PROMPT), DRAFTS, epoch=2),), plan_id=4),
        plan(Operation.DECODE, (row("s-9", 5, DRAFTS),), plan_id=5),
    )
    valid = plan(Operation.DECODE, (decode,), plan_id=6)
    with wire(tmp_path, "tcp") as w:
        relay(w, prefill, reference.rows(prefill.rows[0])[0])
        for frame_plan in stale:
            send(w, frame_plan, noise(len(DRAFTS)))
        sent, expected = reference.rows(decode)
        header, hidden = relay(w, valid, sent)
    assert header.plan.plan_id == valid.plan_id
    assert hidden is not None
    assert first_difference(hidden, expected) is None
    fenced = named(w.stage.events(), EventName.STAGE_FRAME_FENCED, "reason", "plan_id")
    assert fenced == [("ring_epoch", 2), ("fencing_token", 3), ("session_epoch", 4), ("unknown_session", 5)]


@pytest.mark.assertion("RELEASE-1")
def test_a_release_frees_that_session_alone_and_a_release_of_another_epoch_frees_nothing(tmp_path, reference):
    """With two sessions held, a release of s-2 under its old epoch is fenced and frees nothing, a release of s-1
    travels on and frees its 12 positions, s-1's next row is fenced as unknown, and s-2's next rows are still its
    own. A release that frees nothing, or frees the other session, fails."""
    first = plan(Operation.PREFILL, (row("s-1", 0, PROMPT),), plan_id=1)
    second = plan(Operation.PREFILL, (row("s-2", 0, PROMPT[:8], epoch=2),), plan_id=2)
    stale_release = plan(Operation.DECODE, (), plan_id=3, released=(SessionRef(session_id="s-2", session_epoch=1),))
    release = plan(Operation.DECODE, (), plan_id=4, released=(SessionRef(session_id="s-1", session_epoch=1),))
    freed = plan(Operation.DECODE, (row("s-1", len(PROMPT), DRAFTS),), plan_id=5)
    kept = row("s-2", 8, DRAFTS, epoch=2)
    with wire(tmp_path, "tcp") as w:
        relay(w, first, reference.rows(first.rows[0])[0])
        relay(w, second, reference.rows(second.rows[0])[0])
        send(w, stale_release, None)
        released_header, released_rows = relay(w, release, None)
        send(w, freed, noise(len(DRAFTS)))
        sent, expected = reference.rows(kept)
        header, hidden = relay(w, plan(Operation.DECODE, (kept,), plan_id=6), sent)
    assert released_header.plan == release
    assert released_rows is None
    assert header.plan.plan_id == 6
    assert hidden is not None
    assert first_difference(hidden, expected) is None
    events = w.stage.events()
    assert named(events, EventName.STAGE_STATE_RELEASED, "session_id", "positions_count") == [("s-1", len(PROMPT))]
    assert named(events, EventName.STAGE_FRAME_FENCED, "reason", "plan_id") == [
        ("session_epoch", 3),
        ("unknown_session", 5),
    ]


@dataclass(frozen=True)
class Malformed:
    """A refusal case lists the frames the stage forwards first, then the frame it must refuse."""

    setup: tuple[Plan, ...]
    frame: Callable[[], bytes]
    operation: Operation


def prefill_plan(session_id: str, tokens: tuple[int, ...], plan_id: int) -> Plan:
    return plan(Operation.PREFILL, (row(session_id, 0, tokens),), plan_id=plan_id)


def framed(frame_plan: Plan, positions: int | None = None) -> Callable[[], bytes]:
    """The frame of `frame_plan` with noise rows for its positions, or for `positions` rows when given."""
    count = sum(r.position_count for r in frame_plan.rows) if positions is None else positions
    return lambda: build_frame(frame_plan, noise(count), (HEAD_STAMP,))


def not_canonical(frame_plan: Plan) -> Callable[[], bytes]:
    """The frame of `frame_plan` with one space added to its header, its prefix rewritten to match."""

    def build() -> bytes:
        data = build_frame(frame_plan, noise(frame_plan.rows[0].position_count), (HEAD_STAMP,))
        magic, version, header_length, payload_length = struct.unpack_from("<4sHII", data)
        header = data[PREFIX_BYTES : PREFIX_BYTES + header_length].replace(b"{", b"{ ", 1)
        prefix = struct.pack("<4sHII", magic, version, header_length + 1, payload_length)
        return prefix + header + data[PREFIX_BYTES + header_length :]

    return build


MALFORMED = [
    pytest.param(
        Malformed(
            setup=(), frame=framed(prefill_plan("s-1", (1, 2, TINY.vocab_size), 1)), operation=Operation.PREFILL
        ),
        "token_out_of_vocabulary",
        id="token-at-the-vocabulary-size",
    ),
    pytest.param(
        Malformed(
            setup=(),
            frame=framed(plan(Operation.DECODE, (row("s-1", TINY.max_positions - 3, DRAFTS),), plan_id=1)),
            operation=Operation.DECODE,
        ),
        "position_out_of_range",
        id="row-past-the-context",
    ),
    pytest.param(
        Malformed(
            setup=(prefill_plan("s-1", PROMPT, 1), prefill_plan("s-2", PROMPT, 2)),
            frame=framed(prefill_plan("s-3", PROMPT, 3)),
            operation=Operation.PREFILL,
        ),
        "session_limit",
        id="a-third-session-while-two-are-held",
    ),
    pytest.param(
        Malformed(
            setup=(), frame=framed(prefill_plan("s-1", PROMPT[:8], 1), positions=7), operation=Operation.PREFILL
        ),
        "payload_mismatch",
        id="rows-the-plan-contradicts",
    ),
    pytest.param(
        Malformed(setup=(), frame=not_canonical(prefill_plan("s-1", PROMPT, 1)), operation=Operation.PREFILL),
        "header_invalid",
        id="a-header-that-is-not-canonical",
    ),
    pytest.param(
        Malformed(
            setup=(prefill_plan("s-1", PROMPT[:8], 1),),
            frame=framed(plan(Operation.DECODE, (row("s-1", 9, DRAFTS),), plan_id=2)),
            operation=Operation.DECODE,
        ),
        "position_gap",
        id="a-row-after-the-written-positions",
    ),
    pytest.param(
        Malformed(
            setup=(prefill_plan("s-1", PROMPT, 1),),
            frame=framed(plan(Operation.DECODE, (row("s-1", len(PROMPT) - K - 2, DRAFTS),), plan_id=2)),
            operation=Operation.DECODE,
        ),
        "rewind_too_deep",
        id="a-rewind-past-the-spare-slots",
    ),
    pytest.param(
        Malformed(
            setup=(
                prefill_plan("s-1", FORTY, 1),
                plan(Operation.DECODE, (row("s-1", 36, DRAFTS[:1]),), plan_id=2),
            ),
            frame=framed(plan(Operation.DECODE, (row("s-1", 33, DRAFTS[:1]),), plan_id=3)),
            operation=Operation.DECODE,
        ),
        "rewind_too_deep",
        id="a-rewind-past-what-a-shorter-rewind-left",
    ),
    pytest.param(
        Malformed(setup=(), frame=framed(prefill_plan("s-1", PROMPT, 1)), operation=Operation.DECODE),
        "priority_mismatch",
        id="a-prefill-plan-on-the-decode-stream",
    ),
]


@pytest.mark.assertion("REFUSE-1")
@pytest.mark.parametrize(("case", "reason"), MALFORMED)
def test_malformed_input_is_refused_by_name_and_the_stage_closes_its_inbound_link(tmp_path, case, reason):
    """Each malformed frame is refused with its reason and the head's endpoint id, nothing is forwarded for it, the
    head's link is closed by the stage and the stage stops. A stage that indexes its embedding or its state with a
    peer's value out of range, allocates without bound, or reads a payload the plan does not describe fails."""
    with wire(tmp_path, "quic") as w:
        for setup in case.setup:
            assert relay(w, setup, noise(setup.rows[0].position_count))[0].plan == setup
        send_frame(w.to_stage, case.frame(), case.operation)
        with pytest.raises(TransportError, match="closed"):
            w.from_stage.receive(PATIENCE_S)
        w.from_stage.close(PATIENCE_S)
        status = w.stage.wait()
        head_link = w.to_stage.closed
    events = w.stage.events()
    assert status == 0
    assert head_link == ("peer", "none")
    assert named(events, EventName.STAGE_FRAME_REFUSED, "reason", "peer") == [(reason, head_id(w))]
    assert named(events, EventName.ENGINE_PROCESS_STOPPED, "reason") == [("link_closed",)]


@pytest.mark.assertion("STOP-1")
@pytest.mark.parametrize("adapter", ["tcp", "tls", "quic"])
def test_a_stage_stops_when_only_its_successor_closes_while_it_is_idle(tmp_path, adapter):
    """After a frame is relayed and both outboxes are empty again, the successor alone closes its link. The stage stops
    within 5 s with exit status 0 and reason link_closed while its predecessor's link and its stdin stay open. An
    egress that looks at its link only when it has a frame to send leaves the stage serving a ring that is gone."""
    with wire(tmp_path, adapter) as w:
        relay(w, prefill_plan("s-1", PROMPT, 1), noise(len(PROMPT)))
        w.from_stage.close(PATIENCE_S)
        status = w.stage.wait(STOP_WITHIN_S)
    assert status == 0
    assert named(w.stage.events(), EventName.ENGINE_PROCESS_STOPPED, "reason") == [("link_closed",)]


def head_id(w: Wire) -> str:
    """The head's endpoint id, as the manifest names it."""
    address = w.ring.stages[0].address
    assert isinstance(address, IrohAddress)
    return address.endpoint_id


@pytest.mark.assertion("PEER-2")
def test_a_link_from_an_endpoint_the_manifest_does_not_name_is_closed_at_accept(tmp_path, reference):
    """An intruder that dials the stage before its predecessor has its link refused by name and closed, and the head's
    link that follows is served; the stage's peer reads as the manifest's endpoint id, 64 lowercase hex digits. A
    stage that runs frames from any node that can reach its port fails."""
    head, tail, intruder = (Transport("quic", LOCALHOST) for _ in range(3))
    first = plan(Operation.PREFILL, (row("s-1", 0, PROMPT),), plan_id=1)
    with StageProcess.start("body", "quic", tmp_path / "body") as stage:
        stages = [
            RingStage(node_id="head", address=head.address, layer_start=0, layer_end=3),
            RingStage(node_id="body", address=stage.address, layer_start=3, layer_end=5),
            RingStage(node_id="tail", address=tail.address, layer_start=5, layer_end=8),
        ]
        ring = manifest(stages)
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        from_stage = tail.accept(PATIENCE_S)
        stray = intruder.open(stage.address, PATIENCE_S)
        stray_closed = closed_within(stray, PATIENCE_S)
        to_stage = head.open(stage.address, PATIENCE_S)
        w = Wire(stage=stage, ring=ring, head=head, to_stage=to_stage, from_stage=from_stage)
        header, _ = relay(w, first, reference.rows(first.rows[0])[0])
        to_stage.close(PATIENCE_S)
        from_stage.close(PATIENCE_S)
    events = stage.events()
    intruder_id = intruder.address.partition("@")[0]
    assert stray_closed == ("peer", "none")
    assert header.plan == first
    assert named(events, EventName.STAGE_FRAME_REFUSED, "reason", "peer") == [("unexpected_peer", intruder_id)]
    opened = named(events, EventName.TRANSPORT_LINK_OPENED, "direction", "peer")
    assert ("inbound", head_id(w)) in opened
    assert re.fullmatch(r"[0-9a-f]{64}", head_id(w))


# why: a start check's record, the fields of transport.path.checked a test compares, its level among them
CHECKED = ("direction", "peer", "reason", "level", "local_address", "remote_address", "allowed_addresses")


def endpoint(address: str) -> tuple[str, str]:
    """A QUIC endpoint's id and the one `ip:port` its address names."""
    peer, _, at = address.partition("@")
    return peer, at


@pytest.mark.assertion("PATH-4")
def test_a_quic_stage_records_each_links_admitted_start_and_stops_inside_its_bound(tmp_path):
    """A QUIC body stage between the test's two endpoints records transport.path.checked, reason admitted at INFO, for
    each of its two links, with its bound address, the peer's and the peer's IP as the set, and transport.link.opened
    naming each link's peer by its endpoint id, as the check does; once the test closes both links, the stage stops
    within 5 s, with exit status 0, transport.link.closed for each link counting no path opening or selection (one
    socket at each end opens no second path), no transport.path.left and no engine.process.failed. A stage that
    doesn't record each link's pair, names its successor by its dial address, or whose stop waits on a link's
    watchdog, fails."""
    with wire(tmp_path, "quic") as w:
        w.to_stage.close(PATIENCE_S)
        w.from_stage.close(PATIENCE_S)
        status = w.stage.wait(STOP_WITHIN_S)
    events = w.stage.events()
    (head_peer, head_at), (_, stage_at) = endpoint(w.head.address), endpoint(w.stage.address)
    tail = w.ring.stages[2].address
    assert isinstance(tail, IrohAddress)
    tail_peer, tail_at = tail.endpoint_id, tail.direct_addresses[0]
    assert status == 0
    assert named(events, EventName.TRANSPORT_PATH_CHECKED, *CHECKED) == [
        ("outbound", tail_peer, "admitted", "INFO", stage_at, tail_at, "127.0.0.1"),
        ("inbound", head_peer, "admitted", "INFO", stage_at, head_at, "127.0.0.1"),
    ]
    opened = named(events, EventName.TRANSPORT_LINK_OPENED, "direction", "peer")
    assert sorted(opened) == [("inbound", head_peer), ("outbound", tail_peer)]
    closed = named(events, EventName.TRANSPORT_LINK_CLOSED, "direction", "paths_opened", "paths_selected")
    assert sorted(closed) == [("inbound", 0, 0), ("outbound", 0, 0)]
    assert named(events, EventName.TRANSPORT_PATH_LEFT, "direction") == []
    assert named(events, EventName.ENGINE_PROCESS_STOPPED, "reason") == [("link_closed",)]
    assert named(events, EventName.ENGINE_PROCESS_FAILED, "reason") == []


@pytest.mark.assertion("PATH-5")
def test_a_quic_stage_refusing_its_predecessors_start_records_the_address_it_saw(tmp_path):
    """A QUIC body stage whose manifest names the head's endpoint id at 127.0.0.2, while the head binds and dials from
    127.0.0.1, records transport.path.checked with reason path_outside_manifest at WARNING, its bound address, the
    head's 127.0.0.1 address as the one it saw and 127.0.0.2 as the set, then engine.process.failed with the same
    reason as its last line, and exits with status 1; the head's link closes with cause path_refused. A supervisor
    that records the failure alone loses which address the stage saw against which it allowed."""
    head, tail = Transport("quic", LOCALHOST), Transport("quic", LOCALHOST)
    (head_peer, head_at), (tail_peer, tail_at) = endpoint(head.address), endpoint(tail.address)
    elsewhere = f"{head_peer}@127.0.0.2:{head_at.rpartition(':')[2]}"
    with StageProcess.start("body", "quic", tmp_path / "body") as stage:
        stages = [
            RingStage(node_id="head", address=elsewhere, layer_start=0, layer_end=3),
            RingStage(node_id="body", address=stage.address, layer_start=3, layer_end=5),
            RingStage(node_id="tail", address=tail.address, layer_start=5, layer_end=8),
        ]
        stage.deliver(write_manifest(manifest(stages), tmp_path / "manifest.json"))
        from_stage = tail.accept(PATIENCE_S)
        head_link = closed_within(head.open(stage.address, PATIENCE_S), PATIENCE_S)
        status = stage.wait()
        from_stage.close(PATIENCE_S)
    events, stage_at = stage.events(), endpoint(stage.address)[1]
    assert status == 1
    assert head_link == ("io", "path_refused")
    assert named(events, EventName.TRANSPORT_PATH_CHECKED, *CHECKED) == [
        ("outbound", tail_peer, "admitted", "INFO", stage_at, tail_at, "127.0.0.1"),
        ("inbound", head_peer, "path_outside_manifest", "WARNING", stage_at, head_at, "127.0.0.2"),
    ]
    assert [(event["event_name"], event["reason"]) for event in events[-2:]] == [
        ("transport.path.checked", "path_outside_manifest"),
        ("engine.process.failed", "path_outside_manifest"),
    ]


@pytest.mark.assertion("BUILD-1")
def test_a_stage_of_another_build_refuses_its_manifest_at_start(tmp_path):
    """A manifest naming another engine build makes the stage write exactly one event, engine.process.failed with
    reason engine_build_mismatch, and exit with status 1 before it opens any link. A stage that served a ring of
    another build would compute other hidden rows."""
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    with StageProcess.start("body", "tcp", tmp_path / "body") as stage:
        stages = [
            RingStage(node_id="head", address=head.address, layer_start=0, layer_end=3),
            RingStage(node_id="body", address=stage.address, layer_start=3, layer_end=5),
            RingStage(node_id="tail", address=tail.address, layer_start=5, layer_end=8),
        ]
        ring = manifest(stages, execution=profile(engine_build="another-build"))
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        status = stage.wait()
        with pytest.raises(TimeoutError, match="no answer within the deadline"):
            tail.accept(QUIET_S)
    assert status == 1
    assert named(stage.events(), EventName.ENGINE_PROCESS_FAILED, "reason") == [("engine_build_mismatch",)]
    assert len(stage.events()) == 1


# why: V4 Flash 0731's stages read its pinned checkpoint, so a body started with no checkpoint folder refuses as
# checkpoint_folder_not_given once its plugin loads; the cut is the checkpoint tests' (LOAD-8)
FLASH_0731_RING = RingModel(
    model_id=FLASH_0731_ID, layers=FLASH_0731.n_layers, partition=(("head", 0, 14), ("body", 14, 28), ("tail", 28, 43))
)


@pytest.mark.assertion("TESTRING-1")
@pytest.mark.parametrize(
    "model",
    [
        pytest.param(DEEPSEEK_V4_TINY, id="the-tiny-model"),
        pytest.param(FLASH_0731_RING, id="v4-flash-without-its-checkpoint-folder"),
    ],
)
def test_a_stage_not_started_as_a_test_rings_refuses_a_greedy_test_rings_manifest_before_it_loads(tmp_path, model):
    """A stage started without --test-ring, handed a greedy test ring's manifest, writes exactly one event,
    engine.process.failed with reason test_ring_not_allowed, and exits with status 1 before it opens any link; a V4
    Flash 0731 body given no checkpoint folder refuses the same way, not as checkpoint_folder_not_given, so the
    refusal comes before the plugin reads anything. A stage that served the manifest would let a manifest alone make a
    ring that nobody started as a test ring decode greedily."""
    (head_id, head_start, head_end), (body_id, body_start, body_end), (tail_id, tail_start, tail_end) = model.partition
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    with StageProcess.start(body_id, "tcp", tmp_path / body_id, test_ring=False) as stage:
        stages = [
            RingStage(node_id=head_id, address=head.address, layer_start=head_start, layer_end=head_end),
            RingStage(node_id=body_id, address=stage.address, layer_start=body_start, layer_end=body_end),
            RingStage(node_id=tail_id, address=tail.address, layer_start=tail_start, layer_end=tail_end),
        ]
        ring = manifest(stages, execution=profile(test_ring_greedy=True), model=model)
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        status = stage.wait()
        with pytest.raises(TimeoutError, match="no answer within the deadline"):
            tail.accept(QUIET_S)
    assert status == 1
    assert named(stage.events(), EventName.ENGINE_PROCESS_FAILED, "reason") == [("test_ring_not_allowed",)]
    assert len(stage.events()) == 1


@pytest.mark.assertion("TESTRING-1")
@pytest.mark.parametrize(
    ("test_ring", "greedy"),
    [
        pytest.param(False, False, id="a-production-stage-and-a-production-manifest"),
        pytest.param(True, False, id="a-test-rings-stage-and-a-production-manifest"),
        pytest.param(True, True, id="a-test-rings-stage-and-a-greedy-test-rings-manifest"),
    ],
)
def test_a_stage_serves_each_manifest_its_start_allows_unchanged(tmp_path, reference, test_ring, greedy):
    """A production stage with a production manifest, a test ring's stage (--test-ring) with a production manifest
    and with a greedy test ring's each forward every frame with its plan, its stamps and layers [3, 5)'s rows bit for
    bit. An option that changed how a stage serves an ordinary ring would make every test ring's result differ from
    production's, and a stage that refused the greedy manifest with the option would leave no greedy ring at all."""
    with wire(tmp_path, "tcp", execution=profile(test_ring_greedy=greedy), test_ring=test_ring) as w:
        assert_forwards_each_frame(w, reference)


@pytest.mark.assertion("DEVICE-1")
def test_a_stage_asked_for_a_gpu_it_cannot_reach_refuses_its_manifest_at_start(tmp_path):
    """A stage started with --device cuda:99, a GPU no machine here has, writes exactly one event,
    engine.process.failed with reason device_unavailable, and exits with status 1 before it opens any link. A stage
    that served from the CPU instead, or failed later inside a frame, would join a ring it cannot compute for."""
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    with StageProcess.start("body", "tcp", tmp_path / "body", device=torch.device("cuda", 99)) as stage:
        stages = [
            RingStage(node_id="head", address=head.address, layer_start=0, layer_end=3),
            RingStage(node_id="body", address=stage.address, layer_start=3, layer_end=5),
            RingStage(node_id="tail", address=tail.address, layer_start=5, layer_end=8),
        ]
        stage.deliver(write_manifest(manifest(stages), tmp_path / "manifest.json"))
        status = stage.wait()
        with pytest.raises(TimeoutError, match="no answer within the deadline"):
            tail.accept(QUIET_S)
    assert status == 1
    assert named(stage.events(), EventName.ENGINE_PROCESS_FAILED, "reason") == [("device_unavailable",)]
    assert len(stage.events()) == 1


@pytest.mark.assertion("DEVICE-1")
def test_a_device_no_backend_computes_on_is_refused_by_name():
    """A device type with no execution backend, here the meta device, is refused by name. A composition root that gave
    it the CPU backend would serve from a device nobody asked for."""
    with pytest.raises(StartRefusedError, match="device_unsupported"):
        execution_backend(torch.device("meta"), graphs=False, graph_bound=0)


@pytest.mark.assertion("DEVICE-1")
def test_a_device_argument_other_than_cpu_or_cuda_is_a_usage_error(tmp_path):
    """--device mps is a usage error, exit status 2, before the process writes any event. A value the stage passed on
    to torch would reach the composition root as a device with no backend, or crash inside torch's parser."""
    record = tmp_path / "body"
    command = [sys.executable, "-m", "pluralis.engine", "--node-id", "body", "--adapter", "tcp", "--bind", LOCALHOST]
    completed = subprocess.run(
        [*command, "--record-dir", str(record), "--device", "mps"],
        input="",
        capture_output=True,
        text=True,
        timeout=PATIENCE_S,
        check=False,
    )
    assert (completed.returncode, completed.stdout) == (2, "")
    assert "--device" in completed.stderr
    assert not (record / EVENTS_FILE).exists()


def engine_tree(root: Path, *, changed: bool) -> Path:
    """A copy of the installed `pluralis.engine` tree under `root`, one byte of its package docstring flipped when
    `changed`; the folder that goes first on a process's PYTHONPATH."""
    package = root / "pluralis" / "engine"
    shutil.copytree(Path(config.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    if changed:
        init = package / "__init__.py"
        init.write_bytes(init.read_bytes().replace(b"The stage engine", b"The Stage engine", 1))
    return root


def build_of(tree: Path) -> str:
    """The engine build a process names when it imports the engine from `tree`."""
    program = "from pluralis.engine.config import ENGINE_BUILD; print(ENGINE_BUILD.value)"
    completed = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "PYTHONPATH": str(tree)},
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def refused_at_start(
    tmp_path: Path, name: str, build: str, import_path: Path | None
) -> tuple[int, list[tuple[object, ...]]]:
    """The exit status and the failure events of a body stage, from `import_path` or the installed engine, given a
    manifest that names `build`."""
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    with StageProcess.start("body", "tcp", tmp_path / name, import_path=import_path) as stage:
        stages = [
            RingStage(node_id="head", address=head.address, layer_start=0, layer_end=3),
            RingStage(node_id="body", address=stage.address, layer_start=3, layer_end=5),
            RingStage(node_id="tail", address=tail.address, layer_start=5, layer_end=8),
        ]
        ring = manifest(stages, execution=profile(engine_build=build))
        stage.deliver(write_manifest(ring, tmp_path / f"{name}.json"))
        status = stage.wait()
    return status, named(stage.events(), EventName.ENGINE_PROCESS_FAILED, "reason")


@pytest.mark.assertion("BUILD-1")
def test_two_engine_trees_one_byte_apart_name_two_builds_and_refuse_each_other(tmp_path):
    """A copy of the installed engine names the installed build, a copy one source byte apart under the same package
    version names another, and a stage of each refuses a manifest naming the other's build at start. A build named
    by package versions alone lets a stage from another commit join a ring and compute other hidden rows."""
    changed_tree = engine_tree(tmp_path / "changed", changed=True)
    same, changed = build_of(engine_tree(tmp_path / "same", changed=False)), build_of(changed_tree)
    assert same == config.ENGINE_BUILD.value
    assert changed != config.ENGINE_BUILD.value
    refusals = (
        refused_at_start(tmp_path, "installed", changed, None),
        refused_at_start(tmp_path, "changed", config.ENGINE_BUILD.value, changed_tree),
    )
    assert refusals == ((1, [("engine_build_mismatch",)]), (1, [("engine_build_mismatch",)]))


@pytest.mark.assertion("BUILD-1")
def test_an_engine_tree_whose_vendored_revision_file_differs_names_another_build(tmp_path):
    """A copy of the engine whose vendored Qwen3.8-27B `config.json` gains one byte names another build. A build that
    hashed the sources alone would let a stage built from another revision's configuration join the ring."""
    tree = engine_tree(tmp_path / "vendored", changed=False)
    revision_file = tree / "pluralis" / "engine" / "plugins" / "vendor" / "qwen3_5" / "Qwen3.8-27B" / "config.json"
    revision_file.write_bytes(revision_file.read_bytes() + b"\n")

    assert build_of(tree) != config.ENGINE_BUILD.value


@pytest.mark.assertion("BUILD-1")
@pytest.mark.parametrize(
    "change",
    [
        "path.write_bytes(path.read_bytes() + b' ')",
        "path.unlink()\npath.symlink_to(config.VENDOR / 'Qwen3.5-4B' / chat.TEMPLATE_FILE)",
    ],
    ids=["a-byte-appended", "a-link-to-another-revisions-template"],
)
def test_a_vendored_template_changed_after_the_build_hashed_it_is_refused_by_name(tmp_path, change):
    """A process whose engine build hashed its vendored Qwen3.8-27B chat template, and which then finds that template
    changed on disk, a byte appended or the file replaced by a link to Qwen3.5-4B's vendored template, refuses to
    compile it, naming the file. A template read again unchecked, or checked against the digest of the file a link
    points to, would render prompts the build's name does not cover."""
    tree = engine_tree(tmp_path / "copy", changed=False)
    program = (
        "import pluralis.engine.config\n"
        "from pluralis.engine.plugins.qwen3_5 import chat, config\n"
        "path = config.VENDOR / 'Qwen3.8-27B' / chat.TEMPLATE_FILE\n"
        f"{change}\n"
        "from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin\n"
        "Qwen35Plugin().chat_text('qwen3.8-tiny')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "PYTHONPATH": str(tree)},
        capture_output=True,
        text=True,
        timeout=PATIENCE_S,
        check=False,
    )
    refusal = "VendoredFileError: vendored file chat_template.jinja changed after the engine build hashed it"
    assert (completed.returncode, refusal in completed.stderr) == (1, True)


@pytest.mark.assertion("TELEMETRY-1")
def test_every_line_of_a_stage_record_is_a_catalog_event_with_the_process_ids(tmp_path, reference):
    """After a prefill, a fenced frame, a release and a stop, every line of the stage's record is a catalog event, with
    the envelope in order, offsets 0, 1, 2 without a gap, a UTC timestamp, the catalog's level, outcome, subsystem
    and phase, the process's ids, and exactly the event's catalog fields. Events drifting from the catalog, or a
    field that could carry request text, fail."""
    first = plan(Operation.PREFILL, (row("s-1", 0, PROMPT),), plan_id=1)
    with wire(tmp_path, "tcp") as w:
        relay(w, first, reference.rows(first.rows[0])[0])
        send(w, plan(Operation.DECODE, (row("s-1", len(PROMPT), DRAFTS),), plan_id=2, ring_epoch=2), noise(4))
        relay(
            w, plan(Operation.DECODE, (), plan_id=3, released=(SessionRef(session_id="s-1", session_epoch=1),)), None
        )
    lines = w.stage.events()
    names = {line["event_name"] for line in lines}
    run_ids = {line["node_run_id"] for line in lines}
    # why: this stage neither fails nor refuses a frame, and its model draws seeded weights, so it loads no checkpoint
    # and pins no buffer for one
    absent = {
        EventName.ENGINE_PROCESS_FAILED.value,
        EventName.STAGE_FRAME_REFUSED.value,
        EventName.ENGINE_WEIGHTS_LOADED.value,
        EventName.ENGINE_PINNING_REFUSED.value,
    }
    # why: a stage that doesn't hold for go reports no ready
    absent.add(EventName.STAGE_READY.value)
    # why: a stage on the CPU has no GPU, graphs or streams to report, and DeepSeek V4's plugin binds no kernel when a
    # stage starts
    absent |= {
        EventName.ENGINE_DEVICE_BOUND.value,
        EventName.ENGINE_KERNEL_BOUND.value,
        EventName.ENGINE_GRAPH_BOUND.value,
        EventName.ENGINE_FAMILY_WARMED.value,
        EventName.ENGINE_EAGER_BOUND.value,
        EventName.ENGINE_STREAM_BOUND.value,
    }
    # why: the stage fetch's events, which its own process writes before any stage starts
    absent |= {
        EventName.ENGINE_WEIGHTS_FETCHED.value,
        EventName.ENGINE_WEIGHTS_MISSED.value,
        EventName.ENGINE_WEIGHTS_RETRIED.value,
        EventName.ENGINE_SOURCE_FAILED.value,
    }
    # why: only the coordinator's HTTP server hands a library's logs to the sink, and this stage serves none
    absent |= {EventName.ENGINE_LIBRARY_LOGGED.value}
    # why: the coordinator's stall notices, which this stage doesn't run
    absent |= {EventName.ENGINE_RING_STALLED.value, EventName.ENGINE_RING_RESUMED.value}
    # why: the frame timings of a test ring's stage started with --profile, which this stage isn't
    absent |= {EventName.STAGE_FRAME_TIMING.value, EventName.STAGE_FRAME_TIMINGS_ENDED.value}
    # why: a TCP ring checks no path, so it records no start check and no move off a link's set
    absent |= {EventName.TRANSPORT_PATH_CHECKED.value, EventName.TRANSPORT_PATH_LEFT.value}
    # why: the session and coordinator events are the coordinator's, which this stage does not run
    own = {name.value for name, spec in EVENTS.items() if spec.subsystem in STAGE_SUBSYSTEMS}
    assert names == own - absent
    assert [line["offset"] for line in lines] == list(range(len(lines)))
    assert len(run_ids) == 1
    for line in lines:
        spec = EVENTS[EventName(line["event_name"])]
        keys = list(line)
        ids = keys[len(ENVELOPE) : len(keys) - len(spec.fields)]
        stamp = datetime.fromisoformat(str(line["ts"]))
        assert keys[: len(ENVELOPE)] == ENVELOPE
        assert keys[len(keys) - len(spec.fields) :] == list(spec.fields)
        assert PROCESS_IDS <= set(ids) <= PROCESS_IDS | {"session_id"}
        assert (line["ring_id"], line["epoch"]) == ("ring-1", "1")
        assert stamp.utcoffset() == timedelta(0)
        assert (line["schema_version"], line["evidence_kind"]) == (2, "self_report")
        assert (line["subsystem"], line["phase"]) == (spec.subsystem, spec.phase.value)
        routine = line.get("reason") in spec.info_reasons
        assert line["level"] == ("INFO" if routine else spec.level.value)
        assert line["outcome"] == ("success" if routine else spec.outcome.value)


@pytest.mark.assertion("TELEMETRY-1")
def test_a_stage_started_again_on_its_record_continues_its_offsets(tmp_path):
    """Two stage processes, one after the other on one record folder, each stopped by its closed input before any
    manifest, write offsets 0 and 1 into the one record. A sink that starts its offsets at 0 again in each process
    repeats them, and a shipper that deduplicates by file and offset would drop the second process's events."""
    record = tmp_path / "body"
    with StageProcess.start("body", "tcp", record) as first:
        statuses = [first.stop()]
    with StageProcess.start("body", "tcp", record) as second:
        statuses.append(second.stop())
    lines = second.events()
    assert statuses == [0, 0]
    assert [(line["event_name"], line["offset"]) for line in lines] == [
        ("engine.process.stopped", 0),
        ("engine.process.stopped", 1),
    ]
    assert len({line["node_run_id"] for line in lines}) == len(lines)


# why: the line a stage of the envelope's first version wrote as it stopped, before `stage.frame.refused` gained its
# source and count
VERSION_1_LINE = (
    b'{"schema_version":1,"ts":"2026-11-18T09:00:00.000000Z","event_name":"engine.process.stopped","level":"INFO",'
    b'"outcome":"success","subsystem":"engine","phase":"process","evidence_kind":"self_report","offset":0,'
    b'"node_run_id":"0123456789abcdef0123456789abcdef","reason":"input_closed"}\n'
)


@pytest.mark.assertion("TELEMETRY-1")
def test_a_stage_started_on_a_record_of_another_schema_version_refuses_it(tmp_path):
    """A stage process started on a record folder whose event record a stage of schema version 1 wrote exits before
    its ready line, its stderr naming the record and both versions, and leaves the record as it was. A sink that
    appended this version's events after the older one's would leave a record no reader of either version reads
    whole, so the new run's events would be lost to its history."""
    record = tmp_path / "body"
    record.mkdir()
    (record / EVENTS_FILE).write_bytes(VERSION_1_LINE)
    refusal = f"refused: the record {record.resolve() / EVENTS_FILE} holds events of schema version 1, not 2"
    with pytest.raises(StageStartError, match=re.escape(refusal)):
        StageProcess.start("body", "tcp", record)
    assert (record / EVENTS_FILE).read_bytes() == VERSION_1_LINE


# why: a child that writes part of its ready line, says so through a marker file, then stays alive past the read
STALLED_CHILD = (
    "import pathlib, sys, time; sys.stdout.write('ready '); sys.stdout.flush(); pathlib.Path(sys.argv[1]).touch(); "
    "time.sleep(30)"
)
READ_DEADLINE_S = 0.2
# why: the deadline plus a wakeup of select, far below the 30 s the child stays silent
READ_WITHIN_S = 2.0


def appeared_within(path: Path, timeout_s: float) -> bool:
    """Whether `path` exists within `timeout_s`, looked at every 10 ms."""
    deadline = time.monotonic() + timeout_s
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    return path.exists()


@pytest.mark.assertion("LAUNCH-1")
def test_a_ready_line_cut_short_by_a_stalled_child_ends_at_the_deadline(tmp_path):
    """A child that writes "ready " without its newline and stalls makes the launcher's read return None by its 0.2 s
    deadline. A read that waits for the rest of the line holds StageProcess.start past its ready timeout, so a stuck
    stage hangs the lane instead of failing it."""
    marker = tmp_path / "prefix-written"
    with subprocess.Popen(
        [sys.executable, "-c", STALLED_CHILD, str(marker)], stdout=subprocess.PIPE, text=True
    ) as child:
        try:
            written = appeared_within(marker, PATIENCE_S)
            started = time.monotonic()
            line = read_line(child.stdout, READ_DEADLINE_S)
            elapsed = time.monotonic() - started
        finally:
            child.kill()
    assert written
    assert line is None
    assert elapsed < READ_WITHIN_S


SECRET_SHAPES = [
    pytest.param(lambda: "ghp_" + secrets.token_hex(18), id="a-github-token"),
    pytest.param(lambda: "Bearer " + secrets.token_urlsafe(24), id="a-bearer-token"),
    pytest.param(
        lambda: "AKIA" + "".join(secrets.choice(string.ascii_uppercase + string.digits) for _ in range(16)),
        id="an-aws-access-key-id",
    ),
    pytest.param(
        lambda: "https://store.invalid/object?X-Amz-Signature=" + secrets.token_hex(32), id="a-presigned-url"
    ),
]


@pytest.mark.assertion("TELEMETRY-1")
@pytest.mark.parametrize("make", SECRET_SHAPES)
def test_a_secret_shaped_value_given_to_an_event_reaches_the_record_masked(tmp_path, make):
    """A secret-shaped value, made at run time, given to an event's field is masked in the record and appears nowhere
    in it. A sink whose scrubber is not in the chain, or misses the shape, fails."""
    secret = make()
    open_sink(tmp_path / EVENTS_FILE).emit(
        EventName.STAGE_FRAME_REFUSED, reason="header_invalid", peer=secret, source="", count=1
    )
    text = (tmp_path / EVENTS_FILE).read_text(encoding="utf-8")
    assert secret not in text
    assert MASK in json.loads(text)["peer"]
