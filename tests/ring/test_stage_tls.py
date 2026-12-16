"""One stage on TLS between endpoints of the test: whose links it takes (PEER-2's TLS case), what it records of the
connections its transport refused (PEER-4), the manifests it refuses (PEER-5), when it expects its predecessor
(PEER-6), and how it ends when a key its successor holds or expects isn't the manifest's (PEER-7, STOP-2) or its
successor ends their link with an alert (STOP-2).

The body stage, layers [3, 5) of the tiny DeepSeek V4, runs as `python -m pluralis.engine --adapter tls` from a
manifest the test writes; the test plays its predecessor, its successor and an intruder with a key of its own, each a
TLS endpoint on localhost. The frame the head sends carries rows no stage computed, since these cases check who the
stage takes frames from, not what it computes (STAGE-1 compares the rows on TLS). PEER-6 builds a V4 Flash stage in
this process instead, since the order it checks lies inside the build. The alert comes from the successor's own TLS
stack, answering a record a relay on the path changed. Nothing of ours is faked.
"""

import dataclasses
import socket
import threading
import time
from pathlib import Path
from types import TracebackType
from typing import Final, Self

import msgspec
import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, RingModel
from pluralis.cli.stage_records import STDERR_FILE
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.stamps import StageStamp
from pluralis.contracts.transports import StageAddress, host_port, manifest_address
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.composition_root import CompositionRoot
from pluralis.engine.control import write_go
from pluralis.engine.frames.payloads import PAYLOADS_DIR
from pluralis.engine.plugins.checkpoint import CheckpointError
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, FLASH_0731_ID, TINY
from pluralis.telemetry.catalog import EventName
from pluralis.testing.frames import build_frame, closed_within, read_frame, send_frame
from pluralis.testing.listening import close_listening
from pluralis.testing.manifests import RingStage, manifest, write_manifest
from pluralis.testing.stage_process import LOCALHOST, StageProcess
from pluralis.transport import Transport

PATIENCE_S = 10.0
# units: seconds; the held stage's wait for its go, far past the test's own waits, and how long the test lets the stage
# build its body and report stage.ready, polled every POLL_S
GO_WAIT_S = 120.0
READY_WITHIN_S = 60.0
POLL_S = 0.1
# why: long enough for a link no stage should take to have arrived, were it taken
QUIET_S = 0.5
PROMPT = (17, 3, 401, 88, 250, 9, 133, 61, 7, 302, 45, 211)
# why: a stamp the head would have written, on the head's clock; the body appends its own after it
HEAD_STAMP = StageStamp(arrival_us=7, started_us=8, departure_us=9)
# why: the head's rows, of the right shape and computed by no stage, since nothing compares them
NOISE = torch.Generator().manual_seed(11)
# why: a body stage relays any fencing token, and only the coordinator on the tail checks one
FENCING_TOKEN = 1
PREFILL = Plan(
    ring_epoch=1,
    fencing_token=FENCING_TOKEN,
    plan_id=1,
    operation=Operation.PREFILL,
    rows=(
        PlanRow(
            session_id="s-1",
            session_epoch=1,
            start_position=0,
            position_count=len(PROMPT),
            tap_count=len(PROMPT),
            token_ids=PROMPT,
        ),
    ),
    released_sessions=(),
)
# why: the action of the lines a key the ring's manifest doesn't hold writes
RESTART = "start the ring again (down, then up)"
# why: a key no endpoint holds, for a manifest entry that only has to name one
LISTED_KEY = "0f" * 32
# why: TLS's record header, its content type first and its body's length in the last two bytes; type 23 is
# application data, which after the handshake carries every byte a link sends (RFC 8446, section 5.1)
RECORD_HEADER: Final = 5
APPLICATION_DATA: Final = 23
# why: an outcome of a failed build no other line writes: the record folder holds a file where the frame payload
# record's folder goes, which its mkdir refuses once the weights have loaded
PAYLOADS_IN_THE_WAY = "FileExistsError"
# why: V4 Flash 0731's stages read its pinned checkpoint, so a body built with no checkpoint folder is refused as
# checkpoint_folder_not_given once its plugin loads; the cut is the checkpoint tests' (LOAD-8)
FLASH_0731_RING = RingModel(
    model_id=FLASH_0731_ID, layers=FLASH_0731.n_layers, partition=(("head", 0, 14), ("body", 14, 28), ("tail", 28, 43))
)


def named(events: list[dict[str, object]], name: EventName, *fields: str) -> list[tuple[object, ...]]:
    """The given fields of every event of one name, in record order."""
    return [tuple(event[key] for key in fields) for event in events if event["event_name"] == name.value]


def held(stage: StageProcess) -> None:
    """Return once the held stage's record holds its `stage.ready`, so it is built and waits for its go; fail the test
    past READY_WITHIN_S."""
    deadline = time.monotonic() + READY_WITHIN_S
    while not named(stage.events(), EventName.STAGE_READY):
        if time.monotonic() > deadline:
            pytest.fail(f"no stage.ready within {READY_WITHIN_S} s")
        time.sleep(POLL_S)


def ring_stages(
    head: str | StageAddress, body: str | StageAddress, tail: str | StageAddress, model: RingModel = DEEPSEEK_V4_TINY
) -> list[RingStage]:
    """The three stages of `model` at TLS endpoints' addresses, each read as the manifest's `TlsAddress`, or at the
    manifest addresses given."""
    return [
        RingStage(
            node_id=node_id,
            address=manifest_address("tls", address) if isinstance(address, str) else address,
            layer_start=start,
            layer_end=end,
        )
        for (node_id, start, end), address in zip(model.partition, (head, body, tail), strict=True)
    ]


def key(address: str) -> str:
    """The public key a TLS endpoint's `address` names."""
    return address.partition("@")[0]


def operator_lines(record: Path) -> list[str]:
    """The operator's lines the stage recording under `record` wrote on stderr, each a refusal or a failure."""
    lines = (record / STDERR_FILE).read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.startswith(("refused: ", "failed: "))]


def refused_within(endpoint: Transport, reason: str, timeout_s: float) -> bool:
    """Whether the TLS `endpoint`'s transport has refused a connection for `reason` within `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while not any(refused == reason for refused, _, _ in endpoint.refusals()) and time.monotonic() < deadline:
        time.sleep(POLL_S)
    return any(refused == reason for refused, _, _ in endpoint.refusals())


class Tamper:
    """A TCP relay on the host of the endpoint at `target`, `ip:port`, that, once `armed` is set, flips one bit in the
    body of the next application-data record a dialler sends through it, as a record changed on the path is; every
    other byte passes as it came, both ways, and an end of either side's stream ends the other's writes."""

    def __init__(self, target: str) -> None:
        host, _, port = target.rpartition(":")
        self._target = (host, int(port))
        self._listener = socket.create_server((host, 0))
        self.port: int = self._listener.getsockname()[1]
        self.armed = threading.Event()
        self._flip = threading.Lock()
        self._flipped = False
        self._sockets: list[socket.socket] = []
        self._accepting = threading.Thread(target=self._accept, daemon=True)
        self._accepting.start()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, tb: TracebackType | None
    ) -> None:
        close_listening(self._listener, self._accepting)
        for sock in self._sockets:
            sock.close()

    def _accept(self) -> None:
        while True:
            try:
                dialler, _ = self._listener.accept()
            except OSError:  # why: the relay closed, which ends its accepts
                return
            listener = socket.create_connection(self._target)
            self._sockets += [dialler, listener]
            threading.Thread(target=self._carry, args=(dialler, listener, True), daemon=True).start()
            threading.Thread(target=self._carry, args=(listener, dialler, False), daemon=True).start()

    def _carry(self, source: socket.socket, sink: socket.socket, tamper: bool) -> None:
        pending = bytearray()
        try:
            while chunk := source.recv(1 << 16):
                if not tamper:
                    sink.sendall(chunk)
                    continue
                pending += chunk
                while len(pending) >= RECORD_HEADER:
                    end = RECORD_HEADER + int.from_bytes(pending[3:RECORD_HEADER])
                    if len(pending) < end:
                        break
                    record = pending[:end]
                    del pending[:end]
                    if record[0] == APPLICATION_DATA and self.armed.is_set() and self._first_flip():
                        record[RECORD_HEADER] ^= 1
                    sink.sendall(record)
            sink.shutdown(socket.SHUT_WR)
        except OSError:  # why: either side closed or reset, which ends the carry
            return

    def _first_flip(self) -> bool:
        with self._flip:
            first, self._flipped = not self._flipped, True
        return first


def read_as_quic(head: str, body: str, tail: str) -> list[RingStage]:
    """The tiny V4's stages at three TLS endpoints' addresses, each read as a QUIC address, which reads alike."""
    return [
        RingStage(node_id=node_id, address=manifest_address("quic", address), layer_start=start, layer_end=end)
        for (node_id, start, end), address in zip(DEEPSEEK_V4_TINY.partition, (head, body, tail), strict=True)
    ]


def quic_tail(head: str, body: str, tail: str) -> list[RingStage]:
    """The tiny V4's stages at three TLS endpoints' addresses, each read as the manifest's `TlsAddress` but the tail's,
    read as a QUIC address, which reads alike."""
    *stages, last = ring_stages(head, body, tail)
    return [*stages, dataclasses.replace(last, address=manifest_address("quic", tail))]


def tls_body(head: str, body: str, tail: str) -> list[RingStage]:
    """The tiny V4's stages at three TCP endpoints' addresses, the body's entry a TLS address with its host, its port
    and a key."""
    stages = [
        RingStage(node_id=node_id, address=manifest_address("tcp", address), layer_start=start, layer_end=end)
        for (node_id, start, end), address in zip(DEEPSEEK_V4_TINY.partition, (head, body, tail), strict=True)
    ]
    stages[1] = dataclasses.replace(stages[1], address=manifest_address("tls", f"{LISTED_KEY}@{body}"))
    return stages


@pytest.mark.assertion("PEER-2")
def test_a_tls_stage_holding_for_its_go_takes_its_predecessors_key_alone(tmp_path):
    """A TLS body stage, built and holding for its go: an intruder with its own key dials it from the predecessor's
    address and its link closes as key_refused, and the head's link, opened while the stage still holds, opens. After
    the go the stage relays the head's frame, names the head's key as its inbound link's peer, and records the
    transport's refusal once, as stage.frame.refused with reason unexpected_peer, no peer, the intruder's IP as its
    source and a count of at least one. A stage that expected its predecessor only once it serves would leave both
    dials past their hello deadline, one that took any key would serve the intruder, and one that never read the
    transport's refusals would leave the intruder out of its record."""
    head, tail, intruder = (Transport("tls", LOCALHOST) for _ in range(3))
    hidden = torch.randn(len(PROMPT), TINY.hc_mult, TINY.dim, generator=NOISE).to(torch.bfloat16)
    record = tmp_path / "body"
    with StageProcess.start("body", "tls", record, hold_for_go_s=GO_WAIT_S) as stage:
        ring = manifest(ring_stages(head.address, stage.address, tail.address))
        tail.expect(stage.address)
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        held(stage)
        stray_closed = closed_within(intruder.open(stage.address, PATIENCE_S), PATIENCE_S)
        to_stage = head.open(stage.address, PATIENCE_S)
        write_go(record, ring.ring_epoch)
        from_stage = tail.accept(PATIENCE_S)
        send_frame(to_stage, build_frame(PREFILL, hidden, (HEAD_STAMP,)), PREFILL.operation)
        header, _ = read_frame(from_stage.receive(PATIENCE_S))
        to_stage.close(PATIENCE_S)
        from_stage.close(PATIENCE_S)
    events = stage.events()
    assert stray_closed == ("io", "key_refused")
    assert header.plan == PREFILL
    assert named(events, EventName.STAGE_FRAME_REFUSED, "reason", "peer", "source") == [
        ("unexpected_peer", "", "127.0.0.1")
    ]
    ((count,),) = named(events, EventName.STAGE_FRAME_REFUSED, "count")
    assert isinstance(count, int)
    assert count >= 1
    assert ("inbound", key(head.address)) in named(events, EventName.TRANSPORT_LINK_OPENED, "direction", "peer")


@pytest.mark.assertion("PEER-4")
def test_a_tls_stage_stopped_while_it_holds_records_the_connections_its_transport_refused(tmp_path):
    """A TLS body stage holding for its go, whose transport refused an intruder's key, stops when its stdin closes
    before the go, with exit status 0, and its record holds that refusal as stage.frame.refused, reason
    unexpected_peer, no peer, source 127.0.0.1. A stage that read its transport's refusals only while it waited for its
    predecessor's link would end its record without the refusal."""
    head, tail, intruder = (Transport("tls", LOCALHOST) for _ in range(3))
    with StageProcess.start("body", "tls", tmp_path / "body", hold_for_go_s=GO_WAIT_S) as stage:
        ring = manifest(ring_stages(head.address, stage.address, tail.address))
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        held(stage)
        stray_closed = closed_within(intruder.open(stage.address, PATIENCE_S), PATIENCE_S)
        status = stage.stop()
    events = stage.events()
    assert stray_closed == ("io", "key_refused")
    assert status == 0
    assert named(events, EventName.STAGE_FRAME_REFUSED, "reason", "peer", "source") == [
        ("unexpected_peer", "", "127.0.0.1")
    ]
    assert named(events, EventName.ENGINE_PROCESS_STOPPED, "reason") == [("input_closed",)]


@pytest.mark.assertion("PEER-4")
def test_a_tls_stage_whose_build_fails_records_the_connections_its_transport_refused(tmp_path):
    """A TLS body stage whose build fails once its weights have loaded, its record folder holding a file where the
    frame payload record's folder goes, after its transport refused an intruder's key during the load, exits with
    status 1 and its record holds that refusal as stage.frame.refused, reason unexpected_peer, no peer, source
    127.0.0.1, before engine.process.failed. A stage that read its transport's refusals only once its engine served
    would end its record without the refusal."""
    head, tail, intruder = (Transport("tls", LOCALHOST) for _ in range(3))
    record = tmp_path / "body"
    record.mkdir()
    (record / PAYLOADS_DIR).touch()
    with StageProcess.start("body", "tls", record, frame_payloads=True) as stage:
        ring = manifest(ring_stages(head.address, stage.address, tail.address))
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        stray_closed = closed_within(intruder.open(stage.address, PATIENCE_S), PATIENCE_S)
        status = stage.wait(READY_WITHIN_S)
    events = stage.events()
    assert stray_closed == ("io", "key_refused")
    assert status == 1
    assert named(events, EventName.STAGE_FRAME_REFUSED, "reason", "peer", "source") == [
        ("unexpected_peer", "", "127.0.0.1")
    ]
    assert [event["event_name"] for event in events][-2:] == ["stage.frame.refused", "engine.process.failed"]
    assert named(events, EventName.ENGINE_PROCESS_FAILED, "reason") == [(PAYLOADS_IN_THE_WAY,)]


@pytest.mark.assertion("PEER-5")
@pytest.mark.parametrize(
    ("adapter", "stages"),
    [
        pytest.param("tls", read_as_quic, id="a-tls-stage-handed-quic-addresses-that-read-alike"),
        pytest.param("tcp", tls_body, id="a-tcp-stage-whose-own-entry-is-a-tls-address"),
        pytest.param("tls", quic_tail, id="a-tls-stage-whose-successor-alone-reads-as-quic"),
    ],
)
def test_a_stage_refuses_a_manifest_addressed_for_another_transport_before_it_builds(tmp_path, adapter, stages):
    """A stage handed a manifest with an entry addressed for another transport than its adapter's writes exactly one
    event, engine.process.failed with reason adapter_mismatch, and exits with status 1, no link opened. A stage that
    read the entries by their text would take a QUIC entry for TLS, since the two read alike, and dial and expect keys
    its manifest never stated for its transport, or serve on TCP a ring whose manifest promises keys."""
    head, tail = Transport(adapter, LOCALHOST), Transport(adapter, LOCALHOST)
    with StageProcess.start("body", adapter, tmp_path / "body") as stage:
        ring = manifest(stages(head.address, stage.address, tail.address))
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        status = stage.wait(PATIENCE_S)
    assert status == 1
    assert named(stage.events(), EventName.ENGINE_PROCESS_FAILED, "reason") == [("adapter_mismatch",)]
    assert len(stage.events()) == 1


@pytest.mark.assertion("PEER-6")
def test_a_tls_stage_expects_its_predecessor_before_its_weights_load(tmp_path):
    """A V4 Flash 0731 body built in this process on a TLS endpoint with no checkpoint folder is refused at its weights
    (checkpoint_folder_not_given), and its predecessor's dial still opens a link the stage's endpoint accepts, naming
    the predecessor's key: the build expected the predecessor before the plugin loaded anything. A build that expected
    it only after the weights load would leave every predecessor that dials while the stage loads waiting in the
    kernel's listen queue past its handshake's deadline."""
    head, stage, tail = (Transport("tls", LOCALHOST) for _ in range(3))
    ring = manifest(ring_stages(head.address, stage.address, tail.address, FLASH_0731_RING), model=FLASH_0731_RING)
    root = CompositionRoot(ring, "body", stage, SystemClock(), tmp_path, test_ring=True)
    with pytest.raises(CheckpointError, match=r"^checkpoint_folder_not_given"):
        root.build()
    to_stage = head.open(stage.address, PATIENCE_S)
    inbound = stage.accept(PATIENCE_S)
    assert inbound.peer == key(head.address)
    to_stage.close(PATIENCE_S)
    inbound.close(PATIENCE_S)


@pytest.mark.assertion("PEER-7")
def test_a_tls_stage_whose_successor_presents_another_key_fails_as_wrong_key(tmp_path):
    """A TLS body stage whose manifest names its successor by another key than the one the successor's endpoint holds
    fails its dial: engine.process.failed with reason wrong_key, exit status 1, and on stderr the operator's line
    naming the successor's address, the key it presented and the manifest's, while the successor takes no link. A stage
    that named the failure by the exception's type would leave the operator unable to tell a wrong key from a successor
    that never answered."""
    head, tail = Transport("tls", LOCALHOST), Transport("tls", LOCALHOST)
    listed = msgspec.structs.replace(manifest_address("tls", tail.address), public_key=LISTED_KEY)
    with StageProcess.start("body", "tls", tmp_path / "body") as stage:
        tail.expect(stage.address)
        ring = manifest(ring_stages(head.address, stage.address, listed))
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        status = stage.wait(PATIENCE_S)
        with pytest.raises(TimeoutError, match="no answer within the deadline"):
            tail.accept(QUIET_S)
    assert status == 1
    assert named(stage.events(), EventName.ENGINE_PROCESS_FAILED, "reason") == [("wrong_key",)]
    line = (
        f"refused: the successor at {host_port(listed)} presented key {key(tail.address)[:12]}, not the manifest's "
        f"{LISTED_KEY[:12]}; {RESTART}"
    )
    assert operator_lines(tmp_path / "body") == [line]


@pytest.mark.assertion("STOP-2")
def test_a_tls_stage_whose_successor_refuses_its_key_fails_as_key_refused(tmp_path):
    """A TLS body stage whose successor expects another key at the stage's address has its outbound link close as
    key_refused once the successor's verdict lands, and fails: engine.process.failed with reason key_refused, exit
    status 1, no engine.process.stopped, and on stderr the operator's line naming the successor's index, its address
    and this stage's key. A stage that read a lost link as an ordinary stop would exit 0, as if the ring had ended,
    with the refusal only in a transport.link.closed record."""
    head, tail = Transport("tls", LOCALHOST), Transport("tls", LOCALHOST)
    with StageProcess.start("body", "tls", tmp_path / "body") as stage:
        ring = manifest(ring_stages(head.address, stage.address, tail.address))
        tail.expect(f"{LISTED_KEY}@{host_port(ring.stages[1].address)}")
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        status = stage.wait(PATIENCE_S)
    events = stage.events()
    assert status == 1
    assert named(events, EventName.TRANSPORT_LINK_CLOSED, "direction", "reason", "cause") == [
        ("outbound", "io", "key_refused")
    ]
    assert named(events, EventName.ENGINE_PROCESS_FAILED, "reason") == [("key_refused",)]
    assert named(events, EventName.ENGINE_PROCESS_STOPPED, "reason") == []
    line = (
        f"refused: stage 2 at {host_port(ring.stages[2].address)} doesn't expect this stage's key "
        f"{key(stage.address)[:12]}; {RESTART}"
    )
    assert operator_lines(tmp_path / "body") == [line]


@pytest.mark.assertion("STOP-2")
def test_a_tls_stage_whose_successor_refuses_its_handshake_with_an_alert_fails(tmp_path):
    """A TLS body stage dials its successor through a relay that changes one bit of the first encrypted record the
    stage sends, its handshake's last flight: the stage's dial returns, as a TLS client's does before the server's
    verdict, the successor's acceptor refuses the handshake as handshake_failed and answers with an alert, and the
    stage's outbound link closes as closed_by_peer. The stage, its stdin closed as soon as the successor has refused,
    fails: engine.process.failed with reason closed_by_peer, exit status 1, no engine.process.stopped, and one line on
    stderr naming the link to stage 2. A stage that read a TLS alert as a peer's ordinary close, or that read its
    links' closes only when a link's own thread ended its serve, while its idle egress had yet to poll the link, would
    exit 0 as if the ring had ended."""
    head, tail = Transport("tls", LOCALHOST), Transport("tls", LOCALHOST)
    successor = manifest_address("tls", tail.address)
    with Tamper(host_port(successor)) as relay, StageProcess.start("body", "tls", tmp_path / "body") as stage:
        ring = manifest(ring_stages(head.address, stage.address, msgspec.structs.replace(successor, port=relay.port)))
        tail.expect(stage.address)
        relay.armed.set()
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        refused = refused_within(tail, "handshake_failed", READY_WITHIN_S)
        status = stage.stop()
    events = stage.events()
    assert refused
    assert status == 1
    assert ("outbound", "io", "closed_by_peer") in named(
        events, EventName.TRANSPORT_LINK_CLOSED, "direction", "reason", "cause"
    )
    assert named(events, EventName.ENGINE_PROCESS_FAILED, "reason") == [("closed_by_peer",)]
    assert named(events, EventName.ENGINE_PROCESS_STOPPED, "reason") == []
    assert operator_lines(tmp_path / "body") == [
        "failed: the link to stage 2 was lost (closed_by_peer); the run stops and keeps its records"
    ]
