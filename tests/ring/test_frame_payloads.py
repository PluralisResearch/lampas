"""A test ring's stage records every frame's payload for stage replay (PAYLOADS-1), a stage that isn't a test ring's
refuses to (PAYLOADS-2), and the benchmark driver's recording run ends drained (PAYLOADS-4).

The body stage of the tiny DeepSeek V4, layers [3, 5), runs as `python -m pluralis.engine --frame-payloads` between two
endpoints of the test, which play its head and its tail over real sockets, as `test_frame_digests.py` does. The test
builds each frame it sends with the head's stamp, and works out each expected payload with the contracts' encoder
alone, apart from the engine's record: the same plan and rows under a header with no stamps. It reads the stage's
record through the test kit's reader once the stage has stopped, and reads its files' bytes as well, so the stored
format is held to the layout the test writes down here. The drained run is the ring lane's three stages of the tiny V4
over TCP, recording, served by the driver's own `bench.serve`. Nothing of ours is faked.
"""

import asyncio
import hashlib
import json

import pytest
import torch

from pluralis.cli.workload import WorkloadRequest
from pluralis.contracts.frame import FrameHeader, decode_frame, encode_frame
from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.telemetry.catalog import EventName
from pluralis.testing import bench
from pluralis.testing.frames import build_frame, send_frame
from pluralis.testing.manifests import RingStage, manifest, profile, write_manifest
from pluralis.testing.payloads import read_payload_record
from pluralis.testing.ring import three_stage_ring
from pluralis.testing.stage_process import LOCALHOST, StageProcess
from pluralis.transport import Transport

PATIENCE_S = 10.0
QUIET_S = 2.0
PROMPT = (17, 3, 401, 88, 250, 9, 133, 61, 7, 302, 45, 211)
DRAFTS = (12, 499, 300, 2)
HEAD_STAMP = StageStamp(arrival_us=7, started_us=8, departure_us=9)
NOISE = torch.Generator().manual_seed(29)


def plan(operation: Operation, start: int, tokens: tuple[int, ...], plan_id: int) -> Plan:
    row = PlanRow(
        session_id="s-1",
        session_epoch=1,
        start_position=start,
        position_count=len(tokens),
        tap_count=len(tokens),
        token_ids=tokens,
    )
    return Plan(ring_epoch=1, fencing_token=2, plan_id=plan_id, operation=operation, rows=(row,), released_sessions=())


# why: a prefill rides the prefill stream and two decodes, the second rewinding over the first's drafts, the decode
# stream, so each priority's entries are checked in their own order
FRAMES = (
    plan(Operation.PREFILL, 0, PROMPT, 1),
    plan(Operation.DECODE, len(PROMPT), DRAFTS, 2),
    plan(Operation.DECODE, len(PROMPT) + 1, DRAFTS, 3),
)


def stamp_free(data: bytes) -> bytes:
    """The frame's bytes under the same plan and tensors with no stamps, by the contracts' decoder and encoder."""
    frame = decode_frame(data)
    header = FrameHeader(plan=frame.header.plan, tensors=frame.header.tensors, stage_stamps=())
    return encode_frame(header, frame.payload)


def ring_of(stage: StageProcess, head: Transport, tail: Transport) -> EpochManifest:
    """The tiny V4's ring with the body as the stage process and the head and the tail at the test's endpoints."""
    return manifest(
        [
            RingStage(node_id="head", address=head.address, layer_start=0, layer_end=3),
            RingStage(node_id="body", address=stage.address, layer_start=3, layer_end=5),
            RingStage(node_id="tail", address=tail.address, layer_start=5, layer_end=8),
        ]
    )


@pytest.mark.assertion("PAYLOADS-1")
def test_a_test_rings_stage_records_each_frames_payload_without_its_stamps(tmp_path):
    """The stage keeps each frame it received as the head wrote it less the stamps, byte for byte and in its stream's
    order, and records the SHA-256 and plan id of each frame's payload, the frames it sent back included, and the
    record ends with no frame lost and reads whole. A record that keeps a stamp, hashes a buffer before the codec has
    written it, mixes the priorities' streams or misses a frame fails."""
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    received: dict[str, list[tuple[int, bytes]]] = {"prefill": [], "decode": []}
    sent: dict[str, list[tuple[int, str]]] = {"prefill": [], "decode": []}
    with StageProcess.start("body", "tcp", tmp_path / "body", frame_payloads=True) as stage:
        stage.deliver(write_manifest(ring_of(stage, head, tail), tmp_path / "manifest.json"))
        to_stage = head.open(stage.address, PATIENCE_S)
        from_stage = tail.accept(PATIENCE_S)
        for frame in FRAMES:
            hidden = torch.randn(frame.rows[0].position_count, TINY.hc_mult, TINY.dim, generator=NOISE)
            data = build_frame(frame, hidden.to(torch.bfloat16), (HEAD_STAMP,))
            send_frame(to_stage, data, frame.operation)
            back = bytes(memoryview(from_stage.receive(PATIENCE_S)))
            received[frame.operation.value].append((frame.plan_id, build_frame(frame, hidden.to(torch.bfloat16), ())))
            sent[frame.operation.value].append((frame.plan_id, hashlib.sha256(stamp_free(back)).hexdigest()))
        to_stage.close(PATIENCE_S)
        from_stage.close(PATIENCE_S)
        assert stage.wait() == 0
    folder = tmp_path / "body" / "frame-payloads"
    record = read_payload_record(folder)
    first = received["prefill"][0][1]
    # why: the stored layout written down by hand: each entry its length as 8 little-endian bytes, then its bytes, and
    # each line the record's fields in their order, so a format change fails here even when writer and reader agree
    assert (folder / "received-prefill.bin").read_bytes()[: 8 + len(first)] == len(first).to_bytes(8, "little") + first
    lines = [json.loads(line) for line in (folder / "payloads.jsonl").read_text().splitlines()]
    assert [list(line) for line in lines[:2]] == [
        ["direction", "priority", "plan_id", "bytes", "sha256", "offset"],
        ["direction", "priority", "plan_id", "bytes", "sha256"],
    ]
    assert lines[-1] == {"lost": 0}
    for priority in ("prefill", "decode"):
        assert [(line.plan_id, payload) for line, payload in record.payloads(priority)] == received[priority]
        assert [(line.plan_id, line.sha256) for line in record.stream("sent", priority)] == sent[priority]
        assert [line.sha256 for line in record.stream("received", priority)] == [
            hashlib.sha256(payload).hexdigest() for _, payload in received[priority]
        ]


@pytest.mark.assertion("PAYLOADS-2")
def test_a_stage_not_started_as_a_test_rings_refuses_to_record_frame_payloads(tmp_path):
    """A stage started with --frame-payloads and without --test-ring writes exactly one event, engine.process.failed
    with reason frame_payloads_not_allowed, and exits with status 1 before it opens any link. A production stage that
    recorded payloads would write every row it receives to its disk."""
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    with StageProcess.start("body", "tcp", tmp_path / "body", test_ring=False, frame_payloads=True) as stage:
        stage.deliver(write_manifest(ring_of(stage, head, tail), tmp_path / "manifest.json"))
        status = stage.wait()
        with pytest.raises(TimeoutError, match="no answer within the deadline"):
            tail.accept(QUIET_S)
    failed = EventName.ENGINE_PROCESS_FAILED.value
    events = stage.events()
    assert status == 1
    assert [event["reason"] for event in events if event["event_name"] == failed] == ["frame_payloads_not_allowed"]
    assert len(events) == 1
    assert not (tmp_path / "body" / "frame-payloads").exists()


@pytest.mark.slow
@pytest.mark.assertion("PAYLOADS-4")
def test_a_recording_run_of_the_driver_ends_with_every_frame_received(tmp_path):
    """Four requests served by the driver's own serve, drained, on three stages of the tiny V4 that record payloads:
    every frame each stage sent was received and recorded by its successor, payload digest for digest and in order
    per priority, the last release plan's lap included, and every record reads whole. A run that stops while a frame
    is in flight leaves a stage holding an input whose answer no record has, which replay would count as extra."""
    generator = torch.Generator().manual_seed(31)
    asked = [
        WorkloadRequest(
            id=f"r{index}",
            gates_label="prose",
            prompt_ids=tuple(torch.randint(0, TINY.vocab_size, (length,), generator=generator).tolist()),
            seed=40 + index,
            max_new=12,
            temp=1.0,
            top_p=1.0,
        )
        for index, length in enumerate((5, 17, 33, 9))
    ]
    settings = bench.Settings(draft_length=3, temperature=None, top_p=None, max_new_tokens=None)
    ring = three_stage_ring("tcp", profile(), tmp_path, frame_payloads=True)
    with (tmp_path / "requests.jsonl").open("w", encoding="utf-8") as out:
        asyncio.run(bench.serve(ring, asked, settings, out, tmp_path / "tail", drain=True))
    records = [read_payload_record(tmp_path / node / "frame-payloads") for node in ("head", "body", "tail")]
    hops = {
        (index, priority): (
            [line.sha256 for line in records[index].stream("sent", priority)],
            [line.sha256 for line in records[(index + 1) % 3].stream("received", priority)],
        )
        for index in range(3)
        for priority in ("prefill", "decode")
    }
    assert {hop: sent == got and len(sent) > 0 for hop, (sent, got) in hops.items()} == dict.fromkeys(hops, True)
