"""A stage's frame digest record names the bytes on the wire (DIGEST-1).

The body stage of the tiny DeepSeek V4, layers [3, 5), runs as `python -m pluralis.engine --frame-digests` between two
endpoints of the test, which play its head and its tail over real sockets, as `test_stage_wire.py` does. The test
hashes the bytes it writes to the stage and the bytes the stage writes back with hashlib, independently of the engine,
and reads the stage's `frame-digests.jsonl` once the stage has stopped. Nothing of ours is faked.
"""

import hashlib
import json

import pytest
import torch

from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.testing.frames import build_frame, send_frame
from pluralis.testing.manifests import RingStage, manifest, write_manifest
from pluralis.testing.stage_process import LOCALHOST, StageProcess
from pluralis.transport import Transport

PATIENCE_S = 10.0
PROMPT = (17, 3, 401, 88, 250, 9, 133, 61, 7, 302, 45, 211)
DRAFTS = (12, 499, 300, 2)
HEAD_STAMP = StageStamp(arrival_us=7, started_us=8, departure_us=9)
NOISE = torch.Generator().manual_seed(23)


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


def noise(positions: int) -> torch.Tensor:
    """Hidden rows of the right shape that no stage computed, since no row is compared here."""
    return torch.randn(positions, TINY.hc_mult, TINY.dim, generator=NOISE).to(torch.bfloat16)


# why: a prefill rides the prefill stream and two decodes, the second rewinding over the first's drafts, ride the
# decode stream, so each priority's lines are checked in their own order
FRAMES = (
    plan(Operation.PREFILL, 0, PROMPT, 1),
    plan(Operation.DECODE, len(PROMPT), DRAFTS, 2),
    plan(Operation.DECODE, len(PROMPT) + 1, DRAFTS, 3),
)


@pytest.mark.assertion("DIGEST-1")
@pytest.mark.parametrize("adapter", ["tcp", "quic"])
def test_a_stage_records_the_digest_of_every_frame_as_it_crossed_the_wire(tmp_path, adapter):
    """Each frame the stage received is recorded with the SHA-256 and length of the bytes the head wrote, and each
    frame it sent with those of the bytes the tail read and with its plan id, in stream order per priority, and the
    record ends with no frame lost once the stage has stopped. A record that hashes a buffer before the codec has
    written it, names the wrong priority or plan, misses a frame or never ends fails."""
    head, tail = Transport(adapter, LOCALHOST), Transport(adapter, LOCALHOST)
    written: list[dict[str, object]] = []
    read: list[dict[str, object]] = []
    with StageProcess.start("body", adapter, tmp_path / "body", frame_digests=True) as stage:
        stages = [
            RingStage(node_id="head", address=head.address, layer_start=0, layer_end=3),
            RingStage(node_id="body", address=stage.address, layer_start=3, layer_end=5),
            RingStage(node_id="tail", address=tail.address, layer_start=5, layer_end=8),
        ]
        stage.deliver(write_manifest(manifest(stages), tmp_path / "manifest.json"))
        to_stage = head.open(stage.address, PATIENCE_S)
        from_stage = tail.accept(PATIENCE_S)
        for sent in FRAMES:
            data = build_frame(sent, noise(sent.rows[0].position_count), (HEAD_STAMP,))
            send_frame(to_stage, data, sent.operation)
            back = bytes(memoryview(from_stage.receive(PATIENCE_S)))
            priority = sent.operation.value
            written.append({"direction": "received", "priority": priority, **digest(data)})
            read.append({"direction": "sent", "priority": priority, "plan_id": sent.plan_id, **digest(back)})
        to_stage.close(PATIENCE_S)
        from_stage.close(PATIENCE_S)
        assert stage.wait() == 0
    *lines, end = [json.loads(line) for line in (tmp_path / "body" / "frame-digests.jsonl").read_text().splitlines()]
    assert [line for line in lines if line["direction"] == "received"] == written
    assert [line for line in lines if line["direction"] == "sent"] == read
    assert end == {"lost": 0}


def digest(data: bytes) -> dict[str, object]:
    """The length and the SHA-256 of a frame's bytes, as the test computes them."""
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
