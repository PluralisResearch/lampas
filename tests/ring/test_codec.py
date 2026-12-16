"""The stage's frame codec in this process writes a frame straight into a send buffer (CODEC-1), and a stage refuses a
ring that codes its frames for a model with no fitted activation codec (ACODEC-3).

The oracle is the test kit's `build_frame`, which reads the rows' bits through numpy, picks each row's marked taps by
index and joins the frame with the contracts' `encode_frame`, independently of the codec's in-place path."""

import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor

from pluralis.contracts.limits import CLOCK32_MAX
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.frames.codec import FrameCodec
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.ports import ArchitectureSpec
from pluralis.telemetry.catalog import EventName
from pluralis.testing.frames import build_frame
from pluralis.testing.manifests import MODEL_ID, RingStage, manifest, profile, write_manifest
from pluralis.testing.stage_process import LOCALHOST, StageProcess
from pluralis.transport import Transport

SPEC = DeepSeekV4Plugin().spec(MODEL_ID)
# why: the tiny MiMo's frames carry the running sum of DFlash's taps beside the hidden rows
MIMO_SPEC = MiMoV2Plugin().spec(MIMO_V2_TINY_ID)
# units: positions in one row; up to half the tiny model's 256-position context, so three rows reach past it
ROW_POSITIONS = 128
# units: bytes of one bf16 element
BF16_BYTES = 2
SESSION_IDS = ("s-1", "s-2", "s-3")
# units: seconds the tail's endpoint waits for a connection from a stage that refused
QUIET_S = 2.0

clock = st.integers(0, CLOCK32_MAX)


type Outgoing = tuple[Plan, Tensor | None, Tensor | None, tuple[StageStamp, ...]]


def bf16_bits(generator: torch.Generator, rows: int, shape: tuple[int, ...]) -> Tensor:
    """Rows [rows, *shape] of arbitrary bf16 bit patterns, NaN and infinity included."""
    bits = torch.randint(0, 256, (BF16_BYTES * rows * math.prod(shape),), dtype=torch.uint8, generator=generator)
    return bits.view(torch.bfloat16).reshape(rows, *shape)


@st.composite
def outgoing(draw: st.DrawFn, spec: ArchitectureSpec) -> Outgoing:
    """The egress hands the codec a plan of one to three rows, each marking any number of its last positions' taps,
    the stamps the frame carries, and either no rows or one row of hidden values per position with, for a model whose
    frames carry taps, one row of taps per position. The bit patterns are arbitrary bf16, NaN and infinity included."""
    rows = []
    for session_id in SESSION_IDS[: draw(st.integers(1, len(SESSION_IDS)))]:
        count = draw(st.integers(1, ROW_POSITIONS))
        first, step = draw(st.integers(0, spec.vocab_size - 1)), draw(st.integers(1, spec.vocab_size - 1))
        rows.append(
            PlanRow(
                session_id=session_id,
                session_epoch=draw(st.integers(1, 2**40)),
                start_position=draw(st.integers(0, spec.max_positions)),
                position_count=count,
                tap_count=draw(st.integers(0, count)),
                token_ids=tuple((first + step * index) % spec.vocab_size for index in range(count)),
            )
        )
    plan = Plan(
        ring_epoch=draw(st.integers(1, 2**40)),
        fencing_token=draw(st.integers(1, 2**40)),
        plan_id=draw(st.integers(1, 2**40)),
        operation=draw(st.sampled_from(list(Operation))),
        rows=tuple(rows),
        released_sessions=(),
    )
    stamp = st.builds(StageStamp, arrival_us=clock, started_us=clock, departure_us=clock)
    stamps = tuple(draw(st.lists(stamp, max_size=3)))
    if not draw(st.booleans()):
        return plan, None, None, stamps
    positions = sum(row.position_count for row in rows)
    generator = torch.Generator().manual_seed(draw(st.integers(0, 2**63 - 1)))
    hidden = bf16_bits(generator, positions, spec.position_shape)
    taps = None if spec.tap_shape is None else bf16_bits(generator, positions, spec.tap_shape)
    return plan, hidden, taps, stamps


def written(codec: FrameCodec, frame: Outgoing, fill: int) -> bytes:
    """The frame the egress writes into a send buffer that held `fill` in every byte."""
    plan, hidden, taps, stamps = frame
    payload = codec.encode_rows(hidden, taps, plan)
    head = codec.head(plan, payload, stamps)
    target = bytearray([fill]) * head.length
    with memoryview(target) as view:
        codec.write(view, head, payload)
    return bytes(target)


@pytest.mark.assertion("CODEC-1")
@pytest.mark.parametrize("spec", [SPEC, MIMO_SPEC], ids=["tiny-v4", "tiny-mimo-with-taps"])
@given(data=st.data())
def test_a_frame_written_into_a_send_buffer_has_the_bytes_of_encode_frame(spec, data):
    """The head, then the rows' bytes copied once from the tensor, give exactly the frame encode_frame builds, in a
    buffer that held 0x00 and in one that held 0xFF, with rows and without, and on the tiny MiMo with each row's last
    `tap_count` taps after the hidden rows. Rows copied from another offset or in another byte order, a byte count
    other than the tensor's, a byte of the frame left unwritten, or taps over the hidden rows, at another offset or
    from a row's leading positions would put frames on the wire that the next stage refuses or reads as other rows."""
    frame = data.draw(outgoing(spec))
    plan, hidden, taps, stamps = frame
    codec = FrameCodec(spec, head=False, copies=CpuBackend())
    expected = build_frame(plan, hidden, stamps, taps)
    assert (written(codec, frame, 0x00), written(codec, frame, 0xFF)) == (expected, expected)


@pytest.mark.assertion("ACODEC-3")
def test_a_stage_refuses_to_code_the_frames_of_a_model_with_no_fitted_codec(tmp_path):
    """A tiny V4 body stage whose ring codes its prefill frames writes engine.process.failed with reason
    codec_state_missing and exits with status 1 before it opens any link. A stage that served on instead would send raw
    rows its successor decodes as coded ones, or code them against a state that isn't the model's."""
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    with StageProcess.start("body", "tcp", tmp_path / "body", test_ring=True) as stage:
        ring = manifest(
            [
                RingStage(node_id="head", address=head.address, layer_start=0, layer_end=3),
                RingStage(node_id="body", address=stage.address, layer_start=3, layer_end=5),
                RingStage(node_id="tail", address=tail.address, layer_start=5, layer_end=8),
            ],
            execution=profile(coded=frozenset({Operation.PREFILL})),
        )
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        status = stage.wait()
        with pytest.raises(TimeoutError, match="no answer within the deadline"):
            tail.accept(QUIET_S)
    failed = EventName.ENGINE_PROCESS_FAILED.value
    assert status == 1
    assert [event["reason"] for event in stage.events() if event["event_name"] == failed] == ["codec_state_missing"]
