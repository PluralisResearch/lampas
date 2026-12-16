"""Frame v1's byte layout, written out by hand, its round trip over generated frames, and the same bytes written in
place into a send buffer."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pluralis.contracts.frame import (
    Codec,
    Dtype,
    FrameHeader,
    TensorDescriptor,
    decode_frame,
    encode_frame,
    frame_head,
)
from pluralis.contracts.limits import CLOCK32_MAX, MAX_TOKEN_ID
from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.contracts.stamps import StageStamp
from pluralis.testing.corpus_values import FRAME_PLAN

# why: the plan frame's header as the canonical form must write it, typed out from the rule (keys sorted at every
# level, no whitespace), not produced by the encoder under test
PLAN_HEADER = (
    b'{"plan":{"fencing_token":2,"operation":"prefill","plan_id":42,"released_sessions":[],"ring_epoch":3,"rows":['
    b'{"position_count":4,"session_epoch":1,"session_id":"s-a","start_position":0,"tap_count":0,'
    b'"token_ids":[0,1,2,3]},'
    b'{"position_count":4,"session_epoch":2,"session_id":"s-b","start_position":32,"tap_count":4,'
    b'"token_ids":[9,8,7,6]}]},'
    b'"stage_stamps":[],"tensors":[]}'
)


@pytest.mark.assertion("FRAME-1")
def test_the_prefix_is_magic_version_and_two_little_endian_lengths():
    """The 14 bytes by hand: `LMPF`, version 1 as a little-endian u16, the header and payload lengths as little-endian
    u32s. A swapped length, a big-endian field or a moved offset would make the Rust transport cut frames wrongly."""
    payload = b"\x01\x02\x03"
    expected_prefix = b"LMPF" + b"\x01\x00" + len(PLAN_HEADER).to_bytes(4, "little") + b"\x03\x00\x00\x00"
    assert encode_frame(FRAME_PLAN, payload) == expected_prefix + PLAN_HEADER + payload


@pytest.mark.assertion("FRAME-1")
def test_the_hand_written_frame_decodes_to_the_plan_it_spells():
    """The test runs the other direction. The bytes written from the rule decode to the plan they spell, with a
    zero-length payload. A decoder reading the lengths from other offsets would refuse them or cut them wrongly."""
    data = b"LMPF\x01\x00" + len(PLAN_HEADER).to_bytes(4, "little") + bytes(4) + PLAN_HEADER
    frame = decode_frame(data)
    assert frame.header == FRAME_PLAN
    assert frame.payload.nbytes == 0


# why: bytes per element written out from each dtype's width (bf16 and f16 are 16 bits, the two fp8 formats and u8
# are 8, f32 and i32 are 32, i64 is 64), not read from the decoder's table, so a wrong entry there refuses a frame
ELEMENT_SIZE = {
    Dtype.BF16: 2,
    Dtype.F16: 2,
    Dtype.F32: 4,
    Dtype.F8_E4M3: 1,
    Dtype.F8_E5M2: 1,
    Dtype.I32: 4,
    Dtype.I64: 8,
    Dtype.U8: 1,
}

session_ids = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-_", min_size=1, max_size=12)


epochs = st.integers(min_value=1, max_value=2**40)


@st.composite
def plans(draw: st.DrawFn) -> Plan:
    """A plan whose rows and releases name distinct sessions, with at least one session in all. A plan that runs no
    row carries the operation decode. Each row has one token id per position."""
    ids = draw(st.lists(session_ids, min_size=1, max_size=6, unique=True))
    run = draw(st.integers(min_value=0, max_value=len(ids)))
    rows = []
    for session_id in ids[:run]:
        count = draw(st.integers(min_value=1, max_value=8))
        rows.append(
            PlanRow(
                session_id=session_id,
                session_epoch=draw(epochs),
                start_position=draw(st.integers(min_value=0, max_value=2**40)),
                position_count=count,
                tap_count=draw(st.integers(min_value=0, max_value=count)),
                token_ids=tuple(draw(st.lists(st.integers(0, MAX_TOKEN_ID), min_size=count, max_size=count))),
            )
        )
    return Plan(
        ring_epoch=draw(st.integers(1, 2**40)),
        fencing_token=draw(st.integers(1, 2**40)),
        plan_id=draw(st.integers(1, 2**40)),
        operation=draw(st.sampled_from(list(Operation))) if rows else Operation.DECODE,
        rows=tuple(rows),
        released_sessions=tuple(
            SessionRef(session_id=session_id, session_epoch=draw(epochs)) for session_id in ids[run:]
        ),
    )


@st.composite
def frames(draw: st.DrawFn) -> tuple[FrameHeader, bytes]:
    """A valid header with tensors packed in order, the larger elements first so every offset stays aligned, and a
    payload of exactly their bytes."""
    dtypes = sorted(draw(st.lists(st.sampled_from(list(Dtype)), max_size=4)), key=lambda dtype: -ELEMENT_SIZE[dtype])
    tensors, offset = [], 0
    for index, dtype in enumerate(dtypes):
        shape = tuple(draw(st.lists(st.integers(0, 5), max_size=3)))
        length = ELEMENT_SIZE[dtype]
        for dimension in shape:
            length *= dimension
        tensors.append(
            TensorDescriptor(
                name=f"t{index}", dtype=dtype, shape=shape, codec=Codec.RAW, byte_offset=offset, byte_length=length
            )
        )
        offset += length
    clock = st.integers(0, CLOCK32_MAX)
    stamp = st.builds(StageStamp, arrival_us=clock, started_us=clock, departure_us=clock)
    header = FrameHeader(
        plan=draw(plans()), tensors=tuple(tensors), stage_stamps=tuple(draw(st.lists(stamp, max_size=5)))
    )
    return header, draw(st.binary(min_size=offset, max_size=offset))


@pytest.mark.assertion("FRAME-2")
@given(frame=frames())
def test_every_valid_frame_round_trips_through_its_bytes(frame):
    """The round trip, decode(encode(x)) == x, holds over generated frames. A field the encoder writes and the
    decoder reads back differently, or a valid layout the decoder refuses (a wrong element size included), fails on
    the shrunk counterexample."""
    header, payload = frame
    decoded = decode_frame(encode_frame(header, payload))
    assert decoded.header == header
    assert bytes(decoded.payload) == payload


def written_in_place(header: FrameHeader, payload: bytes, fill: int) -> bytes:
    """The frame as a sender writes it into a send buffer that held `fill` in every byte. It writes the head, then
    the payload at the head's payload offset."""
    head = frame_head(header, len(payload))
    target = bytearray([fill]) * head.length
    with memoryview(target) as view:
        head.write(view)
        view[head.payload_offset :] = payload
    return bytes(target)


@pytest.mark.assertion("FRAME-4")
@given(frame=frames())
def test_a_frame_written_in_place_has_the_bytes_of_encode_frame(frame):
    """Writing the head, then the payload, into a buffer of the head's length gives encode_frame's bytes. That holds
    in a buffer that held 0x00 and in one that held 0xFF. A field of the prefix or a header byte left unwritten, a
    length miscounted or a payload placed at another offset would change the bytes on the wire that the Rust
    transport cuts frames by."""
    header, payload = frame
    expected = encode_frame(header, payload)
    assert (written_in_place(header, payload, 0x00), written_in_place(header, payload, 0xFF)) == (expected, expected)
