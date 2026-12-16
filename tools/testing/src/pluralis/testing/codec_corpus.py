"""The activation codec's golden cases: a prompt's frame whose hidden rows travel coded, and the compression arm's
manifest, which codes prefill frames and sends decode frames raw.

The frame carries the coded layout, its raw tensors first so every offset stays aligned: one gain a coded position,
the prompt's position 0 sent exact, and the coded positions' symbols as one ANS stream of 23 bytes where their raw
bytes take 128. Both decoders must take the stream's length from its descriptor, not from its shape. The manifest's
two flags differ, so a decoder that swaps them re-encodes other bytes. The cases join the corpus
(`pluralis.testing.corpus`), so both languages decode each alike.
"""

from collections.abc import Iterator
from typing import Final

import msgspec

from pluralis.contracts.frame import Codec, Dtype, FrameHeader, TensorDescriptor, encode_frame
from pluralis.contracts.manifest import encode_manifest
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.stamps import StageStamp
from pluralis.testing.corpus_values import MANIFEST_FLASH, VALID, Case, Kind

FRAME_CODED: Final = FrameHeader(
    plan=Plan(
        ring_epoch=3,
        fencing_token=2,
        plan_id=44,
        operation=Operation.PREFILL,
        rows=(
            PlanRow(
                session_id="s-e", session_epoch=1, start_position=0, position_count=3, tap_count=3, token_ids=(0, 7, 9)
            ),
        ),
        released_sessions=(),
    ),
    tensors=(
        TensorDescriptor(name="gain", dtype=Dtype.BF16, shape=(2,), codec=Codec.RAW, byte_offset=0, byte_length=4),
        TensorDescriptor(
            name="exact_hidden", dtype=Dtype.BF16, shape=(1, 4, 8), codec=Codec.RAW, byte_offset=4, byte_length=64
        ),
        TensorDescriptor(
            name="symbols", dtype=Dtype.U8, shape=(2, 2, 4, 8), codec=Codec.ANS, byte_offset=68, byte_length=23
        ),
    ),
    stage_stamps=(StageStamp(arrival_us=70, started_us=72, departure_us=90),),
)
FRAME_CODED_PAYLOAD: Final = bytes(range(91))
MANIFEST_CODED: Final = msgspec.structs.replace(
    MANIFEST_FLASH, ring_epoch=2, profile=msgspec.structs.replace(MANIFEST_FLASH.profile, code_prefill_frames=True)
)


def coded_cases() -> Iterator[Case]:
    """The coded prompt frame, then the compression arm's manifest."""
    yield Case(
        case_id="frame-coded",
        kind=Kind.FRAME,
        expect=VALID,
        clause="a prompt's frame coded by the activation codec: two raw tensors, then an ans stream shorter than its "
        "shape",
        data=encode_frame(FRAME_CODED, FRAME_CODED_PAYLOAD),
        value=(FRAME_CODED, FRAME_CODED_PAYLOAD),
    )
    yield Case(
        case_id="manifest-coded-prefill",
        kind=Kind.MANIFEST,
        expect=VALID,
        clause="the compression arm's epoch: prefill frames coded, decode raw",
        data=encode_manifest(MANIFEST_CODED),
        value=MANIFEST_CODED,
    )
