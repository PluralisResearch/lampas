"""The test kit's frames are built and read independently of the engine's codec, for a test that drives a stage's
links itself.

The frame builders encode and decode the hidden rows and taps through numpy rather than the engine's codec, so a codec
fault that is the same in both directions still shows. `hop` runs one hop through two stages' codecs with no link
between them. `send_frame` sends a frame's bytes at the priority of its plan's operation, and `closed_within` waits for
a link to close.
"""

import time
from collections.abc import Buffer
from typing import Final, Literal

import numpy as np
import torch
from torch import Tensor

from pluralis.contracts.frame import Codec, Dtype, FrameHeader, TensorDescriptor, decode_frame, encode_frame
from pluralis.contracts.plan import Operation, Plan
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.frames.codec import FrameCodec, Work
from pluralis.engine.ports import StageOutput
from pluralis.transport import Inbound, Outbound

SEND_TIMEOUT_S: Final = 10.0
# units: seconds between two looks at a link that is expected to close
POLL_S: Final = 0.01
PRIORITIES: Final[dict[Operation, Literal["decode", "prefill"]]] = {
    Operation.DECODE: "decode",
    Operation.PREFILL: "prefill",
}


def build_frame(
    plan: Plan, hidden: Tensor | None, stamps: tuple[StageStamp, ...], taps: Tensor | None = None
) -> bytes:
    """Frame v1 bytes for `plan`, with `hidden` [positions, *position shape] in bf16 as the tensor `hidden` when
    given, then, when `taps` [positions, *tap shape] in bf16 is given and the plan marks a position, each row's last
    `tap_count` rows of it as the tensor `taps`; the rows' bits go through numpy, not the engine's codec."""
    if hidden is None:
        return encode_frame(FrameHeader(plan=plan, tensors=(), stage_stamps=stamps), b"")
    rows = [("hidden", hidden)]
    marked: list[int] = []
    end = 0
    for row in plan.rows:
        end += row.position_count
        marked.extend(range(end - row.tap_count, end))
    if taps is not None and marked:
        rows.append(("taps", taps[marked]))
    tensors: list[TensorDescriptor] = []
    payload = b""
    for name, values in rows:
        data = values.contiguous().view(torch.int16).numpy().astype("<i2").tobytes()
        tensors.append(
            TensorDescriptor(
                name=name,
                dtype=Dtype.BF16,
                shape=tuple(values.shape),
                codec=Codec.RAW,
                byte_offset=len(payload),
                byte_length=len(data),
            )
        )
        payload += data
    return encode_frame(FrameHeader(plan=plan, tensors=tuple(tensors), stage_stamps=stamps), payload)


def read_frame(data: Buffer) -> tuple[FrameHeader, Tensor | None]:
    """The header of a received frame and its hidden rows as a bf16 tensor, or None when it carries none."""
    frame = decode_frame(bytes(memoryview(data)))
    if not frame.header.tensors:
        return frame.header, None
    (tensor,) = frame.header.tensors
    bits = np.frombuffer(frame.payload, dtype="<i2").astype(np.int16)
    return frame.header, torch.as_tensor(bits).view(torch.bfloat16).reshape(tensor.shape)


def hop(
    sender: FrameCodec, receiver: FrameCodec, plan: Plan, output: StageOutput, buffer: memoryview
) -> tuple[Work, int]:
    """One hop as a stage's egress and the next stage's ingress run it, with no link between them: the sender's encode
    step of `output`'s hidden rows and taps, its head and its write into the start of `buffer`, a send buffer at least
    the frame's length, then the receiver's decode of the bytes written. It gives the receiver's work and the frame's
    payload in bytes."""
    payload = sender.encode_rows(output.hidden, output.taps, plan)
    head = sender.head(plan, payload, ())
    frame = buffer[: head.length]
    sender.write(frame, head, payload)
    return receiver.decode(frame, 0), head.payload_length


def send_frame(outbound: Outbound, data: bytes, operation: Operation) -> None:
    """Send one frame's bytes at the priority of its plan's operation and wait until they are written."""
    buffer = outbound.acquire_buffer(PRIORITIES[operation], len(data), SEND_TIMEOUT_S)
    with memoryview(buffer) as view:
        view[:] = data
    outbound.send(buffer).wait(SEND_TIMEOUT_S)


def closed_within(link: Inbound | Outbound, timeout_s: float) -> tuple[str, str] | None:
    """Why the link closed, its kind and cause, once it has, or None when it is still open after `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while link.closed is None and time.monotonic() < deadline:
        time.sleep(POLL_S)
    return link.closed
