"""The frame codec writes a stage's plan, payload and stamps as frame v1, and checks a received frame against the
model.

Precedent: the contracts' frame v1 (`pluralis.contracts.frame`, safetensors' layout of a JSON header and raw tensors),
whose decoder refuses malformed bytes by name; this codec adds what only a stage knows. It refuses a token id at or
above the vocabulary size and a row that ends past the context the state is sized for, so no peer's value indexes the
embedding or the state out of range, and a payload other than the plan's. The head, which embeds the token ids, takes
no tensor, and neither does a plan that runs no row. Elsewhere the payload is named tensors, which the sender's
encode step (`FrameCodec.encode_rows`) makes from its hidden rows and taps and the receiver's decode step
(`Work.take_rows`) turns back into rows on its device. A frame whose operation the stage's activation codec doesn't
code carries the rows as they are, one raw tensor `hidden` of the model's position dtype and shape [the plan's
positions, *position_shape]. A coded frame carries three tensors in its place, the raw ones first so every raw offset
stays aligned: `gain`, BF16 [n], one per coded position; `exact_hidden`, BF16 [m, *position_shape], the position 0 of
each prompt row of a prefill frame, which travels exact; and `symbols`, U8 [2, n, *position_shape], codec `ans`, the
coded positions' symbols, the stream of the model's coder: nvCOMP's ANS of their two byte planes, or the table ANS of
the int16 symbols, whose decoded bytes the descriptor's shape names alike (`frames.activation`); the decoder reads the
stream's first bytes on the host, where the table ANS keeps its mode. A model with `tap_shape` adds one raw tensor
`taps` of its position dtype and shape [the plan's tap counts summed, *tap_shape], each row's last `tap_count`
positions' taps in plan order, after `hidden` or `exact_hidden` and before `symbols`. A tensor whose count is 0 is left
out. The cut, the row kind, the exact positions, the tapped positions and the decoded sizes come from the stage and the
plan, never the stream, and any other layout is refused. A decoded
frame keeps the received frame, and with
it the transport's receive buffer, until the worker takes the work, whether or not it carries hidden rows. The
credit of a buffer returns only when the frame is let go, so the frames a stage holds never exceed the credit window
the transport granted.

A frame is written straight into the transport's send buffer. `head` encodes the prefix and the header, whose length
sizes the buffer, and `write` puts the head and then each tensor's bytes into it, copied once from the tensor by the
stage's row copies (`RowCopies.write_rows`, the execution backend's), so each hop's send side makes one copy of the
payload. A received frame's tensors leave its buffer through the same copies (`read_rows`), onto the stage's device.
"""

from collections.abc import Buffer, Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import Final

import torch
from torch import Tensor

from pluralis.contracts.frame import (
    Codec,
    Dtype,
    FrameHead,
    FrameHeader,
    TensorDescriptor,
    decode_frame,
    frame_head,
)
from pluralis.contracts.limits import CLOCK32_MAX
from pluralis.contracts.plan import Operation, Plan
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.frames.activation import PLANES, Side
from pluralis.engine.frames.activation_cuda import ActivationCodec
from pluralis.engine.frames.table_ans import HEAD_BYTES as STREAM_HEAD_BYTES
from pluralis.engine.frames.timings import FrameMarks
from pluralis.engine.ports import ArchitectureSpec, ClockPort, RowCopies

HIDDEN: Final = "hidden"
TAPS: Final = "taps"
GAIN: Final = "gain"
EXACT_HIDDEN: Final = "exact_hidden"
SYMBOLS: Final = "symbols"
_NS_PER_US: Final = 1_000
TORCH_DTYPES: Final[Mapping[Dtype, torch.dtype]] = {
    Dtype.BF16: torch.bfloat16,
    Dtype.F16: torch.float16,
    Dtype.F32: torch.float32,
    Dtype.F8_E4M3: torch.float8_e4m3fn,
    Dtype.F8_E5M2: torch.float8_e5m2,
    Dtype.I32: torch.int32,
    Dtype.I64: torch.int64,
    Dtype.U8: torch.uint8,
}
_WIRE_DTYPES: Final[Mapping[torch.dtype, Dtype]] = {torch_dtype: dtype for dtype, torch_dtype in TORCH_DTYPES.items()}


@dataclass(frozen=True, slots=True, kw_only=True)
class CodedTensor:
    """A tensor sent as nvCOMP's ANS stream of its bytes: the stream (uint8 [its length], on the device) and the
    tensor's own dtype and shape, which the frame's descriptor names."""

    stream: Tensor
    dtype: Dtype
    shape: tuple[int, ...]


# invariant: a frame's tensors by name, packed into the payload in the mapping's order
type Payload = Mapping[str, Tensor | CodedTensor]
# invariant: what a frame's descriptor of a tensor must say, its offsets and lengths aside, which the contracts'
# decoder checks against each other
type Layout = tuple[tuple[str, Dtype, tuple[int, ...], Codec], ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class FrameRows:
    """A received frame's rows on the stage's device: `hidden` [the plan's positions, *position_shape], and `taps`
    [the plan's tap counts summed, *tap_shape], each row's last `tap_count` positions in plan order; either is None
    when the frame carries none."""

    hidden: Tensor | None
    taps: Tensor | None


class FrameFault(StrEnum):
    """Why the codec refuses a frame the contracts' decoder accepted."""

    TOKEN_OUT_OF_VOCABULARY = "token_out_of_vocabulary"  # noqa: S105  # why: a refusal reason, not a credential
    POSITION_OUT_OF_RANGE = "position_out_of_range"
    PAYLOAD_MISMATCH = "payload_mismatch"


class FrameRefusedError(ValueError):
    """A frame the codec refuses, by `fault`."""

    def __init__(self, fault: FrameFault, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.value}: {detail}")


def stamp_us(clock: ClockPort) -> int:
    """A stamp value is the low 32 bits of the monotonic clock in microseconds (`pluralis.contracts.stamps`)."""
    return (clock.monotonic_ns() // _NS_PER_US) & CLOCK32_MAX


class Work:
    """A decoded frame waiting for the worker: its plan, the stamps it carried in, when it arrived, the received frame
    and, for a frame with a payload, `read_rows`, which holds a view of the payload's bytes and reads the rows from
    it. Both are held until `take_rows`, so a queued frame keeps its receive buffer, and the credit it stands for, also
    when it carries no tensor."""

    def __init__(
        self,
        *,
        plan: Plan,
        stamps: tuple[StageStamp, ...],
        arrival_us: int,
        received: Buffer,
        read_rows: Callable[[], FrameRows] | None,
    ) -> None:
        self.plan = plan
        self.stamps = stamps
        self.arrival_us = arrival_us
        self._received: Buffer | None = received
        self._read_rows = read_rows
        # why: set by the ingress of a stage with a frame timing record (`frames.timings`), read by the worker
        self.marks: FrameMarks | None = None

    def take_rows(self) -> FrameRows:
        """The rows on the stage's device, decoded from the payload's tensors copied out of the received buffer, both
        None for a frame that carries none; either way the received frame goes back to the transport once the tensors
        are copied. Call it once, since the rows belong to the worker afterwards."""
        read, self._read_rows, self._received = self._read_rows, None, None
        return FrameRows(hidden=None, taps=None) if read is None else read()


class FrameCodec:
    """Frames for one stage of a model, their rows copied by `copies`, and coded by `activation` for the operations it
    codes. The `head` flag is set when the stage embeds the token ids, so its frames carry no tensor."""

    def __init__(
        self, spec: ArchitectureSpec, *, head: bool, copies: RowCopies, activation: ActivationCodec | None = None
    ) -> None:
        self._spec = spec
        self._head = head
        self._copies = copies
        self._activation = activation

    @property
    def zeroed_send_buffers(self) -> bool:
        """Whether the send buffer `write` writes into is zeroed first; the row copies decide."""
        return self._copies.zeroed_send_buffers

    def encode_rows(self, hidden: Tensor | None, taps: Tensor | None, plan: Plan) -> Payload:
        """The encode step: the payload of `plan`'s frame whose hidden rows are `hidden` [positions, *position_shape],
        the stage's last layer's output, or None for a frame without rows, which carries no tensor, and whose taps are
        each row's last `tap_count` rows of `taps` [positions, *tap_shape], or none when `taps` is None or the model
        has no `tap_shape`. The rows go as they are, the one tensor `hidden`, unless the stage's codec codes the plan's
        operation."""
        if hidden is None:
            return {}
        carried = None if taps is None or self._spec.tap_shape is None else _marked(taps, plan)
        activation = self._activation
        if activation is None or not activation.codes(Side.ENCODE, plan.operation):
            return {HIDDEN: hidden} if carried is None else {HIDDEN: hidden, TAPS: carried}
        exact, coded = _split_positions(plan)
        payload: dict[str, Tensor | CodedTensor] = {}
        symbols: CodedTensor | None = None
        if coded:
            rows = hidden if not exact else hidden[torch.tensor(coded, device=hidden.device)]
            payload[GAIN], stream = activation.encode(rows, _token_ids(plan, coded), plan.operation)
            symbols = CodedTensor(
                stream=stream, dtype=Dtype.U8, shape=(PLANES, len(coded), *self._spec.position_shape)
            )
        if exact:
            payload[EXACT_HIDDEN] = hidden[torch.tensor(exact, device=hidden.device)]
        if carried is not None:
            payload[TAPS] = carried
        if symbols is not None:
            payload[SYMBOLS] = symbols
        return payload

    def head(self, plan: Plan, payload: Payload, stamps: tuple[StageStamp, ...]) -> FrameHead:
        """The frame's head holds the plan, the stamps and a descriptor of each of the payload's tensors, packed in
        its order, raw or, for a `CodedTensor`, `ans` with its stream's length. Its `length` sizes the send buffer.
        The encoder trusts its caller."""
        tensors: list[TensorDescriptor] = []
        offset = 0
        for name, tensor in payload.items():
            if isinstance(tensor, CodedTensor):
                dtype, shape, codec, byte_length = tensor.dtype, tensor.shape, Codec.ANS, tensor.stream.nbytes
            else:
                dtype, shape, codec, byte_length = (
                    _WIRE_DTYPES[tensor.dtype],
                    tuple(tensor.shape),
                    Codec.RAW,
                    tensor.nbytes,
                )
            descriptor = TensorDescriptor(
                name=name,
                dtype=dtype,
                shape=shape,
                codec=codec,
                byte_offset=offset,
                byte_length=byte_length,
            )
            tensors.append(descriptor)
            offset += byte_length
        return frame_head(FrameHeader(plan=plan, tensors=tuple(tensors), stage_stamps=stamps), offset)

    def write(self, target: memoryview, head: FrameHead, payload: Payload) -> None:
        """Write the frame into `target`, a send buffer of `head.length` bytes. The buffer holds the head, then the
        bytes of each of `payload`'s tensors in its order, the payload `head` was made for, each copied once by the
        stage's row copies. The bytes are `encode_frame`'s."""
        head.write(target)
        offset = head.payload_offset
        for value in payload.values():
            tensor = value.stream if isinstance(value, CodedTensor) else value
            self._copies.write_rows(tensor, target, offset)
            offset += tensor.nbytes

    def decode(self, frame: Buffer, arrival_us: int) -> Work:
        """The frame as work, refused by the contracts' code (`ContractError`) or by a `FrameFault`
        (`FrameRefusedError`): a token id outside the vocabulary, a row past the context, or a payload the plan
        does not describe."""
        decoded = decode_frame(frame)
        plan = decoded.header.plan
        for index, row in enumerate(plan.rows):
            highest = max(row.token_ids)
            if highest >= self._spec.vocab_size:
                detail = f"rows[{index}] holds token {highest} of a {self._spec.vocab_size}-token vocabulary"
                raise FrameRefusedError(FrameFault.TOKEN_OUT_OF_VOCABULARY, detail)
            end = row.start_position + row.position_count
            if end > self._spec.max_positions:
                detail = f"rows[{index}] ends at position {end} of a {self._spec.max_positions}-position context"
                raise FrameRefusedError(FrameFault.POSITION_OUT_OF_RANGE, detail)
        tensors = decoded.header.tensors
        expected = self._layout(plan)
        carried = tuple((tensor.name, tensor.dtype, tensor.shape, tensor.codec) for tensor in tensors)
        if carried != expected:
            detail = f"the frame carries {list(carried)}, the plan describes {list(expected)}"
            raise FrameRefusedError(FrameFault.PAYLOAD_MISMATCH, detail)
        return Work(
            plan=plan,
            stamps=decoded.header.stage_stamps,
            arrival_us=arrival_us,
            received=frame,
            read_rows=partial(self._decode_rows, decoded.payload, tensors, plan) if tensors else None,
        )

    def _decode_rows(self, payload: memoryview, tensors: tuple[TensorDescriptor, ...], plan: Plan) -> FrameRows:
        """The decode step: each of the payload's `tensors` copied out of `payload` onto the stage's device, a coded
        one as its stream's bytes, then the rows they hold: the tensor `taps` as it came, and the tensor `hidden` as
        it came, or the exact rows and the codec's decoded rows, each at its positions."""
        copied = {
            tensor.name: self._copies.read_rows(
                payload[tensor.byte_offset : tensor.byte_offset + tensor.byte_length],
                TORCH_DTYPES[tensor.dtype] if tensor.codec is Codec.RAW else torch.uint8,
                tensor.shape if tensor.codec is Codec.RAW else (tensor.byte_length,),
            )
            for tensor in tensors
        }
        # why: the coder reads a stream's mode and the sender's tables from its first bytes, here on the host, so it
        # never waits on the device for them
        heads = {
            tensor.name: bytes(
                payload[tensor.byte_offset : tensor.byte_offset + min(tensor.byte_length, STREAM_HEAD_BYTES)]
            )
            for tensor in tensors
            if tensor.codec is Codec.ANS
        }
        return FrameRows(hidden=self._hidden_rows(copied, plan, heads.get(SYMBOLS)), taps=copied.get(TAPS))

    def _hidden_rows(self, copied: Mapping[str, Tensor], plan: Plan, head: bytes | None = None) -> Tensor:
        """The hidden rows the copied tensors hold: `hidden` as it came, or the exact rows and the codec's decoded
        rows, each at its positions, the coded stream's first bytes `head` as received."""
        if HIDDEN in copied:
            return copied[HIDDEN]
        exact, coded = _split_positions(plan)
        if not coded:
            return copied[EXACT_HIDDEN]
        activation = self._activation
        # invariant: `_layout` lays out a coded tensor only on a stage with a codec
        if activation is None:
            detail = "a coded frame reached a stage without a codec"
            raise RuntimeError(detail)
        rows = activation.decode(copied[GAIN], copied[SYMBOLS], _token_ids(plan, coded), plan.operation, head)
        rows = rows.view(len(coded), *self._spec.position_shape)
        if not exact:
            return rows
        hidden = rows.new_empty((len(exact) + len(coded), *self._spec.position_shape))
        hidden[torch.tensor(exact, device=rows.device)] = copied[EXACT_HIDDEN]
        hidden[torch.tensor(coded, device=rows.device)] = rows
        return hidden

    def _layout(self, plan: Plan) -> Layout:
        """The tensors `plan`'s frame carries to this stage, in order: none on the head or for a plan without rows, one
        raw `hidden`, or the coded frame's `gain`, `exact_hidden` and `symbols`, each where its count is above 0, with
        a raw `taps` after `hidden` or `exact_hidden` where the model has `tap_shape` and the plan marks a position."""
        positions = sum(row.position_count for row in plan.rows)
        if self._head or positions == 0:
            return ()
        shape, dtype, tap_shape = self._spec.position_shape, self._spec.position_dtype, self._spec.tap_shape
        tapped = sum(row.tap_count for row in plan.rows)
        taps = () if tap_shape is None or tapped == 0 else ((TAPS, dtype, (tapped, *tap_shape), Codec.RAW),)
        if self._activation is None or not self._activation.codes(Side.DECODE, plan.operation):
            return ((HIDDEN, dtype, (positions, *shape), Codec.RAW), *taps)
        exact, coded = _split_positions(plan)
        layout: list[tuple[str, Dtype, tuple[int, ...], Codec]] = []
        if coded:
            layout.append((GAIN, Dtype.BF16, (len(coded),), Codec.RAW))
        if exact:
            layout.append((EXACT_HIDDEN, dtype, (len(exact), *shape), Codec.RAW))
        layout.extend(taps)
        if coded:
            layout.append((SYMBOLS, Dtype.U8, (PLANES, len(coded), *shape), Codec.ANS))
        return tuple(layout)


def _split_positions(plan: Plan) -> tuple[list[int], list[int]]:
    """The frame's positions, by offset in the frame, that travel exact (each prompt row's position 0 in a prefill
    frame) and those the codec codes, both in order."""
    exact: list[int] = []
    coded: list[int] = []
    offset = 0
    for row in plan.rows:
        first_exact = plan.operation is Operation.PREFILL and row.start_position == 0
        exact.extend([offset] if first_exact else [])
        coded.extend(range(offset + int(first_exact), offset + row.position_count))
        offset += row.position_count
    return exact, coded


def _marked(taps: Tensor, plan: Plan) -> Tensor | None:
    """Each row's last `tap_count` rows of `taps` [the plan's positions, ...] in plan order, a view when one row marks
    any and joined only when several do, or None when the plan marks no position."""
    parts: list[Tensor] = []
    offset = 0
    for row in plan.rows:
        offset += row.position_count
        if row.tap_count:
            parts.append(taps.narrow(0, offset - row.tap_count, row.tap_count))
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def _token_ids(plan: Plan, offsets: list[int]) -> list[int]:
    """The token ids at the frame's positions `offsets`."""
    token_ids = [token for row in plan.rows for token in row.token_ids]
    return [token_ids[offset] for offset in offsets]
