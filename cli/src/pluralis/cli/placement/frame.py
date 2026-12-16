"""The bytes of the frames a ring's hops carry, which the bursts and laps that qualify a placement send and the probe
ring loads each hop with (`pluralis.cli.ring_probe`): the verify frame of a wide hop, the plan-only frame of the
closing hop and, when asked, the prefill frame of a wide hop, derived from the model's architecture and the frame
codec, never a literal.

A verify round at K drafts sends K + 1 positions round the ring. The tail's coordinator sends the round's plan to the
head as a frame without a tensor, since the head embeds the token ids, and every other hop carries the hidden rows of
the K + 1 positions, each position in the shape and dtype the model's plugin gives it (`models.Model`), and a model
whose frames carry drafter taps their taps for every position, the most a frame carries. The header
is the contracts' canonical JSON, whose length depends on its values, so a frame is sized at the largest header its
round can have: the counters at SAFE_INTEGER_MAX, the stamps at CLOCK32_MAX, every token id the vocabulary's
last, the row ending at the context's end and the coordinator's `s-<n>` session id at the largest n. The frame into the
tail carries a stamp for each stage before it, the most of any wide hop, so it bounds them all. The precedent, the
v4ring harness's `placement.frame_bytes`, wrote the same sum by hand.

A frame's head (`wide_head`, `plan_head`) gives its header and payload lengths apart, which the probe ring writes into
its frames' prefixes, so each probe frame splits between header and payload as the engine's does.
"""

import math
from dataclasses import dataclass

from pluralis.cli import models
from pluralis.contracts.frame import ELEMENT_BYTES, Codec, FrameHead, FrameHeader, TensorDescriptor, frame_head
from pluralis.contracts.limits import CLOCK32_MAX, SAFE_INTEGER_MAX
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.stamps import StageStamp


@dataclass(frozen=True, slots=True, kw_only=True)
class FrameSizes:
    """The largest frame of a wide hop and of the closing hop, in bytes, and of a wide hop's prefill frame when one was
    asked for, None otherwise."""

    verify_bytes: int
    plan_bytes: int
    prefill_bytes: int | None = None


def frame_sizes(model_id: str, drafts: int, stages: int, *, prefill_positions: int | None = None) -> FrameSizes:
    """The frames of a verify round at `drafts` drafts on a ring of `stages` stages of `model_id` and, given
    `prefill_positions`, the frame of one session's prompt chunk of that many positions on the same ring."""
    verify = wide_head(model_id, Operation.DECODE, drafts + 1, stages)
    plan = plan_head(model_id, Operation.DECODE, drafts + 1)
    prefill = None
    if prefill_positions is not None:
        prefill = wide_head(model_id, Operation.PREFILL, prefill_positions, stages).length
    return FrameSizes(verify_bytes=verify.length, plan_bytes=plan.length, prefill_bytes=prefill)


def wide_head(model_id: str, operation: Operation, positions: int, stages: int) -> FrameHead:
    """The head of the frame into the tail of a ring of `stages` stages of `model_id` for one session's row of
    `positions` positions of `operation`: the hidden rows of each position in the plugin's shape and dtype, then the
    taps of each position where the plugin gives a tap shape, behind the largest header, with a stamp for each stage
    before the tail."""
    spec, engine = models.model(model_id), models.engine()
    tensors: list[TensorDescriptor] = []
    payload = 0
    for name, row in ((engine.hidden, spec.position_shape), (engine.taps, spec.tap_shape)):
        if row is None:
            continue
        shape = (positions, *row)
        length = math.prod(shape) * ELEMENT_BYTES[spec.position_dtype]
        tensors.append(
            TensorDescriptor(
                name=name,
                dtype=spec.position_dtype,
                shape=shape,
                codec=Codec.RAW,
                byte_offset=payload,
                byte_length=length,
            )
        )
        payload += length
    stamp = StageStamp(arrival_us=CLOCK32_MAX, started_us=CLOCK32_MAX, departure_us=CLOCK32_MAX)
    plan = _plan(spec, operation, positions)
    return frame_head(FrameHeader(plan=plan, tensors=tuple(tensors), stage_stamps=(stamp,) * (stages - 1)), payload)


def plan_head(model_id: str, operation: Operation, positions: int) -> FrameHead:
    """The head of the plan-only frame the tail sends the head for one session's row of `positions` positions of
    `operation` at the largest header: no tensor and no stamp, since the head embeds the token ids."""
    plan = _plan(models.model(model_id), operation, positions)
    return frame_head(FrameHeader(plan=plan, tensors=(), stage_stamps=()), 0)


def _plan(spec: models.Model, operation: Operation, positions: int) -> Plan:
    """The plan of one session's row of `positions` positions at the largest values a header can hold."""
    row = PlanRow(
        session_id=f"s-{SAFE_INTEGER_MAX}",
        session_epoch=SAFE_INTEGER_MAX,
        start_position=spec.max_positions - positions,
        position_count=positions,
        tap_count=positions,
        token_ids=(spec.vocab_size - 1,) * positions,
    )
    return Plan(
        ring_epoch=SAFE_INTEGER_MAX,
        fencing_token=SAFE_INTEGER_MAX,
        plan_id=SAFE_INTEGER_MAX,
        operation=operation,
        rows=(row,),
        released_sessions=(),
    )
