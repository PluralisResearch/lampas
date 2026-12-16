"""A per-stage stamp records when a frame arrived at a stage, when the stage's worker began it and when the stage
sent its output, on that stage's own clock.

A frame's header carries one stamp per stage it has passed, in ring order from the head, and the round record keeps
the stamps of the frame that came back to the coordinator. Each value is the low 32 bits of the stage's monotonic
clock in microseconds, so a difference of two values of one stamp, taken modulo 2^32, is valid below 71.6 minutes.
`started_us - arrival_us` is the frame's wait in the run queue, `departure_us - started_us` is the compute and the
send, and `departure_us - arrival_us` is the stage's whole residence. Values from two stages are on two clocks and
are never subtracted from each other. The round breakdown derives the transfer time as the round time minus the
residences.
"""

from pluralis.contracts.scalars import Clock32, Contract


class StageStamp(Contract, frozen=True, kw_only=True):
    """One stage's stamp, in microseconds on its own monotonic clock (low 32 bits): `arrival_us` when the frame reached
    the stage, `started_us` when the worker began the frame's compute, `departure_us` when the stage sent its
    output."""

    arrival_us: Clock32
    started_us: Clock32
    departure_us: Clock32
