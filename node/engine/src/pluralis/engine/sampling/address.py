"""The draw address and the counter-based generator. Each random draw of the sampler is a pure function of its address.

A draw address names one use of randomness: the address version, the request's 64-bit seed, the namespace (the
generation number within the session, 1 for its first), the absolute position of the token the draw decides, the
branch (the position of the newest committed token when the draw is made), the role (proposal, acceptance, residual
or bonus) and an index (0 for every draw today). `draw` maps the address to 64 bits and keeps no state, so a retry or
a resume that repeats an address repeats its draw, and a rejection leaves no generator state to restore (Salmon et al.
2011, counter-based generators). The chain starts from the seed and folds in each later field, in the order of the
dataclass, by xor and one SplitMix64 step (Steele, Lea and Flood 2014, with the constants of Vigna's `splitmix64.c`),
every operation modulo 2^64. Each step is a bijection on 64-bit values, so two addresses that differ in one field
never share a draw, and any two different addresses share one with a chance near 2^-64, as for any 64-bit hash. A
decision compares against the draw's top 53 bits, or that integer times 2^-53, which float64 holds exactly.

The sampler's exactness needs more than that: draws at different addresses must behave as independent uniforms,
the standard assumption of a counter-based generator, which this chain takes from SplitMix64's mixer. The test
lanes do not check it. PractRand 0.96 (`stdin64 -tf 2`) found no anomaly in the draws of the sampler's address
patterns, the round pattern to 1 TB and three seed patterns to 256 GB each, while the same chain with half of
SplitMix64's mixer fails within 2 MB.

`draw_each` runs the same chain over int64 tensors, each element holding a 64-bit word's bits, so the tail's device
makes a session's draws without the host. Int64 addition and multiplication wrap modulo 2^64 as the chain's do, and a
logical right shift is the arithmetic one with the sign's copies masked off, as DeepInfer's `urshift` emulates it. The
seed, the version and the namespace are the same for every draw of a session, so their two steps run once on the host
and the device runs the last four.

Precedent: DeepInfer's `random_sampling_ref` hashes the request's seed and `3 * position + role` with the same
SplitMix64 step (`deepinfer/model_executor/layers/tilelang_ops/random_sampling.py:58-84`, Apache-2.0). Kept: the step
and the stateless address. Left out: its arithmetic packing (the role inside `3 * position + role`, the drafter's
namespace as an offset of 1,000,000,007 added to the seed, a verify row's step as a multiple of 10,000,019 added to the
position), under which two different uses can meet at one counter value; here every field passes its own mixing step.
Added: the version, the namespace and the branch. Without the branch, a position drafted again after a rejection
would reuse the uniform of its earlier draft under a different proposal law.
"""

from dataclasses import dataclass, fields
from enum import IntEnum
from typing import Final

from torch import Tensor

# why: the version is folded into every draw, so a change to the chain, a constant or a role value is a new version
ADDRESS_VERSION: Final = 1

_MASK: Final = (1 << 64) - 1
# units: the SplitMix64 constants of Vigna's splitmix64.c: the golden-ratio increment and the two multipliers
_GAMMA: Final = 0x9E3779B97F4A7C15
_MULTIPLIER_1: Final = 0xBF58476D1CE4E5B9
_MULTIPLIER_2: Final = 0x94D049BB133111EB
_FRACTION_BITS: Final = 53
# units: 2^-53, the spacing of the uniforms; a 53-bit integer times it is exact in float64
_UNIT: Final = 2.0**-_FRACTION_BITS


class Role(IntEnum):
    """What a draw decides. The values enter the chain, so they are part of the address version."""

    PROPOSAL = 1
    ACCEPTANCE = 2
    RESIDUAL = 3
    BONUS = 4


class AddressFieldError(ValueError):
    """A draw address field that is not an integer in [0, 2^64). A wider value would alias another address after the
    modulo, and a float or a bool is no integer the chain folds in."""

    def __init__(self, name: str, value: object) -> None:
        super().__init__(f"draw address field {name} = {value} is not an integer in [0, 2^64)")


@dataclass(frozen=True, slots=True, kw_only=True)
class DrawAddress:
    """One use of randomness. Every field is an integer in [0, 2^64), checked at construction.

    `position` is the absolute position of the token the draw decides and `branch` the position of the newest committed
    token when the draw is made; the tail draws a round's acceptance and residual at (n + j, n), its bonus at
    (n + K' + 1, n) and the next block's proposals at (n' + j, n').
    """

    version: int
    seed: int
    namespace: int
    position: int
    branch: int
    role: Role
    index: int

    def __post_init__(self) -> None:
        for field in fields(self):
            value: object = getattr(self, field.name)
            # why: a bool is an int to Python and a whole float passes the range check, but neither is an address
            # field; the chain would read True as 1 and fail on a float's xor at the draw instead of here
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _MASK:
                raise AddressFieldError(field.name, value)


def _mix(value: int) -> int:
    """One SplitMix64 step. It adds the golden-ratio increment, runs two xor-shift-multiply rounds, then a final
    xor-shift."""
    z = (value + _GAMMA) & _MASK
    z = ((z ^ (z >> 30)) * _MULTIPLIER_1) & _MASK
    z = ((z ^ (z >> 27)) * _MULTIPLIER_2) & _MASK
    return z ^ (z >> 31)


def draw(address: DrawAddress) -> int:
    """The 64-bit draw at `address`. The chain starts from the seed, then folds in the version, namespace, position,
    branch, role and index, each by xor and one SplitMix64 step."""
    value = address.seed
    for part in (address.version, address.namespace, address.position, address.branch, address.role, address.index):
        value = _mix(value ^ part)
    return value


def top53(value: int) -> int:
    """The top 53 bits of a 64-bit draw, an integer in [0, 2^53)."""
    return value >> (64 - _FRACTION_BITS)


def uniform(value: int) -> float:
    """The uniform of a 64-bit draw, top53 x 2^-53, in [0, 1) and exact in float64."""
    return top53(value) * _UNIT


def _word(value: int) -> int:
    """A value in [0, 2^64) as the int64 with the same 64 bits."""
    return value - (1 << 64) if value >= 1 << 63 else value


def _shift_right(words: Tensor, bits: int) -> Tensor:
    """The logical right shift of int64 tensors read as 64-bit words."""
    return (words >> bits) & ((1 << (64 - bits)) - 1)


def _mix_each(words: Tensor) -> Tensor:
    """`_mix` on int64 tensors holding 64-bit words."""
    z = words + _word(_GAMMA)
    z = (z ^ _shift_right(z, 30)) * _word(_MULTIPLIER_1)
    z = (z ^ _shift_right(z, 27)) * _word(_MULTIPLIER_2)
    return z ^ _shift_right(z, 31)


def draw_each(
    *,
    seed: int,
    namespace: int,
    position: Tensor,
    branch: Tensor,
    role: Tensor,
    version: int = ADDRESS_VERSION,
    index: int = 0,
) -> Tensor:
    """`draw` at every address whose position, branch and role are the elements of the int64 tensors `position`,
    `branch` and `role`, broadcast together, with the other fields shared, as int64 holding each draw's 64 bits, on
    the tensors' device. The shared fields are checked as `DrawAddress` checks them; the tensors hold int64 words."""
    head = chain_head(seed=seed, namespace=namespace, version=version, index=index)
    return draw_after(head, position=position, branch=branch, role=role, index=index)


def chain_head(*, seed: int, namespace: int, version: int = ADDRESS_VERSION, index: int = 0) -> int:
    """The chain's word after its seed, version and namespace, as the int64 with the same 64 bits, for `draw_after`.
    The fields are checked as `DrawAddress` checks them."""
    DrawAddress(version=version, seed=seed, namespace=namespace, position=0, branch=0, role=Role.PROPOSAL, index=index)
    return _word(_mix(_mix(seed ^ version) ^ namespace))


def draw_after(head: int | Tensor, *, position: Tensor, branch: Tensor, role: Tensor, index: int = 0) -> Tensor:
    """`draw_each` from the chain's `head`, an int64 or an int64 [] tensor on the tensors' device."""
    words = _mix_each(position ^ head)
    for part in (branch, role):
        words = _mix_each(words ^ part)
    return _mix_each(words ^ _word(index))


def top53_each(words: Tensor) -> Tensor:
    """`top53` of int64 tensors holding 64-bit draws, int64 in [0, 2^53)."""
    return _shift_right(words, 64 - _FRACTION_BITS)
