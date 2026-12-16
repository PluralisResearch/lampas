"""The scalar types every contract shares, each with its range, so a decoder refuses a value outside it by name.

`Contract` is the base of every struct. It makes each struct frozen and keyword-only, and it refuses unknown fields.
Every field is required, because a canonical document states every value. A default would let a decoder fill in what
the sender never said.
"""

from typing import Annotated

import msgspec

from pluralis.contracts.limits import CLOCK32_MAX, SAFE_INTEGER_MAX


class Contract(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The base of every contract struct. It is immutable, keyword-only, and refuses unknown fields."""


# why: counters start at 1, so 0 can never pass as a real epoch, token or plan id (security-review S5)
Counter = Annotated[
    int,
    msgspec.Meta(
        ge=1,
        le=SAFE_INTEGER_MAX,
        description="an increasing number that starts at 1; 0 is refused, since a zero counter admits everything",
    ),
]
Position = Annotated[int, msgspec.Meta(ge=0, le=SAFE_INTEGER_MAX, description="a token position, counted from 0")]
Clock32 = Annotated[
    int,
    msgspec.Meta(
        ge=0,
        le=CLOCK32_MAX,
        description="the low 32 bits of a monotonic clock in microseconds, on the clock of the stage that wrote it",
    ),
]
# why: every pattern ends with (?!\n)$ rather than $ alone. Python's $ also matches before a final newline, so "s-1\n"
# would pass. \Z refuses it in Python, but ECMA-262, the dialect of JSON Schema and of a TypeScript validator, refuses
# \Z under the u flag and reads it as a literal Z without it. The lookahead marks the true end in both.
Identifier = Annotated[
    str,
    msgspec.Meta(
        pattern=r"^[A-Za-z0-9_-]{1,64}(?!\n)$",
        description="an opaque name of 1 to 64 ASCII letters, digits, underscores or hyphens",
    ),
]
Version = Annotated[int, msgspec.Meta(ge=1, le=SAFE_INTEGER_MAX, description="the contract's version; 1 today")]
