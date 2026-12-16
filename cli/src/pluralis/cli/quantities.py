"""The money and time quantities the operator commands take, `box`'s `--hours` and `--max-usd` and
`tools/fetch-checkpoint`'s `--deadline-s`, and the rules that hold them. Each bounds a safety rule (a spend ceiling, a
run's deadline, a fetch's deadline), and a value of zero, below zero, not a number or infinite switches that rule off
instead: zero hours drops the hourly price from the spend ceiling, a negative one lets a dearer offer pass, and an
infinite ceiling or deadline bounds nothing. So every such quantity is a finite number above zero, refused at parse by
`positive_finite` and by any rule built from one through `is_positive_finite`.

The counts the commands take (connects, frames, candidates) each have a floor below which their rule cannot work, no
connect to time or too few frames for a window's summary, so each is an integer at or above its floor, refused at parse
by the type `at_least` makes. A memory size in GiB, `box`'s `--measure-headroom-gib`, is a finite number above zero
too, taken as whole bytes by `gib_bytes`.
"""

import argparse
import math
import sys
from collections.abc import Callable
from typing import Final

GIB: Final = 2**30
# units: hours. A box with a GPU is rented or extended at most MAX_HOURS at a time, since a kept box serves one working
# session and a lane's run takes under an hour, so a longer --hours is a slip, and every deadline then stays a time the
# box's shell can count down to
MAX_HOURS: Final = 24.0
# units: hours. A GCP box with no GPU, a hook box among them, runs at most MAX_CPU_HOURS, 7 days: it serves every
# commit's hooks rather than one session, and its guard is set once at rent and can't move, so a shorter cap would
# replace the pool daily
MAX_CPU_HOURS: Final = 7 * 24.0


def is_positive_finite(value: float) -> bool:
    """Whether `value` is a finite number above zero, the only values a money or time bound may take."""
    return math.isfinite(value) and value > 0


def at_least(floor: int, *, ceiling: int | None = None) -> Callable[[str], int]:
    """A count's argparse type: an integer at or above `floor`, and at or below `ceiling` when one is given, refused
    at parse otherwise. Text that is not an integer raises the ValueError argparse reports as an invalid count."""

    def count(text: str) -> int:
        value = int(text)
        if value < floor:
            message = f"{text!r} is under {floor}, the fewest this count allows"
            raise argparse.ArgumentTypeError(message)
        if ceiling is not None and value > ceiling:
            message = f"{text!r} is over {ceiling}, the most this count allows"
            raise argparse.ArgumentTypeError(message)
        return value

    return count


def positive_finite(text: str) -> float:
    """A money or time argument as argparse's type: a finite number above zero, refused at parse otherwise. Text that
    is not a number raises the ValueError argparse reports as an invalid value."""
    value = float(text)
    if not is_positive_finite(value):
        message = f"{text!r} is not a finite number above zero, so it would switch its bound off"
        raise argparse.ArgumentTypeError(message)
    return value


def finite_at_least_zero(text: str) -> float:
    """A money argument that may be zero as argparse's type, such as the most an estimate takes off a bill: a finite
    number at or above zero, refused at parse otherwise. Text that is not a number raises the ValueError argparse
    reports as an invalid value."""
    value = float(text)
    if not (math.isfinite(value) and value >= 0):
        message = f"{text!r} is not a finite number at or above zero"
        raise argparse.ArgumentTypeError(message)
    return value


def fraction(text: str) -> float:
    """A share or score from 0 to 1 as argparse's type, such as a host's reliability floor, refused at parse otherwise.
    Text that is not a number raises the ValueError argparse reports as an invalid value."""
    value = float(text)
    if not 0.0 <= value <= 1.0:
        message = f"{text!r} is not a number from 0 to 1"
        raise argparse.ArgumentTypeError(message)
    return value


def gib_bytes(text: str) -> int:
    """A memory size in GiB as argparse's type, in whole bytes: a finite number above zero (`positive_finite`) whose
    bytes a float holds, refused at parse otherwise. A size of zero or below caps a memory test's allocator under the
    CUDA context, so every stage would be refused on a box already paid for, and past the largest float in bytes the
    conversion overflows."""
    gib = positive_finite(text)
    if gib > sys.float_info.max / GIB:
        message = f"{text!r} GiB is more bytes than a float holds"
        raise argparse.ArgumentTypeError(message)
    return math.ceil(gib * GIB)


def rental_hours(text: str) -> float:
    """The `--hours` of `extend`, `land` and `sweep`, which act on boxes with a GPU, as a finite number above 0
    (`positive_finite`) and at most MAX_HOURS, refused at parse otherwise, since a longer one would give the box a
    deadline its guard cannot count down to."""
    return hours_within(text, MAX_HOURS, "the longest a box with a GPU runs")


def any_rental_hours(text: str) -> float:
    """`run`'s and `keep`'s `--hours` as a finite number above 0 and at most MAX_CPU_HOURS, the longest any box runs,
    refused at parse otherwise; a box with a GPU is held to MAX_HOURS once its machine is known
    (`pluralis.testing.gpu_run_args.provider_refusal`)."""
    return hours_within(text, MAX_CPU_HOURS, "the longest any box runs, and only a GCP machine with no GPU")


def hours_within(text: str, longest: float, why: str) -> float:
    """`text` as a finite number of hours above 0 and at most `longest`, refused at parse otherwise with `why`, which
    names the boxes `longest` holds."""
    hours = positive_finite(text)
    if hours > longest:
        reason = f"{text!r} is more than {longest:g} hours, {why}; ask for {longest:g} or less"
        raise argparse.ArgumentTypeError(reason)
    return hours
