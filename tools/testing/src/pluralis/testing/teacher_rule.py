"""The validation rule's verdict on one teacher-forced cell: the model check (X4, P4, any teacher-forced cell against
the reference) and the identity check (X1). `pluralis.testing.teacher` measures the cell and its records give the floor
and δ; this module holds the rule's own values and its verdict."""

import math
from typing import TYPE_CHECKING, Final

import msgspec

from pluralis.engine.config import Sourced
from pluralis.testing.teacher_records import Floor

if TYPE_CHECKING:
    from pluralis.testing.teacher import Statistics

FLOOR_MULTIPLE: Final = Sourced(
    value=3,
    source="a model check "
    "holds the KL median, KL p99 and mean |dNLL| each to three times the noise floor's, frozen before the run, the "
    "room above two valid runs of the reference that a comparison with our own ring gets",
)
# why: the statistics the model check holds to a multiple of the floor's, each a field of Statistics and of Floor
FLOOR_STATISTICS: Final = ("kl_median", "kl_p99", "nll_mean_absolute_difference")


class Verdict(msgspec.Struct, frozen=True, kw_only=True):
    """The rule for one cell: its check, `model` or `identity`; the floor's multiple and the bounds it set on the KL
    median, the KL p99 and the mean |dNLL|, each None in an identity check, which holds none; and the criteria the
    cell failed."""

    check: str
    failures: tuple[str, ...]
    multiple: float | None = None
    kl_median: float | None = None
    kl_p99: float | None = None
    nll_mean_absolute_difference: float | None = None


def verdict(cell: "Statistics", floor: Floor | None, multiple: float = FLOOR_MULTIPLE.value) -> Verdict:
    """The rule for `cell`: no decisive disagreement, a count of None failing, no row with a NaN or an infinity the
    other side doesn't hold, and finite KL and |dNLL| statistics; with a `floor`, the model check, also its KL median,
    KL p99 and mean |dNLL| each at most `multiple` times the floor's; without one, the identity check."""
    failures = [] if cell.decisive_disagreements == 0 else ["decisive_disagreements"]
    if cell.non_finite_rows:
        failures.append("non_finite_rows")
    if not all(math.isfinite(getattr(cell, name)) for name in FLOOR_STATISTICS):
        failures.append("non_finite_statistics")
    if floor is None:
        return Verdict(check="identity", failures=tuple(failures))
    bounds = {name: multiple * getattr(floor, name) for name in FLOOR_STATISTICS}
    failures += [name for name, bound in bounds.items() if not getattr(cell, name) <= bound]
    return Verdict(
        check="model",
        multiple=multiple,
        kl_median=bounds["kl_median"],
        kl_p99=bounds["kl_p99"],
        nll_mean_absolute_difference=bounds["nll_mean_absolute_difference"],
        failures=tuple(failures),
    )
