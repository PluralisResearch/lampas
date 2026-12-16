"""The teacher-forced comparison's frozen records, each written once and never overwritten (`freeze`): the noise floor,
the reference against its held-out run, and the two calibrations, one for each check of the validation rule.

- `Floor`: the floor's KL median and p99, mean |dNLL|, top-1 agreement and largest logit difference's 99.9th
  percentile, which the model check's bounds multiply.
- `Calibration`: the identity check's δ for the both-rows near-tie rule, the top-two gap's change between two valid
  runs at a quantile.
- `ModelCalibration`: the model check's δ, a margin times the largest of the smaller top-two gaps at the flips of two
  valid runs, so a flip is decisive only when both rows clear it. The margin is chosen by whoever freezes the record
  and stays in it, so no code holds it.

`pluralis.testing.teacher` computes each record and reads it back for the rows it may judge."""

import math
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal

import msgspec

from pluralis.cli.workload import PromptDigest

if TYPE_CHECKING:
    from pluralis.testing.teacher import Rows

# why: the floor's layout is unchanged since its first freeze; the calibration's 2 is δ from the top-two gap's change,
# so a record of 1, δ from the largest logit difference, is refused; the model calibration's first layout is 1
FLOOR_VERSION: Final = 1
CALIBRATION_VERSION: Final = 2
MODEL_CALIBRATION_VERSION: Final = 1

type Positive = Annotated[int, msgspec.Meta(ge=1)]
type Nonnegative = Annotated[float, msgspec.Meta(ge=0)]
type Prompts = Annotated[tuple[PromptDigest, ...], msgspec.Meta(min_length=1)]
type Instant = Annotated[datetime, msgspec.Meta(tz=True)]


class RecordError(ValueError):
    """A frozen record, a calibration or a floor, that may not judge the rows it was asked to."""

    def __init__(self, path: Path, why: str) -> None:
        super().__init__(f"{path}: {why}")


class Calibration(msgspec.Struct, frozen=True, kw_only=True):
    """The identity check's frozen allowance: δ in logits, the top-two gap's change at `quantile` between two valid
    runs, the positions it came from, the calibration prompts by digest, and when it was frozen."""

    version: int
    delta: Nonnegative
    quantile: Annotated[float, msgspec.Meta(gt=0, le=1)]
    positions: Positive
    prompts: Prompts
    frozen_at: Instant


class ModelCalibration(msgspec.Struct, frozen=True, kw_only=True):
    """The model check's frozen allowance: δ in logits, `margin` times `smaller_gap`, the largest of the smaller
    top-two gaps at the `flips` of two valid runs (0 with none), from their `positions` over the calibration prompts by
    digest, and when it was frozen. `check` names the check it serves, so an identity record is refused for it."""

    version: int
    check: Literal["model"]
    delta: Nonnegative
    margin: Annotated[float, msgspec.Meta(gt=0)]
    smaller_gap: Nonnegative
    flips: Annotated[int, msgspec.Meta(ge=0)]
    positions: Positive
    prompts: Prompts
    frozen_at: Instant


class Floor(msgspec.Struct, frozen=True, kw_only=True):
    """The frozen noise floor, the reference against its held-out run: its KL median and p99 and its mean |dNLL| in
    nats, its top-1 agreement, the 99.9th percentile of a position's largest absolute logit difference, the positions
    and prompts it came from, and when it was frozen."""

    version: int
    kl_median: Nonnegative
    kl_p99: Nonnegative
    nll_mean_absolute_difference: Nonnegative
    top1_agreement: Nonnegative
    logit_difference_p999: Nonnegative
    positions: Positive
    prompts: Prompts
    frozen_at: Instant


VERSIONS: Final[dict[type, int]] = {
    Calibration: CALIBRATION_VERSION,
    ModelCalibration: MODEL_CALIBRATION_VERSION,
    Floor: FLOOR_VERSION,
}


def freeze[R: (Calibration, ModelCalibration, Floor)](record: R, out: Path) -> R:
    """Write `record` to `out`, a file that must not exist yet (`FileExistsError`), so a frozen record is never
    overwritten."""
    with out.open("xb") as handle:
        handle.write(msgspec.json.encode(record))
    return record


def read_record[R: (Calibration, ModelCalibration, Floor)](
    path: Path, kind: type[R], judged: "Rows", since: datetime | None = None
) -> R:
    """The frozen record of `kind` at `path`, to judge `judged`. msgspec refuses a count or a statistic out of range,
    naming the field, and `RecordError` another version, a statistic that isn't finite, prompts that include any the
    judged rows hold, and a record frozen at or after the judged run began: the judged file's opening, or `since`
    when that is earlier."""
    record = msgspec.json.decode(path.read_bytes(), type=kind)
    version = VERSIONS[kind]
    if record.version != version:
        raise RecordError(path, f"version {record.version}, and this reader reads {version}")
    values = [value for value in msgspec.structs.asdict(record).values() if isinstance(value, float)]
    if not all(map(math.isfinite, values)):
        raise RecordError(path, "a statistic that isn't finite")
    shared = set(record.prompts) & {bytes(prompt).hex() for prompt in judged.table["prompt"]}
    if shared:
        raise RecordError(path, f"its prompts include {len(shared)} of the judged rows' prompts")
    began = judged.header.opened_at if since is None else min(since, judged.header.opened_at)
    if record.frozen_at >= began:
        raise RecordError(path, f"frozen at {record.frozen_at}, not before the judged run began at {began}")
    return record
