"""The reference drivers the ring lane grades the model plugins against, and the comparisons they share.

A driver runs a model's own published code, vendored byte for byte under `tools/testing/vendor/`, on the plugin's
weights (`deepseek_v4`). `first_difference` compares two tensors by their raw bits, so 0.0 and -0.0 differ, and when
they differ it names how many elements do, the first of them and the largest gap, which is where a port error starts.
`gate_measures` measures two tensors for the kernel gate, the phase-4 plan's qualification bar (row 2) that QKERNEL-1
holds a kernel to, a relative error of at most REL_ERR_MAX and a cosine of at least COSINE_MIN. Under the exactness
policy the same gate holds two schedules of one computation, a prompt in pieces against the prompt in one call, whose
sums may run in another order. `outside_gate` holds a tensor to it, `rows_outside_gate` holds each row to it, and
`logits_outside_gate` holds each row of logits to it and to the row's top-1 token. `outside_kernel_rule` holds rows to
the kernel check: each row's largest error against an fp64 oracle of the kernel's declared algorithm at most
KERNEL_RULE times the reference implementation's own on the same row, and with MARGIN-1's floor (MARGIN_FLOOR_ULPS)
where a caller asks for it; `outside_margins` holds each row to both, MARGIN-1 against the oracle and the gate against
the reference, which is how any two arms are compared. Where a configuration grows any rounding change past the gate,
rows go on record instead (`row_records`), and `rows_out_of_place` still holds each row nearer its own position's
expected row than any other's. `far_under_median` reads such a record of a stage's frames and names each frame whose
cosine falls far under the median of the stage's. `jump_without_flip` holds rows to the bug signature that sets a
stage's gap at real weights apart from batch variance: a row past a margin with no top-k flip of its routers (`Routes`,
`flips`) behind it.
"""

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, cast

import torch
from torch import Tensor

# why: an integer dtype of each element width, to compare raw bits rather than values
_BITS: Final = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
# why: the phase-4 plan's qualification bar (row 2), which takes the largest
# |actual - expected| over the largest |expected| and the cosine of the two in float64
REL_ERR_MAX: Final = 0.02
COSINE_MIN: Final = 0.9999
# why: the kernel check: a kernel's per-row error against an fp64 oracle of its declared algorithm is at most 4 times
# the reference implementation's own
KERNEL_RULE: Final = 4
# why: MARGIN-1 floors each of the two errors at 4 units in the last place of the output's dtype at the row's largest
# fp64 value, so roundings a few units apart pass
# units: ulps of the output's dtype
MARGIN_FLOOR_ULPS: Final = 4
# why: two logits can share a row's top value in the precision they were computed in, and a rounding of one unit in
# the last place of either then flips the top-1 token, so a token within two such units of the row's largest ties
TIE_ULPS: Final = 2
# why: logits are [positions, vocab]; a stage's streams and taps carry more dims
_LOGITS_RANK: Final = 2
# why: how many median absolute deviations of a stage's frame cosines a frame sits under their median before it is
# far. Over four checkpoint steps of V4 Flash's stages with no frame standing apart, 12,516 frames, the farthest sat
# 40.5 deviations under its stage's median and 10, 3 and 1 frames sat past 20, 30 and 40, about tenfold fewer every 20
# deviations, so 60 is past them by that fall; the two frames that stood apart in a step sat at 95.5 and 298.5
FAR_DEVIATIONS: Final = 60


def first_difference(actual: Tensor, expected: Tensor) -> str | None:
    """None when the two tensors have the same dtype, shape and bits; otherwise what differs, in one line."""
    if actual.dtype != expected.dtype:
        return f"dtype {actual.dtype} against {expected.dtype}"
    if actual.shape != expected.shape:
        return f"shape {tuple(actual.shape)} against {tuple(expected.shape)}"
    bits = _BITS[actual.element_size()]
    differs = actual.contiguous().view(bits) != expected.contiguous().view(bits)
    count = int(differs.sum().item())
    if count == 0:
        return None
    first_index = differs.nonzero()[0]
    where = tuple(int(first_index[dim].item()) for dim in range(first_index.numel()))
    gap = float((actual.double() - expected.double()).abs().max().item())
    first = f"{actual[where].item()!r} against {expected[where].item()!r}"
    return f"{count} of {differs.numel()} elements differ; the first at {where}: {first}; the largest gap {gap:.3e}"


def gate_measures(actual: Tensor, expected: Tensor) -> tuple[bool, float, float]:
    """Exactness by raw bits, then the largest |actual - expected| over the largest |expected| and the cosine, both in
    float64; a non-finite value on either side adds a whole unit to the error."""
    exact = first_difference(actual, expected) is None
    a, b = actual.double().flatten(), expected.double().flatten()
    finite = torch.isfinite(a) & torch.isfinite(b)
    scale = float(b[finite].abs().max()) if bool(finite.any()) else 0.0
    gap = float((a[finite] - b[finite]).abs().max()) if bool(finite.any()) else 0.0
    error = (gap / scale if scale > 0 else float(not exact)) + float(not bool(finite.all()))
    x, y = a[finite], b[finite]
    norms = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    # why: torch's cosine_similarity floors the norms' product at 1e-8, which reads two equal tensors of small norm as
    # far apart, so the cosine is the plain quotient in float64
    cosine = float((x * y).sum()) / norms if norms > 0 else float(exact)
    return exact, error, cosine


def outside_gate(actual: Tensor, expected: Tensor) -> str | None:
    """None when the two tensors have the same dtype and shape and `actual` is within the kernel gate of `expected`;
    otherwise what is outside it, in one line."""
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        return first_difference(actual, expected)
    exact, error, cosine = gate_measures(actual, expected)
    if exact or (error <= REL_ERR_MAX and cosine >= COSINE_MIN):
        return None
    return f"relative error {error:.3e} (at most {REL_ERR_MAX}), cosine {cosine:.6f} (at least {COSINE_MIN})"


def logits_outside_gate(actual: Tensor, expected: Tensor, *, precision: torch.dtype) -> str | None:
    """None when the logits `actual` [n, vocab] have the dtype and shape of `expected` and each row is within the
    kernel gate of the same row of `expected` and picks its top-1 token; otherwise how many rows are not and the first
    of them, in one line. Each row is held on its own, so a defect in a few rows can't hide in the cosine of all of
    them. A token whose logit in the row of `expected` is within TIE_ULPS units in the last place of the row's largest
    counts as its top-1 token, because two logits can share a row's top value and a rounding of one unit in the last
    place would then flip the token. The unit is that of `precision`, the dtype the logits were computed in, which can
    be narrower than the dtype they are stored in (an output head that projects in bf16 and returns fp32)."""
    return _rows_outside(actual, expected, lambda got, want: _row_outside_gate(got, want, precision))


def rows_outside_gate(actual: Tensor, expected: Tensor) -> str | None:
    """None when `actual` [n, ...] has the dtype and shape of `expected` and each of its rows is within the kernel gate
    of the same row of `expected`; otherwise how many rows are not and the first of them, in one line. Each row is held
    on its own, so a defect in a few rows can't hide in the error and cosine of all of them."""
    return _rows_outside(actual, expected, outside_gate)


def _rows_outside(actual: Tensor, expected: Tensor, row_outside: Callable[[Tensor, Tensor], str | None]) -> str | None:
    """The first difference of dtype or shape, or how many rows `row_outside` refuses and the first of them."""
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        return first_difference(actual, expected)
    outside = [
        (row, reason)
        for row, (got, want) in enumerate(zip(actual, expected, strict=True))
        if (reason := row_outside(got, want)) is not None
    ]
    if not outside:
        return None
    row, reason = outside[0]
    return f"{len(outside)} of {len(actual)} rows outside the gate; the first, row {row}: {reason}"


def row_records(found: Tensor, expected: Tensor) -> list[dict[str, object]]:
    """Each row of `found` against the same row of `expected`, as a record keeps it: the largest relative error and
    the cosine (`gate_measures`), and on logits [n, vocab] whether the row keeps the top-1 token."""
    records: list[dict[str, object]] = []
    for got, want in zip(found, expected, strict=True):
        _, error, cosine = gate_measures(got, want)
        record: dict[str, object] = {"rel_err": error, "cosine": cosine}
        if found.dim() == _LOGITS_RANK:
            record["top1_kept"] = int(got.argmax()) == int(want.argmax())
        records.append(record)
    return records


def worst_rows(found: Tensor, expected: Tensor) -> tuple[float, float]:
    """The largest relative error and the least cosine over the rows of `found` [n, ...] against the same rows of
    `expected`, each row measured as `row_records` measures it, for a record that keeps two arms' gap as a number."""
    measures = [gate_measures(got, want)[1:] for got, want in zip(found, expected, strict=True)]
    return max(error for error, _ in measures), min(cosine for _, cosine in measures)


def rows_out_of_place(found: Tensor, expected: Tensor) -> str | None:
    """None when `found` [n, ...] has the dtype and shape of `expected` and each of its rows points the way of the row
    of `expected` at its own index (a positive cosine) and is nearer it by cosine than any other row of `expected`;
    otherwise the first difference of dtype or shape, or how many rows are out of place and the first of them, in one
    line. Rounding moves a row a little, while a row computed from another position's state, or written over, can
    land nearer another row or none; a row whose cosine is not a number is out of place, and so is a negated row, which
    the other rows alone would let through in a call of one row."""
    if found.dtype != expected.dtype or found.shape != expected.shape:
        return first_difference(found, expected)
    flat_found, flat_expected = found.double().flatten(1), expected.double().flatten(1)
    unit_found = flat_found / flat_found.square().sum(dim=1, keepdim=True).sqrt()
    unit_expected = flat_expected / flat_expected.square().sum(dim=1, keepdim=True).sqrt()
    cosines = unit_found @ unit_expected.transpose(0, 1)
    own = cosines.diagonal().clone()
    others = cosines.fill_diagonal_(-math.inf).amax(dim=1)
    misplaced = (~((own > others) & (own > 0))).nonzero().flatten()
    if misplaced.numel() == 0:
        return None
    row = int(misplaced[0])
    return (
        f"{misplaced.numel()} of {len(found)} rows out of place, nearer another row of the expected than their own or "
        f"pointing away from it; the first, row "
        f"{row}: cosine {float(own[row]):.6f} to its own, {float(others[row]):.6f} to another"
    )


def _row_outside_gate(got: Tensor, want: Tensor, precision: torch.dtype) -> str | None:
    """None when the logits row `got` is within the kernel gate of `want` and its top-1 token is `want`'s or ties with
    it, within TIE_ULPS units in the last place of `want`'s largest logit in `precision`; otherwise why not. The reach
    depends on that logit alone, so a large logit elsewhere in the row widens no tie."""
    reason = outside_gate(got, want)
    if reason is not None:
        return reason
    token = int(got.argmax())
    top = float(want.max())
    reach = TIE_ULPS * _spacing(top, precision)
    if float(want[token]) >= top - reach:
        return None
    return f"top-1 token {token} against {int(want.argmax())}"


def _spacing(value: float, precision: torch.dtype) -> float:
    """The gap between consecutive numbers of the floating-point `precision` around the finite `value`: its unit in
    the last place, 2**-7 for a bf16 value in [1, 2). Below the smallest normal number, zero included, the gap is the
    smallest subnormal's, as the format spaces its subnormals evenly."""
    info = torch.finfo(precision)
    subnormal = info.smallest_normal * info.eps
    if abs(value) < info.smallest_normal:
        return subnormal
    _, exponent = math.frexp(value)
    return math.ldexp(info.eps, exponent - 1)


def outside_kernel_rule(actual: Tensor, reference: Tensor, oracle: Tensor, *, floor_ulps: int = 0) -> str | None:
    """None when each row of `actual` [n, ...] has a largest |actual - oracle| of at most KERNEL_RULE times the same
    row's largest |reference - oracle|, `oracle` being the declared algorithm in float64 on the same inputs and
    `reference` the reference implementation's result on them; otherwise how many rows are not and the first of them,
    in one line. With `floor_ulps`, MARGIN-1's floor (MARGIN_FLOOR_ULPS), each of the two errors is first raised to at
    least that many units in the last place of `actual`'s dtype at the row's largest |oracle|, so a row the reference
    gets exactly still allows a rounding. A row with a value that is not finite in any of the three is past the rule
    at any floor: with a floor, an infinite oracle value would otherwise raise the floor, and both errors with it, to
    infinity (with none, the floor and both errors are not a number), and an infinite reference value would make its
    own error infinite, so any finite row would sit within 4 times it."""
    if actual.shape != reference.shape or actual.shape != oracle.shape:
        return f"shapes {tuple(actual.shape)}, {tuple(reference.shape)} and {tuple(oracle.shape)} differ"
    truth, mine, theirs = (each.double().flatten(1) for each in (oracle, actual, reference))
    finite = torch.stack([torch.isfinite(each).all(dim=1) for each in (truth, mine, theirs)]).all(dim=0)
    floor = floor_ulps * torch.finfo(actual.dtype).eps * truth.abs().amax(dim=1)
    error = torch.maximum((mine - truth).abs().amax(dim=1), floor)
    own = torch.maximum((theirs - truth).abs().amax(dim=1), floor)
    past = (~(finite & (error <= KERNEL_RULE * own))).nonzero().flatten()
    if past.numel() == 0:
        return None
    row = int(past[0])
    detail = f"{float(error[row]):.3e} against {float(own[row]):.3e}" if finite[row] else "a value that is not finite"
    return (
        f"{past.numel()} of {len(actual)} rows past {KERNEL_RULE} times the reference's error; the first, row {row}: "
        f"{detail}"
    )


def outside_margins(actual: Tensor, reference: Tensor, oracle: Tensor) -> str | None:
    """None when `actual` [n, ...] is within MARGIN-1 of `oracle`, the declared algorithm in float64 on the same
    inputs, row by row (`outside_kernel_rule` at MARGIN_FLOOR_ULPS), and each of its rows within KERNEL-1's gate of the
    same row of `reference`, the reference implementation's result, with its dtype and shape (`rows_outside_gate`);
    otherwise the first reason, in one line. It is how two arms are compared, since kernels run batched: each against
    the oracle, never against the other by tokens or bits. No top-1 token is compared: with each logit within its bar
    of the oracle's and the reference's within its own error, the two top-1 tokens can differ only where the
    reference's top two sit within twice the sum of the two, which is a near tie, not a defect."""
    return outside_kernel_rule(actual, reference, oracle, floor_ulps=MARGIN_FLOOR_ULPS) or rows_outside_gate(
        actual, reference
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class FarFrames:
    """A stage's frames as `far_under_median` reads them: the median of their cosines, the median absolute deviation
    of the cosines from it, the distance under the median past which a frame is far, and the indices of the frames
    past it, in order."""

    median: float
    deviation: float
    distance: float
    frames: tuple[int, ...]


def far_under_median(cosines: Sequence[float]) -> FarFrames:
    """The frames of one stage's record whose cosine against the reference falls more than FAR_DEVIATIONS median
    absolute deviations of `cosines` under their median, a one-sided Hampel identifier, over finite cosines, as
    `gate_measures` gives them. A full verify frame's kernels round by its row count, so a stage's cosines spread
    around their median, by twenty times more on one stage than on another; a frame that reads a wrong lane, slot or
    state, which a kernel's own check can't see, falls far under the rest. The median and the deviation are the stage's
    own, so the distance follows its spread. A fault that lowers many of a stage's frames widens the deviation with
    them and can leave none named, on the recorded stages once it lowers a quarter to a half of them; the median and
    the deviation the record keeps show it then. A stage more than half of whose cosines are equal has a deviation of
    0, and every frame under the median is named."""
    median = statistics.median(cosines)
    deviation = statistics.median(abs(cosine - median) for cosine in cosines)
    distance = FAR_DEVIATIONS * deviation
    far = tuple(index for index, cosine in enumerate(cosines) if median - cosine > distance)
    return FarFrames(median=median, deviation=deviation, distance=distance, frames=far)


@dataclass(frozen=True, slots=True, kw_only=True)
class Routes:
    """One sequence's top-k routing over a model's routed layers in order: `experts` [positions, layers, k], each
    router's chosen experts in ascending order, so two choices compare as sets, and `inputs` [positions, layers, dim],
    each router's input in float32."""

    experts: Tensor
    inputs: Tensor


def flips(found: Routes, expected: Routes, positions: int) -> list[tuple[int, int]]:
    """The position and routed layer of each router whose experts differ between the two routes over their first
    `positions` positions, by position and then layer."""
    differ = (found.experts[:positions] != expected.experts[:positions]).any(dim=-1)
    pairs = cast("list[list[int]]", differ.nonzero().cpu().numpy().tolist())
    return [(position, layer) for position, layer in pairs]


def jump_without_flip(
    found: Tensor,
    expected: Tensor,
    found_routes: Routes,
    expected_routes: Routes,
    *,
    first: int,
    rel_err_max: float,
    cosine_min: float,
) -> str | None:
    """None when each row of `found` [n, vocab], at positions `first` to `first + n - 1`, sits within a relative error
    of `rel_err_max` and a cosine of `cosine_min` of its row of `expected` (`gate_measures`) or has a flip behind it,
    and the first flip comes from rounding; otherwise the row or the flip that doesn't, in one line. A flip is a routed
    layer at the row's position or an earlier one whose experts differ between the two routes, since an earlier flip
    reaches later rows through the attention cache. A row's result may depend on how many rows a call holds, and where
    that rounding breaks a near tie between two experts the row jumps, which is batch variance. A jump with no flip
    behind it is a bug's signature. So is a first flip whose router inputs sit past the same margin, which rounding
    doesn't reach, so another token or state flipped it. The routes must cover every position up to the last row's."""
    positions = first + len(found)
    covered = min(len(found_routes.experts), len(expected_routes.experts))
    if covered < positions:
        return f"the routes cover {covered} positions, short of the rows' {positions}"
    behind = flips(found_routes, expected_routes, positions)
    first_flip = behind[0][0] if behind else positions
    for offset, (got, want) in enumerate(zip(found, expected, strict=True)):
        _, error, cosine = gate_measures(got, want)
        if first + offset < first_flip and not (error <= rel_err_max and cosine >= cosine_min):
            return (
                f"row {offset}, position {first + offset}, past the margin with no flip at or before it: a relative "
                f"error of {error:.3e} and a cosine of {cosine:.6f}"
            )
    if behind:
        position, layer = behind[0]
        _, error, cosine = gate_measures(found_routes.inputs[position, layer], expected_routes.inputs[position, layer])
        if not (error <= rel_err_max and cosine >= cosine_min):
            return (
                f"the first flip, routed layer {layer} at position {position}, has router inputs past the margin: a "
                f"relative error of {error:.3e} and a cosine of {cosine:.6f}"
            )
    return None
