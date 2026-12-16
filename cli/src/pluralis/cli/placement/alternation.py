"""The alternating ring's exact choice, for the ring whose rate is reported (a seed's `--alternate`, which choose then
seats): a vast box between every two cloud boxes, the cloud seats filled from GCP before AWS, AWS only when vast and
GCP boxes can't fill the ring, and then the lowest lap.

No two cloud boxes are neighbours, so each cloud box sits between two vast boxes, and a ring is a cycle over its vast
boxes in which each step is a direct hop or a detour through one cloud box. A ring of n stages holding k cloud boxes
has n - 2k hops between two vast boxes, so the rule's order is lexicographic: the fewest AWS boxes, then the most cloud
boxes, which leaves one vast-to-vast hop in an odd ring and none in an even one when GCP has the boxes, then the lowest
lap. The compositions the candidates' sites can hold are tried in that order, and the first that holds a ring wins.

Each composition is solved exactly as a mixed-integer program over the steps, by HiGHS through `scipy.optimize.milp`.
A step from vast box u to vast box v is a direct hop or a detour u -> c -> v, and the hop into the head is the closing
one, priced as such, so a direct step may close the ring and a detour may carry the closing hop on either of its hops.
A vast box in the ring has one step in and one out, a cloud box serves at most one detour, one step carries the closing
hop, the ring holds the composition's counts and at most one box of a site, the body seat, when named, is in the ring
and neither its head nor its tail, and the head, when named, is the box the closing hop arrives at, so only a step
whose closing hop arrives there may carry it. Under a mean bar, the steps' summed round trip is at most the bar times
the ring's stages, so the ring that ranks first meets it. A solution may hold several cycles of vast boxes; each gets a
subtour cut over its vast boxes, which binds every detour between them whatever cloud box it takes, and the program is
solved again until one cycle remains. A ring holds no cycle shorter than itself, so no cut drops a ring, and the last
solve's optimum is the composition's.

Precedent: the plain choice (`placement.walk`), whose edge rules, networks, body seat and head this keeps; the
selective travelling salesman's generalised subtour cuts (Fischetti, Salazar-Gonzalez and Toth); and placement as a
travelling salesman over hop costs (Yuan et al.). Changed: one box a site, where the plain choice lets a host fill
places that aren't side by side; and a step here holds a cloud box's two hops together, so one cut over vast boxes
binds every cloud box at once. Left out: estimated round trips, since every hop is measured before the choice, as in
the plain one.
"""

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol, cast

import numpy as np
import numpy.typing as npt
from scipy.optimize import milp  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]  # why: scipy ships no type information

from pluralis.cli.aws import AWS
from pluralis.cli.provider import VAST

# why: milp's status for a proven optimum, and for a composition no ring can take; any other is HiGHS failing
OPTIMAL: Final = 0
INFEASIBLE: Final = 2
# why: a binary variable HiGHS returns past this is set; its integrality tolerance sits far below it
SET: Final = 0.5

type Hops = Mapping[tuple[str, str], float]


@dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """One vast-level step: from vast box `start` to vast box `end`, through cloud box `via` or direct, its hops' cost
    and summed round trip in ms, and when it carries the closing hop, the box that hop arrives at (`head`) and leaves
    (`tail`)."""

    start: str
    end: str
    via: str | None
    cost_ms: float
    rtt_ms: float
    head: str | None = None
    tail: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Composition:
    """A ring's boxes by kind: how many are cloud boxes, and how many of those are AWS's."""

    clouds: int
    aws: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Pool:
    """The candidates: the vast boxes, the cloud boxes, the AWS boxes among them, each box's site, the body seat, the
    box the ring must hold between its head and its tail, when one is named, and the head, the box the ring must start
    at, when one is named; each directed hop's round trip in ms, and the most the ring's mean hop may take."""

    vast: tuple[str, ...]
    clouds: tuple[str, ...]
    aws: frozenset[str]
    site_of: Mapping[str, str]
    body: str | None
    head: str | None = None
    round_trips: Hops
    mean_ms: float = math.inf

    def sites(self, boxes: Sequence[str]) -> int:
        """How many sites these boxes stand on."""
        return len({self.site_of.get(box, box) for box in boxes})


class _Solved(Protocol):
    """What milp returns, as read here: its status, its message and the variables' values."""

    status: int
    message: str
    x: npt.NDArray[np.float64] | None


def compositions(size: int, *, vast: int, gcp: int, aws: int) -> Iterator[Composition]:
    """Each composition a ring of `size` can take with no two cloud boxes neighbours, from this many sites of vast, GCP
    and AWS boxes, in the rule's order: the fewest AWS boxes, then the most cloud boxes."""
    for amazon in range(min(aws, size // 2) + 1):
        for clouds in range(size // 2, amazon - 1, -1):
            if clouds - amazon <= gcp and size - clouds <= vast:
                yield Composition(clouds=clouds, aws=amazon)


def vast_needed(size: int) -> int:
    """The fewest vast boxes a ring of `size` holds with no two cloud boxes neighbours, half of it rounded up."""
    return size - size // 2


def shortfall(providers: Mapping[str, str], site_of: Mapping[str, str], size: int) -> str | None:
    """Why no ring of `size` can take the rule, as a line the operator acts on, or None: the candidates (`providers`,
    each host's kind under the rule) stand on fewer vast sites than the ring's half, rounded up, which the cloud boxes
    between them need."""
    held = len({site_of.get(host, host) for host, provider in providers.items() if provider == VAST})
    if held >= (needed := vast_needed(size)):
        return None
    return (
        f"no {size}-stage ring seats a vast box between every two cloud boxes: it needs {needed} vast boxes on "
        f"distinct sites and the candidates stand on {held}; seed more vast candidates"
    )


def seed_refusal(*, vast: int, gcp: int, aws: int, size: int, spare: bool) -> str | None:
    """Why a seed for the rule's ring of `size` is refused before it rents, as a line the operator acts on, or None:
    its `vast` vast boxes can't seat the ring beside its `gcp` GCP and `aws` AWS boxes or, when it keeps a spare, the
    ring and one vast box more. The rule seats a vast box before an AWS box (`compositions`), so a ring that leaves a
    vast spare takes a vast box for every seat GCP can't fill, and AWS boxes count only for a ring with no spare."""
    clouds = min(gcp if spare else gcp + aws, size // 2)
    if vast >= (needed := size - clouds + (1 if spare else 0)):
        return None
    ring = (
        f"and its spare need {needed} vast boxes beside {clouds} GCP"
        if spare
        else f"needs {needed} vast boxes beside {clouds} cloud"
    )
    return (
        f"refused: an alternating {size}-stage ring {ring} boxes, and the seed rents {vast}; raise --count, or rent "
        "fewer --cloud boxes"
    )


def steps(pool: Pool, wide: Hops, close: Hops, *, loops: bool) -> list[Step]:
    """Every step the hops allow: direct, wide or closing, and through each cloud box, wide on both hops or closing on
    either; with `loops`, a detour back to the vast box it left, the only step of a ring with one vast box. A step
    whose closing hop touches the body seat goes, and so does one whose closing hop arrives anywhere but the head,
    when either is named."""
    pairs = list(itertools.permutations(pool.vast, 2))
    trip = pool.round_trips
    found = [Step(start=u, end=v, via=None, cost_ms=wide[u, v], rtt_ms=trip[u, v]) for u, v in pairs if (u, v) in wide]
    found += [
        Step(start=u, end=v, via=None, cost_ms=close[u, v], rtt_ms=trip[u, v], head=v, tail=u)
        for u, v in pairs
        if (u, v) in close
    ]
    ends = itertools.product(pool.vast, repeat=2) if loops else pairs
    for (u, v), c in itertools.product(ends, pool.clouds):
        into, out = (u, c), (c, v)
        # why: `round_trips` holds every hop `wide` and `close` price, so a detour missing from it has no step either
        if into not in trip or out not in trip:
            continue
        rtt = trip[into] + trip[out]
        if into in wide and out in wide:
            found.append(Step(start=u, end=v, via=c, cost_ms=wide[into] + wide[out], rtt_ms=rtt))
        if into in wide and out in close:
            found.append(Step(start=u, end=v, via=c, cost_ms=wide[into] + close[out], rtt_ms=rtt, head=v, tail=c))
        if into in close and out in wide:
            found.append(Step(start=u, end=v, via=c, cost_ms=close[into] + wide[out], rtt_ms=rtt, head=c, tail=u))
    return [
        step
        for step in found
        if (pool.body is None or pool.body not in (step.head, step.tail))
        and (pool.head is None or step.head in (None, pool.head))
    ]


@dataclass(slots=True, kw_only=True)
class _Program:
    """One composition's program in milp's form: a variable for each box, 1 when the ring holds it, then one for each
    step, 1 when the ring takes it; the lower bounds, 1 on the body seat; and the constraint rows, which the subtour
    cuts extend."""

    boxes: list[str]
    steps: list[Step]
    lower: npt.NDArray[np.float64]
    rows: list[list[tuple[int, float]]] = field(default_factory=list[list[tuple[int, float]]])
    low: list[float] = field(default_factory=list[float])
    high: list[float] = field(default_factory=list[float])

    def row(self, entries: Sequence[tuple[int, float]], low: float, high: float) -> None:
        """Add one constraint, `low` <= the sum of the entries' variables times their factors <= `high`."""
        self.rows.append(list(entries))
        self.low.append(low)
        self.high.append(high)

    def holding(self, boxes: Sequence[str], factor: float = 1.0) -> list[tuple[int, float]]:
        """The variables of these boxes, each with `factor`."""
        return [(self.boxes.index(box), factor) for box in boxes]

    def taking(
        self, *, start: str | None = None, end: str | None = None, via: str | None = None
    ) -> list[tuple[int, float]]:
        """The variables of the steps from `start`, into `end` or through `via`, whichever is named."""
        return [
            (len(self.boxes) + n, 1.0)
            for n, step in enumerate(self.steps)
            if (start, end, via) in ((step.start, None, None), (None, step.end, None), (None, None, step.via))
        ]

    def cut(self, cycle: Sequence[str]) -> None:
        """Forbid a cycle over these vast boxes, by any detours, in every later solve: the steps among them number at
        most the boxes of theirs the ring holds less one, whichever one is left out (the generalised subtour cut)."""
        inside = [
            (len(self.boxes) + n, 1.0)
            for n, step in enumerate(self.steps)
            if step.start in cycle and step.end in cycle
        ]
        for left in cycle:
            self.row([*inside, *self.holding([box for box in cycle if box != left], -1.0)], -np.inf, 0.0)

    def solve(self) -> list[Step] | None:
        """The steps of the cheapest solution, or None when none exists; HiGHS failing to prove an optimum raises."""
        width = len(self.boxes) + len(self.steps)
        matrix = np.zeros((len(self.rows), width))
        for index, entries in enumerate(self.rows):
            for column, factor in entries:
                matrix[index, column] += factor
        cost = np.array([0.0] * len(self.boxes) + [step.cost_ms for step in self.steps])
        result = cast(
            "_Solved",
            milp(
                cost,
                integrality=np.ones(width),
                bounds=(self.lower, np.ones(width)),
                constraints=(matrix, np.array(self.low), np.array(self.high)),
                options={"mip_rel_gap": 0.0},
            ),
        )
        if result.status == INFEASIBLE:
            return None
        if result.status != OPTIMAL or result.x is None:
            message = f"HiGHS proved no optimum for the ring (status {result.status}): {result.message}"
            raise RuntimeError(message)
        return [step for step, value in zip(self.steps, result.x[len(self.boxes) :], strict=True) if value > SET]


def _program(pool: Pool, found: Sequence[Step], size: int, composition: Composition) -> _Program:
    """The composition's program over the steps `found`: a vast box the ring holds has one step out and one in, a
    cloud box one detour through it, one step carries the closing hop, the composition's counts, at most one box a
    site, the body seat held, and the steps' summed round trip at most the pool's mean bar times `size`."""
    boxes = [*pool.vast, *pool.clouds]
    lower = np.zeros(len(boxes) + len(found))
    if pool.body is not None:
        lower[boxes.index(pool.body)] = 1.0
    program = _Program(boxes=boxes, steps=list(found), lower=lower)
    for box in pool.vast:
        program.row([*program.taking(start=box), *program.holding([box], -1.0)], 0.0, 0.0)
        program.row([*program.taking(end=box), *program.holding([box], -1.0)], 0.0, 0.0)
    for box in pool.clouds:
        program.row([*program.taking(via=box), *program.holding([box], -1.0)], 0.0, 0.0)
    closing = [(len(boxes) + n, 1.0) for n, step in enumerate(found) if step.head is not None]
    program.row(closing, 1.0, 1.0)
    for members, count in (
        (pool.vast, size - composition.clouds),
        (pool.clouds, composition.clouds),
        (sorted(pool.aws), composition.aws),
    ):
        program.row(program.holding(members), count, count)
    sites: dict[str, list[str]] = {}
    for box in boxes:
        sites.setdefault(pool.site_of.get(box, box), []).append(box)
    for members in (group for group in sites.values() if len(group) > 1):
        program.row(program.holding(members), 0.0, 1.0)
    if math.isfinite(pool.mean_ms):
        program.row([(len(boxes) + n, step.rtt_ms) for n, step in enumerate(found)], -np.inf, pool.mean_ms * size)
    return program


def _cycles(chosen: Sequence[Step]) -> list[list[str]]:
    """The cycles the chosen steps make, each as its vast boxes in ring order."""
    after = {step.start: step.end for step in chosen}
    cycles: list[list[str]] = []
    for first in after:
        if any(first in cycle for cycle in cycles):
            continue
        cycle = [first]
        for _ in after:
            if (box := after[cycle[-1]]) == first:
                break
            cycle.append(box)
        cycles.append(cycle)
    return cycles


def _order(chosen: Sequence[Step]) -> tuple[str, ...]:
    """The ring the chosen steps make, one cycle, as its boxes in order from the head, each detour's cloud box between
    the vast boxes it joins."""
    by_start = {step.start: step for step in chosen}
    closing = next(step for step in chosen if step.head is not None)
    boxes: list[str] = []
    step = closing
    for _ in chosen:
        boxes += [step.start] if step.via is None else [step.start, step.via]
        step = by_start[step.end]
    first = boxes.index(str(closing.head))
    return (*boxes[first:], *boxes[:first])


def _solve(
    pool: Pool, found: Sequence[Step], size: int, composition: Composition
) -> tuple[float, tuple[str, ...]] | None:
    """The composition's cheapest ring, its lap in ms and its order from the head, or None when it has none: solved,
    each shorter cycle cut, and solved again until the solution is one cycle."""
    program = _program(pool, found, size, composition)
    # why: each round cuts a set of vast boxes no earlier round cut, so the rounds never outnumber the sets
    for _ in range(2 ** len(pool.vast)):
        chosen = program.solve()
        if chosen is None:
            return None
        if len(cycles := _cycles(chosen)) == 1:
            return sum(step.cost_ms for step in chosen), _order(chosen)
        for cycle in cycles:
            program.cut(cycle)
    message = f"the subtour cuts outran the {2 ** len(pool.vast)} sets of {len(pool.vast)} vast boxes"
    raise RuntimeError(message)


def cheapest(  # noqa: PLR0913  # why: the hosts and their hops, the ring's size, the sites and kinds, and the two seats
    hosts: Sequence[str],
    wide: Hops,
    close: Hops,
    size: int,
    *,
    site_of: Mapping[str, str],
    providers: Mapping[str, str],
    round_trips: Hops,
    mean_ms: float = math.inf,
    body: str | None = None,
    head: str | None = None,
) -> tuple[float, tuple[str, ...]] | None:
    """The ring of `size` among `hosts` that the rule ranks first, its lap in ms and its order from the head, or
    None when no ring passes. `wide` and `close` price each directed hop that may carry a frame or close the ring,
    `round_trips` gives each one's round trip, and the ring's mean round trip is at most `mean_ms`;
    `providers` names each host's kind under the rule (vast, gcp or aws), the cloud whose organisation announces its
    address (`origin.Origin.cloud`) or else the provider that rents it, and `site_of` its site, at most one of each
    in a ring; `body`, when named, sits between the head and the tail, and `head`, when named, starts the ring. The
    rule: no two cloud boxes neighbours, the fewest AWS boxes, then the most cloud boxes, then the lowest lap."""
    pool = Pool(
        vast=tuple(host for host in hosts if providers[host] == VAST),
        clouds=tuple(host for host in hosts if providers[host] != VAST),
        aws=frozenset(host for host in hosts if providers[host] == AWS),
        site_of=site_of,
        body=body,
        head=head,
        round_trips=round_trips,
        mean_ms=mean_ms,
    )
    gcp = [box for box in pool.clouds if box not in pool.aws]
    counts = {"vast": pool.sites(pool.vast), "gcp": pool.sites(gcp), "aws": pool.sites(sorted(pool.aws))}
    for composition in compositions(size, **counts):
        found = steps(pool, wide, close, loops=size - composition.clouds == 1)
        if (ring := _solve(pool, found, size, composition)) is not None:
            return ring
    return None
