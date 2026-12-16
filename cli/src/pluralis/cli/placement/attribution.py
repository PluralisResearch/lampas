"""Which measurement took each hop out of choose's pool, so a choose that seats no ring names it rather than the rule
the walk binds without those hops (`ring_steps`, its refusal): the routes a trace refused, the connections no burst
measured, the pairs no connect reached, and the connections a probe, burst, survey or lap found lossy, unreachable or
stalled. Every pair the walk could seat is judged against the walk's own pricing (`choice.wide_cost_ms`), so another
way a measurement loses a hop has one place to join (`fault`).
"""

import math
from collections.abc import Collection, Mapping
from typing import Final

from pluralis.cli.lines import say
from pluralis.cli.placement import choice, refusals
from pluralis.cli.placement.walk import Pair

# units: ms. The round trip a refusal's walk gives a pair no connect reached either way, the lowest a hop can have:
# nothing timed it, so the walk tests whether any round trip of it would seat a ring (`bars`)
BEST_CASE_RTT_MS: Final = 0.0

# why: a bar that takes hops out of the pool: the reason a refusal names it by, and each of its hops by its two ends,
# with the edge the refusal gives it back as (`bars`)
type Bar = tuple[refusals.Reason, dict[Pair, choice.Edge]]


def fault(edge: choice.Edge | None, frame_bytes: int, ceiling_ms: float) -> tuple[refusals.Reason, str] | None:
    """What a measurement found that keeps a hop whose measured edge is `edge` out of the walk's pool as a wide hop,
    as the reason a refusal names it by and the word the skipped hops' line gives it: no connect, `edge` None since
    every probe connect failed; lossy, unreachable or stalled (`choice.closing_cost_ms`); else unmeasured, no burst
    window having timed it, the one other way `choice.wide_cost_ms` refuses a hop. None for a wide hop, and for a hop
    whose round trip is over the hop ceiling `ceiling_ms`, which bars it whatever else was measured."""
    if edge is None:
        return refusals.Reason.CONNECTION, "no connect"
    if edge.rtt_ms > ceiling_ms or choice.wide_cost_ms(edge, frame_bytes, ceiling_ms) is not None:
        return None
    if edge.lossy or edge.unreachable or edge.stalled:
        return refusals.Reason.CONNECTION, "lossy" if edge.lossy else "unreachable" if edge.unreachable else "stalled"
    return refusals.Reason.UNMEASURED, "unmeasured"


def timed_rtt_ms(pair: Pair, measured: Mapping[Pair, choice.Edge]) -> float | None:
    """The round trip in ms a connect timed between the two ends of `pair`, by their edges in `measured`: its own
    direction's, else its reverse's, since a connect crosses the pair's path both ways; None when no connect reached
    either way."""
    a, b = pair
    return next((measured[hop].rtt_ms for hop in ((a, b), (b, a)) if hop in measured), None)


def bars(
    pairs: Collection[Pair],
    measured: Mapping[Pair, choice.Edge],
    usable: Mapping[Pair, choice.Edge],
    bar: choice.Bar,
    frame_bytes: int,
) -> list[Bar]:
    """Each bar that takes hops out of the walk's pool, in the order a refusal gives them back, each beside the bars
    before it: the routes a trace refused, as measured, then each hop `fault` names, those no burst measured before
    those a measurement found faulty. `pairs` are the pairs of boxes on two hosts and in two networks the walk could
    seat, `measured` their measured edges and `usable` those no trace refused. A hop `fault` names comes back with no
    limit on its stream, at the round trip a connect timed between its ends (`timed_rtt_ms`), or at BEST_CASE_RTT_MS
    where none did, so a refusal names a rule only where no speed of the hop, nor any round trip of one nobody timed,
    would seat a ring; one timed over the hop ceiling stays out, for the bar's rule to name. Only a refusal's walk
    takes these hops, never a seated ring. One line names each hop `fault` names and what it found, as
    `trace.unrefused` names each route."""
    # why: a trace's routes first, so a ring only the trace keeps out names the routes, and the hops a measurement
    # found faulty last, so a ring that an unmeasured hop and a faulty one keep out names the fault
    found: dict[refusals.Reason, dict[Pair, choice.Edge]] = {
        refusals.Reason.ROUTE: {pair: measured[pair] for pair in pairs if pair in measured and pair not in usable},
        refusals.Reason.UNMEASURED: {},
        refusals.Reason.CONNECTION: {},
    }
    named: list[str] = []
    for a, b in sorted(pairs):
        if (why := fault(measured.get((a, b)), frame_bytes, bar.ceiling_ms)) is None:
            continue
        rtt_ms = timed_rtt_ms((a, b), measured)
        if rtt_ms is None or rtt_ms <= bar.ceiling_ms:
            reason, word = why
            found[reason][a, b] = choice.Edge(rtt_ms=BEST_CASE_RTT_MS if rtt_ms is None else rtt_ms, mbit_s=math.inf)
            named.append(f"{a}->{b} ({word})")
    if named:
        say(f"skipping the hops a measurement barred: {', '.join(named)}")
    return list(found.items())
