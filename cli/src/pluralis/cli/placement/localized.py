"""Which box a measurement of the seated ring localizes a fault to, so choose prices the box's link by it and the
next search passes over its machine.

A qualify times every wide hop of the ring both ways, and a gate connects over every hop of it. A hop's fault is its
sender's link, its receiver's or the path between them, and the one link two hops share is the box at their common
end. So a faulted hop is a box's own when the box at its other end ran clean on every hop that doesn't join it to
this one, and a box is at fault when two or more of its faulted hops, to two or more other boxes, are its own. A box
whose site holds another box at an end of a faulted hop is at fault nowhere: the site's boxes share one uplink, and
several of the ring's places loading it at once fault them together, which no one machine causes. A box's side is in
for the hops into it and out for those out of it.

The fault is the machine's link, which every box rented on the machine shares, so the box's machine-mates take its
faulted sides too. Choose prices a box's faulted sides from every lap the run timed (`of_laps`). The fault stays with
the machine whatever box is rented on it, and another machine behind the same address can run clean beside it, so a
measurement that refused the ring adds to the user's placement history the machine of each vast box its refusal
localizes a fault to (`remember`), which every search's offer rule reads (`history.refused_machines`). A refusal names
only some hops (`refusal`): a gate's unhealthy ones, or a qualify's forward lap's slow ones once that lap missed. A
qualify that passed refuses nothing, however slow some of its hops, and neither does the reverse lap, since only the
forward lap, the direction the ring runs, refuses. A cloud box has no machine to pass over, so its fault stays in its
run.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Final, Literal

from pluralis.cli.names import state_dir
from pluralis.cli.placement import choice, history, records, sites
from pluralis.cli.placement.seed_records import Candidate

type Pair = tuple[str, str]
type Side = Literal["in", "out"]
# why: a box's faulted hops by side, each its two ends, for every box a measurement localized a fault to
type Localized = dict[str, dict[Side, list[Pair]]]
# why: the other boxes whose clean links show a box's own fault, so one hop's fault, which its path alone may hold,
# localizes to neither end
WITNESSES: Final = 2


def localized(judged: Mapping[Pair, bool], candidates: Sequence[Candidate]) -> Localized:
    """Each of `candidates` one measurement's hops `judged`, True where faulted, localize a fault to, with its faulted
    hops by side, and each other candidate on its machine with the same."""
    site_of = {candidate.name: sites.site_of(candidate) for candidate in candidates}
    faulted = [hop for hop, bad in judged.items() if bad]
    ends = {box for hop in faulted for box in hop}
    shared = Counter(site_of[box] for box in ends)
    found: Localized = {}
    for box in sorted(ends):
        if shared[site_of[box]] > 1:
            continue
        own = [hop for hop in faulted if box in hop and _clean_apart(judged, _other(hop, box), box)]
        if len({_other(hop, box) for hop in own}) >= WITNESSES:
            for hop in own:
                found.setdefault(box, {}).setdefault("in" if hop[1] == box else "out", []).append(hop)
    machine_of = {c.name: c.machine_id for c in candidates if c.machine_id is not None}
    mates = {
        mate: found[box]
        for box in found
        for mate, machine in machine_of.items()
        if mate not in found and machine == machine_of.get(box)
    }
    return found | mates


def of_laps(laps: Iterable[records.Qualify], candidates: Sequence[Candidate]) -> Localized:
    """Each of `candidates` the qualifies `laps` localize a fault to (`localized`), each qualify's two laps together,
    its faulted hops by side over them all."""
    found: Localized = {}
    for qualified in laps:
        judged = _lap_judged(qualified.forward) | _lap_judged(qualified.reverse)
        for box, sides in localized(judged, candidates).items():
            for side, hops in sides.items():
                found.setdefault(box, {}).setdefault(side, []).extend(hops)
    return found


def _other(hop: Pair, box: str) -> str:
    """The box at `hop`'s end that isn't `box`."""
    return hop[0] if hop[1] == box else hop[1]


def _clean_apart(judged: Mapping[Pair, bool], witness: str, box: str) -> bool:
    """Whether `witness` ran clean on every hop of `judged` that doesn't join it to `box`."""
    return not any(bad for hop, bad in judged.items() if witness in hop and box not in hop)


def _lap_judged(lap: records.Lap) -> dict[Pair, bool]:
    """Each wide hop `lap` timed against a modelled delivery, True where its frames were slow (`choice.slow_hop`)."""
    return {
        (hop.src, hop.dst): choice.slow_hop(hop.mean_delivery_ms, hop.modelled_ms)
        for hop in lap.hops
        if hop.modelled_ms is not None
    }


def refusal(measured: records.Qualify | records.Gate) -> dict[Pair, bool]:
    """The hops by which `measured` refused the ring, each True where the refusal names it: every hop of a gate, True
    where it didn't pass (`choice.healthy`), and each wide hop of a qualify's forward lap, True where slow, once that
    lap missed (`choice.judge_lap`), as the lap's problems name them; none of a qualify whose forward lap didn't miss,
    one that passed among them."""
    if isinstance(measured, records.Gate):
        return {(hop.src, hop.dst): not hop.healthy for hop in measured.hops}
    forward = measured.forward
    return _lap_judged(forward) if choice.judge_lap(forward.lap_ms, forward.expected_ms) else {}


def remember(measured: records.Qualify | records.Gate, candidates: Sequence[Candidate]) -> None:
    """The machine of each vast box of `candidates` the hops `measured` refused the ring by localize a fault to
    (`refusal`, `localized`) appended to the user's placement history in the command's state folder as refused at the
    measurement's instant by its step (`history.Refused`), so every later search passes over it; nothing when they
    localize none."""
    found = localized(refusal(measured), candidates)
    machines = sorted({c.machine_id for c in candidates if c.name in found and c.machine_id is not None})
    if machines:
        utc = datetime.fromisoformat(measured.utc).replace(microsecond=0)
        step: Literal["qualify", "gate"] = "gate" if isinstance(measured, records.Gate) else "qualify"
        refused = [history.Refused(machine=machine, utc=utc, step=step) for machine in machines]
        history.append(state_dir(), history.History(version=1, hosts={}, sites={}, pairs=[], refused=refused))
