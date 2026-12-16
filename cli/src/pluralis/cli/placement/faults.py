"""Which box a measuring step's refusal is pinned on, so the step releases that box and no other (`release.refuse`),
and how the check and the probe settle each box a fault only suspects before they end. A step tells this machine's
fault from a box's own by what the other boxes it can reach answer at the same moment. It pins at once a fault the box
itself answered, its end closing an ssh session among them (`messages.CLOSED`), unless more than one of the boxes it
reached, and most of them, failed at once, as this machine's connection dropping, its sleep or a firewall here fails
them all (`pins`). A fault that only suspects its box, a call to it that got no answer, a copy from here every try of
which failed or this machine's probe of its ring port, gets a second try of the step's own call: the check checks the
box again and the probe times its pairs again, the boxes that answered in the same pass tried the same at once
(`settle_checks`, `settle_probe`). The probe pairs each box it times with the boxes held before it, but a check after
an add reaches the added boxes alone, so when they are too few to judge, it checks again beside them the held boxes an
earlier check found direct and counts those too (`drawn`). A box that answers keeps that answer as its entry, so no
later step measures it again; one that fails again while every other box tried answers is refused; and once one of
those fails too, or none was tried, the fault may be this machine's, so every box stays and the step fails
(`settle`). A survey tries nothing again: a box its fault only suspects stays, and the survey fails. Each step's
faults are read by box: the check's from its host checks (`check_drops`), the probe's from its listeners and visits
(`of_probe`) and a survey's from its preparations, pairs and hops (`of_survey`, `hop_end`).
"""

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pluralis.cli.box import UNREAD
from pluralis.cli.lines import say
from pluralis.cli.placement import survey_records
from pluralis.cli.placement.messages import exited
from pluralis.cli.placement.records import HostCheck, Visit
from pluralis.cli.stops import Threads

# why: why `ask` refuses a call that never reached the box or never came back (`box.unread`), which says nothing of the
# box, since this machine's connection dropping or its sleep fails the call alike; a session the box's end closed is
# refused apart (`messages.CLOSED`), that end having answered
UNANSWERED: Final = frozenset(exited(status) for status in UNREAD)
# why: what a sender reads in place of its message once the server it waited on never came up, a failure of the
# server's box, not the sender's
NEVER_UP: Final = "its server never came up"
type Pair = tuple[str, str]
# why: one pass of the probe's matrix: why each listener was refused, None for one that ran, and every visit
type Matrix = tuple[dict[str, str | None], list[Visit]]


@dataclass(frozen=True, slots=True, kw_only=True)
class Fault:
    """Why a step would refuse a box, and whether that only suspects it, its call having got no answer, as this
    machine's connection dropping, its sleep or a firewall here fails it as well."""

    why: str
    suspected: bool


def by_box(faults: Iterable[tuple[str, Fault]]) -> dict[str, Fault]:
    """Each box's fault among `faults`, by box: the first the box answered when it has one, else its first."""
    found: dict[str, Fault] = {}
    for name, fault in faults:
        if name not in found or (found[name].suspected and not fault.suspected):
            found[name] = fault
    return found


def pins(faults: Mapping[str, Fault], reached: Collection[str]) -> dict[str, str]:
    """Why a step refuses at once each box whose fault, of `faults` by box over the boxes `reached` it called, the box
    answered: none once more than one of them, and most of them, failed at once, as this machine's connection
    dropping, its sleep or a firewall here fails them all, each then kept and the step failed. A fault that only
    suspects its box refuses it only after a second try (`settle`)."""
    if len(faults) > 1 and 2 * len(faults) > len(reached):
        return {}
    return {name: fault.why for name, fault in faults.items() if not fault.suspected}


def settle(retried: Mapping[str, str | None], suspects: Collection[str]) -> dict[str, str] | None:
    """Why each of `suspects` is refused once the step's own call, tried again on them and on each other box
    `retried` names at once, failed on it again while every other box answered, so this machine's link was up; one
    that answered is settled, that answer its entry. None, every box kept, once a suspect failed again while another
    box failed too or no other was tried, as this machine's connection dropping fails them alike, said in one line.
    `retried` gives why the second try failed on each box, None for one that answered."""
    failed = {name: why for name in suspects if (why := retried[name])}
    if back := sorted(name for name in suspects if name not in failed):
        say(f"kept {', '.join(back)}: each answered a second try, which stands as its entry")
    others = [name for name in retried if name not in suspects]
    lost = [name for name in others if retried[name]]
    if not failed or (others and not lost):
        beside = f"{len(others)} other {'box' if len(others) == 1 else 'boxes'}"
        return {name: f"{why}, and again on a second try that {beside} answered" for name, why in failed.items()}
    why = f"{', '.join(lost)} failed it too" if lost else "no other box was tried beside it"
    say(
        f"kept {', '.join(sorted(failed))}: a second try failed and {why}, so the fault may be this machine's; check "
        "its connection, then run the step again"
    )
    return None


def drawn(checked: Sequence[HostCheck], direct: Sequence[str]) -> list[str]:
    """The boxes of `direct`, held boxes an earlier check found direct, in order, that the check checks again beside
    its host checks `checked`: the fewest that let it tell this machine's fault from the boxes' own, so none while this
    pass's own boxes can. That is one beside a box a fault only suspects once no box of this pass passed (`settle`),
    and once more than one box has a fault, as many as keep those boxes from being most of the boxes reached
    (`pins`)."""
    faulted = sum(bool(host.problems) and host.unguarded is None for host in checked)
    alone = any(host.suspected for host in checked) and all(host.problems for host in checked)
    many = 2 * faulted - sum(host.ssh for host in checked) if faulted > 1 else 0
    return [*direct[: max(int(alone), many)]]


def settle_checks(
    checked: Sequence[HostCheck], direct: Sequence[str], again: Callable[[str], HostCheck]
) -> tuple[list[HostCheck], dict[str, str] | None, list[HostCheck]]:
    """The host checks `checked` once each whose problems only suspect its box (`HostCheck.suspected`) is checked again
    (`again`, by name), all at once, beside every box whose check found no problem and the boxes of `direct` this pass
    is too few to judge without (`drawn`): replaced by that check once it found none; why each that failed again is
    refused, or None once every box stays (`settle`); and the checks made again of the boxes drawn from `direct`, alone
    once no box is suspected, which the check counts beside its own (`check_drops`)."""
    suspects = [host.name for host in checked if host.suspected]
    clean = [host.name for host in checked if not host.problems] if suspects else []
    names = [*suspects, *clean, *(beside := drawn(checked, direct))]
    if not names:
        return [*checked], {}, []
    with Threads(len(names)) as pool:
        retried = dict(zip(names, pool.map(again, names), strict=True))
    settled = [retried[h.name] if h.name in suspects and not retried[h.name].problems else h for h in checked]
    refused = settle({name: "; ".join(host.problems) or None for name, host in retried.items()}, suspects)
    return settled, refused, [retried[name] for name in beside]


def lacking(pairs: Iterable[Pair], listeners: Mapping[str, str | None], visits: Iterable[Visit]) -> list[Pair]:
    """Each of `pairs` not timed both ways into listeners that ran, by a probe's `listeners`, why each was refused,
    None for one that ran, and its `visits`."""
    ran = {name for name, why in listeners.items() if why is None}
    measured = {(v.src, v.dst) for v in visits if v.refused is None and v.samples_ms}
    return [(a, b) for a, b in pairs if not ({a, b} <= ran and {(a, b), (b, a)} <= measured)]


def settle_probe(
    pairs: Sequence[Pair], timed: Matrix, again: Callable[[list[Pair]], Matrix]
) -> tuple[Matrix, dict[str, str]]:
    """The probe's pass over `pairs` (`timed`) and why it refuses each box: each fault a box answered (`of_probe`,
    `pins`), and each box a fault only suspects once the pairs of it the pass left lacking, apart from the boxes
    refused, fail again when timed a second time with every other box of those pairs (`again`, `settle`); the pass's
    listeners updated and those pairs' visits replaced by that second try's."""
    listeners, visits = timed
    found = of_probe(listeners, visits)
    refused = pins(found, {name for pair in pairs for name in pair})
    suspects = {name for name, fault in found.items() if fault.suspected}
    redo = [pair for pair in lacking(pairs, listeners, visits) if suspects & {*pair} and not refused.keys() & {*pair}]
    if not redo:
        return timed, refused
    listened, revisits = again(redo)
    retried, redone = of_probe(listened, revisits), {frozenset(pair) for pair in redo}
    kept = [visit for visit in visits if frozenset((visit.src, visit.dst)) not in redone]
    tried = {name: retried[name].why if name in retried else None for name in listened}
    return ({**listeners, **listened}, [*kept, *revisits]), refused | (settle(tried, suspects & tried.keys()) or {})


def check_drops(
    checked: Sequence[HostCheck],
    beside: Sequence[HostCheck],
    held: Sequence[HostCheck],
    off_site: Collection[str],
    refused: Collection[str],
) -> dict[str, bool]:
    """Each box the check releases at once, by name, with whether it refuses the box for a fault of its own
    (`HostCheck.pinned`). It releases each whose guard didn't read back armed among the host checks `held` of the
    boxes the run holds, one an earlier check found among them, and each fill of `off_site`, for no fault of their
    own. It refuses for a fault of its own each box whose host check in this pass, as it stood before the origin lookup
    (`checked`), found a fault the box answered, pinned over the boxes whose ssh answered in this pass and the held
    boxes checked again beside it (`beside`, `pins`), none of which it pins, and each of `refused`, whose second check
    failed too (`settle_checks`)."""
    unguarded = {host.name for host in held if host.unguarded is not None} | {*off_site}
    tried = [*checked, *beside]
    # why: the origin query is this machine's, one for every box, so a box it left without one is checked again
    faults = {
        host.name: Fault(why="; ".join(host.problems), suspected=host.suspected)
        for host in tried
        if host.problems and host.name not in unguarded
    }
    pinned = pins(faults, [host.name for host in tried if host.ssh]).keys() - {host.name for host in beside}
    own = {*refused} | pinned
    return {name: name in own for name in unguarded | own}


def unsettled(checked: Sequence[HostCheck], out: Collection[str]) -> list[str]:
    """Why the check fails once it keeps a box whose host check in this pass (`checked`) found a fault it neither
    pinned nor settled, none of `out`, the boxes it releases: the fault may be this machine's, and a later check
    would write over the box's entry, staling every record made from it."""
    kept = sorted({host.name for host in checked if host.problems} - {*out})
    why = "with a failed check, as the fault may be this machine's; check again once its connection holds"
    return [f"kept {', '.join(kept)} {why}"] if kept else []


def of_probe(listeners: Mapping[str, str | None], visits: Sequence[Visit]) -> dict[str, Fault]:
    """Each box's fault in one pass of the probe's matrix (`by_box`): its listener refused, or its own visit, each
    only suspecting it when the call got no answer (UNANSWERED). A visit into a box whose listener is down still
    answers, its connects failed, so a refused visit is its source's call alone."""
    found = [
        (name, Fault(why=f"its listener was refused: {why}", suspected=why in UNANSWERED))
        for name, why in listeners.items()
        if why
    ]
    found += [
        (v.src, Fault(why=f"its visit to {v.dst} was refused: {v.refused}", suspected=v.refused in UNANSWERED))
        for v in visits
        if v.refused
    ]
    return by_box(found)


def hop_end(src: str, dst: str, sent: str | None, served: str | None) -> tuple[str | None, bool]:
    """The end of the hop `src` to `dst` a refused measure is pinned on, from why its sender's call and its server's
    or receiver's were refused, None for one that answered as asked, and whether that only suspects the end, its own
    call having got no answer (UNANSWERED): the server's end when its server never came up or its call alone failed,
    the sender's when its call alone failed, and when both failed the end whose call alone got no answer, since its
    peer's failure follows from it; neither when both answered, since the path between them fails both alike, nor
    when neither did, as this machine's connection dropping leaves them."""
    if sent in {None, NEVER_UP}:
        return dst, served in UNANSWERED
    if served is None:
        return src, sent in UNANSWERED
    lost = [end for end, why in ((src, sent), (dst, served)) if why in UNANSWERED]
    return (lost[0], True) if len(lost) == 1 else (None, False)


def of_survey(
    prepared: Mapping[str, str | None],
    measured: Sequence[survey_records.EchoPair] | Sequence[survey_records.SurveyHop],
    *,
    lost_prepares: Collection[str],
) -> dict[str, Fault]:
    """Each box's fault in a survey (`by_box`), each only suspecting its box when its call got no answer (UNANSWERED,
    and of the reasons `prepared` gives, `lost_prepares`): one it couldn't prepare, the source of a pair whose echoes
    or sweep its own box refused, and the end of a hop a refused ring measure is pinned on (`IperfRun.on`,
    `DatagramRun.on`, by `hop_end`)."""
    found = [
        (name, Fault(why=f"it was not prepared: {why}", suspected=why in lost_prepares))
        for name, why in prepared.items()
        if why
    ]
    for item in measured:
        if isinstance(item, survey_records.EchoPair):
            refusals = [why for why in (item.refused, item.sweep_refused) if why]
            if refusals and not prepared[item.src]:
                lost = all(refusal in UNANSWERED for refusal in refusals)
                why = f"its echoes to {item.dst} were refused: {refusals[0]}"
                found.append((item.src, Fault(why=why, suspected=lost)))
            continue
        for run in (*item.iperf, *item.datagrams):
            if run.refused and run.on is not None:
                why = f"its part of {item.src}->{item.dst} was refused: {run.refused}"
                found.append((run.on, Fault(why=why, suspected=run.suspected)))
    return by_box(found)
