"""The words of the lines `up` and `reproduce` write from a run's facts, for a first-time user: machines and places,
never box names, offer ids or stages. The first lines say what the run rents to find its ring and how long each phase
takes (`search_lines`, `stop_lines`); `rent` says where the seed's machines are and what they cost an hour
(`rent_lines`); `choose` names the ring's city, its networks and its round trips against the bar (`choose_lines`), and
the ring table's rows put each machine in ring order with its round trip to the next (`ring_rows`); `spend` gives the
money so far and the run's expected total (`spend_line`); a search that seats no ring ends on why (`ended_at`), the
machines' fate and the spend (`failure_lines`). `reproduce`'s own say what it measures (`bench_line`), each part by
what it is (`part_title`) and, once measured, its prompts, time and acceptance (`part_said`), and count a part's
prompts by dataset (`dataset_totals`).

A machine's city is the Cloudflare site its host check reached (COLOS, by the site's IATA code), and its listing's
country when the check reached none or a site COLOS doesn't hold.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

from pluralis.cli.accounts import Setup
from pluralis.cli.console import HopRow, Lines, clock_time, counted, duration
from pluralis.cli.costs import SECONDS_PER_HOUR
from pluralis.cli.judge import Against, projected
from pluralis.cli.metrics import Label
from pluralis.cli.names import command
from pluralis.cli.part_resume import Asked as Listed
from pluralis.cli.part_resume import requests_in
from pluralis.cli.placement import records
from pluralis.cli.placement.records import Check, Choice
from pluralis.cli.placement.refusals import Reason, Refusal
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.prereg import PartAsked, Read
from pluralis.cli.record import PartRecord, planned_requests
from pluralis.cli.waits import Dataset, dataset_header, dataset_row, overall, reported_rows, rounded, wording
from pluralis.cli.workload import WARMUP_PREFIX

# why: the Cloudflare sites the rented boxes' host checks reach, by IATA code, as a user names the city
COLOS: Final = {
    "AMS": "Amsterdam",
    "ARN": "Stockholm",
    "ATH": "Athens",
    "BCN": "Barcelona",
    "BEG": "Belgrade",
    "BER": "Berlin",
    "BRU": "Brussels",
    "BTS": "Bratislava",
    "BUD": "Budapest",
    "CDG": "Paris",
    "CPH": "Copenhagen",
    "DUB": "Dublin",
    "DUS": "Düsseldorf",
    "EDI": "Edinburgh",
    "FCO": "Rome",
    "FRA": "Frankfurt",
    "GVA": "Geneva",
    "HAM": "Hamburg",
    "HEL": "Helsinki",
    "KBP": "Kyiv",
    "LHR": "London",
    "LIS": "Lisbon",
    "LUX": "Luxembourg",
    "LYS": "Lyon",
    "MAD": "Madrid",
    "MAN": "Manchester",
    "MRS": "Marseille",
    "MUC": "Munich",
    "MXP": "Milan",
    "OSL": "Oslo",
    "OTP": "Bucharest",
    "PRG": "Prague",
    "RIX": "Riga",
    "SOF": "Sofia",
    "STR": "Stuttgart",
    "TLL": "Tallinn",
    "VIE": "Vienna",
    "VNO": "Vilnius",
    "WAW": "Warsaw",
    "ZAG": "Zagreb",
    "ZRH": "Zurich",
    "ATL": "Atlanta",
    "BOS": "Boston",
    "DEN": "Denver",
    "DFW": "Dallas",
    "EWR": "Newark",
    "IAD": "Ashburn",
    "LAX": "Los Angeles",
    "MIA": "Miami",
    "ORD": "Chicago",
    "PHX": "Phoenix",
    "SEA": "Seattle",
    "SJC": "San Jose",
    "YUL": "Montreal",
    "YVR": "Vancouver",
    "YYZ": "Toronto",
}
# why: the countries a sentence names with `the`, as vast's listings spell them; a listing's own `The` is lowered
ARTICLED: Final = frozenset({"United Kingdom", "United States", "Czech Republic", "United Arab Emirates"})
# why: the parts the `bench` line names one by one before it counts them
SAID_PARTS: Final = 3
# why: the places a line names before it counts the rest as elsewhere, so it fits 100 columns
PLACES_SHOWN: Final = 3
# why: a model id's date suffix, which no user names it by (`deepseek-ai/DeepSeek-V4-Flash-0731`)
_DATED: Final = re.compile(r"-\d{4}\Z")


def joined(words: Sequence[str]) -> str:
    """`words` as a list says them: `a`, `a and b`, `a, b and c`."""
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def title_of(model_id: str) -> str:
    """A model's name as a user reads it: its id's name, its date suffix and its hyphens dropped."""
    return _DATED.sub("", model_id.rsplit("/", 1)[-1]).replace("-", " ")


def search_lines(pool: int, stages: int, finding_s: float, usd_per_hour: float | None) -> list[str]:
    """The `search` line and the line under it: the machines the seed rents, for the `finding_s` the placement's
    medians give, at the plan's price for them, `usd_per_hour`, when the run has a plan; then that the search may seat
    no ring of the `stages`, and what follows."""
    cost = "" if usd_per_hour is None else f", about {usd_per_hour * finding_s / SECONDS_PER_HOUR:.2f} USD"
    rents = (
        f"rents {counted(pool, 'machine')} for about {rounded(finding_s)}{cost}, to time the connections between them"
    )
    return [rents, f"it may find no {stages} that connect fast enough; then every machine shuts down and the run ends"]


# why: what became of a run's machines once its search ended short of a ring, as its failure line says it
SHUT_DOWN, MAY_BILL, NOT_RENTED = "every machine shut down", "a machine may still bill", "nothing was rented"
# why: why no rerun is sure to seat a ring where one didn't: the plan reads the same listing, so it rents the same
# machines while vast lists them at their prices
SAME_MACHINES: Final = "a rerun would rent the same machines, so none is sure to differ"


@dataclass(frozen=True, slots=True, kw_only=True)
class Ended:
    """Why a run's search ended short of a ring: what happened, as its failure line opens, and its `see` line, None
    when it needs none, as after a stop the user made."""

    happened: str
    see: str | None = None


def ended_at(  # noqa: C901  # why: one case per reason of the closed set keeps its words in one reading frame
    step: str, refusal: Refusal | None, log: str
) -> Ended:
    """Why the search ended at `step`, in a user's words: by the step's `refusal` (`placement.refusals`), else what
    the search was doing when it stopped; its `see` line names what in the run's log `log` tells more."""
    if refusal is None:
        said = wording(step)
        doing = f"while {said.doing}" if said.doing else f"at its {said.label} step"
        return Ended(happened=f"failed: the search stopped {doing}", see=f"{log} has why")
    name, again = refusal.provider or "the provider", f"{SAME_MACHINES}; {log} has each"
    match refusal.reason:
        case Reason.ROUND_TRIPS if refusal.mean_ms is not None:
            happened = f"round trips average {refusal.mean_ms:.1f} ms, over the {refusal.limit_ms:g} ms limit"
            see = f"{again} measurement"
        case Reason.ROUND_TRIPS:
            happened = f"no ring of these machines keeps round trips within the {refusal.limit_ms:g} ms average"
            see = f"{again} measurement"
        case Reason.TOO_FEW if (refusal.passed or 0) < (refusal.stages or 0):
            happened = (
                f"{counted(refusal.passed or 0, 'machine')} passed the checks, too few for a ring of {refusal.stages}"
            )
            see = f"{again} machine's check"
        case Reason.TOO_FEW:
            # why: the check judges hosts and networks alone, so its refusal holds no hop ceiling
            within = "" if refusal.ceiling_ms is None else f" within {refusal.ceiling_ms:g} ms"
            happened = f"no ring of {refusal.stages} joins these machines on different networks{within}"
            see = f"{again} machine's network"
        case Reason.ROUTE:
            happened = f"{refusal.barred} of {refusal.hops} routes weren't shown to cross the internet"
            see = f"no rerun fixes this yet: these routers don't answer our trace; {log} has each trace"
        case Reason.CONNECTION:
            happened = f"{refusal.barred} of {refusal.hops} connections lost packets, stalled or never connected"
            see = f"{again} measurement"
        case Reason.UNMEASURED:
            happened = f"{refusal.barred} of {refusal.hops} connections couldn't be measured"
            see = f"{again} measurement"
        case Reason.TTFT:
            happened = f"no ring of these machines gives a first token within {refusal.gate_s:g} s"
            see = f"{again} connection's speed"
        case Reason.PROVIDER if refusal.rate_limited:
            happened = f"{name} refused requests as too frequent, even after waiting"
            see = f"another program may be using the same {name} key; wait a minute, then run the same command"
        case Reason.PROVIDER:
            happened, see = f"{name} didn't answer a request", f"{log} has its answer"
        case Reason.SHORT:
            happened, see = _short(refusal, log)
    return Ended(happened=f"failed: {happened}", see=see)


def _short(refusal: Refusal, log: str) -> tuple[str, str]:
    """Why a search whose machines that answer are short of a ring rented no more, and what a rerun may change, in a
    user's words: the most machines it rents, its stop at an hour of the ring's price, or a rental that didn't give
    them, whose reason `log` holds."""
    lacks = counted(refusal.short or 0, "machine")
    short = f"the machines that answer are {lacks} short of a ring of {refusal.stages}"
    if refusal.rentals is not None:
        most = counted(refusal.rentals, "machine")
        return f"{short}, and the search rents no more than {most}", "run it again with a larger --candidates"
    if refusal.stop_usd is not None:
        past = f"would take the search past {refusal.stop_usd:.2f} USD, an hour of the ring's price"
        return f"{short}, and renting more {past}", "run it again later, when vast may list other machines"
    later = f"run it again later; {log} has why"
    return f"{short}, and the search couldn't rent and start more", later


def failure_lines(ended: Ended, machines: str, spent_usd: float) -> list[tuple[str, str]]:
    """A search's failure as at most two lines: what happened, what became of the machines (SHUT_DOWN, MAY_BILL or
    NOT_RENTED) and what was spent, then its `see` line; none under a machine that may still bill, since the closing
    line names the command that ends it."""
    spent = "" if machines == NOT_RENTED else f", {spent_usd:.2f} USD spent"
    see = [("see", ended.see)] if ended.see is not None and machines != MAY_BILL else []
    return [("", f"{ended.happened}; {machines}{spent}"), *see]


def stop_lines(run_id: str, hours: float, now: datetime) -> list[str]:
    """The `stop` line and the one under it: how to stop the run, the run's id shown this once for the command that
    stops it from another terminal, and when each machine's guard shuts it down if the run hasn't ended."""
    until = clock_time(now + timedelta(hours=hours), now)
    return [
        f"Ctrl-C ends the run and shuts down every machine; from another terminal, {command()} down {run_id}",
        f"each machine also shuts itself down at {until} if the run is still going then",
    ]


def place_of(candidate: Candidate, colos: dict[str, str]) -> str:
    """Where a machine is, as a sentence names it: the city its host check reached, else its listing's country."""
    if city := COLOS.get(colos.get(candidate.name, ""), ""):
        return city
    country = candidate.location.split(",")[0]
    if country.startswith("The "):
        return f"the {country.removeprefix('The ')}"
    return f"the {country}" if country in ARTICLED else country


def placed(names: Sequence[str]) -> str:
    """The places of the machines `names` holds, one each, as counts by place, most first, the rest as elsewhere."""
    counts = Counter(names).most_common()
    shown = [f"{count} in {place}" for place, count in counts[:PLACES_SHOWN]]
    rest = sum(count for _, count in counts[PLACES_SHOWN:])
    return joined([*shown, *([f"{rest} elsewhere"] if rest else [])])


def rent_lines(place_dir: Path) -> list[str]:
    """The `rent` line once the seed has passed: the machines it rented, where, and their price an hour."""
    rented = [c for c in records.read(place_dir, records.SEED, Seed).candidates if c.instance_id is not None]
    places = placed([place_of(candidate, {}) for candidate in rented])
    return [f"{counted(len(rented), 'machine')}: {places}, at {sum(c.usd_per_hour for c in rented):.2f} USD/h"]


def _hop_rtts(choice: Choice) -> list[float]:
    """Each hop's median round trip in ms in ring order, the last machine's to the first's, as the bar judges it."""
    edges = {(edge.src, edge.dst): edge.rtt_ms for edge in choice.edges}
    order = choice.order
    return [edges.get((a, b)) or 0.0 for a, b in zip(order, [*order[1:], order[0]], strict=True)]


def ring_rows(place_dir: Path) -> list[HopRow]:
    """The ring table's rows: each machine of the chosen ring in order, its city and its round trip to the next."""
    choice = records.read(place_dir, records.CHOICE, Choice)
    candidates = {c.name: c for c in records.read(place_dir, records.SEED, Seed).candidates}
    colos = {host.name: host.colo or "" for host in records.read(place_dir, records.CHECK, Check).hosts}
    return [
        HopRow(machine=index + 1, place=place_of(candidates[name], colos), rtt_ms=rtt)
        for index, (name, rtt) in enumerate(zip(choice.order, _hop_rtts(choice), strict=True))
    ]


def choose_lines(place_dir: Path) -> list[str]:
    """The `choose` line and the one under it once the choice has passed: the ring's machines by city and how many
    networks they're on, then their round trips: mean and slowest against the bar."""
    choice = records.read(place_dir, records.CHOICE, Choice)
    seed = records.read(place_dir, records.SEED, Seed)
    hosts = records.read(place_dir, records.CHECK, Check).entries()
    rows = ring_rows(place_dir)
    origins = {name: hosts[name].origin if name in hosts else None for name in choice.order}
    networks = {origin.asn if origin is not None else name for name, origin in origins.items()}
    count = counted(len(rows), "machine")
    cities = {row.place for row in rows}
    where = f"{count} in {rows[0].place}" if len(cities) == 1 else f"{count}, {placed([row.place for row in rows])}"
    rtts = [row.rtt_ms for row in rows]
    mean, slowest, bar = sum(rtts) / len(rtts), max(rtts), seed.bar
    return [
        f"{where}, on {counted(len(networks), 'different network') if len(networks) > 1 else 'one network'}",
        (
            f"round trips: mean {mean:.1f} ms, under the {bar.mean_ms:g} ms limit; the slowest, {slowest:.1f} ms, "
            f"under the {bar.ceiling_ms:g} ms limit"
        ),
    ]


def spend_line(spent_usd: float, expected_usd: float | None, usd_per_hour: float, others: int) -> str:
    """The `spend` line: the money so far, the run's expected total when its plan gives one, and the ring's hourly
    price once the machines outside it, `others` of them, shut down."""
    once = f" once the other {counted(others, 'machine')} shut down" if others else ""
    total = f"; about {expected_usd:.0f} USD in all" if expected_usd is not None else ""
    return f"{spent_usd:.2f} USD so far{total}, at {usd_per_hour:.2f} USD/h{once}"


def dataset_totals(workload: Path) -> dict[str, int]:
    """Each dataset's prompts in `workload`, its first occurrences, in the order the workload first names each, the
    warm-ups (WARMUP_PREFIX) left out, since they show no row; `PreconditionError` for a line that doesn't read."""
    asked = requests_in(str(workload), lambda: workload.read_bytes().splitlines(keepends=True), Listed)
    return dict(
        Counter(a.gates_label for _, a in asked if a.occurrence == 0 and not a.gates_label.startswith(WARMUP_PREFIX))
    )


def bench_line(read: Read, setup: Setup) -> str:
    """The `bench` line: the parts in order, each by what it is and its prompts (`part_title`), and the expected spend
    beside the vast balance."""
    prereg = read.prereg
    titles = [
        f"a {prompts}-prompt check" if part.check else f"{prompts} prompts"
        for part in prereg.parts
        if (prompts := planned_requests(read.workloads[part.workload]))
    ]
    parts = ", then ".join(titles) if len(titles) <= SAID_PARTS else f"{len(titles)} parts, the first {titles[0]}"
    return f"{parts}; about {prereg.expected_usd:.0f} USD of your {setup.vast.credit_usd:.2f} USD vast balance"


def part_title(read: Read, part: PartAsked) -> str:
    """What a part is, in a user's words: the check, with its prompts, or the benchmark, with its place among the
    preregistration's parts when another part is the same kind."""
    prompts = planned_requests(read.workloads[part.workload])
    said = f"the {prompts}-prompt check" if part.check else "the benchmark"
    alike = [other for other in read.prereg.parts if other.check == part.check]
    return said if len(alike) == 1 else f"{said} (part {read.prereg.parts.index(part) + 1})"


def part_heading(title: str, planned: int, totals: Mapping[str, int]) -> list[tuple[str, str]]:
    """The lines a part opens with, before its datasets' rows: what it is and its prompts over its datasets, then the
    dataset table's header (`waits.dataset_header`), its measured figures alone."""
    heading = ("measure", f"{title}: {counted(planned, 'prompt')} over {counted(len(totals), 'dataset')}")
    return [heading, ("", dataset_header(False))] if totals else [heading]


def part_said(title: str, entry: PartRecord, took_s: float) -> str:
    """A measured part's line: what it is, its prompts recorded of those planned and its time, the tokens a decode
    step commits (E[C]) and the share of drafts accepted over every class (`waits.overall`), a working check's
    label, the outputs a check flagged and a failed check."""
    rows = [row.summary.acceptance for row in entry.report.classes.values()] if entry.report is not None else []
    figures = [
        said.format(value)
        for said, value in zip(("{:.1f} tokens a step", "{:.0%} of drafts accepted"), overall(rows), strict=True)
        if value is not None
    ]
    working = entry.report is not None and entry.report.label is Label.WORKING_CHECK
    label = "; a working check, not a reported result" if working else ""
    check = f"; check failed: {'; '.join(entry.check)}" if entry.check else ""
    said = ", ".join(figures) or "no drafts yet"
    flags = entry.output_checks.flagged if entry.output_checks is not None else {}
    flagged = f"; outputs flagged: {', '.join(f'{fault} {len(ids)}' for fault, ids in flags.items())}" if flags else ""
    prompts = f"{entry.recorded} of {entry.planned} in {duration(took_s)}"
    return f"{title}: {prompts}; {said}{flagged}{label}{check}"


def entry_rows(entry: PartRecord, totals: Mapping[str, int], expected: Mapping[str, float]) -> list[Dataset]:
    """The rows of a part as its record `entry` reports it, each dataset of `totals` beside its rate in `expected`."""
    report = entry.report
    summaries = {label: row.summary for label, row in report.classes.items()} if report is not None else {}
    return reported_rows(summaries, totals, expected)


def expected_of(ours: PartRecord, theirs: PartRecord) -> dict[str, float]:
    """Each dataset's median rate in tok/s per sequence the published part `ours` expects of the rerun's part
    `theirs`, as the judge projects it onto that part's label and lap, both over every ring whose requests it counts
    (`judge.projected`): none unless both parts are validations."""
    label = theirs.report.label if theirs.report is not None else None
    rates = {
        dataset: projected(row.summary.median_tok_s, ours, label, theirs.lap_ms)
        for dataset, row in (ours.report.classes.items() if ours.report is not None else ())
    }
    return {dataset: rate for dataset, rate in rates.items() if rate is not None}


def compared(
    lines: Lines,
    against: Against | None,
    read: Read,
    parts: Sequence[PartAsked],
    entries: Mapping[str, PartRecord],
) -> None:
    """A published record's rerun's final report, however its run ended: for each of its asked `parts` whose entry
    among `entries` holds a report and which the record in `against` holds as a validation, its title, then each
    dataset's row as the entry reports it beside the rate the published part expects of it (`expected_of`), blank
    where the judge projects none, as on a working check's ring; nothing for a preregistration's run."""
    if against is None:
        return
    for part in parts:
        ours, theirs = against.record.parts.get(part.name), entries[part.name]
        if ours is None or ours.report is None or ours.report.label is not Label.VALIDATION or theirs.report is None:
            continue
        totals = dataset_totals(read.workloads[part.workload])
        lines.step(
            "compare", f"{part_title(read, part)}: each dataset's rate beside the one the published record expects"
        )
        lines.step("", dataset_header(True))
        for row in entry_rows(theirs, totals, expected_of(ours, theirs)):
            lines.step("", dataset_row(row, True))
