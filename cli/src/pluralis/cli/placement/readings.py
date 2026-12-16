"""What a placement step reads from its run before it reaches a box: the seed, refused once the rental's deadline has
passed; the deadline the step keeps to; the candidates the run still holds, and of them those the host check showed
direct, as the network steps use them; the choice, refused once a box it seated is gone or a box it was made without
is direct; and a new folder for one pass of a step's logs. The steps and their usage are `placement.command`'s.
"""

from collections.abc import Collection
from datetime import UTC, datetime
from pathlib import Path

from pluralis.cli.deadline import Deadline
from pluralis.cli.lines import PLACE_COMMAND
from pluralis.cli.placement import cloud, extensions, fleet, network, records
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.rental import rental_label


def now() -> datetime:
    """The time now, in UTC."""
    return datetime.now(UTC)


def logs(run_dir: Path, step: str) -> Path:
    """A new folder for one pass of `step`'s logs, named by the step and the time, so no pass writes over another."""
    return run_dir / network.LOGS / f"{step}-{now().strftime('%Y%m%dT%H%M%S%fZ')}"


def seed(reading: records.Reading) -> Seed:
    """The run's seed record, refused once the rental's deadline has passed: the one a caller fixed (`records.Pinned`),
    else the one read now (`extensions.deadline`)."""
    held = reading.root(records.SEED, Seed)
    if (until := deadline(reading, held)).left_s() <= 0:
        reading.refuse(f"the rental's deadline {until.iso} has passed; run {PLACE_COMMAND} release --all")
    return held


def deadline(reading: records.Reading, held: Seed) -> Deadline:
    """The rental's deadline a step keeps to: the one a caller fixed (`records.Pinned`), else the one read now."""
    return reading.deadline or extensions.deadline(reading.run_dir, held)


def held(reading: records.Reading, seed: Seed) -> list[Candidate]:
    """The seed's candidates the run still holds, under a label its ownership log names that no destroy has proven
    gone (`fleet.Holdings.held`), each one's entry in the seed noted (`Reading.read_entries`), so a step reaches only
    the boxes the run holds and reads only their measurements, which no release or add of another box stales."""
    labels = set(fleet.Holdings(reading.run_dir, rental_label(seed.owner, seed.purpose, seed.run)).held().values())
    return reading.read_entries(records.SEED, seed, [c.name for c in seed.candidates if c.label in labels]).candidates


def chosen(reading: records.Reading, nodes: Collection[str]) -> records.Choice:
    """The run's current choice over the direct candidates the run holds (`nodes`), so one made without one of them,
    as a choice made before an add is, is refused; and refused, naming the choose that seats a ring of what the run
    holds, once a box it seated is no longer among them, so no step reaches a released box."""
    choice = reading.current(records.CHOICE, records.Choice, held=nodes)
    if gone := [name for name in choice.order if name not in nodes]:
        seated = f"{', '.join(gone)} of the chosen ring {'is' if len(gone) == 1 else 'are'} gone from the run"
        reading.refuse(f"refused: {seated}; run {PLACE_COMMAND} choose --run-dir {reading.run_dir}")
    return choice


def checked_direct(run_dir: Path) -> list[str]:
    """The boxes the check record in `run_dir` found direct, each the run has released since among them, which a
    later step's verdict counts (`sites.short_after`); read once that step has read the record as current."""
    return [host.name for host in records.read(run_dir, records.CHECK, records.Check).hosts if host.direct]


def nodes(reading: records.Reading, seed: Seed) -> dict[str, network.Node]:
    """The candidates the run still holds (`held`) that the host check showed direct, as the network steps reach them
    over ssh from this machine, whose address the run's AWS groups and GCP rules admit first as measured now
    (`cloud.admit_here`), so a step run from another network than the last one's still reaches its cloud boxes, and
    again wherever it moves while the step runs, after a call to one of them fails (`cloud.readmitting`), each provider
    call within what is left of the deadline the step keeps to (`deadline`); a ring's run and setup gate first, so
    their setup, driver and stages reach the boxes on this admission too."""
    readmit = cloud.admit_here(cloud.releasing_providers(seed, deadline(reading, seed))).readmit
    candidates = held(reading, seed)
    checks = reading.current(records.CHECK, records.Check, held=[c.name for c in candidates]).entries()
    found: dict[str, network.Node] = {}
    for candidate in candidates:
        check = checks.get(candidate.name)
        if check is None or not check.direct or check.probe_port is None or check.burst_port is None:
            continue
        box = fleet.box_of(candidate, fleet.keys_of(reading.run_dir, seed), readmit)
        found[candidate.name] = network.Node(
            name=candidate.name,
            box=box,
            ip=box.host,
            probe_port=check.probe_port,
            probe_public=candidate.tcp_ports[str(check.probe_port)],
            burst_port=check.burst_port,
            burst_public=candidate.tcp_ports[str(check.burst_port)],
        )
    return found
