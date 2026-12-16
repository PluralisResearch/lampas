"""A session's commands on its ring's links: `shape` runs every link between two boxes of the kept ring at a rate and
a one-way delay, `links` measures every hop and judges it against that shape, and `unshape` takes the shape off, so
one session serves a part on the network as it is and a part on links of a known rate and delay, on the same boxes.

Usage, from the repository root, on a session `tools/ring-run setup` set up:

    op run --env-file FILE -- tools/ring-run shape --place-dir DIR --run-dir DIR --mbit-s RATE --delay-ms DELAY
    op run --env-file FILE -- tools/ring-run links --place-dir DIR --run-dir DIR [--connects N] [--iperf-s S]
        [--omit-s S] [--rates]
    op run --env-file FILE -- tools/ring-run unshape --place-dir DIR --run-dir DIR

`shape` gives each box the script that shapes what it sends to every other box of the ring on the ring link's port
(`link_shape.shape_script`), each peer at the address its stage is dialled on and the one it binds, as the session's
plan names them, all boxes at once. A box whose script fails holds none of the shape, and the command then takes it
off every box again, so a ring is shaped on every box or on none; it refuses, before any box is reached, a ring whose
plan names an address that isn't IPv4 or gives two boxes one address, since a box tells its peers' links apart by
their addresses. `unshape` asks every box to drop the shape, whatever it holds (`link_shape.CLEAR`). The session's
record of its links (`link_shape.Links`, LINKS_FILE in its folder) names every box before the first is reached and
again once each has answered, so a command that stops midway leaves the boxes it may have changed named, and a part
is refused while any is (`ring_part.part_problems`); a part sent under a record keeps a copy of it in its folder.

`links` measures every hop of the ring both ways on the ring link's port (`link_measure`): its connect round trip
there beside the one to the probe port, which no shape touches, and iperf3's rate at one stream and at four. Under a
shape each hop is judged against it and the command exits 1 when one is outside its band; with none it records the
network's own round trips, and its rates only given `--rates`, since iperf3 at an unshaped link's own rate carries
tens of GB a hop. Each measure's record and its boxes' logs go under LINKS_DIR in the session's folder.

Each command holds the session's folder, so it never runs beside a part or the teardown and a part's stages never
hold the link's port while a measure needs it, and holds the placement, as a probe part does. Before any box is
reached every box's owner is read through its provider, and again on each box just before its script runs
(`ring_teardown.owned_box`). Shaping needs root's `tc` and the kernel's netem on each box, which a cloud box has and
a vast container, with no right to its network's queues, does not; such a box refuses the script in tc's own words.

Exit 0 when the command did what it says; 1 when a box refused the shape or a hop is outside it, the ring left up; 2
when refused before acting; 3 when a provider call failed (`ring_session.main`, which runs these commands).
"""

import argparse
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import link_measure, ring_probe
from pluralis.cli.box import unread
from pluralis.cli.durable import made, replaced
from pluralis.cli.lines import say
from pluralis.cli.link_measure import Measured, Terms
from pluralis.cli.link_shape import (
    CLEAR,
    MOST_PEERS,
    Links,
    Peer,
    Shape,
    place,
    read_links,
    shape_script,
    write_links,
)
from pluralis.cli.placement import cloud, readings, records
from pluralis.cli.placement.extend import HOLDERS
from pluralis.cli.plan import read_plan
from pluralis.cli.provider import Provider
from pluralis.cli.provision import EXIT_FAIL, EXIT_PASS, checked_key, found_cli, held
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_part import read_session
from pluralis.cli.ring_probe import Seat
from pluralis.cli.ring_run import MODELS, PROBED, RECORD_FILE, SESSION_HOLDERS, Placed, disowned, placed_ring
from pluralis.cli.ring_serving import RunRecord, serving
from pluralis.cli.ring_teardown import owned_box, ring_providers
from pluralis.cli.stops import Threads
from pluralis.cli.vast import Vast

COMMANDS: Final = frozenset({"shape", "unshape", "links"})
# why: in the session's folder, each command's logs by box and each measure's record
LINKS_DIR: Final = "links"
# units: seconds a box's shape or its removal may take, a few dozen tc calls, asked again within it while the call
# gets no answer
SCRIPT_TIMEOUT_S: Final = 120.0
# units: characters of a failed script's last line said in the command's line, which names tc's own refusal
LAST_WORDS_CHARS: Final = 200
# why: an address a stage binds to listen on every interface names no box, so no peer's filter matches it
ANY_ADDRESS: Final = "0.0.0.0"  # noqa: S104  # why: read from a plan to leave it out, never bound here


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionRing:
    """The session's ring as a link command reaches it: the placement's ring, each box's seat on the addresses the
    session's plan gives its stage, in ring order, and the providers its boxes' owners are read through."""

    placed: Placed
    seats: list[Seat]
    providers: Mapping[str, Provider]


def session_ring(place_dir: Path, run_dir: Path, vastai: str | None) -> SessionRing | None:
    """The ring of the session in `run_dir`, whose run the placement serves, as a part reads it
    (`ring_session.ran`): every box's owner read through its provider and this machine's address admitted to the
    run's clouds; None, its line said, when a box isn't this rental's. `PreconditionError` for no session there, a
    placement serving another run, a deadline passed or a session whose setup wrote no plan, which names each
    stage's addresses."""
    session = read_session(run_dir)
    record = msgspec.json.decode((run_dir / RECORD_FILE).read_bytes(), type=RunRecord)
    if (other := serving(place_dir)) is None or other.run_dir != str(run_dir):
        reason = f"{place_dir} serves no session in {run_dir}"
        raise PreconditionError(reason)
    models = PROBED if session.probe_only else MODELS
    placed = placed_ring(place_dir, served=[box[0] for box in record.boxes.values()], models=models)
    if placed.deadline.bound(math.inf) == 0:
        reason = f"the rental's deadline {placed.deadline.iso} has passed"
        raise PreconditionError(reason)
    if not (run_dir / "plan.json").is_file():
        reason = f"the session's setup in {run_dir} wrote no plan, which names each link's addresses"
        raise PreconditionError(reason)
    vast = Vast(cli=found_cli(vastai or placed.seed.vastai), deadline=placed.deadline)
    providers = ring_providers(placed.seed, vast)
    if theirs := disowned(placed, providers):
        say(f"{'; '.join(theirs)}; no link command reaches the ring")
        return None
    placed = placed.readmitted(cloud.admit_here(providers).readmit)
    seats = ring_probe.seats_of(placed.boxes, read_plan(run_dir / "plan.json"))
    return SessionRing(placed=placed, seats=seats, providers=providers)


def scripts_of(shape: Shape, seats: Sequence[Seat]) -> dict[str, str]:
    """Each box's shape script by role (`link_shape.shape_script`): its peers are every other seat, each at the
    address it advertises and the one it binds with the port its listener is dialled on there, and its own listener
    is on the port it binds. `PreconditionError`, before any box is reached, for a ring of one box or of more than
    MOST_PEERS + 1, an address that is no IPv4 address and port, a box the plan gives no address of its own, or an
    address two boxes share, since a box tells its peers' links apart by their addresses."""
    if not 1 <= len(seats) - 1 <= MOST_PEERS:
        reason = f"refused: a ring of {len(seats)} boxes; a box shapes its links to 1 to {MOST_PEERS} peers"
        raise PreconditionError(reason)
    named = {seat.role: [a for a in dict.fromkeys((seat.advertise, seat.bind)) if a is not None] for seat in seats}
    if unmatched := sorted(address for found in named.values() for address in found if place(address) is None):
        reason = f"refused: {', '.join(unmatched)} is no IPv4 address and port, which a link's shape matches"
        raise PreconditionError(reason)
    places = {
        role: tuple(spot for address in found if (spot := place(address)) is not None and spot[0] != ANY_ADDRESS)
        for role, found in named.items()
    }
    if nowhere := [role for role, found in places.items() if not found]:
        reason = f"refused: the plan gives the {', '.join(nowhere)} no address of its own for a peer to match"
        raise PreconditionError(reason)
    held_by = Counter(address for found in places.values() for address in {address for address, _ in found})
    if shared := sorted(address for address, boxes in held_by.items() if boxes > 1):
        reason = f"refused: boxes of the ring share {', '.join(shared)}, so no box can tell their links apart"
        raise PreconditionError(reason)
    return {
        seat.role: shape_script(
            shape,
            # why: every bind address matched `place` above, so its port is the digits after its last colon
            int(seat.bind.rpartition(":")[2]),
            [Peer(name=peer.name, places=places[peer.role]) for peer in seats if peer.role != seat.role],
        )
        for seat in seats
    }


def _last_words(log: Path) -> str:
    """The last line that isn't blank of a box's script log, printable and at most LAST_WORDS_CHARS, which names why
    a script failed in the box's own words; `nothing printed` when it holds none."""
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.is_file() else []
    words = next((line.strip() for line in reversed(lines) if line.strip()), "nothing printed")
    return "".join(char if char.isprintable() else "?" for char in words)[-LAST_WORDS_CHARS:]


def on_boxes(ring: SessionRing, scripts: Mapping[str, str], logs: Path, what: str) -> dict[str, str]:
    """Each of `scripts`, by role, run as root on its box, the boxes at once, each box's owner read from its provider
    just before (`owned_box`), its output kept in `logs` by role, and a call that got no answer asked again within
    SCRIPT_TIMEOUT_S and the rental's deadline, which a script that replaces its own work allows: why each box that
    didn't take its script didn't, by role, empty when every box did."""

    def one(role: str) -> str | None:
        box = replace(owned_box(ring.providers, ring.placed.boxes[role]), deadline=ring.placed.deadline)
        if (why := box.refusal()) is not None:
            return why
        wait, log = box.wait(SCRIPT_TIMEOUT_S), logs / f"{role}.log"
        status = box.tried(
            lambda: box.ssh("bash -s", script=scripts[role], timeout_s=wait.left_s(), log=log),
            wait,
            what=f"{what} on the {role}",
            again=unread,
        )
        return None if status == 0 else f"exit {status}: {_last_words(log)}"

    with Threads(len(scripts)) as pool:
        whys = list(pool.map(one, scripts))
    return {role: why for role, why in zip(scripts, whys, strict=True) if why is not None}


def shaped(ring: SessionRing, run_dir: Path, shape: Shape) -> int:
    """The `shape` command once the ring is read: every box given its script at once, the session's record naming
    every box unsure before the first is reached and none once each took its script. A box that didn't fails the
    command, each said in one line, and the shape is then taken off every box, the record naming the boxes whose
    removal wasn't seen; the exit status."""
    scripts = scripts_of(shape, ring.seats)
    now = readings.now()
    logs = made(run_dir / LINKS_DIR / f"shape-{now.strftime(records.TRACE_STAMP)}")
    write_links(run_dir, Links(utc=now.isoformat(), shape=shape, unsure=list(scripts)))
    failed = on_boxes(ring, scripts, logs, "the shape")
    if not failed:
        write_links(run_dir, Links(utc=readings.now().isoformat(), shape=shape, unsure=[]))
        say(f"shaped: the ring's {len(scripts)} boxes send every ring link at {shape.words}; logs in {logs}")
        return EXIT_PASS
    for role, why in failed.items():
        say(f"failed: the {role} took no shape ({why})")
    left = on_boxes(ring, dict.fromkeys(scripts, CLEAR), made(logs / "undo"), "the shape's removal")
    write_links(run_dir, Links(utc=readings.now().isoformat(), shape=None, unsure=list(left)))
    for role, why in left.items():
        say(f"failed: the shape's removal from the {role} wasn't seen ({why}); run tools/ring-run unshape")
    say(f"failed: the ring is left unshaped, since {len(failed)} of its boxes took no shape; logs in {logs}")
    return EXIT_FAIL


def unshaped(ring: SessionRing, run_dir: Path) -> int:
    """The `unshape` command once the ring is read: every box asked to drop the shape at once, whatever the record
    says it holds, the record naming every box unsure before the first is reached and afterwards only those whose
    removal wasn't seen, each said in one line; the exit status."""
    roles, now = list(ring.placed.boxes), readings.now()
    logs = made(run_dir / LINKS_DIR / f"unshape-{now.strftime(records.TRACE_STAMP)}")
    write_links(run_dir, Links(utc=now.isoformat(), shape=None, unsure=roles))
    left = on_boxes(ring, dict.fromkeys(roles, CLEAR), logs, "the shape's removal")
    write_links(run_dir, Links(utc=readings.now().isoformat(), shape=None, unsure=list(left)))
    for role, why in left.items():
        say(f"failed: the shape's removal from the {role} wasn't seen ({why}); run tools/ring-run unshape again")
    if not left:
        say(f"unshaped: none of the ring's {len(roles)} boxes shapes a link")
    return EXIT_FAIL if left else EXIT_PASS


def measure(ring: SessionRing, place_dir: Path, run_dir: Path, terms: Terms) -> int:
    """The `links` command once the ring is read: every hop measured both ways on the ring link's port and judged
    against the shape the session's record holds (`link_measure.measured`), each hop a line, the record under
    LINKS_DIR. `PreconditionError` while the record names a box unsure, since no one shape then describes the ring,
    or for a box of the ring the host check gave no probe port. The exit status, EXIT_FAIL when a box couldn't be
    prepared, a measure was refused, or a hop is outside the shape."""
    links = read_links(run_dir)
    if links is not None and links.unsure:
        reason = (
            f"refused: the links' shape isn't shown on {', '.join(links.unsure)}; run tools/ring-run shape or "
            "unshape first"
        )
        raise PreconditionError(reason)
    shape = None if links is None else links.shape
    reading = records.Reading(place_dir, pinned=ring.placed.pinned)
    nodes, order = readings.nodes(reading, readings.seed(reading)), [seat.name for seat in ring.seats]
    if missing := [name for name in order if name not in nodes]:
        reason = f"refused: the host check gave {', '.join(missing)} no probe port to measure beside the link's"
        raise PreconditionError(reason)
    spots: dict[str, tuple[str, int, int]] = {}
    for seat in ring.seats:
        dialled, bound = place(seat.advertise or seat.bind), place(seat.bind)
        if dialled is None or bound is None:
            reason = f"refused: the plan gives {seat.name} no IPv4 address and port for its link"
            raise PreconditionError(reason)
        spots[seat.name] = (dialled[0], bound[1], dialled[1])
    probes = {name: nodes[name] for name in order}
    now = readings.now()
    stem = made(run_dir / LINKS_DIR) / f"measure-{now.strftime(records.TRACE_STAMP)}"
    prepared, hops = link_measure.measured(
        probes,
        link_measure.link_nodes(probes, spots),
        order,
        shape,
        terms=terms,
        logs=stem,
        left_s=ring.placed.deadline.left_s,
    )
    passed = not any(prepared.values()) and not any(hop.problems for hop in hops)
    record = Measured(
        utc=now.isoformat(),
        shape=shape,
        connects=terms.connects,
        iperf_s=terms.iperf_s,
        omit_s=terms.omit_s,
        prepared=prepared,
        hops=hops,
        passed=passed,
    )
    replaced(stem.with_suffix(".json"), msgspec.json.format(msgspec.json.encode(record)).decode() + "\n")
    for name, why in prepared.items():
        if why is not None:
            say(f"failed: {name} was not prepared: {why}")
    for hop in hops:
        say(link_measure.line(hop, shape))
    under = "with no shape on" if shape is None else f"under {shape.words}"
    outside = sum(bool(hop.problems) for hop in hops)
    verdict = f"{outside} of {len(hops)} hops fail" if outside else f"all {len(hops)} hops measured"
    say(f"{'measured' if passed else 'failed'}: {verdict} {under}; record in {stem.with_suffix('.json')}")
    return EXIT_PASS if passed else EXIT_FAIL


def run(args: argparse.Namespace) -> int:
    """One of COMMANDS on the session `args` names, the vast key checked, the session's folder and the placement
    held for its whole length, so no part, teardown or `place extend` acts on the ring meanwhile; EXIT_FAIL, the
    line said, when a box of the ring isn't this rental's."""
    checked_key()
    place_dir, run_dir = args.place_dir.resolve(), args.run_dir.resolve()
    with held(run_dir, command=SESSION_HOLDERS), held(place_dir, command=HOLDERS):
        ring = session_ring(place_dir, run_dir, args.vastai)
        if ring is None:
            return EXIT_FAIL
        if args.command == "shape":
            return shaped(ring, run_dir, Shape(mbit_s=args.mbit_s, delay_ms=args.delay_ms))
        if args.command == "unshape":
            return unshaped(ring, run_dir)
        terms = Terms(connects=args.connects, iperf_s=args.iperf_s, omit_s=args.omit_s, rates=args.rates)
        return measure(ring, place_dir, run_dir, terms)
