"""`place extend` (PLACE-31): the rental's deadline moved only once every box's guard reads back the new
instant, and every refusal before any guard moves. Placement's fake boxes and stand-in vast CLI (`conftest.py`): a
box's guard answers through its log, which the stand-in ssh prints, as the guard's own lines say it armed or extended,
and a stand-in guard beside the test (`guarding`) says it extended once the extension file the command writes on the
box names the new instant.
"""

import contextlib
import io
import json
import re
import threading
import time
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath

import pytest
from msgspec import structs

from pluralis.cli import guard, ring_run
from pluralis.cli.box import COPY_TIMEOUT_S, SSH_SLACK_S
from pluralis.cli.console import Lines
from pluralis.cli.part_watch import Watch
from pluralis.cli.placement import command, extend, extensions, records, seed_records
from pluralis.cli.placement.records import Sighting
from pluralis.cli.placement.seed_records import Candidate
from pluralis.cli.provision import held

# why: the fake boxes' instances as the stand-in vast lists them, b<n> as 7000 + n under its candidate's label
RING = ("b1", "b2", "b3")
# units: seconds. Each box's guard ends it this long after the rental's deadline, a teardown's copy and its ssh slack
GRACE_S = int(COPY_TIMEOUT_S + SSH_SLACK_S)
# units: USD. The fake placement's seed estimates 0.30, and each of its three boxes costs 0.10 an hour, so an hour more
# comes to 0.30 + 3 x 0.10 = 0.60, plus each box's download of 8 one-byte verify frames a second at 0.001 a GB,
# 3 x 8 x 3,600 x 1e-9 x 0.001 = 8.64e-8, and its upload of as many at 0.002 a GB, 1.728e-7; a second hour adds as
# much again to the first's
HOUR_MORE_USD = 0.60 + 8.64e-8 + 1.728e-7
TWO_HOURS_USD = 0.90 + 2 * (8.64e-8 + 1.728e-7)
# units: USD. Two estimates match when they differ by under a tenth of the download's share, so a lost download or
# upload fails
SPEND_TOLERANCE_USD = 1e-9
# why: the box's guard's extension file, in its home folder, where the stand-in ssh runs the extension's command
EXTENSION = PurePosixPath(guard.GUARD_EXTENSION).name
# units: seconds. How often a stand-in guard looks at its extension file, and how long the extension waits for a
# guard's word, a hundredth of the box's 70 s, so a guard that never moves fails its box in under a second
GUARD_LOOK_S = 0.01
GUARD_WAIT_S = 0.7


def placement(net, vast: Path, *, seconds: float = 3600.0) -> tuple[Path, int]:
    """The fake placement of b1, b2 and b3 with its deadline `seconds` away, each box listed running at its ssh address
    beside another owner's box: the placement's folder and its deadline in whole UTC seconds."""
    place_dir = net.placed(vast, seconds=seconds)
    rows = [net.other] + [
        {
            "id": candidate.instance_id,
            "label": candidate.label,
            "actual_status": "running",
            "intended_status": "running",
            "public_ipaddr": "127.0.0.1",
            "ports": {"22/tcp": [{"HostPort": str(candidate.ssh_port)}]},
            "end_date": time.time() + 30 * 86400.0,
        }
        for candidate in net.candidates.values()
    ]
    (vast / "instances.json").write_text(json.dumps(rows))
    seed = records.read(place_dir, records.SEED, seed_records.Seed)
    return place_dir, int(datetime.fromisoformat(seed.deadline_utc).timestamp())


def _guard(home: Path, candidate: Candidate, stop: threading.Event) -> None:
    """The box's guard as it reads its extension file (`guard.GUARD_SCRIPT`): each new instant written there is said
    as the one it destroys the box at, after the line it armed with."""
    said = None
    while not stop.wait(GUARD_LOOK_S):
        later = (home / EXTENSION).read_text().strip() if (home / EXTENSION).is_file() else said
        if later != said:
            said = later
            moved = f"extended: instance {candidate.instance_id} labelled {candidate.label} destroys itself at {later}"
            with (home / "deadline-guard.log").open("a") as log:
                log.write(f"2026-11-12T00:00:00Z {moved}\n")


@contextlib.contextmanager
def guarding(net, names: Sequence[str]) -> Iterator[None]:
    """The guards of `names`' boxes reading their extension files through the block (`_guard`); the other boxes'
    guards read nothing, as a guard that died does."""
    stop = threading.Event()
    threads = [threading.Thread(target=_guard, args=(net.homes[n], net.candidates[n], stop)) for n in names]
    for thread in threads:
        thread.start()
    try:
        yield
    finally:
        stop.set()
        for thread in threads:
            thread.join()


def extended(place_dir: Path, max_usd: str = "5") -> int:
    """`extend` of the placement by one hour under a ceiling of `max_usd` USD."""
    return command.main(["extend", "--run-dir", str(place_dir), "--hours", "1", "--max-usd", max_usd])


def extended_quickly(place_dir: Path) -> int:
    """`extend` of the placement by one hour under a ceiling of 5 USD, each guard's word looked for every GUARD_LOOK_S
    for up to GUARD_WAIT_S."""
    args = command.parse_arguments(["extend", "--run-dir", str(place_dir), "--hours", "1", "--max-usd", "5"])
    return extend.extend_step(args, guard_wait_s=GUARD_WAIT_S, guard_poll_s=GUARD_LOOK_S)


def events(place_dir: Path) -> list[extensions.Extension]:
    """The extension log's lines."""
    return records.lines(place_dir, extensions.EXTENSIONS, extensions.Extension)


@pytest.mark.model
@pytest.mark.assertion("PLACE-31")
@pytest.mark.parametrize(
    ("rounds", "outcome", "spent"),
    [
        pytest.param(
            [RING],
            ([0], 3600, [("asked", 1), ("confirmed", 1)], []),
            [HOUR_MORE_USD] * 2,
            id="every-guard-confirms",
        ),
        pytest.param(
            [("b1", "b3")],
            ([3], 0, [("asked", 1), ("unconfirmed", 1)], ["7002"]),
            [HOUR_MORE_USD] * 2,
            id="one-guard-keeps-its-instant",
        ),
        pytest.param(
            [("b1", "b3"), ("b2",)],
            ([3, 0], 3600, [("asked", 1), ("unconfirmed", 1), ("asked", 1), ("confirmed", 1)], []),
            [HOUR_MORE_USD] * 4,
            id="a-rerun-finishes-the-extension",
        ),
        pytest.param(
            [RING, RING],
            ([0, 0], 7200, [("asked", 1), ("confirmed", 1), ("asked", 2), ("confirmed", 2)], []),
            [HOUR_MORE_USD] * 2 + [TWO_HOURS_USD] * 2,
            id="a-second-extension-adds-to-the-first",
        ),
    ],
)
def test_extend_moves_the_deadline_only_once_every_guard_reads_back_the_new_instant(
    fake_net, tmp_path, disk_order, rounds, outcome, spent
):
    """extend --hours 1 writes every box's extension file for the deadline an hour on plus the guard's 660 s grace, and
    the ring launcher's deadline moves by that hour only once all three guards say they read it; a guard that never
    reads its file leaves the deadline as it was, exit 3, its box named in the log, and a rerun once that guard reads
    again asks the same instant and confirms it; a second extension adds its hour and its spend to the first's. Every
    ask is logged with the run's spend to the new instant, and the log and its folder are on the disk itself before
    the first call reaches a box. A deadline moved on two guards of
    three would run the session's parts into the third box's destroy; one never moved would cut the session at the
    seed's hours; a rerun that added its hour again would leave the moved guards behind; a second extension priced or
    timed from the seed would pass its ceiling or ask an instant already held; an ask a power loss could take would
    leave a guard past any instant the records name."""
    net = fake_net(list(RING))
    place_dir, deadline = placement(net, tmp_path / "vast")

    statuses = []
    for names in rounds:
        with guarding(net, names):
            statuses.append(extended_quickly(place_dir))
    log = events(place_dir)

    moved = ring_run.placed_ring(place_dir).deadline.utc - deadline
    asked = [(line.event, (line.guard_utc - deadline - GRACE_S) / 3600) for line in log]
    before_box = disk_order.events[: disk_order.events.index(("box", 0))]
    flushed = {
        name: ("synced", (place_dir / name).stat().st_ino) in before_box for name in (extensions.EXTENSIONS, ".")
    }
    assert (statuses, moved, asked, sorted(log[-1].unconfirmed)) == outcome
    assert ([line.estimate_usd for line in log], flushed) == (
        pytest.approx(spent, abs=SPEND_TOLERANCE_USD),
        {extensions.EXTENSIONS: True, ".": True},
    )


@pytest.mark.model
@pytest.mark.assertion("PLACE-31")
def test_a_box_holding_a_later_instant_keeps_it_and_is_named_unconfirmed(fake_net, tmp_path):
    """With b2's extension file already holding an instant an hour past the one asked, as a later extension leaves it
    before a dead controller's ssh lands, extend writes nothing over it: b2's file keeps the later instant, b2 is named
    unconfirmed and the command exits 3, the deadline unmoved. One that wrote the earlier instant over it would have a
    restarted container's guard, which arms from that file, end b2 an hour before every record says it ends."""
    net = fake_net(list(RING))
    place_dir, deadline = placement(net, tmp_path / "vast")
    later = f"{deadline + 7200 + GRACE_S}\n"
    (net.homes["b2"] / EXTENSION).write_text(later)

    with guarding(net, RING):
        status = extended_quickly(place_dir)

    assert (status, (net.homes["b2"] / EXTENSION).read_text(), sorted(events(place_dir)[-1].unconfirmed)) == (
        3,
        later,
        ["7002"],
    )
    assert ring_run.placed_ring(place_dir).deadline.utc == deadline


@pytest.mark.model
@pytest.mark.assertion("PLACE-31")
@pytest.mark.assertion("PLACE-32")
@pytest.mark.usefixtures("no_cloud_accounts")
def test_a_check_after_a_confirmed_extension_reads_each_guard_at_the_new_instant(
    fake_net, tmp_path, whois, trace_url, capsys
):
    """A check after an hour's extension every guard confirmed reads each guard against the new instant, finds all
    three armed and destroys none of the run's boxes, under an environment that names no cloud account, since a run
    with no cloud box reaches none. A check that read the seed's deadline would call each moved guard unguarded and
    destroy every box the extension had just kept for the session; one that built a GCP client for every run would
    refuse every vast-only ring for a project it never uses."""
    net = fake_net(list(RING))
    vast = tmp_path / "vast"
    place_dir, _ = placement(net, vast)
    with guarding(net, RING):
        extended_quickly(place_dir)

    command.main(["check", "--run-dir", str(place_dir), "--trace-url", trace_url, "--whois", whois])

    refused = [line for line in capsys.readouterr().out.splitlines() if "refused:" in line]
    assert sorted(row["id"] for row in json.loads((vast / "instances.json").read_text())) == [5555, 7001, 7002, 7003]
    assert refused == []


def listed_as(vast: Path, instance: int, **fields: object) -> None:
    """The stand-in provider's row of `instance` with `fields` changed, or gone when `fields` is empty."""
    listing = vast / "instances.json"
    rows = {row["id"]: row for row in json.loads(listing.read_text())}
    rows[instance] = rows[instance] | fields
    listing.write_text(json.dumps([row for row in rows.values() if fields or row["id"] != instance]))


def asked_two_hours(place_dir: Path, deadline: int) -> None:
    """An extension to two hours past `deadline` asked and never confirmed, as an extend that stopped leaves one."""
    asked = extensions.Extension(
        utc="2026-11-12T00:00:00+00:00",
        event="asked",
        deadline_utc=datetime.fromtimestamp(deadline + 7200, UTC).isoformat(),
        guard_utc=deadline + 7200 + GRACE_S,
        max_usd=5.0,
        estimate_usd=0.9,
        boxes={"7001": "b1"},
    )
    records.append(place_dir, extensions.EXTENSIONS, [asked])


def stray(vast: Path) -> None:
    """A box the provider lists under the run's ninth label, which the seed never named, as a create whose answer was
    lost leaves one."""
    listing = vast / "instances.json"
    rows = json.loads(listing.read_text())
    listing.write_text(json.dumps([*rows, rows[-1] | {"id": 7009, "label": "erfan-place-0a1b2c3d-9"}]))


def passed(place_dir: Path) -> None:
    """The seed's deadline a second ago."""
    seed = records.read(place_dir, records.SEED, seed_records.Seed)
    ago = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    records.write(place_dir, records.SEED, structs.replace(seed, deadline_utc=ago))


# why: each fault the refusal table puts the placement in, given its folder, the provider's, its deadline and the
# test's exit stack
FAULTS = {
    "none": lambda place, vast, deadline, stack: None,
    "passed": lambda place, vast, deadline, stack: passed(place),
    "host-ends": lambda place, vast, deadline, stack: listed_as(vast, 7002, end_date=deadline + 3600),
    "no-host-end": lambda place, vast, deadline, stack: listed_as(vast, 7002, end_date=None),
    "relabelled": lambda place, vast, deadline, stack: listed_as(vast, 7002, label="erfan-place-0a1b2c3d-7"),
    "starting": lambda place, vast, deadline, stack: listed_as(vast, 7003, actual_status="loading"),
    "unlisted": lambda place, vast, deadline, stack: listed_as(vast, 7003),
    "stray": lambda place, vast, deadline, stack: stray(vast),
    "pending": lambda place, vast, deadline, stack: asked_two_hours(place, deadline),
    "listing-fails": lambda place, vast, deadline, stack: (vast / "listing-fails").touch(),
    "locked": lambda place, vast, deadline, stack: stack.enter_context(held(place, command="tools/ring-run")),
    "added": lambda place, vast, deadline, stack: records.append(place, extensions.ADDITIONS, [ADDED]),
}
# why: a `place add` of one more box at 0.25 USD, logged before the extension, which it prices with the rest
ADDED = extensions.Addition(utc="2026-11-24T00:00:00+00:00", names=["c4"], guard_utc=0, estimate_usd=0.25, max_usd=5)


@pytest.mark.model
@pytest.mark.assertion("PLACE-31")
@pytest.mark.parametrize(
    ("fault", "max_usd", "logged", "reason"),
    [
        pytest.param("none", "0.5", 0, r"about 0\.60 USD .* cap of 0\.50", id="a-spend-over-the-ceiling"),
        pytest.param("added", "0.8", 0, r"about 0\.85 USD .* cap of 0\.80", id="an-addition-over-the-ceiling"),
        pytest.param("passed", "5", 0, "deadline .* has passed", id="a-deadline-passed"),
        pytest.param("host-ends", "5", 0, "b2's host ends its rental of the machine", id="a-host-that-ends-first"),
        pytest.param("no-host-end", "5", 0, "record of b2 gives no end of its host's", id="a-host-with-no-end"),
        pytest.param("relabelled", "5", 0, r"b2 \(7002\) carries the label", id="a-box-under-another-label"),
        pytest.param("starting", "5", 0, r"b3 \(7003\) is listed starting", id="a-box-not-running"),
        pytest.param("unlisted", "5", 0, r"b3 \(7003\) is not in its provider's listing", id="a-box-not-listed"),
        pytest.param("stray", "5", 0, r"\(7009\) is held but no candidate names it", id="a-box-no-candidate-names"),
        pytest.param("pending", "5", 1, r"unconfirmed.*--hours 2 or more", id="a-later-extension-unconfirmed"),
        pytest.param("listing-fails", "5", 0, "no guard moved", id="a-provider-call-that-fails"),
        pytest.param("locked", "5", 0, "holds", id="a-placement-a-ring-run-holds"),
    ],
)
def test_extend_is_refused_in_one_line_before_any_guard_moves(
    fake_net, tmp_path, capsys, fault, max_usd, logged, reason
):
    """extend is refused, exit 2, in one line naming why, before it logs an ask or reaches a box: a spend over the
    ceiling, an added box's spend among it, a deadline that has passed, a host whose own rental ends before the new
    guard instant or whose record gives no end, a held box its provider lists under another label, starting or not at
    all, a held box no candidate names, an earlier extension to a later instant still unconfirmed, a provider call
    that fails, and a placement a ring-run command holds. An extend that went on would move some guards and miss a
    box, leave a guard past the instant a host stops its box, outrun the ceiling, price the run without a box an add
    rented, touch a box that may not be the run's, or move guards under a part that is still running."""
    net = fake_net(list(RING))
    vast = tmp_path / "vast"
    place_dir, deadline = placement(net, vast)

    with contextlib.ExitStack() as stack:
        FAULTS[fault](place_dir, vast, deadline, stack)
        status = extended(place_dir, max_usd)
    said = capsys.readouterr().out.splitlines()[-1].split(" ", 1)[1]

    assert (status, re.match(r"refused: (?!refused)", said) is not None, re.search(reason, said) is not None) == (
        2,
        True,
        True,
    )
    assert (len(events(place_dir)), list((place_dir / "logs").glob("extend-*"))) == (logged, [])


# why: each state of the placement a check is refused in, given its folder, its deadline and the test's exit stack
CHECK_FAULTS = {
    "unconfirmed": lambda place, deadline, stack: asked_two_hours(place, deadline),
    "unconfirmed-past": lambda place, deadline, stack: (asked_two_hours(place, deadline), passed(place)),
    "extending": lambda place, deadline, stack: stack.enter_context(held(place, command=extend.HOLDERS)),
}


@pytest.mark.model
@pytest.mark.assertion("PLACE-31")
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        pytest.param("unconfirmed", "extension to .* is unconfirmed", id="an-extension-unconfirmed"),
        pytest.param("unconfirmed-past", "extension to .* is unconfirmed", id="unconfirmed-past-its-deadline"),
        pytest.param("extending", "check, add, extend or release command holds", id="an-extend-running"),
    ],
)
def test_a_check_is_refused_while_an_extension_runs_or_is_unconfirmed(
    fake_net, tmp_path, capsys, whois, trace_url, fault, reason
):
    """A check run while an extension to two hours on is asked and unconfirmed, that one with the seed's deadline
    passed too, or while an extend holds the placement, is refused, exit 2, in one line, before it reads any guard, its
    record and every box left as they were. A check that went on would read each moved guard against the old instant,
    call it unguarded and destroy its box mid-session, or write a refusal over the check record later steps read."""
    net = fake_net(list(RING))
    vast = tmp_path / "vast"
    place_dir, deadline = placement(net, vast)
    before = (place_dir / records.CHECK).read_bytes()

    with contextlib.ExitStack() as stack:
        CHECK_FAULTS[fault](place_dir, deadline, stack)
        status = command.main(["check", "--run-dir", str(place_dir), "--trace-url", trace_url, "--whois", whois])
    said = capsys.readouterr().out.splitlines()[-1].split(" ", 1)[1]

    assert (status, re.match(f"refused: (?!refused).*{reason}", said) is not None) == (2, True)
    assert ((place_dir / records.CHECK).read_bytes(), list((place_dir / "logs").glob("check*"))) == (before, [])
    assert sorted(row["id"] for row in json.loads((vast / "instances.json").read_text())) == [5555, 7001, 7002, 7003]


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-3")
@pytest.mark.parametrize(
    ("gcp", "advice"),
    [
        ((), "extend the run"),
        (("created",), "it ends there with a partial result"),
        (("created", "gone"), "extend the run"),
    ],
    ids=["a ring on vast alone", "an uncapped run holding a GCP box", "the same run once that box is gone"],
)
def test_the_deadline_warning_names_extend_only_while_extend_can_move_the_deadline(fake_net, tmp_path, gcp, advice):
    """A preregistration's run whose deadline is under an hour away is told to extend, with the command, on vast
    alone; with no cap and a GCP box it holds, which GCP deletes at the guards' instant, that it ends there with a
    partial result and no command, since extend refuses every hour past that instant; and once a release has proven
    that box gone, to extend again. A watch that never read GCP's deletion would print a command extend refuses, and
    one that read the seed's deletion whatever the run holds would end a run extend could keep."""
    net = fake_net(list(RING))
    place_dir, deadline = placement(net, tmp_path / "vast")
    if gcp:
        seed = records.read(place_dir, records.SEED, seed_records.Seed)
        records.write(place_dir, records.SEED, structs.replace(seed, max_usd=None, limit_utc=deadline + GRACE_S))
        net.traced(RING)
        box, label = "gcp:us-east4-c:4004", "erfan-place-0a1b2c3d-4"
        at = "2026-12-03T00:00:00+00:00"
        records.append(place_dir, records.OWNED, [Sighting(utc=at, instance=box, label=label, event=e) for e in gcp])
    err = io.StringIO()
    lines = Lines(tmp_path / "lines.log", err=err, out=io.StringIO(), rich=False)
    ring = ring_run.placed_ring(place_dir)
    watch = Watch(lines=lines, ring=ring, ring_dir=tmp_path / "ring", lap_ms=1.0, weight_bytes={})

    with contextlib.closing(lines):
        watch.warn("deadline", raised=False)

    said = err.getvalue().splitlines()
    told = (said[0], any("extend --run-dir" in line for line in said))
    assert told == (f"warn    under an hour to the run's deadline; {advice}", advice == "extend the run")
