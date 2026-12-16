"""`down`'s reads of the run folders under the user's data folder that come before it reaches any provider, with no
box rented: the run it ends when the command line names none, the process a run's holder record names, and a run whose
placement seed is missing. Its tests on placement's fake boxes, a ring served and ended, are `test_down.py`'s."""

from datetime import UTC, datetime

import pytest

from pluralis.cli import down, runs
from pluralis.cli.placement import records

pytestmark = pytest.mark.usefixtures("own_home")


@pytest.mark.unit
@pytest.mark.assertion("DOWN-3")
def test_several_live_runs_are_listed_and_none_is_ended(capsys, cli_name):
    """Two runs hold a box each and a third holds none: `down` with no run lists the two live ones, refuses with
    exit 2 and ends neither. A `down` that picked one would end a run the user didn't name."""
    for name, event in (("a1", "created"), ("b2", "created"), ("c3", "gone")):
        place = runs.root() / name / runs.PLACE
        place.mkdir(parents=True)
        sighting = records.Sighting(
            utc=datetime.now(UTC).isoformat(), instance=1, label=f"erfan-place-{name}-1", event=event
        )
        records.append(place, records.OWNED, [sighting])

    status = down.main([])
    said = capsys.readouterr().err.splitlines()

    assert (status, said) == (
        2,
        [
            "run     a1 holds 1 box",
            "run     b2 holds 1 box",
            "refused: 2 runs are live; name the one to end",
            f"fix     {cli_name} down a1",
        ],
    )


@pytest.mark.unit
@pytest.mark.assertion("DOWN-4")
@pytest.mark.parametrize(
    ("boot_id", "since_boot_s", "named"),
    [("a", 100, True), ("a", 160, False), ("b", 100, False)],
    ids=["the-recorded-process", "pid-reused-later-in-its-boot", "another-boot-same-time-since-boot"],
)
def test_a_process_is_named_by_its_start_within_its_boot(boot_id, since_boot_s, named):
    """A holder recorded with pid 41 in boot `a`, 100 s after that boot began, read again with pid 41. The recorded
    process is named; a process that took its pid 60 s later in that boot isn't, though a clock set back 60 s in
    between would show it starting at the record's wall-clock time; and a process of boot `b` with that pid, 100 s
    after its boot began, isn't either. A check by the wall clock would signal the later process once the clock was
    set back, and one by the time since boot without the boot's id would signal a process of a later boot."""
    recorded = runs.Started(pid=41, boot_id="a", since_boot_ns=100 * runs.NS_PER_S)
    now = runs.Started(pid=41, boot_id=boot_id, since_boot_ns=since_boot_s * runs.NS_PER_S)

    assert runs.same(recorded, now) is named


@pytest.mark.unit
@pytest.mark.assertion("DOWN-1")
def test_a_run_holding_a_box_without_its_seed_fails_naming_the_box(capsys):
    """A run's ownership log holds a box but its seed is missing, as a damaged run folder leaves it: `down RUN` names
    the box as kept and exits 3, since without the seed it reaches no provider. A `down` that read a missing seed as
    no box held would exit 0 over a box that may still bill."""
    place = runs.root() / "d4" / runs.PLACE
    place.mkdir(parents=True)
    sighting = records.Sighting(
        utc=datetime.now(UTC).isoformat(), instance=7001, label="erfan-place-d4-1", event="created"
    )
    records.append(place, records.OWNED, [sighting])

    status = down.main(["d4"])
    said = capsys.readouterr().err.splitlines()

    assert (status, "7001 (erfan-place-d4-1)" in said[0], said[-1].startswith("failed: run d4 left 1 box")) == (
        3,
        True,
        True,
    )
