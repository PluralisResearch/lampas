"""Ring placement's records on the disk: the ownership log refused by name for a line no interrupted append leaves,
by the steps `up` reads as measurements too, and kept whole while two processes append and repair it at once; and
each new run folder, and each new folder above it, flushed in the folder that holds it (`conftest.py`'s
`disk_order`), so a power loss can't take the records a step writes there.
"""

import subprocess
import sys

import pytest

from pluralis.cli.placement import command, fleet, records


@pytest.mark.unit
@pytest.mark.assertion("PLACE-7")
@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(b"not json\n", id="a-line-that-is-not-json"),
        pytest.param(b'{"utc": "2026-10-30T20:00:00+00:00", "instance": 7009}\n', id="a-sighting-missing-fields"),
        pytest.param(b"\n", id="an-empty-line"),
    ],
)
def test_a_damaged_line_before_the_last_refuses_the_ownership_log_by_name(tmp_path, damage):
    """A line that is not a whole sighting anywhere before the log's last line is damage no interrupted append
    leaves, so the log is refused naming that line, never read without it. A reader that skipped it would forget the
    instance it named and leave that box billing."""
    whole = b'{"utc":"2026-10-30T15:42:10+00:00","instance":7001,"label":"erfan-place-0a1b2c3d-1","event":"created"}\n'
    (tmp_path / records.OWNED).write_bytes(whole + damage + whole)

    with pytest.raises(records.LogDamagedError, match=r"owned\.jsonl line 2"):
        records.lines(tmp_path, records.OWNED, records.Sighting)


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
@pytest.mark.parametrize("step", ["trace", "qualify"])
def test_trace_and_qualify_over_a_damaged_ownership_log_exit_3_naming_the_line(fake_net, tmp_path, capsys, step):
    """Trace and qualify over an ownership log whose first line is no whole sighting each refuse it naming that line,
    exit 3. Exit 1 would say the step measured the ring and the ring failed it, which `up` reads as a hop the trace
    refused or laps too slow, so it would say so and choose again."""
    run_dir = fake_net(["b1", "b2", "b3"]).placed(tmp_path / "vast")
    owned = run_dir / records.OWNED
    owned.write_text("{not a whole entry\n" + owned.read_text())

    status = command.main([step, "--run-dir", str(run_dir)])

    assert (status, " owned.jsonl line 1 is not a whole entry: " in capsys.readouterr().out) == (3, True)


# why: a writer of the ownership log run as its own process: it appends `count` whole sightings numbered from
# `first`, and with `cut`, before each one, leaves an append cut short under the log's lock, as a writer that died
# mid-line leaves it
WRITER = """
import sys
from pathlib import Path
from pluralis.cli.placement import records
run_dir, first, count, cut = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "cut"
for number in range(first, first + count):
    if cut:
        with records.appending(run_dir, records.OWNED) as log:
            log.write(b'{"utc":"2026-10-30T20:00:00+00:00","instance":')
    sighting = records.Sighting(utc="2026-10-30T20:00:00+00:00", instance=number, label="erfan-place-0a1b2c3d-1",
                                event="listed")
    records.append(run_dir, records.OWNED, [sighting])
"""


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
def test_no_whole_sighting_is_lost_while_another_writer_repairs_an_append_cut_short(tmp_path):
    """Two processes write one ownership log at once: one appends 200 whole sightings, the other, 200 times, leaves
    an append cut short and then appends a whole sighting, whose repair cuts that line off. The log then holds all
    400 whole sightings, each once, and nothing else. A repair that measured the log outside its lock could cut off a
    sighting the other process had appended and flushed since, and a later release would forget that box."""
    writers = [
        subprocess.Popen([sys.executable, "-c", WRITER, str(tmp_path), "1", "200", "whole"]),
        subprocess.Popen([sys.executable, "-c", WRITER, str(tmp_path), "1001", "200", "cut"]),
    ]

    exits = [writer.wait(timeout=60) for writer in writers]
    instances = sorted(sighting.instance for sighting in records.lines(tmp_path, records.OWNED, records.Sighting))

    assert exits == [0, 0]
    assert instances == [*range(1, 201), *range(1001, 1201)]


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
def test_a_new_run_folder_and_each_new_folder_above_it_are_on_the_disk_itself(tmp_path, disk_order):
    """A run folder two new folders deep: once the folder is given, each of the three new folders' entries was flushed
    in the folder that holds it after it was made. A run folder made but not flushed could vanish in a power loss with
    the keys, records and copies a step writes there next."""
    run_dir = fleet.new_run_dir(tmp_path / "a" / "b" / "run")

    assert disk_order.lost([tmp_path / "a", tmp_path / "a" / "b", run_dir]) == []


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
def test_a_run_folder_an_earlier_command_made_and_never_flushed_is_on_the_disk_once_given(tmp_path, disk_order):
    """A run folder two new folders deep that an earlier command made, all three, and stopped before it flushed any,
    as a crash between its mkdir and its flush leaves them: once the folder is given again, each of the three folders'
    entries was flushed in the folder that holds it after it was made. A retry that flushed only the folder it found
    would leave the two above it to a power loss, with every record the run writes under them."""
    (tmp_path / "a" / "b" / "run").mkdir(parents=True)

    run_dir = fleet.new_run_dir(tmp_path / "a" / "b" / "run")

    assert disk_order.lost([tmp_path / "a", tmp_path / "a" / "b", run_dir]) == []
