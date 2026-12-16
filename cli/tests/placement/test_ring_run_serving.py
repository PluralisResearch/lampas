"""The placement's record of the run it serves (RINGRUN-2, `pluralis.cli.ring_serving`): while a run that began
has not ended its teardown, no other run on the placement starts and no other run's teardown acts on its boxes.
Placement's fake boxes and stand-in vast CLI (`conftest.py`); the launcher's own code."""

import json
from pathlib import Path

import pytest
from msgspec import structs

from pluralis.cli import ring_run
from pluralis.cli.placement import records
from pluralis.cli.placement.records import Choice
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_setup import OUT

NAMES = ("b1", "b2", "b3")


def began_and_stopped(net, vast: Path, run_dir: Path) -> Path:
    """A run on b1, b2 and b3 that began, said its teardown command and stopped before its teardown, the tail's request
    line on b3, then a later choose of b1, b2 and b4, b3 the spare, and its trace; the placement's folder."""
    place_dir = net.placed(vast)
    run_dir.mkdir()
    ring_run.begun(ring_run.placed_ring(place_dir), run_dir)
    (net.homes["b3"] / OUT).mkdir(parents=True)
    (net.homes["b3"] / OUT / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    chosen = records.read(place_dir, records.CHOICE, Choice)
    records.write(place_dir, records.CHOICE, structs.replace(chosen, order=["b1", "b2", "b4"], spare="b3"))
    net.traced(["b1", "b2", "b4"])
    return place_dir


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_a_run_on_a_placement_whose_last_run_never_ended_its_teardown_is_refused(fake_net, tmp_path):
    """The placement's last run began on b1, b2 and b3 and stopped before its teardown; a new run on the new choice,
    in a run folder of its own, is refused before any step, naming the last run's teardown command, every box still
    listed and b3's records still on b3. A run that went on would preserve b1, b2 and b4 and release the rest, b3 with
    the only copy of its records."""
    net = fake_net([*NAMES, "b4"])
    vast = tmp_path / "vast"
    place_dir = began_and_stopped(net, vast, tmp_path / "first")
    workload = tmp_path / "workload.jsonl"
    workload.write_text('{"id": "r1"}\n', encoding="utf-8")
    later = tmp_path / "later"
    later.mkdir()
    work = ring_run.Work(setup="mkdir -p ring/mailbox ring/out", driver="exit 1", workload=workload)

    with pytest.raises(PreconditionError, match=r"end it first: tools/ring-run teardown .*first"):
        ring_run.serve_and_release(ring_run.placed_ring(place_dir), later, work, "vastai", gate_connects=1, pause_s=0)

    assert (net.listed(vast), (net.homes["b3"] / OUT / "requests.jsonl").exists()) == (
        [5555, *range(7001, 7005)],
        True,
    )


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_another_runs_teardown_on_a_placement_still_serving_a_run_is_refused(fake_net, tmp_path):
    """The placement still serves a run that never ended its teardown, and the teardown command of an earlier run on it
    is run: it is refused, exit 2, naming the run the placement serves, every box still listed. A teardown that went on
    would preserve the earlier run's boxes and release every other box, the serving run's tail among them."""
    net = fake_net([*NAMES, "b4"])
    vast = tmp_path / "vast"
    place_dir = began_and_stopped(net, vast, tmp_path / "first")
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    boxes = {"head": ["b1", 7001], "body-1": ["b2", 7002], "tail": ["b4", 7004]}
    (earlier / "ring.json").write_text(json.dumps({"placement": str(place_dir), "boxes": boxes}), encoding="utf-8")

    status = ring_run.main(["teardown", "--place-dir", str(place_dir), "--run-dir", str(earlier)], pause_s=0.0)

    assert (status, net.listed(vast)) == (2, [5555, *range(7001, 7005)])
