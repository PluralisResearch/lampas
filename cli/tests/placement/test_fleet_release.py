"""release of a run's boxes against the stand-in vast: it destroys what the run holds however a listing shows it, and
keeps outstanding any box it cannot prove gone."""

import json
import time
from datetime import UTC, datetime, timedelta

import pytest
from msgspec import structs

from pluralis.cli.placement import command, records, seed_records
from pluralis.cli.vast import DESTROY_LISTINGS, RATE_TRIES, VastError
from pluralis.testing.fleet_stand_in import (
    OTHER,
    chose,
    listed,
    provider,
    release,
    seed_args,
)


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
def test_a_keep_name_that_is_no_candidate_refuses_the_release_before_any_destroy(fake_net, tmp_path):
    """release --all --keep c22, a misspelling of c2, is refused naming c22, and every candidate's box is still listed.
    A release that dropped the unknown name would destroy c2, the box the operator meant to keep for its records."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 3)
    command.seed_step(seed_args(run_dir, 3), pause_s=0.0)
    before = listed(vast)
    arguments = command.parse_arguments(["release", "--run-dir", str(run_dir), "--all", "--keep", "c22"])

    with pytest.raises(records.StepRefusedError, match="c22"):
        command.release_step(arguments, pause_s=0.0)

    assert listed(vast) == before


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
def test_a_kept_candidate_whose_create_answer_was_lost_keeps_the_box_a_listing_finds_under_its_label(
    fake_net, tmp_path
):
    """c3's create made its box but its answer was lost, so the seed holds no instance id for c3, and the release's
    listing finds the box under c3's label: release --all --keep c3 destroys c1's and c2's boxes and keeps that one,
    recorded as kept. A keep resolved by instance id alone would drop c3's protection and destroy the box the operator
    kept for its records."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 3)
    command.seed_step(seed_args(run_dir, 3), pause_s=0.0)
    seed = records.read(run_dir, records.SEED, seed_records.Seed)
    box = next(c.instance_id for c in seed.candidates if c.name == "c3")
    lost = [structs.replace(c, instance_id=None) if c.name == "c3" else c for c in seed.candidates]
    records.write(run_dir, records.SEED, structs.replace(seed, candidates=lost))
    arguments = command.parse_arguments(["release", "--run-dir", str(run_dir), "--all", "--keep", "c3"])

    released = command.release_step(arguments, pause_s=0.0)
    record = records.read(run_dir, records.RELEASE, records.Released)

    assert (released, listed(vast), record.kept) == (0, [5555, box], [box])


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
def test_a_release_after_the_rentals_deadline_still_destroys_every_box_the_run_holds(fake_net, tmp_path):
    """The seed's deadline has passed: release --unchosen destroys c4, outside ring c1, c2 and spare c3, and release
    --all then destroys the rest, leaving another owner's box, each provider call bounded on its own and none
    refused for the deadline. A release that stopped at the deadline would leave billing a box whose own guard failed,
    with nothing left to destroy it."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 4)
    command.seed_step(seed_args(run_dir, 4), pause_s=0.0)
    seed = records.read(run_dir, records.SEED, seed_records.Seed)
    passed = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    records.write(run_dir, records.SEED, structs.replace(seed, deadline_utc=passed))
    records.write(run_dir, records.CHOICE, chose(["c1", "c2"], "c3"))

    unchosen = release(run_dir, "--unchosen")
    after_unchosen = listed(vast)
    every = release(run_dir, "--all")

    assert (unchosen, after_unchosen, every, listed(vast)) == (0, [5555, 7001, 7002, 7003], 0, [5555])


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
@pytest.mark.parametrize(
    ("lost", "more"),
    [
        pytest.param(1, [], id="first-create"),
        pytest.param(2, [], id="later-create"),
        pytest.param(1, ["--purpose", "nightly"], id="first-create-of-a-run-with-its-own-purpose"),
    ],
)
def test_release_finds_a_box_whose_create_ended_the_seed_before_its_record(fake_net, tmp_path, lost, more):
    """The provider makes candidate `lost`'s box, then its answer and every listing fail, so seed ends with exit 3
    before any record names that box. Once the listing answers, release --all finds every box under the run's labels,
    `<owner>-nightly-<run>-<n>` for a seed that named that purpose, and destroys it, leaving the other owner's box. A
    release that read only the record would leave that box billing, and before the first record there would be no
    record to read at all; one that built the labels from the default purpose would miss a nightly run's box."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 3, faults={lost: {"answer_lost": True}})

    with pytest.raises(VastError, match="unavailable"):
        command.seed_step(seed_args(run_dir, 3, *more), pause_s=0.0)
    (vast / "listing-fails").unlink()
    released = release(run_dir, "--all")

    assert (released, listed(vast)) == (0, [5555])
    assert records.read(run_dir, records.RELEASE, records.Released).destroyed == [7000 + n for n in range(1, lost + 1)]


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
@pytest.mark.parametrize(
    ("fault", "why"),
    [
        pytest.param({"undying": True}, "still listed", id="provider-keeps-the-box-listed"),
        pytest.param({"label": "teammate-x"}, "carries the label 'teammate-x'", id="box-relabelled-by-another-rental"),
        pytest.param({"destroy_fails": True}, "vastai destroy instance: exit 1", id="provider-fails-the-destroy"),
    ],
)
def test_a_box_not_proven_gone_stays_outstanding_on_every_release_until_the_listing_shows_it_gone(
    fake_net, tmp_path, fault, why
):
    """c2's box stays listed after its destroy, comes to carry another rental's label, or its destroy fails at the
    provider: every release --all destroys c1 and c3, names c2 outstanding with why and exits 3, the second as the
    first, until a listing lacks it; then release exits 0. A release that marked c2 settled after its first try would
    report success while the box still bills; one that destroyed a box under another rental's label would take a
    teammate's box; one that stopped at the provider's failure would record nothing and leave c1 and c3 unproven."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 3)
    command.seed_step(seed_args(run_dir, 3), pause_s=0.0)
    rows = json.loads((vast / "instances.json").read_text())
    (vast / "instances.json").write_text(json.dumps([r | fault if r["id"] == 7002 else r for r in rows]))

    first = release(run_dir, "--all")
    first_record = records.read(run_dir, records.RELEASE, records.Released)
    second = release(run_dir, "--all")
    second_record = records.read(run_dir, records.RELEASE, records.Released)
    (vast / "instances.json").write_text(json.dumps([OTHER]))
    third = release(run_dir, "--all")

    assert (first, second, third) == (3, 3, 0)
    assert (sorted(first_record.outstanding), sorted(second_record.outstanding)) == (["7002"], ["7002"])
    assert why in first_record.outstanding["7002"]
    assert first_record.destroyed == [7001, 7003]


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
@pytest.mark.parametrize(
    ("fault", "ended", "last"),
    [
        pytest.param(
            ("show-instances-too-frequent", RATE_TRIES - 1),
            (0, [], RATE_TRIES - 1),
            "not proven gone {}",
            id="refused-for-a-while",
        ),
        pytest.param(
            ("show-instances-fails", 2), (3, [], 0), "left: vast's listing failed", id="a-failed-listing-in-a-look"
        ),
        pytest.param(
            ("destroy-instance-too-frequent", RATE_TRIES),
            (0, [], RATE_TRIES - 1),
            "not proven gone {}",
            id="a-destroy-refused-past-its-tries",
        ),
        pytest.param(
            ("show-instances-too-frequent", RATE_TRIES * (1 + DESTROY_LISTINGS)),
            (3, ["7001", "7002", "7003"], (RATE_TRIES - 1) * (1 + DESTROY_LISTINGS)),
            "not proven gone: 3 of 3 boxes (the destroy failed on the provider: vastai show instances: the API "
            f"refused it with HTTP 429: API requests too frequent, at try {RATE_TRIES} of {RATE_TRIES} after",
            id="refused-past-every-look",
        ),
    ],
)
def test_a_release_lists_again_after_a_refused_or_failed_listing_and_names_each_box_it_leaves_past_the_last_look(
    fake_net, tmp_path, monkeypatch, capsys, fault, ended, last
):
    """After a seed of three, vast refuses the next listings or destroys as too frequent, HTTP 429, or fails the
    listings, as many as `fault` counts. A refusal fewer in a row than its tries is waited out, each wait said in a
    line, and release --all proves every box gone, exit 0. A failed listing proves nothing: the release's own names
    vast left, exit 3, and the first look's keeps each box to the next look, which proves it gone, as a destroy refused
    past its tries keeps its box and the boxes after it. Refused past every look's tries, it records each box
    outstanding with vast's refusal and ends on one line that counts them and says what to run, exit 3 (`ended`: the
    exit, the boxes outstanding, the waits said). A release that took the 429 as final left boxes billing at the first
    refusal, and one that took a failed listing as every box's end sent no destroy to any."""
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 3)
    command.seed_step(seed_args(run_dir, 3), pause_s=0.0)
    (vast / fault[0]).write_text(str(fault[1]))
    capsys.readouterr()

    released = release(run_dir, "--all")
    said = capsys.readouterr().out.splitlines()

    outstanding = sorted(records.read(run_dir, records.RELEASE, records.Released).outstanding)
    assert (released, outstanding, sum("; trying again in " in line for line in said)) == ended
    assert last in said[-1]


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
def test_a_destroy_the_provider_fails_leaves_its_box_outstanding_while_the_release_goes_on(fake_net, tmp_path):
    """After a seed of three, the provider fails the call that destroys c2's box. release --all still destroys c1 and
    c3 and proves them gone, records c2 outstanding with the provider's failure in release.json and exits 3, and c2's
    box stays listed. A release that let the failure end it wrote no release.json and no proof of c1's and c3's
    destroys, so the operator had no record of which boxes were gone and which still billed."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 3)
    command.seed_step(seed_args(run_dir, 3), pause_s=0.0)
    rows = json.loads((vast / "instances.json").read_text())
    (vast / "instances.json").write_text(
        json.dumps([r | {"destroy_fails": True} if r["id"] == 7002 else r for r in rows])
    )

    released = release(run_dir, "--all")
    record = records.read(run_dir, records.RELEASE, records.Released)

    assert (released, listed(vast)) == (3, [5555, 7002])
    assert (record.destroyed, sorted(record.outstanding)) == ([7001, 7003], ["7002"])
    assert "the provider's API is unavailable" in record.outstanding["7002"]


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
def test_a_release_whose_listing_holds_no_instances_leaves_every_box_outstanding(fake_net, tmp_path):
    """After a seed of three, every listing's reply holds no instances, as for an HTTP 200 with no instances list:
    release --all destroys nothing, names vast left and each box outstanding, exit 3. Read as the boxes gone, they were
    recorded destroyed with no destroy sent and billed on."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 3)
    command.seed_step(seed_args(run_dir, 3), pause_s=0.0)
    (vast / "blank").write_text("1")

    released = release(run_dir, "--all")
    record = records.read(run_dir, records.RELEASE, records.Released)

    assert (released, listed(vast), record.destroyed, list(record.left)) == (3, [5555, 7001, 7002, 7003], [], ["vast"])
    assert sorted(record.outstanding) == ["7001", "7002", "7003"]


def lagging(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """c2's box hidden from the next listing, as a listing that lags shows it."""
    return [row | {"lag": 1} if row["id"] == 7002 else row for row in rows]


def doubled(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """A second box under c2's label, as a create whose answer was lost and retried can leave one."""
    return [*rows, *(row | {"id": 7102} for row in rows if row["id"] == 7002)]


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
@pytest.mark.parametrize(
    "listing",
    [
        pytest.param(lagging, id="a-listing-that-omits-a-rented-box-once"),
        pytest.param(doubled, id="two-boxes-under-one-label"),
    ],
)
def test_release_destroys_every_box_the_run_ever_saw_however_one_listing_shows_it(fake_net, tmp_path, listing):
    """After a seed of three, the first listing a release reads omits c2's box, or shows a second box under c2's
    label: release --all still destroys every one of them and exits 0, leaving only the other owner's box. A release
    that took its targets from one listing returned success with c2 billing, and one that kept one box per label
    destroyed one of the two and left the other."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 3)
    command.seed_step(seed_args(run_dir, 3), pause_s=0.0)
    (vast / "instances.json").write_text(json.dumps(listing(json.loads((vast / "instances.json").read_text()))))

    released = release(run_dir, "--all")

    assert (released, listed(vast)) == (0, [5555])


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
def test_a_box_a_release_found_stays_outstanding_after_its_label_changes(fake_net, tmp_path):
    """c2's create makes its box, then its answer and the listings fail, so no seed record names it. The first release
    finds it by its label, but the provider keeps it listed after the destroy: exit 3. Then the box comes to carry
    another rental's label: the second release still names it outstanding, exits 3 and leaves its label alone, and
    once a listing lacks it the third release exits 0. A release that forgot what an earlier one found returned
    success while the box billed; one that destroyed it under its new label would take a teammate's box."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 3, faults={2: {"answer_lost": True, "undying": True}})
    with pytest.raises(VastError, match="unavailable"):
        command.seed_step(seed_args(run_dir, 3), pause_s=0.0)
    (vast / "listing-fails").unlink()

    first = release(run_dir, "--all")
    rows = json.loads((vast / "instances.json").read_text())
    (vast / "instances.json").write_text(
        json.dumps([r | {"label": "teammate-x"} if r["id"] == 7002 else r for r in rows])
    )
    second = release(run_dir, "--all")
    after_second = [(row["id"], row["label"]) for row in json.loads((vast / "instances.json").read_text())]
    (vast / "instances.json").write_text(json.dumps([OTHER]))
    third = release(run_dir, "--all")

    assert (first, second, third) == (3, 3, 0)
    assert after_second == [(5555, "teammate-train-0001"), (7002, "teammate-x")]


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
def test_release_recovers_an_ownership_log_whose_last_append_was_cut_short(fake_net, tmp_path):
    """An append to the ownership log is cut short after half a line, as an interrupted or disk-full write leaves it,
    while c2's box stays listed after its destroy. The first release still destroys c1 and c3 and names c2
    outstanding (exit 3), the second names c2 again (exit 3), and once a listing lacks it the third exits 0; the log
    then holds every whole entry and nothing of the cut line. A reader that decoded the cut line refused every later
    release before any destroy, and a writer that appended after it glued the next entry to it."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 3, faults={2: {"undying": True}})
    command.seed_step(seed_args(run_dir, 3), pause_s=0.0)
    log = run_dir / records.OWNED
    log.write_bytes(log.read_bytes() + b'{"utc":"2026-10-30T20:00:00+00:00","instance":71')

    exits = [release(run_dir, "--all") for _ in range(2)]
    (vast / "instances.json").write_text(json.dumps([OTHER]))
    exits.append(release(run_dir, "--all"))
    sightings = [(s.instance, s.event) for s in records.lines(run_dir, records.OWNED, records.Sighting)]

    assert (exits, listed(vast)) == ([3, 3, 0], [5555])
    assert sightings == [
        (7001, "created"),
        (7002, "created"),
        (7003, "created"),
        (7001, "gone"),
        (7003, "gone"),
        (7002, "gone"),
    ]
