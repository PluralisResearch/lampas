"""`down` as its user runs it, through the command, on placement's fake boxes with the stand-in vast CLI, AWS CLI and
gcloud (`conftest.py`) under the test's own home folder: the settings file it reads and the lines it closes with. The
teardown's cases are `test_down.py`'s, and its reads of the run folders before it reaches any provider
`test_down_run_folders.py`'s."""

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import msgspec
import pytest

from pluralis.cli import gcp_rules, ring_run, runs
from pluralis.cli.dispatch import main
from pluralis.cli.gcp import Gcp
from pluralis.cli.placement import records
from pluralis.cli.ring_setup import OUT

RUN = "5c2e"
HOUR = timedelta(hours=1)
# why: the run's GCP rules as its seed makes them when it rents a GCP box, for the fake boxes on this machine
RULES = {"label": "erfan-place-0a1b2c3d", "owner": "erfan", "run": "0a1b2c3d", "operator": "127.0.0.1"}
# why: a box vast lists under the run's own label that the seed has no candidate for, so no price, as a create whose
# reply was lost leaves it once a listing shows it
UNPRICED_ID, UNPRICED_LABEL = 7004, "erfan-place-0a1b2c3d-4"


def rented_at(run: Path, vast: Path, at: datetime) -> None:
    """The run's boxes rented at `at`, and the box UNPRICED_ID listed under the run's label then and beside them on
    vast since: each line of the run's ownership log dated `at`."""
    place = run / runs.PLACE
    unpriced = records.Sighting(utc="", instance=UNPRICED_ID, label=UNPRICED_LABEL, event="listed")
    sightings = [*records.lines(place, records.OWNED, records.Sighting), unpriced]
    dated = [msgspec.json.encode(msgspec.structs.replace(line, utc=at.isoformat())) + b"\n" for line in sightings]
    (place / records.OWNED).write_bytes(b"".join(dated))
    listed = json.loads((vast / "instances.json").read_text())
    row = {"id": UNPRICED_ID, "label": UNPRICED_LABEL, "actual_status": "running"}
    (vast / "instances.json").write_text(json.dumps([*listed, row]))


@pytest.fixture
def on_clouds(fake_net, own_home, aws_account, gcp_project, tmp_path) -> tuple[Any, Path, datetime]:
    """The run folder `RUN` of a ring served on the fake boxes as a vast head, an AWS body and a GCP tail
    (`FakeNet.on_clouds`) rented two hours ago, whose command has died, under the test's own home and data folders:
    its placement, whose seed holds the cap's limit 28 hours from now, on another day, where GCP deletes its boxes,
    the run's GCP rules, its ring record, a request line in each box's records and the box UNPRICED_ID (`rented_at`).
    The fake boxes, the stand-in vast's folder and the limit."""
    net, vast, run = fake_net(["b1", "b2", "b3"]), tmp_path / "vast", runs.root() / RUN
    limit = (datetime.now(UTC) + 28 * HOUR).replace(second=0, microsecond=0)
    run.mkdir(parents=True)
    clouds = net.on_clouds(aws_account, gcp_project) | {"limit_utc": int(limit.timestamp())}
    (run / runs.PLACE).symlink_to(net.placed(vast, clouds=clouds))
    gcp_rules.admit(Gcp(cli=str(gcp_project / "gcloud")), members=["127.0.0.1"], **RULES)
    (run / runs.RING).mkdir()
    ring_run.begun(ring_run.placed_ring(run / runs.PLACE), run / runs.RING)
    for home in net.homes.values():
        (home / OUT / "main").mkdir(parents=True)
        (home / OUT / "main" / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    rented_at(run, vast, datetime.now(UTC) - 2 * HOUR)
    return net, vast, limit


@pytest.mark.model
@pytest.mark.assertion("DOWN-5")
def test_the_command_ends_a_cross_cloud_run_and_closes_with_the_kept_box_its_guard_and_the_box_time(
    on_clouds, own_home, cli_name, capsys, monkeypatch
):
    """`down RUN` through the command's entry point, the vast key only in the user's settings file, on a ring of a
    vast head, an AWS body and a GCP tail rented two hours ago at 0.10 USD an hour each, beside a box vast lists
    under the run's label that the seed has no price for, while the tail's records come home garbled, a byte that
    isn't UTF-8 in their manifest, which no later pass asks again: the head, the body and that box are destroyed,
    the tail stays and `down` exits 3, closing with the tail kept until GCP deletes it at the cap's limit, 0.60 USD
    of box time beside the one box with no listed price, the failure and the command that ends the run. A command
    that handed `down` to the user's parser would exit 2 with its usage; a `down` that skipped the settings file
    would refuse for want of the key; one that timed a GCP box's guard by the rental's deadline would say it ends
    nearly three hours before GCP deletes it; one that dropped the cost or the guard's time would leave the user
    without what the run spent or how long the kept box may bill; and one whose teardown's line in the run's log
    offered the placement's release for the tail, not `down RUN`, would offer a destroy that loses its records."""
    net, vast, limit = on_clouds
    (net.homes["b3"] / "fetch-garbled").touch()
    settings = own_home / ".config" / cli_name / ".env"
    settings.parent.mkdir(parents=True)
    settings.write_text("VAST_API_KEY=stand-in\n", encoding="ascii")
    settings.chmod(0o600)
    monkeypatch.delenv("VAST_API_KEY")
    # why: the clock, this test's one double: the destroys' listings, 15 and 20 s apart, run at once, as the other
    # down tests run them through `options`, which the command passes none of
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    status = main(["down", RUN])
    said = capsys.readouterr().err.splitlines()
    logged = (runs.root() / RUN / runs.DOWN_LOG).read_text(encoding="utf-8")
    ends = f"end it with {cli_name} down {RUN}, which copies its records first"

    assert (status, net.listed(vast), ends in logged, "place release" in logged) == (3, [5555], True, False)
    assert said[-5:] == [
        f"down    run {RUN}: 3 of 4 boxes gone, records home",
        (
            "kept    b3 (gcp:us-east4-c:4000000000000000003) stays, since MANIFEST.sha256 is not UTF-8; "
            f"its guard ends it by {limit:%a} {limit.day} {limit:%b}, {limit:%H:%M} UTC"
        ),
        (
            "cost    about 0.60 USD of box time at listed hourly prices, "
            "transfer and 1 box with no listed price not counted"
        ),
        f"failed: run {RUN} left 1 box that may still bill; rerun once its records can be copied",
        f"fix     {cli_name} down {RUN}",
    ]
