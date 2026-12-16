"""sweep of a lost run's boxes against the stand-in vast: only the owner's and the purpose's boxes, refused when
unsafe, and nothing destroyed when the record has nowhere to go."""

import json
import math
import time

import msgspec
import pytest

from pluralis.cli.placement import records, sweep
from pluralis.testing.fleet_stand_in import (
    listed,
)


@pytest.mark.model
@pytest.mark.assertion("PLACE-18")
def test_a_sweep_destroys_only_a_lost_runs_boxes_of_its_owner_and_purpose(fake_net, tmp_path):
    """A sweep of erfan's nightly boxes for runs of 1.25 hours destroys the one that started two hours ago, past those
    hours and its guard's grace, and leaves one ten minutes old, another purpose's, another owner's, a label with no
    candidate number and one that only starts like a candidate's; one whose record gives no start time, or one that is
    a boolean, not finite, too large for a float or an hour ahead of this machine's clock, is left and named, so the
    sweep exits 3, and its record names its target, what it destroyed and what it left. A sweep that took every nightly
    box would end a live run's; one that matched labels by prefix would take a box whose label only starts like a
    run's; one that read a missing or malformed start time as old would destroy a box of unknown age, and one that
    dropped it would report a clean sweep while the box bills on."""
    fake_net([])
    vast, record = tmp_path / "vast", tmp_path / "sweep.json"
    now = time.time()
    rows = [
        {"id": 7101, "label": "erfan-nightly-0a1b2c3d-1", "start_date": now - 7200.0},
        {"id": 7102, "label": "erfan-nightly-1b2c3d4e-1", "start_date": now - 600.0},
        {"id": 7103, "label": "erfan-place-0a1b2c3d-1", "start_date": now - 7200.0},
        {"id": 7104, "label": "teammate-nightly-0a1b2c3d-1", "start_date": now - 7200.0},
        {"id": 7105, "label": "erfan-nightly-0a1b2c3d", "start_date": now - 7200.0},
        {"id": 7106, "label": "erfan-nightly-0a1b2c3d-2"},
        {"id": 7107, "label": "erfan-nightly-0a1b2c3d-1x", "start_date": now - 7200.0},
        *(
            {"id": 7108 + n, "label": f"erfan-nightly-0a1b2c3d-{3 + n}", "start_date": start}
            for n, start in enumerate([True, math.nan, math.inf, -math.inf, 10**400, now + 3600.0])
        ),
    ]
    (vast / "instances.json").write_text(json.dumps([row | {"actual_status": "running"} for row in rows]))
    words = ["--owner", "erfan", "--purpose", "nightly", "--hours", "1.25", "--record", str(record)]

    status = sweep.sweep(sweep.parse_arguments(words), pause_s=0.0)
    swept = msgspec.json.decode(record.read_bytes(), type=records.Swept)

    assert (status, listed(vast)) == (3, [7102, 7103, 7104, 7105, 7106, 7107, *range(7108, 7114)])
    assert (swept.targets, swept.destroyed) == ({7101: "erfan-nightly-0a1b2c3d-1"}, {7101: "erfan-nightly-0a1b2c3d-1"})
    assert sorted(swept.outstanding) == [7106, *range(7108, 7114)]


@pytest.mark.model
@pytest.mark.assertion("PLACE-18")
@pytest.mark.parametrize(
    ("refused", "blank", "status", "left"),
    [
        pytest.param(True, False, 1, [], id="a-key-the-api-refuses-the-proofs"),
        pytest.param(False, False, 2, [7101], id="a-key-the-api-answers"),
        pytest.param(True, True, 3, [7101], id="a-listing-whose-reply-holds-no-instances"),
    ],
)
def test_a_sweep_for_a_limited_key_runs_only_on_a_key_the_api_refuses_the_account_records(
    fake_net, tmp_path, refused, blank, status, left
):
    """With --limited-key a sweep goes on only when the API refuses its key the account's user record and charges, and
    then destroys the lost box and exits 1, a lost run being a fault; for a key the API answers, the account's own
    among them, it is refused before any listing and the box stays. A nightly that ran on the account's key would hold
    it in a secret every job on main can name. A listing whose reply then holds no instances, as vast's API answers
    with an HTTP 200 whose body has no instances list, exits 3 and the box stays; read as no lost box, it exited 0."""
    fake_net([])
    vast = tmp_path / "vast"
    if refused:
        (vast / "key-refused").touch()
    if blank:
        (vast / "blank").write_text("1")
    lost = {"id": 7101, "label": "erfan-nightly-0a1b2c3d-1", "start_date": time.time() - 7200.0, "actual_status": "x"}
    (vast / "instances.json").write_text(json.dumps([lost]))
    words = ["--owner", "erfan", "--purpose", "nightly", "--hours", "1.25", "--record", str(tmp_path / "s.json")]

    exit_status = sweep.main([*words, "--limited-key"], pause_s=0.0)

    assert (exit_status, listed(vast)) == (status, left)


@pytest.mark.model
@pytest.mark.assertion("PLACE-18")
def test_a_sweep_of_the_operators_own_purpose_is_refused_before_any_call(fake_net, tmp_path):
    """A sweep of `place`, the purpose whose runs each give their own hours, is refused, exit 2, and a lost box stays.
    One that swept it at another run's hours would end an operator's live ring."""
    fake_net([])
    vast = tmp_path / "vast"
    lost = {"id": 7101, "label": "erfan-place-0a1b2c3d-1", "start_date": 1.0, "actual_status": "running"}
    (vast / "instances.json").write_text(json.dumps([lost]))
    words = ["--owner", "erfan", "--purpose", "place", "--hours", "1", "--record", str(tmp_path / "s.json")]

    status = sweep.main(words, pause_s=0.0)

    assert (status, listed(vast)) == (2, [7101])


@pytest.mark.model
@pytest.mark.assertion("PLACE-18")
def test_a_sweep_whose_record_has_nowhere_to_go_destroys_nothing(fake_net, tmp_path):
    """A sweep whose record's folder cannot be made, a file standing where it would go, ends before any destroy and the
    lost box stays. One that destroyed before its record was on the disk would leave no trace of what it destroyed."""
    fake_net([])
    vast = tmp_path / "vast"
    lost = {"id": 7101, "label": "erfan-nightly-0a1b2c3d-1", "start_date": 1.0, "actual_status": "running"}
    (vast / "instances.json").write_text(json.dumps([lost]))
    (tmp_path / "taken").write_text("a file, not a folder")
    words = [
        "--owner",
        "erfan",
        "--purpose",
        "nightly",
        "--hours",
        "1",
        "--record",
        str(tmp_path / "taken" / "s.json"),
    ]

    with pytest.raises(OSError, match="taken"):
        sweep.main(words, pause_s=0.0)

    assert listed(vast) == [7101]


@pytest.mark.unit
@pytest.mark.assertion("PLACE-18")
def test_a_sweep_for_more_hours_than_a_rental_runs_is_refused_at_parse():
    """A sweep for 1e308 hours, whose threshold in seconds would overflow to infinity and count no box as lost while
    reporting a clean sweep, is refused at parse."""
    words = ["--owner", "erfan", "--purpose", "nightly", "--hours", "1e308", "--record", "s.json"]

    with pytest.raises(SystemExit, match="2"):
        sweep.parse_arguments(words)
