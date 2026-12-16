"""A create the provider refuses or fails, and one whose outcome is unknown, as keep sees them (RENTAL-23), against the
stand-in for the vast CLI that `conftest.py` makes of `stand_in.py`, whose creates answer the offers a row names with
the API's status and message, as vast CLI 1.5.1 prints a refusal under --raw, some after making the instance, or with
a reply that says the create failed, or lose their answer before or after the instance is made. The offers are
`conftest.py`'s recorded RTX 5090 offer and copies of it at other prices on hosts of their own, two of them on one
host; every expected value is written by hand. Two more tests cover a rental whose deadline has passed and which
statuses refuse a create for its offer alone.
"""

import json
import time
from pathlib import Path
from typing import Final

import pytest

from pluralis.cli.deadline import Deadline
from pluralis.cli.provision import Order, commit_of, offer_rule
from pluralis.cli.vast import Refusal
from pluralis.testing import gpu_run
from pluralis.testing.renting import rent

# why: these tests rent on vast, since GCP is the default provider
ERFAN_ON_VAST = ("--provider", "vast", "--owner", "erfan")

INSTANCE_ID: Final = 58020251
# why: the record the provider shows for a box whose image loaded and whose container never started, its first destroy
# failing, so a rental stops with exit 3 once the box exists, as RENTAL-8's run does
NEVER_STARTED: Final[dict[str, object]] = {
    "id": INSTANCE_ID,
    "actual_status": "created",
    "intended_status": "stopped",
    "status_msg": "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
    "destroy_fails": 1,
}
# why: copies of the recorded offer, 52190818 at 0.469 USD/h, that the rule passes: four cheaper, two of them on one
# host as a host lists its machines, and one dearer, which a rental reaches only after the recorded offer
REFUSED: Final[dict[str, object]] = {"id": 61000001, "machine_id": 151001, "host_id": 511001, "dph_total": 0.40}
SAME_HOST: Final[dict[str, object]] = {"id": 61000002, "machine_id": 151002, "host_id": 511001, "dph_total": 0.41}
SECOND: Final[dict[str, object]] = {"id": 61000003, "machine_id": 151003, "host_id": 511003, "dph_total": 0.42}
THIRD: Final[dict[str, object]] = {"id": 61000004, "machine_id": 151004, "host_id": 511004, "dph_total": 0.43}
DEARER: Final[dict[str, object]] = {"id": 61000005, "machine_id": 151005, "host_id": 511005, "dph_total": 0.50}
# why: the reasons the API gives with a refusal or a failed reply, which the CLI prints as its msg, the error the CLI
# prints with status 0 for an answer it could not read as JSON, and the line of an unknown outcome
GONE: Final = "Instance type is not available."
NO_SUCH_ASK: Final = "no_such_ask: the offer is no longer available"
CREDIT: Final = "Insufficient credit"
UNREADABLE: Final = "Expecting value: line 1 column 1 (char 0)"
LOST: Final = "the create's outcome is unknown"
# why: how the last line of a rental that rented nothing ends, which a run sheet reads, and how it starts when no offer
# passed the rule at all
NOTHING_RENTED: Final = "so nothing was rented; run the command again later with a new --run-dir"
NO_OFFER: Final = "failed: no offer passes the rule"


def created_offers(folder: Path) -> list[int]:
    """The offer of each create call the stand-in in `folder` served, in order."""
    served = [json.loads(line) for line in (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    return [int(words[2]) for words in served if words[:2] == ["create", "instance"]]


@pytest.mark.model
@pytest.mark.assertion("RENTAL-23")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("offers", "fault", "outcome"),
    [
        pytest.param(
            [REFUSED, SAME_HOST, {}],
            {"failed_replies": {"61000001": NO_SUCH_ASK}},
            (NO_SUCH_ASK, [61000001, 52190818], 3, 52190818, INSTANCE_ID, [(61000001, None, NO_SUCH_ASK)], False),
            id="failed-reply-then-created-off-the-refused-host",
        ),
        pytest.param(
            [REFUSED, SECOND, THIRD, {}],
            {"refusals": {"61000001": [404, GONE], "61000003": [409, GONE], "61000004": [410, GONE]}},
            (
                GONE,
                [61000001, 61000003, 61000004],
                2,
                61000004,
                None,
                [(61000001, 404, GONE), (61000003, 409, GONE), (61000004, 410, GONE)],
                True,
            ),
            id="refused-to-the-limit",
        ),
        pytest.param(
            [REFUSED, SAME_HOST],
            {"refusals": {"61000001": [400, GONE]}},
            ("no other offer passes the rule", [61000001], 2, 61000001, None, [(61000001, 400, GONE)], True),
            id="refused-with-no-other-offer-off-its-host",
        ),
        pytest.param(
            [{}, DEARER],
            {"refusals": {"52190818": [400, GONE, "made"]}},
            (GONE, [52190818], 3, 52190818, INSTANCE_ID, [(52190818, 400, GONE)], False),
            id="refused-with-its-box-listed",
        ),
        pytest.param(
            [{}, DEARER],
            {"answer_lost": "after"},
            (LOST, [52190818], 3, 52190818, INSTANCE_ID, [], False),
            id="unknown-outcome-found-in-the-listing",
        ),
        pytest.param(
            [{}, DEARER],
            {"answer_lost": "before"},
            (LOST, [52190818], 2, 52190818, None, [], True),
            id="unknown-outcome-not-listed",
        ),
        pytest.param(
            [{}, DEARER],
            {"refusals": {"52190818": [0, UNREADABLE]}},
            (
                f"{LOST} (vastai create instance: the CLI failed: {UNREADABLE})",
                [52190818],
                2,
                52190818,
                None,
                [],
                True,
            ),
            id="unreadable-answer-not-listed",
        ),
        pytest.param(
            [{}, DEARER],
            {"refusals": {"52190818": [502, "Bad Gateway", "made"]}},
            ("Bad Gateway", [52190818], 3, 52190818, INSTANCE_ID, [(52190818, 502, "Bad Gateway")], False),
            id="server-error-with-its-box-listed",
        ),
        pytest.param(
            [{}, DEARER],
            {"refusals": {"52190818": [402, CREDIT]}},
            (
                f"with HTTP 402 ({CREDIT}) and the listing shows no box",
                [52190818],
                2,
                52190818,
                None,
                [(52190818, 402, CREDIT)],
                True,
            ),
            id="account-refused-not-listed",
        ),
    ],
)
def test_a_create_refused_for_its_offer_moves_to_the_next_offer_a_bounded_number_of_times(
    tmp_path, capsys, stand_in, offer, offers, fault, outcome
):
    """keep's create that the provider refuses for its offer alone, with no instance under the label in the listing
    after it, moves to the next offer the rule passes on a host not yet refused, and stops after three creates, the
    fourth offer never tried, or once no other offer passes; one whose box the listing shows gives that box, a server
    error's too, and the record keeps its refusal. A create whose answer is lost or unreadable, or that the API refuses
    for the account, is settled from the listing and never followed by a second create, since its box may exist or
    every offer would be refused alike, and the account's refusal ends on its last line. The outcome is the line the
    log holds, the offers created in order, the exit status, the record's offer and instance, the refusals it keeps
    with their status and reason, and whether the last line says nothing was rented and what to do next. keep stopped
    at the first refusal and said nothing about it, though the next offer took the same request; moving on without the
    listing, or after an unknown outcome, could rent two boxes, and ending a server error without the listing would
    leave its box billing unseen. A created box here never starts and its destroy fails, so those rows exit 3 with the
    box listed."""
    cli, run_dir = tmp_path / "cli", tmp_path / "run"
    stand_in(cli, [], offers=[offer | each for each in offers], created=NEVER_STARTED | fault)
    argv = ["keep", *ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(run_dir)]

    ended = gpu_run.main([*argv, "--vastai", str(cli / "vastai")])

    record = json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))
    refusals = [(each["offer"], each["status"], each["reason"]) for each in record.get("refused_creates", [])]
    out = capsys.readouterr().out
    said, last = outcome[0] in out, out.splitlines()[-1].endswith(NOTHING_RENTED)
    assert (said, created_offers(cli), ended, record["offer"], record["instance"], refusals, last) == (
        True,
        *outcome[1:],
    )


@pytest.mark.model
@pytest.mark.assertion("RENTAL-23")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
def test_a_refused_create_whose_listing_holds_no_instances_sends_no_second_create(tmp_path, capsys, stand_in, offer):
    """keep's create that vast refuses with HTTP 400 after making the box, settled by a listing whose reply holds no
    instances, as vast's API answers with an HTTP 200 whose body has no instances list, sends no create to the next
    offer and exits 3, saying a box may exist, with the box still listed. Reading that listing as no box made sent the
    create to the next offer under the same label, so two boxes billed and the teardown destroyed only the second."""
    cli = tmp_path / "cli"
    fault = {"refusals": {"52190818": [400, GONE, "made"]}}
    stand = stand_in(cli, [], offers=[offer, offer | DEARER], created=NEVER_STARTED | fault)
    (cli / "blank").write_text("1", encoding="utf-8")
    argv = ["keep", *ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(tmp_path / "run")]

    ended = gpu_run.main([*argv, "--vastai", str(cli / "vastai")])

    said = "a box may exist" in capsys.readouterr().out
    assert (ended, created_offers(cli), stand.listed(), said) == (3, [52190818], [INSTANCE_ID], True)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-23")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
def test_keep_with_no_offer_the_rule_passes_says_nothing_was_rented_and_what_to_do(tmp_path, capsys, stand_in, offer):
    """keep whose search finds only an offer over its spend ceiling sends no create, exits 2, and ends on the line that
    no offer passes the rule, nothing was rented and the command to run again. It ended on "nothing rented" alone, with
    no word of what to do next."""
    cli = tmp_path / "cli"
    stand_in(cli, [], offers=[offer | {"dph_total": 5.0}], created=NEVER_STARTED)
    argv = ["keep", *ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(tmp_path / "run")]

    ended = gpu_run.main([*argv, "--vastai", str(cli / "vastai")])

    last = capsys.readouterr().out.splitlines()[-1]
    assert (ended, created_offers(cli), NO_OFFER in last, last.endswith(NOTHING_RENTED)) == (
        2,
        [],
        True,
        True,
    )


@pytest.mark.model
@pytest.mark.assertion("RENTAL-23")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
def test_no_create_starts_once_the_rentals_deadline_has_passed(tmp_path, capsys, stand_in, offer):
    """A rental whose deadline passed before its create, here a minute before it started, sends no create, rents
    nothing and ends on the line that the deadline passed, nothing was rented and the command to run again. A create
    sent past the deadline makes a box that bills until its guard ends it, with no time left to run anything on it."""
    stand = stand_in(tmp_path / "cli", [], offers=[offer], created=NEVER_STARTED)
    deadline = Deadline.at(time.time() - 60, 1.0)
    rule = offer_rule(["RTX 5090"], 1.0, deadline, disk_gb=64, download_gb=10.0, min_gpu_bytes={})
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    label = "erfan-gpu-lane-a9c54f0e"
    order = Order(label=label, commit=commit_of("HEAD"), run_dir=run_dir, rule=rule, deadline=deadline, max_usd=1.0)

    rental = rent(stand.vast, order, lambda rental: rental)

    last = capsys.readouterr().out.splitlines()[-1]
    assert (rental, created_offers(stand.folder), "deadline passed" in last, last.endswith(NOTHING_RENTED)) == (
        None,
        [],
        True,
        True,
    )


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-23")
@pytest.mark.parametrize(
    ("status", "alone"),
    [
        (400, True),
        (404, True),
        (409, True),
        (410, True),
        (None, True),
        (401, False),
        (402, False),
        (403, False),
        (429, False),
        (502, False),
    ],
    ids=["400", "404", "409", "410", "failed-reply", "401", "402", "403", "429", "502"],
)
def test_only_a_refusal_of_the_offer_lets_the_next_offer_take_the_create(status, alone):
    """A create refused with 400, 404, 409 or 410, or with a reply that says it failed, is refused for its offer
    alone, so keep may send it to the next offer; a key or credit refusal (401, 402, 403), a rate limit (429) and a
    server error (502) are not. Counting one of those as the offer's would send creates that the account's refusal
    stops alike, or a second create beside a box the server error made."""
    assert Refusal(status, NO_SUCH_ASK).offer_alone is alone
