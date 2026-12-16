"""The vast listing read a page at a time, as a destroy proves its box gone through it (RENTAL-5), against the stand-in
for the vast CLI that `conftest.py` makes of `stand_in.py`. Its `show instances --limit N` prints one page of the
listing by id as vast's API answers it, with the next page's token and the count of all; from the page a `blank` file
names on, `{}`, as vast CLI 1.5.1 prints a page the API answers with an HTTP 200 whose body holds no instances list;
and from the page a `cut` file names on, no next page's token while instances remain. Its `show instance ID` prints
`{"instances": null}` for an id it doesn't hold, or the API's refusal with the status a `show-status` file holds.
And a create's listing asked while another thread's listing is in flight, its pages answering late from the account
as they read it (RENTAL-29). Every expected value is written by hand.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

import pytest

from pluralis.cli.vast import Created, Refusal, create, destroy

INSTANCE_ID: Final = 58020251
LABEL: Final = "erfan-gpu-lane-a9c54f0e"
OWN: Final[dict[str, object]] = {"id": INSTANCE_ID, "label": LABEL, "actual_status": "running"}
# why: 25 boxes of another owner with ids below this rental's, a whole first page of vast's listing, so this rental's
# box sits on its second page, as the team account's listing, ordered by id, puts the newest boxes last
OTHER_IDS: Final = list(range(58020000, 58020025))
OTHERS: Final[list[dict[str, object]]] = [
    {"id": number, "label": f"other-train-{number}", "actual_status": "running"} for number in OTHER_IDS
]
# why: an offer whose create vast answers with HTTP 502 after making the box, as a server error leaves a create whose
# box exists
OFFER: Final = 61000001
MADE_THEN_REFUSED: Final[dict[str, object]] = {
    "id": INSTANCE_ID,
    "refusals": {str(OFFER): [502, "Bad Gateway", "made"]},
}
# units: seconds a test waits for the stand-in to mark what it did
MARKED_S: Final = 5.0


def marked(path: Path) -> bool:
    """Whether `path` exists within MARKED_S."""
    end = time.monotonic() + MARKED_S
    while not path.exists() and time.monotonic() < end:
        time.sleep(0.01)
    return path.exists()


@pytest.mark.model
@pytest.mark.assertion("RENTAL-5")
@pytest.mark.parametrize(
    ("instances", "faults", "expected_ids"),
    [
        pytest.param([*OTHERS, OWN], {}, OTHER_IDS, id="own-box-on-the-listings-second-page"),
        pytest.param([OWN | {"lag": 2}], {}, [], id="own-box-missing-from-two-lagging-listings"),
        pytest.param([], {}, [], id="own-box-already-gone"),
        pytest.param([], {"show-status": "404"}, [], id="a-box-vast-answers-with-404"),
    ],
)
def test_destroy_finds_its_box_on_any_page_and_reads_one_vast_no_longer_holds_as_gone(
    tmp_path, stand_in, instances, faults, expected_ids
):
    """The box on the listing's second page, behind 25 of another owner's, and a box two lagging listings omit while
    `show instance` shows it, are destroyed and proven gone; a box vast no longer holds, answered `{"instances": null}`
    or with HTTP 404, reads gone. A listing that read only its first page, or counted two absences before any destroy,
    would count the live box gone and leave it billing."""
    stand = stand_in(tmp_path / "cli", instances, faults=faults)

    left = destroy(stand.vast, INSTANCE_ID, LABEL, pause_s=0.0)

    assert (stand.listed(), left) == (expected_ids, None)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-5")
@pytest.mark.parametrize(
    ("instances", "faults", "expected_ids"),
    [
        pytest.param([OWN], {"blank": "1"}, [INSTANCE_ID], id="a-listing-whose-reply-holds-no-instances"),
        pytest.param(
            [*OTHERS, OWN],
            {"blank": "2"},
            [*OTHER_IDS, INSTANCE_ID],
            id="a-second-page-whose-reply-holds-no-instances",
        ),
        pytest.param([*OTHERS, OWN], {"cut": "1"}, [*OTHER_IDS, INSTANCE_ID], id="a-listing-ended-before-its-count"),
        pytest.param(
            [OWN | {"lag": 1}], {"show-status": "503"}, [INSTANCE_ID], id="a-look-by-id-the-api-refuses-with-503"
        ),
    ],
)
def test_a_listing_page_without_its_instances_leaves_the_box_and_fails_the_destroy(
    tmp_path, stand_in, instances, faults, expected_ids
):
    """A listing whose reply holds no instances, on its first page or on a later one, as vast's API answers with an
    HTTP 200 whose body has no instances list, or one that ends before the instances it counts, leaves the box listed
    and the destroy failed with its reason; so does a look by id, for a box a lagging listing omits, that the API
    refuses with HTTP 503. Read as no instances, two such listings counted the box gone with no destroy sent, and a
    refused look read as no such instance would do the same, so the box billed on."""
    stand = stand_in(tmp_path / "cli", instances, faults=faults)

    left = destroy(stand.vast, INSTANCE_ID, LABEL, pause_s=0.0)

    assert (stand.listed(), left is not None) == (expected_ids, True)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-29")
def test_a_create_refused_after_it_made_its_box_finds_it_past_a_listing_already_in_flight(tmp_path, stand_in):
    """Another thread's listing is in flight, its page answering 0.5 s late from the account as it read it, without the
    box, when a create that vast answers with HTTP 502 after making its box asks for the listing that settles it: the
    create gives that box with its refusal, and the listing in flight the account as it was. A create whose read joined
    the listing already in flight would take that listing's account, miss the box and leave it billing unseen."""
    stand = stand_in(tmp_path / "cli", [], created=MADE_THEN_REFUSED, faults={"listing-s": "0.5"})

    with ThreadPoolExecutor(max_workers=1) as pool:
        earlier = pool.submit(stand.vast.listing)
        assert marked(stand.folder / "listing-read")
        made = create(stand.vast, OFFER, LABEL, disk_gb=64)

    assert (earlier.result(), made) == ({}, Created(INSTANCE_ID, Refusal(502, "Bad Gateway")))
