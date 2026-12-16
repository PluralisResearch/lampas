"""The placement history: the starter file the wheel ships, a user's own lines read over it, and the round trip it
predicts for a pair. The user's hosts and sites are made up: vast host ids 1 to 9 on private-use AS numbers (RFC 6996),
which no starter key holds.
"""

import json
import re
from pathlib import Path

import pytest

from pluralis.cli.placement import history
from pluralis.cli.placement.places import Place

# why: the forms the release keeps out of the history, as the rebuild that writes it refuses them: a /24 written as
# its first three numbers, which every IPv4 address holds; an IPv6 address, a run of hex digits and at least two
# colons; and a number of 7 or more digits, an instance id, since a vast host id runs to 6
SLASH_24 = re.compile(r"\b[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\b")
IPV6 = re.compile(r"(?<![0-9A-Za-z:])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![0-9A-Za-z:])")
LONG_NUMBER = re.compile(r"\b[0-9]{7,}\b")
EQUATOR = Place(name="equator", city="nowhere", latitude=0.0, longitude=0.0)
# why: one degree of longitude east on the equator, 111.195 km at the mean Earth radius of 6,371 km
EAST = Place(name="east", city="nowhere", latitude=0.0, longitude=1.0)


def host(last: str, day: str, *, silent: int = 0) -> dict[str, object]:
    return {"rented": 1, "silent": silent, "check_failed": 0, "trace_silent": 0, "last": last, "last_day": day}


def pair(a: str, b: str, rtt_ms: list[float], day: str) -> dict[str, object]:
    return {
        "a": a,
        "b": b,
        "rtt_ms": rtt_ms,
        "resent_syns": 0,
        "connects": 60 * len(rtt_ms),
        "burst_a_to_b": [],
        "burst_b_to_a": [],
        "traces_proven": 0,
        "traces_refused": 0,
        "days": [day],
    }


def written(state_dir: Path, *lines: dict[str, object]) -> history.History:
    """The history `read` gives with `lines` as the user's own, each a placement's hosts and pairs."""
    text = "".join(json.dumps({"version": 1, "sites": {}} | line) + "\n" for line in lines)
    (state_dir / history.USER_FILE).write_text(text)
    return history.read(state_dir)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-46")
def test_the_shipped_history_parses_and_holds_no_address(tmp_path: Path):
    """The wheel's starter history decodes under the schema whose keys name a host id and its network or a cloud
    region, and its bytes hold no IPv4 or IPv6 address, no /24 written as its first three numbers and no number of 7
    or more digits. A rebuild that keyed a site by its address, its /24 or an instance id, or let one into any field,
    fails here, before the release ships it."""
    text = history.STARTER_FILE.read_text()

    found = history.read(tmp_path)

    assert found.hosts
    assert found.pairs
    assert SLASH_24.findall(text) == []
    assert IPV6.findall(text) == []
    assert LONG_NUMBER.findall(text) == []


@pytest.mark.unit
@pytest.mark.assertion("PLACE-46")
def test_a_users_newer_line_moves_a_hosts_last_outcome_and_a_pairs_median(tmp_path: Path):
    """A user's later placement adds to the earlier one: host 1, answered on the 20th and silent on the 21st, has
    rented 2 and is 0.67 likely silent; host 2, answered, 0.05; host 9, never rented, 0.17; and the pair measured at
    4, 5 and 9 ms then 20 and 21 ms predicts 9 ms, the median of all five. A reader that took the older line's outcome
    would give 0.05, one that replaced the runs 20.5 ms, and one that dropped the newer runs 5 ms."""
    sites = ("vast:1/AS64512", "vast:2/AS64513")
    ends = [history.End(site=site, place=EQUATOR) for site in sites]

    found = written(
        tmp_path,
        {
            "hosts": {"vast:1": host("answered", "2026-11-20"), "vast:2": host("answered", "2026-11-20")},
            "pairs": [pair(*sites, [4.0, 5.0, 9.0], "2026-11-20")],
        },
        {
            "hosts": {"vast:1": host("failed", "2026-11-21", silent=1)},
            "pairs": [pair(*sites, [20.0, 21.0], "2026-11-21")],
        },
    )

    assert found.hosts["vast:1"].rented == 2
    assert history.silent_chance(found, "vast:1/AS64512") == pytest.approx(0.67)
    assert history.silent_chance(found, "vast:2") == pytest.approx(0.05)
    assert history.silent_chance(found, "vast:9") == pytest.approx(0.17)
    assert history.rtt_ms(found, *ends) == (pytest.approx(9.0), "pair")


@pytest.mark.unit
@pytest.mark.assertion("PLACE-46")
@pytest.mark.parametrize(
    ("a", "b", "ms", "rung"),
    [
        pytest.param(
            history.site_key(None, None, "europe-west10-a"),
            history.site_key(1, 64512, None),
            5.0,
            "pair",
            id="the-pairs-own-median",
        ),
        pytest.param("vast:4/AS64513", "vast:3/AS64514", 18.0, "networks", id="its-networks-median-over-the-line"),
        pytest.param("vast:4/AS64513", "vast:9/AS64515", 11.935, "line", id="the-line-over-its-networks-median"),
        pytest.param("vast:7/AS64516", "vast:8/AS64517", 11.935, "line", id="the-line-through-distance"),
    ],
)
def test_only_a_pairs_own_runs_predict_it_under_the_line(tmp_path: Path, a: str, b: str, ms: float, rung: str):
    """A measured pair predicts its own median, 5 ms of 4, 5 and 9, the GCP end keyed by its zone's region. An
    unmeasured pair between AS64513 and AS64514 predicts their pairs' median, 18 ms of 16 and 20 (19 ms if it pooled
    their runs), over the line. One between AS64513 and AS64515, whose one pair ran 4 ms between two other sites,
    takes the line, as one between two networks the history never measured does: 9.5 ms plus 0.0219 ms a km over
    111.195 km, 11.935 ms. Taking the 4 ms would price two sites it never measured as neighbours wherever they sit."""
    found = written(
        tmp_path,
        {
            "hosts": {},
            "pairs": [
                pair("gcp:europe-west10", "vast:1/AS64512", [4.0, 5.0, 9.0], "2026-11-20"),
                pair("vast:2/AS64513", "vast:3/AS64514", [16.0], "2026-11-20"),
                pair("vast:2/AS64513", "vast:5/AS64514", [18.0, 20.0, 22.0], "2026-11-20"),
                pair("vast:2/AS64513", "vast:6/AS64515", [4.0], "2026-11-20"),
            ],
        },
    )

    assert history.rtt_ms(found, history.End(site=a, place=EQUATOR), history.End(site=b, place=EAST)) == (
        pytest.approx(ms, abs=0.001),
        rung,
    )


@pytest.mark.unit
@pytest.mark.assertion("PLACE-53")
@pytest.mark.parametrize(
    ("proven", "dark"),
    [(0, {604253}), (1, set())],
    ids=["no trace proved a hop of it", "a trace proved a hop of its site"],
)
def test_a_host_whose_traceroutes_drew_no_answer_is_dark_until_a_trace_proves_its_hop(
    tmp_path: Path, proven: int, dark: set[int]
):
    """The starter history holds host 604253 trace-silent, so every search passes over it as dark; once a user's
    placement proves a hop of its site by a trace, which takes an answer from outside its network, it is dark no more.
    A reader that kept a host dark past a proven hop would keep a host out whose network answers."""
    known = pair("vast:214845/AS210712", "vast:604253/AS215704", [3.2], "2026-11-30") | {"traces_proven": proven}

    found = written(tmp_path, {"hosts": {}, "pairs": [known]})

    assert history.dark_hosts(found) & {604253} == dark
