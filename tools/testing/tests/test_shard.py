"""The split of a lane's tests into the parts CI runs as separate jobs (`pluralis.testing.shard`)."""

import json
import os
import subprocess
import sys

import pytest

from pluralis.testing.shard import split


@pytest.mark.unit
@pytest.mark.assertion("SHARD-1")
@pytest.mark.parametrize(
    ("nodeids", "recorded", "count", "parts"),
    [
        pytest.param(
            ["a.py::t", "b.py::t", "c.py::t", "d.py::t"],
            {"a.py::t": 10.0, "b.py::t": 6.0, "c.py::t": 5.0, "d.py::t": 1.0},
            2,
            [{"a.py", "d.py"}, {"b.py", "c.py"}],
            id="largest-first-to-the-lightest-part",
        ),
        pytest.param(
            ["a.py::t", "b.py::t", "c.py::t"],
            {"a.py::t": 9.0, "b.py::t": 1.0},
            3,
            [{"a.py"}, {"c.py"}, {"b.py"}],
            id="an-unrecorded-test-counts-as-the-recorded-mean",
        ),
    ],
)
def test_a_split_gives_each_module_to_the_part_with_the_fewest_recorded_seconds(nodeids, recorded, count, parts):
    """Modules go largest first to the part with the fewest seconds so far, and a test the record lacks (c.py) counts
    as the mean of the recorded tests collected, 5 s here, so it comes before b.py's 1 s. A split by count or by name
    would leave one CI job holding most of the lane's time, and one that counted a new test as nothing would pile new
    modules into one part. The expected parts are worked by hand: 10 to part 1, 6 and 5 to part 2, 1 to part 1; and 9,
    then 5, then 1, one to each part."""
    assert split(nodeids, recorded, count) == [frozenset(part) for part in parts]


@pytest.mark.unit
@pytest.mark.assertion("SHARD-2")
def test_two_sessions_of_one_lane_split_their_record_into_the_same_balanced_parts():
    """The ring lane's quick and slow steps are two sessions of one part, each splitting its own tests by the same
    record. A split of each session's tests alone gives both sessions' largest module, q1.py's 6 s and s1.py's 8 s, to
    part 1, which then runs 14 s against part 2's 8 s. Counting every recorded test, both sessions give each module the
    same part, and each part runs 11 s. The expected parts are worked by hand: 8 (s1) to part 1, 6 (q1) and 5 (q2) to
    part 2, then 2 (s2) and 1 (q3) to part 1."""
    recorded = {"q1.py::t": 6.0, "q2.py::t": 5.0, "q3.py::t": 1.0, "s1.py::t": 8.0, "s2.py::t": 2.0}
    expected = [{"s1.py", "s2.py", "q3.py"}, {"q1.py", "q2.py"}]

    quick = split(["q1.py::t", "q2.py::t", "q3.py::t"], recorded, 2)
    slow = split(["s1.py::t", "s2.py::t"], recorded, 2)

    assert ([set(part) for part in quick], [set(part) for part in slow]) == (expected, expected)


# why: adding b.py's tests one at a time in set order gives 0.6000000000000001 s under seed 0 and 0.6 s under seed 1,
# so these two seeds split the case below differently unless each module's sum is exact
HASH_SEEDS = ("0", "1")
SPLIT_IN_A_PROCESS = """\
import json, sys
from pluralis.testing.shard import split
nodeids, recorded, count = json.load(sys.stdin)
print(json.dumps([sorted(part) for part in split(nodeids, recorded, count)]))
"""


def split_under_seed(case: str, seed: str) -> list[list[str]]:
    """The parts, each its sorted modules, of a split of `case` (JSON node ids, record and count) run in a fresh
    process under hash seed `seed`."""
    child = subprocess.run(
        (sys.executable, "-c", SPLIT_IN_A_PROCESS),
        input=case,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONHASHSEED": seed},
    )
    return json.loads(child.stdout)


@pytest.mark.unit
@pytest.mark.assertion("SHARD-3")
def test_processes_under_different_hash_seeds_split_a_lane_into_the_same_parts():
    """Each xdist worker of a CI part splits the lane itself, in its own process under its own hash seed, and keeps
    the modules its part holds; workers that split differently collect different tests, and the part fails. Here a.py
    takes 0.6 s and b.py takes 0.1, 0.2 and 0.3 s, whose exact sum rounds to 0.6 s, so the two tie and the path order
    puts a.py in part 1, under every seed. Adding b.py's tests one at a time in set order gives 0.6 s or
    0.6000000000000001 s by the seed, and the larger goes first."""
    case = json.dumps(
        [
            ["a.py::t", "b.py::t1", "b.py::t2", "b.py::t3"],
            {"a.py::t": 0.6, "b.py::t1": 0.1, "b.py::t2": 0.2, "b.py::t3": 0.3},
            2,
        ]
    )

    splits = [split_under_seed(case, seed) for seed in HASH_SEEDS]

    assert splits == [[["a.py"], ["b.py"]]] * len(HASH_SEEDS)
