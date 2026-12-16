"""Splitting a lane's collected tests into parts, so CI runs one lane as several jobs side by side.

`--shard K/N` (the test kit's plugin) keeps part K of the N parts of a session's collected tests. A part is a set of
whole test modules, so a module's module-scoped fixtures, the ring lane's reference runs among them, are set up in one
job only. The modules go largest first, each to the part with the fewest seconds so far, by the seconds each test took
in a recorded CI run (`tools/durations/<lane>.json`); a test the record lacks counts as the mean of the recorded tests
collected beside it, so a new test moves the balance and never the split's completeness. Every test the record names
counts, collected in this session or not: a lane can run as two sessions, as the ring lane's quick and slow steps do in
each part, and a split of each session's tests alone would give both sessions' largest modules to part 1, while a split
of the whole record gives each module the same part in both sessions, while the record holds their tests, and balances
what each part runs across them. The split depends only on the collected node ids and the record, and each module's
seconds are an exact sum over sorted node ids, so every part's session and every xdist worker in it, on any runner and
under any hash seed, computes the same split. Each kept test carries its session's collection, the count of tests
collected and a digest of their node ids, which the lane runner's merge reads to prove the parts cover the collection
exactly once (`tools/runner/merge.py`).
"""

import argparse
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

DURATIONS_DIR = Path("tools/durations")
# why: a module whose tests no record names, in a session where no collected test has a record, still needs a weight
UNRECORDED_S = 1.0


def parse_part(value: str) -> tuple[int, int]:
    """A `--shard` value, `2/5`, as (2, 5), part 2 of 5; anything but whole numbers with 1 <= K <= N is refused at
    parse, by the pytest option and by the lane runner's."""
    part, slash, count = value.partition("/")
    if not (slash and part.isdecimal() and count.isdecimal() and 1 <= int(part) <= int(count)):
        message = f"{value!r} is not a part K of N, written K/N with 1 <= K <= N"
        raise argparse.ArgumentTypeError(message)
    return int(part), int(count)


def module_of(nodeid: str) -> str:
    """The test module a node id belongs to, its path before the first `::`."""
    return nodeid.partition("::")[0]


def recorded_seconds(root: Path, lane: str) -> dict[str, float]:
    """The seconds each test of a lane took in the recorded CI run, or none when the lane has no record. A record is
    `{"source": <the run>, "seconds": {<node id>: <seconds>}}`, as the lane runner's merge writes it."""
    path = root / DURATIONS_DIR / f"{lane}.json"
    if not path.is_file():
        return {}
    record = json.loads(path.read_text(encoding="utf-8"))
    return {str(nodeid): float(seconds) for nodeid, seconds in record["seconds"].items()}


def module_seconds(nodeids: Iterable[str], recorded: Mapping[str, float]) -> dict[str, float]:
    """The expected seconds of each module of the collected tests and every other test the record names: a recorded
    test at its seconds, and a collected test the record lacks at the mean of the recorded tests collected. Each sum
    is `math.fsum`'s, exact before its one rounding, over sorted node ids, so a module's seconds are the same bits in
    every process; a running sum in a set's order follows the process's hash seed and differs in the last bits, which
    flips a near tie in the split."""
    collected = sorted(set(nodeids))
    known = [recorded[nodeid] for nodeid in collected if nodeid in recorded]
    unknown = math.fsum(known) / len(known) if known else UNRECORDED_S
    costs = dict.fromkeys(collected, unknown) | dict(recorded)
    tests: dict[str, list[float]] = {}
    for nodeid in sorted(costs):
        tests.setdefault(module_of(nodeid), []).append(costs[nodeid])
    return {module: math.fsum(seconds) for module, seconds in tests.items()}


def split_modules(seconds: Mapping[str, float], count: int) -> list[frozenset[str]]:
    """The modules of each of `count` parts: largest first, each to the part with the fewest seconds so far, the
    lowest-numbered part on a tie; equal seconds order by path, so the split is the same in every session."""
    loads = [0.0] * count
    parts: list[set[str]] = [set() for _ in range(count)]
    for module, cost in sorted(seconds.items(), key=lambda entry: (-entry[1], entry[0])):
        lightest = min(range(count), key=lambda index: (loads[index], index))
        parts[lightest].add(module)
        loads[lightest] += cost
    return [frozenset(part) for part in parts]


def split(nodeids: Iterable[str], recorded: Mapping[str, float], count: int) -> list[frozenset[str]]:
    """The modules of each of `count` parts of the collected tests and every other test the record names, by the
    recorded seconds."""
    return split_modules(module_seconds(nodeids, recorded), count)


def collection_tag(nodeids: Sequence[str]) -> str:
    """A session's collection as `<count> <digest>`: how many tests it collected and the first 12 hex digits of the
    SHA-256 of their sorted node ids, one per line."""
    digest = hashlib.sha256("\n".join(sorted(nodeids)).encode("utf-8")).hexdigest()[:12]
    return f"{len(nodeids)} {digest}"
