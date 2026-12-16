"""A record judged again under the current label rule (`python -m pluralis.cli.rejudge`, REPRODUCE-11).

The run is V4 Pro's on a ring of four stages, c1 to c4 of a recorded seed (part-c's: vast hosts 565809, 406593, 637030
and 462409, at documentation addresses, which have no public /24), labelled a working check by an older rule. Its check
part recorded frame digests and its bench part didn't, and each part's gate copy records the stages' clusters only
when a case gives it them, as gates older than the rule of one stage a cluster don't. The bench part's gate class
holds b198's own prose figures, whose median's lower bound, 12.40 tok/s, clears Pro's 5 tok/s floor, so its verdict is
a pass once the ring is a validation. Each expected value is written here by hand from those inputs.
"""

import hashlib
import json
import subprocess
from pathlib import Path

import msgspec
import pytest

from pluralis.cli import metrics, rejudge
from pluralis.cli.bench_report import PartError
from pluralis.cli.placement import entries
from pluralis.cli.placement.seed_records import Seed
from pluralis.cli.record import Record

PRO = "deepseek-ai/DeepSeek-V4-Pro-0813"
SEED = Path(__file__).parent / "placement" / "run_records" / "part-c" / "seed.json"
STAGES = ("c1", "c2", "c3", "c4")
ADDRESSES = ("192.0.2.1:4001", "192.0.2.2:4002", "192.0.2.3:4003", "192.0.2.4:4004")
OLD_REASON = "192.0.2.2 holds more than one stage"
# why: a vast host behind two of the ring's addresses, as the gate records it
APART = {"192.0.2.1": "host 1", "192.0.2.2": "host 2", "192.0.2.3": "host 3", "192.0.2.4": "host 4"}
HOST_7 = {"clusters": APART | {"192.0.2.2": "host 7", "192.0.2.4": "host 7"}}
PASSED, UNJUDGED = ["pass", 5.0, None], [None, None, "not judged: working check"]
SUMMARY = {
    "requests": 30,
    "rated": 30,
    "one_delivery": 0,
    "median_tok_s": 13.917,
    "p10_tok_s": 11.256,
    "lower_bound_95_tok_s": 12.405,
    "lower_bound_rank": 11,
    "acceptance": {
        "expected_committed": 2.807,
        "survival": [0.736, 0.49, 0.298, 0.176, 0.107],
        "accepted_per_round": 1.814,
        "share_accepted": 0.363,
        "first_draft_acceptance": 0.737,
        "rounds": 2735,
        "drafted_rounds": 2735,
    },
    "effective": {"rated": 30, "p50_tok_s": 13.15, "p10_tok_s": 10.6, "p5_tok_s": 10.45, "p1_tok_s": 10.06},
    "ttft": {"requests": 30, "p50_s": 1.17, "p95_s": 1.54, "p99_s": 4.4},
}


def seed_of(hosts: dict[str, int]) -> bytes:
    """The recorded seed with each candidate `hosts` names moved onto the vast host it gives."""
    record = json.loads(SEED.read_bytes())
    for candidate in record["candidates"]:
        candidate["host_id"] = hosts.get(candidate["name"], candidate["host_id"])
    return json.dumps(record).encode()


def gate(held: dict[str, dict[str, str]], seed: bytes) -> bytes:
    """A gate made from `seed` that measured every hop of the ring at 10 ms, under the decided bar, naming the seed's
    entries for its stages among its inputs, and holding their clusters as `held` has them: empty for a gate written
    before gates recorded them."""
    made = entries.digests("seed.json", entries.within(msgspec.json.decode(seed, type=Seed), STAGES))
    hops = [
        {
            "src": STAGES[i],
            "dst": STAGES[(i + 1) % 4],
            "refused": None,
            "connects": 20,
            "failed": 0,
            "slow": 0,
            "median_ms": 10.0,
            "qualified_ms": 25.0,
            "healthy": True,
        }
        for i in range(4)
    ]
    return json.dumps(
        {"inputs": made, "utc": "2026-11-29T08:36:05+00:00", "hops": hops, "passed": True, **held}
    ).encode()


def part(folder: Path, name: str, *, frame_digests: bool, recorded: bytes, copy: bytes) -> dict[str, object]:
    """Part `name`'s gate copy `copy` and its result in the session `folder`, and its record entry as the run wrote
    it: measured by run r1 behind the gate `recorded`, labelled a working check for the shared address, its prose
    class unjudged for that."""
    own = folder / "parts" / name
    (own / "main").mkdir(parents=True)
    (own / "hops.json").write_bytes(copy)
    result = json.dumps({"settings": {"draft_length": 5, "frame_digests": frame_digests}}).encode()
    (own / "main" / "result.json").write_bytes(result)
    unjudged = "not judged: frame records on" if frame_digests else "not judged: working check"
    stalls = {"gaps": 2735, "stalls": 0, "stall_share": 0.0, "p99_gap_s": 0.23}
    row = {"summary": SUMMARY, "upper_bound_95_tok_s": 15.18, "stalls": stalls, "held_requests": 0}
    served = {
        "run_id": "r1",
        "epoch": {"ring_id": "ring-1", "stages": ["head", "body-1", "body-2", "tail"]},
        "hops": [],
        "gate_sha256": hashlib.sha256(recorded).hexdigest(),
        "recorded": 30,
        "files": {"main/result.json": hashlib.sha256(result).hexdigest()},
        "ring": {"label": "working check", "label_reasons": [OLD_REASON], "attributed": None},
    }
    report = {
        "label": "working check",
        "label_reasons": [OLD_REASON],
        "draft_length": 5,
        "round_s": 0.2,
        "classes": {"prose": {**row, "floor_tok_s": None, "verdict": None, "unjudged": unjudged}},
    }
    asked = {"temperature": 1.0, "drafting_rule": "sampled"}
    return {"status": "measured", "asked": asked, "planned": 30, "recorded": 30, "served": [served], "report": report}


def run_of(tmp_path: Path, recorded: bytes, copy: bytes, seed: bytes) -> Path:
    """Run r1's folder as reproduce left it: its placement's seed `seed`, its session's plan, each part's gate copy
    `copy` and result, and its record, which names the gate `recorded`."""
    run = tmp_path / "r1"
    session = run / "ring"
    session.mkdir(parents=True)
    (run / "place").mkdir()
    (run / "place" / "seed.json").write_bytes(seed)
    places = [{"bind": f"172.17.0.2:{address[-4:]}", "advertise": address} for address in ADDRESSES]
    (session / "plan.json").write_text(json.dumps({"stages": places[:-1], "tail": places[-1]}))
    workload = {"path": "check.jsonl", "sha256": "0" * 64}
    prereg = {
        "version": 1,
        "name": "deepseek-v4-pro-eu6",
        "model": PRO,
        "commit": "d" * 40,
        "stages": 4,
        "draft_length": 5,
        "workloads": {"w": workload},
        "parts": [{"name": "check", "workload": "w", "frame_digests": True}, {"name": "bench", "workload": "w"}],
        "expected_usd": 200.0,
    }
    attempt = {
        "run_id": "r1",
        "started_utc": "2026-11-29T06:59:50+00:00",
        "owner": "erfan",
        "commit": "d" * 40,
        "store": "https://store.example",
        "seed": [],
        "max_usd": 900.0,
    }
    parts = {
        "check": part(session, "check", frame_digests=True, recorded=recorded, copy=copy),
        "bench": part(session, "bench", frame_digests=False, recorded=recorded, copy=copy),
    }
    record = {
        "version": 1,
        "preregistration": prereg,
        "preregistration_sha256": "e" * 64,
        "attempts": [attempt],
        "parts": parts,
        "complete": True,
    }
    (run / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    return run


def head() -> str:
    """The commit of the checkout this package sits in, read with git apart from the code under test."""
    here = Path(rejudge.__file__).parent
    return subprocess.run(
        ("git", "-C", str(here), "rev-parse", "HEAD"), capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-11")
@pytest.mark.parametrize(
    ("held", "hosts", "label", "reasons", "prose"),
    [
        ({"clusters": APART}, {}, "validation", [], PASSED),
        ({}, {}, "validation", [], PASSED),
        ({}, {"c4": 406593}, "working check", ["body-1 and tail share one cluster (host 406593)"], UNJUDGED),
        (HOST_7, {}, "working check", ["body-1 and tail share one cluster (host 7)"], UNJUDGED),
        ({"inputs": {"seed.json": hashlib.sha256(seed_of({})).hexdigest()}}, {}, "validation", [], PASSED),
    ],
    ids=[
        "four clusters apart",
        "an old gate, its seed's entries on four hosts",
        "an old gate, its seed's entries putting two stages on one host",
        "the gate's clusters join two addresses",
        "an old gate naming its whole seed, as MiMo's does",
    ],
)
def test_a_record_is_judged_again_into_a_new_record_beside_it(  # why: two fixtures and the row's five columns
    tmp_path, capsys, held, hosts, label, reasons, prose
):
    """The bench part's rings, label, reasons and prose verdict follow the rule of one stage a cluster, by the
    clusters its gate records, or an old gate's from the seed entries it was made from, each named by its own SHA-256
    or within the whole seed's; the check part stays unjudged for its frame digests whatever its label; every measured
    figure is the old record's; the new record names the old one's SHA-256, the commit that judged it and the rule;
    and the old record's bytes are untouched. A rebuild that patched the label alone, judged a check part, left out
    the gate's clusters, made every old gate a working check, refused one naming its whole seed, took an old gate's
    ring as apart whatever its seed holds, or wrote over the run's record would fail."""
    seed = seed_of(hosts)
    run = run_of(tmp_path, gate(held, seed), gate(held, seed), seed)
    before = (run / "record.json").read_bytes()
    assert rejudge.main([str(run)]) == 0
    revision = head()
    written = run / f"record-rejudged-{revision[:12]}.json"
    new = json.loads(written.read_text())
    bench, check = new["parts"]["bench"], new["parts"]["check"]
    row = bench["report"]["classes"]["prose"]
    assert (bench["report"]["label"], bench["report"]["label_reasons"]) == (label, reasons)
    assert (bench["served"][0]["ring"]["label"], bench["served"][0]["ring"]["label_reasons"]) == (label, reasons)
    assert [row["verdict"], row["floor_tok_s"], row["unjudged"]] == prose
    assert row["summary"] == SUMMARY
    assert check["report"]["classes"]["prose"]["unjudged"] == "not judged: frame records on"
    assert new["rebuilt"] == {
        "record_sha256": hashlib.sha256(before).hexdigest(),
        "revision": revision,
        "rule": metrics.CLUSTER_RULE,
    }
    assert (run / "record.json").read_bytes() == before
    assert hashlib.sha256(written.read_bytes()).hexdigest() in capsys.readouterr().out
    msgspec.json.decode(written.read_bytes(), type=Record)


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-11")
@pytest.mark.parametrize(
    ("copied", "seed", "refusal"),
    [
        (HOST_7, SEED.read_bytes(), "where the record names"),
        ({}, seed_of({"c4": 406593}), "made from other entries for c4 than"),
    ],
    ids=["a gate copy that isn't the record's", "an old gate whose seed entry changed since"],
)
def test_records_the_run_didnt_leave_are_refused_before_anything_is_written(tmp_path, copied, seed, refusal):
    """A gate copy whose bytes aren't the ones the record names, or an old gate whose seed entries the run's seed no
    longer holds, is refused, and no new record is written; a rebuild that labelled from a file the run didn't leave
    would pass."""
    run = run_of(tmp_path, gate({}, SEED.read_bytes()), gate(copied, SEED.read_bytes()), seed)
    with pytest.raises(PartError, match=refusal):
        rejudge.main([str(run)])
    assert sorted(path.name for path in run.iterdir()) == ["place", "record.json", "ring"]
