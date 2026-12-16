"""X2 by projection (WANPP-7): a frozen run's decode rounds projected onto a ring session's hops, against the ring's
rounds in the same context bins. A hand-made record under the 2026-10-01 V4 Flash manifest (K = 5, three stages), each
of its rounds ten times over (K = 5 rounds of 40, 50 and 60 ms at 100 to 120 positions and of 80 ms at 1,500, and a
200 ms round of 2 drafts), and a hand-made ring run of K = 5 rounds at 200 positions, each of its three spans ten times
over, give the values worked out in each test.
"""

import json
from pathlib import Path

import pytest

from pluralis.contracts.plan import Operation
from pluralis.contracts.round_record import ROUND_RECORD_VERSION, RoundRecord, RoundRow, encode_round_record
from pluralis.contracts.stamps import StageStamp
from pluralis.testing import projection
from pluralis.testing.previous_engine import LoggedRound, logged_rounds

# why: the record's rounds as (positions before it, span in ms, drafts offered), each ten times over, so each bin the
# ring reaches holds MIN_BIN_ROUNDS; the last offered 2, so no K = 5 comparison takes it
ROUNDS = ((100, 40, 5), (110, 50, 5), (120, 60, 5), (1500, 80, 5), (130, 200, 2))
COPIES = 10
MANIFEST = Path(__file__).parent / "data" / "previous" / "flash-runtime-manifest.json"
# why: three hops of 1 ms each way at 1 Gbit/s carrying 125,000, 125,000 and 0 bytes: 2 + 2 + 1 = 5 ms at their floor
RECORDED = [{"src": s, "dst": d, "lat_ms": 1.0, "rate_bps": 1e9} for s, d in (("x", "y"), ("y", "z"), ("z", "x"))]
FRAMES = (125_000, 125_000, 0)
# why: the session's gate reads 10 ms round trips on its three hops and its choice 1,000 Mbit/s on each
SESSION = (("p", "q"), ("q", "r"), ("r", "p"))


def written(path: Path, value: object) -> Path:
    """`value` as JSON in `path`."""
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def numbered() -> list[tuple[int, int, int, int]]:
    """ROUNDS, each COPIES times, as (round id, positions, span in ms, drafts offered), round ids from 1."""
    return [(n + 1, *r) for n, r in enumerate(r for r in ROUNDS for _ in range(COPIES))]


def record(folder: Path) -> Path:
    """The record's run folder: the client's request of the numbered rounds, each keeping 1 draft and committing 2,
    and each stage's round log with a frame of its drafts and one more position for each round, the head and body
    putting out 125,000 bytes and the tail none."""
    folder.mkdir()
    rounds = [{"rid": 0, "kind": "prefill", "t_send0": 0, "t_reply": 1, "offered": 0, "n": 0, "emitted": 1}]
    rounds += [
        {"rid": rid, "kind": "round", "t_send0": rid * 10**9, "t_reply": rid * 10**9 + ms * 10**6, "offered": k}
        | {"n": 1, "emitted": 2}
        for rid, _, ms, k in numbered()
    ]
    written(folder / "client.jsonl", {"kind": "request", "job": "j", "ok": True, "rounds": rounds})
    for stage, names in enumerate((("t_send0",), ("t_send0",), ("t_logits", "t_send0"))):
        frames = [
            {"kind": "frame", "job": "j", "rid": rid, "start_pos": context, "s": k + 1, "t_ready": 0, "t_recv": 10**6}
            | {name: (2 + n) * 10**6 for n, name in enumerate(names)}
            | {"t_send1": 5 * 10**6, "bytes_out": FRAMES[stage]}
            for rid, context, _, k in numbered()
        ]
        (folder / f"stage-0{stage}.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames), encoding="utf-8")
    return folder


def logged(folder: Path) -> list[LoggedRound]:
    """The record's logged rounds."""
    request = json.loads((folder / "client.jsonl").read_text(encoding="utf-8"))
    return logged_rounds([request], [folder / f"stage-0{n}.jsonl" for n in range(3)], 3)


def ring_run(folder: Path, spans_ms: tuple[int, ...]) -> Path:
    """A ring run at K = 5 of three stages whose decode rounds, each at 200 positions drafting 5, span `spans_ms`, each
    COPIES times over."""
    tail = folder / "ring" / "n2"
    tail.mkdir(parents=True)
    written(folder / "result.json", {"settings": {"draft_length": 5}, "manifest": {"stages": ["n0", "n1", "n2"]}})
    row = RoundRow(
        session_id="s-1",
        session_epoch=1,
        start_position=200,
        position_count=6,
        draft_count=5,
        accepted_count=3,
        committed_count=4,
    )
    stamp = StageStamp(arrival_us=0, started_us=0, departure_us=10_000)
    lines = [
        encode_round_record(
            RoundRecord(
                version=ROUND_RECORD_VERSION,
                ring_epoch=1,
                fencing_token=1,
                plan_id=n,
                operation=Operation.DECODE,
                rows=(row,),
                stage_stamps=(stamp, stamp, stamp),
                issued_us=0,
                completed_us=ms * 1000,
                verify_us=2000,
                draft_us=5000,
            )
        )
        for n, ms in enumerate((ms for ms in spans_ms for _ in range(COPIES)), 1)
    ]
    (tail / "round-records.jsonl").write_bytes(b"\n".join(lines) + b"\n")
    return folder


@pytest.mark.unit
@pytest.mark.assertion("WANPP-7")
def test_a_record_projected_onto_its_own_hops_keeps_its_rounds(tmp_path):
    """Onto its own hops the record's K = 5 rounds stay as recorded: a median of 50 ms in the bin from 0 and 80 ms in
    the bin from 1,024, the rounds that offered 2 drafts left out. A projection that moved a round by anything but the
    hops' difference would change the record before any session's hops entered it, and one that took the 200 ms
    rounds of 2 drafts would read 55."""
    hops = projection.record_hops(written(tmp_path / "hops.json", RECORDED))
    rounds = logged(record(tmp_path / "record"))

    found = projection.projection(
        5, rounds, recorded=hops, onto=hops, frames=FRAMES, rings=[ring_run(tmp_path / "ring", (60, 64, 70))]
    )

    assert [(b.start, b.previous_median_ms) for b in found.bins] == [(0, 50.0), (1024, 80.0)]


@pytest.mark.model
@pytest.mark.assertion("WANPP-7")
@pytest.mark.parametrize(
    ("spans", "median", "ratio", "status"),
    [((60, 64, 70), 64.0, 2 / 62, 0), ((66, 66, 70), 66.0, 4 / 62, 1)],
    ids=["the-ring-3.2%-over", "the-ring-6.5%-over"],
)
def test_wan_pps_rounds_move_by_the_hops_difference_and_the_ring_is_judged_per_covered_bin(
    tmp_path, spans, median, ratio, status
):
    """The record's frames put out 125,000, 125,000 and 0 bytes, so its hops of 1 ms each way at 1 Gbit/s are 2 + 2 + 1
    = 5 ms at their floor and the session's, 10 ms round trips at 1,000 Mbit/s, 6 + 6 + 5 = 17 ms: each wan-pp round
    grows by 12 ms, the bin from 0 to 52, 62 and 72, median 62. A ring at a median of 64 ms is 2 / 62 = 3.2% over and
    passes, exit 0; one at 66 is 4 / 62 = 6.5% over and fails, exit 1; the bin from 1,024, where the ring has no round,
    is not judged. A projection that took the full RTT, or added the session's hops without taking the record's out,
    would move the median off 62."""
    hop = {"refused": None, "connects": 8, "failed": 0, "slow": 0, "median_ms": 10.0, "qualified_ms": 9.0}
    hops = [hop | {"src": s, "dst": d, "healthy": True} for s, d in SESSION]
    gate = {"inputs": {}, "utc": "2026-11-04T00:00:00Z", "hops": hops, "passed": True}
    choice = {"edges": [{"src": s, "dst": d, "mbit_s": 1000.0} for s, d in SESSION]}
    words = ["--manifest", MANIFEST, "--record", record(tmp_path / "record"), "--out", tmp_path / "out"]
    words += [
        "--record-hops",
        written(tmp_path / "hops.json", RECORDED),
        "--gate",
        written(tmp_path / "gate.json", gate),
    ]
    words += ["--choice", written(tmp_path / "choice.json", choice), "--ring", ring_run(tmp_path / "ring", spans)]

    exit_status = projection.main([str(word) for word in words])

    found = json.loads((tmp_path / "out" / "projection.json").read_text())
    first, second = found["bins"]
    assert (found["recorded_floor_ms"], found["session_floor_ms"]) == pytest.approx((5.0, 17.0))
    assert (first["previous_median_ms"], first["ring_median_ms"], first["ratio"]) == pytest.approx(
        (62.0, median, ratio)
    )
    assert (exit_status, second["covered"]) == (status, False)
