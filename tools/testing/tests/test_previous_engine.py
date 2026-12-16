"""wan-pp's frozen runs: a manifest read only when it is one the code pins (WANPP-1), its records scored by the ring's
rules to the 2026-10-01 run's own table, and its round attributed part by part (WANPP-2), and a ring run of the
identity panel compared with its saved outputs (WANPP-3).

The manifest is the 2026-10-01 V4 Flash run's `frozen/runtime-manifest.json` cut to the fields scoring reads, a copy
FROZEN pins beside the record's own; the client records are that run's four K = 5 passes, cut the same way
(`data/previous/`, gzipped). The expected table is the
run's own, from its status page, never one this code computed.
"""

import gzip
import json
from pathlib import Path
from typing import Any, cast

import pytest

from pluralis.testing import previous_engine
from pluralis.testing.previous_engine import UnfrozenManifestError, read_frozen, round_attribution, saved_identity

DATA = Path(__file__).parent / "data" / "previous"
MANIFEST = DATA / "flash-runtime-manifest.json"


@pytest.mark.unit
@pytest.mark.assertion("WANPP-1")
def test_a_manifest_that_is_not_one_the_code_pins_is_refused(tmp_path):
    """The Flash manifest with K = 4 in place of 5 is no frozen manifest, so no record is scored or projected under it.
    Code that read any manifest would judge a run the measured run never was."""
    changed = tmp_path / "manifest.json"
    changed.write_text(MANIFEST.read_text(encoding="utf-8").replace('"K": 5', '"K": 4', 1))

    with pytest.raises(UnfrozenManifestError, match=r"manifest\.json: SHA-256 [0-9a-f]{64} is no frozen manifest"):
        read_frozen(changed)


@pytest.mark.model
@pytest.mark.assertion("WANPP-2")
def test_the_ring_rules_give_the_2026_10_01_runs_own_table_from_its_records(tmp_path):
    """The run's four K = 5 passes, 430 first occurrences, scored into a run folder give its status page's table:
    canonical code 50 at a median of 43.10 tok/s (bound 40.79, E[C] 3.09), novel code 100 at 38.99 (37.22, 2.84),
    reasoning 130 at 52.68 (51.39, 3.86), prose 150 at 37.70 (36.61, 2.83) and all 430 at 42.00 (41.23, 3.03), and
    the folder's result reads as the ring's. A conversion that times a delivery from another clock, counts the prefill
    as a decode round, drops the bonus token or keeps a failed request scores the control by other rules."""
    clients = []
    for name in ("ext-k5-b1", "ext-k5-b2", "ext-k5-b3", "deep-k5"):
        clients.append(tmp_path / f"{name}.jsonl")
        clients[-1].write_bytes(gzip.decompress((DATA / f"{name}.jsonl.gz").read_bytes()))

    status = previous_engine.main(
        [
            "score",
            "--manifest",
            str(MANIFEST),
            *(f"--client={path}" for path in clients),
            "--out",
            str(tmp_path / "run"),
        ]
    )

    result = json.loads((tmp_path / "run" / "result.json").read_text())
    table = {
        label: (c["requests"], c["median_tok_s"], c["lower_bound_95_tok_s"], c["acceptance"]["expected_committed"])
        for label, c in result["classes"].items()
    }
    assert status == 0
    expected = {
        "canonical code": (50, 43.10, 40.79, 3.09),
        "novel code": (100, 38.99, 37.22, 2.84),
        "reasoning": (130, 52.68, 51.39, 3.86),
        "prose": (150, 37.70, 36.61, 2.83),
        "all": (430, 42.00, 41.23, 3.03),
    }
    assert {label: row[0] for label, row in table.items()} == {label: row[0] for label, row in expected.items()}
    figures = {(label, i): value for label, row in table.items() for i, value in enumerate(row[1:])}
    wanted = {(label, i): value for label, row in expected.items() for i, value in enumerate(row[1:])}
    assert figures == pytest.approx(wanted, abs=0.005)
    assert (result["label"], result["settings"]["draft_length"]) == ("working check", 5)


RELAY_PARTS = (("receive", 0.5), ("compute", 10.0), ("egress", 0.5))


def frame(stage: int | str, rid: int, *times_ms: float) -> dict[str, Any]:
    """A round-log frame of job j at `times_ms`: readable, received, sent off and sent, or on the tail readable,
    received, verify rows ready, sent off and sent."""
    names = (
        ("t_ready", "t_recv", "t_logits", "t_send0", "t_send1")
        if stage == "tail"
        else ("t_ready", "t_recv", "t_send0", "t_send1")
    )
    times = {name: int(ms * 1e6) for name, ms in zip(names, times_ms, strict=True)}
    return {"kind": "frame", "stage": stage, "job": "j", "rid": rid} | times


@pytest.mark.unit
@pytest.mark.assertion("WANPP-2")
def test_the_previous_engines_round_is_attributed_part_by_part_from_its_round_log(tmp_path):
    """Round 1 takes 40 ms on the client's clock: the head and the body each receive for 0.5 ms, compute for 10 and
    send for 0.5, the tail receives for 0.5, computes its layers and verify rows for 8, drafts for 5 and sends for
    0.5, which leaves 4 ms of network; round 2, which the body never logged, and the prefill are left out. An
    attribution that folds the drafter into the network, or reads a round some stage missed, names the wrong part."""
    logs = {
        "head": [frame(0, 0, 0, 1, 2, 3), frame(0, 1, 1, 1.5, 11.5, 12), frame(0, 2, 50, 51, 52, 53)],
        "body": [frame(1, 0, 4, 5, 6, 7), frame(1, 1, 13, 13.5, 23.5, 24)],
        "tail": [frame("tail", 0, 8, 9, 10, 11, 12), frame("tail", 1, 25, 25.5, 33.5, 38.5, 39)],
    }
    paths = []
    for role, frames in logs.items():
        paths.append(tmp_path / f"{role}.jsonl")
        paths[-1].write_text("".join(json.dumps(f) + "\n" for f in [{"kind": "open"}, *frames]), encoding="utf-8")
    rounds = [
        {"rid": 0, "kind": "prefill", "t_send0": 0, "t_reply": 100_000_000},
        {"rid": 1, "kind": "round", "t_send0": 0, "t_reply": 40_000_000},
        {"rid": 2, "kind": "round", "t_send0": 50_000_000, "t_reply": 90_000_000},
    ]

    found = round_attribution([{"job": "j", "rounds": rounds}], paths, 3)

    assert found is not None
    assert (found.rounds, found.round_ms) == (1, pytest.approx(40.0))
    relays = {f"{role}.{part}": ms for role in ("head", "body-1") for part, ms in RELAY_PARTS}
    tail = {"tail.receive": 0.5, "tail.compute": 8.0, "tail.draft": 5.0, "tail.egress": 0.5, "network": 4.0}
    assert found.parts_ms == pytest.approx(relays | tail)


@pytest.mark.unit
@pytest.mark.assertion("WANPP-3")
def test_the_identity_diagnostic_names_each_panel_prompts_first_divergence_from_the_saved_outputs(tmp_path):
    """Against saved outputs of (1, 2, 3), (4, 5, 6), (7, 8, 9) and (1, 1), the ring's (1, 2, 3) is identical,
    (4, 9, 6) first diverges at 1, (7, 8) stops short and diverges at 2, and the fourth was never served: one of four
    identical. A diagnostic that compared only lengths, or skipped a missing prompt, would hide a divergence."""
    saved = [{"kind": "open"}] + [
        {"kind": "request", "id": f"p{i}", "occurrence": 0, "tokens": tokens}
        for i, tokens in enumerate([[1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 1]])
    ]
    (tmp_path / "saved.jsonl").write_text("".join(json.dumps(line) + "\n" for line in saved), encoding="utf-8")
    record = {"rows": [{"id": f"p{i}"} for i in range(4)]}
    (tmp_path / "identity-k5.json").write_text(json.dumps(record), encoding="utf-8")
    run = tmp_path / "on"
    run.mkdir()
    ours = [("p0", [1, 2, 3]), ("p1", [4, 9, 6]), ("p2", [7, 8])]
    lines = [json.dumps({"id": i, "occurrence": 0, "tokens": tokens}) + "\n" for i, tokens in ours]
    (run / "requests.jsonl").write_text("".join(lines), encoding="utf-8")

    found = saved_identity(run, tmp_path / "saved.jsonl", tmp_path / "identity-k5.json")

    rows = cast("list[dict[str, object]]", found["rows"])
    assert [(row["id"], row["served"], row["first_divergence"]) for row in rows] == [
        ("p0", True, None),
        ("p1", True, 1),
        ("p2", True, 2),
        ("p3", False, None),
    ]
    assert (found["identical"], found["share_identical"]) == (1, 0.25)
