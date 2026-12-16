"""The blind-reading sheet over real outputs (BLIND-1 and BLIND-2): two arms of Qwen3.8-27B's prelim ring, `main`
with MTP drafts and `plain` without, over one workload, read with Qwen3.8's real tokenizer cut to the entries these
outputs use and kept at their real ids.

Each arm holds the same eight requests, whole record lines: six maths turns, four of which the automatic checks flag
(gsm8k-04, gsm8k-07, math500-01 and math500-03 each write `<|im_end|>` before the stop that ring ran on to) and two
cut at the token limit and clean (aime25-01 and aime25-02), and two flagged open-ended turns (alpaca-02 and alpaca-05).
So each arm's maths class has one more output than the draw takes, and its open-ended class fewer.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from tokenizers import Tokenizer

from pluralis.engine.plugins.registry import model_plugin
from pluralis.testing.blind_sheet import sheet, write
from pluralis.testing.output_checks import Checks, Output, Turn, read_outputs

DATA = Path(__file__).parent / "data" / "outputs"
QWEN = "qwen3.8-27b"
WORKLOAD = DATA / "qwen3.8-27b-sheet-workload.jsonl"
FLAGGED = {
    (arm, request)
    for arm in ("main", "plain")
    for request in ("gsm8k-04", "gsm8k-07", "math500-01", "math500-03", "alpaca-02", "alpaca-05")
}


@pytest.fixture(scope="module")
def qwen() -> Checks:
    tokenizer = Tokenizer.from_file(str(DATA / "qwen3.8-27b-tokenizer.json"))
    stops = frozenset(model_plugin(QWEN).spec(QWEN).eos_token_ids)
    end = tokenizer.token_to_id("</think>")
    return Checks(Turn(tokenizer=tokenizer, reasoning_start_id=None, reasoning_end_id=end, stop_ids=stops))


def arms(main: str = "main", plain: str = "plain") -> dict[str, list[Output]]:
    return {main: read_outputs(DATA / "qwen3.8-27b-main.jsonl"), plain: read_outputs(DATA / "qwen3.8-27b-plain.jsonl")}


def section(rows: Sequence[dict[str, Any]], text: str, arm: str, request: str) -> str:
    """The sheet's section for the row the key gives as `arm`'s `request`."""
    number = next(row["row"] for row in rows if (row["arm"], row["id"]) == (arm, request))
    return text.split(f"\n## {number}. ", 1)[1].split("\n## ", 1)[0]


@pytest.mark.unit
@pytest.mark.assertion("BLIND-1")
@pytest.mark.parametrize("seed", [0, 1, 2, 3], ids=["seed-0", "seed-1", "seed-2", "seed-3"])
def test_each_arm_gives_five_per_set_and_class_plus_every_flagged_output_once(qwen, seed):
    """Each arm's maths class gives 5 of its 6 outputs and its open-ended class both of its 2, and the sheet holds
    every flagged output once and no undrawn clean one: a draw of 5 per arm rather than per class, a flagged output the
    draw missed left off, an output listed twice or an undrawn clean one added fails a seed."""
    rows, _ = sheet(qwen, WORKLOAD, arms(), seed)
    on_sheet = [(row.arm, row.id) for row in rows]
    assert Counter((row.arm, row.gates_label) for row in rows if row.drawn) == {
        ("main", "math"): 5,
        ("main", "open-ended"): 2,
        ("plain", "math"): 5,
        ("plain", "open-ended"): 2,
    }
    assert len(on_sheet) == len(set(on_sheet))
    assert set(on_sheet) == {(row.arm, row.id) for row in rows if row.drawn} | FLAGGED


@pytest.mark.unit
@pytest.mark.assertion("BLIND-1")
def test_another_seed_draws_other_outputs(qwen):
    """Seeds 0 and 1 draw different maths turns, so a draw that ignored its seed would read the same outputs
    in every session."""
    drawn = [{(row.arm, row.id) for row in sheet(qwen, WORKLOAD, arms(), seed)[0] if row.drawn} for seed in (0, 1)]
    assert drawn[0] != drawn[1]


@pytest.mark.unit
@pytest.mark.assertion("BLIND-2")
def test_the_sheet_hides_each_outputs_arm_and_its_key_gives_each_row_back(qwen, tmp_path):
    """The written sheet never names an arm and mixes the arms' rows; the written key holds the seed and each arm's
    records by SHA-256, and the rows it gives as each arm's alpaca-02 show that arm's turn on the sheet, main's "simple
    request" and plain's "simple question". A sheet that printed the arm, listed one arm's rows before the other's,
    numbered its rows apart from the key's or showed one arm's text on both arms' rows would fail, as would a key the
    operator couldn't tie to its seed and records."""
    plain = DATA / "qwen3.8-27b-plain.jsonl"
    write(tmp_path / "blind", qwen, QWEN, WORKLOAD, {"kestrel": DATA / "qwen3.8-27b-main.jsonl", "heron": plain}, 0)
    text = (tmp_path / "blind" / "sheet.md").read_text(encoding="utf-8")
    key = json.loads((tmp_path / "blind" / "key.json").read_text(encoding="utf-8"))
    order = [row["arm"] for row in key["rows"]]
    kestrel, heron = (section(key["rows"], text, arm, "alpaca-02") for arm in ("kestrel", "heron"))
    assert "kestrel" not in text
    assert "heron" not in text
    assert order not in (sorted(order), sorted(order, reverse=True))
    assert (key["seed"], key["arms"]["heron"]["requests_sha256"]) == (
        0,
        hashlib.sha256(plain.read_bytes()).hexdigest(),
    )
    assert "simple request" in kestrel
    assert "simple question" not in kestrel
    assert "simple question" in heron
    assert "simple request" not in heron
