"""The time-to-first-token sweep (SESSION-14): the commands its terms make, the terms it refuses, and its table and
report read from the records archives a part's end brings home.
"""

import dataclasses
import io
import json
import tarfile
from pathlib import Path

import pytest

from pluralis.cli import ttft_sweep
from pluralis.cli.ttft_sweep import CONFIG, commands, plan_parts, read_sweep, report, requests_of, sign_test

ROOT = Path(__file__).resolve().parents[2]
ABLATION = ROOT / "tools" / "ttft-sweep-ablation.toml"
SECOND = ROOT / "tools" / "ttft-sweep-ablation-tool.toml"


def options(line: list[str]) -> dict[str, str | None]:
    """A part's options, each with the value after it, or None for a switch."""
    out: dict[str, str | None] = {}
    for at, word in enumerate(line):
        if word.startswith("--"):
            following = line[at + 1] if at + 1 < len(line) else None
            out[word] = None if following is None or following.startswith("--") else following
    return out


@pytest.mark.unit
@pytest.mark.assertion("SESSION-14")
def test_the_repositorys_terms_run_raw_and_the_table_ans_at_each_width_under_one_shape(tmp_path):
    """The repository's terms set the ring up, shape it to 100 Mbit/s and 7.5 ms each way, measure it, run a raw part
    and the table ANS's at chunks 32, 64 and 128 through the endpoint with decode keep-warm at one new token, measure
    it again and unshape it. A sweep that coded a raw part, dropped a part's width or coder, or shaped after the parts
    would measure something other than its table says."""
    sweep = read_sweep(ROOT / CONFIG)
    lines = commands(sweep, tmp_path / "place", tmp_path / "run", tmp_path / "w.jsonl")
    assert [line[0] for _, line in lines] == ["setup", "shape", "links", *["part"] * 6, "links", "unshape"]
    shape = options(lines[1][1])
    assert shape["--mbit-s"] == "100"
    assert shape["--delay-ms"] == "7.5"
    parts = [(part, options(line)) for part, line in lines if part is not None]
    names = [f"ttft-{arm}-c{chunk}" for chunk in (32, 64, 128) for arm in ("raw", "table_ans")]
    assert [part.name for part, _ in parts] == names
    for part, given in parts:
        assert given["--prefill-chunk"] == str(part.chunk)
        assert given["--max-new-tokens"] == "1"
        assert "--endpoint" in given
        assert "--decode-keep-warm" in given
        assert given.get("--activation-coder") == (None if part.arm == "raw" else "table_ans")
        assert ("--code-frames" in given) == (part.arm != "raw")


@pytest.mark.unit
@pytest.mark.assertion("SESSION-14")
def test_the_ablation_serves_each_width_raw_and_with_each_coder(tmp_path):
    """The ablation's first phase runs, at each width, raw, the table ANS and nvCOMP's ANS on the agent set and keeps
    the shape; its second phase, on the ring the first left, runs the same three at 32 positions and then unshapes. A
    coded part names its coder, so the arms differ only in how the rows travel; an arm named twice runs twice,
    numbered, so raw parts can bracket the coded ones."""
    first = commands(read_sweep(ABLATION), tmp_path, tmp_path, tmp_path / "a.jsonl")
    assert first[0][1][0] == "setup"
    assert first[-1][1][0] == "links"
    arms = ("raw", "table_ans", "nvcomp")
    assert [part.name for part, _ in first if part] == [f"agent-{arm}-c{c}" for c in (32, 64, 128) for arm in arms]
    second = commands(read_sweep(SECOND), tmp_path, tmp_path, tmp_path / "t.jsonl")
    assert second[0][1][0] == "shape"
    assert second[-1][1][0] == "unshape"
    assert [part.name for part, _ in second if part] == [f"tool-{arm}-c32" for arm in arms]
    for part, line in first + second:
        if part is not None and part.arm != "raw":
            assert options(line)["--activation-coder"] == part.arm
    bracketed = dataclasses.replace(read_sweep(SECOND), arms=("raw", "table_ans", "raw"))
    assert [part.name for part in plan_parts(bracketed)] == ["tool-raw-1-c32", "tool-table_ans-c32", "tool-raw-2-c32"]


@pytest.mark.unit
@pytest.mark.assertion("SESSION-14")
@pytest.mark.parametrize(
    "change",
    [
        "mbit_s = 0.0",
        "delay_ms = 900.0",
        "prefill_chunks = []",
        "prefill_chunks = [0]",
        'arms = ["fast"]',
        'label = "a b"',
        "max_new_tokens = 0",
    ],
    ids=["no-rate", "delay-past-the-shape", "no-chunk", "chunk-zero", "unknown-arm", "label-with-space", "no-tokens"],
)
def test_terms_the_sweep_cant_run_are_refused_before_any_command(tmp_path, change):
    """A rate or delay the shape refuses, no chunk or a chunk of 0, an arm the sweep doesn't know, a label a part's
    name can't hold, or a token limit of 0 is refused when the terms are read, before a box is touched."""
    terms = (ROOT / CONFIG).read_text(encoding="utf-8")
    key = change.split(" = ")[0]
    lines = [line for line in terms.splitlines() if not line.startswith(f"{key} =")]
    section = "[link]" if key in ("mbit_s", "delay_ms") else "[parts]"
    lines.insert(lines.index(section) + 1, change)
    path = tmp_path / "terms.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"terms\.toml"):
        read_sweep(path)


def write_part(run_dir: Path, name: str, times: dict[str, float | None]) -> None:
    """A part's records archive as its end brings it home: a warm-up, then one record a prompt id, its class its
    id's prefix."""
    lines = [{"id": "warmup-x-1k-0", "gates_label": "warmup-x-1k", "ttft_s": 99.0}]
    lines += [{"id": key, "gates_label": key.rsplit("-", 1)[0], "ttft_s": value} for key, value in times.items()]
    body = "\n".join(json.dumps(line) for line in lines).encode("utf-8")
    archive = run_dir / "parts" / name / ttft_sweep.RECORDS
    archive.parent.mkdir(parents=True)
    with tarfile.open(archive, "w:gz") as records:
        member = tarfile.TarInfo(f"{name}/{ttft_sweep.REQUESTS}")
        member.size = len(body)
        records.addfile(member, io.BytesIO(body))


@pytest.mark.unit
@pytest.mark.assertion("SESSION-14")
def test_the_report_pairs_each_coded_arm_with_raw_and_reads_the_rule_from_its_bounds(tmp_path):
    """Raw parts either side of the coded ones, ten prompts a class: raw at 10 s in both, the table ANS at 2 s,
    nvCOMP at 4 s with one request that gave no first token. The report leaves the warm-up out, counts the failure at
    its arm's slowest, 4.09 s, reads both coded arms as faster, every prompt faster and through Holm, and the raw
    parts' noise floor as zero; a part whose records never came home is said."""
    sweep = dataclasses.replace(read_sweep(ABLATION), arms=("raw", "table_ans", "nvcomp", "raw"))
    keys = [f"x-1k-{index}" for index in range(10)]
    for part in plan_parts(sweep):
        if part.chunk != 32:
            continue
        value = {"raw": 10.0, "table_ans": 2.0, "nvcomp": 4.0}[part.arm]
        times: dict[str, float | None] = {key: value + index * 0.01 for index, key in enumerate(keys)}
        if part.arm == "nvcomp":
            times[keys[0]] = None
        write_part(tmp_path, part.name, times)
    records = requests_of(tmp_path, "agent-nvcomp-c32")
    assert records is not None
    assert len(records) == 11
    text = report(sweep, tmp_path)
    assert "| agent-nvcomp-c32 | x-1k | 10 | 1 |" in text
    assert "| agent-table_ans-c64 | not home |" in text
    rows = {arm: row for row in text.splitlines() for arm in ("table_ans", "nvcomp") if row.startswith(f"| {arm} |")}
    for arm in ("table_ans", "nvcomp"):
        assert "| faster |" in rows[arm]
        assert "| 10/10 |" in rows[arm]
        assert rows[arm].endswith("| yes |")
    assert "| 4.055 |" in rows["nvcomp"]
    assert "- x-1k: -49.6%" in text
    assert "10/10 faster" in text
    assert "- x-1k: +0.0%" in text


@pytest.mark.unit
@pytest.mark.assertion("SESSION-14")
def test_the_sign_test_and_holms_rule_take_9_of_10_at_four_lengths():
    """Nine of ten prompts faster gives p = 11/1024, which Holm's rule rejects at the first of four steps; eight of
    ten, p = 56/1024, rejects nowhere."""
    assert sign_test(9, 10) == pytest.approx(11 / 1024)
    assert ttft_sweep.holm([sign_test(9, 10), 0.5, 0.5, 0.5]) == [True, False, False, False]
    assert ttft_sweep.holm([sign_test(8, 10)] * 4) == [False] * 4
