"""A benchmark session's report: a class's median read against its floor (BENCH-16), a stall as a gap over three
unloaded rounds (BENCH-17), and the report over a session's parts (BENCH-18).

The parts are real rings' records (`data/bench_report/`, gzipped), cut by a build script apart from the code under
test: V4 Flash 0731 on the 3 Nov three-box WAN ring at K = 5 (`flash-wan`), on one 4-card box at K = 5
(`flash-one-box`) and that box's 12-request run as the TTFT part (`ttft`), and Qwen3.8-27B on the 3 Nov WAN ring at
K = 3 (`qwen`). Every part is a working check, since no gate record came home with any. Each test sets them in a
session's run folder, beside its record and plan, as `ring-run` writes one (`session_in`). Each expected value was
derived from those files with plain JSON and arithmetic, apart from this code, and is written here as a literal.
"""

import gzip
import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import msgspec
import pytest

from pluralis.cli import bench_report
from pluralis.cli.bench_report import PartError
from pluralis.cli.metrics import FloorVerdict, floor_verdict, median_lower_bound, median_upper_bound, stalls

DATA = Path(__file__).parent / "data" / "bench_report"
FLASH = "deepseek-ai/DeepSeek-V4-Flash-0731"
# why: the WAN part's requests an earlier ring served in the resume cases, among them the stalled arena-hard-v2-01
EARLIER = frozenset({"math500-03", "mt-bench-07", "arena-hard-v2-01"})


def unpacked(run: Path, *names: str) -> dict[str, Path]:
    """Each named part's bench run folder where its records archive unpacks in the session's run folder `run`,
    RUN/parts/NAME/main, its gzipped records unpacked."""
    folders = {}
    for name in names:
        folder = shutil.copytree(DATA / name, run / "parts" / name / "main")
        for packed in folder.rglob("*.gz"):
            packed.with_suffix("").write_bytes(gzip.decompress(packed.read_bytes()))
            packed.unlink()
        folders[name] = folder
    return folders


def with_result(folder: Path, **fields: object) -> None:
    """Set `fields` in the part's result, as a ring its gate measured, or one that served fewer requests, writes it."""
    result = folder / "result.json"
    result.write_text(json.dumps(json.loads(result.read_text()) | fields))


def held_out(folder: Path, ids: frozenset[str]) -> list[str]:
    """The lines of `ids` taken out of the part's requests, its result counting the rest, as a resume leaves them."""
    requests = folder / "requests.jsonl"
    lines = requests.read_text().splitlines(keepends=True)
    kept = [line for line in lines if json.loads(line)["id"] not in ids]
    requests.write_text("".join(kept))
    with_result(folder, requests=len(kept))
    return [line for line in lines if json.loads(line)["id"] in ids]


def session_in(
    run: Path, parts: Mapping[str, list[str] | None], *, recorded: int | None = None, model: str = FLASH
) -> None:
    """The session's record and plan in its run folder `run`, as `ring-run setup` and `ring-run part` write them: each
    of `parts` ended, one given held lines resumed from an earlier session's part, its lines where `ring-run part
    --resume` writes them and its record counting `recorded` of them (their count unless given), and the plan serving
    `model`."""
    states: dict[str, dict[str, object]] = {}
    for name, held in parts.items():
        states[name] = {"state": "ended", "status": 0}
        if held is not None:
            path = run / "parts" / name / "resumed" / "requests.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(held))
            earlier = str(run.parent / "earlier" / "parts" / name)
            states[name] |= {"resumed_from": earlier, "held_records": len(held) if recorded is None else recorded}
    run.mkdir(parents=True, exist_ok=True)
    (run / "session.json").write_text(json.dumps({"draft_length": 5, "commit": "0" * 40, "parts": states}))
    (run / "plan.json").write_text(json.dumps({"model_id": model}))


def reported(tmp_path: Path, run: Path, argv: list[str]) -> dict[str, Any]:
    assert bench_report.main([f"--session={run}", *argv, "--out", str(tmp_path / "report")]) == bench_report.EXIT_PASS
    return json.loads((tmp_path / "report" / "report.json").read_text(encoding="utf-8"))


@pytest.mark.unit
@pytest.mark.assertion("BENCH-16")
@pytest.mark.parametrize(
    ("rates", "floor", "bounds", "verdict"),
    [
        ([float(r) for r in range(1, 51)], 19.0, (19.0, 32.0), FloorVerdict.PASSED),
        ([float(r) for r in range(1, 51)], 19.5, (19.0, 32.0), FloorVerdict.INCONCLUSIVE),
        ([float(r) for r in range(1, 51)], 32.0, (19.0, 32.0), FloorVerdict.INCONCLUSIVE),
        ([float(r) for r in range(1, 51)], 32.5, (19.0, 32.0), FloorVerdict.FAILED),
        ([1.0, 2.0, 3.0, 4.0], 0.5, (None, None), FloorVerdict.INCONCLUSIVE),
    ],
    ids=["lower bound at the floor", "floor inside", "upper bound at the floor", "upper bound under", "four rates"],
)
def test_a_class_median_passes_fails_or_is_inconclusive_against_its_floor(rates, floor, bounds, verdict):
    """At n = 50, the lower bound's k = 19, so the bounds are the 19th and the 32nd smallest rate: the class passes
    when the 19th is at or above the floor (32 rates clear it), fails when the 32nd is below it (32 rates miss it), and
    is inconclusive between; four rates admit no bound, so even a floor every rate clears is inconclusive. A bound off
    by one rank, a strict comparison at either end, or missing evidence read as pass would each give another
    verdict."""
    lower, upper = median_lower_bound(rates), median_upper_bound(rates)

    assert ((lower, upper), floor_verdict(lower, upper, floor)) == (bounds, verdict)


@pytest.mark.unit
@pytest.mark.assertion("BENCH-17")
@pytest.mark.parametrize(
    ("gaps_s", "round_s", "expected"),
    [
        ([0.25, 0.75, 0.8, 1.5], 0.25, (4, 2, 2.3 / 3.3, 1.479)),
        ([0.25, 0.75, 0.8, 1.5], None, (4, None, None, 1.479)),
        ([], 0.25, (0, 0, None, None)),
    ],
    ids=["two gaps over 3 R0", "no decode round", "no gap"],
)
def test_a_gap_over_three_unloaded_rounds_is_a_stall(gaps_s, round_s, expected):
    """At R0 = 0.25 s a stall is a gap over 0.75 s: of 0.25, 0.75, 0.8 and 1.5 s two stall, 2.3 of the 3.3 decode
    seconds, and the p99 gap is 0.8 + 0.7 x 0.97 = 1.479 s; without R0 nothing is called a stall, and with no gap
    there is no share or tail. A gap at exactly 3 R0 counted, another multiple of R0, or a share over another total
    would each change the figures."""
    found = stalls(gaps_s, round_s)

    assert (found.gaps, found.stalls, found.stall_share, found.p99_gap_s) == pytest.approx(expected, abs=1e-9)


@pytest.mark.model
@pytest.mark.assertion("BENCH-18")
def test_a_sessions_report_reads_each_gate_class_against_its_floor_beside_its_stalls_and_the_ttft_parts_buckets(
    tmp_path, capsys
):
    """V4 Flash's floor is 15 tok/s. On the WAN ring, its result rewritten as a gate's validation, prose's five rates
    bound its median from 10.056 (the stalled arena-hard-v2-01) to 21.602, so it is inconclusive though its median is
    19.60; reasoning's run from 21.215 to 28.254 and pass; novel code's one rate admits no bound and is inconclusive;
    canonical code is the gate's diagnostic and takes no verdict. R0 is 0.198 s, and the ring's 3 s stalls fall in
    prose (7 of 560 gaps) and canonical code (8 of 150), none in reasoning; reasoning's E[C] is 4.397 over its 151
    full rounds. The TTFT comes from the TTFT part's 12 requests alone, p50 3.296 s and p95 16.829 s, not with the
    one-box rate part's 3 first tokens, each its first delivery, since the part ran without the endpoint and records
    no first content event. A report that read the median against the floor, judged a diagnostic class, pooled the
    parts' first tokens or took R0 from another part would each give another figure."""
    run = tmp_path / "run"
    folders = unpacked(run, "flash-wan", "flash-one-box", "ttft")
    session_in(run, dict.fromkeys(folders))
    with_result(folders["flash-wan"], label="validation", label_reasons=[])
    argv = [f"--part=flash-wan={folders['flash-wan']}", f"--part=flash-one-box={folders['flash-one-box']}"]

    found = reported(tmp_path, run, [*argv, f"--ttft=ttft={folders['ttft']}"])

    wan = found["parts"]["flash-wan"]
    classes = {label: (row["verdict"], row["floor_tok_s"]) for label, row in wan["classes"].items()}
    prose, reasoning = wan["classes"]["prose"], wan["classes"]["reasoning"]
    assert found["floor_tok_s"] == 15.0
    assert classes == {
        "prose": ("inconclusive", 15.0),
        "reasoning": ("pass", 15.0),
        "novel code": ("inconclusive", 15.0),
        "canonical code": (None, None),
    }
    assert (prose["summary"]["lower_bound_95_tok_s"], prose["upper_bound_95_tok_s"]) == pytest.approx(
        (10.056, 21.602), abs=1e-3
    )
    assert (reasoning["summary"]["lower_bound_95_tok_s"], reasoning["upper_bound_95_tok_s"]) == pytest.approx(
        (21.215, 28.254), abs=1e-3
    )
    assert wan["round_s"] == pytest.approx(0.198385)
    stalled = {label: (row["stalls"]["stalls"], row["stalls"]["gaps"]) for label, row in wan["classes"].items()}
    assert stalled == {"prose": (7, 560), "reasoning": (0, 156), "novel code": (0, 39), "canonical code": (8, 150)}
    assert reasoning["summary"]["acceptance"]["expected_committed"] == pytest.approx(4.39735, abs=1e-5)
    assert found["parts"]["ttft"]["round_s"] == pytest.approx(0.070785)
    assert found["first_tokens"]["1024"] == pytest.approx(
        {"requests": 12, "p50_s": 3.29612, "p95_s": 16.82915, "p99_s": 17.737}, abs=1e-3
    )
    assert found["ttft_clock"] == "first_token_s"
    assert capsys.readouterr().out.startswith("deepseek-ai/DeepSeek-V4-Flash-0731: each gate class's median against")


@pytest.mark.model
@pytest.mark.assertion("BENCH-18")
def test_a_model_without_a_floor_reports_its_rates_with_no_verdict_and_says_why(tmp_path, capsys):
    """Qwen3.8-27B has no rate floor, so its reasoning class, whose five rates bound its median from 8.727 to 9.627,
    takes no verdict, and the report's first line says why. A report that judged it against another model's floor, or
    against none as a pass, would name a verdict no floor sets."""
    run = tmp_path / "run"
    folders = unpacked(run, "qwen")
    session_in(run, {"qwen": None}, model="qwen3.8-27b")

    found = reported(tmp_path, run, [f"--part=qwen={folders['qwen']}"])

    reasoning = found["parts"]["qwen"]["classes"]["reasoning"]
    assert (found["floor_tok_s"], reasoning["verdict"], reasoning["floor_tok_s"]) == (None, None, None)
    assert reasoning["upper_bound_95_tok_s"] == pytest.approx(9.6273, abs=1e-4)
    assert capsys.readouterr().out.splitlines()[0] == (
        "not judged: qwen3.8-27b has no rate floor; its classes are reported with no verdict until one is set"
    )


@pytest.mark.model
@pytest.mark.assertion("BENCH-18")
@pytest.mark.parametrize(
    ("kind", "why"),
    [
        ("a working check", "not judged: working check"),
        ("frame digests on", "not judged: frame records on"),
        ("frame payloads on", "not judged: frame records on"),
    ],
    ids=["a working check", "frame digests on", "frame payloads on"],
)
def test_a_run_whose_rates_are_no_measurement_takes_no_verdict(tmp_path, kind, why):
    """The WAN part's gate record never came home, so it is a working check, and its reasoning class, whose bounds
    21.215 to 28.254 clear Flash's 15 tok/s, takes no verdict and no floor, the report naming why. So does the same
    part as a gate's validation whose stages recorded frame digests or frame payloads, a diagnostic bench marks as no
    measurement. A report that judged either would call rates no measurement timed a pass, a run `reproduce` exits 1
    on."""
    run = tmp_path / "run"
    wan = unpacked(run, "flash-wan")["flash-wan"]
    session_in(run, {"flash-wan": None})
    if kind != "a working check":
        settings = json.loads((wan / "result.json").read_text())["settings"]
        recorded = "frame_digests" if kind == "frame digests on" else "frame_payloads"
        with_result(wan, label="validation", label_reasons=[], settings=settings | {recorded: True})

    found = reported(tmp_path, run, [f"--part=flash-wan={wan}"])

    reasoning = found["parts"]["flash-wan"]["classes"]["reasoning"]
    assert (reasoning["verdict"], reasoning["floor_tok_s"], reasoning["unjudged"]) == (None, None, why)


@pytest.mark.model
@pytest.mark.assertion("BENCH-18")
def test_a_resumed_parts_held_requests_join_its_classes_and_make_it_a_working_check(tmp_path):
    """A resume holds the records an earlier ring served, here math500-03, mt-bench-07 and the stalled
    arena-hard-v2-01, and the fresh ring serves the other 9. Given the session alone, whose record names the resume,
    the report joins the held records itself: each class counts the whole part's requests and prose keeps its bounds
    10.056 to 21.602; its stalls are the fresh ring's alone, prose's 0 of 302 gaps and reasoning's 0 of 137, the held
    requests counted apart, since no round record of the earlier ring comes home; and the part is a working check,
    since no gate record of that ring does. A report that read the fresh ring's folder alone unless told of its held
    records would judge prose on 3 requests of a validation, one that looked the held sessions up in the fresh ring's
    round records would count gaps another ring's sessions of those names made, and one that kept the fresh ring's
    label would pass a ring no gate measured."""
    run = tmp_path / "run"
    wan = unpacked(run, "flash-wan")["flash-wan"]
    session_in(run, {"flash-wan": held_out(wan, EARLIER)})
    with_result(wan, label="validation", label_reasons=[])

    found = reported(tmp_path, run, [f"--part=flash-wan={wan}"])

    part = found["parts"]["flash-wan"]
    counted = {
        label: (row["summary"]["requests"], row["held_requests"], row["stalls"]["stalls"], row["stalls"]["gaps"])
        for label, row in part["classes"].items()
    }
    prose = part["classes"]["prose"]
    assert counted == {
        "canonical code": (1, 0, 8, 150),
        "novel code": (1, 0, 0, 39),
        "reasoning": (5, 1, 0, 137),
        "prose": (5, 2, 0, 302),
    }
    assert (prose["summary"]["lower_bound_95_tok_s"], prose["upper_bound_95_tok_s"]) == pytest.approx(
        (10.056, 21.602), abs=1e-3
    )
    assert (part["label"], part["label_reasons"], prose["verdict"]) == (
        "working check",
        ["3 requests served by an earlier ring, whose gate record the report doesn't read"],
        None,
    )


@pytest.mark.model
@pytest.mark.assertion("BENCH-18")
@pytest.mark.parametrize(
    ("timed", "clock", "figures"),
    [
        ("every request", "ttft_s", (3.79612, 17.32915, 18.237)),
        ("a request without", "first_token_s", (3.29612, 16.82915, 17.737)),
        ("a warm-up without", "ttft_s", (3.79612, 17.32915, 18.237)),
        ("four requests held", "first_token_s", (3.29612, 16.82915, 17.737)),
    ],
    ids=["every request", "a request without", "a warm-up without", "four requests held"],
)
def test_the_ttft_part_is_timed_by_its_first_content_events_when_every_measured_request_records_one(
    tmp_path, timed, clock, figures
):
    """Through the endpoint each request records its first content event (`ttft_s`), the benchmark's TTFT, which on
    MiMo comes a decode round after its first token. With each of the TTFT part's 12 requests' content 0.5 s after its
    first token, the bucket's p50, p95 and p99 are 3.796, 17.329 and 18.237 s, the first tokens' 3.296, 16.829 and
    17.737 plus 0.5. With one request recording no content event, all 12 are timed to their first deliveries, and a
    warm-up recording none, which no bucket holds, changes neither the clock nor a figure. A resumed TTFT part's 4 held
    requests join its 8 in the bucket. The session names the part ttft-set, and `--ttft` gives that name. A report that
    timed the first token would understate MiMo's TTFT by that round, one that took the content clock once any request
    recorded one would drop the request without, one that let a warm-up pick the clock would move every figure, one
    that left the held requests out would time 8, and one that looked the TTFT part up by a fixed name would find no
    part."""
    run = tmp_path / "run"
    part = (unpacked(run, "ttft")["ttft"].parent).rename(run / "parts" / "ttft-set") / "main"
    requests = part / "requests.jsonl"
    records = [json.loads(line) for line in requests.read_text().splitlines()]
    content, held = [r | {"ttft_s": r["first_token_s"] + 0.5} for r in records], None
    if timed == "a request without":
        content[-1] = records[-1]
    elif timed == "a warm-up without":
        content.append(records[0] | {"id": "warmup-00", "gates_label": "warmup-prose", "first_token_s": 99.0})
        with_result(part, requests=len(content))
    elif timed == "four requests held":
        content, held = records[4:], [json.dumps(r) + "\n" for r in records[:4]]
        with_result(part, requests=len(content))
    requests.write_text("".join(json.dumps(r) + "\n" for r in content))
    session_in(run, {"ttft-set": held})

    found = reported(tmp_path, run, [f"--ttft=ttft-set={part}"])

    assert found["first_tokens"]["1024"] == pytest.approx(
        {"requests": 12, "p50_s": figures[0], "p95_s": figures[1], "p99_s": figures[2]}, abs=1e-3
    )
    assert found["ttft_clock"] == clock


@pytest.mark.model
@pytest.mark.assertion("BENCH-18")
@pytest.mark.parametrize(
    ("broken", "message"),
    [
        (
            "a part of another model",
            (
                r"refused: part qwen served qwen3\.8-27b, and its session in .* serves "
                r"deepseek-ai/DeepSeek-V4-Flash-0731; report the session's own parts"
            ),
        ),
        ("a part the session didn't run", r"refused: the session in .* holds no part flash-wan; report the session's"),
        (
            "a resumed part's folder in another session",
            r"refused: part flash-wan's folder .*resumed-run/parts/flash-wan/main isn't in its session's .*/run/parts",
        ),
        ("no round records", r"refused: part flash-wan has no ring/tail/round-records\.jsonl in "),
        ("a request cut", r"refused: part flash-wan's requests\.jsonl holds 11 requests where its result counts 12"),
        (
            "a request held twice",
            r"refused: part flash-wan holds 'humaneval-01'#0 more than once in its requests\.jsonl and ",
        ),
        (
            "a request its ring recorded twice",
            r"refused: part flash-wan holds 'humaneval-01'#0 more than once in its requests\.jsonl; run the part",
        ),
        (
            "held records cut short",
            r"refused: part flash-wan's resumed/requests\.jsonl in .* holds 2 records where its session records 3",
        ),
        ("held records missing", r"refused: part flash-wan has no resumed/requests\.jsonl in .*/run/parts/flash-wan"),
        ("a record linked out", r"refused: part flash-wan's ring/tail/round-records\.jsonl in .* resolves outside it"),
    ],
    ids=[
        "a part of another model",
        "a part the session didn't run",
        "a resumed part's folder in another session",
        "no round records",
        "a request cut",
        "a request held twice",
        "a request its ring recorded twice",
        "held records cut short",
        "held records missing",
        "a record linked out",
    ],
)
def test_parts_that_cannot_be_reported_whole_are_refused_before_anything_is_written(tmp_path, broken, message):
    """A part serving another model than its session's plan, a part its session holds no record of, a resumed part's
    folder given with a session that ran the part whole, a part whose tail's round records never came home, a request
    file one line short of its result's count, held records naming a request the part's own ring served, a request
    file of a part run whole naming one request twice, held records fewer than the session recorded its resume holding
    or missing from the session's folder, and a round-record file that links out of the part's folder are each refused
    naming the part, and no report is written. A report over them would judge one model by another's floor, judge a
    part no session ran, judge a class of a validation on the workload a resume cut, call a part with no gap
    stall-free, judge a class on the requests that survived, count a request twice or drop one copy unsaid, or take
    another part's stalls and R0 as this one's."""
    run = tmp_path / "run"
    folders = unpacked(run, "flash-wan", "qwen")
    wan = folders["flash-wan"]
    argv = [f"--part=flash-wan={wan}"]
    session_in(run, {"flash-wan": None})
    if broken == "a part of another model":
        argv.append(f"--part=qwen={folders['qwen']}")
        session_in(run, {"flash-wan": None, "qwen": None})
    elif broken == "a part the session didn't run":
        session_in(run, {})
    elif broken == "a resumed part's folder in another session":
        resumed = unpacked(tmp_path / "resumed-run", "flash-wan")["flash-wan"]
        session_in(tmp_path / "resumed-run", {"flash-wan": held_out(resumed, EARLIER)})
        argv = [f"--part=flash-wan={resumed}"]
    elif broken == "no round records":
        (wan / "ring" / "tail" / "round-records.jsonl").unlink()
    elif broken == "a request held twice":
        session_in(run, {"flash-wan": (wan / "requests.jsonl").read_text().splitlines(keepends=True)[:1]})
    elif broken == "a request its ring recorded twice":
        lines = (wan / "requests.jsonl").read_text().splitlines(keepends=True)
        (wan / "requests.jsonl").write_text("".join([*lines, lines[0]]))
        with_result(wan, requests=len(lines) + 1)
    elif broken == "held records cut short":
        session_in(run, {"flash-wan": held_out(wan, EARLIER)[:2]}, recorded=3)
    elif broken == "held records missing":
        session_in(run, {"flash-wan": held_out(wan, EARLIER)})
        (run / "parts" / "flash-wan" / "resumed" / "requests.jsonl").unlink()
    elif broken == "a record linked out":
        tail, elsewhere = wan / "ring" / "tail" / "round-records.jsonl", tmp_path / "elsewhere.jsonl"
        tail.rename(elsewhere)
        tail.symlink_to(elsewhere)
    else:
        requests = wan / "requests.jsonl"
        requests.write_text("".join(requests.read_text().splitlines(keepends=True)[:-1]))

    with pytest.raises(PartError, match=message):
        bench_report.main([f"--session={run}", *argv, "--out", str(tmp_path / "report")])

    assert not (tmp_path / "report").exists()


@pytest.mark.model
@pytest.mark.assertion("BENCH-18")
@pytest.mark.parametrize(
    "stages",
    [["../../elsewhere"], ["{elsewhere}"], []],
    ids=["a path out of the part's folder", "an absolute path", "no stage"],
)
def test_a_result_whose_tail_is_no_node_id_is_refused_before_anything_is_written(tmp_path, stages):
    """A result whose last stage is no node id, a path up out of the part's folder or an absolute one, or that names
    no stage, is refused naming the field, and no report is written. A report that joined it into a path would read
    another folder's round records, here a copy of the part's own, and take its stalls and R0 from them, or crash."""
    run = tmp_path / "run"
    wan = unpacked(run, "flash-wan")["flash-wan"]
    session_in(run, {"flash-wan": None})
    elsewhere = wan.parent / "elsewhere"
    shutil.copytree(wan / "ring" / "tail", elsewhere)
    manifest = json.loads((wan / "result.json").read_text())["manifest"]
    with_result(wan, manifest=manifest | {"stages": [stage.format(elsewhere=elsewhere) for stage in stages]})

    with pytest.raises(msgspec.ValidationError, match=r"at `\$\.manifest\.stages"):
        bench_report.main([f"--session={run}", f"--part=flash-wan={wan}", "--out", str(tmp_path / "report")])

    assert not (tmp_path / "report").exists()


@pytest.mark.unit
@pytest.mark.assertion("BENCH-18")
@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--session=r"], "give --part or --ttft, at least one"),
        (["--part=a=x"], "the following arguments are required: --session"),
        (["--session=r", "--part=a=x", "--part=a=y"], "each part takes one name; got a, a"),
        (["--session=r", "--part=a=x", "--ttft=a=y"], "each part takes one name; got a, a"),
    ],
    ids=["no part", "no session", "two parts of one name", "a TTFT part named as a rate part"],
)
def test_a_report_without_a_session_or_a_part_or_naming_one_twice_is_refused_at_parse(tmp_path, capsys, argv, message):
    """A report of no part, one given no session, one whose two parts share a name, and one whose TTFT part takes a
    rate part's name each exit 2 naming why. A report that went on would write an empty table, read no part's resume
    and judge a resumed part on the workload its resume cut, keep one of two parts and drop the other's classes, or
    take a rate part's first tokens as the TTFT."""
    with pytest.raises(SystemExit, match="2"):
        bench_report.main([*argv, "--out", str(tmp_path / "report")])

    assert message in capsys.readouterr().err
