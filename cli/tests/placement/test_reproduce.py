"""`reproduce` from a preregistration through its parts to its record and the teardown, on placement's fake boxes and
stand-in vast CLI (`conftest.py`), as `test_up_serving.py` drives `up` (REPRODUCE-1 to REPRODUCE-3). Each step that
rents or measures over a network is scripted to pass; the box setup and the GPU stages' fetch are short scripts, so no
box installs or fetches anything. The tail's `bench run` is a stand-in that replays a real ring's part, Qwen3.8-27B's
five requests on the 3 Nov WAN ring at K = 3 (`data/bench_report/qwen`), into the part's records, the requests its
workload names, each admitted at the temperature, top-p and drafting rule its command line names, as the coordinator
admits them; its output checks are a stand-in too. Each part's gate, its send, its poll, its records' copy home, the
minute watch, the record, the resume, `place extend`, the teardown and the release are `reproduce`'s, the session's and
placement's own code. Since the stand-in ring's serving traffic prices at about 0 USD, one-byte frames on boxes of one
price, the minute watch's spend is also priced over part folders laid out by hand, on the tiny V4's own frames and a
price for each box, at an instant the test names, as UP-3 prices `up`'s."""

import argparse
import contextlib
import functools
import gzip
import hashlib
import http.server
import io
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any, override

import msgspec
import pytest

from pluralis.cli import bench_report, costs, down, guard, pins, published, reproduce, reproduce_plan, ring_session
from pluralis.cli.accounts import Setup, VastAccount
from pluralis.cli.bench_results import RESULT_FILE
from pluralis.cli.console import Lines
from pluralis.cli.dispatch import main
from pluralis.cli.gpu_stage import FETCH_RECORDS
from pluralis.cli.names import command
from pluralis.cli.part_pull import SO_FAR, Pulling, Tally
from pluralis.cli.part_watch import Watch
from pluralis.cli.placement import command as placement_command
from pluralis.cli.placement import extend, records, seed_records
from pluralis.cli.placement.records import Burst, Sighting
from pluralis.cli.placement.seed_records import Seed
from pluralis.cli.prereg import read_prereg
from pluralis.cli.provision import commit_of
from pluralis.cli.record import Record, write_record
from pluralis.cli.ring_part import LEFT_FILE, MAIN, RECORDS
from pluralis.cli.ring_run import Placed, placed_ring
from pluralis.cli.ring_setup import ARCHIVE, OUT
from pluralis.cli.run_steps import Reach, plan_of
from pluralis.cli.runs import LOST_FILE, PLACE, PULLS
from pluralis.cli.stage_records import SAMPLES_FILE
from pluralis.cli.waiting import Waiting
from pluralis.cli.waits import DATASET_NAMES
from pluralis.engine.coordinator.records import ROUND_RECORDS_FILE
from pluralis.engine.fetch_http import PUBLIC_STORE
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE, open_sink
from pluralis.testing.clock import FakeClock

RING = ["b1", "b2", "b3"]
# why: the decode keep-warm the stand-in bench reports for the ring's three stages, off and on
OFF, ON = (False,) * 3, (True,) * 3
QWEN = "qwen3.8-27b"
DATA = Path(__file__).parent.parent / "data" / "bench_report" / "qwen"
# why: the recorded part's five requests, which a workload names by their ids
RECORDED = ("gsm8k-04", "gsm8k-07", "math500-00", "math500-01", "math500-03")
SETUP = Setup(
    owner="erfan",
    vast=VastAccount(account="erfan@example.com", credit_usd=10.0, cli="vastai"),
)
BURST = Burst(inputs={}, problems=[], frame_bytes=1, period_s=0.1, frames=0, edges=[], copies={})
# why: a stage's fetch of one file, beside its name and bytes: in place 2.5 s after the fetch began, one range from
# the store
FETCH = {"fetch_ms": 2500, "store_range_count": 1, "hub_range_count": 0, "store_failure": ""}
# why: the other owner's box the stand-in vast lists beside the run's (`conftest.OTHER`)
OTHERS = [5555]
# why: an operator's seed option after --, which skips the plan (AREA-3 holds a run that plans), so each run rents
# the fake placement as scripted
OPERATOR = ("--max-download-usd-per-gb", "0.02")
# why: the workspace's interpreter on the tail. As `bench run` it keeps its words beside its records, writes the ring's
# manifest before it serves, as `cross_box_ring` does, and writes the recorded part's requests its --workload names,
# its result and its tail round records into --out, each request under its workload line's class and at the
# --temperature, --top-p and --drafting-rule its words name, as the coordinator admits them, else the workload's and
# the ring's, and its result naming the decode
# keep-warm its words set as each of the three stages'. A file in the box's home marks a fault: `lose`, NAME COUNT,
# ends the part NAME with exit 1 after COUNT requests, as a stage lost mid-part does, and NAME COUNT unfinished before
# it writes its result, as a ring lost before its run ends does, since `bench run` writes it at its end; `hold`, NAME
# and an optional COUNT, has the part NAME write its first COUNT requests, mark `held` and wait for `go`. A bad-id
# file adds an invalid UTF-8 request ID. replay serves a held ID in place of the ID beside it, and twice writes the
# first ID's record again in place of the second's. request-mib adds that many MiB of JSON whitespace. Once the
# requests are written, signal gives the signal and process id to send it to. `started`, on or off, has the result
# name that keep-warm for every stage whatever the words set, as stages whose start lost the switch report;
# `validation` has its result label the part a validation, as a gate under the bar does; `digests`, a count of lines,
# has a part whose words ask for frame digests write that many of the tail's, each a V4 Flash frame's 143-byte line,
# as a long part's run past 64 MiB; `samples`, a JSON object of a part's name and files by their paths in its output,
# writes them over that part's output once its manifest is in place, as its stages' box samples land beside it. As
# `output_checks` it keeps each output's record with the text "text of ID", flags the first request for the fault
# `fault` names, repetition unless it names one, and exits 1, as the checks exit on a flag
BENCH = f"""#!{sys.executable} -S
import gzip, json, os, sys, time
words, home = sys.argv[1:], os.environ["HOME"]
def given(flag):
    return words[words.index(flag) + 1]
def marked(name):
    path = os.path.join(home, name)
    return open(path).read().split() if os.path.exists(path) else []
if "pluralis.testing.output_checks" in words:
    lines = open(given("--requests")).read().splitlines()
    if "--held" in words:
        lines = open(given("--held")).read().splitlines() + lines
    flags = [{{"fault": (marked("fault") or ["repetition"])[0]}}]
    checked = [dict(json.loads(line), flags=flags if n == 0 else []) for n, line in enumerate(lines)]
    checked = [dict(output, text="text of " + output["id"]) for output in checked]
    json.dump({{"outputs": len(checked), "checked": checked}}, open(given("--out"), "x"))
    sys.exit(1)
out = given("--out")
name = os.path.basename(os.path.dirname(out))
named = {{"temperature": "--temperature", "top_p": "--top-p"}}
asked = {{field: round(float(given(flag)), 3) for field, flag in named.items() if flag in words}}
rule = given("--drafting-rule").replace("-", "_") if "--drafting-rule" in words else "sampled"
os.makedirs(os.path.join(out, "ring", "tail"), exist_ok=True)
json.dump(words, open(os.path.join(out, "words.json"), "w"))
data = {str(DATA)!r}
ring = json.load(open(os.path.join(data, "result.json")))["manifest"]
stages = [{{"node_id": node}} for node in ring["stages"]]
json.dump({{"ring_id": ring["ring_id"], "stages": stages}}, open(os.path.join(out, "ring", "manifest.json"), "w"))
samples = json.load(open(os.path.join(home, "samples"))) if os.path.exists(os.path.join(home, "samples")) else {{}}
for path, text in samples.get(name, {{}}).items():
    os.makedirs(os.path.dirname(os.path.join(out, path)), exist_ok=True)
    open(os.path.join(out, path), "w").write(text)
wanted = {{json.loads(line)["id"]: json.loads(line) for line in open(given("--workload")) if line.strip()}}
if replay := marked("replay"):
    wanted[replay[0]] = wanted.pop(replay[1])
lines = gzip.decompress(open(os.path.join(data, "requests.jsonl.gz"), "rb").read()).splitlines()
served = [json.loads(line) | asked | {{"drafting_rule": rule}} for line in lines if json.loads(line)["id"] in wanted]
classes = {{name: line.get("gates_label") for name, line in wanted.items()}}
served = [dict(record, gates_label=classes[record["id"]] or record["gates_label"]) for record in served]
if twice := marked("twice"):
    again = next(record for record in served if record["id"] == twice[0])
    served = [again if record["id"] == twice[1] else record for record in served]
lose = marked("lose")
if lose[:1] == [name]:
    os.remove(os.path.join(home, "lose"))
    served = served[: int(lose[1])]
hold = marked("hold")
first = int(hold[1]) if hold[:1] == [name] and hold[1:] else 0
if first:
    with open(os.path.join(out, "requests.jsonl"), "w") as requests:
        requests.writelines(json.dumps(record) + chr(10) for record in served[:first])
if hold[:1] == [name]:
    os.remove(os.path.join(home, "hold"))
    open(os.path.join(home, "held"), "w").close()
    for _ in range(600):
        if os.path.exists(os.path.join(home, "go")):
            break
        time.sleep(0.1)
with open(os.path.join(out, "requests.jsonl"), "a") as requests:
    requests.writelines(" " * (2**20) for _ in range(int((marked("request-mib") or ["0"])[0])))
    requests.writelines(json.dumps(record) + chr(10) for record in served[first:])
if marked("bad-id"):
    with open(os.path.join(out, "requests.jsonl"), "ab") as requests:
        requests.write(json.dumps(served[-1]).encode().replace(served[-1]["id"].encode(), bytes([255]), 1) + b"\\n")
if target := marked("signal"):
    os.kill(int(target[1]), int(target[0]))
rounds = gzip.decompress(open(os.path.join(data, "ring", "tail", "round-records.jsonl.gz"), "rb").read())
open(os.path.join(out, "ring", "tail", "round-records.jsonl"), "wb").write(rounds)
if marked("digests") and "--frame-digests" in words:
    line = {{"direction": "received", "priority": "decode", "bytes": 197225, "sha256": "0" * 64}}
    with open(os.path.join(out, "ring", "tail", "frame-digests.jsonl"), "w") as digests:
        digests.writelines([json.dumps(line) + chr(10)] * int(marked("digests")[0]))
if lose[:1] == [name] and lose[2:] == ["unfinished"]:
    sys.exit(1)
result = json.load(open(os.path.join(data, "result.json")))
result["settings"].update(asked)
result["requests"] = len(served)
started = marked("started") or [word for word in words if word.endswith("decode-keep-warm")]
result["decode_keep_warm"] = [word in ("on", "--decode-keep-warm") for word in started] * 3
if os.path.exists(os.path.join(home, "validation")):
    result.update(label="validation", label_reasons=[])
json.dump(result, open(os.path.join(out, "result.json"), "w"))
sys.exit(1 if lose[:1] == [name] else 0)
"""


def short(args: argparse.Namespace, commit: str) -> tuple[Placed, ring_session.Setup]:
    """The session's setup the run asks for, its box script and each stage's script replaced by short ones, so no box
    installs, builds or fetches anything."""
    ring, given = ring_session.setup_of(args, commit)
    return ring, replace(given, script="mkdir -p ring/keys ring/out", stages=dict.fromkeys(given.stages, "true"))


# why: what each test's run reaches beside its scripted placement, a teardown with no pause between listings, and the
# same with a lost box's window of half a second, passes a tenth apart and a pull each tenth of a second
REACH = Reach(prepare=short, ending=down.Options(pause_s=0.0), port=0, connects=1)
LOSING = replace(REACH, ending=down.Options(lost_copy_s=0.5, retry_s=0.1, pause_s=0.0), pulling=Pulling(every_s=0.1))


def boxes_ready(homes: dict[str, Path]) -> None:
    """Each box's home as its setup and its stage's fetch leave a fresh box: the fetch's record of 1,000 bytes
    downloaded in 2.5 s, and on the tail the workspace's interpreter, the bench's stand-in (BENCH)."""
    for home in homes.values():
        shutil.rmtree(home / "ring", ignore_errors=True)
        sink = open_sink(home / OUT / FETCH_RECORDS / EVENTS_FILE)
        sink.emit(EventName.ENGINE_WEIGHTS_FETCHED, file_name="a.safetensors", byte_count=1000, **FETCH)
    bench = homes["b3"] / "work" / ".venv" / "bin" / "python"
    bench.parent.mkdir(parents=True, exist_ok=True)
    bench.write_text(BENCH, encoding="utf-8")
    bench.chmod(0o755)


def weights_file_fetched(homes: dict[str, Path], byte_count: int) -> None:
    """A shard of `byte_count` bytes added to each box's fetch record beside the file `boxes_ready` records there, as
    a stage's fetch records each file it downloads."""
    for home in homes.values():
        sink = open_sink(home / OUT / FETCH_RECORDS / EVENTS_FILE)
        sink.emit(EventName.ENGINE_WEIGHTS_FETCHED, file_name="b.safetensors", byte_count=byte_count, **FETCH)


def preregistered(folder: Path, classes: dict[str, str] | None = None, **changes: object) -> Path:
    """A preregistration of two check parts over the recorded part's five requests, each with its class, `classes`'s
    by id where it names one, its prompt's length and its limit on new tokens as recorded, t1 at temperature 1 drafting
    the drafter's top token with its decode keep-warm off and t0 at temperature 0 with it on, under an E[C] of 2.0, at
    this checkout's HEAD, beside its workload, with `changes` over its fields."""
    folder.mkdir()
    recorded = [json.loads(line) for line in gzip.decompress((DATA / "requests.jsonl.gz").read_bytes()).splitlines()]
    asked = {line["id"]: line for line in recorded}
    lines = [
        {
            "id": name,
            "gates_label": (classes or {}).get(name, asked[name]["gates_label"]),
            "prompt_ids": [0] * asked[name]["prompt_tokens"],
            "max_new": asked[name]["max_new_tokens"],
        }
        for name in RECORDED
    ]
    workload = "".join(json.dumps(line) + "\n" for line in lines).encode()
    (folder / "check.jsonl").write_bytes(workload)
    prereg = {
        "version": 1,
        "name": "qwen-check",
        "model": QWEN,
        "commit": commit_of("HEAD"),
        "stages": 3,
        "draft_length": 3,
        "workloads": {"check": {"path": "check.jsonl", "sha256": hashlib.sha256(workload).hexdigest()}},
        "check": {"min_e_c": 2.0},
        "parts": [
            {
                "name": "t1",
                "workload": "check",
                "temperature": 1.0,
                "drafting_rule": "point-mass",
                "keep_warm": False,
                "check": True,
            },
            {"name": "t0", "workload": "check", "temperature": 0.0, "keep_warm": True, "check": True},
        ],
        "expected_usd": 1.0,
    }
    (folder / "prereg.json").write_text(json.dumps(prereg | changes), encoding="utf-8")
    return folder / "prereg.json"


@pytest.fixture
def ring_of(fake_net, tmp_path, monkeypatch):
    """The three fake boxes ready (`boxes_ready`), their placement and the stand-in vast's folder; each call of the
    fixture's `again` gives the run fresh boxes, as a rerun's seed rents them: emptied homes and every box listed
    running."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    vast, net = tmp_path / "vast", fake_net(RING)
    placement = net.placed(vast, model_id=QWEN)
    listed = (vast / "instances.json").read_text()
    boxes_ready(net.homes)

    def again() -> None:
        boxes_ready(net.homes)
        (vast / "instances.json").write_text(listed)

    return net, placement, vast, again


def reproduced(
    tmp_path: Path,
    placement: Path,
    run_id: str,
    prereg: Path | reproduce.Asked,
    *,
    parts: Sequence[str] = (),
    look_s: float = 60.0,
    reach: Reach = REACH,
) -> tuple[int, str, str, Record]:
    """`reproduce_in`, with the record the run wrote."""
    status, out, said = reproduce_in(tmp_path, placement, run_id, prereg, parts=parts, look_s=look_s, reach=reach)
    record = msgspec.json.decode((tmp_path / "runs" / run_id / "record.json").read_bytes(), type=Record)
    return status, out, said, record


def reproduce_in(
    tmp_path: Path,
    placement: Path,
    run_id: str,
    prereg: Path | reproduce.Asked,
    *,
    parts: Sequence[str] = (),
    look_s: float = 60.0,
    reach: Reach = REACH,
) -> tuple[int, str, str]:
    """`reproduce` of `prereg`, or of what a published record's rerun asks, in the run folder `runs/run_id` under
    `tmp_path`, its seed copying the fake `placement` in and each
    placement step after it passing as scripted, each look of its minute watch `look_s` apart, its boxes' pulls and
    teardown paced as `reach`'s: its exit status, its stdout and its lines."""
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    place_dir = run_dir / PLACE

    def place(argv: Sequence[str]) -> int:
        if argv[0] == "seed":
            shutil.copytree(placement, place_dir, dirs_exist_ok=True)
        if argv[0] == "burst":
            records.write(place_dir, records.BURST, BURST)
        return 0

    err, out = io.StringIO(), io.StringIO()
    lines = Lines(run_dir / "lines.log", err=err, out=out, rich=False, waits=Waiting())
    asked = prereg if isinstance(prereg, reproduce.Asked) else asked_for(prereg, parts)
    reach = replace(reach, place=place, look_s=look_s)
    with (run_dir / reproduce.LOG).open("w", encoding="utf-8") as log:
        status = reproduce.run_in(lines, log, run_dir, asked, SETUP, reach=reach)
    lines.close()
    return status, out.getvalue(), err.getvalue()


def asked_for(prereg: Path, parts: Sequence[str] = ()) -> reproduce.Asked:
    """What `reproduce` asks of the preregistration at `prereg`, its guards armed for an hour and its boxes at HEAD."""
    read = read_prereg(prereg)
    return reproduce.Asked(
        read=read,
        shape=reproduce.shape_for(read, PUBLIC_STORE),
        hours=1.0,
        store=PUBLIC_STORE,
        commit=commit_of(None),
        parts=tuple(parts),
        seed_options=OPERATOR,
    )


def admitted(record: Record) -> dict[str, tuple[str, list[tuple[float | None, str | None]], list[tuple[bool, ...]]]]:
    """Each part's status with the temperatures and drafting rules its requests were admitted at, and the decode
    keep-warm each attempt's stages started with."""
    return {
        name: (
            entry.status,
            [(s.temperature, s.drafting_rule) for s in entry.admitted],
            [s.keep_warm for s in entry.served],
        )
        for name, entry in record.parts.items()
    }


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-1")
# why: the code a run bundles for its boxes is the working directory's checkout, a repository of one commit here
@pytest.mark.usefixtures("repository")
@pytest.mark.parametrize(
    ("parts", "min_e_c", "fault", "started", "status", "entries"),
    [
        (
            (),
            2.0,
            "repetition",
            "",
            0,
            {"t1": ("measured", [(1.0, "point_mass")], [OFF]), "t0": ("measured", [(0.0, "sampled")], [ON])},
        ),
        (
            ("t0",),
            2.0,
            "repetition",
            "",
            0,
            {"t1": ("not run", [], []), "t0": ("measured", [(0.0, "sampled")], [ON])},
        ),
        (
            (),
            4.0,
            "repetition",
            "",
            1,
            {"t1": ("check failed", [(1.0, "point_mass")], [OFF]), "t0": ("not run", [], [])},
        ),
        (
            (),
            2.0,
            "special_token",
            "",
            1,
            {"t1": ("check failed", [(1.0, "point_mass")], [OFF]), "t0": ("not run", [], [])},
        ),
        (
            (),
            2.0,
            "repetition",
            "on",
            1,
            {"t1": ("check failed", [(1.0, "point_mass")], [ON]), "t0": ("not run", [], [])},
        ),
    ],
    ids=[
        "two parts at temperatures 1 and 0",
        "--part t0 alone",
        "a check under its rule's E[C]",
        "a special token",
        "stages started with another keep-warm",
    ],
)
def test_reproduce_measures_each_part_into_its_record(  # noqa: PLR0913, PLR0917  # why: two fixtures and a row's six columns
    ring_of, tmp_path, parts, min_e_c, fault, started, status, entries
):
    """`reproduce` of a preregistration of two check parts, t1 at temperature 1 drafting point masses with its decode
    keep-warm off and t0 at 0 with it on, over a recorded part whose one class has E[C] 3.37 (407 rounds at K = 3):
    each part measured into the record in order, each request admitted at its part's temperature and drafting rule,
    each attempt's three stages started with its part's keep-warm, each served part naming its epoch (ring-1) and its
    gate's hops and the tail's output checks flagging its first request, exit 0, stdout the record's path alone, the
    record naming no path of this machine, and every box destroyed; `--part t0` measures t0 alone; under a check rule
    of E[C] 4.0, with an output flagged for a special token, or with its stages started with the keep-warm on, t1 fails
    its check, t0 never runs and the run exits 1, every box destroyed all the same. The record holds each box's weights
    fetch, 1,000 bytes in 2.5 s, and the run's outputs file, which the result line names, holds each request of every
    part that served, in order, with its token ids and its text. A sampling or drafting rule that never reached the
    tail's line or the record, a part without its epoch or hops or its output checks, a part run after a failed check,
    `--part` running another part, a keep-warm that never reached the tail's line or whose stages started otherwise
    unnoticed, a served request or a failed check's outputs missing from the outputs file, a local path in the record,
    a box left or anything else on stdout would fail one of them."""
    net, placement, vast, _ = ring_of
    (net.homes["b3"] / "fault").write_text(fault, encoding="utf-8")
    (net.homes["b3"] / "started").write_text(started, encoding="utf-8")
    prereg = preregistered(tmp_path / "prereg", check={"min_e_c": min_e_c})

    ended, out, said, record = reproduced(tmp_path, placement, "r1", prereg, parts=parts)

    outputs = tmp_path / "runs" / "r1" / "outputs.jsonl"
    kept = [json.loads(line) for line in outputs.read_text(encoding="utf-8").splitlines()]
    served = [entry for entry in record.parts.values() if entry.served]
    flagged = {entry.output_checks.flagged[fault] for entry in served if entry.output_checks is not None}
    attempt = record.attempts[-1]
    assert (ended, out, net.listed(vast)) == (status, f"{tmp_path / 'runs' / 'r1' / 'record.json'}\n", OTHERS)
    assert admitted(record) == entries
    assert [(s.epoch is not None and s.epoch.ring_id, bool(s.hops)) for e in served for s in e.served] == [
        ("ring-1", True)
    ] * len(served)
    assert (flagged, set(attempt.fetched_bytes.values()), set(attempt.fetched_s.values())) == (
        {("gsm8k-04#0",)},
        {1000},
        {2.5},
    )
    assert [(line["part"], line["id"], line["text"], bool(line["tokens"])) for line in kept] == [
        (name, request, f"text of {request}", True)
        for name, (_, sampled, _) in entries.items()
        if sampled
        for request in RECORDED
    ]
    assert (str(outputs) in said, str(tmp_path) in (outputs.parent / "record.json").read_text()) == (True, False)


# why: the stand-in ring's roles in order, the instant the tail's box samples start, and the seconds of the 60 they
# cover in which its connection into the head resends at a window of 2 segments, 20 from 12:00:30 UTC
ROLES = ("head", "body-1", "tail")
SAMPLED = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
LOSSY = range(30, 50)


def lossy_into_head() -> dict[str, str]:
    """A part's records, by their paths in its output, when the tail's hop into the head falls into TCP loss recovery:
    the ring's manifest naming each stage's ring address on 127.0.0.1, and the tail's box samples of its connection to
    the head's, one a second for 60 s, resending a segment at a window of 2 segments in each second of LOSSY and
    resending none at 200 in the others."""
    stages = [{"node_id": role, "address": {"host": "127.0.0.1", "port": 40001 + at}} for at, role in enumerate(ROLES)]
    connection = {"local": "127.0.0.1:50003", "peer": "127.0.0.1:40001"}
    lines = [
        {
            "ts": (SAMPLED + timedelta(seconds=second)).isoformat(),
            "connections": [
                connection | {"cwnd": 2 if second in LOSSY else 200, "retrans_total": sum(s <= second for s in LOSSY)}
            ],
        }
        for second in range(60)
    ]
    samples = "".join(json.dumps(line) + "\n" for line in lines)
    return {
        "ring/manifest.json": json.dumps({"ring_id": "ring-1", "stages": stages}),
        f"ring/tail/{SAMPLES_FILE}": samples,
    }


def stopping_at(archive: Path) -> Callable[..., object]:
    """`gzip.open`, sending this process SIGTERM, as ^C or a `kill` does, the first time it opens `archive`, a part's
    end archive: the part's end pull reads it through `tarfile`, so the stop lands only once the part has ended, as its
    records are read."""
    opened = gzip.open
    sent: list[Path] = []

    def opening(filename: Path, *args: Any, **kwargs: Any) -> object:
        if filename == archive and not sent:
            sent.append(filename)
            os.kill(os.getpid(), signal.SIGTERM)
        return opened(filename, *args, **kwargs)

    return opening


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-2")
@pytest.mark.assertion("REPRODUCE-9")
@pytest.mark.parametrize(
    ("later", "stopped", "held", "attempts"),
    [
        (False, False, 2, [("r1", 2), ("r2", 3)]),
        (True, False, 0, [("r2", 5)]),
        (False, True, 2, [("r1", 2), ("r2", 3)]),
    ],
    ids=["from the same commit", "from a later commit", "stopped as its records are read"],
)
def test_a_rerun_after_a_part_ended_short_resumes_only_that_part(  # noqa: PLR0913, PLR0917  # why: four fixtures and a row's four columns
    ring_of, tmp_path, monkeypatch, repository, later, stopped, held, attempts
):
    """The tail's bench ends t0 with exit 1 after recording two of its five requests, as a stage lost mid-part ends it,
    its records holding box samples whose tail's hop into the head was in TCP loss recovery for 20 s from 12:00:30 UTC:
    the run exits 1 with t1 measured and t0 ended short, holding those two, its line telling when the loss began and
    never an address, while t0's entry and log keep the head's address and the hop's seconds. A dry run of t1 alone
    exits 0 even with a missing listing. On fresh boxes the rerun skips t1, resumes t0 and serves its three remaining
    requests. Its record counts all five once, two held, with both attempts, each ring's epoch and gate hops, and the
    tail's checks covering all five outputs. From a later commit it measures t0 whole, as a resume joins one commit's
    records. A SIGTERM as t0's records are first read, once it ended, as ^C or a `kill` lands there, is said on screen
    as it lands, and the run stops only once t0's entry is written, so the rerun resumes t0 as before; a stop that cut
    the read short would leave t0 not run, and the rerun would serve it whole."""
    net, placement, _, again = ring_of
    (net.homes["b3"] / "lose").write_text("t0 2", encoding="utf-8")
    (net.homes["b3"] / "samples").write_text(json.dumps({"t0": lossy_into_head()}), encoding="utf-8")
    prereg = preregistered(tmp_path / "prereg", SPLIT)
    if stopped:
        archive = tmp_path / "runs" / "r1" / "ring" / "parts" / "t0" / RECORDS / ARCHIVE
        monkeypatch.setattr(gzip, "open", stopping_at(archive))

    first, _, first_said, short_record = reproduced(tmp_path, placement, "r1", prereg)
    skipped = replace(asked_for(prereg, ("t1",)), seed_options=("--listing", str(tmp_path / "missing.json")))
    dry = reproduce_plan.dry_run(skipped, SETUP, root=tmp_path / "runs")
    assert dry == ([("measure", "all requested parts are already measured")], 0)
    if later:
        git = ("git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "--allow-empty")
        subprocess.run((*git, "-qm", "later"), cwd=repository, capture_output=True, check=True)
    again()
    second, _, said, record = reproduced(tmp_path, placement, "r2", prereg)

    t0 = record.parts["t0"]
    served = [(s.run_id, s.recorded, s.epoch is not None and s.epoch.ring_id, bool(s.hops)) for s in t0.served]
    ended, log = short_record.parts["t0"], (tmp_path / "runs" / "r1" / "lines.log").read_text(encoding="utf-8")
    kept = [("127.0.0.1" in why, "12:00:30 UTC" in why, "tail->head 20 s" in why, why in log) for why in ended.check]
    stops = [line.split(":")[0] for line in first_said.splitlines() if line.startswith(("stopping:", "stopped:"))]
    assert (first, ended.status, ended.recorded) == (1, "ended short", 2)
    assert prompts_said(log, "measure", "the 5-prompt check (part 2)") == [("chat and writing", "2 of 2")]
    assert ("from 12:00:30 UTC" in first_said, "127.0.0.1" in first_said, kept) == (not stopped, False, [(True,) * 4])
    assert stops == (["stopping", "stopped"] if stopped else [])
    assert (second, record.complete, t0.recorded, t0.held) == (0, True, 5, held)
    assert ("it ran before on another version; it runs whole" in said) == later
    assert served == [(run_id, recorded, "ring-1", True) for run_id, recorded in attempts]
    assert (t0.output_checks is not None and t0.output_checks.outputs, t0.check) == (5, ())
    assert [s.run_id for s in record.parts["t1"].served] == ["r1"]
    assert not (tmp_path / "runs" / "r2" / "ring" / "parts" / "t1").exists()


# why: the box's guard's extension file in its home, where the stand-in ssh runs the extension's command
EXTENSION = PurePosixPath(guard.GUARD_EXTENSION).name


@contextlib.contextmanager
def guarding(net) -> Iterator[None]:
    """Each box's guard reading its extension file through the block, as `guard.GUARD_SCRIPT` does: each new instant
    written there said in its log as the one it destroys the box at."""
    stop = threading.Event()

    def watch(home: Path, candidate: seed_records.Candidate) -> None:
        said = None
        while not stop.wait(0.01):
            later = (home / EXTENSION).read_text().strip() if (home / EXTENSION).is_file() else said
            if later != said:
                said = later
                moved = f"extended: instance {candidate.instance_id} labelled {candidate.label} destroys itself at"
                with (home / "deadline-guard.log").open("a") as log:
                    log.write(f"2026-11-20T00:00:00Z {moved} {later}\n")

    threads = [threading.Thread(target=watch, args=(net.homes[n], net.candidates[n])) for n in RING]
    for thread in threads:
        thread.start()
    try:
        yield
    finally:
        stop.set()
        for thread in threads:
            thread.join()


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-3")
@pytest.mark.usefixtures("repository")
def test_an_extension_confirmed_mid_part_moves_the_runs_deadline_and_cap(ring_of, tmp_path):
    """While t1 runs, `place extend --hours 1 --max-usd 9` on the run's placement confirms every box's guard, exit 0,
    and within a look the run says the new deadline and the 9 USD cap, which its record keeps, and measures both parts;
    the deadline an hour away was warned of first, with the command that extends it. A part that held the placement to
    its end would have extend refused, and a run that never read the confirmed line would neither say nor keep it."""
    net, placement, vast, _ = ring_of
    rows = json.loads((vast / "instances.json").read_text())
    for row in rows:
        candidate = next((c for c in net.candidates.values() if c.instance_id == row["id"]), None)
        if candidate is not None:
            port = {"22/tcp": [{"HostPort": str(candidate.ssh_port)}]}
            row |= {"intended_status": "running", "public_ipaddr": "127.0.0.1", "ports": port}
            row["end_date"] = time.time() + 30 * 86400.0
    (vast / "instances.json").write_text(json.dumps(rows))
    tail = net.homes["b3"]
    (tail / "hold").write_text("t1", encoding="utf-8")
    run_dir = tmp_path / "runs" / "r1"
    extended: list[int] = []

    def extend_mid_part() -> None:
        end = time.monotonic() + 60
        while not (tail / "held").exists() and time.monotonic() < end:
            time.sleep(0.05)
        args = placement_command.parse_arguments(
            ["extend", "--run-dir", str(run_dir / PLACE), "--hours", "1", "--max-usd", "9"]
        )
        with guarding(net):
            extended.append(extend.extend_step(args, guard_wait_s=0.7, guard_poll_s=0.01))
        while "extend  deadline" not in (run_dir / "lines.log").read_text() and time.monotonic() < end:
            time.sleep(0.05)
        (tail / "go").touch()

    helper = threading.Thread(target=extend_mid_part)
    helper.start()
    status, _, said, record = reproduced(tmp_path, placement, "r1", preregistered(tmp_path / "prereg"), look_s=0.05)
    helper.join()

    caps = [(line.split(", cap ")[-1]) for line in said.splitlines() if line.startswith("extend  deadline")]
    assert (extended, status, record.complete, caps) == ([0], 0, True, ["9 USD"])
    assert [extension.max_usd for extension in record.attempts[-1].extensions] == [9.0]
    assert "warn    under an hour to the run's deadline; extend the run" in said.splitlines()


# why: the shard each stage's fetch records, its third of Qwen3.8-27B's 54 GB of bf16 weights
STAGE_BYTES = 18 * 10**9


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-3")
@pytest.mark.usefixtures("repository")
def test_a_part_stops_once_the_spend_comes_within_its_margin_of_the_cap(ring_of, tmp_path):
    """Each stage's fetch record shows an 18 GB shard downloaded beside its 1,000-byte file, which the boxes take in at
    0.001 USD/GB, so the three stages' weights cost 0.054 USD. Under the seed's own cap of 0.1 USD, as an operator's
    seed options give one, the margin alone, CAP_MARGIN_H of the ring's 0.3 USD/h or 0.075 USD, doesn't reach and the
    weights' spend with it does, so the minute watch's first look stops t1: it is recorded stopped at that spend and
    cap, the attempt's spend is the weights' 0.054 USD and the boxes' hours since they were placed, under 0.01 USD
    within the test's 120 s, so 0.059 USD within 0.005, t0 never runs, the run exits 1 with a line to rerun it, and
    every box is destroyed. Rerun as that line says, with no cap on fresh boxes, the run serves t1 whole, since the
    stopped attempt left nothing a resume can serve from, and measures both parts, exit 0, t1 naming the second attempt
    alone. A watch that never priced the spend, priced it without the weights or took a cap from an extension alone
    would run both parts past the cap; a record that dropped the spend would hold none; and a rerun that resumed t1 all
    the same would fail once its ring was rented, on every rerun."""
    net, placement, vast, again = ring_of
    weights_file_fetched(net.homes, STAGE_BYTES)
    prereg = preregistered(tmp_path / "prereg")
    seed = records.read(placement, records.SEED, Seed)
    records.write(placement, records.SEED, msgspec.structs.replace(seed, max_usd=0.1))
    net.traced(RING)  # why: the trace names the seed it was made from, so a changed seed needs it made again

    status, _, said, record = reproduced(tmp_path, placement, "r1", prereg, look_s=0.05)
    again()
    records.write(placement, records.SEED, msgspec.structs.replace(seed, max_usd=None))
    net.traced(RING)
    rerun, _, _, after = reproduced(tmp_path, placement, "r2", prereg, look_s=0.05)

    t1 = record.parts["t1"]
    assert (status, t1.status, record.parts["t0"].status, net.listed(vast)) == (1, "stopped", "not run", OTHERS)
    stopped, cap = t1.check[0].startswith("stopped: the spend reached "), t1.check[0].endswith(" the 0.1 USD cap")
    assert (stopped, cap, len(t1.check), "to resume t1 on a fresh ring" in said) == (True, True, 1, True)
    assert record.attempts[-1].spent_usd == pytest.approx(0.059, abs=0.005)
    assert (rerun, after.complete, [s.run_id for s in after.parts["t1"].served]) == (0, True, ["r2"])


def tail_records(folder: Path, prompts: Sequence[int], rounds: int) -> None:
    """The tail's records in a part's bench output `folder`: an admission event for each of `prompts`' token counts
    and `rounds` round records."""
    tail = folder / "ring" / "tail"
    tail.mkdir(parents=True)
    admitted = [json.dumps({"event_name": costs.ADMITTED, "prompt_count": count}) + "\n" for count in prompts]
    (tail / EVENTS_FILE).write_text("".join(admitted), encoding="utf-8")
    (tail / ROUND_RECORDS_FILE).write_text("{}\n" * rounds, encoding="utf-8")


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-3")
def test_the_watch_prices_a_finished_parts_whole_records_and_the_running_parts_pulls(fake_net, tmp_path):
    """While t0 runs after t1 finished, the minute watch prices t1's traffic from its whole records, unpacked from its
    end archive (two admitted prompts of 1,000 and 500 tokens and ten rounds), not from its last minute pull's copy
    beside them (the first prompt and four rounds), and t0's from its minute pulls (a prompt of 250 tokens and three
    rounds), with the 1 GB the tail's minute pulls' copies landed, the 1 GB the head's did and each stage's 1 GB of
    weights, an hour after the boxes were created. The seed gives the tiny V4's frames at K = 3 on three stages, 8,779
    bytes to verify a round on a wide hop and 337 to plan it on the closing hop, and each box its own prices, as UP-3
    does. By hand: the three boxes' hour at 0.1 USD/h, 0.3 USD; the weights at the boxes' download prices, 0.01, 0.04
    and 0.05 USD/GB, 0.10 USD; the pulls at the tail's and the head's upload prices, 0.07 and 0.02 USD; 1,750 prompt
    tokens at 2,048 bytes and 13 verify frames, 3,698,127 bytes, on b1 to b2 at 0.02 plus 0.04 USD/GB and on b2 to b3
    at 0.03 plus 0.05; and 13 plan frames, 4,381 bytes, on b3 to b1 at 0.07 plus 0.01. The run's waiting view, over the
    same placement on a clock at that hour, says the same spend, since the watch hands it the ring's traffic. A watch
    that priced a finished part's minute pulls, the running part's whole records, which aren't home yet, both copies of
    a part or a folder other than the run's parts, that left out the rounds or the pulls, or that priced the pulls at
    another box's price, gives another sum, and a view that priced the boxes' hours alone would say 0.3 USD, its spend
    falling once a part's status stops."""
    place_dir = fake_net(RING).placed(tmp_path / "vast")
    ring = placed_ring(place_dir)
    seed = records.read(place_dir, records.SEED, Seed)
    prices = {"b1": (0.01, 0.02), "b2": (0.04, 0.03), "b3": (0.05, 0.07)}
    priced = [
        msgspec.structs.replace(c, usd_per_download_gb=prices[c.name][0], usd_per_upload_gb=prices[c.name][1])
        for c in seed.candidates
    ]
    framed = msgspec.structs.replace(seed, verify_bytes=8_779, plan_bytes=337, candidates=priced)
    records.write(place_dir, records.SEED, framed)
    created = datetime(2026, 11, 21, 12, 0, tzinfo=UTC)
    boxes = [
        Sighting(utc=created.isoformat(), instance=7000 + n, label=f"erfan-place-0a1b2c3d-{n}", event="created")
        for n in (1, 2, 3)
    ]
    (place_dir / records.OWNED).unlink()
    records.append(place_dir, records.OWNED, boxes)
    t1, t0 = tmp_path / "ring" / "parts" / "t1", tmp_path / "ring" / "parts" / "t0"
    tail_records(t1 / MAIN, [1_000, 500], 10)
    (t1 / MAIN / RESULT_FILE).write_text("{}", encoding="utf-8")
    (t1 / RECORDS).mkdir()
    with tarfile.open(t1 / RECORDS / ARCHIVE, "w:gz") as archive:
        archive.add(t1 / MAIN, arcname=f"t1/{MAIN}")
    tail_records(t1 / SO_FAR / MAIN, [1_000], 4)
    tail_records(t0 / SO_FAR / MAIN, [250], 3)
    waits = Waiting(FakeClock(start_wall=created + timedelta(hours=1)))
    waits.planned(plan_of([("t1", 2.0)]), place_dir=place_dir)
    lines = Lines(tmp_path / "lines.log", err=io.StringIO(), out=io.StringIO(), rich=False, waits=waits)
    watch = Watch(
        lines=lines,
        ring=ring,
        ring_dir=tmp_path / "ring",
        lap_ms=1.0,
        weight_bytes=dict.fromkeys(RING, 10**9),
        tally=Tally(copied_bytes=10**9),
        box_tallies={"b1": Tally(copied_bytes=10**9)},
    )

    with contextlib.closing(lines):
        spent = watch.spend(RING, created + timedelta(hours=1))

    priced = 0.3 + 0.10 + 0.07 + 0.02 + 3_698_127 * 0.14e-9 + 4_381 * 0.08e-9
    assert [spent, waits.money().spent_usd] == pytest.approx([priced, priced], abs=1e-12)


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-12")
@pytest.mark.usefixtures("repository")
def test_a_box_lost_mid_part_keeps_its_stage_records_to_its_last_minute_pull(ring_of, tmp_path):
    """The head's stage has written a line of box samples when the run starts, and a second while t0 runs; once a
    minute pull has brought both into the head's folder of the run's pulls, the head stops answering ssh and t0 ends
    short after two requests, as a stage lost mid-part ends it. The run exits 1 with both lines home, the head's copies
    given up once its window ended and every box destroyed, the head through vast's API. A run that pulled the tail's
    records alone would leave the head's on a box it then destroys, and one that pulled the head once, or only between
    parts, would leave the second line there."""
    net, placement, vast, _ = ring_of
    head, tail, run, sample = net.homes["b1"], net.homes["b3"], tmp_path / "runs" / "r1", '{"type": "sample"}\n'
    samples = head / OUT / "head" / "t0-0a1b" / SAMPLES_FILE
    samples.parent.mkdir(parents=True)
    samples.write_text(sample, encoding="utf-8")
    (tail / "hold").write_text("t0", encoding="utf-8")
    (tail / "lose").write_text("t0 2", encoding="utf-8")
    pulled = run / PULLS / "head" / SO_FAR / "t0-0a1b" / SAMPLES_FILE

    def lose_the_head() -> None:
        end = time.monotonic() + 60
        while not (tail / "held").exists() and time.monotonic() < end:
            time.sleep(0.05)
        samples.write_text(sample * 2, encoding="utf-8")
        while not (pulled.is_file() and pulled.read_text(encoding="utf-8") == sample * 2) and time.monotonic() < end:
            time.sleep(0.05)
        (head / "unreachable").touch()
        (tail / "go").touch()

    helper = threading.Thread(target=lose_the_head)
    helper.start()
    status, _, _, _ = reproduced(tmp_path, placement, "r1", preregistered(tmp_path / "prereg"), reach=LOSING)
    helper.join()

    marks = [json.loads(line) for line in (run / LOST_FILE).read_text(encoding="utf-8").splitlines()]
    given_up = [mark["role"] for mark in marks if mark.get("event") == "given_up"]
    assert (status, pulled.read_text(encoding="utf-8"), given_up, net.listed(vast)) == (
        1,
        sample * 2,
        ["head"],
        OTHERS,
    )


# why: `reproduce.run` in a process of its own, as the command runs, so the hangup it ignores for the whole process
# leaves the test runner's own: the fake placement's folder, the preregistration and the runs' folder are its
# arguments, the tail's home its fourth, where it leaves its own process id for the bench's stand-in to send the
# fifth argument's signal to after writing its requests. Its seed option is OPERATOR's
SIGNALLED_RUN = """import os, shutil, sys
from dataclasses import replace
from pathlib import Path
from pluralis.cli import down, reproduce, ring_session
from pluralis.cli.accounts import Setup, VastAccount
from pluralis.cli.placement import records
from pluralis.cli.placement.records import Burst
from pluralis.cli.prereg import read_prereg
from pluralis.cli.provision import commit_of
from pluralis.cli.run_steps import Reach
from pluralis.engine.fetch_http import PUBLIC_STORE
placement, prereg, root, tail = map(Path, sys.argv[1:5])
(tail / "signal").write_text(f"{sys.argv[5]} {os.getpid()}")
def place(argv):
    run_dir = Path(argv[argv.index("--run-dir") + 1])
    if argv[0] == "seed":
        shutil.copytree(placement, run_dir, dirs_exist_ok=True)
    if argv[0] == "burst":
        burst = Burst(inputs={}, problems=[], frame_bytes=1, period_s=0.1, frames=0, edges=[], copies={})
        records.write(run_dir, records.BURST, burst)
    return 0
def short(args, commit):
    ring, given = ring_session.setup_of(args, commit)
    return ring, replace(given, script="mkdir -p ring/keys ring/out", stages=dict.fromkeys(given.stages, "true"))
setup = Setup(owner="erfan", vast=VastAccount(account="erfan@example.com", credit_usd=10.0, cli="vastai"))
read = read_prereg(prereg)
asked = reproduce.Asked(read=read, shape=reproduce.shape_for(read, PUBLIC_STORE), hours=1.0,
                        store=PUBLIC_STORE, commit=commit_of(None), seed_options=("--max-download-usd-per-gb", "0.02"))
reach = Reach(place=place, prepare=short, ending=down.Options(pause_s=0.0), port=0, connects=1)
sys.exit(reproduce.run(asked, setup, root=root, reach=reach))
"""
# why: a sleep inhibitor that holds nothing, so the run's `kept_awake` keeps no test machine awake
INHIBITOR = "#!/bin/sh\nexec sleep 600\n"
# why: the complete dataset rows of SPLIT, in the order of its five workload prompts
CHAT, CODE, MATHS = ("chat and writing", "2 of 2"), ("code", "2 of 2"), ("maths", "1 of 1")


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-1")
@pytest.mark.assertion("REPRODUCE-2")
@pytest.mark.usefixtures("repository")
@pytest.mark.parametrize(
    ("signum", "marks", "expected"),
    [
        (signal.SIGHUP, {}, (0, True, "measured", [CHAT, CODE, MATHS])),
        (signal.SIGINT, {"lose": "t1 4"}, (1, False, "stopped", [CHAT, CODE])),
        (signal.SIGTERM, {"lose": "t1 4", "bad-id": "1"}, (1, False, "stopped", [CHAT, CODE])),
    ],
    ids=["hangup", "between-pulls", "invalid-id"],
)
def test_reproduce_keeps_finished_rows_when_a_signal_lands_mid_part(ring_of, tmp_path, signum, marks, expected):
    """`reproduce` in a process of its own takes SIGHUP while t1 runs, as a closed terminal sends it, and measures both
    parts to its record, exit 0, its stdout the record's path. A run that let the hangup through would end there with
    the part stopped and exit 1. A ^C after four requests, before the first pull, stops t1 and prints chat and code
    once from the verified tail archive. SIGTERM after a fifth line with an invalid UTF-8 ID still prints both rows
    and the record's path. A run that read only its minute pull would lose the rows. One that let the invalid ID
    escape its decoder would exit without naming the record."""
    net, placement, vast, _ = ring_of
    inhibitors = tmp_path / "inhibitors"
    inhibitors.mkdir()
    for name in ("caffeinate", "systemd-inhibit"):
        (inhibitors / name).write_text(INHIBITOR, encoding="utf-8")
        (inhibitors / name).chmod(0o755)
    env = os.environ | {"PATH": os.pathsep.join((str(inhibitors), os.environ["PATH"]))}
    tail = net.homes["b3"]
    for name, text in marks.items():
        (tail / name).write_text(text, encoding="utf-8")
    prereg = preregistered(tmp_path / "prereg", SPLIT)
    words = [sys.executable, "-c", SIGNALLED_RUN, placement, prereg, tmp_path / "runs", tail, str(signum.value)]

    ran = subprocess.run(words, capture_output=True, text=True, env=env, timeout=110, check=False)

    path = Path(ran.stdout.strip())
    assert path.name == "record.json", ran.stderr
    record = msgspec.json.decode(path.read_bytes(), type=Record)
    log = (path.parent / "lines.log").read_text(encoding="utf-8")
    rows = prompts_said(log, "measure", "the 5-prompt check (part 1)")
    assert (ran.returncode, record.complete, record.parts["t1"].status, rows) == expected
    assert net.listed(vast) == OTHERS


# why: the frame digests the tail writes for a long part, a million lines of 143 B, 143,000,000 B: more than both
# 64 MiB, the least a file of a part's records is copied home within, and 128 MiB, a fixed bound on all of them
DIGEST_LINES, DIGEST_BYTES = 1_000_000, 143_000_000
# why: the measured parts served five requests; the short part's two chat requests and the stalled hop came home
MEASURED = (0, "measured", False, False, 5, [CHAT, CODE, MATHS])
ENDED_SHORT = (1, "ended short", True, True, 2, [CHAT])


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-9")
@pytest.mark.assertion("REPRODUCE-10")
@pytest.mark.usefixtures("repository")
@pytest.mark.parametrize(
    ("max_new_tokens", "marks", "left", "home", "ended"),
    [
        (32_768, {}, "", [DIGEST_BYTES], MEASURED),
        (16_384, {}, f"{DIGEST_BYTES} main/ring/tail/frame-digests.jsonl\n", [], MEASURED),
        (25_556, {"lose": "t1 2", "request-mib": "128"}, "", [DIGEST_BYTES], ENDED_SHORT),
    ],
    ids=["a part that may write them", "a part that may write less", "a part that ends short as its network stalls"],
)
def test_a_parts_records_come_home_and_read_within_the_bounds_its_workload_sets(
    ring_of, tmp_path, max_new_tokens, marks, left, home, ended
):
    """A part recording frame digests over the recorded part's five requests, whose prompts take 11 chunks of
    Qwen3.8-27B's 64 positions, has its tail write 143,000,000 B of them, beside the box samples of its hop into the
    head in TCP loss recovery from 12:00:30 UTC (`lossy_into_head`). At up to 32,768 new tokens a request it may run
    163,851 rounds on the ring's 3 stages, so a file of its records may hold 183,513,120 B, its round records at
    1,120 B a round, and all of them 605,930,144 B (`part_bytes`): the digests come home whole, their archive unpacks
    past 128 MiB and the part is measured, exit 0. At up to 16,384 a file may hold 91,762,720 B, so the digests stay on
    the tail, named in left-on-box.txt, and the part is measured from the rest. At up to 25,556 a file may hold
    143,125,920 B, so the digests come home in an archive that unpacks past it, and the part that ends short after two
    requests tells its loss's onset on its line, its entry keeping the hop's seconds. A copy bound fixed at 64 MiB
    would leave the first part's digests on the tail, a read bound fixed at 128 MiB would refuse its records and end it
    short, a copy bound past the one its workload sets would bring the second part's home, and a samples read within
    128 MiB, 64 MiB or a file's bound would tell the third part's user nothing of the network. The two chat requests
    have 128 MiB of JSON whitespace. A reader that holds their file to 64 MiB or its archive to 128 MiB would lose
    their finished row and record zero requests. Both measured parts print all five requests across three datasets.
    From inside the session, the benchmark report reads the same records with --session . under the same limit."""
    net, placement, _, _ = ring_of
    for name, text in marks.items():
        (net.homes["b3"] / name).write_text(text, encoding="utf-8")
    (net.homes["b3"] / "digests").write_text(str(DIGEST_LINES), encoding="utf-8")
    (net.homes["b3"] / "samples").write_text(json.dumps({"t1": lossy_into_head()}), encoding="utf-8")
    part = {"name": "t1", "workload": "check", "max_new_tokens": max_new_tokens, "frame_digests": True}

    prereg = preregistered(tmp_path / "prereg", SPLIT, parts=[part])
    status, _, said, record = reproduced(tmp_path, placement, "r1", prereg)

    folder = tmp_path / "runs" / "r1" / "ring" / "parts" / "t1"
    kept = [path.stat().st_size for path in folder.glob(f"{MAIN}/ring/tail/frame-digests.jsonl")]
    named = (folder / RECORDS / LEFT_FILE).read_text(encoding="utf-8")
    t1 = record.parts["t1"]
    told = ("from 12:00:30 UTC" in said, any("tail->head 20 s" in why for why in t1.check))
    assert (status, t1.status, *told, t1.recorded, prompts_said(said, "measure", "the benchmark")) == ended
    assert (named, kept) == (left, home)
    with contextlib.chdir(folder.parent.parent):
        assert bench_report.main(["--session", ".", "--part", "t1=parts/t1/main", "--out", "report"]) == 0


# why: the first 12 hex digits of the SHA-256 of `preregistered`'s workload, a line for each of RECORDED with its id,
# its class, a token id of 0 for each of its prompt's tokens and its limit on new tokens, as recorded
WORKLOAD_SHA256 = "9612ca089cac"
# why: each refusal at the command line, {p} the preregistration's path and {d} its folder
UNKNOWN = "refused: {p} isn't a preregistration (Object contains unknown field `colour`); fix the field it names"
ONE_STAGE = "refused: {p} isn't a preregistration (Expected `int` >= 2 - at `$.stages`); fix the field it names"
DIGEST = (
    f"refused: the workload check, {{d}}/check.jsonl, has SHA-256 {WORKLOAD_SHA256}, not the 000000000000 {{p}} "
    "names; give the workload the preregistration was written for"
)
COMMIT = "refused: --commit beside a preregistration; leave it out, since its boxes run this command's own commit"
SEEDED = (
    "refused: --transport after -- is set by reproduce or the preregistration; give it in the preregistration, or "
    "leave it out"
)
# why: the owner variable and the settings file, each named after the command, which its package's manifest names
OWNER = f"{command().upper()}_OWNER"
OWNERLESS = (
    f"refused: an operator's rental needs {OWNER}, the owner the box watch reads; set it in the environment or in "
    f"~/.config/{command()}/.env"
)
# why: each refusal against the setup and the commit, {p} the preregistration's path, {c} the commit it pins and {h}
# the first 12 digits of the commit the command runs, the test repository's HEAD
UNKNOWN_PART = "refused: {p} has no part zz; name one of t0, t1"
ELSEWHERE = (
    "refused: {p} runs on {c:.12} or a later commit, and this command runs {h}; check out {c} here with git checkout "
    "{c}, then rerun"
)
KEEP_WARM_ON_QUIC = (
    "refused: {p}: the part t0 turns the decode keep-warm on, and quic links never pad; fix the preregistration"
)
CANDIDATES = "refused: --candidates 2 is under the ring's 3 stages; give at least 3"
BALANCE = (
    "refused: the vast balance is 10.00 USD, under the 50.00 USD {p} expects to spend; add credit on vast, or approve "
    "a smaller run"
)


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-4")
@pytest.mark.usefixtures("repository")
@pytest.mark.parametrize(
    ("changes", "words", "owner", "line"),
    [
        ({"colour": "red"}, [], "erfan", UNKNOWN),
        ({"stages": 1}, [], "erfan", ONE_STAGE),
        ({"workloads": {"check": {"path": "check.jsonl", "sha256": "0" * 64}}}, [], "erfan", DIGEST),
        ({}, ["--commit", "HEAD"], "erfan", COMMIT),
        ({}, ["--", "--transport", "quic"], "erfan", SEEDED),
        ({}, ["--dry-run"], "", OWNERLESS),
        ({"transport": "quic"}, [], "erfan", KEEP_WARM_ON_QUIC),
        ({}, ["--candidates", "2"], "erfan", CANDIDATES),
    ],
    ids=[
        "an unknown field",
        "a ring of one stage",
        "a workload's digest",
        "--commit",
        "a seed option the run sets",
        "no owner",
        "keep-warm",
        "candidates under the stages",
    ],
)
def test_a_preregistration_the_run_cant_serve_is_refused_at_its_command_line(
    tmp_path, monkeypatch, capsys, changes, words, owner, line
):
    """`reproduce PREREG.json` refuses, exit 2 with one line and no run folder made: a preregistration
    with a field it doesn't know, a ring of one stage, which holds no head and tail apart and no cut makes, a workload
    whose bytes aren't the ones it names, `--commit` beside it, a seed option the run sets after `--`, a part that
    turns the decode keep-warm on for QUIC links, which never pad, `--candidates` under the ring's 3 stages, from which
    no search seats it, and, dry run included, a run with no owner set, which an operator's run needs. A refusal that
    came after a rent, or a field silently dropped, would rent a ring the preregistration doesn't describe, and one
    stage would end in the cut's traceback."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv(OWNER, owner)
    prereg = preregistered(tmp_path / "prereg", **changes)

    status = main(["reproduce", str(prereg), *words])

    expected = line.format(p=prereg, d=prereg.parent)
    assert (status, capsys.readouterr().err.splitlines(), (tmp_path / "data").exists()) == (2, [expected], False)


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-4")
@pytest.mark.usefixtures("repository")
@pytest.mark.parametrize(
    ("pinned", "changes", "parts", "line"),
    [
        pytest.param(("rev-parse", "HEAD"), {}, ("zz",), UNKNOWN_PART, id="a part it lacks"),
        pytest.param(("rev-parse", "HEAD~1"), {}, (), "", id="HEAD after it"),
        pytest.param(("commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "c"), {}, (), ELSEWHERE, id="HEAD before it"),
        pytest.param(("commit-tree", "HEAD^{tree}", "-m", "r"), {}, (), ELSEWHERE, id="HEAD off its history"),
        pytest.param(("rev-parse", "1" * 40), {}, (), ELSEWHERE, id="a commit the repository lacks"),
        pytest.param(("rev-parse", "HEAD"), {"expected_usd": 50.0}, (), BALANCE, id="a vast balance under its spend"),
    ],
)
def test_a_preregistration_its_setup_or_checkout_cant_serve_is_refused_before_anything_rents(
    tmp_path, pinned, changes, parts, line
):
    """Once the setup is read, a preregistration's run is refused in one line before anything rents for a part `--part`
    names that it lacks, a commit HEAD doesn't descend from (a child of HEAD, a parentless one or one the repository
    lacks) and a vast balance of 10 USD under its expected 50 USD, while HEAD's parent runs with no line. A run that
    went on would rent for a part it can't serve, run code older than its commit or off its history, or run out of
    credit mid-part, and a refused parent would hold a run to its exact commit."""
    git = ("git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    subprocess.run((*git, "commit", "-q", "--allow-empty", "-m", "head"), check=True)
    commit = subprocess.run((*git, *pinned), capture_output=True, text=True, check=True).stdout.strip()
    prereg = preregistered(tmp_path / "prereg", commit=commit, **changes)

    said = reproduce.refusal(asked_for(prereg, parts), SETUP) or ""

    assert said == line.format(p=prereg, c=commit, h=commit_of(None)[:12])


class Quiet(http.server.SimpleHTTPRequestHandler):
    """A file server that writes no log line, which would reach the run's captured lines."""

    @override
    def log_message(self, format: str, *args: object) -> None:
        return


@contextlib.contextmanager
def store_serving(folder: Path) -> Iterator[str]:
    """`folder` served over HTTP on this machine's loopback until the block ends, as the store a published record is
    fetched from; its URL."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def doubled(record: dict) -> None:
    """Every class's rates at p50 and p10 doubled."""
    for part in record["parts"].values():
        for row in part["report"]["classes"].values():
            row["summary"] |= {rate: row["summary"][rate] * 2 for rate in ("median_tok_s", "p10_tok_s")}


def lowered(record: dict) -> None:
    """Each request's full rounds F times 111 and its kept drafts K over j = 1 to K times 100 less 11 F, so every set
    of requests has E[C] (100 F + 100 K) / 111 F, 100/111 of the rerun's own, which then sits 11% above."""
    for part in record["parts"].values():
        for request in part["requests"]:
            kept = [100 * count for count in request["kept"]]
            request |= {"full": 111 * request["full"], "kept": [kept[0] - 11 * request["full"], *kept[1:]]}


def shared(record: dict) -> None:
    """Every measured part labelled a working check, as a ring with two stages in one cluster labels it."""
    for part in record["parts"].values():
        part["report"] |= {"label": "working check", "label_reasons": ["head and tail share one cluster (host 103)"]}


# why: a check part at temperature 0, then a part at temperature 1 drafting the drafter's top token, judged on its E[C]
JUDGED = [
    {"name": "check", "workload": "check", "temperature": 0.0, "check": True},
    {"name": "t1", "workload": "check", "temperature": 1.0, "drafting_rule": "point-mass"},
]


def publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    placement: Path,
    tail: Path,
    change: Callable[[dict], None] | None,
    classes: dict[str, str] | None = None,
) -> Path:
    """A preregistration's run of JUDGED, its requests of `classes` (`preregistered`), in `runs/r1`, its tail's home
    `tail` marked for that run alone so its parts are validations, as every record the release pins is (`pins`),
    pinning a commit no remote holds as MiMo's does, its record changed by `change` and pinned as qwen-check, with it
    and its workload in a store folder's `results/` by their SHA-256: that folder."""
    (tail / "validation").write_text("", encoding="utf-8")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    prereg = preregistered(tmp_path / "prereg", classes, parts=JUDGED, commit="9" * 40)
    reproduced(tmp_path, placement, "r1", prereg)
    (tail / "validation").unlink()
    record = json.loads((tmp_path / "runs" / "r1" / "record.json").read_bytes())
    if change is not None:
        change(record)
    data, results = json.dumps(record).encode(), tmp_path / "store" / "results"
    results.mkdir(parents=True)
    for served in (data, (prereg.parent / "check.jsonl").read_bytes()):
        (results / hashlib.sha256(served).hexdigest()).write_bytes(served)
    monkeypatch.setitem(pins.PUBLISHED, "qwen-check", pins.Pin(hashlib.sha256(data).hexdigest(), len(data)))
    return results.parent


# why: a dataset table ends at the next part's heading or line, the run's result, the final report or the judge's lines
ENDS = ("measure", "result", "compare", "class", "verdict")


def table(said: str, word: str, title: str) -> tuple[str, list[str]]:
    """The header and the rows of the dataset table under the line `word title: ...` in a run's lines `said`, up to the
    next part's heading or line, the run's result or the judge's lines; an empty header when no such table shows."""
    lines = said.splitlines()
    heading = f"{word:<8}{title}: "
    at = next((n for n, line in enumerate(lines[:-1]) if line.startswith(heading) and "dataset" in lines[n + 1]), None)
    if at is None:
        return "", []
    after = itertools.takewhile(lambda line: not line.startswith(ENDS), lines[at + 2 :])
    return lines[at + 1], [
        line for line in after if line[:8].isspace() and line[8:24].strip() in DATASET_NAMES.values()
    ]


def expected_cells(said: str, word: str, title: str) -> list[str] | None:
    """The expected rate each row of the dataset table under `word title: ...` (`table`) shows, read under its
    header's `expected`, blank where it shows none; None when no such table shows or it has no expected column."""
    header, rows = table(said, word, title)
    if "expected" not in header:
        return None
    at = header.index("expected")
    return [row[at : at + len("expected")].strip() for row in rows]


def prompts_said(said: str, word: str, title: str) -> list[tuple[str, str]]:
    """Each row of the dataset table under `word title: ...` (`table`): its dataset and its prompts done of its
    total."""
    return [(row[8:24].strip(), row[24:34].strip()) for row in table(said, word, title)[1]]


# why: the published record's requests in three datasets, so a resumed part's own ring serves one whole while
# another still runs: gsm8k-04 and gsm8k-07 chat and writing, math500-00 and math500-01 code, math500-03 maths
SPLIT = {"gsm8k-04": "prose", "gsm8k-07": "prose", "math500-00": "novel code", "math500-01": "novel code"}


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-6")
@pytest.mark.usefixtures("repository")
@pytest.mark.parametrize(
    ("change", "marks", "parts", "expected"),
    [
        (None, {"validation": ""}, (), (0, "reproduced", [(0.0, "within 15%", 0.0)], ["9.2"])),
        (doubled, {"validation": ""}, (), (1, "not reproduced", [(0.0, "outside 15%", -0.5)], ["18.5"])),
        (lowered, {"validation": ""}, (), (1, "not reproduced", [(0.11, "within 15%", 0.0)], ["9.2"])),
        (
            None,
            {"validation": "", "fault": "special_token"},
            ("t1",),
            (1, "not reproduced", [(0.0, "within 15%", 0.0)], ["9.2"]),
        ),
        (None, {"validation": ""}, ("check",), (1, "inconclusive", [], None)),
        (None, {}, (), (1, "inconclusive", [(0.0, "working check", None)], [""])),
        (shared, {"validation": ""}, (), (1, "inconclusive", [(0.0, "working check", None)], None)),
    ],
    ids=[
        "the same",
        "its rates doubled",
        "its E[C] 11% under",
        "a special token",
        "the check part alone",
        "no gate",
        "ours a working check",
    ],
)
def test_a_rerun_of_a_published_record_is_judged_against_it(  # why: the fixtures and the table's four columns
    ring_of, tmp_path, monkeypatch, change, marks, parts, expected
):
    """A preregistration's run of JUDGED writes a record, which is published under the name qwen-check, changed as the
    case says, and rerun by name on fresh boxes. The rerun serves the same recorded requests on the same recorded
    rounds, so its E[C], its rates and its lap are the record's. Labelled a validation: unchanged, it reproduces, exit
    0; with the record's rates doubled its p50 sits 50% under ours projected onto its lap, outside 15%, exit 1; with
    the record's E[C] 100/111 of the rerun's in every resample, 11% under, exit 1; t1 alone with an output flagged for
    a special token, exit 1; the check part alone judges no class, inconclusive, exit 1. Unchanged on a ring with no
    gate, a working check, its rate isn't judged, inconclusive, exit 1, and so with ours a working check, which is no
    rate to judge against: neither record holds a projected rate's change. Each verdict is in the rerun's record, whose
    path is alone on stdout, and the rerun, which keeps its deadline, is warned that it ends there with a partial
    result. No table shows an expected rate while t1 runs; the final report's row of t1 expects the rate the judge
    projects: the record's p50 of 9.23 tok/s (the median of the five recorded rates), 18.45 with its rates doubled,
    blank on a working check's ring, and no row when ours is one. A verdict that ignored E[C], the rate or the outputs,
    took a working check's rate, as a verdict or as a change from it, or no class for a pass, an exit that ignored the
    verdict, or a warning to extend would fail one of them, and so would a row that expected a rate the judge doesn't
    project or one from the lap the placement measured, not the part's own."""
    net, placement, _, again = ring_of
    folder = publish(tmp_path, monkeypatch, placement, net.homes["b3"], change)
    again()
    for name, text in marks.items():
        (net.homes["b3"] / name).write_text(text, encoding="utf-8")

    with store_serving(folder) as store:
        asked = published.asked_of("qwen-check", store=store, parts=parts, seed_options=OPERATOR)
        ended, out, said, rerun = reproduced(tmp_path, placement, "r2", asked)

    status, verdict, classes, cells = expected
    assert (said.count("under an hour to the run's deadline; it ends there"), "extend --run-dir" in said) == (1, False)
    assert rerun.judged is not None
    found = [(row.change, row.rate, row.rate_change) for row in rerun.judged.classes]
    assert (ended, out, rerun.judged.verdict) == (status, f"{tmp_path / 'runs' / 'r2' / 'record.json'}\n", verdict)
    assert found == [(pytest.approx(change), rate, pytest.approx(moved)) for change, rate, moved in classes]
    tables = (expected_cells(said, "measure", "the benchmark"), expected_cells(said, "compare", "the benchmark"))
    assert tables == (None, cells)


# why: after a judged rerun the next run measures both parts on fresh boxes and names only its own attempt
FINISH = [{"hold": "t1 2"}, {}]
FRESH_R4 = (0, "reproduced", ["r4"], "measured")
SHORT_R3 = (1, None, ["r2", "r3"], "ended short")
CODE_RATE = [["code", "2", "of", "2", "9.2"]]


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-2")
@pytest.mark.usefixtures("repository")
@pytest.mark.parametrize(
    ("attempts", "expected", "comparison", "look"),
    [
        (
            ("t1 2", FINISH),
            [(0, "reproduced", ["r2", "r3"], "measured"), FRESH_R4],
            ([()], ["9.1", "9.2", "9.5"]),
            (CODE, CODE_RATE, 3),
        ),
        (
            ("t1 2 unfinished", FINISH),
            [(1, "inconclusive", ["r2", "r3"], "measured"), FRESH_R4],
            (
                [("run r2's ring: 127.0.0.1 is loopback, head, body-1 and tail share one cluster (host 103)",)],
                ["", "", ""],
            ),
            (CODE, CODE_RATE, 3),
        ),
        (("t1 3", [{"lose": "t1 1", "hold": "t1 1"}]), [SHORT_R3], ([], None), (CODE, CODE_RATE, 1)),
        (
            ("t1 3", [{"replay": "math500-00 math500-01", "lose": "t1 2", "hold": "t1 2"}]),
            [SHORT_R3],
            ([], None),
            (MATHS, [], 1),
        ),
        (
            ("t1 2", [{"twice": "math500-00 math500-01", "lose": "t1 3", "hold": "t1 3"}]),
            [SHORT_R3],
            ([], None),
            (MATHS, [], 2),
        ),
    ],
    ids=[
        "its result home",
        "lost before its result",
        "code-split-across-two-short-attempts",
        "a-held-code-request-replayed",
        "a-code-request-its-own-attempt-recorded-twice",
    ],
)
def test_a_rerun_after_a_judged_rerun_measures_on_a_ring_of_its_own(  # why: the fixtures and the table's columns
    ring_of, tmp_path, monkeypatch, attempts, expected, comparison, look
):
    """qwen-check, published from a run of JUDGED over SPLIT's three datasets, is rerun by name three times on fresh
    boxes labelled a validation, its looks every 0.05 s and its pulls every 0.1 s. r2's t1 holds after its two
    chat-and-writing requests until a look prints their row, then ends short, exit 1, unjudged, its result home or, as
    a ring lost before its end leaves it, none; the row stays in r2's lines. r3 builds on r2 and resumes t1 under the
    label of both rings that served it, holding after its two code requests until a look prints code's row, and no
    table shows an expected rate while t1 runs. With r2's result home both are validations, so t1's rate is judged on
    their pooled lap, the published one, and r3 reproduces, exit 0, its final report expecting each dataset's published
    p50, the median of its recorded rates: 9.05, 9.18 and 9.47 tok/s. Without it, r2's ring is labelled from its gate
    record and its plan, as its run labelled it: a working check, its stages on the loopback, so t1's rate isn't
    judged, its lines name r2's ring, r3 is inconclusive, exit 1, and its final report expects no rate. r4 builds on
    neither, since r3's verdict ended their line: it measures both parts afresh and reproduces, exit 0, its record
    holding its own attempt alone. A run that held a finished dataset's row until its part's end would lose it from r2
    and keep it from r3's look; one that labelled every resumed part a working check would fail the first row, one that
    labelled it by its last ring or took a ring without its result for a validation the second. One that built on the
    newest record without a verdict would resume r2's stale t1 at every rerun and never reproduce, and one that built
    on r3 would judge r3's parts again with nothing rented; either record would hold attempts not its own. When r2
    serves the first code prompt and r3 the second before losing its ring, r3 prints their combined 9.2 tok/s row
    live and retains it once in its log. A look counting only r3's prompts would miss its 2-of-2 row. When r3
    replays the first code prompt and serves maths, only maths is new. Code stays unfinished through teardown. When
    r2 holds chat and writing alone and r3 records the first code prompt twice, in the second's place, beside maths,
    code stays 1 of 2 through teardown and the attempt records two new requests; a look or a count that took both
    copies would print code finished with its second prompt never served."""
    net, placement, _, again = ring_of
    tail = net.homes["b3"]
    folder = publish(tmp_path, monkeypatch, placement, tail, None, SPLIT)
    seen: list[tuple[int, str | None, list[str], str]] = []
    runs: dict[str, tuple[Record, str]] = {}
    looked: list[bool] = []
    last_look, code_rows, new_requests = look
    why, cells = comparison

    def look_mid_part() -> None:
        for run_id, (dataset, done) in (("r2", CHAT), ("r3", last_look)):
            end = time.monotonic() + 120
            while not (tail / "held").exists() and time.monotonic() < end:
                time.sleep(0.05)
            (tail / "held").unlink(missing_ok=True)
            row, log = f"{dataset:<16}  {done:>8}", tmp_path / "runs" / run_id / "lines.log"
            end = time.monotonic() + 20
            while row not in log.read_text(encoding="utf-8").partition("benchmark: ")[2] and time.monotonic() < end:
                time.sleep(0.05)
            looked.append(row in log.read_text(encoding="utf-8").partition("benchmark: ")[2])
            (tail / "go").touch()

    helper = threading.Thread(target=look_mid_part)
    helper.start()
    with store_serving(folder) as store:
        asked = published.asked_of("qwen-check", store=store, seed_options=OPERATOR)
        lost, later = attempts
        for number, marks in enumerate(({"lose": lost, "hold": "t1 2"}, *later), 2):
            run_id = f"r{number}"
            again()
            (tail / "go").unlink(missing_ok=True)
            (tail / "validation").write_text("", encoding="utf-8")
            for mark, text in marks.items():
                (tail / mark).write_text(text, encoding="utf-8")
            paced = replace(REACH, pulling=Pulling(every_s=0.1))
            ended, _, said, rerun = reproduced(tmp_path, placement, run_id, asked, look_s=0.05, reach=paced)
            verdict = None if rerun.judged is None else rerun.judged.verdict
            seen.append((ended, verdict, [attempt.run_id for attempt in rerun.attempts], rerun.parts["t1"].status))
            runs[run_id] = (rerun, said)
    helper.join()

    r3, said = runs["r3"]
    log = (tmp_path / "runs" / "r3" / "lines.log").read_text(encoding="utf-8")
    code = [row.split()[:5] for row in table(log, "measure", "the benchmark")[1] if row.lstrip().startswith("code")]
    classes = r3.judged.classes if r3.judged is not None else ()
    assert seen == [(1, None, ["r2"], "ended short"), *expected]
    assert (code, r3.parts["t1"].served[-1].recorded) == (code_rows, new_requests)
    assert {row.working for row in classes if row.part == "t1"} == set(why)
    assert all(reason in said for reasons in why for reason in reasons)
    r2_rows = prompts_said(runs["r2"][1], "measure", "the benchmark")
    tables = (expected_cells(said, "measure", "the benchmark"), expected_cells(said, "compare", "the benchmark"))
    assert (r2_rows, looked, tables) == ([("chat and writing", "2 of 2")], [True, True], (None, cells))


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-4")
@pytest.mark.usefixtures("repository")
def test_a_rerun_while_an_earlier_run_still_holds_a_box_is_refused_naming_its_down(ring_of, tmp_path):
    """vast fails every destroy of b2, so the run of t0 ends exit 3 with b2 kept, its command gone and its lock let go.
    The same command again, on fresh boxes, is refused before anything rents, exit 2, in one line naming the earlier
    run, the one box it still holds and the `down` that ends it, and makes no placement, and so is its dry run, which
    would otherwise name a command its run refuses. So is a rerun once a newer
    record of the preregistration that holds no box sits beside r1, as a build before this check could leave: every
    earlier run is checked, not only the newest. A rerun that judged the earlier run by its command's lock, or the
    newest run alone, would rent a fresh ring and measure t1 while b2 bills to its guard, with no line naming it."""
    _, placement, vast, again = ring_of
    rows = vast / "instances.json"
    rows.write_text(json.dumps([row | {"destroy_fails": row["id"] == 7002} for row in json.loads(rows.read_text())]))
    prereg = preregistered(tmp_path / "prereg")

    first, _, _, kept = reproduced(tmp_path, placement, "r1", prereg, parts=("t0",))
    dry = reproduce_plan.dry_run(asked_for(prereg, ("t0",)), SETUP, root=tmp_path / "runs")
    again()
    second, _, said = reproduce_in(tmp_path, placement, "r2", prereg)
    later = (datetime.now(UTC) + timedelta(hours=1)).isoformat(timespec="seconds")
    newer = msgspec.structs.replace(kept.attempts[-1], run_id="r2", started_utc=later)
    write_record(tmp_path / "runs" / "r2", msgspec.structs.replace(kept, attempts=(*kept.attempts, newer)))
    third, _, said_again = reproduce_in(tmp_path, placement, "r3", prereg)

    line = f"refused: the run r1 of {prereg} still holds 1 box; end it with {command()} down r1, then rerun"
    placed = [(tmp_path / "runs" / run / PLACE).exists() for run in ("r2", "r3")]
    assert (first, second, third, said.splitlines(), said_again.splitlines(), placed, dry) == (
        3,
        2,
        2,
        [line],
        [line],
        [False, False],
        ([("", line)], 2),
    )
