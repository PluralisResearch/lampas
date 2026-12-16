"""The benchmark driver serves a workload on a cross-box ring and records every request (BENCH-4), in process or
through the coordinator's OpenAI endpoint (BENCH-13), whose rendering must match the workload's ids (RENDER-2), its
identity check holds at the greedy setting (IDENTITY-2), each stage starts with the decode keep-warm its line names
(BENCH-19), and the launcher's driver replays every stage of its recorded runs on its own box (REPLAY-4); `up`'s
serving driver, on the same ring, answers on the endpoint it writes (UP-12).

The driver runs as the operator runs it, `pluralis.testing.bench.main` with its command line, on the tail's "box" (this
process), and asks for the head and the body through its plan's mailbox, which the laptop's launcher
(`pluralis.cli.launcher`) answers from a thread of this process, starting each stage over ssh through the test kit's
stand-ins with a key the driver never sees, as the CLI does on rented boxes. The workload is written in the previous
harness's format, with fields the driver does not read, and the plan in the plan file's format. The reference for every
request's tokens is the one-process ring serving the same request. Nothing of ours is faked.
"""

import asyncio
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import pytest
from msgspec import structs

from pluralis.cli import bench_results, part_pull, part_resume, ring_part, stage_records
from pluralis.cli.blocks import Arm, plan_blocks
from pluralis.cli.box import KEY_FILE, Box
from pluralis.cli.deadline import Deadline
from pluralis.cli.launcher import Launcher, PlannedTail, answering, seats_of
from pluralis.cli.plan import read_plan
from pluralis.cli.provision import keypair
from pluralis.cli.remote import RECORD, SCRIPT_FILE
from pluralis.cli.ring_args import parse_session_arguments
from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, QWEN_TINY, RingModel
from pluralis.cli.ring_setup import driver_script, with_gate
from pluralis.cli.stage_records import SAMPLES_FILE
from pluralis.cli.workload import WorkloadRequest, read_workload
from pluralis.contracts.profile import DraftingRule
from pluralis.engine.coordinator.endpoint import Request
from pluralis.engine.executor import TeacherPath, token_digest
from pluralis.engine.frames.payloads import INDEX_FILE, PAYLOADS_DIR
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.plugins.qwen3_5.config import CHUNK_TILE
from pluralis.engine.plugins.qwen3_5.config import TINY as QWEN_TINY_CONFIG
from pluralis.engine.stage.teacher_rows import PATH_CODES
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE
from pluralis.testing import bench, ring_replay, ssh_stand_in, teacher_pass
from pluralis.testing.bench_client import RenderMismatchError
from pluralis.testing.box_samples import Ended
from pluralis.testing.late_checkout import LATE_S, late_checkout
from pluralis.testing.manifests import profile
from pluralis.testing.ring import Outcome, Ring, one_process_ring, outcome
from pluralis.testing.stage_process import LOCALHOST
from pluralis.testing.teacher import Continuation, read_rows

CHECKOUT = Path(__file__).resolve().parents[2]
# why: two classes of two requests, prompts inside one 16-position chunk and across three, so each class has a
# median and the result names both
PROMPTS = (("prose", 5), ("reasoning", 17), ("prose", 33), ("reasoning", 9))
NEW_TOKENS = 16
# units: positions, the ring lane's prefill chunk for the tiny V4, its profile's own
V4_CHUNK = profile().prefill_chunk_positions
SEED = 20261030
# units: ms of median connect round trip, a seed's bar under the decided 15 ms mean and 25 ms ceiling
STRICTER = {"mean_ms": 10.0, "ceiling_ms": 20.0}


def write_workload(path: Path, vocab_size: int = TINY.vocab_size) -> Path:
    """Four requests in the previous harness's format, with its fields the driver leaves unread, their prompts drawn
    from a vocabulary of `vocab_size` tokens."""
    generator = np.random.default_rng(SEED)
    lines = [
        {
            "order": index,
            "id": f"set-{index:02d}",
            "occurrence": 0,
            "dataset": "set",
            "class": label,
            "gates_label": label,
            "block": 0,
            "panel": True,
            "max_new": NEW_TOKENS,
            "temp": 1.0,
            "top_p": 1.0,
            "seed": SEED + index,
            "thinking": True,
            "prompt_text": "unread",
            "prompt_ids": [int(token) for token in generator.integers(0, vocab_size, size=length)],
        }
        for index, (label, length) in enumerate(PROMPTS)
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


def write_plan(
    tmp_path: Path,
    model: RingModel = DEEPSEEK_V4_TINY,
    chunk: int = V4_CHUNK,
    name: str = "plan.json",
    body_checkout: Path = CHECKOUT,
) -> Path:
    """`model`'s ring at the prefill chunk `chunk`: the head and the body on "boxes" that are folders here, which the
    driver asks for through the mailbox, the body's stage started from `body_checkout`, and the tail on localhost."""

    def stage(role: str) -> dict[str, object]:
        return {
            "checkout": str(body_checkout if role == "body" else CHECKOUT),
            "record_dir": str(tmp_path / "boxes" / role),
            "bind": LOCALHOST,
        }

    plan = {
        "model_id": model.model_id,
        "layers": model.layers,
        "partition": [list(cut) for cut in model.partition],
        "prefill_chunk_positions": chunk,
        "mailbox": str(tmp_path / "mailbox"),
        "stages": [stage("head"), stage("body")],
        "tail": {"bind": LOCALHOST},
    }
    path = tmp_path / name
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


@pytest.fixture
def setup(tmp_path, monkeypatch, request) -> Iterator[tuple[Path, Path]]:
    """The stand-ins first on PATH, each box's own key pair in a folder of its own under `keys`, which its stand-in
    host alone takes, the workload and the plan, the body's stage reading its manifest the seconds a test's parameter
    gives late (`late_checkout`), and the laptop's launcher answering the plan's mailbox for the test's life, its
    folder `launcher`; the workload's and the plan's paths. A launcher that reached a box over another box's key, or a
    driver on the tail that reached a stage's box at all, fails at that call as a box's sshd refuses it."""
    boxes = {role: tmp_path / "keys" / role for role in ("head", "body", "tail")}
    for role, folder in boxes.items():
        folder.mkdir(parents=True)
        keypair(folder, f"erfan-ring-test-{role}")
    stand_ins = ssh_stand_in.install(
        tmp_path / "bin", keys={f"{role}.box": folder / KEY_FILE for role, folder in boxes.items()}
    )
    monkeypatch.setenv("PATH", f"{stand_ins}{os.pathsep}{os.environ['PATH']}")
    body = late_checkout(tmp_path / "late", CHECKOUT, getattr(request, "param", 0.0))
    workload, plan = write_workload(tmp_path / "workload.jsonl"), write_plan(tmp_path, body_checkout=body)
    ring_plan = read_plan(plan)
    *_, (tail_id, _, _) = ring_plan.partition
    launcher = Launcher(
        tail=Box(host="tail.box", port=22, run_dir=boxes["tail"]),
        mailbox=str(ring_plan.mailbox),
        seats=seats_of(
            ring_plan, [Box(host=f"{role}.box", port=22, run_dir=boxes[role]) for role in ("head", "body")]
        ),
        planned=PlannedTail(node_id=tail_id, advertise=None),
        run_dir=tmp_path / "launcher",
        deadline=Deadline.after(1.0),
    )
    with answering(launcher, every_s=0.2) as answers:
        yield workload, plan
    answers.result()


def reference_request(line: WorkloadRequest) -> Request:
    """The request a workload line asks for at its own sampling, built here from its fields rather than by the
    driver's `bench.request_of`, ending at the tiny V4's end-of-sequence ids."""
    return Request(
        prompt=line.prompt_ids,
        max_new_tokens=line.max_new,
        stop_token_ids=TINY.eos_token_ids,
        seed=line.seed,
        temperature=line.temp,
        top_p=line.top_p,
    )


async def reference_tokens(ring: Ring, workload: Path) -> list[tuple[int, ...]]:
    async with ring:
        return [
            (await outcome(ring.endpoint.submit(reference_request(line)))).tokens for line in read_workload(workload)
        ]


def lines(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]


# why: a user turn inside one 16-position chunk and one across three
TEXTS = ("hi", "a prompt long enough to cross two chunks")


def toy_prompt(text: str) -> list[int]:
    """The ids the tiny V4's chat text renders one user turn of `text` to, worked out by hand from its layout
    (RENDER-1): BOS at 0, User at 2, byte b at 7 + b, then Assistant at 3 and <think> at 4."""
    return [0, 2, *(7 + byte for byte in text.encode()), 3, 4]


def write_text_workload(path: Path, prompts: Sequence[list[int]]) -> Path:
    """A request for each of TEXTS in the previous harness's format, with its text and the ids `prompts` gives it."""
    lines = [
        {
            "id": f"text-{index:02d}",
            "gates_label": "prose",
            "panel": True,
            "max_new": NEW_TOKENS,
            "temp": 1.0,
            "top_p": 1.0,
            "seed": SEED + index,
            "prompt_text": text,
            "prompt_ids": ids,
        }
        for index, (text, ids) in enumerate(zip(TEXTS, prompts, strict=True))
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


async def alone(ring: Ring, requests: Sequence[Request]) -> list[Outcome]:
    async with ring:
        return [await outcome(ring.endpoint.submit(request)) for request in requests]


def served(
    folder: Path, workload: list[WorkloadRequest], settings: bench.Settings
) -> list[bench_results.RequestRecord]:
    """The workload served by the driver on a one-process ring of the tiny V4 at K = 3, greedy when `settings` is,
    with its endpoint when `settings` sends through it; the ring records in `folder`, and the requests' lines go to
    `folder / requests.jsonl`."""
    execution = profile(draft_length=3, test_ring_greedy=settings.greedy)
    ring = one_process_ring(execution, folder, api=settings.endpoint)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "requests.jsonl").open("w", encoding="utf-8") as out:
        return asyncio.run(bench.serve(ring, workload, settings, out, folder))


def write_gate(folder: Path) -> Path:
    """A placement's folder in `folder` holding the gate the launcher runs before the driver: every hop of the three
    healthy at 2.5 ms, under a seed's bar stricter than the decided one, STRICTER."""
    hops = [
        {
            "src": a,
            "dst": b,
            "refused": None,
            "connects": 8,
            "failed": 0,
            "slow": 0,
            "median_ms": 2.5,
            "qualified_ms": 2.5,
            "healthy": True,
        }
        for a, b in (("head", "body"), ("body", "tail"), ("tail", "head"))
    ]
    gate = {"inputs": {}, "utc": "2026-11-04T00:00:00+00:00", "hops": hops, "passed": True, "bar": STRICTER}
    (folder / "gates").mkdir(parents=True)
    (folder / "gates" / "20261104T000000000000Z.json").write_text(json.dumps(gate), encoding="utf-8")
    return folder


@pytest.mark.slow
@pytest.mark.assertion("BENCH-4")
@pytest.mark.parametrize("setup", [LATE_S], indirect=True, ids=["a-body-built-past-the-link-open-wait"])
def test_the_driver_records_every_request_of_a_workload_served_by_a_cross_box_ring(tmp_path, setup):
    """Four requests of two classes, served at K = 3 with frame digests and profiled on a ring whose body is built past
    the link-open wait after its neighbours, each record the one-process ring's tokens and a committed count equal to
    them, a first and last delivery in order and its decode rounds; the result summarises each class and all four,
    every hop is whole, the head's record folder on its box is named by the run's own id, the laptop started the head
    and the body over keys the driver's plan never names, the coordinator admits every request with the model's own
    end-of-sequence ids, and every stage emits its frame timings and ends them with none lost, the reference requests
    built apart from the driver's. A driver that drops or reorders requests, misattributes a round to another session,
    mislabels a class, misses a changed frame, names a box's record folder by the run folder's name alone, which
    another run can share, serves past the model's end of sequence, starts a stage without the profile, or lets a stage
    open its links before every stage is built, fails."""
    workload, plan = setup
    expected = asyncio.run(reference_tokens(one_process_ring(profile(draft_length=3), tmp_path / "ref"), workload))
    out = tmp_path / "run"
    command = ["run", "--plan", str(plan), "--workload", str(workload), "--out", str(out), "--draft-length", "3"]
    status = bench.main([*command, "--frame-digests", "--profile"])
    served = lines(out)
    result = json.loads((out / "result.json").read_text())
    tail_events = out / bench_results.RING_DIR / result["manifest"]["stages"][-1] / EVENTS_FILE
    events = [json.loads(line) for line in tail_events.read_text().splitlines()]
    admitted = EventName.SESSION_REQUEST_ADMITTED.value
    assert status == 0
    assert [tuple(line["tokens"]) for line in served] == expected
    assert [line["committed"] for line in served] == [len(tokens) for tokens in expected]
    assert all(line["t_first_s"] < line["t_last_s"] and line["rounds"] for line in served)
    assert {label: summary["requests"] for label, summary in result["classes"].items()} == {
        "prose": 2,
        "reasoning": 2,
        "all": 4,
    }
    assert [hop["whole"] for hop in result["hops"]] == [True, True, True]
    assert (tmp_path / "boxes" / "head" / result["run_id"]).is_dir()
    launched = tmp_path / "launcher" / "stages" / result["run_id"]
    assert [(launched / stage / SCRIPT_FILE).is_file() for stage in result["manifest"]["stages"][:-1]] == [True, True]
    assert result["settings"]["stop_token_ids"] == list(TINY.eos_token_ids)
    stops = [event["stop_count"] for event in events if event["event_name"] == admitted]
    assert stops == [len(TINY.eos_token_ids)] * 4
    *before, tail = (out / bench_results.RING_DIR / stage for stage in result["manifest"]["stages"])
    for folder in (*(stage / RECORD for stage in before), tail):
        record = [json.loads(line) for line in (folder / EVENTS_FILE).read_text().splitlines()]
        names = [event["event_name"] for event in record]
        ended = [event["lost_count"] for event in record if event["event_name"] == EventName.STAGE_FRAME_TIMINGS_ENDED]
        assert EventName.STAGE_FRAME_TIMING.value in names
        assert ended == [0]


@pytest.mark.slow
@pytest.mark.assertion("BENCH-14")
def test_a_production_run_starts_every_stage_without_test_ring_consent_and_serves_its_workload(tmp_path, setup):
    """One request served at K = 3 with `--production`: exit 0, its record written, the script that started each
    stage before the tail on its box holds no `--test-ring`, and each stage's records, the two copied back from their
    boxes and the tail's own, hold its box's samples, ended on TERM as the stage ended. A production run whose stages
    still consented to a test ring would time the speed track on stages that take a greedy manifest, payloads and
    forced rows; a stage whose box was never sampled, or whose sampler outlived it, would leave no samples home."""
    workload, plan = setup
    out = tmp_path / "run"
    command = ["run", "--plan", str(plan), "--workload", str(workload), "--out", str(out), "--draft-length", "3"]

    status = bench.main([*command, "--max-new-tokens", "4", "--limit", "1", "--production"])
    result = json.loads((out / "result.json").read_text())
    *before, tail = result["manifest"]["stages"]
    scripts = [tmp_path / "launcher" / "stages" / result["run_id"] / stage / SCRIPT_FILE for stage in before]
    started = ["--test-ring" in script.read_text() for script in scripts]
    folders = [
        *(out / bench_results.RING_DIR / stage / RECORD for stage in before),
        out / bench_results.RING_DIR / tail,
    ]
    ended = [(folder / SAMPLES_FILE).read_bytes().splitlines()[-1] for folder in folders]

    assert (status, len(lines(out)), started) == (0, 1, [False, False])
    assert [msgspec.json.decode(line, type=Ended).why for line in ended] == ["TERM"] * 3


@pytest.mark.slow
@pytest.mark.assertion("BENCH-19")
@pytest.mark.parametrize(
    ("switch", "started"),
    [("--decode-keep-warm", [True] * 3), ("--no-decode-keep-warm", [False] * 3)],
    ids=["on", "off"],
)
def test_each_stage_starts_with_the_decode_keep_warm_the_drivers_line_names(tmp_path, setup, switch, started):
    """One request served at K = 3 over TLS with --decode-keep-warm, and with --no-decode-keep-warm: exit 0, and the
    result lists the head's, the body's and the tail's keep-warm, on and off, as each stage's transport.endpoint.bound
    reads it from the endpoint it bound. A switch lost on its way from the driver's line to any stage's endpoint (the
    start ask, the launcher's engine command, the tail's own transport, the bridge's bind), a swapped sense, or a
    misread event, fails."""
    workload, plan = setup
    out = tmp_path / "run"
    command = ["run", "--plan", str(plan), "--workload", str(workload), "--out", str(out), "--draft-length", "3"]

    status = bench.main([*command, "--max-new-tokens", "4", "--limit", "1", switch])
    result = json.loads((out / "result.json").read_text())

    assert (status, result["decode_keep_warm"]) == (0, started)


@pytest.mark.assertion("BENCH-4")
def test_each_record_keeps_the_sampling_the_coordinator_admitted_not_the_values_asked(tmp_path, setup):
    """The four requests asked at temperature 0.0014 and top-p 0.0014, which the endpoint rounds to the nearest
    thousandth, are each recorded at 0.001 and 0.001, the values the coordinator admitted and served. A record of the
    values asked would have the identity check compare settings no session served."""
    workload, _ = setup
    settings = bench.Settings(draft_length=3, temperature=0.0014, top_p=0.0014, max_new_tokens=None)
    ring = one_process_ring(profile(draft_length=3), tmp_path / "ring")
    with (tmp_path / "requests.jsonl").open("w", encoding="utf-8") as out:
        records = asyncio.run(bench.serve(ring, read_workload(workload), settings, out, tmp_path / "ring"))
    assert [(record.temperature, record.top_p) for record in records] == [(0.001, 0.001)] * 4


# why: two continuations of 10 tokens after prompts of 5 and 17, so on the prefill path one prompt and its
# continuation fill one 16-position chunk and the other's cross two
FORCED_LENGTH = 10
# why: K = 2, not the ring lane's profile's 3, so a driver that drops --draft-length serves the default and fails;
# the tiny V4's drafter block holds 5, so no K above it serves
FORCED_K = 2


def write_continuations(path: Path) -> tuple[Continuation, ...]:
    """A reference run's continuations file for two prompts of PROMPTS, each continuation drawn at random."""
    generator = np.random.default_rng(SEED)
    lines = tuple(
        Continuation(
            id=f"set-{index:02d}",
            occurrence=0,
            gates_label=label,
            prompt_ids=tuple(int(token) for token in generator.integers(0, TINY.vocab_size, size=length)),
            continuation=tuple(int(token) for token in generator.integers(0, TINY.vocab_size, size=FORCED_LENGTH)),
            temperature=0.0,
            seed=SEED,
        )
        for index, (label, length) in enumerate(PROMPTS[:2])
    )
    path.write_bytes(b"".join(msgspec.json.encode(line) + b"\n" for line in lines))
    return lines


@pytest.mark.slow
@pytest.mark.assertion("TEACHER-4")
@pytest.mark.parametrize(
    ("path", "streamed", "rounds"),
    [
        # why: after the chunk that ends the prompt commits the first token, K = 2's rounds commit the other 9, 3 each
        (TeacherPath.VERIFY, FORCED_LENGTH, [[2, 2, 3], [2, 2, 3], [2, 2, 3]]),
        (TeacherPath.PREFILL, 1, []),
    ],
    ids=["verify", "prefill"],
)
def test_the_driver_forces_each_continuation_of_a_reference_and_keeps_every_row(
    tmp_path, setup, path, streamed, rounds
):
    """Two continuations of a reference's file forced at K = 2 through a cross-box ring by the teacher-forced pass's
    driver: each record streams the continuation's tokens (on the prefill path its last, the rest prefilled), the
    tail's rows file holds the 10 rows of each, under its prompt's and continuation's digests and the path asked for,
    at positions m - 1 to m + L - 2, the verify path's rounds keep K = 2 drafts, and the result names the file whole. A
    driver that served the line's own sampling, ended at a stop token, dropped a continuation, forced another path or
    served the profile's default K fails."""
    _, plan = setup
    references = write_continuations(tmp_path / "continuations.jsonl")
    out = tmp_path / "run"
    command = ["--plan", str(plan), "--continuations", str(tmp_path / "continuations.jsonl"), "--out", str(out)]

    status = teacher_pass.main([*command, "--path", path.value, "--draft-length", str(FORCED_K)])

    result = json.loads((out / "result.json").read_text())
    table = read_rows(Path(result["teacher_rows"]["file"])).table
    keys = zip(map(bytes, table["prompt"]), map(bytes, table["continuation"]), table["position"].tolist(), strict=True)
    expected = [
        (token_digest(line.prompt_ids), token_digest(line.continuation), position)
        for line in references
        for position in range(len(line.prompt_ids) - 1, len(line.prompt_ids) + FORCED_LENGTH - 1)
    ]
    assert status == 0
    served = lines(out)
    assert [tuple(record["tokens"]) for record in served] == [line.continuation[-streamed:] for line in references]
    assert [record["rounds"] for record in served] == [rounds] * len(references)
    assert list(keys) == expected
    assert set(table["path"].tolist()) == {PATH_CODES[path]}
    assert result["teacher_rows"]["whole"]


@pytest.mark.slow
@pytest.mark.assertion("IDENTITY-2")
def test_at_the_greedy_setting_drafting_on_and_off_commit_the_same_tokens_on_a_cross_box_ring(tmp_path, setup):
    """The four requests served with --greedy at K = 3 and at K = 0, on a greedy test ring whose remote stages consent
    to it, are each admitted at temperature 0 with the profile's top-p of 1 and commit the same tokens, request by
    request, and the drafting run drafted; the identity check passes. A greedy setting that leaves the sampler
    stochastic, as top-p 0.001 does on a flat row, a remote stage that refuses the greedy manifest, a verify row that
    differs from the decode row, or a drafter whose kept draft is not the target's argmax fails."""
    workload, plan = setup
    runs = {}
    for name, k in (("on", "3"), ("off", "0")):
        runs[name] = tmp_path / name
        command = ["run", "--plan", str(plan), "--workload", str(workload), "--out", str(runs[name])]
        assert bench.main([*command, "--draft-length", k, "--greedy", "--panel"]) == 0
    status = bench.main(["identity", "--on", str(runs["on"]), "--off", str(runs["off"])])
    report = json.loads((runs["on"] / "identity.json").read_text())
    admitted = {(line["temperature"], line["top_p"]) for run in runs.values() for line in lines(run)}
    assert (status, report["identical"], report["compared"], report["refusals"]) == (0, 4, 4, [])
    assert admitted == {(0.0, 1.0)}


@pytest.mark.slow
@pytest.mark.assertion("BENCH-4")
def test_the_driver_serves_a_tiny_qwen_plan_at_the_prefill_chunk_its_plugin_takes(tmp_path, setup):
    """The tiny Qwen's plan, its prefill chunk one tile of Qwen's chunk form, serves the four requests through the
    driver's entry point and exits 0. A driver that built the V4 profile's 16-position chunk for every model would
    have the Qwen plugin refuse the ring before it served a request."""
    workload = write_workload(tmp_path / "qwen-workload.jsonl", vocab_size=QWEN_TINY_CONFIG.vocab_size)
    plan = write_plan(tmp_path, model=QWEN_TINY, chunk=CHUNK_TILE, name="qwen-plan.json")
    out = tmp_path / "qwen-run"
    command = ["run", "--plan", str(plan), "--workload", str(workload), "--out", str(out), "--draft-length", "3"]

    status = bench.main(command)

    assert (status, len(lines(out))) == (0, 4)


@pytest.mark.slow
@pytest.mark.assertion("RINGRUN-7")
def test_the_launchers_driver_serves_its_workload_drafting_and_plain_on_the_same_requests(tmp_path, setup):
    """The launcher's driver script's rate runs, run as the tail's box runs them and without the checks the replay test
    covers, serve the four requests at K = 3 and at K = 0, both at the workload's temperature 1, top-p 1 and the run's
    8 tokens, and exit 0. A driver that leaves the plain run out, or serves it greedy, drafting or at another limit,
    leaves a drafting rate with no paired plain rate."""
    workload, plan = setup
    home = tmp_path / "home"
    (home / "ring" / "out").mkdir(parents=True)
    (home / "work").symlink_to(CHECKOUT)
    shutil.copy(plan, home / "ring" / "plan.json")
    shutil.copy(workload, home / "ring" / "workload.jsonl")
    script = with_gate(driver_script(3, 8, checks_only=False, checks=False), write_gate(tmp_path / "place"))

    done = subprocess.run(["bash", "-c", script], env={**os.environ, "HOME": str(home)}, timeout=900, check=False)

    out = home / "ring" / "out"
    asked = {
        arm: [(r["id"], r["max_new_tokens"], r["temperature"], r["top_p"]) for r in lines(out / arm)]
        for arm in ("main", "plain")
    }
    drafts = [json.loads((out / arm / "result.json").read_text())["settings"]["draft_length"] for arm in asked]
    expected = [("set-00", 8, 1.0, 1.0), ("set-01", 8, 1.0, 1.0), ("set-02", 8, 1.0, 1.0), ("set-03", 8, 1.0, 1.0)]
    assert (done.returncode, drafts) == (0, [3, 0])
    assert asked == {"main": expected, "plain": expected}


@pytest.mark.slow
@pytest.mark.assertion("BENCH-9")
@pytest.mark.assertion("BENCH-11")
def test_the_launchers_driver_serves_a_paired_plan_block_by_block_in_its_order_and_compares_it(tmp_path, setup):
    """The launcher's driver's rate runs with a two-block plan whose arm a drafts sampled and arm b point mass, both at
    K = 3, run as the tail's box runs them and without the checks the replay test covers, serve block 1's two prompts
    under a then b and block 2's under b then a, each run started after the one before it; every record names its arm,
    its block and the drafting rule its admission gave, each run is a working check, its ring on loopback and its
    gate's hops within the seed's stricter bar, which its result names, and the comparison is written for arm b against
    the control a. A driver that runs the arms in one order every block, serves an arm by another rule, or leaves the
    comparison out reads drift or the wrong law as the arm's effect, and a result that names no bar, or the decided
    one, reads its rate as held to another bar than its gate's."""
    workload, plan = setup
    home = tmp_path / "home"
    (home / "ring" / "out").mkdir(parents=True)
    (home / "work").symlink_to(CHECKOUT)
    shutil.copy(plan, home / "ring" / "plan.json")
    shutil.copy(workload, home / "ring" / "workload.jsonl")
    arms = (Arm(name="a", draft_length=3), Arm(name="b", draft_length=3, drafting_rule=DraftingRule.POINT_MASS))
    blocks = plan_blocks(read_workload(workload), arms, control="a", count=2, why="test")
    (tmp_path / "blocks.json").write_bytes(msgspec.json.encode(blocks))
    script = with_gate(
        driver_script(3, 8, tmp_path / "blocks.json", checks_only=False, checks=False), write_gate(tmp_path / "place")
    )

    done = subprocess.run(["bash", "-c", script], env={**os.environ, "HOME": str(home)}, timeout=1200, check=False)

    out = home / "ring" / "out"
    runs = ["b1-a", "b1-b", "b2-b", "b2-a"]
    results = {run: json.loads((out / run / "result.json").read_text()) for run in runs}
    named = {run: {(r["arm"], r["block"], r["drafting_rule"]) for r in lines(out / run)} for run in runs}
    compared = json.loads((out / "compare.json").read_text())
    assert done.returncode == 0
    assert sorted(runs, key=lambda run: results[run]["started_utc"]) == runs
    assert named == {
        "b1-a": {("a", 1, "sampled")},
        "b1-b": {("b", 1, "point_mass")},
        "b2-b": {("b", 2, "point_mass")},
        "b2-a": {("a", 2, "sampled")},
    }
    assert [(result["label"], result["bar"]) for result in results.values()] == [("working check", STRICTER)] * 4
    assert (compared["control"], set(compared["arms"])) == ("a", {"b"})


@pytest.mark.slow
@pytest.mark.assertion("BENCH-9")
@pytest.mark.parametrize(("arm", "draft_length"), [("k3", 3), ("k0", 0)], ids=["the-drafting-arm", "the-plain-arm"])
def test_a_sessions_part_serves_one_arm_of_a_paired_block_at_that_arms_k(tmp_path, setup, arm, draft_length):
    """Block 1 of a two-block plan whose arm k3 drafts at K = 3 and k0 at K = 0, asked as one `ring-run part` of a
    session at K = 3, its script run as the tail's box runs it from the inputs the part sends, the laptop's copies
    gone: it exits 0 having served block 1's two prompts, set-00 and set-01, and only them, at the arm's K, every
    record naming the arm and block 1. A part that served the session's K, or the whole workload, would pair the
    drafting arm with itself or with other prompts, and one that left the plan behind would fail on the tail after its
    gate."""
    workload, plan = setup
    home = tmp_path / "home"
    (home / "ring" / "out").mkdir(parents=True)
    (home / "work").symlink_to(CHECKOUT)
    shutil.copy(plan, home / "ring" / "plan.json")
    arms = (Arm(name="k3", draft_length=3), Arm(name="k0", draft_length=0))
    laptop = tmp_path / "laptop"
    laptop.mkdir()
    paired, asked_workload = laptop / "blocks.json", shutil.copy(workload, laptop / "workload.jsonl")
    paired.write_bytes(msgspec.json.encode(plan_blocks(read_workload(workload), arms, control="k3", count=2, why="t")))
    asked = ["--name", f"b1-{arm}", "--workload", str(asked_workload), "--max-new-tokens", "8"]
    words = ["part", "--place-dir", str(tmp_path), "--run-dir", str(tmp_path), *asked]
    args = parse_session_arguments([*words, "--blocks", str(paired), "--block", "1", "--arm", arm])
    part = ring_part.part_of(args, ring_part.Session(draft_length=3, commit="c0ffee"), tmp_path)
    sent = home / ring_part.PARTS / part.name
    sent.mkdir(parents=True)
    gate = next((write_gate(tmp_path / "place") / "gates").glob("*.json"))
    for name, local in {"hops.json": gate, **part.inputs}.items():
        shutil.copy(local, sent / name)
    shutil.rmtree(laptop)

    done = subprocess.run(["bash", "-c", part.script], env={**os.environ, "HOME": str(home)}, timeout=900, check=False)

    out = home / "ring" / "out" / part.name / "main"
    result = json.loads((out / "result.json").read_text())
    assert (done.returncode, result["settings"]["draft_length"]) == (0, draft_length)
    assert sorted((r["id"], r["arm"], r["block"]) for r in lines(out)) == [("set-00", arm, 1), ("set-01", arm, 1)]


@pytest.mark.slow
@pytest.mark.assertion("SESSION-11")
def test_a_resumed_sessions_part_serves_only_the_requests_its_earlier_part_holds_no_record_of(tmp_path, setup):
    """A session's part of the four requests resumed (`part_resume.resumed`) from an earlier part's folder whose minute
    pulls hold the records the driver wrote for set-00 and set-01, its cut workload and held lines written as
    `sent_part` writes them, and its script run as the tail's box runs it from the inputs the part sends: it exits 0
    having served set-02 and set-03 and only them, each to at least one token, and the new part's resumed/ holds the
    two held lines verbatim. A cut workload the driver can't read would fail the part, and one that kept the held
    requests would serve set-00 and set-01 a second time."""
    workload, plan = setup
    home = tmp_path / "home"
    (home / "ring" / "out").mkdir(parents=True)
    (home / "work").symlink_to(CHECKOUT)
    shutil.copy(plan, home / "ring" / "plan.json")
    session = ring_part.Session(draft_length=3, commit="c0ffee")
    sent = ring_part.PartState(state="sent", workload_sha256=hashlib.sha256(workload.read_bytes()).hexdigest())
    earlier, later = tmp_path / "earlier", tmp_path / "later"
    for run, parts in ((earlier, {"x1": sent}), (later, {})):
        (run / "parts" / "x1").mkdir(parents=True)
        shutil.copy(plan, run / "plan.json")
        ring_part.write_session(run, structs.replace(session, parts=parts))
    words = [
        "part",
        "--place-dir",
        str(tmp_path),
        "--run-dir",
        str(later),
        "--name",
        "x1",
        "--workload",
        str(workload),
    ]
    asked = ring_part.part_of(parse_session_arguments([*words, "--max-new-tokens", "8"]), session, later)
    (earlier / "parts" / "x1" / ring_part.PART_SCRIPT).write_text(asked.script, encoding="utf-8")
    pulled = earlier / "parts" / "x1" / part_pull.SO_FAR / ring_part.MAIN / bench_results.REQUESTS_FILE
    pulled.parent.mkdir(parents=True)
    settings = bench.Settings(draft_length=3, temperature=None, top_p=None, max_new_tokens=8)
    served(pulled.parent, read_workload(workload)[:2], settings)
    resume = part_resume.resumed(
        asked, earlier / "parts" / "x1", workload, session=session, run_dir=later, panel=False
    )
    assert resume.resumed is not None
    sent_to = home / ring_part.PARTS / "x1"
    sent_to.mkdir(parents=True)
    gate = next((write_gate(tmp_path / "place") / "gates").glob("*.json"))
    cut = ring_part.resumed_inputs(later / "parts" / "x1", resume.resumed)
    for name, local in {"hops.json": gate, **asked.inputs, **cut}.items():
        shutil.copy(local, sent_to / name)

    done = subprocess.run(
        ["bash", "-c", resume.script], env={**os.environ, "HOME": str(home)}, timeout=900, check=False
    )

    assert done.returncode == 0
    served_now = lines(home / "ring" / "out" / "x1" / "main")
    assert [(r["id"], r["committed"] > 0) for r in served_now] == [("set-02", True), ("set-03", True)]
    assert (later / "parts" / "x1" / "resumed" / "requests.jsonl").read_bytes() == pulled.read_bytes()


@pytest.mark.slow
@pytest.mark.usefixtures("setup")
@pytest.mark.assertion("REPLAY-4")
@pytest.mark.assertion("RINGRUN-8")
@pytest.mark.parametrize(
    ("model", "vocab_size", "chunk"),
    [
        pytest.param(DEEPSEEK_V4_TINY, TINY.vocab_size, V4_CHUNK, id="tiny-v4"),
        pytest.param(QWEN_TINY, QWEN_TINY_CONFIG.vocab_size, CHUNK_TILE, id="tiny-qwen"),
    ],
)
def test_the_launchers_driver_replays_every_stage_of_its_recorded_runs_on_its_own_box(
    tmp_path, model, vocab_size, chunk
):
    """The launcher's checks-only driver script, a smoke ring's, run as the tail's box runs it, serves no
    rate run, records the identity pair, whose check passes, and a sampled panel run, then replays each of their three
    stages, the head and the body on their "boxes" over ssh and the tail on its own box: the summary lists every stage
    of the three runs at exit 0, each stage's own result beside its record says whole, and the driver exits 0. Replayed
    again from a copy of the on run whose tail record lost its end line, beside a run that wrote no result, the replay
    exits 1 with the head and the body at 0, the tail at 1 and the missing run's stages at 2. A checks-only driver that
    served a rate run, skipped the identity check, records no run, replays a stage on another box's record, or leaves a
    run unreplayed fails, and so does a replay that stops at a failed run or calls a ring whole that is not."""
    workload = write_workload(tmp_path / "replay-workload.jsonl", vocab_size=vocab_size)
    plan = write_plan(tmp_path, model=model, chunk=chunk, name="replay-plan.json")
    home = tmp_path / "home"
    (home / "ring" / "out").mkdir(parents=True)
    (home / "work").symlink_to(CHECKOUT)
    shutil.copy(plan, home / "ring" / "plan.json")
    shutil.copy(workload, home / "ring" / "workload.jsonl")
    script = driver_script(3, 8, checks_only=True)

    done = subprocess.run(["bash", "-c", script], env={**os.environ, "HOME": str(home)}, timeout=1200, check=False)
    out, other = home / "ring" / "out", tmp_path / "other"
    nodes = [node for node, _, _ in model.partition]
    shutil.copytree(out / "on", other / "on")
    index = other / "on" / "ring" / nodes[-1] / PAYLOADS_DIR / INDEX_FILE
    index.write_text("".join(line + "\n" for line in index.read_text().splitlines()[:-1]))
    again = ["--plan", str(home / "ring" / "plan.json"), "--workload", str(workload), "--out-root", str(other)]
    refused = ring_replay.main([*again, "--arm", "on", "--arm", "lost"])

    arms = ("on", "off", "sampled")
    summary = json.loads((out / "replay.json").read_text())
    run_ids = {arm: json.loads((out / arm / "result.json").read_text())["run_id"] for arm in arms}
    folders = {
        (arm, node): out / arm / "ring" / node if node == nodes[-1] else tmp_path / "boxes" / node / run_ids[arm]
        for arm in arms
        for node in nodes
    }
    wholes = {key: json.loads((folder / "replay.json").read_text())["whole"] for key, folder in folders.items()}
    assert summary == dict.fromkeys(arms, dict.fromkeys(nodes, 0))
    assert wholes == dict.fromkeys(folders, True)
    assert done.returncode == 0
    identity = json.loads((out / "on" / "identity.json").read_text())
    assert (identity["passed"], (out / "main").exists(), (out / "plain").exists()) == (True, False, False)
    lost_end = {"on": dict(zip(nodes, (0, 0, 1), strict=True)), "lost": dict.fromkeys(nodes, 2)}
    assert (refused, json.loads((other / "replay.json").read_text())) == (1, lost_end)


@pytest.mark.slow
@pytest.mark.assertion("BENCH-13")
def test_through_the_endpoint_the_driver_records_the_in_process_tokens_and_both_times(tmp_path, setup, request):
    """Two requests carrying their text, served through the cross-box ring's endpoint at temperature 0.7, top-p 0.9 and
    12 tokens, each record the one-process ring's tokens for the same ids, seed and sampling sent in process, the
    sampling as admitted, and a first token and a first text after the submission. A driver that sent options other
    than the in-process path's, dropped a chunk's ids or timed nothing would show here."""
    _, plan = setup
    workload = write_text_workload(tmp_path / "text.jsonl", [toy_prompt(text) for text in TEXTS])
    asked = [
        Request(
            prompt=tuple(toy_prompt(text)),
            max_new_tokens=12,
            stop_token_ids=TINY.eos_token_ids,
            seed=SEED + index,
            temperature=0.7,
            top_p=0.9,
        )
        for index, text in enumerate(TEXTS)
    ]
    expected = asyncio.run(alone(one_process_ring(profile(draft_length=3), tmp_path / "ref"), asked))
    out = tmp_path / "run"
    command = ["run", "--plan", str(plan), "--workload", str(workload), "--out", str(out), "--draft-length", "3"]
    status = bench.main([*command, "--endpoint", "--temperature", "0.7", "--top-p", "0.9", "--max-new-tokens", "12"])
    served = lines(out)
    # why: the run's times reach the lane's JUnit report as the test's properties, the tiny ring's measured TTFT
    # through its endpoint; `record_property` would warn under the report's xunit2 family
    request.node.user_properties.extend(
        [
            ("first_token_s", [line["first_token_s"] for line in served]),
            ("ttft_s", [line["ttft_s"] for line in served]),
        ]
    )
    assert status == 0
    assert [tuple(line["tokens"]) for line in served] == [reference.tokens for reference in expected]
    assert [(line["temperature"], line["top_p"]) for line in served] == [(0.7, 0.9), (0.7, 0.9)]
    assert all(0 < line["first_token_s"] <= line["ttft_s"] for line in served)


@pytest.mark.assertion("BENCH-13")
def test_on_a_greedy_ring_the_endpoint_path_names_no_sampling_and_commits_the_greedy_tokens(tmp_path):
    """On a greedy test ring the requests through the endpoint name no temperature or top-p, so each is admitted at
    the profile's temperature 0 and commits what the in-process path commits for it; a driver that sent the
    workload's own temperature, 1.0, would be admitted at it and commit other tokens."""
    workload = read_workload(write_text_workload(tmp_path / "text.jsonl", [toy_prompt(text) for text in TEXTS]))
    in_process = bench.Settings(draft_length=3, temperature=None, top_p=None, max_new_tokens=12, greedy=True)
    through = served(tmp_path / "api", workload, replace(in_process, endpoint=True))
    local = served(tmp_path / "local", workload, in_process)
    assert [(record.temperature, record.tokens) for record in through] == [(0.0, record.tokens) for record in local]


@pytest.mark.assertion("RENDER-2")
def test_a_line_whose_ids_arent_the_endpoints_rendering_stops_the_run_naming_it(tmp_path):
    """The second line's ids end in </think> where the endpoint renders <think>, so the run stops at that request's
    first chunk naming the line, after the first line's record; a driver that served it anyway would measure a rate on
    a prompt the workload doesn't name."""
    prompts = [toy_prompt(TEXTS[0]), [*toy_prompt(TEXTS[1])[:-1], 5]]
    workload = read_workload(write_text_workload(tmp_path / "text.jsonl", prompts))
    settings = bench.Settings(draft_length=3, temperature=None, top_p=None, max_new_tokens=4, endpoint=True)
    with pytest.raises(RenderMismatchError, match=r"^text-01#0: "):
        served(tmp_path, workload, settings)
    assert [line["id"] for line in lines(tmp_path)] == ["text-00"]


# units: seconds the serving driver's ring may take to start and write its endpoint on a 2-CPU runner
SERVE_START_S = 300.0


def endpoint_written(endpoint: Path, driver: subprocess.Popen[bytes]) -> bool:
    """Whether the serving `driver` wrote its `endpoint` file within SERVE_START_S, before it ended."""
    give_up_s = time.monotonic() + SERVE_START_S
    while not endpoint.is_file() and driver.poll() is None and time.monotonic() < give_up_s:
        time.sleep(0.5)
    return endpoint.is_file()


def chat_reply(endpoint: Path, payload: dict[str, object]) -> dict[str, Any]:
    """`payload` posted to the chat route at the address the serving driver wrote in `endpoint`; the JSON reply."""
    address = json.loads(endpoint.read_text(encoding="utf-8"))
    route = f"http://{address['host']}:{address['port']}/v1/chat/completions"
    body = json.dumps(payload).encode()
    asked = urllib.request.Request(route, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(asked, timeout=120) as reply:  # noqa: S310  # why: the loopback http route the driver wrote
        return json.loads(reply.read())


@pytest.mark.slow
@pytest.mark.assertion("UP-12")
def test_ups_serving_driver_answers_on_the_endpoint_it_writes_and_exits_0_at_term(tmp_path, setup):
    """`up`'s serving driver, started on the tail's "box" as `up` starts it, builds the plan's cross-box ring, writes
    its endpoint's address once the coordinator serves, and answers a chat request for "hi" there with the tokens the
    one-process ring commits for the same rendered prompt, seed and sampling; at SIGTERM, as the teardown sends it, it
    exits 0, the head's records in a folder of the serving's own id on its box. A driver that wrote the address before
    the coordinator served would send the tunnel to a port that refuses, one that built another ring would commit
    other tokens, and one that ended on TERM with exit 1 would read to `up` as a lost stage."""
    _, plan = setup
    asked = Request(
        prompt=tuple(toy_prompt(TEXTS[0])),
        max_new_tokens=8,
        stop_token_ids=TINY.eos_token_ids,
        seed=SEED,
        temperature=0.7,
        top_p=0.9,
    )
    (expected,) = asyncio.run(alone(one_process_ring(profile(draft_length=3), tmp_path / "ref"), [asked]))
    out, until = tmp_path / "serve", str(time.time() + 3600)
    payload = {
        "model": DEEPSEEK_V4_TINY.model_id,
        "messages": [{"role": "user", "content": TEXTS[0]}],
        "seed": SEED,
        "max_tokens": 8,
        "temperature": 0.7,
        "top_p": 0.9,
        "pluralis": {"return_token_ids": True},
    }
    command = ["--plan", str(plan), "--out", str(out), "--draft-length", "3", "--until", until]

    driver = subprocess.Popen([sys.executable, "-m", "pluralis.testing.serve", *command], cwd=CHECKOUT)
    try:  # why: the driver's ring stops however the test ends, so no stage outlives it
        endpoint = out / stage_records.ENDPOINT_FILE
        reply = chat_reply(endpoint, payload) if endpoint_written(endpoint, driver) else None
    finally:
        driver.send_signal(signal.SIGTERM)
        status = driver.wait(timeout=120)

    assert reply is not None
    assert (reply["pluralis"]["prompt_token_ids"], reply["pluralis"]["token_ids"]) == (
        toy_prompt(TEXTS[0]),
        list(expected.tokens),
    )
    assert (status, [path.is_dir() for path in (tmp_path / "boxes" / "head").glob("serve-????????")]) == (0, [True])
