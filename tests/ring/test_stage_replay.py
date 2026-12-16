"""Stage replay holds each stage of a recorded ring to its own record (REPLAY-1), and refuses a record that is not the
ring's whole run (REPLAY-2).

The benchmark driver serves four requests with `--frame-payloads` on a cross-box ring of the tiny V4 and of the tiny
Qwen3.5, its head and body started over ssh through the test kit's stand-ins on "boxes" that are folders here, as
`test_bench_driver.py` runs it, so every stage records as it would on a rented box. Then each stage is replayed from
its own record folder, as `tools/ring-run` replays it on the stage's box: the head and the body against the record's
inputs, the tail against the run's requests served again. The changed records are copies of the tiny V4 body's and
of its run's. Nothing of ours is faked, apart from the stage that never stops (REPLAY-3), a real body that blocks a
thread for good once it has served.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import msgspec
import numpy as np
import pytest

from pluralis.cli import bench_results
from pluralis.cli.provision import keypair
from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, MANIFEST_FILE, QWEN_TINY, RingModel
from pluralis.contracts.frame import FrameHeader, decode_frame, encode_frame
from pluralis.contracts.round_record import decode_round_record
from pluralis.engine.coordinator.records import ROUND_RECORDS_FILE
from pluralis.engine.frames.payloads import ENTRY_LENGTH, INDEX_FILE, PAYLOADS_DIR, received_file
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.plugins.qwen3_5.config import CHUNK_TILE
from pluralis.engine.plugins.qwen3_5.config import TINY as QWEN_TINY_CONFIG
from pluralis.testing import bench, ssh_stand_in, stage_replay
from pluralis.testing.manifests import profile
from pluralis.testing.payloads import PayloadLine, Priority, read_payload_record

CHECKOUT = Path(__file__).resolve().parents[2]
PROMPTS = (5, 17, 33, 9)
NEW_TOKENS = 12
SEED = 20261103
# why: a stage's replay of the tiny V4 takes seconds, and a stuck stage ends it STOP_S after its links close
CHILD_TIMEOUT_S: Final = 120.0
STALLED_CHILD: Final = """
import asyncio, sys, threading
from pluralis.testing import stage_replay

built = stage_replay.stage_node


class Stalled:
    def __init__(self, node):
        self._node = node

    async def serve(self, stop):
        await self._node.serve(stop)
        await asyncio.to_thread(threading.Event().wait)


stage_replay.stage_node = lambda *args, **kwargs: Stalled(built(*args, **kwargs))
sys.exit(stage_replay.main(sys.argv[1:]))
"""


def served(folder: Path, model: RingModel, vocab_size: int, chunk: int) -> Path:
    """The driver's run of four requests with frame payloads on `model`'s cross-box ring, recorded under `folder`."""
    generator = np.random.default_rng(SEED)
    workload = folder / "workload.jsonl"
    lines = [
        {
            "order": index,
            "id": f"set-{index:02d}",
            "occurrence": 0,
            "gates_label": "prose",
            "panel": True,
            "max_new": NEW_TOKENS,
            "temp": 1.0,
            "top_p": 1.0,
            "seed": SEED + index,
            "prompt_ids": [int(token) for token in generator.integers(0, vocab_size, size=length)],
        }
        for index, length in enumerate(PROMPTS)
    ]
    workload.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    keys = folder / "keys"
    keys.mkdir()
    keypair(keys, "erfan-ring-test-key")
    box = {"ssh_port": 22, "checkout": str(CHECKOUT), "bind": "127.0.0.1:0"}
    plan = {
        "model_id": model.model_id,
        "layers": model.layers,
        "partition": [list(cut) for cut in model.partition],
        "prefill_chunk_positions": chunk,
        "key_dir": str(keys),
        "stages": [
            box | {"host": "127.0.0.1", "record_dir": str(folder / "boxes" / "head")},
            box | {"host": "127.0.0.1", "record_dir": str(folder / "boxes" / "body")},
        ],
        "tail": {"bind": "127.0.0.1:0"},
    }
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    out = folder / "run"
    command = ["run", "--plan", str(folder / "plan.json"), "--workload", str(workload), "--out", str(out)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PATH", f"{ssh_stand_in.install(folder / 'bin')}{os.pathsep}{os.environ['PATH']}")
        assert bench.main([*command, "--draft-length", "3", "--frame-payloads"]) == 0
    return folder


def stage_folders(folder: Path) -> dict[str, Path]:
    """Each stage's record folder, the head's and the body's on their boxes and the tail's in the run, by node id."""
    run_id = json.loads((folder / "run" / bench_results.RESULT_FILE).read_text())["run_id"]
    return {
        "head": folder / "boxes" / "head" / run_id,
        "body": folder / "boxes" / "body" / run_id,
        "tail": folder / "run" / bench_results.RING_DIR / "tail",
    }


def replayed(folder: Path, node_id: str, record: Path) -> dict[str, Any]:
    """The replay of `node_id` from `record`, a stage of the run in `folder`, as the command runs it, its result
    written beside the record and its exit status added to it."""
    out = record.parent / f"replay-{node_id}.json"
    manifest = folder / "run" / bench_results.RING_DIR / MANIFEST_FILE
    command = ["run", "--manifest", str(manifest), "--node-id", node_id, "--record", str(record), "--out", str(out)]
    tail = ["--run", str(folder / "run"), "--workload", str(folder / "workload.jsonl")] if node_id == "tail" else []
    status = stage_replay.main([*command, *tail])
    return json.loads(out.read_text()) | {"status": status}


@pytest.fixture(scope="module")
def v4_run(tmp_path_factory) -> Path:
    """The tiny V4's recorded run."""
    return served(tmp_path_factory.mktemp("v4"), DEEPSEEK_V4_TINY, TINY.vocab_size, profile().prefill_chunk_positions)


@pytest.mark.slow
@pytest.mark.assertion("REPLAY-1")
@pytest.mark.parametrize("model", ["tiny-v4", "tiny-qwen"])
def test_every_stage_of_a_recorded_ring_replays_whole(v4_run, tmp_path, model):
    """The head, the body and the tail each replay whole from their own records: every recorded input sent, every
    recorded output produced with its payload's digest, none missing or extra, and the tail's requests served again
    with the run's tokens. A stage whose rows depend on its process, a record that misses or reorders a frame, or a
    replay that answers the tail from the wrong plan fails."""
    folder = v4_run if model == "tiny-v4" else served(tmp_path, QWEN_TINY, QWEN_TINY_CONFIG.vocab_size, CHUNK_TILE)
    results = {node: replayed(folder, node, record) for node, record in stage_folders(folder).items()}
    summary = {
        node: (result["status"], result["whole"], result["compared"] == result["outputs"] > 0)
        for node, result in results.items()
    }
    assert summary == dict.fromkeys(results, (0, True, True))


def _rewrite(record: Path, change: Callable[[dict[str, object]], dict[str, object] | None]) -> None:
    """Each line of the record's index through `change`, which returns the line to keep, changed or not, or None."""
    index = record / PAYLOADS_DIR / INDEX_FILE
    lines = [change(json.loads(text)) for text in index.read_text().splitlines()]
    index.write_text("".join(json.dumps(line) + "\n" for line in lines if line is not None))


def _is(line: dict[str, object], chosen: PayloadLine) -> bool:
    return (line.get("direction"), line.get("plan_id"), line.get("priority")) == (
        chosen.direction,
        chosen.plan_id,
        chosen.priority,
    )


def changed_input(record: Path) -> int:
    """The body's second input carries one other byte of rows, its digest made to match, so only a replay that
    computes the stage again sees it; the plan id it changed."""
    second = read_payload_record(record / PAYLOADS_DIR).stream("received", "decode")[1]
    path = record / PAYLOADS_DIR / received_file(second.priority)
    data = bytearray(path.read_bytes())
    start = (second.offset or 0) + ENTRY_LENGTH.size
    data[start + second.bytes - 1] ^= 0x40
    path.write_bytes(bytes(data))
    digest = hashlib.sha256(bytes(data[start : start + second.bytes])).hexdigest()
    _rewrite(record, lambda line: line | {"sha256": digest} if _is(line, second) else line)
    return second.plan_id


def removed_input(record: Path) -> int:
    """The body's last decode input and its stored entry are gone; the plan id it removed."""
    last = read_payload_record(record / PAYLOADS_DIR).stream("received", "decode")[-1]
    path = record / PAYLOADS_DIR / received_file(last.priority)
    path.write_bytes(path.read_bytes()[: last.offset])
    _rewrite(record, lambda line: None if _is(line, last) else line)
    return last.plan_id


def dropped_output(record: Path) -> int:
    """The body's last sent decode line is gone; its plan id."""
    last = read_payload_record(record / PAYLOADS_DIR).stream("sent", "decode")[-1]
    _rewrite(record, lambda line: None if _is(line, last) else line)
    return last.plan_id


def _changed_sent(record: Path, priority: Priority, place: int) -> int:
    """The record's sent line of `priority` at `place` names another digest; its plan id."""
    chosen = read_payload_record(record / PAYLOADS_DIR).stream("sent", priority)[place]
    other = "0" * 64 if chosen.sha256 != "0" * 64 else "1" * 64
    _rewrite(record, lambda line: line | {"sha256": other} if _is(line, chosen) else line)
    return chosen.plan_id


def changed_digest(record: Path) -> int:
    """The body's first sent prefill line names another digest; its plan id."""
    return _changed_sent(record, "prefill", 0)


def stale_input(record: Path) -> int:
    """The body's last decode input again under a new plan id and the next ring epoch, which the stage fences and so
    never answers, stored and indexed as the record's last input; its plan id."""
    payloads = read_payload_record(record / PAYLOADS_DIR)
    last = payloads.stream("received", "decode")[-1]
    path = record / PAYLOADS_DIR / received_file(last.priority)
    data = path.read_bytes()
    start = (last.offset or 0) + ENTRY_LENGTH.size
    frame = decode_frame(data[start : start + last.bytes])
    plan_id = max(line.plan_id for line in payloads.lines) + 1
    plan = msgspec.structs.replace(frame.header.plan, ring_epoch=frame.header.plan.ring_epoch + 1, plan_id=plan_id)
    payload = encode_frame(FrameHeader(plan=plan, tensors=frame.header.tensors, stage_stamps=()), frame.payload)
    path.write_bytes(data + ENTRY_LENGTH.pack(len(payload)) + payload)
    line = {"direction": "received", "priority": "decode", "plan_id": plan_id, "bytes": len(payload)}
    line |= {"sha256": hashlib.sha256(payload).hexdigest(), "offset": len(data)}
    index = record / PAYLOADS_DIR / INDEX_FILE
    *lines, end = index.read_text().splitlines()
    index.write_text("".join(text + "\n" for text in [*lines, json.dumps(line), end]))
    return plan_id


@pytest.mark.slow
@pytest.mark.assertion("REPLAY-2")
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        pytest.param(changed_input, lambda plan: (1, plan, 0, 0, []), id="a-stage-that-computes-otherwise"),
        pytest.param(removed_input, lambda plan: (1, None, 1, 0, []), id="an-input-removed"),
        pytest.param(dropped_output, lambda plan: (1, None, 0, 1, []), id="an-output-dropped"),
        pytest.param(changed_digest, lambda plan: (1, plan, 0, 0, []), id="a-recorded-digest-changed"),
        pytest.param(stale_input, lambda plan: (1, None, 0, 0, [plan]), id="an-input-the-stage-never-answers"),
    ],
)
def test_the_replay_names_a_stage_that_computes_otherwise_and_refuses_an_incomplete_record(
    v4_run, tmp_path, change, expected
):
    """Copies of the tiny V4 body's record with one change each: an input whose rows differ, its digest made to match,
    is named at its plan as the first output that differs, which only a replay that computes the stage again sees; a
    recorded digest changed is named at its plan; an input removed leaves one recorded output missing; an output
    dropped from the record leaves one extra; a last input the stage fences is named as never answered. A replay that
    copied the record's outputs, or counted only what it compared or what came back, would pass a stage it never ran
    or a record cut short."""
    record = shutil.copytree(stage_folders(v4_run)["body"], tmp_path / "body")
    plan = change(record)
    result = replayed(v4_run, "body", record)
    difference = result["difference"]
    found = (
        result["status"],
        None if difference is None else difference["plan_id"],
        result["missing"],
        result["extra"],
        result["silent"],
    )
    assert found == expected(plan)


def _requests(folder: Path, change: Callable[[dict[str, Any]], None]) -> list[str]:
    """The run's first request line through `change`; its name, as the replay names a request."""
    path = folder / "run" / bench_results.REQUESTS_FILE
    first, *rest = [json.loads(text) for text in path.read_text().splitlines()]
    change(first)
    path.write_text("".join(json.dumps(line) + "\n" for line in [first, *rest]))
    return [f"{first['id']}#{first['occurrence']}"]


def changed_plan(folder: Path) -> int:
    """The tail's first sent prefill line names another digest; its plan id."""
    return _changed_sent(folder / "run" / bench_results.RING_DIR / "tail", "prefill", 0)


def changed_release(folder: Path) -> int:
    """The tail's last sent decode line, the plan that releases the last request's session after its stream ended,
    names another digest; its plan id."""
    return _changed_sent(folder / "run" / bench_results.RING_DIR / "tail", "decode", -1)


def changed_token(folder: Path) -> list[str]:
    """The run's first request ends in another token."""

    def change(line: dict[str, Any]) -> None:
        line["tokens"][-1] = (line["tokens"][-1] + 1) % TINY.vocab_size

    return _requests(folder, change)


def changed_admission(folder: Path) -> list[str]:
    """The run's first request was admitted at temperature 0.5, not the workload's 1.0."""

    def change(line: dict[str, Any]) -> None:
        line["temperature"] = 0.5

    return _requests(folder, change)


def doubled_round(folder: Path) -> list[int]:
    """The run's first round record is written twice; its plan id."""
    path = folder / "run" / bench_results.RING_DIR / "tail" / ROUND_RECORDS_FILE
    first, *rest = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join([first, first, *rest]))
    return [decode_round_record(first.rstrip(b"\n")).plan_id]


@pytest.mark.slow
@pytest.mark.assertion("REPLAY-2")
@pytest.mark.parametrize(
    ("change", "named"),
    [
        pytest.param(changed_plan, lambda result: result["difference"]["plan_id"], id="a-sent-plan-changed"),
        pytest.param(changed_release, lambda result: result["difference"]["plan_id"], id="the-last-release-changed"),
        pytest.param(changed_token, lambda result: result["tokens_differ"], id="a-token-changed"),
        pytest.param(changed_admission, lambda result: result["admissions_differ"], id="an-admission-changed"),
        pytest.param(doubled_round, lambda result: result["records_differ"], id="a-round-recorded-twice"),
    ],
)
def test_the_tail_replay_names_a_plan_token_admission_or_round_the_run_did_not_have(v4_run, tmp_path, change, named):
    """Copies of the tiny V4 run with one change each, the tail replayed from its record: a sent plan whose digest
    differs, the first prefill or the last release after every request ended, is named at its plan, with the result
    still written once the ring stops; a request whose tokens or
    admitted temperature differ from the run's is named; a plan whose round the run recorded twice is named. A tail
    replay that skipped any one of these comparisons, or died at the ring's stop, would pass a tail that served
    otherwise."""
    folder = tmp_path / "v4"
    shutil.copytree(v4_run / "run", folder / "run")
    shutil.copy(v4_run / "workload.jsonl", folder)
    expected = change(folder)
    result = replayed(folder, "tail", folder / "run" / bench_results.RING_DIR / "tail")
    assert (result["status"], named(result)) == (1, expected)


@pytest.mark.slow
@pytest.mark.assertion("REPLAY-3")
def test_a_stage_that_never_stops_ends_its_replay_with_the_result_written(v4_run, tmp_path):
    """The tiny V4's real body, replayed in a process of its own, answers every input and then blocks a thread for
    good: its process still ends, exit 1, with its result written, every output equal and the stage stuck. A replay
    that waited on the stage, or let the interpreter's exit join its executor's threads, would hold its box until the
    launcher's timeout, and one that passed the stage would call a stage it could not stop whole."""
    record = shutil.copytree(stage_folders(v4_run)["body"], tmp_path / "body")
    out = tmp_path / "replay-body.json"
    manifest = v4_run / "run" / bench_results.RING_DIR / MANIFEST_FILE
    command = ["run", "--manifest", str(manifest), "--node-id", "body", "--record", str(record), "--out", str(out)]
    ended = subprocess.run([sys.executable, "-c", STALLED_CHILD, *command], check=False, timeout=CHILD_TIMEOUT_S)
    result = json.loads(out.read_text())
    assert (ended.returncode, result["stuck"], result["compared"] == result["outputs"] > 0) == (1, True, True)
