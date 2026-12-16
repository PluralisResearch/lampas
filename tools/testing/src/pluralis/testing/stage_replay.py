"""Stage replay checks, after a test ring's serve and on each stage's own box, that the stage computes what the ring
had it compute. It replays the frames the stage received through the stage built as its process built it, and holds
every frame the stage sends again to the payload digest the ring's stage recorded (RING-1 across boxes).

Usage, on the stage's box once its arm has ended:

    python -m pluralis.testing.stage_replay run --manifest FILE --node-id ID --record DIR --out FILE
        [--device D] [--checkpoint-folder DIR] [--run DIR --workload FILE]
    python -m pluralis.testing.stage_replay diff --replayed FILE --record DIR --plan-id N --priority P

`run` reads the stage's payload record in `DIR/frame-payloads` (`pluralis.testing.payloads`, which refuses one that is
not whole) and builds the node ID of the manifest through the composition root (`pluralis.testing.ring.stage_node` and
`ring_on_tail`, a test ring's, on the device and checkpoint folder the stage served), on memory-adapter links to two
neighbours in this process under the names the manifest gives them, so the node dials its successor and takes its
predecessor's link as it did on the ring. Its own records go to `DIR/replay`. A stage before the tail: the predecessor
sends each recorded payload in the order the stage received it, at its priority, one at a time, and the successor reads
the frame the node sends for it and holds the SHA-256 of that frame without its stamps to the next sent line of its
priority. The tail's outputs are its coordinator's next plans, so the run's requests are served again (`--run`, the
benchmark run's folder: `requests.jsonl` and `result.json`; `--workload`, the prompts), each built as the driver built
it (`bench.request_of`), one at a time, the run then drained (`bench.drained`); a neighbour in this process plays the
stages before it, holding each plan the tail sends to the tail's next sent line and answering it with the tail's
recorded input of that plan id. The tail's replay also holds each request's tokens and admitted temperature and top-p,
and each round record's operation and rows, to the run's. Each replay writes its own records to a new folder under
`DIR/replay`, so an earlier replay's never count in a later one's comparison.

A stage passes when every recorded input was sent and answered with exactly the outputs it recorded: none missing,
none extra, none unanswered, each payload's digest equal, and the stage stopped once its links closed. At the first
output that differs, or the first extra one, the replay stops, names its plan id, priority and place, and writes the
replayed payload beside its result, so `diff`, given that file and the record of the stage that received the frame,
names the first byte that differs. `run` writes its result to `--out` as JSON and exits 0 when the stage passes and 1
when it does not; a record the reader refuses exits nonzero with its refusal. A stage still serving `STOP_S` after
its links closed ends the process at once, its result written, since its executor's threads would hold the
interpreter's exit.

Precedent: the stand-in neighbours of the frame digest test (`tests/ring/test_frame_digests.py`), which play a stage's
head and tail over real links, and the benchmark driver's serve (`bench.serve`), whose requests the tail's replay
repeats. Left out: a replay on another box or card, and a stream with several plans in flight at once, which the
phase-3 scheduler never sends.

"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import threading
import uuid
from collections.abc import Buffer, Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Final, Protocol

import torch

from pluralis.cli import bench_results
from pluralis.cli.models import gpu_environment
from pluralis.cli.workload import read_workload
from pluralis.contracts.frame import FrameHeader, decode_frame, encode_frame
from pluralis.contracts.manifest import EpochManifest, decode_manifest
from pluralis.contracts.plan import Operation
from pluralis.contracts.profile import DraftingRule
from pluralis.contracts.round_record import decode_round_record
from pluralis.contracts.transports import dial_address, peer_key
from pluralis.engine.config import LINK_OPEN_TIMEOUT_S, RESULT_DEADLINE_S, WAIT_POLL_S
from pluralis.engine.coordinator.endpoint import CoordinatorStoppedError, Delivered, SessionHandle
from pluralis.engine.coordinator.records import ROUND_RECORDS_FILE
from pluralis.engine.frames.payloads import PAYLOADS_DIR
from pluralis.telemetry.sink import EVENTS_FILE
from pluralis.testing import bench
from pluralis.testing.bench_records import RecordReader, admitted
from pluralis.testing.frames import send_frame
from pluralis.testing.identity import first_divergence
from pluralis.testing.payloads import PayloadRecord, read_payload_record
from pluralis.testing.ring import Ring, ring_on_tail, stage_node
from pluralis.transport import Inbound, Outbound, Transport, TransportError

REPLAY_DIR: Final = "replay"
EXIT_PASS, EXIT_FAIL, EXIT_REFUSED = 0, 1, 2
# why: the longest one frame's answer may take, the coordinator's own bound on a round's result
ANSWER_S: Final = RESULT_DEADLINE_S.value
# why: after the last recorded output, how long the successor listens for a frame the record never had; one answer
# comes back within a round, and a stage with nothing left to answer sends nothing
EXTRA_WAIT_S: Final = 2.0
# why: how long a stage may take to stop once its links close; it has answered its last frame, so it only unwinds its
# tasks, which takes well under a second on the CPU ring and on a card
STOP_S: Final = 10.0
OPERATIONS: Final = {operation.value: operation for operation in Operation}


class Serving(Protocol):
    """A built node, which serves until its links close."""

    async def serve(self, stop: asyncio.Event) -> object:
        """Serve until `stop` is set or a link closes."""
        ...


# why: builds the replayed node on the transport its neighbours dial, so a test can build it otherwise
type NodeOf = Callable[[Transport], Serving]


@dataclass(frozen=True, slots=True, kw_only=True)
class Difference:
    """The first output whose payload differs: its priority, its place in that priority's stream, its plan id, and
    the two SHA-256 digests."""

    priority: str
    place: int
    plan_id: int
    recorded: str
    replayed: str


@dataclass(slots=True, kw_only=True)
class Replay:
    """One stage's replay: the recorded inputs and how many were sent, the recorded outputs and how many came back
    equal, the first that differed, the outputs never produced and those past the record, the plan ids of the inputs
    the stage sent nothing for, whether it was still serving `STOP_S` after its links closed, the plan ids the tail
    sent whose input the record lacks, the requests whose tokens or admitted temperature and top-p differ from the
    run's, and the plan ids whose round records, their operation and rows, differ from the run's."""

    node_id: str
    inputs: int = 0
    sent: int = 0
    outputs: int = 0
    compared: int = 0
    difference: Difference | None = None
    missing: int = 0
    extra: int = 0
    silent: list[int] = field(default_factory=list[int])
    stuck: bool = False
    unanswered: list[int] = field(default_factory=list[int])
    tokens_differ: list[str] = field(default_factory=list[str])
    admissions_differ: list[str] = field(default_factory=list[str])
    records_differ: list[int] = field(default_factory=list[int])

    @property
    def whole(self) -> bool:
        """Every input sent and answered, every recorded output produced, equal, nothing else, and the stage
        stopped."""
        complete = self.sent == self.inputs and self.compared == self.outputs and not self.stuck
        wrong = self.difference or self.missing or self.extra or self.silent or self.unanswered
        return complete and not (wrong or self.tokens_differ or self.admissions_differ or self.records_differ)


def stamp_free(data: Buffer) -> tuple[int, str, bytes]:
    """A frame's plan id, and the SHA-256 and bytes of the same frame without its stamps, by the contracts' decoder
    and encoder alone, apart from the engine's record."""
    frame = decode_frame(data)
    header = FrameHeader(plan=frame.header.plan, tensors=frame.header.tensors, stage_stamps=())
    payload = encode_frame(header, frame.payload)
    return frame.header.plan.plan_id, hashlib.sha256(payload).hexdigest(), payload


class Expected:
    """The sent lines of each priority still to be met, in their streams' order."""

    def __init__(self, record: PayloadRecord) -> None:
        self._streams = {priority: record.stream("sent", priority) for priority in ("decode", "prefill")}
        self._places = dict.fromkeys(self._streams, 0)

    def meet(self, replay: Replay, priority: str, data: bytes, out: Path) -> bool:
        """Hold an output frame of `priority` to the next sent line of its stream, counting it, and on a difference
        record it and write the replayed payload beside `out`; False once the replay should stop, at a difference or
        at an output past the record."""
        plan_id, digest, payload = stamp_free(data)
        place = self._places[priority]
        stream = self._streams[priority]
        if place >= len(stream):
            replay.extra += 1
            return False
        self._places[priority] = place + 1
        if stream[place].sha256 != digest:
            replay.difference = Difference(
                priority=priority, place=place, plan_id=plan_id, recorded=stream[place].sha256, replayed=digest
            )
            out.with_name(f"{out.stem}-plan-{plan_id}.bin").write_bytes(payload)
            return False
        replay.compared += 1
        return True

    def left(self) -> int:
        """The sent lines never met."""
        return sum(len(stream) - self._places[priority] for priority, stream in self._streams.items())


def _serving(node: Serving) -> Future[object]:
    """Serve `node` on a thread of its own until its links close."""

    async def serve() -> object:
        return await node.serve(asyncio.Event())

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replayed-stage")
    served = executor.submit(asyncio.run, serve())
    executor.shutdown(wait=False)
    return served


def _neighbour_name(ring: EpochManifest, index: int) -> str:
    """The name the stage's predecessor dials it under: the key the predecessor's entry names (`peer_key`), so a TLS
    or QUIC ring's stage takes the link as its predecessor's, or a name of its own for one that names none."""
    key = peer_key(ring.stages[index].address)
    return f"replay-{uuid.uuid4().hex}" if key is None else key


def _answer(inbound: Inbound, timeout_s: float) -> bytes | None:
    """The next frame the node sends, or None when it sends none within `timeout_s` or its link closed."""
    try:  # boundary: the bridge's timeout and its TransportError are the replay's two designed ends of a wait
        frame = inbound.receive(timeout_s)
    except (TimeoutError, TransportError):
        return None
    with memoryview(frame) as view:
        return bytes(view)


def replay_relay(ring: EpochManifest, node_id: str, record: PayloadRecord, out: Path, node_of: NodeOf) -> Replay:
    """The head's or the body's replay: each recorded input sent in order, each answer held to the record."""
    index = next(i for i, stage in enumerate(ring.stages) if stage.node_id == node_id)
    count = len(ring.stages)
    own = dial_address(ring.stages[index].address)
    node_transport = Transport("memory", own)
    predecessor = Transport("memory", _neighbour_name(ring, (index - 1) % count))
    successor = Transport("memory", dial_address(ring.stages[(index + 1) % count].address))
    served = _serving(node_of(node_transport))
    to_node = predecessor.open(own, LINK_OPEN_TIMEOUT_S.value)
    from_node = successor.accept(LINK_OPEN_TIMEOUT_S.value)
    replay = Replay(node_id=node_id, inputs=sum(line.direction == "received" for line in record.lines))
    expected = Expected(record)
    replay.outputs = sum(line.direction == "sent" for line in record.lines)
    for line, payload in record.received():
        send_frame(to_node, payload, OPERATIONS[line.priority])
        replay.sent += 1
        answer = _answer(from_node, ANSWER_S)
        if answer is None:
            replay.silent.append(line.plan_id)
            break
        if not expected.meet(replay, line.priority, answer, out):
            break
    else:
        # invariant: bounded, as each frame meets one recorded output still to come and the first extra one stops it
        while (answer := _answer(from_node, EXTRA_WAIT_S)) is not None:
            if not expected.meet(replay, decode_frame(answer).header.plan.operation.value, answer, out):
                break
    replay.missing = expected.left() if replay.difference is None else 0
    to_node.close(LINK_OPEN_TIMEOUT_S.value)
    from_node.close(LINK_OPEN_TIMEOUT_S.value)
    replay.stuck = not wait([served], timeout=STOP_S).done
    if not replay.stuck:
        served.result()
    return replay


def _play_head_and_body(
    from_tail: Inbound, to_tail: Outbound, record: PayloadRecord, replay: Replay, out: Path
) -> None:
    """Answer every plan the tail sends with the tail's recorded input of that plan id, holding each plan to the
    record, until the tail's link closes, a plan differs, or the record has no input for it."""
    inputs = {line.plan_id: (line, payload) for line, payload in record.received()}
    expected = Expected(record)
    while (data := _answer(from_tail, ANSWER_S)) is not None:
        priority = decode_frame(data).header.plan.operation.value
        if not expected.meet(replay, priority, data, out):
            break
        plan_id = decode_frame(data).header.plan.plan_id
        if plan_id not in inputs:
            replay.unanswered.append(plan_id)
            break
        line, payload = inputs.pop(plan_id)
        send_frame(to_tail, payload, OPERATIONS[line.priority])
        replay.sent += 1
    replay.missing = expected.left() if replay.difference is None and not replay.unanswered else 0
    to_tail.close(LINK_OPEN_TIMEOUT_S.value)
    from_tail.close(LINK_OPEN_TIMEOUT_S.value)


async def _tokens(handle: SessionHandle) -> list[int] | None:
    """The tokens of one request's stream, or None when the coordinator stopped before its end, as it does once the
    neighbour closes the tail's links at a plan that differs."""
    try:  # boundary: the coordinator's stop at a differing plan is the replay's designed end of the requests
        return [token async for event in handle.events() if isinstance(event, Delivered) for token in event.token_ids]
    except CoordinatorStoppedError:
        return None


async def _serve_again(tail: Ring, folders: tuple[Path, Path], workload: Path, replay: Replay) -> None:
    """The run's requests, served again one at a time as the driver served them, each request's tokens and admitted
    temperature and top-p held to the run's; `folders` are the run's and the tail's own record folder. A stream the
    coordinator's stop ended stops the requests."""
    run, records = folders
    result = json.loads((run / bench_results.RESULT_FILE).read_text(encoding="utf-8"))
    settings = bench.Settings(**{item.name: result["settings"][item.name] for item in fields(bench.Settings)})
    settings = replace(settings, drafting_rule=DraftingRule(settings.drafting_rule))
    prompts = {(line.id, line.occurrence): line for line in read_workload(workload)}
    async with tail:
        events = RecordReader(records / EVENTS_FILE, json.loads)
        for raw in (run / bench_results.REQUESTS_FILE).read_text(encoding="utf-8").splitlines():
            line = json.loads(raw)
            asked = bench.request_of(
                prompts[line["id"], line["occurrence"]], settings, tail.endpoint.spec.eos_token_ids
            )
            handle = tail.endpoint.submit(asked)
            tokens = await _tokens(handle)
            if tokens is None:
                return
            name = f"{line['id']}#{line['occurrence']}"
            if first_divergence(tokens, line["tokens"]) is not None:
                replay.tokens_differ.append(name)
            if admitted(events.new(), handle.session.session_id)[:2] != (line["temperature"], line["top_p"]):
                replay.admissions_differ.append(name)
        await _drained(tail)


async def _drained(tail: Ring) -> None:
    """Wait until every plan the tail's coordinator issued has come back to it, as `bench.drained` waits, or until it
    stopped, as it does once the neighbour closes the tail's links at a plan that differs after the last request,
    the release of its session among them; `TimeoutError` past RESULT_DEADLINE_S."""
    async with asyncio.timeout(RESULT_DEADLINE_S.value):
        while tail.coordinator.in_flight and not tail.coordinator.stopped:  # noqa: ASYNC110  # why: the role signals neither an empty flight table nor its stop to wait on
            await asyncio.sleep(WAIT_POLL_S.value)


def replay_tail(
    ring: EpochManifest,
    record: PayloadRecord,
    out: Path,
    run: Path,
    workload: Path,
    device: torch.device,
    checkpoint_folder: Path | None,
) -> Replay:
    """The tail's replay: the run's requests served again against a neighbour that answers from the record."""
    tail_stage, head_stage = ring.stages[-1], ring.stages[0]
    own = dial_address(tail_stage.address)
    replay = Replay(node_id=tail_stage.node_id, inputs=sum(line.direction == "received" for line in record.lines))
    replay.outputs = sum(line.direction == "sent" for line in record.lines)
    head = Transport("memory", dial_address(head_stage.address))
    body = Transport("memory", _neighbour_name(ring, len(ring.stages) - 2))
    replay_dir = attempt_folder(record.folder.parent)
    tail = ring_on_tail(ring, Transport("memory", own), replay_dir, device=device, checkpoint_folder=checkpoint_folder)

    def neighbour() -> None:
        from_tail = head.accept(LINK_OPEN_TIMEOUT_S.value)
        to_tail = body.open(own, LINK_OPEN_TIMEOUT_S.value)
        _play_head_and_body(from_tail, to_tail, record, replay, out)

    player = threading.Thread(target=neighbour, name="replay-neighbour", daemon=True)
    player.start()
    asyncio.run(_serve_again(tail, (run, replay_dir / tail_stage.node_id), workload, replay))
    player.join(ANSWER_S)
    folders = (replay_dir, run / bench_results.RING_DIR)
    ours, theirs = (_rounds(folder / tail_stage.node_id / ROUND_RECORDS_FILE) for folder in folders)
    replay.records_differ = sorted(plan for plan in ours.keys() | theirs.keys() if ours.get(plan) != theirs.get(plan))
    return replay


def _rounds(path: Path) -> dict[int, list[tuple[object, ...]]]:
    """Every round record's operation and rows by plan id, in the file's order, its stamps and times aside, so a plan
    recorded twice differs from one recorded once."""
    rounds: dict[int, list[tuple[object, ...]]] = {}
    for line in path.read_bytes().splitlines():
        record = decode_round_record(line)
        rounds.setdefault(record.plan_id, []).append((record.operation, record.rows))
    return rounds


def attempt_folder(record_dir: Path) -> Path:
    """A new folder for one replay's own records under the stage's `replay/`, which its writers create."""
    return record_dir / REPLAY_DIR / uuid.uuid4().hex


def run(args: argparse.Namespace) -> int:
    """The `run` command: replay the stage and write its result."""
    ring = decode_manifest(Path(args.manifest).read_bytes())
    record = read_payload_record(Path(args.record) / PAYLOADS_DIR)
    out: Path = args.out
    device = torch.device(args.device)
    os.environ.update(gpu_environment(args.device))
    if ring.stages[ring.coordinator_stage].node_id == args.node_id:
        replay = replay_tail(ring, record, out, args.run, args.workload, device, args.checkpoint_folder)
    else:
        record_dir = attempt_folder(Path(args.record))

        def node_of(transport: Transport) -> Serving:
            return stage_node(
                ring, args.node_id, transport, record_dir, device=device, checkpoint_folder=args.checkpoint_folder
            )

        replay = replay_relay(ring, args.node_id, record, out, node_of)
    out.write_text(json.dumps(asdict(replay) | {"whole": replay.whole}, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"stage replay of {replay.node_id}: {'whole' if replay.whole else 'not whole'}, "
        f"{replay.compared} of {replay.outputs} outputs equal\n"
    )
    if replay.stuck:
        sys.stdout.flush()
        # why: a stage still serving holds the interpreter's exit on its executor's threads, which nothing can stop,
        # so the process ends here with its result written
        os._exit(EXIT_FAIL)
    return EXIT_PASS if replay.whole else EXIT_FAIL


def diff(args: argparse.Namespace) -> int:
    """The `diff` command: the first byte where the replayed payload and the receiving stage's recorded input of the
    same plan differ; a replayed file that holds no frame, and a plan the record lacks, are refused."""
    replayed = Path(args.replayed).read_bytes()
    decode_frame(replayed)
    record = read_payload_record(Path(args.record) / PAYLOADS_DIR)
    recorded = next(
        (payload for line, payload in record.payloads(args.priority) if line.plan_id == args.plan_id), None
    )
    if recorded is None:
        sys.stderr.write(f"plan {args.plan_id}: the record holds no {args.priority} input of it\n")
        return EXIT_REFUSED
    index = first_divergence(replayed, recorded)
    sys.stdout.write(f"plan {args.plan_id}: {'equal' if index is None else f'first differs at byte {index}'}\n")
    return EXIT_PASS if index is None else EXIT_FAIL


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of `run` and `diff`."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.stage_replay", description="Replay a stage.")
    commands = parser.add_subparsers(dest="command", required=True)
    replaying = commands.add_parser("run", help="replay a stage's recorded frames and hold its outputs to the record")
    replaying.add_argument("--manifest", type=Path, required=True, help="the ring's manifest the stage served")
    replaying.add_argument("--node-id", required=True, help="the stage's node id in the manifest")
    replaying.add_argument(
        "--record", type=Path, required=True, help="the stage's record folder, with frame-payloads/"
    )
    replaying.add_argument("--out", type=Path, required=True, help="the replay's JSON result")
    replaying.add_argument("--device", default="cpu", help="where the stage computes, as the stage served")
    replaying.add_argument("--checkpoint-folder", type=Path, help="the folder of the model's pinned checkpoint")
    replaying.add_argument("--run", type=Path, help="the tail's: the benchmark run's folder")
    replaying.add_argument("--workload", type=Path, help="the tail's: the run's workload")
    differing = commands.add_parser("diff", help="the first byte where a replayed payload and the recorded one differ")
    differing.add_argument("--replayed", type=Path, required=True, help="the replay's payload of the differing frame")
    differing.add_argument("--record", type=Path, required=True, help="the receiving stage's record folder")
    differing.add_argument("--plan-id", type=int, required=True, help="the differing frame's plan id")
    differing.add_argument("--priority", choices=("decode", "prefill"), required=True, help="its priority")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Run one command and return its exit status."""
    args = parse_arguments(argv)
    return run(args) if args.command == "run" else diff(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
