"""The benchmark driver serves a workload on a cross-box ring, one request at a time, and records every request: its
committed tokens, the first and last delivery times, its rounds with their drafts kept, and its rate.

Usage, on the tail's box:

    python -m pluralis.testing.bench run --plan PLAN --workload FILE --out DIR --draft-length K
        [--temperature T] [--top-p P] [--greedy] [--max-new-tokens N] [--panel] [--limit N] [--frame-digests]
        [--profile] [--frame-payloads] [--endpoint] [--hops FILE] [--drafting-rule RULE] [--[no-]decode-keep-warm]
        [--code-frames prefill|decode] [--prefill-chunk N]
    python -m pluralis.testing.bench run --plan PLAN --workload FILE --out DIR --blocks FILE --block B --arm NAME ...
    python -m pluralis.testing.bench identity --on DIR --off DIR
    python -m pluralis.testing.bench compare --blocks FILE --runs DIR
    python -m pluralis.testing.bench fit --workload FILE --out FILE --vocab-size V --max-prompt-tokens N

The precedent is the previous harness's client and analysis (`v4ring/client.py`, `analyze.py`, `stats.py`): one JSON
line per completed request, flushed as it completes, so a run that stops early still leaves its evidence, then a
summary per prompt class. `run` reads the plan (`pluralis.cli.plan`) and builds the ring
(`pluralis.testing.cross_box.cross_box_ring`) with K, the drafting length, in its profile; the tail and the coordinator
run in this process. Each request takes its seed, its prompt and its class from the workload, and its temperature,
top-p and token limit from the options when given, else from the workload. Its record keeps the temperature and top-p
the coordinator admitted, as its `session.request.admitted` event gives them in thousandths, not the values asked,
which the endpoint rounds to the nearest thousandth. `--greedy` serves the identity check's setting on a greedy test
ring: the ring's profile carries `test_ring_greedy` and temperature 0, every stage consents as a test ring's
(`--test-ring`), and every request names no temperature or top-p, so each takes temperature 0 and the sampler takes the
argmax of every row, and drafting on and drafting off commit the same greedy sequence through the served path; a
request's own temperature 0 is greedy as well. A delivery is one round's tokens: the coordinator applies a round's
tokens at once, and the round records name each round's committed count, so the driver times each token as its client
reads it and groups them by round. The per-request line holds the tokens, so the identity check can compare two runs.
The rate per request is the benchmark's interval estimator and the summary per class its median, tenth percentile and
one-sided 95% lower bound, beside E[C], accepted drafts per round, the share accepted and first-draft acceptance
(`pluralis.cli.metrics`). With `--frame-payloads` every stage keeps its frames' payloads for stage replay
(`pluralis.testing.stage_replay`) and the run ends drained, every plan the coordinator issued, the last release among
them, back at the tail before the ring stops, so no stage holds a frame it never answered. With `--frame-digests` every
stage records its frames' digests and the result compares each hop (`pluralis.testing.fidelity`). While the ring
serves, the tail's box is sampled each second into the tail's records (`box_samples.sampled`), with the TCP connections
on its ring ports (`plan.RingPlan.sampled_ports`), as each remote stage's box is into its own. With `--profile` every
stage emits each frame's six durations into its event record (`pluralis.engine.frames.timings`), which the attribution
reads, and the run ends drained, so every stage ends its timings with no frame open. `--decode-keep-warm` and
`--no-decode-keep-warm` turn every stage's decode keep-warm on and off, the tail's included, the transport's production
switch when neither is given, and the result names each stage's before the tail as its `engine.process.started` says
it. `--prefill-chunk` serves the prompts in chunks of that many positions in place of the plan's, and the result names
the chunk, so one ring serves runs at several chunk widths. Exit 0 when every request finished and, with digests, every
hop is whole; a workload or a panel that holds no request is refused before the run's folder or any stage
(`EmptyWorkloadError`), since a run of nothing would pass. With `--endpoint` the tail serves the coordinator's OpenAI
endpoint on 127.0.0.1 port 0 and each request goes through it with openai-python (`pluralis.testing.bench_client`), its
prompt rendered by the endpoint and held to the line's ids; without it the driver submits in process. Either way a
record adds the first token's arrival from the submission, and through the endpoint the time to first token (`ttft_s`)
and the effective rate it gives (`metrics.effective_rate`); the result gives the first token's p50, p95 and p99 per
bucket of uncached tokens (`metrics.first_tokens`), and each class its `ttft_s` and effective rate tails. In process,
each delivery's offset must be the count delivered before it, so a withdrawn or repeated token stops the run
(`DeliveryError`).

The measurement rules of phase 5. A run's label (`metrics.run_label`) is a validation only when `--hops` gives the gate
the launcher ran before it with its hops within the seed's bar (`choice.Bar`), which the gate records, that bar no
looser than the decided one, its seed no smoke ring's and its links unshaped (`link_shape.PartGate`), no stage on a
loopback address, no two neighbouring stages on one address and no address over the seed's bound on its stages, which
the gate records too, else a working check; the result names that bar (`bar`), none without a gate. `--drafting-rule`
sets the profile's drafting rule, which each record keeps as the coordinator admitted it. `--blocks FILE --block B
--arm NAME` serves block B of a paired plan (`pluralis.cli.blocks`) under the arm's K and drafting rule, its first
occurrences only, and every record and the result name the arm and the block. Every run writes its round's attribution
(`pluralis.cli.attribution`), and `compare` reads a plan's block runs and writes each class's paired comparison of
every arm against the control, the attribution's difference and the first tokens (`pluralis.testing.compare`). Left
out: concurrent sessions, prompt classes inferred from acceptance, and stalls.
"""

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Sequence
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Final, cast

from openai import AsyncOpenAI

from pluralis.cli import attribution, blocks, metrics
from pluralis.cli.bench_args import parse_arguments
from pluralis.cli.bench_results import (
    ALL,
    DIGESTS,
    REQUESTS_FILE,
    RESULT_FILE,
    RING_DIR,
    ROUND_RECORDS,
    SUMMARY_FILE,
    ClassSummary,
    RequestRecord,
    summaries,
)
from pluralis.cli.link_shape import read_part_gate
from pluralis.cli.mailbox import run_id_of
from pluralis.cli.nsight import NsysWindow
from pluralis.cli.placement.choice import Bar
from pluralis.cli.plan import RingPlan, read_plan
from pluralis.cli.remote import RECORD
from pluralis.cli.stage_records import SAMPLES_FILE
from pluralis.cli.workload import (
    WorkloadRequest,
    fit,
    prompt_digest,
    read_workload,
    write_workload,
)
from pluralis.contracts.plan import Operation
from pluralis.contracts.profile import DraftingRule
from pluralis.contracts.round_record import decode_round_record
from pluralis.engine.config import RESULT_DEADLINE_S, WAIT_POLL_S
from pluralis.engine.coordinator.endpoint import Delivered, Finished, Request
from pluralis.engine.frames.payloads import PAYLOADS_DIR
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE
from pluralis.testing import compare, fidelity, identity
from pluralis.testing.bench_client import Streamed, streamed
from pluralis.testing.bench_records import RecordReader, admitted, event_line
from pluralis.testing.box_samples import Sampling, sampled
from pluralis.testing.cross_box import cross_box_ring, launch_of
from pluralis.testing.manifests import profile
from pluralis.testing.payloads import read_payload_record
from pluralis.testing.ring import Ring, UnfinishedStreamError

_NS_PER_S: Final = 1e9
EXIT_PASS, EXIT_FAIL = 0, 1


@dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    """What a run serves: K in the ring's profile, and the temperature, top-p and token limit applied to every request,
    each None to take the workload's own; with `greedy`, a greedy test ring whose requests name no temperature or
    top-p, so each takes the ring profile's temperature 0; with `endpoint`, every request through the coordinator's
    OpenAI endpoint."""

    draft_length: int
    temperature: float | None
    top_p: float | None
    max_new_tokens: int | None
    greedy: bool = False
    endpoint: bool = False
    drafting_rule: DraftingRule = DraftingRule.SAMPLED
    arm: str | None = None
    block: int | None = None


class EmptyWorkloadError(ValueError):
    """A workload, or the panel `--panel` selects from it, that holds no request, so the run would serve nothing."""

    def __init__(self, workload: Path, *, panel: bool) -> None:
        held = "its panel holds" if panel else "it holds"
        super().__init__(f"{workload}: {held} no request to serve, so no stage is started")


class RecordsMismatchError(RuntimeError):
    """A session whose round records commit another count of tokens than its client received: an invariant of the
    coordinator, which delivers exactly what it applies."""

    def __init__(self, session_id: str, recorded: int, received: int) -> None:
        super().__init__(
            f"session {session_id}: the round records commit {recorded} tokens, the client got {received}"
        )


class DeliveryError(RuntimeError):
    """A session whose deliveries do not run its committed tokens' offsets from 0 once each, a token withdrawn,
    repeated or skipped: an invariant of the coordinator, which delivers each committed token once in order."""

    def __init__(self, session_id: str, offset: int, received: int) -> None:
        super().__init__(f"session {session_id}: a delivery at offset {offset} after {received} tokens")


def request_of(asked: WorkloadRequest, settings: Settings, stop_token_ids: tuple[int, ...]) -> Request:
    """The endpoint's request for a workload line under the run's settings, ending at `stop_token_ids`, the served
    model's own end-of-sequence ids (`ArchitectureSpec.eos_token_ids`), as the previous harness's client passed its
    runtime's `eos_ids` with every request."""
    return Request(
        prompt=asked.prompt_ids,
        max_new_tokens=settings.max_new_tokens or asked.max_new,
        stop_token_ids=stop_token_ids,
        seed=asked.seed,
        temperature=None if settings.greedy else asked.temp if settings.temperature is None else settings.temperature,
        top_p=None if settings.greedy else asked.top_p if settings.top_p is None else settings.top_p,
    )


def deliveries(counts: Sequence[int], times_s: Sequence[float]) -> list[metrics.Delivery]:
    """The deliveries of a request whose rounds committed `counts` tokens in order, each timed by its first token's
    arrival in `times_s`, one time per token."""
    found: list[metrics.Delivery] = []
    offset = 0
    for count in counts:
        if count:
            found.append(metrics.Delivery(at_s=times_s[offset], tokens=count))
            offset += count
    return found


def record_of(
    asked: WorkloadRequest,
    request: Request,
    stream: Streamed,
    rows: Sequence[tuple[Operation, int, int, int]],
    sampling: tuple[float, float, str],
    settings: Settings,
) -> RequestRecord:
    """The record of one served request. `stream` holds what its client read, `rows` its round rows in plan order as
    (operation, drafted, kept, committed), `sampling` the temperature, top-p and drafting rule the coordinator admitted
    it at, and `settings` the run's, which name its arm and block."""
    tokens, session_id = stream.tokens, stream.session_id
    counts = [committed for _, _, _, committed in rows]
    if sum(counts) != len(tokens):
        raise RecordsMismatchError(session_id, sum(counts), len(tokens))
    found = deliveries(counts, stream.times_s)
    return RequestRecord(
        id=asked.id,
        occurrence=asked.occurrence,
        gates_label=asked.gates_label,
        prompt_sha256=prompt_digest(request.prompt),
        prompt_tokens=len(request.prompt),
        max_new_tokens=request.max_new_tokens,
        temperature=sampling[0],
        top_p=sampling[1],
        seed=asked.seed,
        session_id=session_id,
        finish=stream.finish,
        tokens=tokens,
        committed=len(tokens),
        deliveries=len(found),
        first_delivery_tokens=found[0].tokens if found else 0,
        t_first_s=found[0].at_s if found else None,
        t_last_s=found[-1].at_s if found else None,
        rate_tok_s=metrics.interval_rate(found),
        first_token_s=found[0].at_s - stream.submitted_s if found else None,
        ttft_s=stream.ttft_s,
        effective_tok_s=metrics.effective_rate(found, stream.ttft_s, stream.submitted_s),
        prefill_chunks=sum(operation is Operation.PREFILL for operation, _, _, _ in rows),
        rounds=tuple((d, a, c) for operation, d, a, c in rows if operation is Operation.DECODE),
        drafting_rule=sampling[2],
        arm=settings.arm,
        block=settings.block,
    )


async def serve(
    ring: Ring,
    asked: Sequence[WorkloadRequest],
    settings: Settings,
    out: IO[str],
    coordinator_dir: Path,
    *,
    drain: bool = False,
    requests: Sequence[Request] | None = None,
) -> list[RequestRecord]:
    """Serve each request in turn on `ring`, in process or, with `settings.endpoint`, through its OpenAI endpoint,
    writing its line to `out` as it completes; `coordinator_dir` holds the round records and the event record of the
    ring's coordinator. With `drain`, the ring stops only once every plan in flight has come back (`drained`). Each
    line's request is `request_of`'s, or `requests`' of the same index when given."""
    records: list[RequestRecord] = []
    start_ns = time.monotonic_ns()
    async with ring, AsyncExitStack() as clients:
        reader = RecordReader(coordinator_dir / ROUND_RECORDS, decode_round_record)
        events = RecordReader(coordinator_dir / EVENTS_FILE, event_line)
        client = None
        if settings.endpoint:
            opened = AsyncOpenAI(base_url=ring.api_url, api_key="unused", max_retries=0)
            client = await clients.enter_async_context(opened)
        for index, line in enumerate(asked):
            built = None if requests is None else requests[index]
            request = built or request_of(line, settings, ring.endpoint.spec.eos_token_ids)
            if client is None:
                stream = await in_process(ring, request, start_ns)
            else:
                stream = await streamed(client, ring.manifest.model_id, line, request, start_ns)
            session = stream.session_id
            # invariant: one request at a time, so every record since the last request's end is this session's; a row
            # of another would break the count `record_of` checks
            rows = [
                (record.operation, row.draft_count, row.accepted_count, row.committed_count)
                for record in reader.new()
                for row in record.rows
            ]
            sampling = admitted(events.new(), session)
            record = record_of(line, request, stream, rows, sampling, settings)
            out.write(json.dumps(asdict(record)) + "\n")
            out.flush()
            records.append(record)
        if drain:
            await drained(ring)
    return records


async def in_process(ring: Ring, request: Request, start_ns: int) -> Streamed:
    """Submit `request` to the ring's endpoint in process and read its stream to its end, each token timed at its
    delivery's arrival in seconds from `start_ns`, the run's start."""
    submitted_ns = time.monotonic_ns()
    handle = ring.endpoint.submit(request)
    arrived: list[tuple[Delivered, float]] = []
    finish = ""
    async for event in handle.events():
        match event:
            case Delivered():
                arrived.append((event, (time.monotonic_ns() - start_ns) / _NS_PER_S))
            case Finished(reason=reason):
                finish = reason.value
    session_id = handle.session.session_id
    if not finish:
        raise UnfinishedStreamError(session_id)
    tokens = delivered(session_id, [event for event, _ in arrived])
    times_s = tuple(at_s for event, at_s in arrived for _ in event.token_ids)
    submitted_s = (submitted_ns - start_ns) / _NS_PER_S
    return Streamed(session_id=session_id, tokens=tokens, times_s=times_s, finish=finish, submitted_s=submitted_s)


def delivered(session_id: str, deliveries: Sequence[Delivered]) -> tuple[int, ...]:
    """The committed tokens of a session's deliveries in order, each delivery's offset the count before it, so the
    offsets run from 0 once each; `DeliveryError` at the first that does not."""
    tokens: list[int] = []
    for delivery in deliveries:
        if delivery.offset != len(tokens):
            raise DeliveryError(session_id, delivery.offset, len(tokens))
        tokens.extend(delivery.token_ids)
    return tuple(tokens)


async def drained(ring: Ring) -> None:
    """Wait until every plan the ring's coordinator issued has come back to it, the release of the last session among
    them, for no longer than the coordinator waits for one result (RESULT_DEADLINE_S); `TimeoutError` past it."""
    async with asyncio.timeout(RESULT_DEADLINE_S.value):
        while ring.coordinator.in_flight:  # noqa: ASYNC110  # why: the role signals no empty flight table to wait on
            await asyncio.sleep(WAIT_POLL_S.value)


def hops(ring_dir: Path, node_ids: Sequence[str]) -> list[fidelity.Hop]:
    """Each hop's fidelity from the stages' digest records: the remote stages' copied back, the tail's its own."""
    paths = [ring_dir / node_id / RECORD / DIGESTS for node_id in node_ids[:-1]]
    paths.append(ring_dir / node_ids[-1] / DIGESTS)
    return fidelity.ring_hops(node_ids, [fidelity.read_frame_digests(path) for path in paths])


def summary_text(
    settings: Settings, classes: dict[str, ClassSummary], found: Sequence[fidelity.Hop], *, digests: bool
) -> str:
    """A few lines for the operator: each class's median and bound beside its acceptance, then each hop; a run that
    recorded frame digests or payloads, `digests`, says its rates are no measurement."""
    sampling = (
        "a greedy test ring" if settings.greedy else f"temperature {settings.temperature}, top-p {settings.top_p}"
    )
    lines = [f"K = {settings.draft_length}, {sampling}"]
    lines += (
        ["frame records on: the rates below are timed with a diagnostic on, never a measurement"] if digests else []
    )
    for label, summary in classes.items():
        taken = summary.acceptance
        lines.append(
            f"{label}: n={summary.requests} rated={summary.rated} median={_number(summary.median_tok_s)} tok/s "
            f"lower95={_number(summary.lower_bound_95_tok_s)} E[C]={_number(taken.expected_committed)} "
            f"accepted/round={_number(taken.accepted_per_round)} share={_number(taken.share_accepted)} "
            f"first-draft={_number(taken.first_draft_acceptance)} effective={_number(summary.effective.p50_tok_s)}"
        )
    lines.extend(
        f"hop {hop.sender}->{hop.receiver}: {hop.matched} matched, {len(hop.mismatched)} changed, "
        f"{hop.unsent} from nowhere, {hop.unreceived} in flight at the stop"
        for hop in found
    )
    return "\n".join(lines) + "\n"


def _number(value: float | None) -> str:
    return "none" if value is None else f"{value:.3f}"


def selected(args: argparse.Namespace) -> tuple[list[WorkloadRequest], Settings]:
    """The requests a run serves and its settings: the workload's, or its panel's first occurrences, or one block's
    first occurrences under one arm of a paired plan, cut to `--limit`; `EmptyWorkloadError` for none."""
    asked = read_workload(args.workload)
    draft, rule, arm, block = args.draft_length, DraftingRule(args.drafting_rule.replace("-", "_")), None, None
    if args.blocks is not None:
        plan = blocks.read_block_plan(args.blocks)
        if lacking := plan.unserved(args.block, args.arm):
            raise blocks.BlockPlanError(str(args.blocks), lacking)
        chosen, block, arm = plan.arm(args.arm), cast("int", args.block), cast("str", args.arm)
        ids = set(plan.blocks[block - 1])
        asked = [line for line in asked if line.occurrence == 0 and line.id in ids]
        draft, rule = chosen.draft_length, chosen.drafting_rule
    if args.panel:
        asked = [line for line in asked if line.panel and line.occurrence == 0]
    asked = asked[: args.limit] if args.limit else asked
    if not asked:
        raise EmptyWorkloadError(args.workload, panel=args.panel)
    greedy = args.greedy
    settings = Settings(
        draft_length=draft,
        temperature=None if greedy else args.temperature,
        top_p=None if greedy else args.top_p,
        max_new_tokens=args.max_new_tokens,
        greedy=greedy,
        endpoint=args.endpoint,
        drafting_rule=rule,
        arm=arm,
        block=block,
    )
    return asked, settings


def labelled(plan: RingPlan, hops: Path | None) -> tuple[metrics.Label, tuple[str, ...], Bar | None]:
    """The run's label and why from the gate record `hops` names, None for no gate, and its stages' addresses, and the
    bar that gate held the ring to, None without a gate."""
    gate = read_part_gate(hops.read_bytes()) if hops is not None else None
    addresses = [stage.advertise or stage.bind for stage in plan.stages]
    label, reasons = metrics.run_label(gate, [*addresses, plan.tail.advertise or plan.tail.bind])
    return label, reasons, gate.bar if gate is not None else None


def run(args: argparse.Namespace) -> int:
    """The `run` command: serve the workload on the plan's ring and write the records, the result and the summary."""
    plan: RingPlan = read_plan(args.plan)
    asked, settings = selected(args)
    label, reasons, bar = labelled(plan, args.hops)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=False)
    started_utc = datetime.now(UTC).isoformat()
    # why: each run records into a folder of its own on every box, named by an id no other run shares, so no record or
    # digest of an earlier run, even one whose folder here had the same name, is read
    run_id = run_id_of(out_dir.name)
    model = plan.ring_model()
    chunk = plan.prefill_chunk_positions if args.prefill_chunk is None else args.prefill_chunk
    ring = cross_box_ring(
        launch_of(plan, run_id),
        plan.tail_stage(),
        profile(
            model_id=model.model_id,
            draft_length=settings.draft_length,
            drafting_rule=settings.drafting_rule,
            prefill_chunk_positions=chunk,
            test_ring_greedy=settings.greedy,
            coded=frozenset(Operation(operation) for operation in args.code_frames),
        ),
        out_dir / RING_DIR,
        model=model,
        frame_digests=args.frame_digests,
        frame_payloads=args.frame_payloads,
        profile=args.profile,
        api=args.endpoint,
        test_ring=not args.production,
        nsys=NsysWindow(delay_s=args.nsys_delay_s, duration_s=args.nsys_duration_s),
        nsys_nodes=frozenset(args.nsys_node),
        decode_keep_warm=args.decode_keep_warm,
        activation_coder=args.activation_coder,
    )
    node_ids = [stage.node_id for stage in ring.manifest.stages]
    tail_dir = out_dir / RING_DIR / node_ids[-1]
    sampling = Sampling(ports=plan.sampled_ports(len(plan.stages)))
    with (out_dir / REQUESTS_FILE).open("w", encoding="utf-8") as out, sampled(tail_dir / SAMPLES_FILE, sampling):
        records = asyncio.run(serve(ring, asked, settings, out, tail_dir, drain=args.frame_payloads or args.profile))
    # invariant: every stage's record came back, or `RecordNotCopiedError` names the stage before any result is written
    events = ring.stage_events()
    found = hops(out_dir / RING_DIR, node_ids) if args.frame_digests else []
    classes = summaries(records, settings.draft_length)
    rounds = attribution.read_ring(
        settings.arm or ALL, tail_dir / ROUND_RECORDS, event_records(out_dir / RING_DIR, node_ids)
    )
    first = metrics.first_tokens([(r.gates_label, r.prompt_tokens, r.first_token_s) for r in records])
    result: dict[str, object] = {
        "run_id": run_id,
        "started_utc": started_utc,
        "label": label.value,
        "label_reasons": list(reasons),
        "bar": asdict(bar) if bar is not None else None,
        "settings": asdict(settings)
        | {
            "workload": str(args.workload),
            "plan": str(args.plan),
            "prefill_chunk_positions": chunk,
            "frame_digests": args.frame_digests,
            "profile": args.profile,
            "frame_payloads": args.frame_payloads,
            "stop_token_ids": list(ring.endpoint.spec.eos_token_ids),
        },
        "manifest": {"ring_id": ring.manifest.ring_id, "model_id": ring.manifest.model_id, "stages": node_ids},
        "requests": len(records),
        "classes": {name: asdict(summary) for name, summary in classes.items()},
        "first_tokens": {str(bucket): asdict(figures) for bucket, figures in first.items()},
        "attribution": asdict(rounds) if rounds is not None else None,
        "hops": [asdict(hop) | {"whole": hop.whole} for hop in found],
        "decode_keep_warm": keep_warm_of(events),
    }
    (out_dir / RESULT_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    text = summary_text(settings, classes, found, digests=args.frame_digests or args.frame_payloads)
    text = f"{label.value}{': ' + '; '.join(reasons) if reasons else ''}\n{text}"
    (out_dir / SUMMARY_FILE).write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    if args.frame_payloads:
        # invariant: every stage's payload record is whole, no frame lost and each entry its digest's, or
        # `PayloadRecordError` names the record before the run passes; the remote stages' came back proven
        for folder in payload_folders(out_dir / RING_DIR, node_ids):
            read_payload_record(folder)
    whole = all(hop.whole for hop in found)
    return EXIT_PASS if whole and len(records) == len(asked) else EXIT_FAIL


def keep_warm_of(events: Sequence[Sequence[dict[str, object]]]) -> list[bool]:
    """Each stage's decode keep-warm, the tail's included, in ring order, as its `transport.endpoint.bound` says."""
    bound = EventName.TRANSPORT_ENDPOINT_BOUND.value
    return [bool(event["decode_keep_warm"]) for record in events for event in record if event["event_name"] == bound]


def event_records(ring_dir: Path, node_ids: Sequence[str]) -> list[Path]:
    """Each stage's event record: the remote stages' copied back, the tail's its own."""
    return [
        *(ring_dir / node_id / RECORD / EVENTS_FILE for node_id in node_ids[:-1]),
        ring_dir / node_ids[-1] / EVENTS_FILE,
    ]


def payload_folders(ring_dir: Path, node_ids: Sequence[str]) -> list[Path]:
    """Each stage's frame payload record: the remote stages' copied back, the tail's its own."""
    folders = [ring_dir / node_id / RECORD / PAYLOADS_DIR for node_id in node_ids[:-1]]
    return [*folders, ring_dir / node_ids[-1] / PAYLOADS_DIR]


def main(argv: Sequence[str]) -> int:
    """Run one command and return its exit status."""
    args = parse_arguments(argv)
    match args.command:
        case "run":
            return run(args)
        case "identity":
            return identity.main(args.on, args.off)
        case "compare":
            return compare.main(args.blocks, args.runs)
        case _:
            fitted = fit(
                read_workload(args.workload), vocab_size=args.vocab_size, max_prompt_tokens=args.max_prompt_tokens
            )
            write_workload(fitted, args.out)
            return EXIT_PASS


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
