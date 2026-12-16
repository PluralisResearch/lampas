"""The previous engine, wan-pp (the engine that measured the reference rates), as its frozen runs left
it: its records scored by the ring driver's own rules, its rounds read from its round log, and a ring run of the
identity panel compared with the outputs it saved, so its rates are judged as the ring's are and X2's projection
(`pluralis.testing.projection`) reads its rounds.

    python -m pluralis.testing.previous_engine score --manifest FILE --client FILE [--client FILE ...]
        [--round-log FILE ...] [--hops FILE --address HOST:PORT ...] [--workload FILE] --out DIR [--arm NAME --block B]
    python -m pluralis.testing.previous_engine identity --run DIR --saved FILE --record FILE

The manifest is one of the frozen runtime manifests (`v4ring-runtime/2`) the previous harness ran under, read only when
its SHA-256 is one of FROZEN's (WANPP-1): V4 Flash 0731's of 2026-10-01 (wan-pp 020a01c, partition [15, 16, 12], K =
5), the test kit's copy of it, and V4 Pro 0813's of 2026-09-29 (wan-pp 020a01c, eleven stages, K = 3, the run that
measured 11.27 tok/s). Scoring
reads its engine's commit, its cut, K and the stop ids from it, so no model is named here.

Scoring (WANPP-2). The client's records (`client.jsonl`, one `request` line per request with every round's reply
time in ns on the client's monotonic clock, the tokens it delivered, the drafts it offered and kept, and whether it
ended the request) become the driver's records (`requests.jsonl`, `bench_results.RequestRecord`'s fields), each
request's deliveries its rounds that delivered a token, its first token its first delivery less its start; the result
holds the classes by `bench_results.summaries`, the first tokens by `metrics.first_tokens`, the label by
`metrics.run_label` and the attribution, so `bench compare` reads this arm's runs as the ring's. The attribution reads
wan-pp's round log (`V4_ROUND_LOG`, a `frame` line per stage per round): each stage's `receive` (readable to received),
`compute` (received to the frame sent off, the tail's to its verify rows ready) and `egress` (the send), the tail's
`draft` (rows ready to the drafter done), and `network`, the round on the client's clock less them
(`attribution.attributed`). A request that failed is counted apart and never rated.

Identity (WANPP-3). `identity` compares a ring run of the identity panel with the outputs the previous engine saved
for it (the record, `identity-k5.json`, names the panel; the saved run, its `client.jsonl`, holds the tokens), each
prompt's tokens from the first: the share identical, and each other prompt's first divergent position.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, cast

import msgspec

from pluralis.cli import attribution, metrics
from pluralis.cli.bench_results import REQUESTS_FILE, RESULT_FILE, RequestRecord, summaries
from pluralis.cli.link_shape import read_part_gate
from pluralis.cli.ring_cut import stage_roles
from pluralis.cli.workload import prompt_digest, read_workload

# why: the frozen runtime manifests this arm repeats, by SHA-256, each a measured ring's `frozen/runtime-manifest.json`
# named by its model and its run, and the test kit's copy of Flash's, cut to the fields a reader decodes
FROZEN: Final = {
    "e826cd015df73861c9b929baaac456cb058c8c8420a1b3b85e5908d9e36f8ec4": "V4 Flash 0731, 2026-10-01",
    "a0ec3d57d7b6d096da149638d41db6f263f2639f0c16990d2b946583fd941505": "V4 Flash 0731, 2026-10-01, the kit's copy",
    "2bdac7dd8818e4ec4d3e05abaa93f73ee77d71701f2f161330c7314380e93e30": "V4 Pro 0813, 2026-09-29, K = 3",
}
_NS_PER_S, _NS_PER_MS = 1e9, 1e6
EXIT_PASS: Final = 0


class Engine(msgspec.Struct, frozen=True):
    """The engine a manifest froze: its repository and commit."""

    repo: str
    commit: str


class Sampling(msgspec.Struct, frozen=True):
    """The manifest's sampling, its K among it."""

    K: int


class Frozen(msgspec.Struct, frozen=True):
    """The fields of a frozen runtime manifest that scoring and the projection read."""

    schema: str
    partition: tuple[int, ...]
    sampling: Sampling
    eos_ids: tuple[int, ...]
    engine: Engine


class UnfrozenManifestError(ValueError):
    """A manifest whose SHA-256 is none of FROZEN's."""

    def __init__(self, path: Path, digest: str) -> None:
        super().__init__(f"{path}: SHA-256 {digest} is no frozen manifest this arm repeats; nothing is set up")


def read_frozen(path: Path) -> Frozen:
    """The frozen manifest in `path`; `UnfrozenManifestError` unless its bytes are one FROZEN pins."""
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest not in FROZEN:
        raise UnfrozenManifestError(path, digest)
    return msgspec.json.decode(data, type=Frozen)


def score(
    frozen: Frozen,
    clients: Sequence[Path],
    out: Path,
    *,
    round_logs: Sequence[Path] = (),
    label: tuple[metrics.Label, tuple[str, ...]] = (metrics.Label.WORKING_CHECK, ("no gate record",)),
    named: tuple[str | None, int | None] = (None, None),
    prompts: Mapping[str, Sequence[int]] | None = None,
) -> list[RequestRecord]:
    """Write the run folder `out` from the client's records, each request named by the arm and block `named`, its
    prompt's digest from `prompts`, the workload's ids by request id, when given: `requests.jsonl` and the result."""
    lines = [json.loads(line) for path in clients for line in path.read_text(encoding="utf-8").splitlines()]
    requests = [line for line in lines if line.get("kind") == "request"]
    arm, block = named
    records = [record_of(line, named, (prompts or {}).get(str(line["id"]))) for line in requests if line.get("ok")]
    rounds = round_attribution(requests, round_logs, len(frozen.partition)) if round_logs else None
    out.mkdir(parents=True, exist_ok=False)
    (out / REQUESTS_FILE).write_text("".join(json.dumps(asdict(r)) + "\n" for r in records), encoding="utf-8")
    first = metrics.first_tokens([(r.gates_label, r.prompt_tokens, r.first_token_s) for r in records])
    result = {
        "label": label[0].value,
        "label_reasons": list(label[1]),
        "engine": {"repo": frozen.engine.repo, "commit": frozen.engine.commit},
        "settings": {
            "draft_length": frozen.sampling.K,
            "arm": arm,
            "block": block,
            "stop_token_ids": list(frozen.eos_ids),
        },
        "requests": len(records),
        "failed": len(requests) - len(records),
        "classes": {name: asdict(found) for name, found in summaries(records, frozen.sampling.K).items()},
        "first_tokens": {str(bucket): asdict(figures) for bucket, figures in first.items()},
        "attribution": asdict(rounds) if rounds is not None else None,
    }
    (out / RESULT_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return records


def record_of(
    line: Mapping[str, object], named: tuple[str | None, int | None], prompt: Sequence[int] | None
) -> RequestRecord:
    """The driver's record of one finished request of the client, named by the arm and block `named`: its deliveries
    the rounds that delivered a token, each at its reply in seconds from the request's start, its decode rounds as
    (offered, kept, delivered), and its prompt's digest from `prompt`, None when the records hold no prompt ids."""
    arm, block = named
    rounds = cast("list[dict[str, object]]", line["rounds"])
    start_ns = int(cast("int", line["t_start"]))
    found = [
        metrics.Delivery(
            at_s=(int(cast("int", r["t_reply"])) - start_ns) / _NS_PER_S, tokens=int(cast("int", r["emitted"]))
        )
        for r in rounds
        if r.get("emitted")
    ]
    tokens = tuple(cast("list[int]", line.get("tokens") or ()))
    return RequestRecord(
        id=str(line["id"]),
        occurrence=int(cast("int", line.get("occurrence", 0))),
        gates_label=str(line["gates_label"]),
        prompt_sha256=prompt_digest(prompt) if prompt is not None else None,
        prompt_tokens=int(cast("int", line.get("prompt_tokens", 0))),
        max_new_tokens=int(cast("int", line.get("max_new", 0))),
        temperature=float(cast("float", line.get("temp", 0.0))),
        top_p=float(cast("float", line.get("top_p", 1.0))),
        seed=int(cast("int", line.get("seed", 0))),
        session_id=str(line.get("job", line["id"])),
        finish="stop" if rounds and rounds[-1].get("stop") else "length",
        tokens=tokens,
        committed=sum(d.tokens for d in found),
        deliveries=len(found),
        first_delivery_tokens=found[0].tokens if found else 0,
        t_first_s=found[0].at_s if found else None,
        t_last_s=found[-1].at_s if found else None,
        rate_tok_s=metrics.interval_rate(found),
        first_token_s=found[0].at_s if found else None,
        ttft_s=None,
        effective_tok_s=None,
        prefill_chunks=sum(r.get("kind") == "prefill" for r in rounds),
        rounds=tuple(
            (int(cast("int", r["offered"])), int(cast("int", r["n"])), int(cast("int", r["emitted"])))
            for r in rounds
            if r.get("kind") == "round"
        ),
        arm=arm,
        block=block,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class LoggedRound:
    """One decode round of the previous engine that every stage logged: the positions before it and those it carried
    (the head's frame's `start_pos` and `s`, None where the log holds neither), its span on the client's clock and its
    parts in ms, and the drafts the client offered and kept, the tokens it committed and whether it ended its
    request."""

    context: int | None
    positions: int | None
    round_ms: float
    parts: Mapping[str, float]
    offered: int
    accepted: int
    committed: int
    terminal: bool


def logged_rounds(
    requests: Sequence[Mapping[str, object]], round_logs: Sequence[Path], stages: int
) -> list[LoggedRound]:
    """The decode rounds of `requests` that every stage's round log, in ring order, holds a frame of; a round some
    stage did not log is left out."""
    frames: list[dict[tuple[str, int], dict[str, int]]] = []
    for path in round_logs:
        found: dict[tuple[str, int], dict[str, int]] = {}
        for raw in path.read_text(encoding="utf-8").splitlines():
            frame = json.loads(raw)
            if frame.get("kind") == "frame" and frame.get("rid") is not None:
                found[str(frame["job"]), int(frame["rid"])] = frame
        frames.append(found)
    roles = stage_roles(stages)
    rounds: list[LoggedRound] = []
    for request in requests:
        for r in cast("list[dict[str, int | str]]", request.get("rounds") or []):
            key = (str(request.get("job")), int(r["rid"]))
            logged = [stage.get(key) for stage in frames]
            if r.get("kind") != "round" or any(frame is None for frame in logged):
                continue
            parts: dict[str, float] = {}
            for index, frame in enumerate(cast("list[dict[str, int]]", logged)):
                parts |= _frame_parts(roles[index], frame, tail=index == stages - 1)
            head = cast("dict[str, int]", logged[0])
            rounds.append(
                LoggedRound(
                    context=head.get("start_pos"),
                    positions=head.get("s"),
                    round_ms=(int(r["t_reply"]) - int(r["t_send0"])) / _NS_PER_MS,
                    parts=parts,
                    offered=int(r.get("offered", 0)),
                    accepted=int(r.get("n", 0)),
                    committed=int(r.get("emitted", 0)),
                    terminal=bool(r.get("stop")),
                )
            )
    return rounds


def round_attribution(
    requests: Sequence[Mapping[str, object]], round_logs: Sequence[Path], stages: int
) -> attribution.Attribution | None:
    """The attribution of the decode rounds of `requests` that every stage's round log holds (`logged_rounds`)."""
    found = logged_rounds(requests, round_logs, stages)
    return attribution.attributed("previous", [(r.round_ms, r.parts) for r in found])


def _frame_parts(role: str, frame: Mapping[str, int], *, tail: bool) -> dict[str, float]:
    """One stage's frame of the round log as parts in ms: receive, compute (the tail's to its verify rows), its
    draft on the tail, and egress."""
    receive = (frame["t_recv"] - frame["t_ready"]) / _NS_PER_MS
    egress = (frame["t_send1"] - frame["t_send0"]) / _NS_PER_MS
    if not tail:
        return {
            f"{role}.receive": receive,
            f"{role}.compute": (frame["t_send0"] - frame["t_recv"]) / _NS_PER_MS,
            f"{role}.egress": egress,
        }
    return {
        f"{role}.receive": receive,
        f"{role}.compute": (frame["t_logits"] - frame["t_recv"]) / _NS_PER_MS,
        f"{role}.draft": (frame["t_send0"] - frame["t_logits"]) / _NS_PER_MS,
        f"{role}.egress": egress,
    }


class Saved(msgspec.Struct, frozen=True):
    """A request line of the previous engine's saved run, the fields the identity diagnostic reads."""

    id: str
    occurrence: int = 0
    tokens: tuple[int, ...] | None = None


class SavedPanel(msgspec.Struct, frozen=True):
    """The saved identity record: each panel prompt's row."""

    rows: tuple[dict[str, object], ...]


def saved_identity(run: Path, saved: Path, record: Path) -> dict[str, object]:
    """Each panel prompt of the ring's run `run` against the previous engine's saved tokens for it: identical, or its
    first divergent position (the shorter length when one is a prefix of the other), and the share identical; a panel
    prompt the ring did not serve is named as missing."""
    panel = [str(row["id"]) for row in msgspec.json.decode(record.read_bytes(), type=SavedPanel).rows]
    requests = list(map(json.loads, saved.read_text(encoding="utf-8").splitlines()))
    found = [msgspec.convert(line, type=Saved) for line in requests if line.get("kind") == "request"]
    theirs = {s.id: s.tokens or () for s in found if not s.occurrence}
    ours = {
        str(line["id"]): tuple(cast("list[int]", line["tokens"]))
        for line in map(json.loads, (run / REQUESTS_FILE).read_text(encoding="utf-8").splitlines())
        if not line.get("occurrence")
    }
    rows: list[dict[str, object]] = []
    for prompt in panel:
        a, b = ours.get(prompt), theirs.get(prompt, ())
        diverged = None if a is None else next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
        if a is not None and diverged is None and len(a) != len(b):
            diverged = min(len(a), len(b))
        rows.append(
            {
                "id": prompt,
                "served": a is not None,
                "identical": a is not None and diverged is None,
                "first_divergence": diverged,
            }
        )
    identical = sum(bool(row["identical"]) for row in rows)
    return {"compared": len(rows), "identical": identical, "share_identical": identical / len(rows), "rows": rows}


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of `score` and `identity`."""
    parser = argparse.ArgumentParser(
        prog="python -m pluralis.testing.previous_engine", description="wan-pp's records."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    scoring = commands.add_parser("score", help="write a run folder from the client's records")
    scoring.add_argument("--manifest", type=Path, required=True, help="the frozen runtime manifest")
    scoring.add_argument("--client", type=Path, action="append", required=True, help="a client.jsonl")
    scoring.add_argument("--round-log", type=Path, action="append", default=[], help="a stage's round log, in order")
    scoring.add_argument("--hops", type=Path, help="the gate record of the ring's hops, which labels the run")
    scoring.add_argument("--address", action="append", default=[], help="each stage's HOST:PORT, in ring order")
    scoring.add_argument("--out", type=Path, required=True, help="a new run folder")
    scoring.add_argument("--workload", type=Path, help="the workload the client served, for each prompt's digest")
    scoring.add_argument("--arm", help="the paired plan's arm this run served")
    scoring.add_argument("--block", type=int, help="the paired plan's block this run served")
    comparing = commands.add_parser("identity", help="compare a ring run of the panel with the saved outputs")
    comparing.add_argument("--run", type=Path, required=True, help="the ring's greedy run of the panel")
    comparing.add_argument("--saved", type=Path, required=True, help="the previous engine's saved client.jsonl")
    comparing.add_argument("--record", type=Path, required=True, help="its identity record, naming the panel")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Run one command; a manifest no pin names is refused before any record is read."""
    args = parse_arguments(argv)
    if args.command == "identity":
        found = saved_identity(args.run, args.saved, args.record)
        (args.run / "identity-saved.json").write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(f"{found['identical']} of {found['compared']} identical\n")
        return EXIT_PASS
    frozen = read_frozen(args.manifest)
    gate = read_part_gate(args.hops.read_bytes()) if args.hops is not None else None
    label = metrics.run_label(gate, args.address)
    prompts = {line.id: line.prompt_ids for line in read_workload(args.workload)} if args.workload else None
    named = (args.arm, args.block)
    score(frozen, args.client, args.out, round_logs=args.round_log, label=label, named=named, prompts=prompts)
    return EXIT_PASS


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
