"""A preregistration's record: `record.json` in each attempt's run folder, JSON version 1, replaced whole after every
part and at the end, written and read here alone.

It holds the preregistration verbatim with the SHA-256 of its bytes; each attempt, the earlier ones copied from the
record the run built on, with its run, owner, commit, store, the seed's words, the ring it placed and how it ended; and
each part by its name. A part's entry holds its status (`measured`, `check failed`, `ended short`, `stopped` or `not
run`), the sampling asked and the sampling the coordinator admitted, as each request's record keeps it, the requests
planned, recorded and held from an earlier attempt, and for each attempt whose records it counts the run, the epoch
(the ring id and stages of the ring's manifest its records hold), the hops of the gate it was sent behind, the decode
keep-warm each stage's endpoint bound with, the tail's included, as its result names it, the requests it recorded, the
SHA-256 of each file read and the ring it ran on, its label and decode rounds, alike for an attempt that ended short
(`served_by`); once measured, the first tokens by bucket of uncached prompt tokens for the TTFT part, the report of its
classes under the label of every ring that served it (`bench_report.part_report`, `part_rings.part_label`): each
class's rate per sequence at p50 and p10 with the median's one-sided 95% lower bound and the floor's verdict where a
floor applies, E[C], accepted drafts per round, the share accepted, first-draft acceptance and survival; the tail's
output checks of every output it counts, held ones among them, each fault with the requests flagged for it
(`outputs_checked`); each request's counts a rerun's judge pairs (`judge_record`); and why its check failed, or why its
records didn't read, when either happened. The sampling is a temperature, a top-p and a drafting rule, asked as the
part names them and admitted as each request's record keeps them; a part that asks one and is admitted at another fails
its check, as does a part whose stages started with another decode keep-warm than it asked. Every figure is read from
the part's records proven home (`ring_part.brought_home`), its archive unpacked within the bounds a resume reads
(`unpacked`). A rerun finds every run folder whose record names its preregistration's SHA-256 and the same published
record, or none (`records_of`), and builds on the newest unless that one holds a published record's verdict (`judge`),
which ends its line (`built_on`). Beside the record, `outputs.jsonl` holds each output of every part the attempt
measured, one line each, so a reader can judge whether its text makes sense (`kept_outputs`).
"""

import gzip
import hashlib
import tarfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Final, Literal

import msgspec

from pluralis.cli import attribution, bench_report, metrics, models, part_bytes, runs
from pluralis.cli.bench_report import PartError
from pluralis.cli.bench_results import REQUESTS_FILE, RESULT_FILE, RING_DIR, joined_requests
from pluralis.cli.durable import replaced
from pluralis.cli.gpu_stage import MODELS
from pluralis.cli.judge_record import Counted, Judged, Published, Rebuilt, counted
from pluralis.cli.link_shape import read_part_gate
from pluralis.cli.part_bytes import kept_bounds
from pluralis.cli.part_pull import SO_FAR
from pluralis.cli.part_resume import ARCHIVE_ERRORS, ARCHIVE_MEMBERS, Capped, held_records, key
from pluralis.cli.part_rings import Ring, part_label, part_rounds, ring_of
from pluralis.cli.plan import PlanError
from pluralis.cli.prereg import CheckRule, PartAsked
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_cut import MANIFEST_FILE
from pluralis.cli.ring_part import HOPS, MAIN, OUTPUT_CHECKS, RECORDS, RESUMED, read_session
from pluralis.cli.ring_setup import ARCHIVE
from pluralis.contracts.errors import ContractError
from pluralis.contracts.scalars import Identifier

RECORD_FILE: Final = part_bytes.RECORD_FILE
OUTPUTS_FILE: Final = "outputs.jsonl"
MEASURED, CHECK_FAILED, ENDED_SHORT, STOPPED, NOT_RUN = "measured", "check failed", "ended short", "stopped", "not run"
# why: the finishes a check part's requests may end on; a cancel means the request never ran to its end
FINISHED: Final = frozenset(models.engine().finished)
# units: thousandths, the coordinator's unit for an admitted temperature and top-p
MILLI: Final = 1000
# why: the output checks' faults a check part may hold none of, an output the stream can't decode or a special token
# where the template writes none (`pluralis.testing.output_checks.Fault`, which imports the tokenizers this package
# doesn't); the others, repetition among them, are recorded and not judged
JUDGED_FAULTS: Final = ("invalid_utf8", "special_token")


class Sampling(msgspec.Struct, frozen=True, kw_only=True):
    """A temperature, a top-p and a drafting rule as the engine spells it (`sampled` or `point_mass`), each None for
    the workload's or the ring's own."""

    temperature: float | None = None
    top_p: float | None = None
    drafting_rule: str | None = None


class OutputChecks(msgspec.Struct, frozen=True, kw_only=True):
    """The tail's output checks of the requests one attempt served: the outputs checked, and for each fault the
    requests flagged for it, each as its id and occurrence."""

    outputs: int
    flagged: dict[str, tuple[str, ...]]


class _Fault(msgspec.Struct, frozen=True):
    """The field of an output check's flag the record reads."""

    fault: str


class _Checked(msgspec.Struct, frozen=True):
    """The fields of one output's checks the record and the outputs read."""

    id: str
    occurrence: int
    gates_label: str
    finish: str
    tokens: tuple[int, ...]
    text: str
    flags: tuple[_Fault, ...]


class _Checks(msgspec.Struct, frozen=True):
    """The fields of the output checks' result the record reads (`pluralis.testing.output_checks.main`)."""

    outputs: int
    checked: tuple[_Checked, ...]


class Output(msgspec.Struct, frozen=True, kw_only=True):
    """One output in OUTPUTS_FILE: the part that served it, its request's id and occurrence, its class, its finish,
    the committed token ids its client received, its stop token last when it stopped on one, and their text in the
    model's own tokenizer, special tokens kept, as the tail's output checks decode it."""

    part: str
    id: str
    occurrence: int
    gates_label: str
    finish: str
    tokens: tuple[int, ...]
    text: str


class Hop(msgspec.Struct, frozen=True, kw_only=True):
    """One hop of a part's gate: its ends as `src->dst` and its median connect time in ms, None when unmeasured."""

    link: str
    median_ms: float | None


class Epoch(msgspec.Struct, frozen=True, kw_only=True):
    """The ring a part's records name: its ring id and its stages' node ids in ring order."""

    ring_id: str
    stages: tuple[str, ...]


class _Node(msgspec.Struct, frozen=True):
    """The field of a ring manifest's stage the record reads, a node id as the manifest's contract gives it, so the
    tail's round records are a path inside the part's folder (`part_rings.ring_of`)."""

    node_id: Identifier


class _Manifest(msgspec.Struct, frozen=True):
    """The fields of a ring's manifest (`manifests.write_manifest`) that name its epoch."""

    ring_id: str
    stages: tuple[_Node, ...]


class _Result(msgspec.Struct, frozen=True, kw_only=True):
    """The field of a part's result the record reads: the decode keep-warm each stage's endpoint bound with."""

    decode_keep_warm: tuple[bool, ...] = ()


class Served(msgspec.Struct, frozen=True, kw_only=True):
    """What one attempt served of a part (`served_by`): the attempt's run id, the epoch its records name (None when
    they name none), the hops of the gate it was sent behind and the gate record's SHA-256 (none when it passed none),
    the requests it recorded itself, the SHA-256 of each record file read, by its path in the part's folder, the
    decode keep-warm each stage's endpoint bound with, the tail's included, in ring order, as its result names it (none
    when no result came home), and the ring it ran on, its label, the bar its gate held it to and its decode rounds
    (`part_rings.Ring`; None when its records didn't read)."""

    run_id: str
    epoch: Epoch | None
    hops: tuple[Hop, ...]
    gate_sha256: str | None
    recorded: int
    files: dict[str, str]
    keep_warm: tuple[bool, ...] = ()
    ring: Ring | None = None


class PartRecord(msgspec.Struct, frozen=True, kw_only=True):
    """A part's entry (the module's fields), once measured with each request it counts (`Counted`) and the mean
    decode round in ms with its lap, the round less every stage's own time and the tail's verify and draft, of the
    rings that served those requests (`part_rings.part_rounds`), each stage's time on its own clock."""

    status: str
    asked: Sampling
    admitted: tuple[Sampling, ...] = ()
    planned: int
    recorded: int = 0
    held: int = 0
    served: tuple[Served, ...] = ()
    report: bench_report.PartReport | None = None
    ttft_clock: str | None = None
    first_tokens: dict[int, metrics.FirstTokens] | None = None
    output_checks: OutputChecks | None = None
    check: tuple[str, ...] = ()
    requests: tuple[Counted, ...] = ()
    round_ms: float | None = None
    lap_ms: float | None = None


class Stage(msgspec.Struct, frozen=True, kw_only=True):
    """One stage of an attempt's ring: its role, its box's name, provider, instance and location."""

    role: str
    name: str
    provider: str
    instance: str | None
    location: str


class Extended(msgspec.Struct, frozen=True, kw_only=True):
    """An extension the run read as confirmed: when it was confirmed, the rental's deadline it moved to, in UTC, and
    the run's cap in USD it set, None for a run with none."""

    utc: str
    deadline_utc: str
    max_usd: float | None = None


class Attempt(msgspec.Struct, frozen=True, kw_only=True):
    """One run of the preregistration: its run id, which names its run folder beside the others (`records_of`), its
    start and end in UTC, the owner, commit and store, the seed's words as the record keeps them (`runs.kept_words`),
    the rental's deadline with each confirmed extension and the cap it set, the ring with its modelled lap, each
    stage's weights fetch in bytes and in seconds by box name, the spend at the minute watch's last look, in USD, and
    how it ended."""

    run_id: str
    started_utc: str
    ended_utc: str | None = None
    owner: str
    commit: str
    store: str
    seed: tuple[str, ...]
    deadline_utc: str | None = None
    ring: tuple[Stage, ...] = ()
    extensions: tuple[Extended, ...] = ()
    lap_ms: float | None = None
    fetched_bytes: dict[str, int] = {}
    fetched_s: dict[str, float] = {}
    spent_usd: float | None = None
    outcome: str | None = None


class Record(msgspec.Struct, frozen=True, kw_only=True):
    """A preregistration's record (the module's fields); `complete` once every part is measured. A rerun of a
    published record names it and, once judged, holds the verdict; a record judged again names the one it came from."""

    version: Literal[1]
    preregistration: msgspec.Raw
    preregistration_sha256: str
    attempts: tuple[Attempt, ...]
    parts: dict[str, PartRecord]
    complete: bool
    published: Published | None = None
    judged: Judged | None = None
    rebuilt: Rebuilt | None = None


def write_record(run_dir: Path, record: Record) -> None:
    """The record in `run_dir`, whole and on the disk itself."""
    replaced(run_dir / RECORD_FILE, msgspec.json.format(msgspec.json.encode(record)).decode() + "\n")


def read_record(run_dir: Path) -> Record | None:
    """The record in `run_dir`, None when there is none. Each record is written whole (`write_record`), so one that
    doesn't decode is damage, and `msgspec.DecodeError` says so."""
    path = run_dir / RECORD_FILE
    return msgspec.json.decode(path.read_bytes(), type=Record) if path.is_file() else None


def records_of(root: Path, sha256: str, published: Published | None) -> list[tuple[Path, Record]]:
    """Every run folder under `root` whose record names the preregistration of `sha256` and reruns `published`, None
    for a preregistration's own run, with that record, the newest first by its record's last attempt's start. So a
    rerun of a published record never builds on the run that measured it."""
    found = [
        (folder, record)
        for folder in (root.iterdir() if root.is_dir() else ())
        if (record := read_record(folder)) is not None
        and (record.preregistration_sha256, record.published) == (sha256, published)
    ]
    return sorted(found, key=lambda held: held[1].attempts[-1].started_utc, reverse=True)


def built_on(found: Sequence[tuple[Path, Record]]) -> tuple[Path, Record] | None:
    """The record a rerun builds on among `found`, newest first (`records_of`): the newest while it holds no verdict,
    else none. Each record copies the attempts and parts of the one it built on, so every older record is a stale copy
    of part of the newest or a line a verdict ended, and a choice that reaches past the newest reads one of those."""
    newest = found[0] if found else None
    return newest if newest is not None and newest[1].judged is None else None


def wall_hours(record: Record) -> float:
    """The record's measured wall time in hours, each ended attempt's from its start to its end, placement and loading
    included."""
    seconds = sum(
        (datetime.fromisoformat(attempt.ended_utc) - datetime.fromisoformat(attempt.started_utc)).total_seconds()
        for attempt in record.attempts
        if attempt.ended_utc is not None
    )
    return seconds / 3600


def unpacked(archive: Path, into: Path, room_bytes: int) -> None:
    """The gzip tar `archive` of a part's records, which a rented box wrote, unpacked into `into` in one pass, each
    member a regular file or folder whose name stays inside `into` (tarfile's `data` filter); `PreconditionError`, with
    nothing unpacked past the bound, for an archive that unpacks to more than `room_bytes`, the most the part's records
    may hold (`part_bytes.Bounds`), or holds more than ARCHIVE_MEMBERS members."""
    refusal = f"{archive} unpacks to more than {room_bytes} B, the most the part's records may hold"
    with (
        gzip.open(archive, "rb") as raw,
        tarfile.open(fileobj=Capped(raw, room_bytes, refusal), mode="r|") as packed,
    ):
        for index, member in enumerate(packed):
            if index == ARCHIVE_MEMBERS:
                reason = f"{archive} holds more than {ARCHIVE_MEMBERS} members, the most a record reads"
                raise PreconditionError(reason)
            if member.isfile() or member.isdir():
                packed.extract(member, path=into, filter="data")


def gate_of(gate: Path) -> tuple[tuple[Hop, ...], str | None]:
    """The hops of the gate record `gate`, a part's copy of the one it was sent behind (`ring_part.sent_part`), and
    its SHA-256; none when the part kept no copy, since it never passed its gate."""
    if not gate.is_file():
        return (), None
    data = gate.read_bytes()
    record = read_part_gate(data)
    hops = tuple(Hop(link=f"{hop.src}->{hop.dst}", median_ms=hop.median_ms) for hop in record.hops)
    return hops, hashlib.sha256(data).hexdigest()


def epoch_of(manifest: Path) -> Epoch | None:
    """The epoch the ring's manifest `manifest` names, which `bench run` writes beside its records before it serves
    (`cross_box.cross_box_ring`): its ring id and its stages' node ids in ring order; None when the records hold no
    manifest, a part lost before its ring was up."""
    if not manifest.is_file():
        return None
    ring = msgspec.json.decode(manifest.read_bytes(), type=_Manifest)
    return Epoch(ring_id=ring.ring_id, stages=tuple(stage.node_id for stage in ring.stages))


def served_by(folder: Path, main: Path, run_id: str, recorded: int, read: Sequence[Path]) -> Served:
    """What the attempt `run_id` served of the part in `folder`, read from what it left here, alike whether the part
    was measured or ended short: the epoch of the ring's manifest its records in `main` hold (`epoch_of`), the hops of
    the gate it was sent behind (`gate_of`), the requests it recorded itself, `recorded`, the SHA-256 of each file
    read, `read`, the manifest and the gate's copy, by its path in `folder`, a file the attempt never left omitted, the
    decode keep-warm its result names, none when no result came home, and the ring it ran on (`part_rings.ring_of`)."""
    manifest, gate = main / RING_DIR / MANIFEST_FILE, folder / HOPS
    hops, gate_sha256 = gate_of(gate)
    files = {
        str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (*read, manifest, gate)
        if path.is_file()
    }
    result = main / RESULT_FILE
    keep_warm = msgspec.json.decode(result.read_bytes(), type=_Result).decode_keep_warm if result.is_file() else ()
    epoch = epoch_of(manifest)
    tail = epoch.stages[-1] if epoch is not None and epoch.stages else None
    return Served(
        run_id=run_id,
        epoch=epoch,
        hops=hops,
        gate_sha256=gate_sha256,
        recorded=recorded,
        files=files,
        keep_warm=keep_warm,
        ring=ring_of(folder, main, run_id, tail),
    )


def outputs_checked(model_id: str) -> bool:
    """Whether a part on a ring of `model_id` asks the tail for its output checks (`ring_part.output_checks`): a model
    whose stages fetch its checkpoint (`gpu_stage.MODELS`), the last one with the tokenizer it pins."""
    return model_id in MODELS and models.model(model_id).tokenizer


def sampling_of(asked: PartAsked) -> Sampling:
    """The sampling the part `asked` names, its drafting rule as the engine spells it."""
    rule = asked.drafting_rule.replace("-", "_") if asked.drafting_rule is not None else None
    return Sampling(temperature=asked.temperature, top_p=asked.top_p, drafting_rule=rule)


def checks_of(path: Path) -> OutputChecks:
    """The output checks the tail wrote to `path`, each fault with the requests it flagged."""
    checks = msgspec.json.decode(path.read_bytes(), type=_Checks)
    flagged: dict[str, list[str]] = {}
    for checked in checks.checked:
        for fault in dict.fromkeys(flag.fault for flag in checked.flags):
            flagged.setdefault(fault, []).append(f"{checked.id}#{checked.occurrence}")
    return OutputChecks(outputs=checks.outputs, flagged={fault: tuple(ids) for fault, ids in sorted(flagged.items())})


def kept_outputs(run_dir: Path, ring_dir: Path, name: str) -> None:
    """The outputs of the part `name` on the session in `ring_dir`, as its records unpacked by `measured` hold the
    tail's output checks of them, added to OUTPUTS_FILE in `run_dir` with the part's name, the file replaced whole;
    none for a part that kept no output checks, as a model's parts ask for none (`outputs_checked`)."""
    checks = ring_dir / "parts" / name / MAIN / OUTPUT_CHECKS
    if not checks.is_file():
        return
    path = run_dir / OUTPUTS_FILE
    lines = [path.read_text(encoding="utf-8")] if path.is_file() else []
    for checked in msgspec.json.decode(checks.read_bytes(), type=_Checks).checked:
        output = Output(
            part=name,
            id=checked.id,
            occurrence=checked.occurrence,
            gates_label=checked.gates_label,
            finish=checked.finish,
            tokens=checked.tokens,
            text=checked.text,
        )
        lines.append(msgspec.json.encode(output).decode() + "\n")
    replaced(path, "".join(lines))


def planned_requests(workload: Path) -> int:
    """The requests a workload plans: its lines that hold anything."""
    return sum(1 for line in workload.read_bytes().splitlines() if line.strip())


def measured(  # why: the part's session folder, its asking and rule, its plan, the attempt's run and the earlier entry
    ring_dir: Path,
    asked: PartAsked,
    rule: CheckRule | None,
    planned: int,
    run_id: str,
    earlier: PartRecord | None,
) -> PartRecord:
    """The entry of the part `asked`, which ended with status 0 on the session in `ring_dir`: its records unpacked from
    the archive its end brought home, read as the report reads them (`bench_report.read_part`), this attempt
    (`served_by`) after `earlier`'s attempts, those of the earlier entry it resumed, the part reported against the
    model's floor (`bench_report.part_report`) under the label of every ring that served its requests and its round and
    lap pooled over them (`part_rings`), and the tail's output checks when the model's parts ask for them
    (`outputs_checked`); `check failed` when the admitted sampling isn't the asked one (`sampling_problems`), its
    stages started with another decode keep-warm than it asked (`keep_warm_problems`) or, given the check rule `rule`,
    the part doesn't meet it (`check_problems`). `PreconditionError`, `bench_report.PartError`, `msgspec.DecodeError`,
    `ContractError` or `OSError` for records that don't read whole (UNREAD)."""
    folder = ring_dir / "parts" / asked.name
    unpacked(folder / RECORDS / ARCHIVE, ring_dir / "parts", kept_bounds(ring_dir, asked).total_bytes)
    run = bench_report.read_run(ring_dir)
    main = folder / MAIN
    part = bench_report.read_part(asked.name, main, run)
    held = part.held or ()
    every = part.requests
    sampled = {(record.temperature, record.top_p, record.drafting_rule) for record in every}
    checks = main / OUTPUT_CHECKS
    read = [main / RESULT_FILE, main / REQUESTS_FILE, folder / RECORDS / ARCHIVE, checks]
    # why: the held records are read only when the session records the part resumed (`bench_report.held_records`)
    read += [folder / RESUMED / REQUESTS_FILE] if part.held is not None else []
    served = served_by(folder, main, run_id, len(part.records), read)
    attempts = (*(earlier.served if earlier is not None else ()), served)
    report = bench_report.part_report(part, metrics.RATE_FLOORS_TOK_S.get(run.model_id), part_label(attempts))
    ring = part_rounds(asked.name, attempts)
    entry = PartRecord(
        status=MEASURED,
        asked=sampling_of(asked),
        admitted=tuple(Sampling(temperature=t, top_p=p, drafting_rule=r) for t, p, r in sorted(sampled)),
        planned=planned,
        recorded=len(every),
        held=len(held),
        served=attempts,
        report=report,
        output_checks=checks_of(checks) if checks.is_file() else None,
        requests=tuple(counted(record, part.result.settings.draft_length) for record in every),
        round_ms=ring.round_ms if ring is not None else None,
        lap_ms=ring.parts_ms[attribution.NETWORK] if ring is not None else None,
    )
    if asked.ttft:
        clock, first_tokens = bench_report.timed_first_tokens(part)
        entry = msgspec.structs.replace(entry, ttft_clock=clock, first_tokens=dict(first_tokens))
    finishes = [record.finish for record in every]
    checked = outputs_checked(run.model_id)
    judged = check_problems(entry, rule, finishes, checked=checked) if rule is not None else ()
    problems = (*sampling_problems(entry), *keep_warm_problems(asked, served), *judged)
    return msgspec.structs.replace(entry, status=CHECK_FAILED if problems else MEASURED, check=problems)


def sampling_problems(entry: PartRecord) -> tuple[str, ...]:
    """Why the sampling the coordinator admitted isn't the part's asked one: each of the temperature, top-p and
    drafting rule the part asked, with those admitted instead, the temperature and top-p at the coordinator's
    thousandths; none when every request was admitted as asked, or the part left the workload's or the ring's own."""
    problems: list[str] = []
    for field, word in (("temperature", "temperature"), ("top_p", "top-p"), ("drafting_rule", "drafting rule")):
        asked = getattr(entry.asked, field)
        admitted = sorted({getattr(sampling, field) for sampling in entry.admitted})
        expected = [round(asked * MILLI) / MILLI] if isinstance(asked, float) else [asked]
        if asked is not None and admitted != expected:
            problems.append(f"{word} {shown(asked)} asked, {', '.join(map(shown, admitted))} admitted")
    return tuple(problems)


def keep_warm_problems(asked: PartAsked, served: Served) -> tuple[str, ...]:
    """Why the part's stages didn't start with the decode keep-warm it asked: one problem naming what each stage
    started with when any stage started otherwise or none says; none when they all match or the part left it to the
    production switch."""
    if asked.keep_warm is None or set(served.keep_warm) == {asked.keep_warm}:
        return ()
    started = ", ".join(switch_said(ran) for ran in served.keep_warm) or "none named"
    return (f"decode keep-warm {switch_said(asked.keep_warm)} asked, its stages started with {started}",)


def switch_said(switch: bool) -> str:
    """A switch as a line says it."""
    return "on" if switch else "off"


def shown(value: float | str) -> str:
    """A sampling value as a line shows it: a number in its shortest form, a rule as it is."""
    return value if isinstance(value, str) else f"{value:g}"


def check_problems(entry: PartRecord, rule: CheckRule, finishes: Sequence[str], *, checked: bool) -> tuple[str, ...]:
    """Why a check part's entry fails `rule`: its outputs' problems (`output_problems`) or a class whose E[C] is under
    the rule's or unmeasured; none when it passes."""
    problems = list(output_problems(entry, finishes, checked=checked))
    classes: Mapping[str, bench_report.ClassReport] = entry.report.classes if entry.report is not None else {}
    for label, row in classes.items():
        e_c = row.summary.acceptance.expected_committed
        if e_c is None or e_c < rule.min_e_c:
            shown = "no tokens a step measured" if e_c is None else f"{e_c:.2f} tokens a step"
            problems.append(f"{label} has {shown}, under {rule.min_e_c:g}")
    return tuple(problems)


def output_problems(entry: PartRecord, finishes: Sequence[str], *, checked: bool) -> tuple[str, ...]:
    """Why a part's outputs aren't correct: requests unrecorded, a request finished other than by its stop token or its
    token limit, outputs flagged for a fault the check judges (JUDGED_FAULTS), or output checks, when the part asked
    for them (`checked`), that cover other than every output it recorded, held ones among them; none when they are."""
    problems: list[str] = []
    if entry.recorded < entry.planned:
        problems.append(f"{entry.recorded} of {entry.planned} requests recorded")
    if unfinished := sorted(set(finishes) - FINISHED):
        problems.append(f"requests finished by {', '.join(unfinished)}")
    covered = entry.output_checks.outputs if entry.output_checks is not None else 0
    if checked and covered != entry.recorded:
        problems.append(f"{covered} of {entry.recorded} outputs checked ({OUTPUT_CHECKS})")
    flagged = entry.output_checks.flagged if entry.output_checks is not None else {}
    judged = [(fault, flagged[fault]) for fault in JUDGED_FAULTS if flagged.get(fault)]
    problems += [f"{len(ids)} outputs flagged {fault} ({', '.join(ids)})" for fault, ids in judged]
    return tuple(problems)


# why: what reading a part's records raises when a rented box wrote them missing, malformed or inconsistent: the
# archive's bounds and a session folder that doesn't read, a part the report refuses, a record that doesn't decode, a
# round record that isn't one, and a file that isn't there
UNREAD: Final = (PreconditionError, PartError, PlanError, msgspec.DecodeError, ContractError, *ARCHIVE_ERRORS)


def short_of(  # why: the session's folder, the part's asking, its plan, its end, its run, the entry before and why
    ring_dir: Path,
    asked: PartAsked,
    planned: int,
    status: str,
    run_id: str,
    earlier: PartRecord | None,
    *,
    why: tuple[str, ...] = (),
) -> PartRecord:
    """The entry of a part that ended without its status 0, was stopped or whose records didn't read, as `status` with
    `why`, each reason as the record keeps it (`runs.kept_text`): the requests its records hold
    (`part_resume.held_records`), each once (`joined_requests`), from its end archive once that landed, unpacked as a
    measured part's is, or else its minute pulls, those it held of an earlier attempt among them, this attempt
    described from what it left as a measured one is (`served_by`), and `earlier`'s attempts, those of the earlier
    entry it resumed; none recorded, with the reason in `check`, when its records don't read."""
    folder = ring_dir / "parts" / asked.name
    try:  # boundary: the session and the part's records, which a rented box wrote and which may not read
        state = read_session(ring_dir).parts.get(asked.name)
        prior = (state.held_records or 0) if state is not None else 0
        held, current = held_records(folder, asked.name, state) if state is not None else ([], [])
        records = joined_requests(held, current, lambda row: key(row[1]))
        main = folder / SO_FAR / MAIN
        # why: the end pull puts RECORDS in place only once its manifest proved it whole (`ring_part.brought_home`)
        if (folder / RECORDS).is_dir():
            unpacked(folder / RECORDS / ARCHIVE, ring_dir / "parts", kept_bounds(ring_dir, asked).total_bytes)
            main = folder / MAIN
        read = [
            main / REQUESTS_FILE,
            folder / RECORDS / ARCHIVE,
            *([folder / RESUMED / REQUESTS_FILE] if prior else []),
        ]
        served = served_by(folder, main, run_id, len(records) - prior, read)
    except UNREAD as error:
        records, prior, why = [], 0, (*why, f"its records don't read ({said(error)})")
        served = Served(run_id=run_id, epoch=None, hops=(), gate_sha256=None, recorded=0, files={})
    return PartRecord(
        status=status,
        asked=sampling_of(asked),
        planned=planned,
        recorded=len(records),
        held=prior,
        served=(*(earlier.served if earlier is not None else ()), served),
        check=tuple(runs.kept_text(reason, ring_dir.parent) for reason in why),
    )


def said(error: Exception) -> str:
    """An error's reason as a clause inside another line: its text without the outcome a refusal opens with."""
    return str(error).removeprefix("refused: ")
