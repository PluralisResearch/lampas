"""A session's part on a kept ring, below the commands that run it (`ring_session`): the session's record, which keeps
each part's state (SESSION_FILE), the part as the tail runs it (`part_of`) and why one can't run (`part_problems`),
a paired part's among them when it would break its plan's order (`order_problems`),
and its steps, each behind a fresh gate of the ring's hops (`gated`): a probe part on every box (`probed`), a workload
part's inputs and script sent to the tail (`sent_part`), its gate record and its workload kept here first
(`kept_input`), or a resumed part's cut workload and held records (`part_resume`), then started, polled to its end and
its records brought home (`polled`, `brought_home`). No step here reads a box's owner or holds the placement;
`ring_session.ran` does both before any of them runs.
"""

import argparse
import hashlib
import re
import shlex
import tempfile
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, Protocol

import msgspec
from msgspec import structs

from pluralis.cli import part_pull, path_findings, ring_probe
from pluralis.cli.bench_results import REQUESTS_FILE
from pluralis.cli.blocks import ARM_NAME, BlockPlan, block_plan_of
from pluralis.cli.box import COPY_TIMEOUT_S, unread
from pluralis.cli.detached import PACING, finished, started
from pluralis.cli.durable import flushed, made, replaced
from pluralis.cli.gpu_stage import CHECKPOINT
from pluralis.cli.launcher import STAGES, Launcher, answering
from pluralis.cli.lines import say
from pluralis.cli.link_shape import LINKS_FILE, PartGate, read_links
from pluralis.cli.nsight import NSYS, NsysWindow, nsys_window
from pluralis.cli.part_pull import Pulling, Tally
from pluralis.cli.placement import command as placement
from pluralis.cli.placement import ring_steps
from pluralis.cli.placement.records import GATES, Gate
from pluralis.cli.plan import read_plan
from pluralis.cli.provision import EXIT_FAIL, EXIT_PASS
from pluralis.cli.remote import keep_warm_flag
from pluralis.cli.rental import MANIFEST, PreconditionError, copy_problems
from pluralis.cli.ring_cut import TAIL
from pluralis.cli.ring_run import PLAN_FILE, Placed
from pluralis.cli.ring_setup import ARCHIVE, NO_RECORDS, OUT, WORKSPACE_TOOLS

SESSION_FILE: Final = "session.json"
# why: each part's inputs on the tail, apart from the records the teardown packs, and its exported records
PARTS, EXPORTS = "ring/parts", "ring/export-parts"
LEFT_FILE: Final = "left-on-box.txt"
# why: in a part's folder here, the script it sent, its records once its end brought them home, and a resumed part's
# held records; on the tail, the folder of a part's records its bench run writes
PART_SCRIPT, RECORDS, RESUMED = "part.sh", "records", "resumed"
MAIN: Final = "main"
# why: a workload part's workload by its name in the part's folder, on the tail and here
WORKLOAD: Final = "workload.jsonl"
# why: the gate record a part is sent behind, kept in its folder here and sent to the tail, where its bench run labels
# its result by it
HOPS: Final = "hops.json"
# why: on the tail, a resumed part's whole workload and its held request records, which its output checks read
ASKED, HELD = "asked.jsonl", "held.jsonl"
# why: the tail's output checks of a part's requests, beside its result (`pluralis.testing.output_checks`)
OUTPUT_CHECKS: Final = "output-checks.json"
# why: the session's copy of each paired plan its parts serve, named by its SHA-256, the copy each part sends
PLANS: Final = "plans"
# units: bytes. The least a part's file is copied home within, above which it stays on the box for the teardown's
# archive: a V4 Flash identity arm's frame payloads run to tens of MB and a teacher-forced cell's rows to 53 GB. A part
# `reproduce` runs copies within the most its workload's files may hold (`part_bytes.Bounds`), since a 419-prompt V4
# Pro part's round records run to about 64 MB
PART_COPY_BYTES: Final = 64 * 1024 * 1024
SENT, ENDED = "sent", "ended"


class PartState(msgspec.Struct, frozen=True, kw_only=True):
    """A part's record in the session: how far it went (`sent` once its script may be on the tail, `ended` once its
    status came back) and its status; for a workload part, the SHA-256 of the workload it was asked to serve, whole,
    which a resume of it must be asked with (`part_resume.cut`); for a paired part, the block and the arm it serves and
    the SHA-256 of the plan's file it served them from, which `order_problems` reads; for a resumed part, the earlier
    part's folder and how many of its records it held, which its folder's RESUMED keeps."""

    state: str
    status: int | None = None
    block: int | None = None
    arm: str | None = None
    plan_sha256: str | None = None
    resumed_from: str | None = None
    held_records: int | None = None
    workload_sha256: str | None = None


class Session(msgspec.Struct, frozen=True, kw_only=True):
    """The session's record in its run folder: K the stages were set up at, which a probe-only setup leaves None
    unless it names one, the commit every box runs, whether the setup was probe-only, so no stage was prepared and
    only probe parts run, and its parts."""

    draft_length: int | None
    commit: str
    probe_only: bool = False
    parts: dict[str, PartState] = msgspec.field(default_factory=dict[str, PartState])


def read_session(run_dir: Path) -> Session:
    """The session's record in `run_dir`; `PreconditionError` when no setup wrote one there."""
    path = run_dir / SESSION_FILE
    if not path.is_file():
        reason = f"{run_dir} holds no session; run tools/ring-run setup there first"
        raise PreconditionError(reason)
    return msgspec.json.decode(path.read_bytes(), type=Session)


def write_session(run_dir: Path, session: Session) -> None:
    """The session's record, whole and on the disk itself."""
    replaced(run_dir / SESSION_FILE, msgspec.json.format(msgspec.json.encode(session)).decode() + "\n")


def gated(placed: Placed, connects: int) -> bool:
    """Whether every hop of the ring passed placement's gate of `connects` a hop, run now, its record the newest in
    GATES."""
    gate = ["gate", "--run-dir", str(placed.place_dir), "--connects", str(connects)]
    return ring_steps.gate_step(placement.parse_arguments(gate), pinned=placed.pinned) == EXIT_PASS


@dataclass(frozen=True, slots=True, kw_only=True)
class ProbePart:
    """A probe part: the probe ring of `load` on every box for `seconds`, each box's records in OUT/NAME there, in
    the ring's order or, when `reverse`, tail to head, so each hop carries the load the other way."""

    name: str
    load: ring_probe.ProbeLoad
    seconds: int
    reverse: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class Probed:
    """How a probe part ended: its exit status and the lines that say why."""

    status: int
    lines: list[str]


@dataclass(frozen=True, slots=True, kw_only=True)
class Paired:
    """A paired part's place in its plan: the plan's file, the session's copy of the bytes read from it, their
    SHA-256, the plan they decode to, and the block and the arm the part serves."""

    path: Path
    kept: Path
    sha256: str
    plan: BlockPlan
    block: int
    arm: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Resumed:
    """What a resumed part holds of an earlier part of its name (`part_resume.resumed`): that part's folder here, the
    workload's lines that hold no record there, byte for byte, which the tail serves, the record lines it holds,
    verbatim, and the whole workload it was asked, byte for byte, the earlier part's own."""

    source: Path
    workload: bytes
    held_lines: tuple[bytes, ...]
    asked: bytes


@dataclass(frozen=True, slots=True, kw_only=True)
class Part:
    """A part as the tail runs it: its name, its script, its inputs by their names in its folder on the tail, its
    place in a paired plan, if it serves one, and what it holds of an earlier part, if it resumes one."""

    name: str
    script: str
    inputs: Mapping[str, Path]
    paired: Paired | None = None
    resumed: Resumed | None = None


def draft_length_of(args: argparse.Namespace, session: Session) -> int | None:
    """The K a workload part outside a paired plan runs at: its own `--draft-length`, else the session's."""
    return session.draft_length if args.draft_length is None else args.draft_length


def part_of(args: argparse.Namespace, session: Session, run_dir: Path) -> Part:
    """The workload part the command line asks for of the session in `run_dir`: the workload at the session's K, or
    the part's own `--draft-length`, or one block of a paired plan under one arm at that arm's K and drafting rule
    (`paired_of`), with the bench options it names, its temperature, top-p (`sampled`), decode keep-warm and the
    operations whose frames the activation codec codes (`--code-frames`) among them,
    its records in OUT/NAME/MAIN and its inputs in PARTS/NAME on the tail. A greedy part, one arm of the identity pair
    that `bench identity` then compares, runs on a test ring's stages. Given `--output-checks`, once `bench run` passes
    the tail checks each output the part counts, a resumed part's held ones among them, against the tokenizer its fetch
    holds (`output_checks`), and the script still exits with `bench run`'s status. Only a probe-only session can leave
    the K None, and `ran` refuses a workload part on one before its script reaches the tail."""
    new = f" --max-new-tokens {args.max_new_tokens}" if args.max_new_tokens else ""
    chosen = {"--endpoint": args.endpoint, "--frame-digests": args.frame_digests, "--panel": args.panel}
    # why: a part times rates on a production ring's stages (BENCH-14); a profiled or greedy one needs a test ring's,
    # the only stages that emit each frame's six durations or take a greedy test ring's manifest
    test_ring = args.profile or args.greedy
    chosen |= {"--profile": args.profile, "--greedy": args.greedy, "--production": not test_ring}
    flags = "".join(f" {flag}" for flag, given in chosen.items() if given)
    # why: the coded operations sit in the script as the sampling does, so a resume under another coding is refused
    flags += "".join(f" --code-frames {operation}" for operation in dict.fromkeys(args.code_frames))
    if args.prefill_chunk is not None:
        flags += f" --prefill-chunk {args.prefill_chunk}"
    if args.activation_coder is not None:
        flags += f" --activation-coder {args.activation_coder}"
    if args.drafting_rule:
        flags += f" --drafting-rule {args.drafting_rule}"
    # why: the sampling and the keep-warm sit in the script, so a resume at another of either is refused
    # (`part_resume`)
    flags += "".join(f" {flag} {value:g}" for flag, value in sampled(args).items())
    flags += "".join(f" {flag}" for flag in keep_warm_flag(args.decode_keep_warm))
    draft_length = draft_length_of(args, session)
    served, inputs = f"--draft-length {draft_length}", {WORKLOAD: args.workload}
    paired = None
    if args.blocks is not None:
        paired = paired_of(args.blocks, args.block, args.arm, run_dir)
        served = f'--blocks "$part/blocks.json" --block {paired.block} --arm {shlex.quote(paired.arm)}'
        inputs |= {"blocks.json": paired.kept}
    window = NsysWindow(delay_s=args.nsys_delay_s, duration_s=args.nsys_duration_s)
    if args.nsys_node:
        flags += "".join(f" --nsys-node {shlex.quote(node)}" for node in args.nsys_node)
        flags += f" --nsys-delay-s {window.delay_s:g} --nsys-duration-s {window.duration_s:g}"
    records = f"$HOME/{OUT}/{args.name}"
    capture = shlex.join(nsys_window(NSYS, PurePosixPath("@RECORDS@/nsys-tail"), window)) if args.nsys_tail else ""
    tail = capture.replace("@RECORDS@", records) + " " if capture else ""
    script = f"""set -uo pipefail
cd "$HOME/work"
{WORKSPACE_TOOLS}
part="$HOME/{PARTS}/{args.name}"
mkdir -p "{records}"
{tail}.venv/bin/python -m pluralis.testing.bench run --plan "$HOME/{PLAN_FILE}" \\
  --workload "$part/{WORKLOAD}"{new} --hops "$part/{HOPS}" --out "$HOME/{OUT}/{args.name}/{MAIN}" \\
  {served}{flags}
"""
    if args.output_checks:
        script += output_checks(read_plan(run_dir / "plan.json").model_id, f"{records}/{MAIN}")
    return Part(name=args.name, script=script, inputs=inputs, paired=paired)


def output_checks(model_id: str, main: str) -> str:
    """The lines a part's script ends with given `--output-checks`: `bench run`'s status kept, each output the part
    counts checked against the model's tokenizer in the tail's checkpoint once it passed, the result beside its
    records, and the script ended with that status, so a flagged output never fails the part. The outputs are those
    `bench run` recorded in `main`, read against the workload it served, and for a resumed part, whose inputs hold the
    records an earlier ring served (HELD) and the whole workload it was asked (ASKED), those records first, read
    against that workload. The lines are one text for every part, since a resume compares its script with the earlier
    part's."""
    model = shlex.quote(f"{model_id}=")
    return f"""served=$?
if [ "$served" -eq 0 ]; then
  set -- --workload "$part/{WORKLOAD}"
  if [ -f "$part/{HELD}" ]; then
    set -- --workload "$part/{ASKED}" --held "$part/{HELD}"
  fi
  .venv/bin/python -m pluralis.testing.output_checks --model {model}"$HOME/{CHECKPOINT}" \\
    "$@" --requests "{main}/{REQUESTS_FILE}" --out "{main}/{OUTPUT_CHECKS}"
fi
exit "$served"
"""


def sampled(args: argparse.Namespace) -> dict[str, float]:
    """The sampling a part's command line sets for every request, by its bench option: its temperature and top-p,
    each left out for the workload's own."""
    asked = {"--temperature": args.temperature, "--top-p": args.top_p}
    return {flag: value for flag, value in asked.items() if value is not None}


def paired_of(blocks: Path, block: int, arm: str, run_dir: Path) -> Paired:
    """Block `block` of the paired plan in `blocks` under `arm`, the file read once: its bytes kept in the session's
    folder in `run_dir` by their SHA-256 (PLANS), the copy the part sends, so the bytes its record names, the bytes its
    order is judged by and the bytes the tail serves are one. `PreconditionError`, before anything reaches a box, for
    no such file or for a block or an arm the plan lacks (`BlockPlan.unserved`); `BlockPlanError` for a plan that can't
    pair its arms."""
    if not blocks.is_file():
        reason = f"the paired plan {blocks} is no file; write one with python -m pluralis.cli.blocks"
        raise PreconditionError(reason)
    held = blocks.read_bytes()
    plan = block_plan_of(held, str(blocks))
    if lacking := plan.unserved(block, arm):
        reason = f"the paired plan {blocks} has {' and '.join(lacking)}; give a block and an arm it holds"
        raise PreconditionError(reason)
    digest = hashlib.sha256(held).hexdigest()
    kept = made(run_dir / PLANS) / f"{digest}.json"
    # why: a plan decodes only from UTF-8 JSON, so its text is its bytes
    replaced(kept, held.decode())
    return Paired(path=blocks, kept=kept, sha256=digest, plan=plan, block=block, arm=arm)


def order_problems(part: Part, session: Session) -> list[str]:
    """Why a paired part the session hasn't run would break its plan's order, as `tools/ring-run run --blocks` keeps
    it: a paired part the session ran under a plan of other bytes, or one that comes later in the plan's sequence
    (`BlockPlan.position`), the furthest named. A part the session already sent or ended passes, so it can be asked
    again, and so does a subset of the sequence asked in order, such as one arm's blocks alone."""
    paired = part.paired
    if paired is None or part.name in session.parts:
        return []
    ran = {
        name: (state.block, state.arm, state.plan_sha256)
        for name, state in session.parts.items()
        if state.block is not None and state.arm is not None and state.plan_sha256 is not None
    }
    if other := sorted(name for name, (_, _, sha256) in ran.items() if sha256 != paired.sha256):
        changed = (
            f"the paired plan {paired.path} (SHA-256 {paired.sha256[:12]}) isn't the plan {', '.join(other)} ran "
            f"under ({ran[other[0]][2][:12]}); give the plan the session's paired parts ran under, or set a new "
            "session up for this one"
        )
        return [changed]
    at = {name: paired.plan.position(block, arm) for name, (block, arm, _) in ran.items()}
    if not (ahead := [name for name in at if at[name] > paired.plan.position(paired.block, paired.arm)]):
        return []
    last = max(ahead, key=at.__getitem__)
    block, arm, _ = ran[last]
    behind = (
        f"{part.name} (block {paired.block}, arm {paired.arm}) comes before {last} (block {block}, arm {arm}) in "
        f"the paired plan {paired.path}, and the session already ran {last}; run a plan's parts in its order, or "
        f"leave {part.name} out"
    )
    return [behind]


def part_problems(part: Part | ProbePart, placed: Placed, session: Session, run_dir: Path) -> list[str]:
    """Why the part cannot run: a name that is no folder's, a stage's own records folder, or a workload part on a
    probe-only session, where no stage was prepared to serve it; a paired part that would break its plan's order
    (`order_problems`); and for a probe part, a name the session's record gives a paired part, since its probe would
    write over that part's record, or a session whose setup wrote no plan, since each probe binds the address the plan
    gives its stage; and any part while the session's record of its links' shape names a box unsure
    (`link_shape.Links`), since a shape on some boxes and not on others is no shape a part's rates can be read
    under."""
    unserved = (
        f"{part.name} is a workload part, and the session was set up with --probe-only, so no stage serves it; run a "
        "--probe part, or set a session up without --probe-only"
    )
    planless = isinstance(part, ProbePart) and not (run_dir / "plan.json").is_file()
    recorded = session.parts.get(part.name)
    taken = isinstance(part, ProbePart) and recorded is not None and recorded.block is not None
    links = read_links(run_dir)
    unsure = (
        f"the links' shape isn't shown on {', '.join(links.unsure)}, where a shape or an unshape began and its end "
        "wasn't seen; run tools/ring-run unshape or shape first"
        if links is not None and links.unsure
        else None
    )
    return [
        *([] if unsure is None else [unsure]),
        *([] if re.fullmatch(ARM_NAME, part.name) else [f"{part.name} names no folder"]),
        *([f"{part.name} is a stage's folder"] if part.name in placed.boxes else []),
        *([unserved] if session.probe_only and not isinstance(part, ProbePart) else []),
        *(order_problems(part, session) if isinstance(part, Part) else []),
        *(
            [f"{part.name} names a paired part of this session; give the probe part a name of its own"]
            if taken
            else []
        ),
        *([f"the session's setup in {run_dir} wrote no plan, which each probe binds by"] if planless else []),
    ]


# why: the tail's half of a part's copy home, run by the python3 placement's host check made sure of: every file of
# the part's records at most @CAP@ bytes in one archive, the larger ones named in LEFT_FILE, both beside a manifest of
# their SHA-256 that `rental.copy_problems` reads; exit NO_RECORDS when the part left no records. @NAME@ is filled in
PART_PACK: Final = f"""import hashlib, sys, tarfile
from pathlib import Path
home = Path.home()
part = home / "{OUT}" / "@NAME@"
if not part.is_dir():
    sys.exit({NO_RECORDS})
export = home / "{EXPORTS}" / "@NAME@"
export.mkdir(parents=True, exist_ok=True)
left = []
with tarfile.open(export / "{ARCHIVE}", "w:gz") as archive:
    for path in sorted(p for p in part.rglob("*") if p.is_file()):
        if path.stat().st_size > @CAP@:
            left.append(f"{{path.stat().st_size}} {{path.relative_to(part)}}")
        else:
            archive.add(path, arcname=str(path.relative_to(part.parent)))
(export / "{LEFT_FILE}").write_text("".join(line + chr(10) for line in left))
names = ("{ARCHIVE}", "{LEFT_FILE}")
sums = [hashlib.sha256((export / name).read_bytes()).hexdigest() + "  " + name for name in names]
(export / "{MANIFEST}").write_text("".join(line + chr(10) for line in sums))
"""


def brought_home(placed: Placed, run_dir: Path, name: str, copy_bytes: int) -> str | None:
    """The part's records on the tail packed there (PART_PACK, each file at most `copy_bytes`) and copied to
    `run_dir/parts/NAME/records`, proven whole; None once they are, or when the part left none, otherwise why they stay
    on the box only. The pack is asked again while its call gets no answer (`box.unread`) and the copy while it fails
    short of its room (`Box.fetched`), each within COPY_TIMEOUT_S."""
    tail = placed.boxes[TAIL].box
    script = PART_PACK.replace("@NAME@", name).replace("@CAP@", str(copy_bytes))
    folder = made(run_dir / "parts" / name)
    packing, what = tail.wait(placed.deadline.bound(COPY_TIMEOUT_S)), f"the pack of the part {name}'s records"
    packed = tail.tried(
        lambda: tail.ssh("python3 -", timeout_s=packing.left_s(), script=script), packing, what=what, again=unread
    )
    if packed == NO_RECORDS:
        return None
    if packed != 0:
        return f"packing them failed (exit {packed})"
    attempt = Path(tempfile.mkdtemp(prefix=".records.copy-", dir=folder))
    copying, what = tail.wait(placed.deadline.bound(COPY_TIMEOUT_S)), f"the copy home of the part {name}'s records"
    if (fetched := tail.fetched(f"{EXPORTS}/{name}", attempt / RECORDS, copying, what=what)) != 0:
        return f"copying them failed (scp exit {fetched})"
    if problems := copy_problems(attempt / RECORDS):
        return "; ".join(problems)
    if (folder / RECORDS).exists():
        (folder / RECORDS).rename(attempt / "replaced")
    (attempt / RECORDS).rename(folder / RECORDS)
    return None


def probed(placed: Placed, run_dir: Path, part: ProbePart, session: Session, *, connects: int) -> Probed | None:
    """A probe part behind a fresh gate, the session's record saying it was sent before any probe starts: the probe
    ring of its load on every box, tail to head when it says so, each box's records brought home to the part's folder
    and proven whole, then every box's egress read again into the part's `egress.json` (`path_findings.egress_at_end`);
    its exit status, EXIT_FAIL when a hop failed or a box sent from another address than its traced one, and its
    lines, which the caller says once the part's state is written; None, its line said and nothing recorded, when the
    gate failed, so the part can be run again under its name. The ring stays up."""
    if not gated(placed, connects):
        say(f"a hop of the ring failed its gate (see {GATES}/ in the placement's folder); {part.name} never ran")
        return None
    write_session(run_dir, structs.replace(session, parts=session.parts | {part.name: PartState(state=SENT)}))
    # why: a part reads no trace, so each probe binds the address the session's setup gave its stage
    seats = ring_probe.seats_of(placed.boxes, read_plan(run_dir / "plan.json"))
    if part.reverse:
        seats.reverse()
    remote, local = f"{OUT}/{part.name}", made(run_dir / "parts" / part.name)
    kept_links(run_dir, local)
    fault = ring_probe.run_probe(
        seats, part.load, part.seconds, remote=remote, local=local, deadline=placed.deadline, stop=threading.Event()
    )
    moved = path_findings.egress_at_end(placed, local / path_findings.EGRESS)
    lines = [fault.part_line()] if fault is not None else []
    lines += path_findings.egress_lines(local / path_findings.EGRESS, "part")
    if fault is not None or moved:
        return Probed(status=EXIT_FAIL, lines=lines)
    return Probed(
        status=EXIT_PASS, lines=[*lines, f"the probe ring's {len(seats)} hops carried every frame of {part.name}"]
    )


def resumed_inputs(folder: Path, resumed: Resumed) -> dict[str, Path]:
    """A resumed part's cut workload, the record lines it holds of the earlier part and the whole workload it was
    asked, each written to the part's `folder` here and flushed to the disk itself, the held lines in RESUMED as the
    earlier part's bench wrote them (`bench_results.REQUESTS_FILE`); each by its name on the tail, the cut workload
    sent in place of the one asked, and the held lines and the whole workload for the part's output checks
    (`output_checks`)."""
    held = made(folder / RESUMED) / REQUESTS_FILE
    held.write_bytes(b"".join(resumed.held_lines))
    cut, asked = folder / WORKLOAD, folder / ASKED
    cut.write_bytes(resumed.workload)
    asked.write_bytes(resumed.asked)
    flushed(held, cut, asked, held.parent, folder)
    return {WORKLOAD: cut, HELD: held, ASKED: asked}


def kept_links(run_dir: Path, folder: Path) -> None:
    """A copy of the session's record of its links' shape (`link_shape.Links`) kept in a part's `folder` here when
    the session holds one, so the part's records say what its links ran at; a session whose links no command shaped
    holds none, and its parts keep none."""
    if (run_dir / LINKS_FILE).is_file():
        kept_input(folder, LINKS_FILE, run_dir / LINKS_FILE)


def kept_gate(run_dir: Path, folder: Path, source: Path) -> Path:
    """The gate record at `source` kept in a part's `folder` as HOPS, with the shape the session's links run at
    written into it when they run shaped (`link_shape.Links`), so the part's label, which the tail and the part's
    record both read from this copy (`metrics.run_label`), names an emulated ring: the gate's probes run on ports the
    shape leaves alone. The copy, as `kept_input` gives it."""
    links = read_links(run_dir)
    if links is None or links.shape is None:
        return kept_input(folder, HOPS, source)[0]
    gate = PartGate(**structs.asdict(msgspec.json.decode(source.read_bytes(), type=Gate)), shape=links.shape.words)
    return kept_data(folder, HOPS, msgspec.json.format(msgspec.json.encode(gate)) + b"\n")[0]


def kept_input(folder: Path, name: str, source: Path) -> tuple[Path, str]:
    """A part's input, read once from `source` and written to the part's `folder` here as `name`, flushed to the disk
    itself, so the bytes the tail reads and the SHA-256 its record names are one: the copy, which the part sends in
    place of `source`, and their SHA-256."""
    return kept_data(folder, name, source.read_bytes())


def kept_data(folder: Path, name: str, data: bytes) -> tuple[Path, str]:
    """`data` written to the part's `folder` as `name` and flushed to the disk itself: the copy and its SHA-256."""
    copy = folder / name
    copy.write_bytes(data)
    flushed(copy, folder)
    return copy, hashlib.sha256(data).hexdigest()


def sent_part(placed: Placed, run_dir: Path, part: Part, session: Session, *, connects: int) -> int:
    """Gate the ring's hops, then send the tail the part's inputs, its gate record among them, and its script, kept in
    the part's folder here whole and on the disk itself first, since a resume of the part compares it, the session's
    record saying it was sent, with the SHA-256 of the workload it was asked to serve, before the first send.
    The gate record goes as its copy kept in the part's folder here (HOPS, `kept_input`), which its entry in a record
    reads, and the workload as its copy kept there too, or for a resumed part as its cut workload once that, the held
    records and the whole workload are written there (`resumed_inputs`). A send whose every try failed is sent again
    within the copy's bound (`Box.sent`). The exit status, EXIT_FAIL when the gate failed and nothing was written or
    sent."""
    if not gated(placed, connects):
        say(f"a hop of the ring failed its gate (see {GATES}/ in the placement's folder); {part.name} never ran")
        return EXIT_FAIL
    folder = made(run_dir / "parts" / part.name)
    replaced(folder / PART_SCRIPT, part.script)
    gate = kept_gate(run_dir, folder, max((placed.place_dir / GATES).glob("*.json")))
    kept_links(run_dir, folder)
    inputs = {HOPS: gate, **part.inputs}
    state = PartState(state=SENT)
    if (paired := part.paired) is not None:
        state = structs.replace(state, block=paired.block, arm=paired.arm, plan_sha256=paired.sha256)
    if (resumed := part.resumed) is not None:
        inputs |= resumed_inputs(folder, resumed)
        asked_sha256 = hashlib.sha256(resumed.asked).hexdigest()
        held = len(resumed.held_lines)
        state = structs.replace(
            state, resumed_from=str(resumed.source), held_records=held, workload_sha256=asked_sha256
        )
    else:
        inputs[WORKLOAD], asked_sha256 = kept_input(folder, WORKLOAD, part.inputs[WORKLOAD])
        state = structs.replace(state, workload_sha256=asked_sha256)
    write_session(run_dir, structs.replace(session, parts=session.parts | {part.name: state}))
    tail, bound = placed.boxes[TAIL].box, placed.deadline.bound(COPY_TIMEOUT_S)
    making, folders = tail.wait(bound), f"mkdir -p {PARTS}/{part.name} {OUT}"
    what = f"the folders of the part {part.name}"
    status = tail.tried(lambda: tail.ssh(folders, timeout_s=making.left_s()), making, what=what, again=unread)
    if status != 0:
        return status
    sends = [(local, f"{PARTS}/{part.name}/{remote}") for remote, local in inputs.items()]
    for local, remote in [*sends, (folder / PART_SCRIPT, f"{OUT}/{part.name}.sh")]:
        if (status := tail.sent(local, remote, tail.wait(placed.deadline.bound(COPY_TIMEOUT_S)))) != 0:
            return status
    return EXIT_PASS


class Watch(Protocol):
    """What watches a workload part while it runs (`polled`): the seconds its poll has left, which may end the poll
    before the rental's deadline does, as a spend cap reached does, and the tally its minute pulls add to."""

    @property
    def tally(self) -> Tally: ...

    def left_s(self) -> float: ...


def polled(  # why: the ring, the session's folder, the part, its copy bound, its pulls, its launcher and its watch
    placed: Placed,
    run_dir: Path,
    part: Part,
    copy_bytes: int,
    pull: Pulling,
    launcher: Callable[[Path], Launcher],
    watch: Watch | None = None,
) -> tuple[int, list[str]] | None:
    """A sent workload part started and polled to its end, the launcher of the part's folder (`launcher`) answering its
    driver's asks for the stages before the tail meanwhile (`launcher.answering`), its copies of their records kept
    there, so a part resumed after a stop reads an earlier launcher's too, its records on the tail pulled home at each
    tick of `pull` meanwhile (`part_pull.pulls`) and whole at its end (`brought_home`), then every box's egress read
    again into the part's `egress.json` (`path_findings.egress_at_end`), or read back from it when an earlier end of
    the part wrote it: its exit status, EXIT_FAIL for a box seen elsewhere when the part's own was 0, and its lines
    (`path_findings.findings`), which the caller says once the part's state is written; None when the rental's deadline
    passed before its start was seen. The poll keeps to the rental's deadline, or to `watch`, whose tally the minute
    pulls add to. A fault in the minute pulls is raised once the end's own pull has run."""
    tail, script, folder = placed.boxes[TAIL].box, f"{OUT}/{part.name}.sh", run_dir / "parts" / part.name
    left_s, tally = (placed.deadline.left_s, None) if watch is None else (watch.left_s, watch.tally)
    if not started(tail, script, left_s):
        return None
    meanwhile = part_pull.meanwhile(
        tail, placed.deadline, folder, part.name, copy_bytes=copy_bytes, pulling=pull, tally=tally
    )
    with meanwhile as pulls, answering(launcher(folder)) as answers:
        status = finished(tail, folder, script, left_s, PACING, folder / "part.log")
    answers.result()
    say(f"the part {part.name} ended with exit status {status}")
    if (why := brought_home(placed, run_dir, part.name, copy_bytes)) is not None:
        say(f"the part's records stay on the tail until the teardown: {why}")
    egress = folder / path_findings.EGRESS
    # why: a part replayed after a stop keeps the egress its first end read, which a later read could turn to a pass
    moved = path_findings.moved(egress) if egress.is_file() else path_findings.egress_at_end(placed, egress)
    archives = [folder / RECORDS / ARCHIVE, folder / STAGES]
    lines = path_findings.findings(archives, placed, egress, ending="part")
    pulls.result()
    return status or (EXIT_FAIL if moved else EXIT_PASS), lines
