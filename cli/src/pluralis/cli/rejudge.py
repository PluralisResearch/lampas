"""A record's reports judged again under this command's label rule (`metrics.run_label`), written as a new record
beside the one its run wrote, for a record an older rule labelled: the rule of one stage a cluster makes a ring
whose stages share a vast host, a /24 network or a cloud zone a working check, whatever rule placed it.

    python -m pluralis.cli.rejudge RUN

RUN is the run folder `reproduce` wrote, holding the record (`record.RECORD_FILE`), the ring's session (RUN/ring) and
its placement's records (RUN/place); each earlier attempt the record names sits beside it, in a folder named by its run
id, as the runs' folder keeps them. Each ring a part counts (`part_rings.counted`) is labelled as `reproduce` labels
it (`part_rings.gate_label`), from the two inputs `bench run` labelled it from: the copy of the gate the part was sent
behind (`ring_part.HOPS`), read only once its bytes are the ones the record names by SHA-256, and the addresses the
session's plan gives the ring's stages in ring order. Each stage's cluster comes from the run's own records: the
gate's, or for a gate written before gates recorded them, the seed's entries for the ring's boxes, each the entry the
gate names by SHA-256 among the records it was made from, or one within the whole seed the gate names by the file's
SHA-256, clustered as the gate step clusters them now (`part_rings.clustered`). Each part's label
is then its rings' (`part_rings.part_label`), and its report every field that follows from the label, judged
again (`bench_report.relabelled`): each class's floor, verdict and reason, so a part whose stages recorded frame
digests still takes no verdict. Every measured figure stays as the record holds it, and so does each ring the part
doesn't count.

The new record is the old one with those fields and `rebuilt` (`judge_record.Rebuilt`): the old record's SHA-256, the
commit whose code judged it (`code_source.running`) and the rule it judged by (`metrics.CLUSTER_RULE`). It goes beside
the old one in a file named by that commit (REBUILT_FILE), written whole (`durable.replaced`); nothing writes the old
one. A second run at the same commit with the same inputs finds the same bytes there and says so. Stdout holds each
part's label and each gate class's outcome, then the line naming both files with their SHA-256 and the commit.

Refused, by `bench_report.PartError` before anything is written: a gate copy that isn't the bytes its record names,
or is gone; an older gate whose seed entries aren't in its run's seed as it names them; a part's result that isn't the
bytes its record names; and, by `RebuildError`, one of them, a run folder with no record; a rerun's record, whose
verdict reads the record it reran; an earlier attempt's run folder missing beside RUN; and a file already at the new
record's path holding other bytes.
The precedent is `bench_report`, which reads a session's records the same way.
"""

import argparse
import hashlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import bench_report, metrics, part_rings
from pluralis.cli.bench_results import RESULT_FILE
from pluralis.cli.code_source import running
from pluralis.cli.durable import replaced
from pluralis.cli.gate_classes import GATE_CLASSES
from pluralis.cli.judge_record import Rebuilt
from pluralis.cli.part_rings import Ring
from pluralis.cli.prereg import Prereg
from pluralis.cli.record import RECORD_FILE, Attempt, PartRecord, Record, Served
from pluralis.cli.ring_part import MAIN
from pluralis.cli.runs import RING

# why: the new record's file beside the old, named by the first 12 characters of the commit that judged it
REBUILT_FILE: Final = "record-rejudged-{}.json"
EXIT_PASS: Final = 0


class RebuildError(bench_report.PartError):
    """A record that can't be judged again: `reason` names what's wrong and `action` says what to give instead, as a
    part's records that don't hold up are refused (`part_rings.gate_label`)."""


class _Result(msgspec.Struct, frozen=True):
    """The field of a part's result the report's verdicts read (`bench_report.unjudged`)."""

    settings: bench_report.PartSettings


def ring_again(served: Served, session: Path, name: str) -> Ring | None:
    """The ring the attempt `served` ran part `name` on, its session in `session`, labelled again (the module's rule),
    with no gate when the record names none, whatever the part's folder holds now; None when its records didn't read,
    as the record kept it."""
    if served.ring is None:
        return None
    if served.gate_sha256 is None:
        label, reasons = metrics.run_label(None, part_rings.addresses_of(session))
    else:
        label, reasons, _ = part_rings.gate_label(session / bench_report.PARTS_DIR / name, served.gate_sha256)
    return msgspec.structs.replace(served.ring, label=label, label_reasons=reasons)


@dataclass(frozen=True, slots=True, kw_only=True)
class Run:
    """A run folder and the attempts its record names, each of which left a session (`session`)."""

    folder: Path
    attempts: tuple[Attempt, ...]

    def session(self, run_id: str) -> Path:
        """The session folder the attempt `run_id` left: the run folder's own for the record's last attempt, which
        wrote the record, and an earlier one's beside it in a folder named by its run id; RebuildError for one that
        isn't there."""
        (attempt,) = (attempt for attempt in self.attempts if attempt.run_id == run_id)
        folder = self.folder if attempt is self.attempts[-1] else self.folder.parent / run_id
        if not (folder / RING).is_dir():
            reason = f"the record's attempt {run_id} left no session at {folder / RING}"
            raise RebuildError(reason, f"copy its run folder, {run_id}, beside {self.folder}")
        return folder / RING


def part_again(entry: PartRecord, name: str, run: Run, floor: float | None) -> PartRecord:
    """The entry of part `name` of the run `run` judged again (the module's rule), against its model's floor
    `floor`."""
    if not entry.served:
        return entry
    counted = {id(attempt) for attempt in part_rings.counted(entry.served)}
    served = tuple(
        msgspec.structs.replace(attempt, ring=ring_again(attempt, run.session(attempt.run_id), name))
        if id(attempt) in counted
        else attempt
        for attempt in entry.served
    )
    if entry.report is None:
        return msgspec.structs.replace(entry, served=served)
    last = served[-1]
    result = run.session(last.run_id) / bench_report.PARTS_DIR / name / MAIN / RESULT_FILE
    what = f"part {name}'s result in run {last.run_id}"
    data = part_rings.verified(result, last.files.get(f"{MAIN}/{RESULT_FILE}"), what)
    settings = msgspec.json.decode(data, type=_Result).settings
    report = bench_report.relabelled(entry.report, floor, part_rings.part_label(served), settings)
    return msgspec.structs.replace(entry, served=served, report=report)


def rejudged(run: Path) -> tuple[str, Record]:
    """The SHA-256 of the record in the run folder `run` and that record judged again (the module's rule); RebuildError
    for a folder or record that can't be judged."""
    path = run / RECORD_FILE
    if not path.is_file():
        reason = f"{run} holds no {RECORD_FILE}"
        raise RebuildError(reason, "give the run folder reproduce wrote")
    data = path.read_bytes()
    record = msgspec.json.decode(data, type=Record)
    if record.published is not None:
        reason = f"{run}'s record is a rerun of {record.published.name}, judged against that record"
        raise RebuildError(reason, "judge the published record's own run again, then rerun it")
    ran = Run(folder=run, attempts=record.attempts)
    floor = metrics.RATE_FLOORS_TOK_S.get(msgspec.json.decode(bytes(record.preregistration), type=Prereg).model)
    parts = {name: part_again(entry, name, ran, floor) for name, entry in record.parts.items()}
    return hashlib.sha256(data).hexdigest(), msgspec.structs.replace(record, parts=parts)


def lines_of(record: Record) -> list[str]:
    """Each measured part's label and each gate class's floor and verdict or why it takes none, as stdout says them."""
    lines: list[str] = []
    for name, entry in record.parts.items():
        if (report := entry.report) is None:
            continue
        why = f" ({'; '.join(report.label_reasons)})" if report.label_reasons else ""
        lines.append(f"{name}: {report.label.value}{why}")
        lines += [
            f"  {label}: {row.unjudged}"
            if row.verdict is None
            else f"  {label}: {row.verdict} at {row.floor_tok_s:g} tok/s"
            for label, row in report.classes.items()
            if label in GATE_CLASSES
        ]
    return lines


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line: the run folder; exit 2 for one that doesn't read."""
    parser = argparse.ArgumentParser(
        prog="python -m pluralis.cli.rejudge", description="Judge a record's reports again under this label rule."
    )
    parser.add_argument("run", type=Path, help="the run folder reproduce wrote, holding its record and ring/")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Judge the run's record again, write the new record beside it and say each part's outcome and both files."""
    args = parse_arguments(argv)
    run: Path = args.run
    sha256, record = rejudged(run)
    revision = running()
    rebuilt = Rebuilt(record_sha256=sha256, revision=revision, rule=metrics.CLUSTER_RULE)
    text = msgspec.json.format(msgspec.json.encode(msgspec.structs.replace(record, rebuilt=rebuilt))).decode() + "\n"
    path = run / REBUILT_FILE.format(revision[:12])
    there = path.read_text(encoding="utf-8") if path.is_file() else None
    if there not in {None, text}:
        reason = f"{path} holds another record"
        raise RebuildError(reason, "move it aside, then run this again")
    if there is None:
        replaced(path, text)
    said = "written" if there is None else "already there"
    lines = [
        *lines_of(record),
        (
            f"rebuilt: {RECORD_FILE}, SHA-256 {sha256}, judged again at {revision} into {path.name}, SHA-256 "
            f"{hashlib.sha256(text.encode()).hexdigest()}, {said}"
        ),
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return EXIT_PASS


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
