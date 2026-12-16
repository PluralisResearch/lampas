"""`box extend` moves a kept box's deadline later, on the box's own guard first and then in its record, so a box whose
work outruns its hours keeps going instead of being destroyed and rented again.

Usage, from the repository root and under `op run` as `pluralis.testing.gpu_run` says:

    CLI box extend --run-dir DIR --hours H --max-usd USD [--vastai PATH]

The new deadline is `--hours` after the one the record keeps, and `--max-usd` is the box's new spend ceiling over its
whole life: the command refuses an extension whose hourly price from the create to the new deadline, with the record's
download and upload and, for a box whose record names the GB it downloads and uploads an hour, those over the added
hours, comes to more. It holds the run folder, as keep, exec and destroy do, so it never acts while an exec runs, and
it refuses a record of anything but a kept box, a deadline that has passed, since the guard is then destroying the
box, and an instant earlier than one an extension the guard never confirmed asked, since the guard may already destroy
the box at that one. It reads the box back by its id and whole label and refuses one the provider doesn't show
running, or whose host's own rental ends before the new deadline or whose record gives no such end, since the host
stops the box then and its storage keeps billing. Each of its vast calls is bounded by what is left before the box's
deadline, so a read the provider is slow to answer fails the command (exit 3) at the deadline, before the record says
any extension was asked.

It then records the extension it asks for, writes the new deadline into the guard's extension file on the box and waits
for the guard's word (`pluralis.cli.guard.extend_guard`), so one guard process counts down the whole time and no
instant has none or two. Only once the guard says it destroys the box at the new deadline does the record's deadline
move. A guard that doesn't say so within the wait may still read the file, so the record keeps the extension as asked
beside the deadline it still holds, and the command says the box may end at either. Each step is said with its time,
and the guard's log is copied to the run folder. A restart re-runs the box's on-start, which starts the guard with the
first deadline, and that guard reads the extension file before it arms, so the extended deadline holds.

Exit 0 when the guard and the record both hold the new deadline; 2 when refused before the box was touched; 3 when the
guard did not confirm, so the box may end at the old deadline or the new one. The precedent is the hand-run re-arm of
two teacher-forcing boxes on 4 November, which started a second guard and killed the first; this keeps one guard.
"""

import argparse
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from pluralis.cli.deadline import Deadline
from pluralis.cli.guard import GUARD_LOG, Guard, extend_guard
from pluralis.cli.lines import say
from pluralis.cli.provision import (
    EXIT_BOX_LEFT,
    EXIT_PASS,
    checked_key,
    found_cli,
    held,
    read_record,
    write_record,
)
from pluralis.cli.rental import PreconditionError
from pluralis.cli.vast import Vast
from pluralis.testing import devbox
from pluralis.testing.renters import VastRenter


def extend(args: argparse.Namespace) -> int:
    """The `extend` command: refuse what it must, move the guard's deadline, then the record's."""
    run_dir: Path = args.run_dir.resolve()
    with held(run_dir):
        if isinstance(read_record(run_dir).get("instance"), int):
            checked_key()
        return extend_held(args, run_dir)


def utc(seconds: float) -> str:
    """`seconds`, UTC epoch seconds, as an ISO time."""
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="seconds")


def gigabytes(record: dict[str, object], run_dir: Path, name: str) -> float:
    """The record's `name`, a finite number of GB of at least 0, 0 when the record has none; refused otherwise."""
    value = record.get(name, 0.0)
    if not (isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value >= 0.0):
        reason = f"{run_dir}'s record gives {name} {value!r}, not a finite number of GB of at least 0"
        raise PreconditionError(reason)
    return float(value)


def priced(
    record: dict[str, object], run_dir: Path, deadline: float, later: int, max_usd: float
) -> tuple[float, dict[str, float]]:
    """The box's spend from its create to `later` with its transfers, in USD at its record's prices, refused above
    `max_usd`, and the GB it downloads and uploads to `later`: the record's `download_gb` and `upload_gb`, each plus,
    when the record names the GB the box moves an hour (`download_gb_per_hour` and `upload_gb_per_hour`),
    that rate over the hours from `deadline` to `later`. A record that uploads with no upload price is refused."""
    names = ("usd_per_hour", "usd_per_download_gb", "download_gb", "created_utc")
    prices = [record.get(name) for name in names]
    if not all(isinstance(price, int | float) and not isinstance(price, bool) for price in prices):
        reason = f"{run_dir}'s record lacks a number for one of {', '.join(names)}"
        raise PreconditionError(reason)
    per_hour, per_download_gb, _, created = cast("list[float]", prices)
    added_h = (later - deadline) / 3600.0
    moved = {
        kind: gigabytes(record, run_dir, kind) + gigabytes(record, run_dir, f"{kind}_per_hour") * added_h
        for kind in ("download_gb", "upload_gb")
    }
    per_upload_gb = record.get("usd_per_upload_gb")
    if not (isinstance(per_upload_gb, int | float) and not isinstance(per_upload_gb, bool)):
        if moved["upload_gb"] > 0.0:
            reason = f"{run_dir}'s record uploads {moved['upload_gb']:.0f} GB with no number for usd_per_upload_gb"
            raise PreconditionError(reason)
        per_upload_gb = 0.0
    transfers = per_download_gb * moved["download_gb"] + per_upload_gb * moved["upload_gb"]
    spend = per_hour * (later - created) / 3600.0 + transfers
    if not spend <= max_usd:  # why: a spend that overflowed to NaN fails this too
        reason = f"the box would cost about {spend:.2f} USD to {utc(later)}, over --max-usd {max_usd:.2f}"
        raise PreconditionError(reason)
    return spend, moved


def extend_held(args: argparse.Namespace, run_dir: Path) -> int:
    """The `extend` command once it holds the run folder."""
    record = read_record(run_dir)
    instance_id, label, deadline = devbox.kept_box(record, run_dir)
    if not isinstance(instance_id, int):
        reason = "refused: a GCP box's run duration can't move while it runs; keep a new box with the --hours you need"
        raise PreconditionError(reason)
    if deadline <= time.time():
        reason = f"the box's deadline {utc(deadline)} has passed, so its guard is destroying it"
        raise PreconditionError(reason)
    later = int(deadline + args.hours * 3600.0)
    unconfirmed = record.get("extending")
    asked_to = cast("dict[str, object]", unconfirmed).get("to") if isinstance(unconfirmed, dict) else None
    if isinstance(asked_to, int) and asked_to > later:
        hours = args.hours + (asked_to - later) / 3600.0
        reason = f"the extension to {utc(asked_to)} is unconfirmed, so the guard may destroy the box then; "
        reason += f"extend to it or later (--hours {hours:g} or more)"
        raise PreconditionError(reason)
    spend, transferred = priced(record, run_dir, deadline, later, args.max_usd)
    recorded = record.get("vastai")
    cli = found_cli(args.vastai or (recorded if isinstance(recorded, str) else "vastai"))
    rented_h = (deadline - cast("float", record["created_utc"])) / 3600.0
    vast = Vast(cli=cli, deadline=Deadline.at(deadline, rented_h))
    box = VastRenter(vast).reached(instance_id, label, run_dir, deadline=deadline)
    if isinstance(box, str):
        reason = f"{box}; it was left alone"
        raise PreconditionError(reason)
    fields = vast.call("show", "instance", str(instance_id))
    ends = cast("dict[str, object]", fields).get("end_date") if isinstance(fields, dict) else None
    # why: a number from zero to the largest float, which leaves out NaN, the infinities and an integer past every
    # float, as the offer parser and ring-place extend read it
    if isinstance(ends, bool) or not isinstance(ends, int | float) or not 0 <= ends <= sys.float_info.max:
        reason = f"vast's record of {label} gives no end of its host's rental of the machine (end_date), so its host "
        reason += "could stop it before its guard ends it; nothing was extended, so extend again once vast gives one"
        raise PreconditionError(reason)
    if ends < later:
        reason = f"the host's rental of the machine ends at {utc(ends)}, before {utc(later)}"
        raise PreconditionError(reason)
    say(f"extending {label} from {utc(deadline)} to {utc(later)}, about {spend:.2f} USD in all")
    asked = {"from": int(deadline), "to": later, "max_usd": args.max_usd, "asked_utc": time.time()}
    write_record(run_dir, {**read_record(run_dir), "extending": asked})
    word, detail = extend_guard(
        box,
        run_dir / GUARD_LOG,
        instance_id=instance_id,
        label=label,
        later=later,
        left_s=lambda: deadline - time.time(),
    )
    if word is not Guard.ARMED:
        say(f"the guard did not confirm the new deadline: {word}, {detail}")
        say(f"the box may end at {utc(deadline)} or at {utc(later)}; its log is in {run_dir / GUARD_LOG}")
        return EXIT_BOX_LEFT
    say(f"the box's deadline guard says: {detail}")
    now = read_record(run_dir)
    extensions = cast("list[object]", now.get("extensions") or [])
    rest = {name: value for name, value in now.items() if name != "extending"}
    done = {**asked, "confirmed_utc": time.time()}
    moved = {"deadline": later, "max_usd": args.max_usd, "extensions": [*extensions, done]} | transferred
    write_record(run_dir, rest | moved)
    say(f"the record's deadline is now {utc(later)}")
    return EXIT_PASS
