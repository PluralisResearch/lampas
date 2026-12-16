"""`tools/ring-sweep`, the operator command that destroys a lost run's boxes: those a run of one owner and purpose
rented and nothing ended, since its runner went before its teardown and the box's own deadline guard never armed, or
the provider stopped the box, which runs no guard.

Usage, from the repository root, under `op run` so the vast key reaches only this process at run time:

    op run --env-file FILE -- tools/ring-sweep --owner NAME --purpose WORD --hours H --record FILE [--limited-key]
        [--vastai PATH]

A box is a lost run's when its label is the numbered label of any run of the owner and purpose,
`<owner>-<purpose>-<run>-<n>` (`fleet.candidate_label`), and it started more than `--hours`, the hours each run of the
purpose rents, and the guard's grace (`fleet.GUARD_GRACE_S`) ago: by then its run's deadline and its own guard's have
both passed, so no live run holds it. No run folder is read, since a lost run's went with its runner. The operator's
own purpose, `place`, whose runs each give their own hours, is refused, and with `--limited-key` so is a key the API
does not refuse the account's user record and charges (`vast.limited_key`), as the nightly's key must be. Exit 0 when
it found no lost box, 1 when it destroyed every one it found, which a run reports as a fault, 3 when one may remain, 2
when refused before acting.
"""

import argparse
import math
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import msgspec

from pluralis.cli.durable import made, replaced
from pluralis.cli.lines import say
from pluralis.cli.placement import fleet, records, seed_records
from pluralis.cli.provision import EXIT_BOX_LEFT, EXIT_FAIL, EXIT_NOT_RENTED, EXIT_PASS, checked_key, found_cli
from pluralis.cli.quantities import rental_hours
from pluralis.cli.rental import PreconditionError, purpose_word
from pluralis.cli.vast import LIST_PAUSE_S, NAME, PIN, Vast, VastError, destroy, limited_key

# units: seconds. A start time this far past this machine's clock is a skew between the two, and one further is no
# start time at all
CLOCK_SKEW_S = 300.0


def started_at(record: Mapping[str, object], now: float) -> float | None:
    """The record's start time, UTC epoch seconds, when it is one: a number, not a boolean, finite, and between the
    epoch and CLOCK_SKEW_S past `now`; None otherwise, so a box of unknown age is never judged old."""
    started = record.get("start_date")
    if isinstance(started, bool) or not isinstance(started, int | float):
        return None
    if isinstance(started, float) and not math.isfinite(started):
        return None
    return float(started) if 0 <= started <= now + CLOCK_SKEW_S else None


def lost_rentals(
    listed: Mapping[int, Mapping[str, object]], *, owner: str, purpose: str, older_than_s: float, now: float
) -> tuple[dict[int, str], dict[int, str]]:
    """The instances `listed` holds under the numbered label of any run of `owner` and `purpose`,
    `<owner>-<purpose>-<run>-<n>` with the run 8 hex digits and n from 1, by id with its label: those that started
    more than `older_than_s` before `now`, and those whose record gives no usable start time (`started_at`), whose age
    is not known."""
    pattern = re.compile(rf"{re.escape(owner)}-{re.escape(purpose)}-[0-9a-f]{{8}}-[1-9][0-9]*")
    lost: dict[int, str] = {}
    unaged: dict[int, str] = {}
    for instance, fields in listed.items():
        label, started = fields.get("label"), started_at(fields, now)
        if not isinstance(label, str) or not pattern.fullmatch(label):
            continue
        if started is None:
            unaged[instance] = label
        elif now - started > older_than_s:
            lost[instance] = label
    return lost, unaged


def sweep(args: argparse.Namespace, *, pause_s: float = LIST_PAUSE_S) -> int:
    """Destroy every lost box of the owner and purpose (`lost_rentals`), each with its label read back before the
    destroy and its absence from consecutive listings, `pause_s` apart, the proof that it is gone (`vast.destroy`); a
    box whose record gives no usable start time is left alone and named. The record at `--record` names every target
    before the first destroy and is written again after each, so a sweep cut short leaves what it meant to destroy and
    what it did."""
    checked_key()
    if args.purpose == seed_records.DEFAULT_PURPOSE:
        reason = f"a sweep of {seed_records.DEFAULT_PURPOSE!r}, whose runs each give their own hours, is refused"
        raise PreconditionError(reason)
    # why: the record names every target before the first destroy, so its folder, and each above it, is on the disk
    # itself before any call; a folder that cannot be made ends the sweep here
    made(args.record.parent)
    vast = Vast(cli=found_cli(str(args.vastai)))
    if args.limited_key and (why := limited_key(vast)) is not None:
        reason = f"{why}; nothing was swept"
        raise PreconditionError(reason)
    older_than_s = args.hours * 3600.0 + fleet.GUARD_GRACE_S
    now = datetime.now(UTC)
    lost, unaged = lost_rentals(
        vast.listing(), owner=args.owner, purpose=args.purpose, older_than_s=older_than_s, now=now.timestamp()
    )
    outstanding = {instance: f"{label}: its record gives no usable start time" for instance, label in unaged.items()}
    outstanding |= {instance: f"{label}: not yet destroyed" for instance, label in lost.items()}
    swept = records.Swept(
        utc=now.isoformat(),
        owner=args.owner,
        purpose=args.purpose,
        older_than_s=older_than_s,
        targets=dict(lost),
        destroyed={},
        outstanding=dict(outstanding),
    )
    replaced(args.record, msgspec.json.encode(swept).decode() + "\n")
    destroyed: dict[int, str] = {}
    for instance, label in sorted(lost.items()):
        why = destroy(vast, instance, label, pause_s=pause_s)
        if why is None:
            destroyed[instance] = label
            del outstanding[instance]
        else:
            outstanding[instance] = why
        swept = msgspec.structs.replace(swept, destroyed=dict(destroyed), outstanding=dict(outstanding))
        replaced(args.record, msgspec.json.encode(swept).decode() + "\n")
    say(f"a lost run's boxes destroyed: {swept.destroyed}; not proven gone or left alone: {swept.outstanding}")
    return EXIT_BOX_LEFT if swept.outstanding else EXIT_FAIL if swept.destroyed else EXIT_PASS


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The sweep's command line; the hours a finite number above zero and the purpose a label's word, refused at
    parse with exit 2 otherwise."""
    parser = argparse.ArgumentParser(prog="tools/ring-sweep", description="Destroy a lost run's boxes.")
    parser.add_argument("--owner", required=True, help="the swept labels' owner")
    parser.add_argument("--purpose", type=purpose_word, required=True, help="the swept labels' purpose, never place")
    parser.add_argument("--hours", type=rental_hours, required=True, help="the hours each run of the purpose rents")
    parser.add_argument("--record", type=Path, required=True, help="the file the sweep's record is written to")
    parser.add_argument(
        "--limited-key", action="store_true", help="refuse a key broader than the nightly's before any listing"
    )
    parser.add_argument(
        "--vastai", default=NAME, help=f"the vast CLI: {NAME} on PATH by default, else {PIN} through uvx"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str], *, pause_s: float = LIST_PAUSE_S) -> int:
    """Sweep once, a destroy's listings `pause_s` apart; a refusal before acting exits 2, a provider failure 3, since a
    lost box may remain."""
    args = parse_arguments(argv)
    try:  # boundary: a refusal before acting, or a provider failure, reported in one line
        return sweep(args, pause_s=pause_s)
    except PreconditionError as error:
        say(str(error))
        return EXIT_NOT_RENTED
    except VastError as error:
        say(f"{error}; a lost box may remain: run the sweep again")
        return EXIT_BOX_LEFT


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
