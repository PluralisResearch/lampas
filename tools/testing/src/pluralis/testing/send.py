"""`box send` copies named files from a kept box's run folder to the box and proves each one's SHA-256 there, so an
exec's inputs, such as a workload, a noise floor or a δ record, reach the box by a command, never by hand.

Usage, from the repository root and under `op run` as `pluralis.testing.gpu_run` says:

    CLI box send --run-dir DIR [--vastai PATH] FILE [FILE ...]

Each FILE must lie inside the run folder DIR once its links are resolved, and be a file other than the rental's own
key, its known hosts, its record and its lock, so nothing else on this machine, a credential least of all, can reach a
box by it. It lands on the box at `$HOME/sent/` under its path in DIR, where an exec's command reads it (SENT,
`/root/sent` on a rented box). The command holds the run folder, as keep, exec, extend and destroy do, refuses a record
of anything but a kept box, and reads the box back by its id and whole label before it sends anything, so a box another
rental holds gets nothing. Each file goes to the box as a part file beside its name, the box's own `sha256sum` reads
every part, and only the parts whose digest is this machine's are renamed into place, so an exec never reads a file
that arrived short or changed. The record keeps each file sent with its digest and time.

Exit 0 when every file is on the box at its digest; 1 when a copy failed or a digest differed, those files named and
left as parts; 2 when refused before anything was sent.
"""

import argparse
import hashlib
import re
import shlex
import time
from pathlib import Path
from typing import Final, cast

from pluralis.cli.box import KEY_FILE, Box
from pluralis.cli.lines import say
from pluralis.cli.provision import (
    EXIT_FAIL,
    EXIT_PASS,
    LOCK_FILE,
    RENTAL_FILE,
    held,
    read_record,
    write_record,
)
from pluralis.cli.rental import PreconditionError
from pluralis.testing import devbox
from pluralis.testing.renters import renter_for

# why: the box's folder for sent files, from its home, outside the checkout an exec cleans and its out/
SENT: Final = "sent"
PART: Final = ".part"
# units: seconds. A call that reads or renames the box's parts takes far less than this
CALL_S: Final = 120.0
# why: a SHA-256 as sha256sum writes it, which no banner line the box's sshd prints matches
DIGEST: Final = re.compile(r"[0-9a-f]{64}")


def send(args: argparse.Namespace) -> int:
    """The `send` command: refuse what it must, send each file, prove it on the box and record it."""
    run_dir: Path = args.run_dir.resolve()
    with held(run_dir):
        return send_held(args, run_dir)


def chosen(files: list[Path], run_dir: Path) -> dict[str, Path]:
    """Each file by its path in the run folder; `PreconditionError` for one outside it, one that is not a file, and
    the rental's own key, its known hosts, its record and its lock."""
    found: dict[str, Path] = {}
    private = {KEY_FILE, f"{KEY_FILE}.pub", "known_hosts", RENTAL_FILE, LOCK_FILE}
    for file in files:
        path = file.resolve()
        if not path.is_relative_to(run_dir) or not path.is_file() or path.relative_to(run_dir).as_posix() in private:
            reason = f"{file} is not a file of the run folder {run_dir} that may leave this machine"
            raise PreconditionError(reason)
        found[path.relative_to(run_dir).as_posix()] = path
    return found


def read_digests(box: Box, parts: dict[str, str], log: Path) -> dict[str, str]:
    """Each of `parts` by its path on the box as the box's `sha256sum` reads it, its output copied to `log`; a part it
    could not read is missing."""
    log.unlink(missing_ok=True)
    if not parts:
        return {}
    box.ssh(f"sha256sum {shlex.join(parts)}", timeout_s=CALL_S, log=log)
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.is_file() else []
    found = [line.partition(" ") for line in lines]
    return {path.strip(): digest for digest, _, path in found if DIGEST.fullmatch(digest)}


def send_held(args: argparse.Namespace, run_dir: Path) -> int:
    """The `send` command once it holds the run folder."""
    record = read_record(run_dir)
    instance_id, label, deadline = devbox.kept_box(record, run_dir)
    files = chosen(cast("list[Path]", args.files), run_dir)
    renter = renter_for(record, run_dir, vastai=args.vastai, gcloud=args.gcloud)
    box = renter.reached(instance_id, label, run_dir, deadline=deadline)
    if isinstance(box, str):
        reason = f"{box}; nothing was sent"
        raise PreconditionError(reason)
    digests = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    folders = sorted({str(Path(SENT) / name).rpartition("/")[0] for name in files})
    box.ssh(f"mkdir -p {shlex.join(folders)}", timeout_s=CALL_S)
    failed = [name for name, path in files.items() if box.send(path, f"{SENT}/{name}{PART}") != 0]
    parts = {f"{SENT}/{name}{PART}": name for name in files if name not in failed}
    seen = read_digests(box, parts, run_dir / "send.log")
    proven = [name for part, name in parts.items() if seen.get(part) == digests[name]]
    moves = " && ".join(f"mv -f {shlex.quote(f'{SENT}/{n}{PART}')} {shlex.quote(f'{SENT}/{n}')}" for n in proven)
    if proven and box.ssh(moves, timeout_s=CALL_S) != 0:
        proven = []
    sent = cast("list[object]", read_record(run_dir).get("sent") or [])
    now = time.time()
    entries = [{"name": name, "sha256": digests[name], "sent_utc": now} for name in proven]
    write_record(run_dir, {**read_record(run_dir), "sent": [*sent, *entries]})
    for name in files:
        say(f"{name}: on the box at {digests[name]}" if name in proven else f"{name}: not proven on the box")
    return EXIT_PASS if len(proven) == len(files) else EXIT_FAIL
