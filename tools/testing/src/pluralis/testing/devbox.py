"""The development box. `box keep` rents one GPU box, or a box of `--gpus` GPUs, under a spend ceiling, sets it up at a
commit and leaves it running until a hard deadline; `box exec` ships a commit to it, runs one command there and copies
the command's `out/` back; `box destroy` ends it. A kept box spares each GPU check the 15 to 25 minutes a `run` spends
renting and setting up its own box.

Usage, from the repository root and under `op run` as `pluralis.testing.gpu_run` says:

    CLI box keep --owner NAME --max-usd USD --hours H --run-dir DIR [--commit REF] [--gpu NAME]... [--gpus N]
        [--skip-host ID]... [--vastai PATH] [--profile] [--cpu-bf16] [--machine NAME] [--zone ZONE]...
    CLI box exec --run-dir DIR [--commit REF] [--no-results] [--vastai PATH] -- COMMAND [ARGUMENT]...
    CLI box destroy --run-dir DIR [--no-results] [--vastai PATH]

On GCP, `--machine c4d-highcpu-32` keeps a box with no GPU for up to 7 days, set up with `tools/gpu-setup --no-gpu`.

`keep` rents as `run` does (`pluralis.testing.renters`), under the label `<owner>-gpu-dev-<nonce>`, on any CPU unless
`--cpu-bf16` says the box will run the gpu lane, whose CPU torch arms need avx512_bf16: then a vast box is held to that
flag as `run`'s always is, and a box without it is destroyed and replaced by the next offer before its setup; a GCP
G4's CPU always has it. A kernel bake-off runs no CPU torch arm, so it rents without the flag. The deadline is
`--hours` after the command starts, one instant for the offer rule, the box's guard and every wait, so the spend
ceiling covers the box's whole life. The deadline belongs to the box, so it holds after the session that kept the box
has ended. vast gives every container a key that acts on that instance alone, `CONTAINER_API_KEY`, beside its id,
`CONTAINER_ID`, and documents destroying an instance from inside it with that key. The on-start starts the deadline
guard (`pluralis.cli.guard`) after it installs the ssh key. The guard arms only after that key has read the
instance's own record and found its id and the rental's whole label in it, as the instance object's own fields of the
reply jq parses, never as text elsewhere in the reply. Only a record that names another instance or label refuses it. A
failed install of curl and jq and a read of the record that gets no answer are each tried again every minute, so a
fault as it starts, as after a restart while vast's API or the package mirror is down, never leaves the box without its
guard. Past the deadline, an absolute UTC time fixed before the create, it reads that record again before every destroy
and sends one, with the same key, only while the record still names the instance under the whole label, as
`pluralis.cli.vast.destroy` does; it tries again every minute until the box is gone. `keep` reads the guard's own
word over ssh before it sets the box up, and destroys at once a box whose guard did not say it armed for this instance,
label and deadline, since a live process proves nothing. A guard on this machine would end with the session and would
need the account's key at the deadline. vast's scheduled jobs call an endpoint at best hourly and are not documented
for a destroy. The host's own rental end date stops a box rather than destroying it, so its storage keeps billing, and
`keep` refuses an offer whose host's rental ends before the deadline (`pluralis.cli.rental`). A box the provider
stops for another reason, such as maintenance, runs no guard until it starts again, when the on-start arms the same
deadline anew.

keep, exec and destroy hold the run folder's lock (`pluralis.cli.provision.held`) while they act, so two never act
on one box or record at once, and one that finds it held is refused. keep claims its new folder as run does
(`pluralis.cli.provision.claimed`), by creating that lock file only when it is missing, so of two commands that
each found the folder empty only one goes on, and neither writes over a rental the other made there. `exec` refuses,
touching nothing, a run folder that holds no kept box, a record whose exec history is not the list exec writes, which
`destroy` refuses too, and a deadline less than EXEC_MARGIN_S away, then reads the box back by its id and whole label.
It takes the number one above every exec the record holds, never a local folder's, and records the exec pending, on the
disk itself, before its folder here or anything on the box exists, and the exec stays pending until its pack is fetched
from the box and proven here. Its run line starts detached on the box and is polled (`pluralis.cli.detached`), so a
dropped connection, a changed address or a killed call never ends its command. No folder of it on the box, a folder
with no pack, a run line whose end was not seen, and an exec that ended before it recorded its outcome all leave it
pending, since a run can start, and make its folder, after any look at the box. An exec one of whose files failed every
try of its send (`pluralis.cli.box`) is recorded unstarted, since its run line is sent last and only the ask that
follows the sends starts it, so it blocks no later exec and no destroy. Only the operator's `--no-results`,
which records each pending exec dropped, or the guard's destroy at the deadline gives a pending exec up. The deadline
wins over a pending exec, so the guard destroys the box on time even when an exec's pack was never fetched, and that
`out/` is lost; a verified upload of each pack as it completes, which would keep it, is not built yet. Every exec's
pack stays on the box, so before it runs, `exec` fetches what the box has packed of each pending exec and refuses while
one stays pending, unless `--no-results` drops them, and `destroy` of a kept box does the same. On the box, under the
box's lock, it checks out exactly the commit on a clean tree, runs `rustup toolchain install` and `tools/gpu-setup`
again, so a commit that changes the lock or the Rust bridge never runs on a stale environment, and runs the command's
words as given, setup and command under coreutils' timeout until the cut, EXEC_MARGIN_S before the deadline. The cut
reaches the box as a UTC time, and the box counts the time left to it by its own clock, as its guard counts the
deadline, just before the run, so the time ssh takes to connect never runs into the margin, and a run that reaches the
box past its cut never starts. The box then writes how the exec ended into its pack, beside `out/` and under the
manifest, so the exec's status is the box's own word, never a status ssh or the box's lock gives. The pack is proven by
its digest and unpacked here (`pluralis.cli.pack`), under tarfile's `data` filter, which refuses absolute paths,
`..` and links that leave the folder. The copy back and its unpacking keep 10 GiB of this machine's disk free, or the
whole GiB from 1 to 1,048,576 that `GPU_RUN_ROOM_FLOOR_GIB` names for a machine with less to spare. Each exec keeps
its bundle, script, log and `out/` in `exec-<n>/` of the run folder.

`keep` exits 0 when the box is kept, 1 when it could not be kept and was destroyed, 2 when nothing was rented and 3
when the box may be left. `exec` exits 0 when the command passed and `out/` arrived whole, 1 when the command failed,
was stopped at the cut or its setup failed and `out/` arrived whole, 2 when it was refused before anything reached the
box or was recorded unstarted, and 3 when the exec stays pending or the box is not this rental's.
"""

import argparse
import secrets
import shlex
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, cast

from pluralis.cli.box import BY_HAND, COPY_TIMEOUT_S, KEY_FILE, SSH_SLACK_S, Box
from pluralis.cli.deadline import Deadline
from pluralis.cli.detached import PACING, PAST_DEADLINE, Pacing, finished, started
from pluralis.cli.guard import GUARD_WAIT_S, guard_start
from pluralis.cli.lines import BOX_COMMAND, say
from pluralis.cli.pack import (
    OUT,
    STATES,
    TRANSFER,
    ExecState,
    exit_of,
    free_above,
    pack_problems,
    room_floor_bytes,
    settle_exec,
    unpack,
)
from pluralis.cli.provider import BoxId, ProviderError
from pluralis.cli.provision import (
    BOX_LOG,
    BUNDLE_FILE,
    EXIT_BOX_LEFT,
    EXIT_FAIL,
    EXIT_NOT_RENTED,
    EXIT_PASS,
    SETUP_DOWNLOAD_GB,
    SETUP_SCRIPT,
    SSH_WAIT_S,
    NotStarted,
    Order,
    Rental,
    bundle,
    claimed,
    commit_of,
    estimate,
    filled,
    has_gpu,
    held,
    kept_on_box,
    offer_rule,
    read_record,
    run_script,
    write_record,
)
from pluralis.cli.rental import PreconditionError, rental_label
from pluralis.cli.stops import interrupts, shielded
from pluralis.testing.lane_cpu import Unfit
from pluralis.testing.renters import Renter, at_deadline, chosen, pause_of, recorded_id, renter_for
from pluralis.testing.renting import rented_exit


@dataclass(frozen=True, slots=True)
class Unsent:
    """An exec's file, `name` on the box, that failed every try of its send, so its run line, sent last, was never
    asked to start and never can be. Only `run_exec`'s sends make one, never a start that was asked, whose run may
    have begun."""

    name: str


PURPOSE: Final = "gpu-dev"
KIND: Final = "kept"
SETUP_FILE: Final = "setup.sh"
EXEC_SCRIPT_FILE: Final = "exec.sh"
# why: the exec's run line, the lock and its script with the cut and the command, which the box starts detached
EXEC_RUN_FILE: Final = "exec.run"
EXEC_PREFIX: Final = "exec-"
# why: the box's lock, which one exec at a time holds, under the home folder like every path an exec uses on the box
EXEC_LOCK: Final = "exec.lock"
# units: seconds. An exec starts only with more than EXEC_MARGIN_S left before the deadline, and the box cuts its
# setup and command there; a command that outlives TERM by CUT_GRACE_S is killed. The box then packs within the rest
# of SSH_SLACK_S, so a pack that arrives within COPY_TIMEOUT_S comes back before the guard destroys the box; the copy
# back of a larger one runs while it arrives, until the deadline
EXEC_MARGIN_S: Final = COPY_TIMEOUT_S + SSH_SLACK_S
CUT_GRACE_S: Final = 10
# why: the exit status flock gives an exec while another exec holds the box's lock, which the operator is told of and
# nothing settles on, since a command can exit with it too
BUSY: Final = 75
# why: one exec's run on the box, from the shipped commit to its packed out/; @COMMIT@, @BRANCH@, @SETUP@, @GRACE@
# and @EXEC@, the exec's name, are filled in. It runs first with the cut, in UTC epoch seconds, and the command's
# words. Just before the run, awk counts the seconds left until the cut from the box's clock, which date gives it,
# and prints them to the millisecond, or nothing when under a millisecond is left or date gave it nothing, since a
# zero would turn the timeout off; with nothing left the run never starts, which the pack records as stopped. The
# script runs itself again under coreutils' timeout as `run` for the setup and the command, so the cut stops both,
# TERM to their process group and KILL @GRACE@ s later. Then it writes how the exec ended (`command`, with the
# command's own status, `stopped` at the cut, or `setup` when the setup failed), packs out/ and writes the manifest
# last. Its paths are under the home folder, root's /root on the box, where ssh starts and scp's relative paths land
EXEC_SCRIPT: Final = """set -uo pipefail
packed=$HOME/@EXEC@-out
if [ "$1" = run ]; then
    shift
    set -e
    export DEBIAN_FRONTEND=noninteractive PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
    cd "$HOME/work"
    git fetch -q "$HOME/@EXEC@.bundle" @BRANCH@
    git checkout -q -f --detach @COMMIT@
    git clean -q -f -d
    test "$(git rev-parse HEAD)" = "@COMMIT@"
    rustup toolchain install
    tools/gpu-setup @SETUP@
    mkdir -p out
    set +e
    "$@"
    printf 'command %d\\n' "$?" > "$packed/exit-status"
    exit 0
fi
cut=$1
shift
rm -rf "$HOME/work/out" "$packed"
mkdir -p "$packed" || exit 1
left=$(date +%s.%N | awk -v cut="$cut" '{ if (cut - $1 >= 0.001) printf "%.3f", cut - $1 }')
if [ -n "$left" ]; then
    timeout -k @GRACE@ "$left" bash "$HOME/@EXEC@.sh" run "$@"
    ended=$?
else
    ended=124
fi
set -e
mkdir -p "$HOME/work/out" "$packed"
if [ ! -f "$packed/exit-status" ]; then
    case $ended in
    124 | 137) printf 'stopped %d\\n' "$ended" ;;
    *) printf 'setup %d\\n' "$ended" ;;
    esac > "$packed/exit-status"
fi
tar -C "$HOME/work/out" -cf "$packed/out.tar" .
cd "$packed"
sha256sum out.tar exit-status > MANIFEST.part
mv MANIFEST.part MANIFEST.sha256
"""


def keep(args: argparse.Namespace) -> int:
    """The `keep` command claims a new run folder, rents a box whose on-start arms the deadline guard, then settles
    it."""
    ends = Deadline.after(args.hours)
    commit = commit_of(args.commit)
    renter, gpus = chosen(args)
    with claimed(args.run_dir) as run_dir:
        label = rental_label(args.owner, PURPOSE, secrets.token_hex(4))
        disk, setup = args.disk_gb, SETUP_DOWNLOAD_GB
        rule = offer_rule(
            gpus,
            args.max_usd,
            ends,
            args.skip_host,
            disk_gb=disk,
            download_gb=setup,
            min_gpu_bytes={},
            gpus=args.gpus,
            cpu_bf16=args.cpu_bf16,
        )
        record = {"kind": KIND, "profile": args.profile}
        order = Order(
            label=label,
            commit=commit,
            run_dir=run_dir,
            rule=rule,
            deadline=ends,
            max_usd=args.max_usd,
            profile=args.profile,
            onstart=guard_start(label, ends.utc),
            record=record,
        )
        return rented_exit(renter.rent(order, lambda rental: settle(renter, rental, ends.utc)))


def settle(
    renter: Renter,
    rental: Rental,
    deadline: int,
    *,
    ssh_wait_s: float = SSH_WAIT_S,
    guard_wait_s: float = GUARD_WAIT_S,
    pause_s: float | None = None,
) -> int | Unfit:
    """Keep the box once it runs, its ssh answers within `ssh_wait_s`, its guard says within `guard_wait_s` that it
    armed for this instance, label and deadline, its CPU has the flag the rental needs, if any (`Renter.ready`), and
    its setup at the commit passes. A box short of that, an interrupt, a refusal once it exists or any other error
    included, is destroyed after its label is read back, with listings `pause_s` apart, only on proof that it holds
    nothing to keep (`kept_on_box`); otherwise it is left for its guard, and one the bring-up left alone stays as it
    is. A stop interrupts only the steps; from their end through that teardown it is only noted (`shielded`). The Unfit
    of a box destroyed for its CPU, so the renter takes the next offer unless a stop came; else the exit status."""
    reason: str | Unfit | None = "its bring-up or setup did not finish"
    status: int | None = None
    box: Box | None = None
    started: Box | str | None = None
    with shielded() as stops:
        try:  # boundary: a provider failure, a refusal, an OS error or an operator's interrupt ends the steps
            with interrupts():
                started = renter.bring_up(rental)
                if isinstance(started, Box):
                    reason, status = set_up(renter, box := started, rental, deadline, waits=(ssh_wait_s, guard_wait_s))
        except ProviderError as error:
            reason = f"the provider failed while the box started: {error}"
        except (PreconditionError, KeyboardInterrupt, OSError) as error:
            reason = str(error) or "interrupted"
        finally:
            left = started if isinstance(started, str) else None
            if not (kept := reason is None and box is not None and not stops) and left is None:
                say(f"the box is not kept: {reason or 'interrupted'}")
                left, _ = kept_on_box(
                    box, rental.run_dir, SETUP_FILE, status, results=lambda _: None, call_s=PACING.call_s
                )
                if left is None:
                    pause = pause_of(rental.instance_id) if pause_s is None else pause_s
                    left = renter.destroy(rental.instance_id, rental.label, pause_s=pause)
                record = read_record(rental.run_dir)
                spent = estimate(record) if left is None else {}
                write_record(rental.run_dir, {**record, "state": "destroyed" if left is None else "left", **spent})
    if kept and box is not None:
        write_record(rental.run_dir, {**read_record(rental.run_dir), "state": "kept"})
        report_kept(box, rental, deadline)
        return EXIT_PASS
    if left is not None:
        say(f"left: box {rental.label}, since {left}; {at_deadline(rental)}")
        say(f"to end it now: {BOX_COMMAND} destroy --run-dir {rental.run_dir} --no-results")
        return EXIT_BOX_LEFT
    return replace(reason, stopped=bool(stops)) if isinstance(reason, Unfit) else EXIT_FAIL


def set_up(
    renter: Renter, box: Box, rental: Rental, deadline: int, *, waits: tuple[float, float]
) -> tuple[str | Unfit | None, int | None]:
    """Once the box is ready (`Renter.ready`, with `waits`' ssh and guard waits in seconds: its ssh answers, its
    guard armed and its CPU has the flag the rental needs, if any), send the commit and run the setup half of the box
    script (`run_script`, detached and polled, which starts nothing once the rental's deadline has passed). Return None
    when the box is set up, and otherwise why it is not kept: not ready, the Unfit of a CPU without the flag, a copy
    that failed, the deadline, or the setup's status with its output in BOX_LOG; and the setup's exit status, when
    known."""
    ssh_wait_s, guard_wait_s = waits
    refused = renter.ready(box, rental, deadline, ssh_wait_s=ssh_wait_s, guard_wait_s=guard_wait_s)
    if refused is not None:
        return refused, None
    gpu = has_gpu(read_record(rental.run_dir))
    script = filled(SETUP_SCRIPT, commit=rental.commit, profile=rental.profile, gpu=gpu)
    (rental.run_dir / SETUP_FILE).write_text(script, encoding="utf-8")
    ended = run_script(box, rental, SETUP_FILE)
    if isinstance(ended, NotStarted):
        return ended.reason, None
    if ended == PAST_DEADLINE and rental.left_s() <= 0:
        return "the rental's deadline passed while its setup ran", ended
    return (None if ended == 0 else f"its setup exited with status {ended}; {BOX_LOG} holds its output"), ended


def report_kept(box: Box, rental: Rental, deadline: int) -> None:
    """The lines the operator needs: when the box ends, what it can cost, and the exec, destroy and ssh commands."""
    hours = (deadline - time.time()) / 3600.0
    ends = datetime.fromtimestamp(deadline, UTC).isoformat(timespec="seconds")
    spend = rental.usd_per_hour * hours
    say(f"kept instance {rental.instance_id} ({rental.label}) until {ends}, {hours:.2f} h; {at_deadline(rental)}")
    say(
        f"at {rental.usd_per_hour:.3f} USD/h it costs about {spend:.2f} USD more, the ceiling {rental.max_usd:.2f} USD"
    )
    say(f"run a command on it: {BOX_COMMAND} exec --run-dir {rental.run_dir} [--commit REF] -- COMMAND")
    say(f"end it: {BOX_COMMAND} destroy --run-dir {rental.run_dir}")
    known, key = rental.run_dir / "known_hosts", rental.run_dir / KEY_FILE
    say(f"ssh: ssh {BY_HAND} -i {key} -o UserKnownHostsFile={known} -p {box.port} root@{box.host}")


def kept_box(record: dict[str, object], run_dir: Path) -> tuple[BoxId, str, float]:
    """The kept box's id, label and deadline, in UTC epoch seconds, from its record; a record of anything else is
    refused."""
    label = record.get("label")
    if record.get("kind") != KIND or record.get("state") != "kept":
        reason = f"{run_dir} holds no kept box (kind {record.get('kind')!r}, state {record.get('state')!r})"
        raise PreconditionError(reason)
    instance_id = recorded_id(record, run_dir)
    if not isinstance(label, str):
        reason = f"{run_dir}'s record names no instance and label"
        raise PreconditionError(reason)
    return instance_id, label, deadline_in(record, run_dir)


def deadline_in(record: dict[str, object], run_dir: Path) -> float:
    """The kept box's deadline, in UTC epoch seconds, from its record in any state; a record without one is
    refused."""
    deadline = record.get("deadline")
    if not isinstance(deadline, int | float) or isinstance(deadline, bool):
        reason = f"{run_dir}'s record names no deadline"
        raise PreconditionError(reason)
    return float(deadline)


class HistoryError(PreconditionError):
    """A kept box's record whose exec history is not the list of entries exec writes. No command acts on it, since an
    entry read past could be the exec whose `out/` only the box holds; the reason names the entry."""


def exec_history(record: dict[str, object], run_dir: Path) -> list[dict[str, object]]:
    """The execs a kept box's record holds, in the order exec wrote them, each an object with a positive integer `exec`
    of its own and a state exec writes; a record with no execs holds none. A history of any other shape is refused by
    name, so a damaged one never reads as nothing pending."""
    listed = record.get("execs", [])
    if not isinstance(listed, list):
        reason = f"{run_dir}'s record holds execs that are not a list: {listed!r:.120}"
        raise HistoryError(reason)
    entries: list[dict[str, object]] = []
    for position, item in enumerate(cast("list[object]", listed), start=1):
        entry = cast("dict[str, object]", item) if isinstance(item, dict) else {}
        number, state = entry.get("exec"), entry.get("state")
        numbered = isinstance(number, int) and not isinstance(number, bool) and number >= 1
        known = isinstance(state, str) and state in STATES
        if not numbered or not known or any(old["exec"] == number for old in entries):
            reason = f"{run_dir}'s record holds exec entry {position} that is not one exec writes: {item!r:.120}"
            raise HistoryError(reason)
        entries.append(entry)
    return entries


def pending(run_dir: Path, history: list[dict[str, object]]) -> list[dict[str, object]]:
    """The execs of `history`, as `exec_history` reads it, whose `out/` is not proven here, which the box may hold the
    only copy of or still write: every exec but a dropped one, one that never started and a whole one whose pack still
    proves here. Each exec's pack stays on the box beside the others', so any of them may be the only copy."""
    return [
        entry
        for entry in history
        if entry["state"] not in (ExecState.DROPPED, ExecState.UNSTARTED)
        and (entry["state"] != ExecState.WHOLE or pack_problems(folder_of(run_dir, entry) / TRANSFER))
    ]


def folder_of(run_dir: Path, entry: dict[str, object]) -> Path:
    """The exec's folder in the run folder."""
    return run_dir / f"{EXEC_PREFIX}{entry.get('exec')}"


def unkept(
    renter: Renter, run_dir: Path, history: list[dict[str, object]], instance_id: BoxId, label: str, *, deadline: float
) -> list[str]:
    """Why the kept box may still hold the only copy of an exec's `out/`, once what the box has packed of each pending
    exec of `history` is fetched before `deadline`, the box's in UTC epoch seconds; the box is read back only when one
    is pending, and only once this disk's floor (`room_floor_bytes`) is read."""
    waiting = pending(run_dir, history)
    if not waiting:
        return []
    floor_bytes = room_floor_bytes()
    box = renter.reached(instance_id, label, run_dir, deadline=deadline)
    return settle_earlier(box, run_dir, waiting, deadline=deadline, floor_bytes=floor_bytes)


def settle_earlier(
    box: Box | str, run_dir: Path, waiting: list[dict[str, object]], *, deadline: float, floor_bytes: int
) -> list[str]:
    """Settle each exec in `waiting` from `box`, or say why the box cannot be read, recording what each settles to;
    the problems of the ones still pending. A pack that proves here is unpacked without the box, into what this disk
    has free above `floor_bytes`, since the pack is here already; otherwise an exec is whole only once the box's pack
    of it is fetched and proven here before `deadline`, the box's in UTC epoch seconds, and stays pending whatever
    else the box shows."""
    problems: list[str] = []
    for entry in waiting:
        work = folder_of(run_dir, entry)
        if not pack_problems(work / TRANSFER):
            lines = unpack(work, room_bytes=free_above(work, floor_bytes))
            state = ExecState.PENDING if lines else ExecState.WHOLE
            ended, status = exit_of(work / TRANSFER) or (None, None)
        elif isinstance(box, str):
            problems.append(f"{work.name}: its out/ is not proven here and the box was not read: {box}")
            continue
        else:
            work.mkdir(exist_ok=True)
            state, ended, status, lines = settle_exec(box, work, deadline=deadline, floor_bytes=floor_bytes)
        record_exec(run_dir, entry | {"state": state.value, "ended": ended, "status": status})
        problems += [f"{work.name}: {line}" for line in lines]
    return problems


def drop(run_dir: Path, waiting: list[dict[str, object]]) -> None:
    """Record each exec in `waiting` dropped, on the operator's --no-results, and say so; whatever the box holds of its
    `out/` is given up."""
    for entry in waiting:
        record_exec(run_dir, entry | {"state": ExecState.DROPPED.value})
        say(f"{folder_of(run_dir, entry).name}: dropped by --no-results, its out/ never brought back whole")


def exec_on(args: argparse.Namespace) -> int:
    """The `exec` command: refuse what it must, ship the commit to the kept box, run the command there and bring its
    `out/` back."""
    run_dir: Path = args.run_dir.resolve()
    with held(run_dir):
        return exec_held(args, run_dir)


def exec_held(args: argparse.Namespace, run_dir: Path) -> int:
    """The `exec` command once it holds the run folder."""
    record = read_record(run_dir)
    instance_id, label, deadline = kept_box(record, run_dir)
    history = exec_history(record, run_dir)
    refuse_late(deadline)
    floor_bytes = room_floor_bytes()
    commit = commit_of(args.commit)
    renter = renter_for(record, run_dir, vastai=args.vastai, gcloud=args.gcloud)
    box = renter.reached(instance_id, label, run_dir, deadline=deadline)
    if isinstance(box, str):
        say(f"{box}; it was left alone")
        return EXIT_BOX_LEFT
    waiting = pending(run_dir, history)
    if args.no_results:
        drop(run_dir, waiting)
    elif unproven := settle_earlier(box, run_dir, waiting, deadline=deadline, floor_bytes=floor_bytes):
        reason = f"an earlier exec is pending ({'; '.join(unproven)}); --no-results drops it"
        raise PreconditionError(reason)
    number = 1 + max((cast("int", entry["exec"]) for entry in exec_history(read_record(run_dir), run_dir)), default=0)
    work = run_dir / f"{EXEC_PREFIX}{number}"
    if work.exists():
        reason = f"{work} is here though the record holds no exec {number}; move it aside"
        raise PreconditionError(reason)
    entry: dict[str, object] = {"exec": number, "commit": commit, "command": args.words}
    record_exec(run_dir, entry | {"state": ExecState.PENDING.value, "ended": None, "status": None})
    work.mkdir()
    ran = run_exec(box, work, commit=commit, kept=record, command=args.words, deadline=deadline)
    if isinstance(ran, Unsent):
        record_exec(run_dir, entry | {"state": ExecState.UNSTARTED.value, "ended": None, "status": None})
        never = f"its {ran.name} never reached the box"
        say(f"failed: {work.name} never started, since {never}; the next exec needs no --no-results")
        return EXIT_NOT_RENTED
    if isinstance(ran, str):
        state, ended, status, lines = ExecState.PENDING, None, None, [ran]
    else:
        state, ended, status, lines = settle_exec(box, work, deadline=deadline, floor_bytes=floor_bytes)
        if state is ExecState.PENDING:
            lines = [*lines, f"its run line ended {ssh_ending(ran)}"]
    record_exec(run_dir, entry | {"state": state.value, "ended": ended, "status": status})
    for line in lines:
        say(f"{work.name}: {line}")
    if state is not ExecState.WHOLE:
        say(f"{work.name} stays pending until its out/ arrives whole or --no-results drops it")
        return EXIT_BOX_LEFT
    say(f"{work.name} on {commit[:12]}: {ENDINGS.get(str(ended), 'it ended unread')}, exit status {status}")
    say(f"its out/ arrived whole in {work / OUT}")
    return EXIT_PASS if (ended, status) == ("command", 0) else EXIT_FAIL


def record_exec(run_dir: Path, entry: dict[str, object]) -> None:
    """Write an exec's `entry` into the record as it is now, in place of the entry of its number or after the others,
    so no entry another step wrote is lost; a history `exec_history` refuses is never written over."""
    record = read_record(run_dir)
    history = exec_history(record, run_dir)
    mine = [old["exec"] == entry["exec"] for old in history]
    execs = (
        [entry if same else old for old, same in zip(history, mine, strict=True)] if any(mine) else [*history, entry]
    )
    write_record(run_dir, {**record, "execs": execs})


def refuse_late(deadline: float) -> None:
    """Refuse an exec with no more than EXEC_MARGIN_S left before the deadline."""
    left_s = deadline - time.time()
    if left_s <= EXEC_MARGIN_S:
        reason = f"{left_s:.0f} s are left before the box's deadline, and an exec needs {EXEC_MARGIN_S:.0f} s"
        raise PreconditionError(reason)


def run_exec(
    box: Box,
    work: Path,
    *,
    commit: str,
    kept: Mapping[str, object],
    command: list[str],
    deadline: float,
    pacing: Pacing = PACING,
) -> int | Unsent | str:
    """Send the commit, the exec's script, set up from the `kept` record (its profile; no CUDA without a GPU), and its
    run line under names of their own, then start the run line on the box detached (`pluralis.cli.detached`), under
    the box's one exec lock with its stdin closed, and poll it to its end or the box's deadline, so a dropped
    connection or a changed address never ends the command. The box is given the cut, EXEC_MARGIN_S before the
    deadline, as a UTC time and counts the time left to it just before the run, so no wait here extends the run. Return
    the run line's exit status, BUSY when another exec holds the lock and 124 when the deadline passes first, which
    settles nothing; the file that failed every try of its send, so the run line was never asked to start; or, settling
    nothing either, why the run line was not started, or why whether it started is unknown, as for a start whose answer
    never came. The command's own status is in the pack, never here."""
    remote = work.name
    script = filled(EXEC_SCRIPT, commit=commit, profile=kept.get("profile") is True, gpu=has_gpu(kept))
    script = script.replace("@EXEC@", remote).replace("@GRACE@", str(CUT_GRACE_S))
    (work / EXEC_SCRIPT_FILE).write_text(script, encoding="utf-8")
    bundle(commit, work / BUNDLE_FILE)
    # units: UTC epoch seconds
    cut = deadline - EXEC_MARGIN_S
    line = f"flock -n -E {BUSY} {EXEC_LOCK} bash {remote}.sh {cut:.3f} {shlex.join(command)} < /dev/null\n"
    (work / EXEC_RUN_FILE).write_text(line, encoding="utf-8")
    run = f"{remote}.run"
    sends = (
        (work / BUNDLE_FILE, f"{remote}.bundle"),
        (work / EXEC_SCRIPT_FILE, f"{remote}.sh"),
        (work / EXEC_RUN_FILE, run),
    )
    for local, target in sends:
        if box.send(local, target) != 0:
            return Unsent(target)
    if cut - time.time() <= 0:
        return "the cut, EXEC_MARGIN_S before the deadline, passed before it could start"

    def left_s() -> float:
        return deadline - time.time()

    if not started(box, run, left_s, pacing):
        return "its start was never answered before the deadline"
    return finished(box, work, run, left_s, pacing, work / BOX_LOG)


# why: what each way an exec ended means, as the box's exit-status names it
ENDINGS: Final = {
    "command": "its command ran to its end",
    "stopped": f"the box stopped it at the cut, {EXEC_MARGIN_S:.0f} s before its deadline",
    "setup": "its setup on the box failed, so the command never ran",
}


def ssh_ending(status: int) -> str:
    """How an exec's run line ended, as its polls read it, in words for the operator; nothing is settled on it."""
    if status < 0:
        return f"by signal {-status} here"
    reason = ", which the box's lock gives while another exec holds the box" if status == BUSY else ""
    return f"with status {status}{reason}"
