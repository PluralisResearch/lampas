"""The gpu lane's operator command, the CLI's `box` group, rents one GPU box under a spend ceiling, a GCP spot G4 box
by default or a vast.ai box with `--provider vast`, runs `tools/check gpu` there on one commit, copies the result and
its commit back, reads the box's marks back, and destroys the box. GCP's rental is `pluralis.testing.gcp_rental`,
behind the renter port (`pluralis.testing.renters`) every command calls; what follows of offers, invoices, the vast key
and the box's own guard is vast's, and a GCP box's guard is GCP's own run duration, read back before work reaches it.

Usage, from the repository root, CLI being the command `pluralis.cli` installs:

    CLI box run --owner NAME --max-usd USD --hours H --run-dir DIR [--commit REF] [--zone ZONE]...
        [--gcloud PATH] [--disk-gb GB] [--profile] [--checkpoint MODEL_ID [--measure-headroom-gib GIB]]
    op run --env-file FILE -- CLI box run --provider vast --owner NAME --max-usd USD --hours H --run-dir DIR
        [--commit REF] [--gpu NAME]... [--gpus N] [--skip-host ID]... [--disk-gb GB] [--vastai PATH] [--profile]
        [--checkpoint MODEL_ID [--measure-headroom-gib GIB]]
    CLI box destroy --run-dir DIR [--no-results] [--vastai PATH] [--gcloud PATH]
    CLI box attach --run-dir DIR [--vastai PATH] [--gcloud PATH]

`keep` and `exec`, the development box that stays up between GPU checks until a hard deadline, are
`pluralis.testing.devbox`, `extend` moves a vast box's deadline later (`pluralis.testing.extend`), `send` copies the
run folder's files to it (`pluralis.testing.send`), and `destroy` ends a kept box too.

FILE holds one line, `VAST_API_KEY=op://<vault>/<item>/<field>`, a 1Password reference, so the key reaches this
process only at run time and only through `op run`; the command refuses a missing key and an unresolved `op://`
reference, and takes the key from no file and no argument. The vast CLI (`--vastai`, a path or a command on PATH,
`vastai` by default) reads it from the environment, so it appears in no argument list. `run` refuses a CLI it
cannot find before it rents and records the one it found in the rental's record; `destroy` uses that one unless
`--vastai` names another, so the destroy command a run prints works as printed.

`run` keeps the rental's record in DIR, a new or empty folder it claims as `keep` does: `rental.json`, written whole at
each step, the rental's own ssh key (a new ed25519 key, the box's only credential), the commit as a git bundle, the
script the box ran in `box.sh`, the box's whole output in `box.log` and the lane's result in `results/`, with a hidden
`.results.copy-*` folder for each copy of it cut short and each earlier copy a later one replaced. It chooses the
offer of `--gpus` GPUs (one by default) named by `--gpu` (an RTX 5090 by default) on a verified host whose driver runs
CUDA 13 that costs least over the run, whose hourly price, the disk's included, over `--hours` plus its download price
over what the run downloads (the setup's SETUP_DOWNLOAD_GB and the checkpoint's pinned files) stays within `--max-usd`,
with at least `--disk-gb` of disk, 64 GB by default and never less, on a host whose own rental of the machine ends no
earlier than the run's deadline (`pluralis.cli.rental`). It creates the box with that disk, the label
`<owner>-gpu-lane-<nonce>` in the create call and the deadline guard in its on-start (`pluralis.cli.guard`, as
`keep` arms it), attaches the rental's key through the provider's API, and from then on, whatever happens, an
operator's interrupt (SIGINT, SIGTERM or SIGHUP) included, ends in the teardown; nothing reaches the box until its
guard says it armed, so a box whose operator never comes back is destroyed at its deadline by its own key. On the box
it installs git, uv and rustup, clones the commit from the bundle, checks out exactly it, runs `tools/gpu-setup` and
`tools/check gpu`, both with `--profile` when the run has it, and writes a SHA-256 manifest of the lane's files, the
profile's summary and raw reports among them. A run given `--checkpoint MODEL_ID` first fetches that model's pinned
checkpoint on the box with `tools/fetch-checkpoint`, and then the lane runs with the checkpoint step on it
(`--checkpoint-folder`), so its JUnit file and the fetch's log join the manifest; a fetch that fails leaves the lane
unrun. Such a run takes no default GPU, so `--gpu` must name one, and the rule refuses an offer whose GPU holds less
than the checkpoint step's largest stage and the headroom measured for the offer's card and the model
(`pluralis.testing.stage_memory`, `pluralis.engine.plugins.memory`), so a card that cannot hold a stage is never
rented. A GPU whose card and model no run has measured is refused by name before anything is rented, unless
`--measure-headroom-gib GIB` makes the run a measuring one, whose memory tests cap each stage at that headroom
(`pluralis.testing.checkpoint_run`). It also needs the setup's disk, the checkpoint's files and the oracle's converted
copy of its largest file, and a smaller `--disk-gb` is refused before anything is rented. The box script runs detached
and is polled with short calls whose failures are asked again until the deadline (`pluralis.cli.detached`), so a
dropped network or a changed address never ends the run; when this process dies after the script started,
`attach --run-dir DIR` takes the run over, polls it to its end and tears it down as `run` would have. The whole run is
bounded by `--hours` from the command's start, so the search, the bundle and the create come out of it, at most
MAX_HOURS, and a box whose ssh has not taken the rental's key SSH_WAIT_S after it first ran is given up. The teardown
destroys the box only on positive proof that it holds nothing more to keep (`pluralis.cli.provision.kept_on_box`):
the record holds no start of the box script, or the box's start marker says it never started, or the script ended and
its log and the lane's `out/` came back, every file of the manifest with its digest, or the script ended without a
manifest; before the destroy it reads the box back and acts only when its id and whole label are this rental's.
Anything unknown, a script still running, a box it cannot reach, a copy it cannot prove or a destroy the provider
fails, leaves the box for the operator, with the `attach` and `destroy` commands, and its guard still ends it at its
deadline; `destroy --no-results` is their word that nothing needs keeping. After a destroy, the rental's record keeps
vast's invoice for the instance beside the estimate, or why vast gave none yet and the command that reads it later,
and after a teardown's destroy the box script's exit status (`script_status`).

A run's box needs a CPU whose cores have avx512_bf16, since the lane's CPU torch arms multiply bf16 tensors. On vast
the rule passes over an offer whose CPU family is known to lack it and ranks one known to have it first
(`pluralis.cli.cpu_families`), and once the box's guard armed, before the commit reaches it, its own /proc/cpuinfo
must list the flag. A box whose flags lack it is refused in one line and destroyed after its label is read back, and
the next offer on another host is rented, within the same tries as a refused create (`pluralis.testing.lane_cpu`,
`renting.rent`). A GCP G4's CPU, an AMD EPYC 9B45, always has it.

Exit 0 when the lane passed on the commit and the box is gone; 1 when the lane did not pass, the result does not show
the commit or a measuring run's record does not show every stage's excess, or every box rented lacked avx512_bf16, the
box gone; 2 when nothing was rented: a refused precondition, whose line says what to fix, or no offer or no create that
made a box, whose last line says that nothing was rented and what to do next; 3 when the box may still exist.
The precedent is the v4ring harness's `vast.py` and the network bake-off's `rent.py` (`pluralis.cli.rental` names
them). This keeps the label in the create call, one create attempt per offer with an unknown outcome settled from the
listing by the whole label, the label read back before a destroy, and absence from consecutive listings as the
destroy's proof. A create the provider refuses for its offer alone moves to the next offer on another host, at most
`create_tries.CREATE_TRIES` creates, and the API's reason for each refusal reaches the log and the rental's record. The
journals of many hosts, the spares and placement, and a broker that holds the key are left out. The key-holding broker
arrives with the server's fleet manager. The steps of renting the box are `pluralis.cli.provision` and
`pluralis.testing.renting`.
"""

import argparse
import json
import secrets
import shlex
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, cast

from pluralis.cli.box import KEY_FILE, Box
from pluralis.cli.deadline import Deadline
from pluralis.cli.detached import PACING, Pacing, fenced, finished
from pluralis.cli.durable import flushed
from pluralis.cli.gcp import G4_GPU
from pluralis.cli.guard import GUARD_WAIT_S, guard_start
from pluralis.cli.lines import BOX_COMMAND, say
from pluralis.cli.provider import ProviderError
from pluralis.cli.provision import (
    BOX_LOG,
    BOX_SCRIPT_FILE,
    EXIT_BOX_LEFT,
    EXIT_FAIL,
    EXIT_NOT_RENTED,
    EXIT_PASS,
    RENTAL_FILE,
    SETUP_DOWNLOAD_GB,
    SETUP_SCRIPT,
    SSH_WAIT_S,
    STARTED,
    STARTING,
    NotStarted,
    Order,
    Rental,
    claimed,
    commit_of,
    estimate,
    filled,
    held,
    kept_on_box,
    offer_rule,
    read_record,
    run_script,
    write_record,
)
from pluralis.cli.rental import (
    MANIFEST,
    OfferRuleError,
    PreconditionError,
    copy_problems,
    rental_label,
    run_problems,
)
from pluralis.cli.stops import interrupts, releasing, shielded
from pluralis.testing import devbox, extend, gcp_rental, send
from pluralis.testing.gpu_run_args import PURPOSE, parse_arguments
from pluralis.testing.lane_cpu import Unfit
from pluralis.testing.renters import GCP, Renter, at_deadline, chosen, pause_of, recorded_id, renter_for
from pluralis.testing.renting import rented_exit

RESULTS: Final = "results"
# why: where the box keeps a run's checkpoint, on its own disk beside the checkout
CHECKPOINT_FOLDER: Final = "/root/checkpoint"
# why: the lane's half of the box's run, after the setup, to the lane's manifest. @FETCH@ is the fetch of the run's
# checkpoint, @PROFILE@ and @CHECKPOINT@ the lane's flags and @HEADROOM@ a measuring run's headroom, each or nothing;
# a fetch that fails leaves the lane unrun, and the manifest lists whatever the box wrote
LANE_SCRIPT: Final = """mkdir -p out
set +e
lane=0
@FETCH@if [ "$lane" -eq 0 ]; then
    @HEADROOM@tools/check gpu @PROFILE@ @CHECKPOINT@ 2>&1 | tee out/gpu-lane.log
    lane=${PIPESTATUS[0]}
fi
set -e
cd out
files="gpu.json gpu.xml gpu-checkpoint.xml gpu-facts.json gpu-lane.log fetch.log"
sha256sum $(ls $files profile* 2>/dev/null) < /dev/null > MANIFEST.sha256
exit "$lane"
"""
FETCH_LINES: Final = """tools/fetch-checkpoint @MODEL@ @FOLDER@ 2>&1 | tee out/fetch.log
lane=${PIPESTATUS[0]}
"""


def lane_script(checkpoint: str | None, folder: str = CHECKPOINT_FOLDER, *, measuring: int | None = None) -> str:
    """The lane's half of the box's script: the fetch of the model `checkpoint` names into `folder` and the checkpoint
    step on it, or neither, and a measuring run's `measuring` bytes of headroom for the lane's pytest steps."""
    headroom = "" if measuring is None else f"PYTEST_ADDOPTS=--measure-headroom-bytes={measuring} "
    script = LANE_SCRIPT.replace("@HEADROOM@", headroom)
    if checkpoint is None:
        return script.replace("@FETCH@", "").replace("@CHECKPOINT@", "")
    place = shlex.quote(folder)
    fetch = FETCH_LINES.replace("@MODEL@", shlex.quote(checkpoint)).replace("@FOLDER@", place)
    return script.replace("@FETCH@", fetch).replace("@CHECKPOINT@", f"--checkpoint-folder={place}")


def run_on_box(box: Box, rental: Rental, *, pacing: Pacing = PACING) -> int | None:
    """The bundle and the box script are sent, then the script runs with its stdin closed, so no command in it can
    read the script's own text, and its output goes to `box.log` (`run_script`, which starts nothing once the run's
    deadline has passed). It returns the script's exit status, 255 when ssh or scp failed, and 124 at or past the
    run's deadline. The script stays in the run folder as the record of what ran."""
    lane = lane_script(rental.checkpoint, measuring=rental.measure_headroom_bytes)
    script = filled(SETUP_SCRIPT + lane, commit=rental.commit, profile=rental.profile)
    (rental.run_dir / BOX_SCRIPT_FILE).write_text(script, encoding="utf-8")
    ended = run_script(box, rental, BOX_SCRIPT_FILE, pacing=pacing)
    if isinstance(ended, NotStarted):
        say(ended.reason)
        return None
    return ended


def collect(box: Box, run_dir: Path) -> str | None:
    """Copy the lane's files back when the box wrote their manifest, into a folder of this attempt's own, prove them
    whole, and only then rename them to RESULTS, any copy there before set aside in the attempt's folder, so a copy
    cut short never stands where a retry proves its own (scp nests a copy into a folder that exists). The attempt's
    folder goes once it is empty; one that holds a cut copy or the copy set aside stays. RESULTS' entry is on the disk
    itself before this returns, since a None is leave to destroy the box. Return None when they arrived whole, or when
    the box shows it never reached the lane, so nothing needs keeping. Otherwise return why the box must stay for the
    operator."""
    remote = "work/out"
    if box.ssh(f"test -f {remote}/{MANIFEST}", timeout_s=SSH_WAIT_S) == 1:
        say("the box wrote no manifest: it never reached the lane, so there is nothing to keep but box.log")
        return None
    attempt = Path(tempfile.mkdtemp(prefix=f".{RESULTS}.copy-", dir=run_dir))
    if (fetched := box.fetch(remote, attempt / RESULTS)) != 0:
        return f"copying {remote} back failed (scp exit {fetched})"
    if problems := copy_problems(attempt / RESULTS):
        return "; ".join(problems)
    results = run_dir / RESULTS
    if results.exists():
        results.rename(attempt / "replaced")
        (attempt / RESULTS).rename(results)
        flushed(attempt, run_dir)
    else:
        (attempt / RESULTS).rename(results)
        attempt.rmdir()
        flushed(run_dir)
    return None


def rent_and_run(args: argparse.Namespace) -> int:
    """The `run` command checks its preconditions, picks the offer, creates the box, runs it and, from the create
    on, tears it down."""
    deadline = Deadline.after(args.hours)
    if args.checkpoint is None and args.measure_headroom_bytes is not None:
        reason = "--measure-headroom-gib measures the stages of a --checkpoint run; name its model with --checkpoint"
        raise PreconditionError(reason)
    commit = commit_of(args.commit)
    renter, gpus = chosen(args)
    floors, download_gb = ({}, SETUP_DOWNLOAD_GB) if args.checkpoint is None else checkpoint_terms(args, commit)
    label = rental_label(args.owner, PURPOSE, secrets.token_hex(4))
    with claimed(args.run_dir) as run_dir:
        rule = offer_rule(
            gpus,
            args.max_usd,
            deadline,
            args.skip_host,
            disk_gb=args.disk_gb,
            download_gb=download_gb,
            min_gpu_bytes=floors,
            gpus=args.gpus,
            cpu_bf16=True,
        )
        order = Order(
            label=label,
            commit=commit,
            run_dir=run_dir,
            rule=rule,
            deadline=deadline,
            max_usd=args.max_usd,
            profile=args.profile,
            checkpoint=args.checkpoint,
            measure_headroom_bytes=args.measure_headroom_bytes,
            onstart=guard_start(label, deadline.utc),
        )
        return rented_exit(renter.rent(order, lambda rental: teardown_after_run(renter, rental)))


def checkpoint_terms(args: argparse.Namespace, commit: str) -> tuple[dict[str, int], float]:
    """The GPU memory in bytes an offer of each GPU named must have and the GB the box downloads, for a run given
    `--checkpoint`, once the model, the disk, a measuring run's headroom on `commit` and the GPUs are checked
    (`pluralis.testing.checkpoint_run`, which loads torch and huggingface_hub, 0.6 s no other command needs)."""
    from pluralis.testing import checkpoint_run  # noqa: PLC0415  # why: it loads torch, which only --checkpoint needs

    checkpoint = checkpoint_run.checked_disk(args.checkpoint, args.disk_gb)
    measuring = checkpoint_run.checked_headroom(args.checkpoint, args.measure_headroom_bytes, commit)
    names = [G4_GPU] if args.provider == GCP else args.gpu
    floors = checkpoint_run.checked_gpu(args.checkpoint, names, measuring)
    return floors, checkpoint_run.run_download_gb(checkpoint)


@dataclass(slots=True)
class Seen:
    """What a run's steps saw before they ended, however they ended: the box the script ran on, if any, the script's
    exit status, None until one is known, or the wait's PAST_DEADLINE, which the teardown settles, and why the box
    must be left alone, if it must, and whether its CPU lacks the flag the run needs, which once the box is destroyed
    sends the rental to the next offer."""

    box: Box | None = None
    lane: int | None = None
    left: str | None = None
    unfit: Unfit | None = None


def overseen(
    renter: Renter,
    rental: Rental,
    steps: Callable[[Seen], object],
    seen: Seen,
    *,
    pause_s: float,
    pacing: Pacing = PACING,
) -> int:
    """`steps`, which note what they saw in `seen`, then the teardown, however they ended: a provider failure, a
    refusal once the box exists (GCP's bring-up that can't read this machine's address, say), an operator's interrupt
    (SIGINT, or the SIGTERM and SIGHUP `interrupts` raises as one) or any other error ends the steps, never the
    teardown, so no box outlives the command under exit 2, "nothing rented". Only the steps take a stop as an
    interrupt: from their end on, the teardown's own run included, a stop is only noted (`shielded`), so none that
    lands while their end is said skips the teardown. A box destroyed for its CPU keeps in `seen` whether a stop ended
    the steps or came after them, which ends the rental's tries. `run` and `attach` both end here."""
    interrupted = False
    with shielded() as stops:
        try:  # boundary: a provider failure, a refusal or an operator's interrupt ends the steps; the teardown follows
            with interrupts():
                steps(seen)
        except ProviderError as error:
            say(f"the run stopped on the provider: {error}")
        except PreconditionError as error:
            say(f"{error}; the run's steps end here, and the teardown settles its box")
        except KeyboardInterrupt:
            interrupted = True
            say("interrupted: the teardown copies back what the box holds and destroys it")
        finally:
            ended = torn_down(renter, rental, seen, pause_s=pause_s, pacing=pacing)
    if seen.unfit is not None:
        seen.unfit = replace(seen.unfit, stopped=interrupted or bool(stops))
    return ended


def teardown_after_run(
    renter: Renter,
    rental: Rental,
    *,
    pause_s: float | None = None,
    ssh_wait_s: float = SSH_WAIT_S,
    guard_wait_s: float = GUARD_WAIT_S,
    pacing: Pacing = PACING,
) -> int | Unfit:
    """The box's run, then, however it ended, the copy, the checks and the destroy, whose listings are `pause_s` apart.
    The commit and the script reach a box only once it runs, its ssh answers within `ssh_wait_s`, its deadline guard
    says within `guard_wait_s` that it armed and its CPU has the flag the run needs (`Renter.ready`), so a box never
    seen running, unreachable, unguarded or of the wrong CPU holds nothing to keep and is destroyed; another rental's
    instance is left alone. The Unfit of a box destroyed for its CPU, so the renter takes the next offer; otherwise the
    run's exit status."""

    def steps(seen: Seen) -> None:
        started = renter.bring_up(rental)
        if not isinstance(started, Box):
            seen.left = started
            return
        deadline = recorded_deadline(rental)
        refused = renter.ready(started, rental, deadline, ssh_wait_s=ssh_wait_s, guard_wait_s=guard_wait_s)
        if refused is not None:
            say(f"nothing reached the box: {refused}")
            seen.unfit = refused if isinstance(refused, Unfit) else None
            return
        seen.box = started
        seen.lane = run_on_box(started, rental, pacing=pacing)

    pause = pause_of(rental.instance_id) if pause_s is None else pause_s
    seen = Seen()
    ended = overseen(renter, rental, steps, seen, pause_s=pause, pacing=pacing)
    return seen.unfit if seen.unfit is not None and ended != EXIT_BOX_LEFT else ended


def recorded_deadline(rental: Rental) -> int:
    """The rental's deadline as its record keeps it, in UTC epoch seconds, the one its guard counts down to."""
    deadline = read_record(rental.run_dir).get("deadline")
    if not isinstance(deadline, int):
        reason = f"{rental.run_dir / RENTAL_FILE} holds no deadline"
        raise PreconditionError(reason)
    return deadline


def torn_down(renter: Renter, rental: Rental, seen: Seen, *, pause_s: float, pacing: Pacing = PACING) -> int:
    """The teardown of a run whose steps saw `seen`, under `shielded`: the box is destroyed only on positive proof that
    it holds nothing more to keep (`kept_on_box`: its script never started, or it ended and its log and the lane's
    results are copied back and proved), and otherwise left with the commands that finish or end it; its guard stops or
    destroys it at its deadline. A provider failure during the destroy leaves the box too, and the record is written
    either way. The exit is judged on the script's status as `kept_on_box` settles it, so the wait's PAST_DEADLINE is
    never taken for the script's own end. A box the provider shows stopped (`Rental.stopped`, a GCP preemption) is left
    with its disk, since a script its stop killed reads as one that failed, and when that stop came before the deadline
    the record says so, with the time this teardown saw it (`preempted_utc`), so `tools/land` attaches to the box; a
    stop past it is GCP's guard, which a new rental would meet again. The record of a box this destroys keeps the
    script's exit status as `kept_on_box` settled it (`script_status`), 137 for a script its box's restart ended before
    it wrote one (`detached.RESTARTED`), so `tools/land` can tell a lane GCP's stop killed from one that ended on its
    own. A box destroyed for its CPU ends with EXIT_FAIL and no word of results it was never meant to give. Its caller,
    `overseen`, holds that shield from the steps' end on."""
    left, lane = seen.left, seen.lane
    stopped = rental.stopped()
    preempted = {"preempted_utc": int(time.time())} if stopped and rental.clock() < rental.deadline else {}
    if left is None and stopped:
        left = "the provider stopped it while its script ran, its disk whole"
    if left is None:
        left, lane = kept_on_box(
            seen.box,
            rental.run_dir,
            BOX_SCRIPT_FILE,
            seen.lane,
            results=lambda box: collect(box, rental.run_dir),
            call_s=pacing.call_s,
        )
    if lane is not None:
        say(f"the box's script ended with exit status {lane}")
    hours = (time.monotonic() - rental.created) / 3600.0
    spend = hours * rental.usd_per_hour + rental.download_gb * rental.usd_per_download_gb
    terms = f"{hours:.2f} h and up to {rental.download_gb:.0f} GB of download"
    say(f"about {spend:.2f} USD by the offer's prices, {terms}, the ceiling {rental.max_usd:.2f} USD")
    if left is None:
        left = renter.destroy(rental.instance_id, rental.label, pause_s=pause_s)
    record = json.loads((rental.run_dir / RENTAL_FILE).read_text(encoding="utf-8"))
    spent = renter.spent(rental.instance_id, rental.label) if left is None else {}
    state = "destroyed" if left is None else "left"
    ended = {"script_status": lane} if left is None and lane is not None else {}
    write_record(rental.run_dir, {**record, "state": state, "spend_usd": spend, **spent, **preempted, **ended})
    if left is not None:
        say(f"left: box {rental.label}, since {left}; {at_deadline(rental)}")
        say(f"to finish it: {BOX_COMMAND} attach --run-dir {rental.run_dir}")
        say(f"to end it now: {BOX_COMMAND} destroy --run-dir {rental.run_dir} [--no-results]")
        return EXIT_BOX_LEFT
    if seen.unfit is not None:
        return EXIT_FAIL
    problems = result_problems(rental)
    for problem in problems:
        say(problem)
    return EXIT_PASS if not problems and lane == 0 else EXIT_FAIL


def result_problems(rental: Rental) -> list[str]:
    """Why the rental's copied results don't show the gpu lane passing on its commit and, for a measuring run, every
    stage's excess, since a commit whose step caps and records nothing passes its tests; nothing when they do."""
    results = rental.run_dir / RESULTS
    if not results.is_dir():
        return ["the box returned no results"]
    problems = run_problems(results, rental.commit)
    if rental.measure_headroom_bytes is not None and rental.checkpoint is not None:
        from pluralis.testing import checkpoint_run  # noqa: PLC0415  # why: it loads torch, which only --checkpoint needs

        problems += checkpoint_run.measurement_verdict(results, rental.checkpoint)
    return problems


def destroy_left(args: argparse.Namespace, *, pause_s: float | None = None) -> int:
    """The `destroy` command destroys the box a run left, after its results are proven whole or the operator says
    none matter, which drops each pending exec of a kept box in its record, and after its label is read back; the
    listings that prove it gone are `pause_s` apart, the provider's own pause by default."""
    run_dir: Path = args.run_dir.resolve()
    with held(run_dir):
        return destroy_held(args, run_dir, pause_s=pause_s)


def destroy_held(args: argparse.Namespace, run_dir: Path, *, pause_s: float | None) -> int:
    """The `destroy` command once it holds the run folder. A GCP record whose create never named its VM is settled by
    the VMs GCP lists under its labels first (`gcp_rental.settled`); a refused destroy leaves the box as it found it
    (`Renter.rest`)."""
    record = read_record(run_dir)
    if record.get("instance") is None and isinstance(record.get("gcloud"), str):
        named = gcp_rental.settled(record, run_dir, gcloud_cli=args.gcloud)
        if named is None:
            write_record(run_dir, {**record, "state": "not_created"})
            say(f"GCP lists no VM labelled {record.get('label')}, so nothing was rented and nothing is left")
            return EXIT_PASS
        record = named
    instance_id, label = recorded_id(record, run_dir), record.get("label")
    if not isinstance(label, str):
        reason = f"{run_dir / RENTAL_FILE} names no created instance and label"
        raise PreconditionError(reason)
    kept = record.get("kind") == devbox.KIND
    history = devbox.exec_history(record, run_dir) if kept else []
    renter = renter_for(record, run_dir, vastai=args.vastai, gcloud=args.gcloud)
    pause_s = pause_of(instance_id) if pause_s is None else pause_s
    if args.no_results and kept:
        devbox.drop(run_dir, devbox.pending(run_dir, history))
    elif not args.no_results:
        try:  # boundary: the provider while a kept box's results are fetched; a box this command started is stopped
            problems = (
                devbox.unkept(
                    renter, run_dir, history, instance_id, label, deadline=devbox.deadline_in(record, run_dir)
                )
                if kept
                else copy_problems(run_dir / RESULTS)
            )
        except ProviderError:
            renter.rest(instance_id, label)
            raise
        if problems:
            say("; ".join(problems))
            renter.rest(instance_id, label)
            say("not destroying: copy the results first, or pass --no-results if nothing needs keeping")
            return EXIT_BOX_LEFT
    left = renter.destroy(instance_id, label, pause_s=pause_s)
    spent = {**estimate(record), **renter.spent(instance_id, label)} if left is None else {}
    write_record(run_dir, {**read_record(run_dir), "state": "destroyed" if left is None else "left", **spent})
    if left is not None:
        say(left)
        return EXIT_BOX_LEFT
    say(f"instance {instance_id} ({label}) is gone")
    return EXIT_PASS


def attach(args: argparse.Namespace, *, pause_s: float | None = None, pacing: Pacing = PACING) -> int:
    """The `attach` command takes over a run whose box script was starting or started when its operator process died:
    it holds the run folder, reconciles the record with the box, whose start marker says whether the script ever
    started, polls a started one to its end or the run's deadline, and tears the run down as `run` would have."""
    run_dir: Path = args.run_dir.resolve()
    with held(run_dir):
        record = read_record(run_dir)
        stands = record.get("kind") != devbox.KIND and record.get("state") != "destroyed"
        if not stands or record.get("script") not in (STARTING, STARTED):
            reason = f"{run_dir / RENTAL_FILE} is no run whose box script started on a box that stands; see destroy"
            raise PreconditionError(reason)
        renter = renter_for(record, run_dir, vastai=args.vastai, gcloud=args.gcloud)
        rental = renter.watched(rental_of(record, run_dir))

        def steps(seen: Seen) -> None:
            started = renter.wait_running(rental)
            if not isinstance(started, Box):
                seen.left = started
                return
            seen.box = started
            if fenced(started, BOX_SCRIPT_FILE, call_s=pacing.call_s) is not False:
                seen.lane = finished(started, run_dir, BOX_SCRIPT_FILE, rental.left_s, pacing, run_dir / BOX_LOG)

        pause = pause_of(rental.instance_id) if pause_s is None else pause_s
        return overseen(renter, rental, steps, Seen(), pause_s=pause, pacing=pacing)


def rental_of(record: dict[str, object], run_dir: Path) -> Rental:
    """The rental a run's record describes, its times on this process's monotonic clock, for `attach`."""
    fields = ("instance", "label", "commit", "usd_per_hour", "usd_per_download_gb", "download_gb", "max_usd")
    missing = [name for name in (*fields, "deadline", "created_utc") if record.get(name) is None]
    if missing:
        reason = f"{run_dir / RENTAL_FILE} lacks {', '.join(missing)}"
        raise PreconditionError(reason)
    to_monotonic = time.monotonic() - time.time()
    model, measuring = record.get("checkpoint"), record.get("measure_headroom_bytes")
    whole = isinstance(measuring, int) and not isinstance(measuring, bool) and measuring > 0
    if (model, measuring) != (None, None) and not (isinstance(model, str) and whole):
        reason = (
            f"{run_dir / RENTAL_FILE} keeps checkpoint {model!r} and measure_headroom_bytes {measuring!r}: "
            "a measuring run keeps both, a model id and whole bytes above zero, and other runs neither"
        )
        raise PreconditionError(reason)
    return Rental(
        instance_id=recorded_id(record, run_dir),
        label=cast("str", record["label"]),
        commit=cast("str", record["commit"]),
        run_dir=run_dir,
        usd_per_hour=float(cast("float", record["usd_per_hour"])),
        usd_per_download_gb=float(cast("float", record["usd_per_download_gb"])),
        download_gb=float(cast("float", record["download_gb"])),
        max_usd=float(cast("float", record["max_usd"])),
        created=float(cast("float", record["created_utc"])) + to_monotonic,
        deadline=float(cast("int", record["deadline"])) + to_monotonic,
        public_key=(run_dir / f"{KEY_FILE}.pub").read_text(encoding="utf-8").strip(),
        checkpoint=cast("str | None", model),
        measure_headroom_bytes=cast("int | None", measuring),
    )


# why: each command by the name argparse records, so no name falls through to a destroy
COMMANDS: Final[dict[str, Callable[[argparse.Namespace], int]]] = {
    "run": rent_and_run,
    "keep": devbox.keep,
    "exec": devbox.exec_on,
    "extend": extend.extend,
    "send": send.send,
    "destroy": destroy_left,
    "attach": attach,
}


def destroy_noted(signum: int) -> None:
    """The operator's line for a stop `destroy` notes and goes on past, so it finishes the destroy it began, or the
    fetch of a kept box's results before it, which may end in a refusal to destroy instead."""
    say(f"signal {signum} noted: destroy runs on to its end, which destroys the box or says why not")


def main(argv: Sequence[str]) -> int:
    """Run one command; a refused precondition rents nothing and exits 2, and a provider failure the command did not
    settle exits 3, since a box may exist. `destroy` notes every stop and goes on (`stops.releasing`); each other
    command ends its steps at the first, in its teardown when it has one."""
    args = parse_arguments(argv)
    try:  # boundary: a refusal before any rental, or a provider failure or an interrupt no step settled, in one line
        with releasing(destroy_noted) if args.command == "destroy" else interrupts():
            return COMMANDS[args.command](args)
    except KeyboardInterrupt:
        say(f"interrupted before a teardown could start: see rental.json, then {BOX_COMMAND} destroy --run-dir DIR")
        return EXIT_BOX_LEFT
    except (PreconditionError, OfferRuleError) as error:
        say(str(error))
        return EXIT_NOT_RENTED
    except ProviderError as error:
        say(f"{error}; a box may exist: see rental.json in the run folder, then {BOX_COMMAND} destroy --run-dir DIR")
        return EXIT_BOX_LEFT
