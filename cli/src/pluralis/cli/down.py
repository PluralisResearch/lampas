"""`down [RUN]`: end a run, records first.

With no RUN it ends the one live run, a run whose ownership log still holds a box (`runs.live`), so a run whose laptop
crashed counts; with several live it lists them and refuses, exit 2. A run whose command still holds its lock is asked
to tear down itself: that command, read back by its pid and start time from the run's holder record, gets SIGTERM, and
`down` waits for the lock. Holding the lock, it stops each process group the holder record names whose leader still
runs as recorded, then ends the boxes under placement's own lock, as the ring run's teardown does:

- A run that served a ring (`ring/ring.json`) gets the ring's teardown (`ring_teardown.teardown`): each box's records
  packed there, copied home and proven by their SHA-256 before any destroy, then every box the ownership log holds
  released, each destroy after its label reads back. A box whose records exist and aren't proven copied stays, and
  its guard ends it at the deadline.
- A box of the ring that doesn't answer is lost: its provider, read now, shows it not this run's, or shows it this
  run's and its ssh fails or times out once its cloud's rules admit this machine (`unanswered`). A provider read that
  fails shows nothing of the box, so it marks none lost, and the box stays unreached, as another owner's does; nor
  does a failed admission, after which its copy is still tried. The first time `down` or the run's own command sees
  a box lost, it is marked (`runs.Windows.mark`), and the teardown runs again every RETRY_S while a lost box waits.
  LOST_COPY_S after its first mark, if it still doesn't answer, its copies are given up and it is destroyed through
  its provider's API after its label reads back, its minute pulls standing as its records. One that answers then has
  its records copied before any release, or stays, as a reachable box whose records can't be copied does, and one
  whose owner can't be read then stays unreached; a box the run no longer holds, or whose records came home or were
  proven absent by then, is never given up, whichever `down` reaches it (`runs.Windows.give_up`). The window runs on
  this command's monotonic clock (`runs.Windows`), from the mark when `down` makes it and from its first read of a
  mark the run's own command made, and `down` waits on that clock, so a clock set while it waits neither stretches nor
  cuts a window. The passes end once no lost box waits: each box is marked once, and the first pass once its window
  has passed gives it up or leaves it to the teardown, so no deadline set before the first pass cuts a window short.
  A mark whose window had passed when `down` first read it is judged only after a pass has asked its box for its
  records. A box that answers but whose pack or copy home got no answer (`ring_teardown.Unanswered`) gets the same
  window in this command alone, with no mark, so the passes ask it again and no `down` gives it up on that call.
- A run that never served a ring holds no records on its boxes, so placement's release destroys every box it holds.
- A run that holds no box but has no record of a `down` that ended it whole, as after a crash between the last
  destroy and the record, gets the release run again, since the crash may have come before the release dropped the
  run's network rules or recorded what it left, then its serving marker cleared and its record written again from
  the run folder, a box with no copy of its records home ending in its minute pulls once one came home or the run
  gave its copies up.
- A run whose ownership log holds a box but whose seed is missing reaches no provider: each box it holds is named as
  kept and `down` fails.

Before any of that, every box the owner's labels show on vast and on the run's clouds that no run's ownership log
holds is listed, and nothing destroys it. The settings file (`accounts.load_settings`) fills in the vast key where the
environment lacks it. The run's record is `down.json`; the teardown's and the release's own lines go to `down.log`, and
to stderr under `-v` without `--json`, as any other line a provider call prints does, else nowhere, so stdout holds
`--json`'s steps alone. Every ^C, SIGTERM or SIGHUP, from the settings read on, the wait for the run's own command
included, is only noted, said at once, and `down` ends the run first (`stops.releasing`), its lines dropped once the
terminal closes. Exit 0 once every box the run held reads back as gone; 2 when the command line names no run it can
end; 3 when a box may still exist, named with the command that ends it.
"""

import argparse
import contextlib
import signal
import sys
import threading
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal, NamedTuple, TextIO

import msgspec
from msgspec.structs import replace

from pluralis.cli import accounts, console, logins, names, runs
from pluralis.cli.box import SSH_SLACK_S, OwnerUnread
from pluralis.cli.lines import written
from pluralis.cli.names import settings_file
from pluralis.cli.placement import cloud, extend, extensions, hunt, records, seed_records
from pluralis.cli.placement import command as placement
from pluralis.cli.placement.fleet import GUARD_GRACE_S
from pluralis.cli.placement.records import StepRefusedError
from pluralis.cli.provider import VAST, BoxId, Provider, ProviderError
from pluralis.cli.provision import EXIT_BOX_LEFT, EXIT_NOT_RENTED, EXIT_PASS, checked_key, found_cli, held
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_cut import stage_roles
from pluralis.cli.ring_run import PROBED, RECORD_FILE, Placed, placed_ring
from pluralis.cli.ring_serving import RunRecord
from pluralis.cli.ring_serving import ended as ended_run
from pluralis.cli.ring_teardown import Unanswered, owned, records_home, ring_providers, settled, teardown, unadmitted
from pluralis.cli.stops import Threads, releasing
from pluralis.cli.vast import LIST_PAUSE_S, Vast, VastProvider

# units: seconds. A lost box's copies are tried this long from its first mark before it is destroyed without them
LOST_COPY_S: Final = 600.0
# units: seconds between two teardown passes while a lost box waits
RETRY_S: Final = 60.0
# units: seconds `down` waits for the run's command to end the run once asked: that command's teardown copies every
# box's records, each copy bounded by `box.COPY_TIMEOUT_S` (600 s), and tries a lost box's copies for LOST_COPY_S
HOLDER_WAIT_S: Final = 1800.0
# why: ssh's own failure, 255, and a call past its bound, 124, say the box didn't answer; any other status is the
# command's own
UNANSWERED: Final = frozenset({255, 124})
# why: a `pulls` end's note when the run gave a box's copies up and none of its minute pulls came home
NO_PULL: Final = "no minute pull came home"
# why: the line every stop gets, since `down` ends the run before it stops
NOTED: Final = "noted; down finishes ending the run first, since stopping now could leave a box billing"


class Ended(msgspec.Struct, frozen=True, kw_only=True):
    """How one box of the run ended: its records copied home (`records`), its minute pulls standing as its records
    when no copy came home, or none if its copies were given up before one came home (`pulls`), released with no
    records to copy (`released`), or kept (`kept`); with the folder, the time or the reason that goes with it."""

    box: str
    instance: str
    role: str | None
    end: Literal["records", "pulls", "released", "kept"]
    note: str


class Down(msgspec.Struct, frozen=True, kw_only=True):
    """`down`'s record of a run: each box's end, what a provider was left with, the box time billed in USD at the
    listed hourly prices with transfer not counted, the boxes that total leaves out for want of a listed price, and
    the exit status."""

    run: str
    utc: str
    boxes: list[Ended]
    left: dict[str, str]
    box_time_usd: float
    unpriced: list[str]
    status: int


class Closing(NamedTuple):
    """How the command ends: its exit status, and the closing refusal or failure line with its `fix` when it has one.
    The closing line comes last, after the listing of the boxes no run holds."""

    status: int
    line: str | None = None
    fix: str | None = None


class Lines:
    """The command's lines: a step line on stderr in its form (`console.screen`), or under `--json` one JSON object a
    step on stdout; a refusal or a failure is one line on stderr either way, with its `fix` line but under `--json`. A
    line a closed terminal or a pipe no one reads refuses is dropped (`lines.written`), so no line ends the run's
    end."""

    def __init__(self, *, json: bool, out: TextIO, err: TextIO) -> None:
        self.json, self.out, self.screen = json, out, console.screen(err, rich=False if json else None)

    def say(self, word: str, text: str) -> None:
        """One step line."""
        if self.json:
            written(lambda: self.out.write(msgspec.json.encode({"step": word, "text": text}).decode() + "\n"))
        else:
            written(lambda: self.screen.show(*console.step_line(word, text)))

    def stop(self, line: str, fix: str | None = None) -> None:
        """A refusal's or a failure's one line, and its `fix` line."""
        if self.json:
            step = {"step": line.split(":", 1)[0], "text": line, "fix": fix}
            written(lambda: self.out.write(msgspec.json.encode(step).decode() + "\n"))
        written(lambda: self.screen.show(*console.stop_line(line)))
        if fix is not None and not self.json:
            self.say("fix", fix)


class _Log:
    """A text stream for the lines a deeper layer prints: each of `streams` that is given, the run's log and stderr
    under `-v` among them, one line at a time from every thread, but one that refused a write, as a closed terminal
    does (`lines.written`); with none given, it drops every line."""

    def __init__(self, *streams: TextIO | None) -> None:
        self.streams, self.lock = [stream for stream in streams if stream is not None], threading.Lock()

    def write(self, text: str) -> int:
        with self.lock:
            self.streams = [each for each in self.streams if written(lambda each=each: each.write(text))]
        return len(text)

    def flush(self) -> None:
        with self.lock:
            self.streams = [each for each in self.streams if written(each.flush)]


@contextlib.contextmanager
def logged(run: Path, echo: TextIO | None) -> Generator[None]:
    """The teardown's and the release's lines, which they print, sent to the run's log and to `echo` for the block."""
    with (run / runs.DOWN_LOG).open("a", encoding="utf-8") as log, contextlib.redirect_stdout(_Log(log, echo)):
        yield


def ending(command: str, run: Path) -> str:
    """The command that ends `run`."""
    return f"{command} down {run.name}"


def _ask_holder(run: Path, lines: Lines) -> str | None:
    """Send SIGTERM to the run's command, once its holder record shows it still runs as recorded, so it tears its run
    down itself; None once asked, otherwise why no command was asked, since another command holds the run."""
    holder = runs.holder(run)
    if holder is None or holder.command is None or not runs.signalled(holder.command, signal.SIGTERM):
        return f"another command holds run {run.name}"
    lines.say("stop", f"asked run {run.name}'s command (pid {holder.command.pid}) to end its run")
    return None


def _stop_groups(run: Path) -> None:
    """End each process group the run's holder record names whose leader still runs as recorded: the tunnel and the
    sleep inhibitor its command started in sessions of their own."""
    holder = runs.holder(run)
    for group in holder.groups if holder is not None else ():
        runs.signalled(group, signal.SIGTERM, group=True)


def unanswered(placed: Placed, providers: Mapping[str, Provider], roles: Collection[str]) -> dict[str, str]:
    """Why each box of `roles` doesn't answer, by role, once the run's cloud rules admit this machine's address as
    measured now and wherever it moves (`cloud.admit_here`): one its provider shows not this run's
    (`ring_teardown.owned`), or one whose ssh fails or runs past SSH_SLACK_S. Not one whose owner can't be read
    (`OwnerUnread`), since no command reaches a box before its owner reads as this run's, nor, unverified, one on a
    cloud whose admission failed (`ring_teardown.unadmitted`), whose firewall may refuse this machine's ssh."""
    here = cloud.admit_here(providers if roles else {})
    boxes = placed.readmitted(here.readmit).boxes

    def why(role: str) -> str | None:
        ring_box = boxes[role]
        refusal = owned(providers, ring_box)
        if refusal is not None:
            return None if isinstance(refusal, OwnerUnread) else refusal
        if unadmitted(here.refused, ring_box) is not None:
            return None
        status = ring_box.box.ssh("true", timeout_s=SSH_SLACK_S)
        return f"its ssh didn't answer (exit {status})" if status in UNANSWERED else None

    with Threads(max(1, len(roles))) as pool:
        found = dict(zip(roles, pool.map(why, roles), strict=True))
    return {role: reason for role, reason in found.items() if reason is not None}


class Passes(msgspec.Struct, frozen=True, kw_only=True):
    """What the ring's teardown passes left: why each kept box stays, by role, and the last release's exit status."""

    kept: dict[str, str]
    released: int


def _pass(
    placed: Placed,
    run: Path,
    vastai: str,
    providers: Mapping[str, Provider],
    windows: runs.Windows,
    pause_s: float,
    step: Callable[[str, str], None],
) -> Passes:
    """One teardown pass: each lost box whose window has ended released unreached once its copies are settled or it
    still doesn't answer, its copies given up while the run still owes them (`runs.Windows.give_up`), the teardown,
    each kept box that doesn't answer marked lost, and each kept box whose own call got no answer (`Unanswered`) given
    a window as a lost box is, unmarked, so the passes ask it again; each window opened said by `step`."""
    boxes = {role: box.candidate.instance_id for role, box in placed.boxes.items()}
    given_up = windows.give_up(boxes, lambda roles: unanswered(placed, providers, roles))
    ends = ending(names.command(), run)
    kept, released = teardown(placed, run / runs.RING, vastai, pause_s, ends=ends, given_up=given_up)
    marked = runs.first_lost(run)
    unmarked = [role for role in kept if role not in marked]
    silent = unanswered(placed, providers, unmarked)
    for role in unmarked:
        why = silent.get(role) or kept[role]
        if role not in silent and not isinstance(why, Unanswered):
            continue
        if (until := windows.opened(role, why, lost=role in silent)) is not None:
            box, again = placed.boxes[role].candidate.name, console.clock_time(until, windows.clock.wall())
            step("retry", f"the {role} box ({box}): {why}; asking it for its records again until {again}")
    return Passes(kept={role: str(why) for role, why in kept.items()}, released=released)


def ring_ended(  # noqa: PLR0913  # why: the ring, its run and CLI, `down`'s four paces and the line for the user
    placed: Placed,
    run: Path,
    vastai: str,
    *,
    lost_copy_s: float,
    retry_s: float,
    pause_s: float,
    clock: hunt.HuntClock,
    step: Callable[[str, str], None],
) -> Passes:
    """The ring's teardown in passes (`_pass`), each window a pass opens said by `step`, a pass every `retry_s` of
    `clock`'s waits while a lost box waits for its window to end. Each kept box is marked lost at most once and judged
    by the first pass once its window ends, at most `lost_copy_s` of `clock`'s monotonic time after `down` marks it or
    first reads its mark (`runs.Windows`): given up if it still doesn't answer, and otherwise left to that pass's
    teardown, so the passes end."""
    providers = ring_providers(placed.seed, Vast(cli=found_cli(vastai)))
    windows = runs.Windows(run, lost_copy_s, clock)
    passes = _pass(placed, run, vastai, providers, windows, pause_s, step)
    while (wait_s := windows.wait_s(passes.kept, retry_s)) is not None:
        clock.sleep(wait_s)
        passes = _pass(placed, run, vastai, providers, windows, pause_s, step)
    return passes


def _ring_record(run: Path) -> RunRecord | None:
    """The ring run's record, naming the box of each role, or None when the run never served a ring."""
    path = run / runs.RING / RECORD_FILE
    return msgspec.json.decode(path.read_bytes(), type=RunRecord) if path.is_file() else None


def box_time_usd(run: Path, seed: seed_records.Seed) -> tuple[float, list[str]]:
    """The box time the run billed in USD: each candidate's listed hourly price from its first sighting in the
    ownership log to the destroy that proved it gone, or to now while it's held, and each box the total leaves out
    since the seed lists no price for it (a box whose create reply was lost, or whose seed update a crash cut short).
    Transfer isn't counted."""
    first: dict[BoxId, datetime] = {}
    for line in records.lines(run / runs.PLACE, records.OWNED, records.Sighting):
        first.setdefault(line.instance, datetime.fromisoformat(line.utc))
    gone = {instance: datetime.fromisoformat(utc) for instance, utc in runs.gone_utc(run).items()}
    price = {c.instance_id: c.usd_per_hour for c in seed.candidates if c.instance_id is not None}
    now = datetime.now(UTC)
    hours = {instance: (gone.get(instance, now) - at).total_seconds() / 3600 for instance, at in first.items()}
    usd = sum(price[instance] * hours[instance] for instance in hours if instance in price)
    return usd, [records.box_key(instance) for instance in hours if instance not in price]


def _released(run: Path) -> records.Released | None:
    """The run's last release record, None when no release ran."""
    path = run / runs.PLACE / records.RELEASE
    return records.read(path.parent, path.name, records.Released) if path.is_file() else None


def _left(run: Path) -> dict[str, str]:
    """What a provider was left with after the run's last release, by provider, with why."""
    return dict(release.left) if (release := _released(run)) else {}


def _ended_whole(run: Path) -> bool:
    """Whether the run holds no box, and a `down` ended it whole and wrote its record saying so."""
    path = run / runs.DOWN_FILE
    return not runs.live(run) and path.is_file() and records.read(run, runs.DOWN_FILE, Down).status == EXIT_PASS


def ends(run: Path, seed: seed_records.Seed, ring: RunRecord | None, passes: Passes | None) -> list[Ended]:
    """How each box the run ever held ended, in the order the ownership log first saw them, from the run folder: a box
    gone with its records home (`ring_teardown.records_home`, which puts back a proven copy a crash left in its
    attempt's folder) ended in them; one with none home but a minute pull ended in its minute pulls, named with their
    folder, whatever a later proof or release says; one with neither ended in its minute pulls, none home, once the run
    gave its copies up, whichever command gave them up (`runs.given_up`), unless a pass then proved it held none
    (`ring_teardown.settled`), and otherwise was released with none to copy, as a lost box that answered again was."""
    role_of = {name: role for role, (name, _) in (ring.boxes if ring else {}).items()}
    name_of = {c.instance_id: c.name for c in seed.candidates if c.instance_id is not None}
    still = runs.held(run)
    given_up = runs.given_up(run)
    outstanding = release.outstanding if (release := _released(run)) else {}
    seen = dict.fromkeys(line.instance for line in records.lines(run / runs.PLACE, records.OWNED, records.Sighting))
    result: list[Ended] = []
    for instance in seen:
        name = name_of.get(instance, str(instance))
        role = role_of.get(name)
        key = records.box_key(instance)
        if instance in still:
            why = (passes.kept.get(role) if passes and role else None) or outstanding.get(key, "it wasn't proven gone")
            end, note = "kept", why
        elif role and (home := records_home(run / runs.RING, role)) is not None:
            end, note = "records", str(home)
        elif role and (pulled := runs.last_pull(run, role)) is not None:
            end, note = "pulls", f"to the {console.clock_time(pulled.utc)} pull, in {pulled.folder}"
        elif role and role in given_up and not settled(run / runs.RING, role):
            end, note = "pulls", NO_PULL
        else:
            end, note = "released", "no records to copy"
        result.append(Ended(box=name, instance=key, role=role, end=end, note=note))
    return result


class Options(msgspec.Struct, frozen=True, kw_only=True):
    """How `down` paces itself: a lost box's window, the passes' spacing, the release's listing pause, the wait for
    the run's own command, and the clock a lost box's window runs on and the passes wait on; the module's constants
    and the system's clocks unless a test sets them."""

    lost_copy_s: float = LOST_COPY_S
    retry_s: float = RETRY_S
    pause_s: float = LIST_PAUSE_S
    holder_wait_s: float = HOLDER_WAIT_S
    echo: bool = False
    clock: hunt.HuntClock = hunt.SYSTEM_CLOCK


def end_run(run: Path, lines: Lines, options: Options) -> Closing:
    """End `run` once this command holds its lock, asking the run's own command to end it first when that command
    holds the lock (the module's docstring); how the command ends."""
    with runs.locked(run, wait_s=0.0) as taken:
        if taken:
            return _ended(run, lines, options)
    if (why := _ask_holder(run, lines)) is not None:
        return Closing(EXIT_BOX_LEFT, f"failed: {why}; rerun once it ends", ending(names.command(), run))
    with runs.locked(run, wait_s=options.holder_wait_s) as taken:
        if taken:
            return _ended(run, lines, options)
    waited = f"{options.holder_wait_s / 60:.0f} min"
    return Closing(
        EXIT_BOX_LEFT,
        f"failed: run {run.name}'s command still holds it {waited} after it was asked to end; rerun once it ends",
        ending(names.command(), run),
    )


def _ended(run: Path, lines: Lines, options: Options) -> Closing:
    """End the run whose lock this command holds: its command's process groups stopped, then its boxes, records
    first; its record written and said; how the command ends."""
    _stop_groups(run)
    place = run / runs.PLACE
    if not (place / records.SEED).is_file():
        return _unseeded(run, lines)
    if _ended_whole(run):
        lines.say("down", f"run {run.name} holds no box")
        return Closing(EXIT_PASS)
    seed = records.read(place, records.SEED, seed_records.Seed)
    ring = _ring_record(run)
    passes: Passes | None = None
    with logged(run, sys.stderr if options.echo else None), held(place, command=extend.HOLDERS):
        checked_key()
        vastai = found_cli(seed.vastai)
        if ring is not None and runs.live(run):
            served = [ring.boxes[role][0] for role in stage_roles(len(ring.boxes))]
            placed = placed_ring(place, served=served, models=PROBED)
            passes = ring_ended(
                placed,
                run,
                vastai,
                lost_copy_s=options.lost_copy_s,
                retry_s=options.retry_s,
                pause_s=options.pause_s,
                clock=options.clock,
                step=lines.say,
            )
        else:
            release = ["release", "--run-dir", str(place), "--all", "--vastai", vastai]
            placement.release_step(placement.parse_arguments(release), pause_s=options.pause_s)
        if ring is not None and not runs.live(run) and not _left(run):
            ended_run(place, run / runs.RING)
    left = _left(run)
    boxes = ends(run, seed, ring, passes)
    status = EXIT_BOX_LEFT if runs.live(run) or left else EXIT_PASS
    usd, unpriced = box_time_usd(run, seed)
    record = Down(
        run=run.name,
        utc=datetime.now(UTC).isoformat(),
        boxes=boxes,
        left=left,
        box_time_usd=usd,
        unpriced=unpriced,
        status=status,
    )
    records.write(run, runs.DOWN_FILE, record)
    return _said(run, seed, record, lines)


def _unseeded(run: Path, lines: Lines) -> Closing:
    """How a run with no seed ends: said as holding no box when its ownership log holds none; otherwise each box it
    holds said as kept and the run failed, since without the seed `down` reaches no provider."""
    still = runs.held(run)
    if not still:
        lines.say("down", f"run {run.name} holds no box")
        return Closing(EXIT_PASS)
    for instance, sighting in still.items():
        box = f"{records.box_key(instance)} ({sighting.label})"
        lines.say("kept", f"{box} stays, since run {run.name} has no placement seed to reach its provider by")
    boxes = f"{len(still)} box{'es' if len(still) != 1 else ''}"
    return Closing(
        EXIT_BOX_LEFT,
        f"failed: run {run.name} left {boxes} that may still bill, with no placement seed to reach a provider by; "
        "destroy each through its provider",
    )


def _said(run: Path, seed: seed_records.Seed, record: Down, lines: Lines) -> Closing:
    """The run's end in the user's lines: how many boxes are gone and whether any box's records came home, an archive
    or a minute pull, else none of a box whose copies were given up, else none to copy; where each box's records end
    that ended through its provider, each kept box with when its guard ends it and, while a login is lapsed, its
    renewal before `down` again (`logins.renewing`), what a provider was left with, and the box time; the exit."""
    gone = [box for box in record.boxes if box.end != "kept"]
    uncopied = {box.role for box in gone if box.end == "pulls" and box.note == NO_PULL}
    pulled = [
        f"the {box.role}'s box ended through its provider"
        + (" before its records could be copied" if box.role in uncopied else f", its records home {box.note}")
        for box in gone
        if box.end == "pulls"
    ]
    came_home = any(box.end == "records" or (box.end == "pulls" and box.role not in uncopied) for box in gone)
    home = "records home" if came_home else "no records came home" if uncopied else "no records to copy"
    lines.say("down", "; ".join([f"run {run.name}: {len(gone)} of {len(record.boxes)} boxes gone, {home}", *pulled]))
    guard = f"its guard ends it by {console.clock_time(_guard(run, seed))}"
    renewing = logins.renewing()
    again = f"; {renewing}run {ending(names.command(), run)} again" if renewing else ""
    for box in record.boxes:
        if box.end == "kept":
            lines.say("kept", f"{box.box} ({box.instance}) stays, since {box.note}; {guard}{again}")
    for why in record.left.values():
        lines.say("left", why)
    count = len(record.unpriced)
    unpriced = f" and {count} box{'es' if count != 1 else ''} with no listed price" if count else ""
    cost = f"about {record.box_time_usd:.2f} USD of box time at listed hourly prices, transfer{unpriced} not counted"
    lines.say("cost", cost)
    if record.status == EXIT_PASS:
        return Closing(EXIT_PASS)
    kept = sum(box.end == "kept" for box in record.boxes)
    boxes = f"{kept} box{'es' if kept != 1 else ''}"
    reason = f"run {run.name} left {boxes} that may still bill"
    return Closing(
        record.status, f"failed: {reason}; rerun once its records can be copied", ending(names.command(), run)
    )


def _guard(run: Path, seed: seed_records.Seed) -> datetime:
    """The latest a kept box's guard ends it: the rental's deadline and the guards' grace for a vast box, and the
    deletion instant, where GCP deletes a box (`cloud.limit_utc`), when it is later."""
    deadline = datetime.fromisoformat(extensions.deadline(run / runs.PLACE, seed).iso) + timedelta(
        seconds=GUARD_GRACE_S
    )
    return max(deadline, datetime.fromtimestamp(seed.limit_utc, UTC)) if seed.limit_utc is not None else deadline


def _listed(provider: Callable[[], Provider]) -> Mapping[BoxId, str | None] | str:
    """The boxes of the provider `provider` makes, by id with their labels, or why its listing failed."""
    try:  # boundary: one provider's listing, its CLI found first; a failed one is named, the others still listed
        return {box_id: box.label for box_id, box in provider().listing().items()}
    except (ProviderError, PreconditionError) as error:
        return str(error)


def unheld(
    owners: Collection[str], providers: Mapping[str, Callable[[], Provider]]
) -> tuple[dict[BoxId, str], dict[str, str]]:
    """Every box the providers `providers` make list under one of `owners`' labels that no run's ownership log holds,
    by id with its label, and why each provider whose listing failed is left out, by its name. Read-only."""
    held_ids = {instance for run in runs.folders() for instance in runs.held(run)}
    prefixes = tuple(f"{owner}-" for owner in owners)
    found: dict[BoxId, str] = {}
    left: dict[str, str] = {}
    for name, provider in providers.items():
        listed = _listed(provider)
        if isinstance(listed, str):
            left[name] = listed
            continue
        found |= {
            i: label for i, label in listed.items() if label and label.startswith(prefixes) and i not in held_ids
        }
    return found, left


def _say_unheld(folders: Iterable[Path], lines: Lines) -> None:
    """List every box under the labels of the owners of `folders`' runs that no run holds, on vast and on each of
    their clouds, and each provider that couldn't be listed; a run that never wrote its seed adds nothing."""
    seeds = [
        records.read(run / runs.PLACE, records.SEED, seed_records.Seed)
        for run in folders
        if (run / runs.PLACE / records.SEED).is_file()
    ]
    if not seeds:
        return
    providers: dict[str, Callable[[], Provider]] = {VAST: lambda: VastProvider(Vast(cli=found_cli(seeds[0].vastai)))}
    for seed in seeds:
        providers |= {name: (lambda made=made: made) for name, made in cloud.releasing_providers(seed, None).items()}
    found, left = unheld({seed.owner for seed in seeds}, providers)
    for box_id, label in found.items():
        lines.say("listed", f"{box_id} ({label}) is held by no run; destroy it through its provider if it's yours")
    for name, why in left.items():
        lines.say("listed", f"{name} couldn't be listed ({why}), so a box of yours there may be held by no run")


def command_line() -> argparse.ArgumentParser:
    """`down [RUN] [--json] [-v]`."""
    parser = argparse.ArgumentParser(
        prog=f"{names.command()} down", description="end a run: copy its records home, then shut its machines down"
    )
    parser.add_argument("run", nargs="?", metavar="RUN", help="the run to end; the one live run when left out")
    parser.add_argument("--json", action="store_true", help="print one JSON object a step on stdout")
    parser.add_argument("-v", "--verbose", action="store_true", help="also print what each machine and vast said")
    return parser


def chosen(name: str | None, lines: Lines) -> Path | Closing:
    """The run `name` names, or with no name the one live run; otherwise how the command ends: a name of no run
    refused, several live runs each listed and refused, or no live run said."""
    folders = runs.folders()
    if name is not None:
        found = [folder for folder in folders if folder.name == name]
        if not found:
            why = f"refused: no run is named {name} in {runs.root()}; give a run's name, or none for the live one"
            return Closing(EXIT_NOT_RENTED, why)
        return found[0]
    live = [folder for folder in folders if runs.live(folder)]
    if len(live) > 1:
        for folder in live:
            held = len(runs.held(folder))
            lines.say("run", f"{folder.name} holds {held} box{'es' if held != 1 else ''}")
        why = f"refused: {len(live)} runs are live; name the one to end"
        return Closing(EXIT_NOT_RENTED, why, ending(names.command(), live[0]))
    if not live:
        lines.say("down", "no run is live")
        return Closing(EXIT_PASS)
    return live[0]


def main(argv: Sequence[str], *, options: Options | None = None) -> int:
    """Run `down`'s command line `argv`; the exit status (the module's docstring). The command's lines take stdout and
    stderr first; then, for the whole command, stdout holds every line a deeper layer prints (`_Log`), and every stop
    is noted on the user's screen (`stops.releasing`)."""
    args = command_line().parse_args(argv)
    lines = Lines(json=args.json, out=sys.stdout, err=sys.stderr)
    paced = replace(options or Options(), echo=args.verbose and not args.json)
    shield = releasing(lambda _: lines.say("stop", NOTED))
    with shield, contextlib.redirect_stdout(_Log(sys.stderr if paced.echo else None)):
        return _ran(args, lines, paced)


def _ran(args: argparse.Namespace, lines: Lines, paced: Options) -> int:
    """`main`'s command once stdout holds a deeper layer's lines: the settings read, the run chosen and ended, and the
    boxes no run holds listed; the exit status."""
    try:  # boundary: the settings file; one the check refuses is the command's one line before any provider is called
        accounts.load_settings(settings_file())
    except accounts.SetupError as error:
        lines.stop(str(error), error.fix)
        return EXIT_NOT_RENTED
    run = chosen(args.run, lines)
    if isinstance(run, Path):
        _say_unheld([run], lines)
        with console.spinning(lines.screen, "down"):
            closing = _end(run, lines, paced)
    else:
        closing = run
        if args.run is None:
            _say_unheld(runs.folders(), lines)
    if closing.line is not None:
        lines.stop(closing.line, closing.fix)
    return closing.status


def _end(run: Path, lines: Lines, options: Options) -> Closing:
    """`end_run`, with a refusal before any box is reached or a provider failure no release settled as its closing
    line."""
    try:  # boundary: a refusal before any box is reached, or a provider failure no release settled, said in one line
        return end_run(run, lines, options)
    except (PreconditionError, StepRefusedError) as error:
        return Closing(EXIT_NOT_RENTED, f"refused: {error}")
    except ProviderError as error:
        return Closing(
            EXIT_BOX_LEFT, f"failed: {error}; a box of run {run.name} may still bill", ending(names.command(), run)
        )
