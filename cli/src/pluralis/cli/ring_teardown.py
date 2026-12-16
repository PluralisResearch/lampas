"""The cross-box ring's teardown (`tools/ring-run`, `pluralis.cli.ring_run`): each box's records preserved, the
tail first, then every box the placement holds released but those whose records aren't proven copied, and the read of
a box's owner from its provider (`owned`) that comes before any command reaches a box, in the teardown and in every
step before it. A box may sit on vast, AWS or GCP: its owner is read through the provider port by its id, with the
marks that provider's destroy reads back, and placement's release ends it through the same port.
"""

import tempfile
from collections.abc import Collection, Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final

from pluralis.cli.box import COPY_TIMEOUT_S, Box, GaveUp, OwnerUnread, unread
from pluralis.cli.detached import NOT_GONE, stop_every
from pluralis.cli.durable import flushed, made
from pluralis.cli.lines import say
from pluralis.cli.placement import cloud, records
from pluralis.cli.placement import command as placement
from pluralis.cli.placement.records import StepRefusedError
from pluralis.cli.placement.seed_records import Seed
from pluralis.cli.provider import VAST, BoxId, Provider, ProviderError, provider_of
from pluralis.cli.provision import EXIT_BOX_LEFT, found_cli
from pluralis.cli.rental import PreconditionError, copy_problems
from pluralis.cli.ring_cut import TAIL
from pluralis.cli.ring_serving import destroyed, recovery
from pluralis.cli.ring_setup import EXPORT, NO_RECORDS, OUT, PACK_SCRIPT
from pluralis.cli.stops import Threads
from pluralis.cli.vast import Vast, VastProvider

if TYPE_CHECKING:
    from pluralis.cli.ring_run import Placed, RingBox

RESULTS: Final = "results"
# why: the digits of a copy attempt's count in its folder's name, so a listing shows the attempts in order and the
# folders' pattern matches no other name; at one attempt a minute, 8 digits last 190 years
ATTEMPT_DIGITS: Final = 8


class Unanswered(str):
    """Why a box stays when a call of its preservation got no answer, which says nothing of the box: its pack ended
    with ssh's own failure or at its wait's end (`box.unread`), or its copy home failed short of its room, since a lost
    link fails scp with 255, or with 1 under scp's legacy protocol, as scp's own errors do. `down`'s passes ask such a
    box again (`down._pass`). msgspec encodes no subclass of str, so a record keeps `str()` of one."""

    __slots__ = ()


def ring_providers(seed: Seed, vast: Vast) -> dict[str, Provider]:
    """Every provider the placement's boxes may sit on, as its release reaches them: vast through `vast`, and AWS
    and GCP through the CLIs the seed rented with, for the places it rented in, a cloud whose account the environment
    refuses unreached (`cloud.releasing_providers`), each call bounded by `vast`'s deadline when it has one."""
    return {VAST: VastProvider(vast)} | cloud.releasing_providers(seed, vast.deadline)


def owned(providers: Mapping[str, Provider], ring_box: "RingBox") -> str | None:
    """None when the provider that holds the box's instance, read now by its id (`Provider.owner_refusal`), shows
    every mark of it this run's under the placement's whole label for it, so the box is still this rental's to reach;
    otherwise why no command reaches it, a provider call that failed among the reasons (`OwnerUnread`), since a box
    whose owner cannot be read is left alone as another owner's is, until a later read shows it this run's."""
    instance = ring_box.candidate.instance_id
    if instance is None:
        return f"the {ring_box.role} has no instance"
    provider = providers.get(provider_of(instance))
    if provider is None:
        return f"the {ring_box.role} is {instance}, on {provider_of(instance)}, where the placement rented nothing"
    try:  # boundary: the provider's API; a record it does not give leaves the box unreached
        return provider.owner_refusal(instance, ring_box.candidate.label)
    except ProviderError as error:
        return OwnerUnread(f"{instance}: its owner could not be read: {error}")


def owned_box(providers: Mapping[str, Provider], ring_box: "RingBox") -> Box:
    """The ring box's handle whose every act reads its owner from its provider just before it (`owned`,
    `Box.refusal`)."""
    return replace(ring_box.box, owner=partial(owned, providers, ring_box))


def unadmitted(refused: Mapping[str, str], ring_box: "RingBox") -> str | None:
    """Why this machine's address may not be admitted to the rules of the cloud the ring box sits on, from `refused`,
    the clouds an admission failed on (`cloud.admit_here`), so the box's firewall may refuse this machine's ssh, which
    then fails as a dead box's does; None for a box on a cloud admitted, on vast, which has no such rules, or with no
    instance."""
    instance = ring_box.candidate.instance_id
    return None if instance is None else refused.get(provider_of(instance))


def held_none(run_dir: Path, role: str) -> Path:
    """The empty file beside the folder the records of the box of `role` come home to that says the box held none
    once its run's processes were stopped (`preserve`)."""
    return run_dir / RESULTS / f"{role}.none"


def _attempts(results: Path, role: str) -> list[tuple[int, Path]]:
    """The folders of the copies of the records of the box of `role` tried under `results`, each with the count its
    name holds, one more than the highest before it (`preserve`), the newest first."""
    prefix = f".{role}.copy-"
    folders = results.glob(f"{prefix}{'[0-9]' * ATTEMPT_DIGITS}-*")
    counted = [(int(folder.name.removeprefix(prefix)[:ATTEMPT_DIGITS]), folder) for folder in folders]
    return sorted(counted, reverse=True)


def records_home(run_dir: Path, role: str) -> Path | None:
    """The folder the proven copy of the records of the box of `role` came home to, or None when none did. `preserve`
    proves a copy in its attempt's folder, sets aside there any copy at the role's folder, and only then renames its
    own in, so a command that died after the set-aside, or after the proof with no copy in place, left a proven copy
    in its attempt's folder and none at the role's: when none stands there, the newest attempt's copy that still
    proves whole (`copy_problems`) is renamed in first, on the disk itself, the newest by the count its folder's name
    holds. One that died between the proof and the set-aside left the earlier copy in place, and that copy is the one
    named, as proven as when it came home."""
    folder = run_dir / RESULTS / role
    if folder.is_dir():
        return folder
    copies = (attempt / role for _, attempt in _attempts(run_dir / RESULTS, role) if (attempt / role).is_dir())
    proven = next((copy for copy in copies if not copy_problems(copy)), None)
    if proven is None:
        return None
    proven.rename(folder)
    flushed(proven.parent, folder.parent)
    return folder


def settled(run_dir: Path, role: str) -> bool:
    """Whether the run folder shows the copies of the box of `role` settled, its records proven copied home
    (`records_home`) or the box proven to hold none (`held_none`), as the disk itself holds the results folder: its
    entries are flushed before this answers, either way, since a command that died between writing or removing either
    and flushing the folder left an entry a power loss can take or bring back."""
    results = run_dir / RESULTS
    if not results.is_dir():
        return False
    home = records_home(run_dir, role)
    flushed(results)
    return home is not None or held_none(run_dir, role).is_file()


def preserve(ring_box: "RingBox", run_dir: Path) -> str | None:
    """End every detached script of the run on the box, the driver on the tail and the stages on the boxes before it
    (`detached.stop_every`), then, in the same call and only once the box shows none of them left, pack its
    records there; copy the archive here into a folder of this attempt's own, numbered after the attempts before it,
    under a results folder whose entry and every new one above it are on the disk itself (`durable.made`), prove it
    whole, and only then rename it to the role's folder, any copy there before set aside in the attempt's folder, so a
    copy cut short never stands where a retry proves its own. None when that copy is proven or the box holds no
    records, which `held_none` then records on the disk itself, so a later command reads its copies as settled;
    otherwise why the box must stay, a process that may still write among the reasons. A pack that doesn't show the
    box empty drops that record first, on the disk itself, since records may have been written there since it was
    made, as a part the run's session sends writes them. A pack or a copy whose call got no answer is `Unanswered`."""
    results = run_dir / RESULTS
    log = run_dir / f"pack-{ring_box.role}.log"
    packed = ring_box.box.ssh(f"{stop_every(OUT)} && python3 -", timeout_s=COPY_TIMEOUT_S, script=PACK_SCRIPT, log=log)
    none = held_none(run_dir, ring_box.role)
    if packed == NO_RECORDS:
        made(results)
        none.touch()
        flushed(none, results)
        return None
    if none.is_file():
        none.unlink()
        flushed(results)
    if packed in NOT_GONE:
        return f"a process of its run was not shown gone (exit {packed}), so its records may still change"
    if packed != 0:
        why = f"packing its records failed (exit {packed})"
        return Unanswered(why) if unread(packed) else why
    folder = results / ring_box.role
    count = max((count for count, _ in _attempts(made(results), ring_box.role)), default=0) + 1
    attempt = Path(tempfile.mkdtemp(prefix=f".{ring_box.role}.copy-{count:0{ATTEMPT_DIGITS}d}-", dir=results))
    fetched = ring_box.box.fetch(EXPORT, attempt / ring_box.role)
    if fetched != 0:
        why = f"copying its records back failed (scp exit {fetched})"
        return why if fetched == GaveUp.FULL else Unanswered(why)
    if problems := copy_problems(attempt / ring_box.role):
        return "; ".join(problems)
    if folder.exists():
        folder.rename(attempt / "replaced")
    (attempt / ring_box.role).rename(folder)
    flushed(attempt, results)
    return None


def _still_held(box_id: BoxId | None, held: Mapping[str, str]) -> bool:
    """Whether the release's record still holds the box `box_id` names, by the text of its id; a candidate that was
    never created is held, since no destroy could have proved it gone."""
    return box_id is None or records.box_key(box_id) in held


def teardown(
    placed: "Placed",
    run_dir: Path,
    vastai: str,
    pause_s: float,
    *,
    ends: str | None = None,
    given_up: Collection[str] = (),
) -> tuple[dict[str, str], int]:
    """Preserve the records of each box the provider shows still this rental's (`owned`), read just before the first
    command to it, the tail first and then every other box at once, then release every box the placement holds but
    those whose records exist and are not proven copied, a box whose preservation never ended or raised among them, and
    those no command reached, another owner's or one whose owner could not be read; why each kept box stays, by role,
    but a box an earlier release proved gone, which the placement no longer holds, and the release's exit status. A
    preservation that raises keeps its own box, the error its reason, and no other, as one that fails does: every other
    box is preserved all the same, behind its own stop barrier, and released once its copy is proven. With no vast CLI
    at `vastai` no box is reached or released and every box of the ring is kept, the status EXIT_BOX_LEFT. Each kept
    box is said in one line with its instance and the commands that end it: `ends` alone when given, a command that
    copies its records first and gives up a box that stops answering, as `down` does (`down._pass`), so the placement's
    release, which destroys a box without its records, isn't offered; otherwise the run's teardown again, which copies
    its records first, or that release with every other kept box kept by name, so it destroys this box and no other
    kept box's records, since no other command ends a box the teardown keeps again before its guard does. Owner reads
    and the release's calls are each bounded on their own and run past the rental's deadline too. A role in `given_up`
    is a lost box whose window has ended, its copies given up or settled before: nothing reaches it over ssh and it
    goes to the release, whose destroy reads its label back through its provider first, so a box whose copies were
    given up has its minute pulls stand as its records. Unverified: a release that refuses, which it does before any
    destroy, keeps every box of the ring the same way. A kept box's reason is `Unanswered` when a call of its
    preservation got no answer."""
    try:  # boundary: the vast CLI here and placement's release, which refuse before any box is reached or destroyed
        kept, released = _preserved_and_released(placed, run_dir, Vast(cli=found_cli(vastai)), pause_s, given_up)
    except (PreconditionError, StepRefusedError) as error:
        kept, released = dict.fromkeys(placed.boxes, f"nothing was released ({error})"), EXIT_BOX_LEFT
    copies = f"end it with {ends or recovery(placed.place_dir, run_dir)}, which copies its records first"
    for role, why in kept.items():
        candidate = placed.boxes[role].candidate
        others = [placed.boxes[other].candidate.name for other in kept if other != role]
        release = f"{destroyed(placed.place_dir, keep=others)}, which destroys it without them"
        offer = copies if ends else f"{copies}, or {release}"
        say(f"kept: the {role} box ({candidate.name}, instance {candidate.instance_id}), since {why}; {offer}")
    return kept, released


def _preserved_and_released(
    placed: "Placed", run_dir: Path, vast: Vast, pause_s: float, given_up: Collection[str]
) -> tuple[dict[str, str], int]:
    """The teardown once the vast CLI is found: the tail's records preserved, then every other box's at once, every
    outcome of a group read before the next group starts, an exception a preservation raised taken as why its box
    stays, then the release of every box but those kept, through the CLI found, the boxes of `given_up` released
    unreached. Why each kept box the placement still holds stays, by role, and the release's exit status."""
    kept: dict[str, str] = {}
    ended: set[str] = set()
    providers = ring_providers(placed.seed, vast)
    # why: the copies home reach the boxes over ssh from this machine, wherever it is now, with no gate before them, so
    # its address is admitted here, and again wherever it moves while they run
    here = cloud.admit_here(providers)
    placed = placed.readmitted(here.readmit)

    def preserved(role: str) -> str | None:
        """Why the box of `role` stays, or None once its records are proven copied, it holds none or they were given
        up; a failed copy of a box this machine may not be admitted to reach names that too (`unadmitted`), so its
        line says what to fix before the teardown runs again."""
        if role in given_up:
            return None
        ring_box = placed.boxes[role]
        if (why := owned(providers, ring_box)) is not None:
            return why
        why, refusal = preserve(ring_box, run_dir), unadmitted(here.refused, ring_box)
        if why is None or refusal is None:
            return why
        return Unanswered(f"{why}, while {refusal}") if isinstance(why, Unanswered) else f"{why}, while {refusal}"

    try:  # why: whatever stops the copies, the boxes they proved are released and the others kept
        for group in ([TAIL], [role for role in placed.boxes if role != TAIL]):
            with Threads(len(group), finishing=True) as pool:
                futures = {role: pool.submit(preserved, role) for role in group}
            for role, future in futures.items():
                error = future.exception()
                why = future.result() if error is None else f"its teardown raised {type(error).__name__}: {error}"
                # why: a kept box's reason is text from here on, for its line and the records that keep it, since
                # an `OwnerUnread` matters only to a read before an act and msgspec encodes no subclass of str; an
                # `Unanswered` stays one for `down._pass`, which asks its box again
                kept |= {} if why is None else {role: why if isinstance(why, Unanswered) else str(why)}
                ended.add(role)
    finally:
        kept |= {role: "its records were never proven copied" for role in placed.boxes if role not in ended | {*kept}}
        names = [word for role in kept for word in ("--keep", placed.boxes[role].candidate.name)]
        release = ["release", "--run-dir", str(placed.place_dir), "--all", "--vastai", vast.cli, *names]
        released = placement.release_step(placement.parse_arguments(release), pause_s=pause_s)
    held = records.read(placed.place_dir, records.RELEASE, records.Released).held
    kept = {role: why for role, why in kept.items() if _still_held(placed.boxes[role].candidate.instance_id, held)}
    return kept, released
