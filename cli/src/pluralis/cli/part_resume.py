"""A part resumed from the records an earlier part of its name already holds (`tools/ring-run part --resume DIR`), so
a part whose ring was lost mid-part, a GCP spot tail preempted with its disk among them, serves only the requests it
hadn't recorded. A lost ring isn't re-formed, so the resume runs in a fresh placement's session, from DIR, the earlier
part's folder here, RUN/parts/NAME as `ring-run part` wrote it beside RUN's session record and plan.

The held records are the earlier part's request records (`bench_results.REQUESTS_FILE` in its MAIN folder): the end
pull's archive once it lands, since it supersedes the minute pulls (`part_pull`), or else the minute pulls' SO_FAR,
and, when its session recorded the earlier part as resumed, the lines it held (RESUMED). A RESUMED folder left by a
resume whose send its session never recorded holds none of that part's records. A line counts once its newline is
there: the last line a pull caught being written, with none, is dropped, and its request is served again. The tail
packed the end archive, so it is read in one pass that stops at the request file, within ARCHIVE_MEMBERS members and
its part's byte bounds. A warm-up line (its class starting WARMUP_PREFIX) is never held: the fresh ring serves it again
first, so its first use of each prompt length lands on a warm-up as the TTFT set orders it (`bench_sets.ttft_cuts`),
and its earlier record is left out. The cut is made here, so the tail's `bench run` is unchanged: it serves the
workload's lines that hold no record, byte for byte, and the held lines stay here verbatim in the new part's RESUMED,
written once its gate passes (`ring_part.sent_part`), and reach the tail only for its output checks
(`ring_part.output_checks`). The new part's folder then holds each request the two parts served once, each line in the
folder of the ring that served it. Whether a part resumes at all is `cut_of`'s one rule, which `reproduce` reads before
it rents a ring.

A resumed part keeps the earlier part's name, its script (its K, its arm and its options), the workload it was asked
to serve, byte for byte, its session's model and commit and, for a paired part, its plan's bytes, so it keeps its
place in the plan's sequence, which `ring_part.order_problems` judges as for any part. Every refusal comes before the
gate, in one line, a request id from the tail's records written as Python's `ascii` gives it when a terminal would act
on one of its characters.

The precedent is lm-evaluation-harness's request cache (`CachingLM`), which skips a request whose result it already
holds, keyed by a hash of the request's arguments. Here a request is keyed by its id and occurrence, the key every
reader of a run's records uses (`workload.read_workload`), and what makes two parts' records one part's (the script,
the workload's bytes, the plan's bytes, the model and the commit) is pinned whole instead; a held record's prompt
digest isn't compared with its workload line's prompt.
"""

import gzip
import hashlib
import io
import tarfile
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Final, override

import msgspec

from pluralis.cli import part_bytes
from pluralis.cli.bench_results import REQUESTS_FILE, RequestRecord
from pluralis.cli.part_bytes import SESSION_BOUNDS, Bounds, bounds_for, file_data
from pluralis.cli.part_pull import SO_FAR
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_cut import TAIL
from pluralis.cli.ring_part import (
    MAIN,
    PART_SCRIPT,
    RECORDS,
    RESUMED,
    SESSION_FILE,
    Paired,
    Part,
    PartState,
    Resumed,
    Session,
    read_session,
)
from pluralis.cli.ring_setup import ARCHIVE
from pluralis.cli.ring_teardown import records_home
from pluralis.cli.workload import WARMUP_PREFIX
from pluralis.contracts.canonical import nesting_depth
from pluralis.contracts.chat import MAX_CHAT_DEPTH

PLAN: Final = part_bytes.PLAN
# why: the members a resume reads of an end archive in looking for its request file, which PART_PACK, packing a part's
# files sorted by path, puts first of them
ARCHIVE_MEMBERS: Final = 1024
ARCHIVE_ERRORS: Final = (OSError, EOFError, tarfile.TarError, zlib.error)


class Recorded(msgspec.Struct, frozen=True):
    """The request a held line records, as `bench_results.RequestRecord` writes both fields."""

    id: str
    occurrence: int


class Asked(msgspec.Struct, frozen=True):
    """What a workload line asks for, as `workload.WorkloadRequest` reads it: its request, its occurrence 0 when it
    names none, its class, a warm-up's starting WARMUP_PREFIX, and whether it is in the identity panel."""

    id: str
    occurrence: int = 0
    gates_label: str = ""
    panel: bool = False


class Planned(msgspec.Struct, frozen=True):
    """The model a session's plan names (`plan.RingPlan.model_id`), all of the plan a resume compares."""

    model_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Shape:
    """In a refusal, what a line of one kind of file must be, what the operator can do about a line that isn't, and
    about the file when it can't be read."""

    what: str
    fix: str
    unread: str


# why: a held record is never edited by hand, since a resume takes what it holds as served; the workload is the
# operator's own file
SHAPES: Final = {
    Recorded: Shape(
        what="a request's record, JSON naming an id and an occurrence",
        fix="run the part without --resume",
        unread="run the part without --resume",
    ),
    Asked: Shape(what="a request, JSON naming an id", fix="fix that line", unread="give the workload the part serves"),
}
type Key = tuple[str, int]


def key(request: Recorded | Asked | RequestRecord) -> Key:
    """The request a line names, its id and its occurrence."""
    return request.id, request.occurrence


def spelled(requests: Iterable[Key]) -> str:
    """Each request as ID#OCCURRENCE, as `workload.read_workload` names one, in order and joined by commas; an id that
    holds a character `str.isprintable` refuses, a newline or an escape among them, as Python's `ascii` writes it,
    since a held record's id is the tail's text."""
    shown = (f"{name if name.isprintable() else ascii(name)}#{occurrence}" for name, occurrence in sorted(requests))
    return ", ".join(shown)


def whole_lines(data: bytes) -> list[bytes]:
    """The lines of `data` that end in a newline, each with it; the bytes after the last newline, a line a pull caught
    being written, are dropped."""
    return [line + b"\n" for line in data.split(b"\n")[:-1]]


def within_depth(line: bytes) -> bytes:
    """`line`, once it nests no deeper than MAX_CHAT_DEPTH, the endpoint's bound on a conversation, which a workload
    line holds at the same levels and a request's record (3 deep) stays far within; `msgspec.DecodeError` naming its
    depth otherwise, before msgspec reads it, since msgspec recurses once a level in skipping a field `Recorded` or
    `Asked` leaves out, with no limit of its own, so a line nested deep enough ends in RecursionError."""
    if (depth := nesting_depth(line)) > MAX_CHAT_DEPTH:
        fault = f"nested {depth} levels deep, past the bound of {MAX_CHAT_DEPTH}"
        raise msgspec.DecodeError(fault)
    return line


def requests_in[T: (Recorded, Asked)](
    where: str, read: Callable[[], list[bytes]], kind: type[T]
) -> list[tuple[bytes, T]]:
    """Each line `read` gives beside what it names, as `kind` decodes it. `PreconditionError` naming `where` for lines
    that can't be read, and naming the line for one that isn't JSON naming its request, one nested past its bound
    (`within_depth`) or holding bytes that aren't UTF-8 among them."""
    found: list[tuple[bytes, T]] = []
    # boundary: an earlier part's records, which its tail wrote, and the operator's workload, read and decoded; msgspec
    # reports a line that isn't JSON naming its request as a DecodeError, and bytes inside a string that aren't UTF-8
    # as a UnicodeDecodeError
    try:
        for line in read():
            decoded = msgspec.json.decode(within_depth(line), type=kind)
            found.append((line, decoded))
    except (msgspec.DecodeError, UnicodeDecodeError) as error:
        shape = SHAPES[kind]
        reason = f"line {len(found) + 1} of {where} isn't {shape.what} ({error}); {shape.fix}"
        raise PreconditionError(reason) from error
    except ARCHIVE_ERRORS as error:
        reason = f"{where} can't be read ({error}); {SHAPES[kind].unread}"
        raise PreconditionError(reason) from error
    return found


class Capped(io.BufferedIOBase):
    """The bytes of the binary `stream`, read through: `PreconditionError` for `refusal` once it gives more than `cap`
    of them in all, at most one byte past them read, so however a tail's archive asks to be read, no more of it is
    unpacked."""

    def __init__(self, stream: io.BufferedIOBase, cap: int, refusal: str) -> None:
        super().__init__()
        self._stream, self._left, self._refusal = stream, cap, refusal

    @override
    def readable(self) -> bool:
        return True

    @override
    def read(self, size: int | None = -1) -> bytes:
        """At most `size` of the stream's next bytes, or the rest of them for a `size` that is None or negative."""
        data = self._stream.read(self._left + 1 if size is None or size < 0 else min(size, self._left + 1))
        if len(data) > self._left:
            raise PreconditionError(self._refusal)
        self._left -= len(data)
        return data


def archived(archive: Path, member: str, bounds: Bounds = SESSION_BOUNDS) -> list[bytes]:
    """The whole lines of the file `member` of the gzip tar `archive`, none when the archive holds no such file, read
    in one pass that stops at that file. `PreconditionError`, with nothing unpacked past the bound, for an archive
    that unpacks to more than `bounds.total_bytes`, or that holds more than ARCHIVE_MEMBERS members with `member` not
    among them. Unverified: `PreconditionError` for a member that isn't a regular file of at most `bounds.file_bytes`,
    the part's end-pull file bound. A standalone session uses SESSION_BOUNDS."""
    return _archive_lines(archive, member, bounds) or []


def _archive_lines(
    archive: Path, member: str, bounds: Bounds, *, max_members: int = ARCHIVE_MEMBERS
) -> list[bytes] | None:
    """The whole lines of the regular file `member`, within its file bound, read in one pass through the gzip tar
    `archive` within its total byte and member bounds. None when the archive has no such file."""
    unpacked = (
        f"{archive} unpacks to more than {bounds.total_bytes} B, the most a resume reads; "
        "run the part without --resume"
    )
    with (
        gzip.open(archive, "rb") as raw,
        tarfile.open(fileobj=Capped(raw, bounds.total_bytes, unpacked), mode="r|") as packed,
    ):
        for index, found in enumerate(packed):
            if index == max_members:
                reason = (
                    f"{archive} holds more than {max_members} members, the most a resume reads, and {member} "
                    "isn't among them; run the part without --resume"
                )
                raise PreconditionError(reason)
            if found.name != member:
                continue
            if not found.isfile() or found.size > bounds.file_bytes:
                reason = (
                    f"{archive}'s {member} isn't a file of at most {bounds.file_bytes} B; "
                    "run the part without --resume"
                )
                raise PreconditionError(reason)
            handle = packed.extractfile(found)
            return whole_lines(handle.read()) if handle is not None else []
    return None


def _part_copies(
    source: Path, bounds: Bounds, read_archive: Callable[[Path, str, Bounds], list[bytes] | None]
) -> Iterator[tuple[str, Callable[[], list[bytes] | None]]]:
    """The end pull first once verified, then the latest minute pull. A missing end archive in RECORDS is damage."""
    member = f"{source.name}/{MAIN}/{REQUESTS_FILE}"
    archive = source / RECORDS / ARCHIVE
    if archive.parent.is_dir():
        yield f"{archive}'s {member}", partial(read_archive, archive, member, bounds)
    pulled = source / SO_FAR / MAIN / REQUESTS_FILE
    if pulled.is_file():
        yield str(pulled), lambda: whole_lines(file_data(pulled, bounds.file_bytes))


def _tail_requests(source: Path, parts: Mapping[str, Bounds]) -> list[bytes] | None:
    """The part's request file in the verified teardown archive, whose other parts can precede it."""
    home = records_home(source.parent.parent, TAIL)
    if home is None:
        return None
    limit = parts[source.name].file_bytes
    # why: older archives interleave parts. New ones put request files first by size, each preceding file at most
    # this one's size, even if its own part couldn't copy it. One tar record a file covers its path and padding.
    room = max(sum(b.total_bytes for b in parts.values()), len(parts) * (limit + tarfile.RECORDSIZE))
    limits = Bounds(file_bytes=limit, total_bytes=room)
    member = f"out/{source.name}/{MAIN}/{REQUESTS_FILE}"
    return _archive_lines(home / ARCHIVE, member, limits, max_members=ARCHIVE_MEMBERS * len(parts))


def final_lines(source: Path, parts: Mapping[str, Bounds], note: Callable[[str, str], None]) -> list[bytes] | None:
    """Whole request lines for the final dataset rows, newest copy first. None for a part the session never sent."""

    def copies() -> Iterator[tuple[str, Callable[[], list[bytes] | None]]]:
        if source.name in read_session(source.parent.parent).parts:
            yield "the tail's teardown archive", partial(_tail_requests, source, parts)
            yield from _part_copies(source, parts[source.name], _archive_lines)

    choices, where = copies(), str(source)
    remaining: list[bytes] | None = None
    while True:
        try:  # boundary: the session and the part's verified copies, any unreadable copy left for an earlier one
            choice = next(choices, None)
            if choice is None:
                return remaining
            where, read = choice
            remaining = []
            if (lines := read()) is not None:
                return lines
        except (PreconditionError, msgspec.DecodeError, *ARCHIVE_ERRORS) as error:
            note("part", f"{where} couldn't be read ({error})")


type HeldLines = list[tuple[bytes, Recorded]]


def held_records(source: Path, name: str, state: PartState) -> tuple[HeldLines, HeldLines]:
    """The request records the part `name`'s folder `source` holds, `state` its session's record of it: the lines it
    held itself once that record names the part it resumed (`PartState.resumed_from`), and its end archive's once that
    landed, or else its minute pulls', each line beside the request it records and each file's lines whole, a request
    named twice among them, for `cut` to refuse; a count joins the two (`bench_results.joined_requests`). A RESUMED
    folder the record names no resume for, left by a resume that stopped before its session recorded the send, holds
    none of the part's records and is never read. `PreconditionError` for held lines or an end archive that can't be
    read, a request file or an end archive past the part's bounds (`bounds_for`, `archived`), and a line that isn't a
    request's record."""
    earlier = source / RESUMED / REQUESTS_FILE
    bounds = bounds_for(source.parent.parent, name)
    held = (
        requests_in(str(earlier), lambda: whole_lines(file_data(earlier, bounds.file_bytes)), Recorded)
        if state.resumed_from is not None
        else []
    )
    if copy := next(_part_copies(source, bounds, archived), None):
        where, read = copy
        return held, requests_in(where, lambda: read() or [], Recorded)
    return held, []


def sent_session(name: str, source: Path) -> Session:
    """The record of the session beside the earlier part's folder `source`, once that folder is the part `name`'s
    own, sits in its run's parts folder (RUN/parts/NAME), holds the script it sent, and the record names the part.
    `PreconditionError` for each, in that order."""
    if source.name != name:
        reason = f"{source} is the folder of the part {source.name}, not {name}; resume a part under its own name"
        raise PreconditionError(reason)
    run_dir = source.parent.parent
    unsent = (
        f"{source} is no folder of a part a session sent, which tools/ring-run part writes as RUN/parts/NAME beside "
        f"RUN/{SESSION_FILE}; give that folder"
    )
    # why: the run is the folder two levels above `source`, which holds the part's session only at RUN/parts/NAME; a
    # copy elsewhere, RUN/backup/NAME say, would take the record of the part that session sent
    sent = (source / PART_SCRIPT).is_file() and (run_dir / SESSION_FILE).is_file()
    if source != run_dir / "parts" / name or not sent:
        raise PreconditionError(unsent)
    # why: the session's record is this machine's own, read as `ring_part.read_session` reads it
    session = msgspec.json.decode((run_dir / SESSION_FILE).read_bytes(), type=Session)
    if name not in session.parts:
        raise PreconditionError(unsent)
    return session


def earlier_session(part: Part, source: Path) -> Session:
    """The record of the session that sent the earlier part in `source` (`sent_session`), once the script it sent is
    `part`'s, so the resumed part serves at its K, arm and options; `PreconditionError` otherwise."""
    session, script = sent_session(part.name, source), source / PART_SCRIPT
    if script.read_text(encoding="utf-8") != part.script:
        reason = (
            f"{part.name}'s script isn't the one in {script} (another K, arm or option); ask the part as the earlier "
            "one was asked"
        )
        raise PreconditionError(reason)
    return session


def model_of(run: Path) -> str:
    """The model the session in `run` serves, as the plan its setup wrote names it. `PreconditionError` for a folder
    holding no plan, whose model can't be told."""
    plan = run / PLAN
    if not plan.is_file():
        reason = (
            f"{run} holds no {PLAN}, which a session's setup writes, so the model it served can't be told; give a "
            "session whose setup finished"
        )
        raise PreconditionError(reason)
    # why: the plan is this machine's own copy of what its session's setup sent, read for its model alone
    return msgspec.json.decode(plan.read_bytes(), type=Planned).model_id


def alike(part: Part, source: Path, earlier: Session, run_dir: Path, session: Session) -> None:
    """Refuse a resume into a session of another model than the earlier part's, as each session's plan names it
    (`model_of`), or of another commit, and a paired part under another plan's bytes than the earlier part ran under,
    since the part's records would then join two models', two builds' or two plans' under one part."""
    models = [model_of(source.parent.parent), model_of(run_dir)]
    if models[0] != models[1]:
        reason = (
            f"{source} ran on {models[0]}, and the session in {run_dir} serves {models[1]}; resume it in a session of "
            f"{models[0]}"
        )
        raise PreconditionError(reason)
    if earlier.commit != session.commit:
        reason = (
            f"{source} ran at commit {earlier.commit[:12]}, and the session in {run_dir} runs {session.commit[:12]}; "
            f"set a session up with --commit {earlier.commit}"
        )
        raise PreconditionError(reason)
    ran_under = earlier.parts[part.name].plan_sha256
    if (paired := part.paired) is not None and ran_under != paired.sha256:
        reason = (
            f"the paired plan {paired.path} (SHA-256 {paired.sha256[:12]}) isn't the plan {source} ran under "
            f"({(ran_under or 'none')[:12]}); give the plan it ran under"
        )
        raise PreconditionError(reason)


def serves(request: Asked, paired: Paired | None, *, panel: bool) -> bool:
    """Whether the part's `bench run` serves the workload line `request`, as `bench.selected` picks them: a paired
    part one block's first occurrences, and a part given `--panel` the panel's first occurrences."""
    in_block = paired is None or (request.occurrence == 0 and request.id in paired.plan.blocks[paired.block - 1])
    return in_block and (not panel or (request.panel and request.occurrence == 0))


def cut(
    source: Path,
    workload: Path,
    held: list[tuple[bytes, Recorded]],
    asked: list[tuple[bytes, Asked]],
    serving: Callable[[Asked], bool],
    served: str | None,
) -> Resumed:
    """What the resumed part holds of the earlier part's folder `source`, once the lines `asked` of `workload` are the
    bytes whose SHA-256 its record names (`served`): every warm-up line sent again and its earlier record left out, and
    every other line sent once no record of `held` names it. `PreconditionError` for another workload, so a request
    whose prompt, seed, sampling or token limit changed under its id never takes the earlier record, no held record of
    a measured request, a request held twice, a held request `workload` doesn't ask, and no measured request `serving`
    the part serves left unheld."""
    whole = b"".join(line for line, _ in asked)
    asked_sha256 = hashlib.sha256(whole).hexdigest()
    if asked_sha256 != served:
        reason = (
            f"the workload {workload} (SHA-256 {asked_sha256[:12]}) isn't the one {source} was asked to serve "
            f"({(served or 'none')[:12]}); give the workload it served, or run {source.name} without --resume"
        )
        raise PreconditionError(reason)
    warm = {key(request) for _, request in asked if request.gates_label.startswith(WARMUP_PREFIX)}
    kept = [(line, request) for line, request in held if key(request) not in warm]
    if not kept:
        reason = f"{source} holds no whole record of a measured request; run {source.name} without --resume"
        raise PreconditionError(reason)
    counted = Counter(key(request) for _, request in kept)
    if twice := [request for request, count in counted.items() if count > 1]:
        reason = f"{source} holds {spelled(twice)} more than once; run {source.name} without --resume"
        raise PreconditionError(reason)
    if unasked := set(counted) - {key(request) for _, request in asked}:
        reason = f"{source} holds {spelled(unasked)}, which {workload} doesn't ask; give the workload it served"
        raise PreconditionError(reason)
    left = [(line, request) for line, request in asked if key(request) not in counted]
    if not any(serving(request) and key(request) not in warm for _, request in left):
        reason = (
            f"{source} holds a record of every measured request {source.name} serves of {workload}; nothing is left "
            "to serve"
        )
        raise PreconditionError(reason)
    return Resumed(
        source=source,
        workload=b"".join(line for line, _ in left),
        held_lines=tuple(line for line, _ in kept),
        asked=whole,
    )


def cut_of(  # why: the earlier part's folder, name, workload and session, then the paired plan and the panel
    source: Path, name: str, workload: Path, earlier: Session, *, paired: Paired | None, panel: bool
) -> Resumed:
    """What the part `name` holds when resumed from the earlier part's folder `source`, `earlier` the session that
    sent it (`sent_session`): the records held there (`held_records`) and the lines of `workload` that hold no record
    (`cut`), a paired part serving its block and a part given `--panel` its panel (`serves`). The one rule of whether
    a part resumes, read before anything is rented as well as by `resumed`. `PreconditionError` for a line that isn't
    a request's record or a request, an end archive that can't be read or passes its bounds, and each refusal of
    `cut`."""
    state = earlier.parts[name]
    held, current = held_records(source, name, state)
    asked = requests_in(str(workload), lambda: workload.read_bytes().splitlines(keepends=True), Asked)
    served = state.workload_sha256
    return cut(
        source, workload, [*held, *current], asked, lambda request: serves(request, paired, panel=panel), served
    )


def resumed(part: Part, source: Path, workload: Path, *, session: Session, run_dir: Path, panel: bool) -> Part:
    """`part`, of the session `session` in `run_dir`, resumed from the earlier part's folder `source`
    (`earlier_session`, `alike`), its workload cut to the lines of `workload` that hold no record there (`cut_of`), a
    part given `--panel` judged by its panel. `PreconditionError`, before anything reaches a box, for an earlier part
    of another name, script, workload, plan, model or commit, a line that isn't a request's record or a request, a
    held record `cut` refuses, and an end archive that can't be read or passes its bounds."""
    earlier = earlier_session(part, source)
    alike(part, source, earlier, run_dir, session)
    return replace(part, resumed=cut_of(source, part.name, workload, earlier, paired=part.paired, panel=panel))
