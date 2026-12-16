"""`reproduce PREREG.json`: a preregistration (`prereg`) measured into a record (`record`) on a ring placed and set up
as `up` places and sets one up (`run_steps`), then torn down.

Before anything rents, the run is refused, exit 2, for a model no ring of the preregistration's shape serves
(`shape_for`), a part `--part` names that the preregistration lacks, a command whose own commit, which its boxes run,
is neither the preregistration's commit nor a later one (`code_source.descends`), a check a published record's run
skips, a vast balance under its expected spend (`refusal`), and any earlier run of the same preregistration that is
still live, its command running or its ownership log holding a box, as after an exit 3, which its dry run checks
too (`reproduce_plan.earlier`). Then, in order, each
step's own lines in the run's log (LOG) and one line here:

    plan            a run whose seed takes no options planned and priced as `up` plans its own (`reproduce_plan`),
                    with the warning of what it may cost, refused before anything rents when vast seats no ring or
                    its balance doesn't cover it
    seed .. trace   placement's steps, the seed labelled with the preregistration's name, uncapped unless an
                    operator's seed options give it a cap, and every guard armed for `--hours`, the backstop only a
                    dead session reaches, renting the plan's set from its read, else `--candidates` as `up` does, with
                    the preregistration's stages, K, transport and seed options, whose `--count` wins as one after `--`
                    does, and the preregistration itself, which a GCP box rents under
    setup           the session's setup at this command's own commit and the preregistration's K
    weights         each GPU box's fetch record pulled home, the bytes it downloaded and the seconds it took recorded
                    and priced (`serve_loop`); a record that doesn't come home ends the run before any part, since the
                    spend can't price its weights
    part            each part the run measures, in the preregistration's order: sent behind a fresh gate, served by
                    the tail's `bench run` at its own sampling, drafting rule and options, each output then checked
                    there against the model's tokenizer (`record.outputs_checked`), polled to its end and its records
                    brought home (`ring_session.ran`), then its entry written to the record (`record.measured`) and
                    each output's token ids and text to the run's outputs (`record.kept_outputs`); a check part meets
                    the preregistration's check rule before the next part starts
    every minute    each box's records pulled home, as `up` pulls them: the tail's of the running part into its
                    folder, each other box's stage records into its role's folder in PULLS (`serve_loop`); and
                    while a part runs (`part_watch`): each extension `place extend` confirmed meanwhile said, the
                    spend so far against the run's cap, if it has one, less CAP_MARGIN_H of the ring's hourly price,
                    which stops the part, a warning once the deadline or that cap is an hour away, with the command
                    that extends a preregistration's run, and the footer
    down            the teardown, which copies every box's records home and destroys every box
    result          the record's path, the outputs' path and each measured part's label; stdout holds the record's
                    path alone

A part the record already holds as measured, from an earlier run of the same preregistration, is skipped with a line
and never gated or sent again. A part an earlier run left short resumes from that run's folder of it on the fresh ring,
serving only the requests it holds no record of, once the rule the resume itself applies (`part_resume.cut_of`) finds
records there to hold and requests left to serve, and otherwise runs whole, each said in a line before anything rents
(`resumes_of`); its entry counts the records of the attempts it resumed and of no other. A part that ends short, a
check that fails and ^C or SIGTERM each end the run there, the teardown after them, the record naming the part's state,
a stop from a part's end only once its entry is written, which a line says as it lands; the hangup leaves it running,
as in `up`. Exit 0 once every asked part is measured and every box reads back gone; 1 for a failed check, a part ended
short or a stopped run, with nothing left running; 2 refused before anything rented; 3 a box may be left, named with
the command that ends it. A part's label, validation or working check, goes in the record and the result line and
leaves the exit alone, since a preregistration's run measures and doesn't judge.

A published record's rerun (`published`) is a user's run of its preregistration on any commit of this command, with
neither the preregistration's file nor its seed options in the seed. It builds on earlier reruns of that record alone.
However it ends, its result sets each dataset's rate beside the one the published record expects
(`run_said.compared`), which no table shows while a part runs, since a later fact, a resume's ring among them, can
withdraw an expected rate until the part ends; once its asked parts are measured it is judged against it (`judge`),
exit 1 unless reproduced, 3 still winning.
"""

import contextlib
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, TextIO

import msgspec

from pluralis.cli import code_source, judge, judge_record, logins, part_bytes, progress, ring_session, runs, stops
from pluralis.cli.accounts import Setup
from pluralis.cli.awake import hangup_ignored, kept_awake
from pluralis.cli.console import Lines
from pluralis.cli.loss_recovery import Found, ended_short
from pluralis.cli.metrics import Label
from pluralis.cli.names import command
from pluralis.cli.part_resume import cut_of, resumed, sent_session
from pluralis.cli.part_watch import Watch
from pluralis.cli.prereg import PartAsked, Read
from pluralis.cli.provider import provider_of
from pluralis.cli.provision import EXIT_NOT_RENTED, EXIT_PASS
from pluralis.cli.record import (
    CHECK_FAILED,
    ENDED_SHORT,
    MEASURED,
    NOT_RUN,
    OUTPUTS_FILE,
    RECORD_FILE,
    STOPPED,
    UNREAD,
    Attempt,
    Extended,
    PartRecord,
    Record,
    Stage,
    kept_outputs,
    measured,
    outputs_checked,
    planned_requests,
    said,
    sampling_of,
    short_of,
    switch_said,
    write_record,
)
from pluralis.cli.remote import keep_warm_flag
from pluralis.cli.reproduce_plan import Earlier, earlier, seeded
from pluralis.cli.ring_args import parse_session_arguments
from pluralis.cli.ring_part import ENDED, PART_COPY_BYTES, draft_length_of, part_of, read_session
from pluralis.cli.ring_run import Placed
from pluralis.cli.run_said import (
    bench_line,
    compared,
    dataset_totals,
    entry_rows,
    part_heading,
    part_said,
    part_title,
    title_of,
)
from pluralis.cli.run_steps import Reach, SetUp, placement_of, plan_of, run_folder, set_up_and_run, told_plan
from pluralis.cli.runs import PLACE, PULLS, RING
from pluralis.cli.serve_loop import fetch_seconds, minute_pulls, weights_fetched
from pluralis.cli.stops import interrupts, shielded
from pluralis.cli.up_inputs import Shape, shape_of
from pluralis.cli.waiting import Waiting

# why: the run's log in its folder, where each step's own lines go
LOG: Final = "reproduce.log"
# units: hours. The backstop every guard is armed for unless `--hours` says otherwise: a far deadline only a dead
# session reaches, as vast's and AWS's 48 h guards
BACKSTOP_HOURS: Final = 48.0
# why: each attempt's outcome by the state the parts it ran ended in, the first that applies
OUTCOMES: Final = ((CHECK_FAILED, "check failed"), (ENDED_SHORT, "part ended short"), (STOPPED, "stopped"))


@dataclass(frozen=True, slots=True, kw_only=True)
class Asked:
    """What the operator asked `reproduce` for: the preregistration read and checked, its ring's shape (`shape_for`),
    the backstop's hours, the weights store, the commit its
    boxes run, the parts `--part` names (none for all), the candidates the search rents, the seed's own count when
    None, the seed options after `--`, and what a published record's rerun (`published`) is judged against."""

    read: Read
    shape: Shape
    hours: float
    store: str
    commit: str
    parts: tuple[str, ...] = ()
    candidates: int | None = None
    seed_options: tuple[str, ...] = ()
    against: judge.Against | None = None

    def pending_parts(self, record: Record | None) -> tuple[list[PartAsked], list[PartAsked]]:
        """Requested parts left to measure and those already measured by `record`, both in preregistration order."""
        pending: list[PartAsked] = []
        skipped: list[PartAsked] = []
        for part in asked_parts(self):
            entry = record.parts.get(part.name) if record is not None else None
            if entry is not None and entry.status == MEASURED:
                skipped.append(part)
            else:
                pending.append(part)
        return pending, skipped


def refusal(asked: Asked, setup: Setup) -> str | None:
    """Why the run `asked` is refused before anything rents, beyond what `prereg.read_prereg` refuses, None when it may
    run: a part `--part` names that it lacks, a commit of its boxes that is neither the preregistration's nor a later
    one (`code_source.descends`), except on a published record's rerun, and a vast balance under its expected spend."""
    prereg, path = asked.read.prereg, asked.read.path
    names = {part.name for part in prereg.parts}
    if unknown := sorted(set(asked.parts) - names):
        return f"refused: {path} has no part {', '.join(unknown)}; name one of {', '.join(sorted(names))}"
    if asked.against is None and not code_source.descends(asked.commit, prereg.commit):
        why = f"{path} runs on {prereg.commit[:12]} or a later commit, and this command runs {asked.commit[:12]}"
        return f"refused: {why}; {code_source.installing(prereg.commit)}, then rerun"
    if setup.vast.credit_usd < prereg.expected_usd:
        return (
            f"refused: the vast balance is {setup.vast.credit_usd:.2f} USD, under the {prereg.expected_usd:.2f} USD "
            f"{path} expects to spend; add credit on vast, or approve a smaller run"
        )
    return None


@dataclass(slots=True, kw_only=True)
class Book:
    """The record as this run keeps it: its run folder, the preregistration, the earlier attempts it builds on, this
    attempt, each part's entry by its name, the parts this attempt ran, in order, the minute watch over them once the
    ring is set up, whose extensions and spend the attempt carries, and a rerun's published record and verdict."""

    run_dir: Path
    read: Read
    earlier: tuple[Attempt, ...]
    attempt: Attempt
    parts: dict[str, PartRecord]
    ran: list[str] = field(default_factory=list[str])
    watch: Watch | None = None
    published: judge_record.Published | None = None
    judged: judge_record.Judged | None = None

    def entry(self, name: str, part: PartRecord) -> None:
        """The part `name`'s entry set and the record written whole."""
        self.parts[name] = part
        if name not in self.ran:
            self.ran.append(name)
        self.write()

    def write(self) -> Record:
        """The record it writes whole and on the disk itself, this attempt with the watch's extensions and spend."""
        if (watch := self.watch) is not None:
            extended = tuple(
                Extended(utc=line.utc, deadline_utc=line.deadline_utc, max_usd=line.max_usd)
                for line in watch.extensions
            )
            self.attempt = msgspec.structs.replace(self.attempt, extensions=extended, spent_usd=watch.spent_usd)
        record = Record(
            version=1,
            preregistration=msgspec.Raw(self.read.data),
            preregistration_sha256=self.read.sha256,
            attempts=(*self.earlier, self.attempt),
            parts=self.parts,
            complete=all(part.status == MEASURED for part in self.parts.values()),
            published=self.published,
            judged=self.judged,
        )
        write_record(self.run_dir, record)
        return record

    def close(self, *, done: bool) -> None:
        """The attempt ended now, its outcome read from the parts it ran (OUTCOMES), `complete` when `done` and
        none ended otherwise, and the record written."""
        statuses = {self.parts[name].status for name in self.ran}
        outcome = next((said for status, said in OUTCOMES if status in statuses), "complete" if done else "failed")
        self.attempt = msgspec.structs.replace(self.attempt, ended_utc=utc_now(), outcome=outcome)
        self.write()

    def resumable(self, name: str) -> tuple[str, Path] | None:
        """The run of the last earlier attempt that served the part `name`, with its folder of the part there, in that
        run's folder beside this one (`record.records_of`), when the record holds the part ended short or stopped; None
        otherwise."""
        entry = self.parts[name]
        if entry.status not in {ENDED_SHORT, STOPPED} or not entry.served:
            return None
        last = entry.served[-1].run_id
        if all(attempt.run_id != last for attempt in self.earlier):
            return None
        return last, self.run_dir.parent / last / RING / "parts" / name


def utc_now() -> str:
    """Now in UTC, ISO 8601 to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def shape_for(read: Read, store: str) -> Shape:
    """The ring's shape the preregistration `read` asks: its stages and K, its stages' disks sized as `up` sizes them
    for the weights store `store` (`up_inputs.shape_of`); `PreconditionError` for a model no ring of that shape can be
    set up for."""
    prereg = read.prereg
    return shape_of(prereg.model, prereg.stages, store, drafts=prereg.draft_length)


def run(asked: Asked, setup: Setup, *, root: Path | None = None, reach: Reach | None = None) -> int:
    """`reproduce`: the hangup ignored before anything starts, the run's folder made under `root`, where `down` finds
    it unless a test gives another (`runs.root`), its lock held for the run's life (`runs.locked`, which
    `reproduce_plan.live` reads) and this process named its holder before anything rents (`runs.write_holder`), so
    `down` asks this process to end the run, and the laptop kept awake, then `run_in` through `reach`, placement's own
    steps unless given; the exit status."""
    hangup_ignored()
    with (
        run_folder(root or runs.root()) as run_dir,
        runs.locked(run_dir, wait_s=0.0) as taken,
        (run_dir / LOG).open("a", encoding="utf-8", buffering=1) as log,
    ):
        if not taken:
            reason = f"another process holds the lock of run {run_dir.name}, which this one made just now"
            raise RuntimeError(reason)
        runs.write_holder(run_dir)
        lines = Lines(run_dir / "lines.log", err=sys.stderr, out=sys.stdout, waits=Waiting())
        try:  # why: the footer and the log close however the run ends
            with kept_awake() as awake, progress.listening(lines.progressed):
                lines.step("run", f"{title_of(asked.read.prereg.model)}'s benchmark; {awake}")
                return run_in(lines, log, run_dir, asked, setup, reach=reach or Reach())
        finally:
            lines.close()


def run_in(lines: Lines, log: TextIO, run_dir: Path, asked: Asked, setup: Setup, *, reach: Reach) -> int:
    """The run in its folder (the module's steps): every earlier run of the preregistration among the run folders
    beside this one, refused while any is live (`reproduce_plan.earlier`), the newest the one it builds on unless
    judged (`record.built_on`), then the parts it left to measure, each that resumes known (`resumes_of`), its seed
    planned (`reproduce_plan.seeded`), placed, set up, measured and torn down, the record written once the seed is
    known, after every part and at the end; the exit status."""
    read, shape = asked.read, asked.shape
    prior = earlier(run_dir.parent, asked)
    if isinstance(prior, str):
        lines.stop(prior)
        return EXIT_NOT_RENTED
    lines.step("bench", bench_line(read, setup))
    book = book_of(run_dir, asked, setup, prior.record)
    tell_skipped(lines, book, prior)
    pending = prior.pending
    if not pending:
        book.close(done=True)
        return closing(lines, run_dir, asked, book, EXIT_PASS)
    resumes = resumes_of(lines, book, pending)
    # why: the outer block holds the run's stops, as `up`'s does, so the release or the teardown runs whole, and
    # stdout on the run's log, so a line any deeper layer prints lands there and stdout keeps the record's path alone
    with interrupts(), shielded(), contextlib.redirect_stdout(log):
        if isinstance(seed := seeded(lines, run_dir, asked, setup, reach.sources), int):
            return seed
        book.attempt = msgspec.structs.replace(book.attempt, seed=runs.kept_words(seed.words, run_dir))
        book.write()
        parts = [(part_title(read, part), float(book.parts[part.name].planned)) for part in pending]
        told_plan(lines, run_dir, seed.words, plan_of(parts), seed.usd_per_hour)
        ring, ended = placement_of(lines, log, run_dir / PLACE, seed.words, reach.place, candidates=asked.candidates)
        if ring is None:
            book.close(done=False)
            return closing(lines, run_dir, asked, book, ended)
        book.attempt = placed_attempt(book.attempt, ring)
        book.write()
        given = SetUp(commit=asked.commit, store=asked.store, drafts=shape.drafts, doing="measurement", log=LOG)
        measure = Measure(lines=lines, asked=asked, book=book, pending=pending, resumes=resumes, reach=reach)
        status = set_up_and_run(lines, run_dir, ring, given, reach, measure.run)
        if book.watch is not None:
            book.watch.finished()
        book.close(done=status == EXIT_PASS and all(book.parts[part.name].status == MEASURED for part in pending))
    return closing(lines, run_dir, asked, book, status)


def book_of(run_dir: Path, asked: Asked, setup: Setup, earlier: Record | None) -> Book:
    """The record this run keeps: the earlier record's attempts and part entries, each part it lacks not run yet, and
    this attempt, started now at the commit its boxes run, its seed's words set once the run has planned."""
    prereg = asked.read.prereg
    attempt = Attempt(
        run_id=run_dir.name,
        started_utc=utc_now(),
        owner=setup.owner,
        commit=asked.commit,
        store=asked.store,
        seed=(),
    )
    held = dict(earlier.parts) if earlier is not None else {}
    parts = {
        part.name: held.get(part.name)
        or PartRecord(
            status=NOT_RUN, asked=sampling_of(part), planned=planned_requests(asked.read.workloads[part.workload])
        )
        for part in prereg.parts
    }
    return Book(
        run_dir=run_dir,
        read=asked.read,
        earlier=earlier.attempts if earlier is not None else (),
        attempt=attempt,
        parts=parts,
        published=None if asked.against is None else asked.against.published,
    )


def tell_skipped(lines: Lines, book: Book, prior: Earlier) -> None:
    """Name each skipped part and log the run and folder that measured it."""
    for part in prior.skipped:
        served = book.parts[part.name].served
        by = served[-1].run_id if served else "an earlier run"
        lines.note("part", f"{part.name}: measured by run {by} in {prior.folder}; skipped")
        lines.step("measure", f"{part_title(book.read, part)}: measured by an earlier run; skipped")


def asked_parts(asked: Asked) -> list[PartAsked]:
    """The parts the run is asked for, in the preregistration's order: those `--part` names, or every part."""
    return [part for part in asked.read.prereg.parts if not asked.parts or part.name in asked.parts]


def resumes_of(lines: Lines, book: Book, pending: Sequence[PartAsked]) -> dict[str, Path]:
    """The folder each pending part resumes from, by its name: the earlier run's folder of a part the record holds
    ended short or stopped there (`Book.resumable`), once that run's boxes ran this one's commit and the rule the
    resume after the rent applies (`part_resume.cut_of`) finds records there to hold and requests left to serve, each
    part that resumes or runs whole said before anything rents, the earlier run's id and why in the run's log."""
    resumes: dict[str, Path] = {}
    for part in pending:
        if (found := book.resumable(part.name)) is None:
            continue
        run_id, source = found
        try:  # boundary: an earlier run's records of the part, which a rented box wrote, read as a resume reads them
            earlier = sent_session(part.name, source)
            held = cut_of(source, part.name, book.read.workloads[part.workload], earlier, paired=None, panel=False)
        except UNREAD as error:
            why = reason_of(error)
            lines.note("part", f"{part.name}: run {run_id}'s records of it don't resume ({why}); it runs whole")
            lines.step("measure", f"{part_title(book.read, part)}: its earlier records don't resume; it runs whole")
            continue
        if earlier.commit != book.attempt.commit:  # why: the resume after the rent refuses another commit's records
            lines.note("part", f"{part.name}: run {run_id} ran it on another commit; it runs whole")
            lines.step("measure", f"{part_title(book.read, part)}: it ran before on another version; it runs whole")
            continue
        resumes[part.name] = source
        held_of = f"{len(held.held_lines)} of its {book.parts[part.name].planned}"
        lines.note("part", f"{part.name}: resumes from run {run_id}, which holds records of {held_of} requests")
        lines.step("measure", f"{part_title(book.read, part)}: resumes from an earlier run holding {held_of} prompts")
    return resumes


def reason_of(error: Exception) -> str:
    """An error's reason alone, as a clause inside a line that names its own action: its text without the outcome a
    refusal opens with (`said`) and the action it closes with, the message rule's `<outcome>: <reason>; <action>`."""
    clause = said(error)
    return clause.rpartition("; ")[0] or clause


def placed_attempt(attempt: Attempt, ring: Placed) -> Attempt:
    """The attempt with the ring it placed: each stage's role, box, provider, instance and location, and the rental's
    deadline."""
    stages = tuple(
        Stage(
            role=role,
            name=ring_box.candidate.name,
            provider="" if ring_box.candidate.instance_id is None else provider_of(ring_box.candidate.instance_id),
            instance=None if ring_box.candidate.instance_id is None else str(ring_box.candidate.instance_id),
            location=ring_box.candidate.location,
        )
        for role, ring_box in ring.boxes.items()
    )
    return msgspec.structs.replace(attempt, ring=stages, deadline_utc=ring.deadline.iso)


@dataclass(slots=True, kw_only=True)
class Measure:
    """The parts measured on the set-up ring (`run`): the run's lines, what was asked, the record, the parts to
    measure in order, the folder each that resumes resumes from (`resumes_of`), and what the run reaches."""

    lines: Lines
    asked: Asked
    book: Book
    pending: Sequence[PartAsked]
    resumes: Mapping[str, Path]
    reach: Reach

    def run(self, ring: Placed, ring_dir: Path, lap_ms: float) -> str | None:
        """Each part in its order (`part`) under the minute watch, the weights each box fetched, in bytes and seconds,
        and the ring's lap recorded first, and each box before the tail pulled home every minute meanwhile, as `up`
        pulls it (`serve_loop.minute_pulls`); why the run ended early, None once every part is measured."""
        weights = weights_fetched(ring, ring_dir, PART_COPY_BYTES)
        if isinstance(weights, str):
            return f"failed: {weights}, so the run can't price its weights; see {LOG} in the run's folder"
        fetched_s = fetch_seconds(ring, ring_dir)
        self.book.attempt = msgspec.structs.replace(
            self.book.attempt, lap_ms=lap_ms, fetched_bytes=weights, fetched_s=fetched_s
        )
        with contextlib.ExitStack() as stack:
            pulls = minute_pulls(
                stack, ring, ring_dir.parent / PULLS, PART_COPY_BYTES, self.reach.pulling, serving=False
            )
            self.book.watch = Watch(
                lines=self.lines,
                ring=ring,
                ring_dir=ring_dir,
                lap_ms=lap_ms,
                weight_bytes=weights,
                extendable=self.asked.against is None,
                look_s=self.reach.look_s,
                box_tallies={ring.boxes[role].candidate.name: pull.tally for role, pull in pulls.items()},
            )
            self.book.write()
            why = next(filter(None, (self.part(asked, ring, ring_dir) for asked in self.pending)), None)
        for pull in pulls.values():
            pull.thread.result()  # why: a fault in a box's pulls, raised once the parts have ended
        return why

    def network_of(self, name: str, ring: Placed, ring_dir: Path, room_bytes: int) -> Found:
        """What the part `name`, which ended short, says of its ring's network (`ended_short`), its records read within
        `room_bytes`, once it ran to its end; nothing for a part that never did, as one whose gate or owner read failed
        before anything was sent, since no end pull brought it records to read."""
        state = read_session(ring_dir).parts.get(name)
        if state is None or state.state != ENDED:
            return Found()
        boxes = {role: ring_box.candidate for role, ring_box in ring.boxes.items()}
        return ended_short(ring_dir / "parts" / name, boxes, room_bytes, self.lines.note)

    def part(self, asked: PartAsked, ring: Placed, ring_dir: Path) -> str | None:
        """One part on the ring: its part line, then `ring_session.ran` under the minute watch, resumed from the
        earlier run's folder of it when `resumes_of` found it resumes, its entry written once it ends, a stop from its
        end held until then (`stops.held`) and said as it lands, carrying the earlier entry's attempts only when it
        resumed them, ^C or SIGTERM and the watch's stop at the cap among the ends; why the run ends here (a part ended
        short or stopped, or a failed check), None once it is measured."""
        book, read = self.book, self.asked.read
        source = self.resumes.get(asked.name)
        planned = book.parts[asked.name].planned
        warm = "" if asked.keep_warm is None else f", decode keep-warm {switch_said(asked.keep_warm)}"
        self.lines.note("part", f"{asked.name}: {planned} requests of {asked.workload}{sampling_said(asked)}{warm}")
        session = read_session(ring_dir)
        args = parse_session_arguments(part_words(read, asked, ring.place_dir, ring_dir))
        part = part_of(args, session, ring_dir)
        if source is not None:
            part = resumed(part, source, args.workload, session=session, run_dir=ring_dir, panel=False)
        run_id, kept = book.attempt.run_id, book.parts[asked.name] if source is not None else None
        watch = book.watch
        totals, title = dataset_totals(read.workloads[asked.workload]), part_title(read, asked)
        for word, text in part_heading(title, planned, totals):
            self.lines.step(word, text)
        bounds = part_bytes.bounds_of(read.workloads[asked.workload], ring_dir, asked)
        if watch is not None:
            held = part.resumed.held_lines if part.resumed is not None else ()
            watch.watching(ring_dir / "parts" / asked.name, bounds, totals, draft_length_of(args, session), held)
        started_s = time.monotonic()
        with contextlib.ExitStack() as until_written:
            try:  # why: a stop while the part runs records it stopped before the teardown
                with self.lines.running("part", name=title, total=planned, unit="prompts") as measuring:
                    status = ring_session.ran(
                        ring.place_dir,
                        ring_dir,
                        part,
                        vastai=None,
                        connects=self.reach.connects,
                        copy_bytes=bounds.file_bytes,
                        pulling=self.reach.pulling,
                        watch=watch,
                    )
                    measuring.failed = status != EXIT_PASS
                # why: reading the part's records takes seconds, so a stop from its end is held, and said, until this
                # block ends with its entry written, and the record keeps what this attempt served; one that lands
                # before the hold is taken by this `try`
                ending = f"stopping: the run ends once the part {asked.name}'s record is written"
                until_written.enter_context(stops.held(told=lambda: self.lines.stop(ending)))
            except KeyboardInterrupt:
                book.entry(asked.name, short_of(ring_dir, asked, planned, STOPPED, run_id, kept))
                raise
            if watch is not None and watch.stopped is not None:
                book.entry(asked.name, short_of(ring_dir, asked, planned, STOPPED, run_id, kept, why=(watch.stopped,)))
                return (
                    f"{watch.stopped}; rerun {command()} reproduce {read.path} to resume {asked.name} on a fresh ring"
                )
            if status != EXIT_PASS:
                found = self.network_of(asked.name, ring, ring_dir, bounds.total_bytes)
                book.entry(asked.name, short_of(ring_dir, asked, planned, ENDED_SHORT, run_id, kept, why=found.detail))
                cause = "".join(f": {reason}" for reason in found.said)
                return (
                    f"failed: the part {asked.name} ended short (exit status {status}){cause}{logins.lapsed()}; "
                    f"{logins.renewing()}rerun {command()} reproduce {read.path} to resume it on a fresh ring"
                )
            rule = read.prereg.check if asked.check else None
            try:  # boundary: the part's records, which a rented box wrote and which may not read as a report
                entry = measured(ring_dir, asked, rule, planned, run_id, kept)
                kept_outputs(book.run_dir, ring_dir, asked.name)
            except UNREAD as error:
                why = f"its records don't read as a report ({said(error)})"
                book.entry(asked.name, short_of(ring_dir, asked, planned, ENDED_SHORT, run_id, kept, why=(why,)))
                return (
                    f"failed: the part {asked.name}'s records don't read as a report ({said(error)}); "
                    f"rerun {command()} reproduce {read.path} to measure it on a fresh ring"
                )
            book.entry(asked.name, entry)
            self.lines.finished(entry_rows(entry, totals, {}), ended=True)
            if watch is not None:
                watch.part = None
            self.lines.step("measure", part_said(title, entry, time.monotonic() - started_s))
            if entry.status == CHECK_FAILED:
                return f"failed: the part {asked.name} failed its check ({'; '.join(entry.check)}); no later part runs"
            return None


def part_words(read: Read, asked: PartAsked, place_dir: Path, ring_dir: Path) -> list[str]:
    """The `ring-run part` command line of the part `asked`: its workload, and each option it names, its decode
    keep-warm among them."""
    words = ["part", "--place-dir", str(place_dir), "--run-dir", str(ring_dir), "--name", asked.name]
    words += ["--workload", str(read.workloads[asked.workload])]
    words += ["--output-checks"] if outputs_checked(read.prereg.model) else []
    options = {
        "--max-new-tokens": asked.max_new_tokens,
        "--draft-length": asked.draft_length,
        "--drafting-rule": asked.drafting_rule,
        "--temperature": asked.temperature,
        "--top-p": asked.top_p,
    }
    words += [word for option, value in options.items() if value is not None for word in (option, str(value))]
    flags = {"--endpoint": asked.endpoint, "--frame-digests": asked.frame_digests}
    return words + [flag for flag, given in flags.items() if given] + keep_warm_flag(asked.keep_warm)


def sampling_said(asked: PartAsked) -> str:
    """How a part line names the part's sampling: its temperature and top-p where it sets them, and its drafting
    rule."""
    said = [
        f"{word} {value:g}"
        for word, value in (("temperature", asked.temperature), ("top-p", asked.top_p))
        if value is not None
    ]
    rule = f", {asked.drafting_rule} drafts" if asked.drafting_rule is not None else ""
    return (f" at {', '.join(said)}" if said else " at the workload's sampling") + rule


def closing(lines: Lines, run_dir: Path, asked: Asked, book: Book, status: int) -> int:
    """The `result` line naming the record, its measured parts, whether a working check's label holds any, and the
    outputs once a part kept any; a rerun's final report (`compared`), then its judgement once its asked parts are
    measured (`judge`); the record's path alone on stdout; the exit status."""
    measured_parts = [part for part in book.parts.values() if part.status == MEASURED]
    said = f"{len(measured_parts)} of {len(book.parts)} parts measured"
    if any(part.report is not None and part.report.label is Label.WORKING_CHECK for part in measured_parts):
        said += ", a working check, not a reported result"
    outputs = run_dir / OUTPUTS_FILE
    kept = f", outputs in {outputs}" if outputs.is_file() else ""
    lines.step("result", f"{book.read.prereg.name}: {said}; record in {run_dir / RECORD_FILE}{kept}")
    compared(lines, asked.against, asked.read, asked_parts(asked), book.parts)
    names = [part.name for part in asked_parts(asked)]
    if asked.against is not None and all(book.parts[name].status == MEASURED for name in names):
        book.judged, status = judge.rerun_judged(lines, asked.against, book.write(), asked.read.prereg, names, status)
        book.write()
    lines.answer(str(run_dir / RECORD_FILE))
    return status
