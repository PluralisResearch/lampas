"""The tail's step runs after its layers. It verifies a round's drafts, writes the taps and tokens of what the verdict
kept into the drafter's state, and drafts the next block. The module also holds the per-session state the step reads.

Precedent: DeepInfer's verify-then-draft order at the tail (`deepinfer/model_executor/models/mtp/dflash.py:198-344`,
Apache-2.0); the tap of every committed position is written before the next block is drafted. A prompt writes only its
positions that a draft reads, as the prefill branch of DeepSeek's `DSparkAttention.forward` (`inference/model.py`, MIT)
writes only a prompt's newest window of key-values, `main_kv[:, -win:]`. Per row of a plan, on the logits and taps the
stage model computed for it:

- a prefill chunk writes its positions' taps and tokens into the drafter's state, and of an m-token prompt only the
  positions the coordinator's plan marks (`PlanRow.tap_count`), those at or past m less the drafter's `window`, since
  no draft reads the older ones (they are advanced, counted as committed and never written); the chunk that ends the
  prompt also takes the first token, the bonus of a round anchored at m - 1 with no drafts, and drafts the first block
  from it, so the first token costs no extra trip around the ring;
- a decode row [x_n, d_1, ..., d_K'] at positions n onwards is verified, the taps and tokens of the anchor and its
  `a` kept drafts (positions n to n + a) go into the drafter's state, and the next block is drafted from the newest
  committed token, at n + a + 1.

The engine asks the tail which rows of each prompt chunk its step reads (`reads`) before the stage runs the chunk, so
the stage model projects only those rows through the output head: the last row of the chunk that ends a prompt, and a
teacher-forced session's rows from m - 1 on. The answer comes from the session's policy alone, which the session holds
from its reservation to its release, so it is the same when the step slices the logits by it.

A session that ends in its round, at a stop token or its token limit by `sampling.stop.cut` (the coordinator's cut),
gets no taps written and no block drafted, so its last round records no draft time; with K = 0 the drafter is never
called. A session the coordinator ended (`end`) is verified no more. Its rows come back without a verdict, which the
coordinator drops. No block can pass the context. The coordinator admits a request only when its prompt, its token
limit and K fit in the model's positions, and the drafter refuses a block past them (`DraftShapeError`). The tail's
stamp departs when its layers' output reaches the verifier, so the stamp covers the layers alone and the record's
verify and draft durations follow it. The sampler runs on the logits' device (`verifier`), so on a GPU the stamp
departs once the host has queued the layers' kernels, and the verify duration also holds whatever of them the GPU
had still to run; the verify's one read waits for them.

A teacher-forced session (`SessionPolicy.forced`, a test ring's alone) commits its continuation c_0 to c_{L-1} at
positions m onwards whatever its rows rank first, so neither the sampler nor the drafter runs for it and it holds no
drafter window. Every row it computes at a position p from m - 1 to m + L - 2 goes to the teacher-forced rows record
(`stage.teacher_rows`) with its teacher token c_{p+1-m}, the device's argmax and the teacher token's fp64
log-probability (`verifier.teacher_scores`), which the round counts as verify time. The chunk that ends its prompt
commits the continuation's token at the prompt's length, a decode row [x_n, d_1, ..., d_K'] the continuation's tokens
at n + 1 to n + K' + 1, all its drafts kept, and the next block is the continuation's next min(K, limit - committed -
1) tokens, so each round commits K + 1 and the last commits what remains. A row whose tokens past m are not the
continuation's is refused (`ForcedTokensError`), since its rows would be conditioned on another sequence. Left out: the
confidence head, and several rows sharing one verify pass.
"""

from dataclasses import dataclass

from torch import Tensor

from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.executor import ForcedContinuation, RoundResult, RowResult, SessionPolicy
from pluralis.engine.frames.codec import Work, stamp_us
from pluralis.engine.ports import ClockPort, DrafterPort, Reads, StageOutput
from pluralis.engine.sampling.graphs import SamplerGraphs
from pluralis.engine.sampling.speculative import Verdict
from pluralis.engine.sampling.stop import cut
from pluralis.engine.stage.teacher_rows import TeacherRows
from pluralis.engine.stage.verifier import Verifier, teacher_scores

_NS_PER_US = 1_000


class ReservationMissingError(KeyError):
    """A row for a session the tail was never given a policy for. This is an invariant of the coordinator, which
    reserves every session before its first plan."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"session {session_id!r} reached the tail without a reservation")


class ReservedTwiceError(ValueError):
    """A second reservation of a session the tail holds breaks an invariant of the coordinator."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"session {session_id!r} is already reserved on the tail")


class TailOutputError(ValueError):
    """Rows without logits or taps, from a tail whose stage model does not end the model. This is an invariant of the
    plugin."""

    def __init__(self) -> None:
        super().__init__("the tail's stage model gave no logits or no taps for the plan's rows")


class ReadRowsError(ValueError):
    """Logits for other rows than the ones the tail reads (`Tail.reads`), so a row's slice would hold another
    position's logits. This is an invariant of the stage, which asks the tail before it runs a frame."""

    def __init__(self, read: int, given: int) -> None:
        super().__init__(f"the tail reads {read} rows of logits from the frame, and the stage model gave {given}")


class ForcedOffTestRingError(RuntimeError):
    """A teacher-forced session on a tail built without the rows record, which only a test ring's tail holds. This is
    an invariant of the endpoint, which refuses a forced continuation off a test ring."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"session {session_id!r} is teacher-forced on a tail that is not a test ring's")


class ForcedTokensError(ValueError):
    """A teacher-forced session's row whose tokens past the prompt are not its continuation's. This is an invariant of
    the coordinator, which sends back the tail's own drafts."""

    def __init__(self, session_id: str, start_position: int) -> None:
        super().__init__(f"session {session_id!r}'s row at {start_position} is not its forced continuation")


@dataclass(slots=True, kw_only=True)
class _Session:
    """One session at the tail: its policy, its drafter window (None when K is 0), its verifier with the pending
    block's laws, the tokens it has committed and whether the coordinator ended it."""

    policy: SessionPolicy
    drafter_state: object | None
    verifier: Verifier
    committed: int = 0
    ended: bool = False


@dataclass(slots=True)
class _Durations:
    """The round's verify and draft time on the monotonic clock, in nanoseconds."""

    verify_ns: int = 0
    draft_ns: int = 0


class Tail:
    """The tail's sessions and its step, owned by the worker thread alone. Its sessions' verifiers share its captured
    sampler calls on a GPU. A test ring's tail holds the teacher-forced rows record `rows`, and no other tail does."""

    def __init__(self, drafter: DrafterPort, clock: ClockPort, rows: TeacherRows | None = None) -> None:
        self._drafter = drafter
        self._clock = clock
        self._rows = rows
        self._graphs = SamplerGraphs()
        self._sessions: dict[str, _Session] = {}

    def reserve(self, session: SessionRef, policy: SessionPolicy) -> None:
        """Hold a session's policy, a fresh drafter window and a verifier, until its release."""
        if session.session_id in self._sessions:
            raise ReservedTwiceError(session.session_id)
        state = self._drafter.new_state() if policy.drafts else None
        verifier = Verifier(self._graphs)
        self._sessions[session.session_id] = _Session(policy=policy, drafter_state=state, verifier=verifier)

    def end(self, session: SessionRef) -> None:
        """Verify and draft nothing more for a session the coordinator ended; a session already released is gone."""
        held = self._sessions.get(session.session_id)
        if held is not None:
            held.ended = True

    def release(self, session: SessionRef) -> None:
        """Drop a released session's drafter state and pending laws; a session the tail does not hold is a no-op."""
        held = self._sessions.pop(session.session_id, None)
        if held is not None and held.drafter_state is not None:
            self._drafter.release_state(held.drafter_state)

    def reads(self, plan: Plan) -> tuple[Reads, ...]:
        """The rows of each prompt chunk of `plan` whose logits the step reads, from the session's policy alone, so
        the answer holds whatever happens to the session before the step: the last of the chunk that ends the prompt,
        whose bonus is the first token, and a teacher-forced session's rows from position m - 1 on; every row of a
        decode plan."""
        if plan.operation is Operation.DECODE:
            return tuple(Reads.ALL for _ in plan.rows)
        return tuple(self._prompt_reads(row) for row in plan.rows)

    def step(self, work: Work, output: StageOutput, started_us: int) -> RoundResult:
        """The round's result from the rows the layers computed, `output`'s logits holding the rows `reads` names: one
        row result per plan row, the frame's stamps and this stage's own, and the verify and draft durations."""
        stamp = StageStamp(arrival_us=work.arrival_us, started_us=started_us, departure_us=stamp_us(self._clock))
        plan, durations = work.plan, _Durations()
        rows: list[RowResult] = []
        if plan.rows:
            logits, taps = output.logits, output.taps
            if logits is None or taps is None:
                raise TailOutputError
            counts = [reads.rows(row.position_count) for row, reads in zip(plan.rows, self.reads(plan), strict=True)]
            if logits.size(0) != sum(counts):
                raise ReadRowsError(sum(counts), logits.size(0))
            position, read = 0, 0
            for row, count in zip(plan.rows, counts, strict=True):
                span, read_span = slice(position, position + row.position_count), slice(read, read + count)
                position, read = span.stop, read_span.stop
                rows.append(self._row(plan.operation, row, logits[read_span], taps[span], durations))
        return RoundResult(
            plan=plan,
            rows=tuple(rows),
            stage_stamps=(*work.stamps, stamp),
            verify_us=durations.verify_ns // _NS_PER_US,
            draft_us=durations.draft_ns // _NS_PER_US,
        )

    def _row(
        self, operation: Operation, row: PlanRow, logits: Tensor, taps: Tensor, durations: _Durations
    ) -> RowResult:
        """One row's verdict, with the first token on the prompt's last chunk, and the next block, from `logits`, the
        row's read rows, its last ones. An ended session, or a prompt chunk that doesn't end the prompt, gets an empty
        result."""
        session = SessionRef(session_id=row.session_id, session_epoch=row.session_epoch)
        held = self._sessions.get(row.session_id)
        if held is None:
            raise ReservationMissingError(row.session_id)
        drafts = row.token_ids[1:] if operation is Operation.DECODE else ()
        nothing = RowResult(
            session=session,
            start_position=row.start_position,
            position_count=row.position_count,
            draft_count=len(drafts),
            accepted_count=0,
            committed=(),
            next_drafts=(),
        )
        end = row.start_position + row.position_count
        if held.ended:
            return nothing
        if held.policy.forced is not None:
            forced = self._forced(held, held.policy.forced, operation, row, logits, durations)
            return nothing if forced is None else forced
        if operation is Operation.PREFILL and end < held.policy.prompt_length:
            self._write_taps(held, row, taps, durations)
            return nothing
        started = self._clock.monotonic_ns()
        if operation is Operation.PREFILL:
            # why: the first token is the bonus of a round anchored at the prompt's last position, with no drafts
            verdict, written = held.verifier.verify(held.policy, end - 1, logits[-1:], ()), taps
        else:
            verdict = held.verifier.verify(held.policy, row.start_position, logits, drafts)
            written = taps[: verdict.accepted_count + 1]
        durations.verify_ns += self._clock.monotonic_ns() - started
        next_drafts = self._advance(held, verdict, row, written, durations)
        return RowResult(
            session=session,
            start_position=row.start_position,
            position_count=row.position_count,
            draft_count=len(drafts),
            accepted_count=verdict.accepted_count,
            committed=verdict.tokens,
            next_drafts=next_drafts,
        )

    def _advance(
        self, held: _Session, verdict: Verdict, row: PlanRow, taps: Tensor, durations: _Durations
    ) -> tuple[int, ...]:
        """Count the round's committed tokens, and unless the session ends with them, write the taps and tokens of the
        row's positions the verdict kept, `taps` [kept, tap width], and draft the next block from the newest committed
        token."""
        policy = held.policy
        ending = cut(
            verdict.tokens,
            committed_count=held.committed,
            max_new_tokens=policy.max_new_tokens,
            stop_token_ids=policy.stop_token_ids,
        )
        held.committed += len(ending.applied)
        if ending.reason is not None or held.drafter_state is None:
            return ()
        started = self._clock.monotonic_ns()
        kept = taps.size(0)
        self._commit(held.drafter_state, row, taps)
        anchor = row.start_position + kept
        drafts = held.verifier.draft(policy, self._drafter, held.drafter_state, anchor, verdict.tokens[-1])
        durations.draft_ns += self._clock.monotonic_ns() - started
        return drafts

    def _forced(
        self,
        held: _Session,
        forced: ForcedContinuation,
        operation: Operation,
        row: PlanRow,
        logits: Tensor,
        durations: _Durations,
    ) -> RowResult | None:
        """A teacher-forced row: its rows from position m - 1 on recorded, then, unless it is a prompt chunk that
        doesn't end the prompt (None), the continuation's tokens at its committed positions and the next block from
        the continuation."""
        rows, policy = self._rows, held.policy
        if rows is None:
            raise ForcedOffTestRingError(row.session_id)
        started, start, end = self._clock.monotonic_ns(), row.start_position, row.start_position + row.position_count
        tokens, at = forced.tokens, forced.start
        if row.token_ids[max(at - start, 0) :] != tokens[max(start - at, 0) : max(end - at, 0)]:
            raise ForcedTokensError(row.session_id, start)
        first, last = max(start, at - 1), min(end, at + len(tokens) - 1)
        if first < last:
            teacher = tokens[first + 1 - at : last + 1 - at]
            # why: the read rows are the row's last ones, so its first read row is at position end less their count
            read_from = end - logits.size(0)
            targets = logits[first - read_from : last - read_from]
            argmax, logprobs = teacher_scores(targets, teacher)
            rows.write(forced, first, targets, teacher, argmax, logprobs)
        durations.verify_ns += self._clock.monotonic_ns() - started
        if operation is Operation.PREFILL and end < policy.prompt_length:
            return None
        # why: a decode row's positions after its anchor hold its drafts, all kept, and its bonus is the
        # continuation's token one past the row; the chunk that ends the prompt commits that token alone
        drafts = row.token_ids[1:] if operation is Operation.DECODE else ()
        committed = tokens[end - at - len(drafts) : end + 1 - at]
        ending = cut(
            committed,
            committed_count=held.committed,
            max_new_tokens=policy.max_new_tokens,
            stop_token_ids=policy.stop_token_ids,
        )
        held.committed += len(ending.applied)
        width = min(policy.draft_length, policy.max_new_tokens - held.committed - 1)
        next_drafts = () if ending.reason is not None else tokens[end + 1 - at : end + 1 - at + width]
        return RowResult(
            session=SessionRef(session_id=row.session_id, session_epoch=row.session_epoch),
            start_position=start,
            position_count=row.position_count,
            draft_count=len(drafts),
            accepted_count=len(drafts),
            committed=committed,
            next_drafts=next_drafts,
        )

    def _prompt_reads(self, row: PlanRow) -> Reads:
        """The rows of a prompt chunk the step reads: a teacher-forced session's rows from m - 1 up to its
        continuation's end, and any other session's last row of the chunk that ends its prompt."""
        held = self._sessions.get(row.session_id)
        if held is None:
            raise ReservationMissingError(row.session_id)
        policy, start, end = held.policy, row.start_position, row.start_position + row.position_count
        forced = policy.forced
        if forced is None:
            return Reads.NONE if end < policy.prompt_length else Reads.LAST
        first, last = max(start, forced.start - 1), min(end, forced.start + len(forced.tokens) - 1)
        if first >= last:
            return Reads.NONE
        return Reads.LAST if (first, last) == (end - 1, end) else Reads.ALL

    def _write_taps(self, held: _Session, row: PlanRow, taps: Tensor, durations: _Durations) -> None:
        """Write a prompt chunk's taps and tokens into the session's drafter state; nothing when K is 0."""
        if held.drafter_state is None:
            return
        started = self._clock.monotonic_ns()
        self._commit(held.drafter_state, row, taps)
        durations.draft_ns += self._clock.monotonic_ns() - started

    def _commit(self, state: object, row: PlanRow, taps: Tensor) -> None:
        """Commit the positions `taps` [n, tap width] holds from the row's first marked one (`PlanRow.tap_count`),
        after advancing the row's leading positions the plan leaves unmarked, which no draft reads. A decode row's
        positions are all marked."""
        start, count = row.start_position, taps.size(0)
        skipped = min(row.position_count - row.tap_count, count)
        if skipped > 0:
            self._drafter.advance(state, start, skipped)
        if skipped < count:
            self._drafter.commit(state, start + skipped, taps[skipped:], row.token_ids[skipped:count])
