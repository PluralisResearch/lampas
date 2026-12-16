"""The tail's verifier checks a round's drafts against the target's rows, each draw at its address. It then draws the
next block's drafts, each from the law it keeps for the next round.

Precedent: DeepInfer's tail order, verification on the target's rows first and then the drafter's next block, whose
drafts' processed laws wait in its MTP info pool for the next step's verification (`deepinfer/model_executor/models/
mtp/dflash.py:308-344`, Apache-2.0), and the decoding contract's draw address. `verify` turns the target's logits into
processed rows p_0 to p_K' under the session's temperature and top-p and runs the round on them with the laws q_1 to
q_K' and the drafts the last `draft` kept; draw j of role r is the address (anchor + j, anchor, r) under the session's
seed and namespace. The first token after an m-token prompt is the bonus of a round with no drafts anchored at m - 1,
so its draw is (m, m - 1, bonus). `draft` runs the drafter's block from the newest committed token at
`anchor_position` and draws each draft from its proposal law at (anchor_position + j, anchor_position, proposal), so a
position drafted again after a rejection draws under its new branch. One verifier serves one session.

The sampler runs where the logits are (`sampling.device`): on a GPU stage's device, in torch's standard arithmetic
there, and on the CPU, where it gives the scalar sampler's bits. Its draws come from the session's `DrawTable` on
that device. Each call reads the host once: `verify` its outcome after the round's last kernel, the accepted count,
the refusal counts and the committed tokens, and `draft` its K drafts and the laws' refusal counts after the
drafter's last slot. The drafter takes each draft as a device tensor, so no slot waits for the host, and a slot whose
law is refused drafts token 0, so the slots after it embed a valid index until `draft` reads the counts and raises
(TAIL-4). On a GPU the read is a copy into page-locked memory on the stream that computed the values and a wait on an
event recorded after it, which torch's synchronisation debug mode does not count. A session keeps that memory, that
event and its slots' views from call to call, so a read frees nothing and a slot allocates nothing, since the GPU sits
idle through the host's work before a call's first kernel and after its last. A drafter that took the verdict on the
device would let one read serve both calls; that waits until V4's routing leaves the host. Left out: trimming a block
by confidence, which waits for the confidence head's calibration.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from pluralis.engine.executor import SessionPolicy
from pluralis.engine.ports import DrafterPort
from pluralis.engine.sampling.device import BlockDraws, DrawTable, processed_rows, proposal, table_rows, verify_round
from pluralis.engine.sampling.graphs import SamplerGraphs
from pluralis.engine.sampling.kernel import DraftOutsideProposalError
from pluralis.engine.sampling.rows import NonFiniteLogitsError
from pluralis.engine.sampling.speculative import RoundShapeError, Verdict


class UnknownDraftsError(ValueError):
    """A round's drafts or anchor that are not the block the last `draft` made, whose laws the verifier holds. This is
    an invariant of the coordinator, which sends back the tail's own drafts."""

    def __init__(self, anchor: int, drafts: Sequence[int]) -> None:
        super().__init__(f"drafts {tuple(drafts)} at anchor {anchor} are not the block the last draft made")


@dataclass(frozen=True, slots=True, kw_only=True)
class _Block:
    """The drafts the last `draft` made: their anchor and the drafts on the host and on the device, int64 [K]."""

    anchor: int
    drafts: tuple[int, ...]
    on_device: Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class _Buffers:
    """A session's sampler state on its device: the pending block's laws and a row of zeros, float64 [K + 1, V], each
    slot's draft and its law's non-finite count, int64 [K], and each slot's views of the three. A draft's laws stay
    until the next verify reads them, and the next draft writes them after it. `memory` holds a read's values on the
    host, int64 [2K + 3], the longest outcome; on a GPU it's page-locked and `copied` is the event a read waits on."""

    laws: Tensor
    drafts: Tensor
    refusals: Tensor
    slots: tuple[tuple[Tensor, Tensor, Tensor], ...]
    memory: Tensor
    copied: torch.cuda.Event | None


def _host(buffers: _Buffers, *parts: Tensor) -> list[int]:
    """The int64 `parts` on the host, in order, read once. A GPU copies them into the session's page-locked memory on
    the stream that computed them, and the host waits on an event recorded after the copies."""
    start = 0
    for part in parts:
        end = start + part.size(0)
        buffers.memory[start:end].copy_(part, non_blocking=True)
        start = end
    if buffers.copied is not None:
        buffers.copied.record(torch.cuda.current_stream(buffers.laws.device))
        buffers.copied.synchronize()
    return buffers.memory[:start].tolist()


def teacher_scores(targets: Tensor, teacher: Sequence[int]) -> tuple[list[int], list[float]]:
    """For each of a teacher-forced session's rows `targets` [n, vocab], the token the device ranks first, the lowest
    id among equal logits, and the log-probability of the row's `teacher` token under the softmax of its logits,
    computed in fp64 on the rows' device. No sampling setting applies to either, and nothing is drawn, since a forced
    session commits its continuation as it is."""
    ids = torch.tensor(teacher, dtype=torch.int64, device=targets.device)
    first = targets.argmax(dim=-1)
    logprobs = torch.log_softmax(targets.double(), dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return first.tolist(), logprobs.tolist()


class Verifier:
    """One session's verifier, holding its pending block from `draft` to the next `verify`, its draws and its device
    state. With `graphs`, its calls on a GPU replay the tail's captured sampler calls; on the CPU they run eagerly."""

    def __init__(self, graphs: SamplerGraphs | None = None) -> None:
        self._graphs = graphs
        self._pending: _Block | None = None
        self._table: DrawTable | None = None
        self._buffers: _Buffers | None = None

    def verify(self, policy: SessionPolicy, anchor: int, targets: Tensor, drafts: Sequence[int]) -> Verdict:
        """The verdict on `drafts`, the pending block after the newest committed token at `anchor`, from the target's
        logits `targets` [len(drafts) + 1, vocab] fp32 at positions `anchor` onwards. The pending block is spent.
        `RoundShapeError` is raised when the rows do not match the drafts, `UnknownDraftsError` when the drafts are not
        the ones the last `draft` made, and the scalar sampler's errors where its rows or drafts would raise them."""
        count = len(drafts)
        block, self._pending = self._pending, None
        if targets.size(0) != count + 1:
            raise RoundShapeError(count, targets.size(0), len(block.drafts) if block is not None else 0)
        pending = (block.anchor, block.drafts) if block is not None else (anchor, ())
        if pending != (anchor, tuple(drafts)):
            raise UnknownDraftsError(anchor, drafts)
        buffers, width = self._state(policy, targets), policy.draft_length
        on_device = block.on_device if block is not None else buffers.drafts[:0]
        draws = self._draws(policy, targets.device).block(anchor)
        laws, acceptance, finals = buffers.laws, draws.acceptance, draws.finals
        if count != width:
            laws = torch.cat((buffers.laws[:count], buffers.laws[width:]))
            acceptance = draws.acceptance[:count]
            finals = torch.cat((draws.residuals[:count], draws.bonuses[count : count + 1]))
        if self._graphs is not None and targets.is_cuda:
            outcome = self._graphs.verify(targets, laws, on_device, acceptance, finals, policy.params)
        else:
            rows, nonfinite = processed_rows(targets, policy.params)
            outcome = verify_round(rows, nonfinite, laws, on_device, acceptance, finals)
        accepted, nonfinite, *rest = _host(buffers, outcome)
        outside, committed = rest[:count], rest[count:]
        if nonfinite:
            raise NonFiniteLogitsError
        if any(outside):
            raise DraftOutsideProposalError(drafts[outside.index(1)])
        return Verdict(accepted_count=accepted, tokens=tuple(committed[: accepted + 1]))

    def draft(
        self, policy: SessionPolicy, drafter: DrafterPort, state: object, anchor_position: int, anchor_token: int
    ) -> tuple[int, ...]:
        """The K drafts after the newest committed token `anchor_token` at `anchor_position`, each drawn from its
        proposal law under the session's drafting rule, temperature and top-p; the block waits for the next `verify`.
        Raises `NonFiniteLogitsError` when a slot's logits give no distribution under the sampled rule."""
        block: list[BlockDraws] = []

        def propose(slot: int, logits: Tensor) -> Tensor:
            buffers = self._state(policy, logits)
            if not block:
                block.append(self._draws(policy, logits.device).block(anchor_position))
            draw, rule, params = block[0].proposals[slot], policy.drafting_rule, policy.params
            if self._graphs is not None and logits.is_cuda:
                law, nonfinite, chosen = self._graphs.proposal(logits, draw, rule, params)
            else:
                cut = params.top_p if params.top_p < 1 else None
                law, nonfinite, chosen = proposal(logits, draw, rule, params.temperature, cut)
            kept_law, refusal, kept_draft = buffers.slots[slot]
            kept_law.copy_(law)
            refusal.copy_(nonfinite)
            return kept_draft.copy_(chosen)

        drafted = drafter.draft(state, anchor_position, anchor_token, policy.draft_length, propose)
        count = drafted.size(0)
        buffers = self._buffers
        # invariant: no slot ran, so the block is empty and the session has no buffers yet
        values = drafted.tolist() if buffers is None else _host(buffers, drafted, buffers.refusals[:count])
        if any(values[count:]):
            raise NonFiniteLogitsError
        drafts = tuple(values[:count])
        self._pending = _Block(anchor=anchor_position, drafts=drafts, on_device=drafted)
        return drafts

    def _state(self, policy: SessionPolicy, like: Tensor) -> _Buffers:
        """The session's device state, made at its first call on the device of `like` with the vocabulary of the first
        rows it sees."""
        if self._buffers is None:
            width, device = policy.draft_length, like.device
            laws = torch.zeros((width + 1, like.size(-1)), dtype=torch.float64, device=device)
            drafts = torch.zeros(width, dtype=torch.int64, device=device)
            refusals = torch.zeros(width, dtype=torch.int64, device=device)
            on_gpu = like.is_cuda
            self._buffers = _Buffers(
                laws=laws,
                drafts=drafts,
                refusals=refusals,
                slots=tuple((laws[slot], refusals[slot], drafts[slot]) for slot in range(width)),
                memory=torch.empty(2 * width + 3, dtype=torch.int64, pin_memory=on_gpu),
                copied=torch.cuda.Event() if on_gpu else None,
            )
        return self._buffers

    def _draws(self, policy: SessionPolicy, device: torch.device) -> DrawTable:
        """The session's draw table on `device`, made at its first draw."""
        if self._table is None:
            self._table = DrawTable(
                seed=policy.seed,
                namespace=policy.namespace,
                draft_length=policy.draft_length,
                device=device,
                rows=table_rows if self._graphs is None or device.type != "cuda" else self._graphs.table_rows,
            )
        return self._table
