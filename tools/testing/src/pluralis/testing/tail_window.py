"""A prompt prefilled through the tail of the tiny DeepSeek V4, beside a second drafter state that commits every
position (TAIL-5), for the ring lane on the CPU and the gpu lane on CUDA, where the quantised tiny runs DSpark's commit
and draft steps in graphs, as V4 Flash's tail does.

DSpark's window holds 16 slots at the tiny configuration, so the first block of a 40-token prompt reads positions 24 to
39 alone. The coordinator's plan marks those (`PlanRow.tap_count`, `coordinator.scheduler.tap_count`), and the tail
advances positions 0 to 23, counted and never written (`pluralis.engine.stage.tail`). The case prefills the prompt
through a one-stage tail in chunks of a given width and records each commit and advance the tail calls. Then a twin
state of the same drafter replays those calls with every advance turned into a commit, so it commits every position,
its kept ones in calls of the widths the tail's commits took, and drafts the first block from the tail's first token
with the tail's own drafts. Both sides then run the same arithmetic on the same taps, so their windows and the block's
logits are compared by bits, since bit equality is the test only where both sides run the same arithmetic. A tail that
wrote a position the draft reads from the wrong row of its chunk's taps leaves a window the twin's differs from.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, RingModel
from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.contracts.profile import DraftingRule
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.coordinator.scheduler import tap_count
from pluralis.engine.executor import RowResult, SessionPolicy
from pluralis.engine.frames.codec import Work
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.plugins.deepseek_v4.drafter import DrafterState, DSparkDrafter
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.ports import ExecutionBackendPort, StageOutput
from pluralis.engine.sampling.rows import SamplingParams
from pluralis.engine.stage.tail import Tail, TailOutputError
from pluralis.testing.manifests import RingStage, manifest, profile
from pluralis.testing.reference import first_difference

PROMPT_LENGTH: Final = 40
K: Final = 3
PROMPT: Final = tuple(
    int(token)
    for token in torch.randint(0, TINY.vocab_size, (PROMPT_LENGTH,), generator=torch.Generator().manual_seed(11))
)
SESSION: Final = SessionRef(session_id="s-1", session_epoch=1)
# why: one stage holding every layer, so it is the tail; no address is ever dialled
ONE_STAGE: Final = (RingStage(node_id="node-0", address="127.0.0.1:29600", layer_start=0, layer_end=TINY.n_layers),)

# why: a drafter call the tail made, as ("commit" or "advance", its first position, its count of positions)
type Call = tuple[str, int, int]


class NotDSparkError(TypeError):
    """The tiny V4's plugin loaded a drafter other than DSpark, whose windows the case compares."""

    def __init__(self, drafter: object) -> None:
        super().__init__(f"the tiny V4 loaded a {type(drafter).__name__}, not DSpark")


class Recorded:
    """The DSpark drafter the case's tail drafts with: every call goes to it, each commit and advance is recorded, and
    so are the states `new_state` made and the logits [vocab] in fp32 each draft slot proposed from."""

    def __init__(self, drafter: DSparkDrafter) -> None:
        self.inner = drafter
        self.calls: list[Call] = []
        self.states: list[DrafterState] = []
        self.proposed: list[Tensor] = []

    @property
    def window(self) -> int:
        """DSpark's window."""
        return self.inner.window

    def new_state(self) -> DrafterState:
        """A DSpark slot, kept for the comparison."""
        state = self.inner.new_state()
        self.states.append(state)
        return state

    def release_state(self, state: object) -> None:
        """DSpark's release."""
        self.inner.release_state(state)

    def commit(self, state: object, start_position: int, taps: Tensor, token_ids: Sequence[int]) -> None:
        """DSpark's commit, recorded."""
        self.calls.append(("commit", start_position, taps.size(0)))
        self.inner.commit(state, start_position, taps, token_ids)

    def advance(self, state: object, start_position: int, count: int) -> None:
        """DSpark's advance, recorded."""
        self.calls.append(("advance", start_position, count))
        self.inner.advance(state, start_position, count)

    def draft(
        self,
        state: object,
        anchor_position: int,
        anchor_token: int,
        count: int,
        propose: Callable[[int, Tensor], Tensor],
    ) -> Tensor:
        """DSpark's draft, with each slot's logits copied before `propose` reads them."""

        def recorded(slot: int, logits: Tensor) -> Tensor:
            self.proposed.append(logits.clone())
            return propose(slot, logits)

        return self.inner.draft(state, anchor_position, anchor_token, count, recorded)


@dataclass(frozen=True, slots=True, kw_only=True)
class WindowCase:
    """What the case saw: the tail's drafter calls in order, the committed count of the tail's state after the prompt,
    and the first bit that differs between the tail's state and the twin's in each DSpark block's window and in each
    draft slot's logits, None where every bit agrees."""

    calls: tuple[Call, ...]
    committed: int
    windows: tuple[str | None, ...]
    logits: tuple[str | None, ...]


def _policy() -> SessionPolicy:
    """SESSION's policy after the 40-token prompt, sampled at temperature 1 with K = 3."""
    return SessionPolicy(
        seed=5,
        namespace=1,
        params=SamplingParams(temperature=1.0, top_p=1.0),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=K,
        prompt_length=PROMPT_LENGTH,
        max_new_tokens=16,
        stop_token_ids=(),
    )


def _work(start_position: int, token_ids: tuple[int, ...], window: int | None) -> Work:
    """The frame the tail's worker takes for SESSION's prompt chunk at `start_position`, no rows of its own, its
    positions a draft reads marked as the coordinator marks them for a drafter of `window`."""
    count = len(token_ids)
    row = PlanRow(
        session_id=SESSION.session_id,
        session_epoch=SESSION.session_epoch,
        start_position=start_position,
        position_count=count,
        tap_count=tap_count(_policy(), Operation.PREFILL, start_position, count, window),
        token_ids=token_ids,
    )
    plan = Plan(
        ring_epoch=1, fencing_token=1, plan_id=1, operation=Operation.PREFILL, rows=(row,), released_sessions=()
    )
    return Work(plan=plan, stamps=(), arrival_us=0, received=b"", read_rows=None)


def window_case(backend: ExecutionBackendPort, chunk: int, model: RingModel = DEEPSEEK_V4_TINY) -> WindowCase:
    """The case at prompt chunks of `chunk` positions, the last one shorter where 40 isn't a multiple, on `backend`,
    for `model`, a tiny V4 of `TINY`'s layers, vocabulary and DSpark."""
    ring = manifest(ONE_STAGE, execution=profile(draft_length=K), model=model)
    plugin = DeepSeekV4Plugin()
    stage = plugin.load_stage(ring, 0, backend)
    loaded = plugin.load_drafter(ring, backend)
    if not isinstance(loaded, DSparkDrafter):
        raise NotDSparkError(loaded)
    drafter = Recorded(loaded)
    tail = Tail(drafter, SystemClock())
    tail.reserve(SESSION, _policy())
    stage_state = stage.new_state(K)
    taps: list[Tensor] = []
    rows: list[RowResult] = []
    for start in range(0, PROMPT_LENGTH, chunk):
        tokens = PROMPT[start : start + chunk]
        work = _work(start, tokens, loaded.window)
        (reads,) = tail.reads(work.plan)
        output = stage.prefill(stage_state, start, tokens, None, reads)
        taps.append(_taps(output))
        rows.append(tail.step(work, output, 0).rows[0])
    first, tail_logits, every = rows[-1], tuple(drafter.proposed), torch.cat(taps)
    twin = loaded.new_state()
    for _verb, start, count in drafter.calls:
        loaded.commit(twin, start, every[start : start + count], PROMPT[start : start + count])
    twin_logits: list[Tensor] = []

    def replayed(slot: int, logits: Tensor) -> Tensor:
        twin_logits.append(logits.clone())
        return torch.tensor(first.next_drafts[slot], device=logits.device)

    loaded.draft(twin, PROMPT_LENGTH, first.committed[-1], len(first.next_drafts), replayed)
    (state,) = drafter.states
    return WindowCase(
        calls=tuple(drafter.calls),
        committed=state.committed,
        windows=tuple(first_difference(a, b) for a, b in zip(state.windows, twin.windows, strict=True)),
        logits=tuple(first_difference(a, b) for a, b in zip(tail_logits, twin_logits, strict=True)),
    )


def _taps(output: StageOutput) -> Tensor:
    """The taps of a tail's rows, which a tail's stage model always gives."""
    if output.taps is None:
        raise TailOutputError
    return output.taps
