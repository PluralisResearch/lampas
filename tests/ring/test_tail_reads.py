"""A frame of two sessions' prompt rows through the tiny DeepSeek V4's one-stage tail on the CPU (TAIL-6): the tail
asks for the logits of the rows its step reads alone, the stage gives those, and the step finds each session's rows in
them. Both sides of the comparison run the same calls on the same rows, so the read row is compared by bits."""

from typing import Final

import pytest
import torch

from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.contracts.profile import DraftingRule
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.executor import RoundResult, SessionPolicy
from pluralis.engine.frames.codec import Work
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.ports import Reads
from pluralis.engine.sampling.rows import SamplingParams
from pluralis.engine.stage.stage import Stage
from pluralis.engine.stage.tail import Tail
from pluralis.engine.state.pool import StatePool
from pluralis.testing.manifests import RingStage, manifest, profile
from pluralis.testing.reference import first_difference

K: Final = 3
# why: session a's 20-token prompt, of which the frame holds its first chunk, positions 0 to 7, which end no prompt
LONG: Final = (5, 17, 300, 42, 9, 77, 1, 250, 3, 64, 128, 7, 19, 400, 2, 33, 81, 6, 222, 11)
# why: session b's 8-token prompt, all of it in the frame, so its last row's logits give its first token
SHORT: Final = (8, 260, 14, 91, 300, 5, 47, 199)
A: Final = SessionRef(session_id="a", session_epoch=1)
B: Final = SessionRef(session_id="b", session_epoch=1)
# why: one stage holding every layer, so it is the head and the tail; no address is ever dialled
ONE_STAGE: Final = (RingStage(node_id="node-0", address="127.0.0.1:29600", layer_start=0, layer_end=TINY.n_layers),)

type Row = tuple[SessionRef, tuple[int, ...], int]


def policy(prompt_length: int, seed: int) -> SessionPolicy:
    """A session's policy after a prompt of `prompt_length` tokens, sampled at temperature 1 with K = 3."""
    return SessionPolicy(
        seed=seed,
        namespace=1,
        params=SamplingParams(temperature=1.0, top_p=1.0),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=K,
        prompt_length=prompt_length,
        max_new_tokens=8,
        stop_token_ids=(),
    )


def served(rows: tuple[Row, ...]) -> tuple[tuple[Reads, ...], torch.Tensor, RoundResult]:
    """One prefill frame of `rows`, each a session, its tokens from position 0 and its prompt's length, through a new
    one-stage tail as the engine runs it: the tail's reads, the logits the stage gave for them, and the tail's step."""
    backend = CpuBackend()
    ring = manifest(ONE_STAGE, execution=profile(draft_length=K))
    plugin = DeepSeekV4Plugin()
    model = plugin.load_stage(ring, 0, backend)
    stage = Stage(model, StatePool(model, K, len(rows), recurrent=False), backend)
    tail = Tail(plugin.load_drafter(ring, backend), SystemClock())
    for session, _tokens, prompt_length in rows:
        tail.reserve(session, policy(prompt_length, seed=len(session.session_id) + prompt_length))
    plan_rows = tuple(
        PlanRow(
            session_id=session.session_id,
            session_epoch=session.session_epoch,
            start_position=0,
            position_count=len(tokens),
            tap_count=len(tokens),
            token_ids=tokens,
        )
        for session, tokens, _length in rows
    )
    plan = Plan(
        ring_epoch=1, fencing_token=1, plan_id=1, operation=Operation.PREFILL, rows=plan_rows, released_sessions=()
    )
    work = Work(plan=plan, stamps=(), arrival_us=0, received=b"", read_rows=None)
    reads = tail.reads(plan)
    output = stage.execute(work, reads)
    assert output.logits is not None
    return reads, output.logits, tail.step(work, output, 0)


@pytest.mark.assertion("TAIL-6")
def test_a_frame_of_two_sessions_prompt_rows_gives_each_session_its_own_rows():
    """A frame of session a's first chunk of a 20-token prompt, then session b's whole 8-token prompt: the tail asks
    for no logits of a's chunk and b's last row alone, the stage gives that one row, and b's first token, its next
    block and that row of logits equal by bits those of b's frame served alone, while a commits nothing. A tail that
    sliced the logits by positions gives b a's rows or none, a stage that computed every row is refused, and a tail
    that asked for a's rows projects rows nobody reads."""
    reads, logits, together = served(((A, LONG[:8], len(LONG)), (B, SHORT, len(SHORT))))
    _, alone_logits, alone = served(((B, SHORT, len(SHORT)),))
    (a, b), (b_alone,) = together.rows, alone.rows
    assert (reads, a.committed, b.committed, b.next_drafts) == (
        (Reads.NONE, Reads.LAST),
        (),
        b_alone.committed,
        b_alone.next_drafts,
    )
    assert first_difference(logits, alone_logits) is None
