"""The stage runs one frame's rows through its layers, row by row and position by position.

A frame's `start` is the rewind, and a stage writes its state again from there; a stage runs its layers for one session
at a time. Each row takes its session's state from the pool, its own slice of the frame's hidden rows and, of a model
whose frames carry taps, its own slice of the frame's taps, its last `tap_count` positions', and goes through the stage
model's verb for the plan's operation: `prefill` for a prompt chunk, which a
model with a chunk form computes through it, and `run` for a decode row, whose every position runs alone, so a decode
row's values never depend on the other positions of the frame. The rows, the pool's acquire and the join of their
outputs run inside the backend's priority for the plan's operation (`ExecutionBackendPort.priority`), so on a GPU a
frame's kernels run on its operation's stream, after the frame before it, and the tail's step and the egress, which
run after `execute` returns, see its rows. The received rows' copy to the device runs before, under the copies'
own hand-off with the stream the priority waits for (`backends.cuda_frames`). Left out: a batched path over several
rows and the tail's verify and draft step, which the engine runs on the logits this returns.
"""

from collections.abc import Sequence

import torch

from pluralis.contracts.plan import Operation, SessionRef
from pluralis.engine.frames.codec import Work
from pluralis.engine.ports import ExecutionBackendPort, Reads, StageModelPort, StageOutput
from pluralis.engine.state.pool import StatePool


class Stage:
    """A stage model with its state pool, computing on `backend`; the frame codec puts a frame's rows on the model's
    device."""

    def __init__(self, model: StageModelPort, pool: StatePool, backend: ExecutionBackendPort) -> None:
        self._model = model
        self._pool = pool
        self._backend = backend

    @property
    def pool(self) -> StatePool:
        """The sessions' states this stage writes; the fence reads it and the worker releases from it."""
        return self._pool

    def execute(self, work: Work, reads: Sequence[Reads] = ()) -> StageOutput:
        """Run the work's rows in order, through `prefill` for a prompt chunk, its logits the rows `reads` names for
        it (every row when `reads` is empty), and `run` for a decode row. The result is the next stage's hidden rows
        and the taps, one row per position of the plan, and on the tail the read rows' logits in plan order, and
        nothing for a plan that runs no row. The fence and the pool's refusal have passed."""
        received = work.take_rows()
        hidden, taps = received.hidden, received.taps
        prefill = work.plan.operation is Operation.PREFILL
        outputs: list[StageOutput] = []
        offset = tapped = 0
        with self._backend.priority(work.plan.operation):
            for index, row in enumerate(work.plan.rows):
                session = SessionRef(session_id=row.session_id, session_epoch=row.session_epoch)
                state = self._pool.acquire(session, row.start_position, row.position_count, prefill=prefill)
                rows = None if hidden is None else hidden[offset : offset + row.position_count]
                marked = None if taps is None or row.tap_count == 0 else taps[tapped : tapped + row.tap_count]
                if prefill:
                    read = reads[index] if reads else Reads.ALL
                    output = self._model.prefill(state, row.start_position, row.token_ids, rows, read, taps=marked)
                else:
                    output = self._model.run(state, row.start_position, row.token_ids, rows, taps=marked)
                outputs.append(output)
                offset += row.position_count
                tapped += row.tap_count
            return StageOutput(
                hidden=_joined([output.hidden for output in outputs]),
                logits=_joined([output.logits for output in outputs]),
                taps=_joined([output.taps for output in outputs]),
            )


def _joined(parts: list[torch.Tensor | None]) -> torch.Tensor | None:
    """The rows of every part in order, or None when the parts carry none."""
    present = [part for part in parts if part is not None]
    return torch.cat(present) if present else None
