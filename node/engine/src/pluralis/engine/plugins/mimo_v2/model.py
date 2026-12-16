"""One stage of MiMo-V2, a consecutive range of layers that runs a frame of positions against a session's caches.

Precedent: `MiMoV2Model.forward` and `MiMoV2ForCausalLM`'s output head in Xiaomi's `modeling_mimo_v2.py` (revision
73875d00, Apache-2.0), cut at a layer range as the Qwen3.5 and DeepSeek V4 plugins cut theirs. The head embeds the
tokens, every stage runs its layers, and the tail normalises the last layer's rows and projects them onto the
vocabulary in bf16, returning the logits in fp32. A decode or verify frame (`run`) and a prompt chunk (`prefill`) take
the same path: every layer runs all of the frame's rows at once, batched as production engines run them, so a row's
result may depend on how many rows its frame holds, within the kernel rule against an fp64 oracle (MMODEL-1). Each
operator runs through `kernels.mimo_layer`, our Triton norm and router, the fused routed-expert kernel and DeepSeek's
FP8 GEMM on CUDA and torch arms on the CPU, the attention through `kernels.mimo_attention`, Triton kernels on CUDA and
torch on the CPU, and the bf16 projections, attention's output and the head, run on cuBLAS (`F.linear`) at the frame's
width. A session's state is a slot (`slots.py`), and a frame runs as the slot's step of its width (`variants.py`),
which a backend with graphs captures once and replays at every later frame of that width (GRAPH-1). Kept exact: at a
fixed width a frame's row never depends on its later rows (DRAFTS-1), and a session rewound to a rejected draft and run
on gives the rows of a session that never saw it, since a rewind rewrites the caches from its start and no row reads a
position past its own (MSLOT-1), each shown on the CPU backend and, at the tiny MiMo's shapes, on CUDA graphs.
Unverified: the same at MiMo-V2.6-Pro-RL's shapes on CUDA, where the routed experts run the packed fp4 kernel rather
than the indexed one and cuBLAS runs at a hidden width of 6,144. A frame wider than the session's window rings were
sized for (`state.widest_frame`) is refused by name, before a wider one overwrites slots its first rows read; a row
past the context never arrives, since the frame codec refuses it at the boundary. Frames carry two tensors between
stages in bf16: the hidden rows [positions, hidden] as they are, and the running sum of DFlash's fused taps
[tapped positions, hidden], each tapped layer's rows times its block of `fc` (`slots._step`), for each row's last
`tap_count` positions alone, the ones a draft reads. A stage starts the other positions' sum from zero, and the tail
returns the sum as its `taps` [positions, hidden] in bf16, the drafter's context input before `hidden_norm`
(`drafter.py`). Each tapped layer's block
is its [hidden, hidden] columns of the stage's `fc` (`weights.fc_blocks`). The stage computes on the backend's first
device, where its weights and every slot live.
"""

from collections.abc import Sequence

import torch
from torch import Tensor

from pluralis.engine.kernels.fused_experts import SharedWorkspace
from pluralis.engine.plugins.mimo_v2.attention import Rotary
from pluralis.engine.plugins.mimo_v2.config import MiMoConfig
from pluralis.engine.plugins.mimo_v2.layer import DecoderLayer
from pluralis.engine.plugins.mimo_v2.slots import FramePath, Slot, SlotTable, build_slot
from pluralis.engine.plugins.mimo_v2.state import widest_frame
from pluralis.engine.plugins.mimo_v2.weights import EMBEDDING, FC, FINAL_NORM, OUTPUT_HEAD, WeightSource, held_taps
from pluralis.engine.ports import ExecutionBackendPort, Reads, StageOutput


class FrameWidthError(ValueError):
    """A frame wider than the session's window rings were sized for."""

    def __init__(self, positions: int, draft_length: int) -> None:
        widest = widest_frame(draft_length)
        super().__init__(
            f"a frame of {positions} positions is wider than the {widest} a MiMo-V2 session at K = {draft_length} runs"
        )


class HiddenMissingError(ValueError):
    """A stage that does not embed was run without the previous stage's hidden rows."""

    def __init__(self, layer_start: int) -> None:
        super().__init__(f"the stage starting at layer {layer_start} needs the previous stage's hidden rows")


class StageModel:
    """Layers `layer_start` to `layer_end - 1` of a configuration; the head embeds, the tail gives logits."""

    def __init__(
        self,
        config: MiMoConfig,
        layer_start: int,
        layer_end: int,
        weights: WeightSource,
        backend: ExecutionBackendPort,
    ) -> None:
        self._backend = backend
        self._layer_start = layer_start
        indices = range(layer_start, layer_end)
        device = backend.device_group()[0]
        rotaries = (
            Rotary(config.rope_theta, config.rotary_dim, config.max_positions, device),
            Rotary(config.swa_rope_theta, config.rotary_dim, config.max_positions, device),
        )
        tail = layer_end == config.num_hidden_layers
        # why: the stage's layers run one at a time, so their routed experts share one workspace
        workspace = SharedWorkspace()
        self._path = FramePath(
            config=config,
            layers=tuple(DecoderLayer(config, weights, layer, rotaries, workspace) for layer in indices),
            indices=indices,
            tap_blocks=_tap_blocks(config, indices, weights),
            embedding=weights.tensor(EMBEDDING) if layer_start == 0 else None,
            final_norm=weights.tensor(FINAL_NORM) if tail else None,
            output_head=weights.tensor(OUTPUT_HEAD) if tail else None,
        )
        self._slots = SlotTable()

    def new_state(self, draft_length: int) -> Slot:
        """A slot for a new session, holding a fresh session's caches, the window layers' rings sized for K =
        `draft_length`: a released slot of that K after a reset, or a new one."""
        return self._slots.acquire(draft_length, self._make_slot)

    def release_state(self, state: object) -> None:
        """Take back the slot of a session that has ended, for a later session of its K."""
        self._slots.release(state)

    def warm(self, draft_length: int) -> None:
        """Make the first slot of K = `draft_length` and run each of its steps once at position 0, then hand the slot
        back for the first session, which gets it reset. Each width's graph is captured here on a backend with graphs,
        and each kernel that builds or specialises at its first launch of a width builds here and not on a request:
        the layer's Triton kernels and the attention's, whose specialisations follow the frame's width and never its
        values, the dense block's tilelang quantiser, and DeepSeek's FP8 GEMM, once at each projection's shape. The
        frames' rows are token 0's embedding on the head and rows of ones elsewhere."""
        slot = self._slots.acquire(draft_length, self._make_slot)
        if self._path.embedding is None:
            slot.inputs.fill_(1.0)
        for step in slot.steps.values():
            self._backend.forward(step.variant, step.run)
        self._slots.release(slot)

    def run(
        self,
        state: object,
        start_position: int,
        token_ids: Sequence[int],
        hidden: Tensor | None,
        *,
        taps: Tensor | None = None,
    ) -> StageOutput:
        """A decode or verify frame, positions `start_position` onwards, all its rows through each layer at once, on
        `state`, a slot this stage holds for the session, from the previous stage's `hidden` [n, hidden] and `taps`,
        the running sum of the fused taps [t, hidden] of the last t positions. It returns the next stage's hidden rows
        [n, hidden] or on the tail the logits [n, vocab] in fp32, and the summed taps [n, hidden] in bf16."""
        return self._frame(state, start_position, token_ids, hidden, taps)

    def prefill(
        self,
        state: object,
        start_position: int,
        token_ids: Sequence[int],
        hidden: Tensor | None,
        reads: Reads = Reads.ALL,
        *,
        taps: Tensor | None = None,
    ) -> StageOutput:
        """A prompt chunk, positions `start_position` onwards, through each layer at once, with the outputs `run`
        gives but the logits, the rows `reads` names of those it computes."""
        return self._frame(state, start_position, token_ids, hidden, taps).read(reads)

    def _make_slot(self, index: int, draft_length: int) -> Slot:
        return build_slot(self._path, index, draft_length, self._backend)

    def _frame(
        self, state: object, start_position: int, token_ids: Sequence[int], hidden: Tensor | None, taps: Tensor | None
    ) -> StageOutput:
        """The frame through the slot's step of its width: its first position and its tokens, or its hidden rows and
        running sum, enter the slot's buffers, the step runs, and its rows leave in a copy, since the next frame
        overwrites the buffers. The positions before the last `taps.size(0)` start their sum from zero, which keeps
        the output a function of the inputs. A frame wider than the slot's rings were sized for is refused before any
        buffer changes."""
        slot = self._slots.held(state)
        count = len(token_ids)
        if count > widest_frame(slot.draft_length):
            raise FrameWidthError(count, slot.draft_length)
        rows = slot.inputs.narrow(0, 0, count)
        if self._path.embedding is not None:
            # why: a copy from pageable memory synchronises the stream, holding the host until the stream's earlier
            # frames finish; one from pinned memory doesn't, and torch's pinned allocator keeps the block until it ran
            rows.copy_(torch.tensor(token_ids, dtype=torch.int64, pin_memory=rows.is_cuda), non_blocking=True)
        elif hidden is None or slot.sums_in is None:
            raise HiddenMissingError(self._layer_start)
        else:
            # invariant: `taps` holds the sums of the row's last `taps.size(0)` positions; the others start from 0
            tapped = 0 if taps is None else taps.size(0)
            rows.copy_(hidden)
            slot.sums_in.narrow(0, 0, count - tapped).zero_()
            if taps is not None:
                slot.sums_in.narrow(0, count - tapped, tapped).copy_(taps)
        slot.position.fill_(start_position)
        step = slot.steps[count]
        self._backend.forward(step.variant, step.run)
        out, sums = slot.outputs.narrow(0, 0, count), slot.sums_out.narrow(0, 0, count)
        if self._path.output_head is None:
            return StageOutput(hidden=out.clone(), logits=None, taps=sums.clone())
        return StageOutput(hidden=None, logits=out.clone(), taps=sums.clone())


def _tap_blocks(config: MiMoConfig, indices: range, weights: WeightSource) -> tuple[Tensor | None, ...]:
    """Each layer's block of `fc` [hidden, hidden], a view of the stage's blocks, which `weights` serves in tap order
    (`weights.fc_blocks`), when DFlash taps the layer, and None otherwise."""
    held = held_taps(config, indices)
    if not held:
        return (None,) * len(indices)
    fc, hidden = weights.tensor(FC), config.hidden_size
    blocks = {tap: fc[:, order * hidden : (order + 1) * hidden] for order, tap in enumerate(held)}
    return tuple(blocks.get(layer) for layer in indices)
