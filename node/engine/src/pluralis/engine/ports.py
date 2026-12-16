"""The engine's ports, the interfaces between its roles and the outside, written as Protocols when a part needs them.

Each port has a second implementation, now or named below. The guarantees below are the contract every adapter
meets; each carries "Unverified:" until its conformance test exists.

TransportPort: open, acquire_buffer, send (traffic class and priority), receive, cancel, credit, events. Adapters: Iroh
QUIC, TCP, memory. Unverified: a buffer lease moves through ready, reusable, received and consumed, and credits are
bound to the connection incarnation. The port names traffic classes and priorities, never a stream or QUIC path event.

ExecutionBackendPort: forward, alloc, device_group, side_streams, pin, priority, report, and the row copies. Adapters:
CUDA, CPU. On a GPU, `pin` page-locks a link's buffers for the row copies, which COPY-1 to COPY-4 and PIN-1 hold, and
`priority` runs a frame's work on its operation's stream, ordered after the work before it and before the work after
it, which STREAM-1 holds. A `GraphVariant` names a step the backend may capture as CUDA graphs. GRAPH-3 holds the
DeepSeek V4 plugin's steps to its contract on the CPU, GRAPH-1 a replay to the eager twin bit for bit, and GRAPH-2 the
bound on live graphs and the report that names them.

RowCopies: write_rows, read_rows, the part of the backend the frame codec uses. The two copies are the only path a
frame's hidden rows take between the transport's buffers and the device. CODEC-1 holds the bytes `write_rows` leaves in
a send buffer to `encode_frame`'s, and MODEL-1 and RING-1 hold the rows `read_rows` takes out of a received frame.

ClockPort: wall, monotonic. Adapters: the system clock, and the test kit's fake clock, the only double in the tests
besides the rented box; CLOCKPORT-1 runs both through one suite.

ManifestSource: read. Adapters: a file the operator writes (`backends.manifest_file`), and a daemon-fed adapter once
the daemon in `node/nodelet/` exists, later work outside this release. The lease source waits for the daemon too. Until
then the operator's manifest is the only authority, and nothing reads a lease.

ModelPlugin: spec, check_partition, bind_kernels, load_stage, load_drafter, graph_count, chat_text. What a model gives
the engine, in the verbs of the plugin package: architecture_spec is `spec`, partition_spec is `check_partition`,
state_kinds and block_forward are the stage model's `new_state`, `release_state`, `run` and `prefill`, drafter_adapter
is `load_drafter`, and the tokenizer and chat template are `chat_text`; `bind_kernels` loads the vendored kernels a
stage runs before its layers are built and names each, which the stage reports (QREPORT-1); the capabilities wait for a
model that needs them. Adapters: the DeepSeek V4 plugin and the Qwen3.5 plugin. MODEL-1 to MODEL-3 (the ring lane)
check the stage model and the drafter against DeepSeek's reference within the error margins, PARTITION-1
the refusals, SLOT-1 a state that one session released and the next got, and RENDER-1 and TOKENIZER-1 the chat text.
"""

from collections.abc import Callable, Hashable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Final, Protocol, Self, override

import torch

from pluralis.contracts.chat import ChatRequest
from pluralis.contracts.frame import Dtype
from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.plan import Operation
from pluralis.engine.kernels.binding import KernelBinding


class ClockPort(Protocol):
    """A node reads two clocks, the wall clock for timestamps and the monotonic clock for durations and deadlines."""

    def wall(self) -> datetime:
        """The wall-clock time, timezone-aware, in UTC."""
        ...

    def monotonic_ns(self) -> int:
        """A monotonic reading in nanoseconds that never decreases; only differences of two readings mean anything."""
        ...


class ManifestSource(Protocol):
    """Where a stage reads its epoch manifest from."""

    def read(self) -> EpochManifest:
        """The manifest, decoded by the contracts' decoder, which refuses malformed bytes by name."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class StateDescriptor:
    """One tensor of a session's state on a stage: its name, shape, element type and the value it starts at.

    The stage model names what it needs and the backend allocates it, so the device and the allocator stay behind the
    backend. A name is the layer's own (`layers.3.attn.kv`); `fill` is the value every element holds before the first
    write, `float("-inf")` for a softmax score that must weigh nothing.
    """

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    fill: float


@dataclass(frozen=True, slots=True, kw_only=True)
class ArchitectureSpec:
    """What the engine reads about a model before any weight exists.

    `position_shape` and `position_dtype` describe one position's hidden rows as a frame carries them between stages
    (DeepSeek V4: the four hyper-connection streams, [4, dim] in bf16). `tap_shape` is one position's drafter taps as
    a frame carries them between stages, in `position_dtype`, or None for a model whose frames carry none (MiMo-V2:
    the running sum of DFlash's fused taps, [hidden]). `max_positions` is the context the state is
    sized for; `draft_block_size` is the most drafts one round may carry. `recurrent_state` says that layers keep a
    recurrent state (Qwen3.5's Gated DeltaNet), which a session can restart only from a position whose state its last
    row left, so the state pool holds the stage to the recurrent rule (`state.pool`). `eos_token_ids` are the token ids
    that end a sequence as the model's own configuration names them, empty for a model without a tokenizer's.
    `graph_steps` says that a stage runs its positions through `GraphVariant` steps, so a CUDA stage is built to
    capture them as graphs. `prefill_chunk_tile` is the positions a profile's prefill chunk must be a multiple of, 1
    for a model whose prompt chunks may end anywhere.
    """

    layer_count: int
    vocab_size: int
    max_positions: int
    position_shape: tuple[int, ...]
    position_dtype: Dtype
    tap_shape: tuple[int, ...] | None
    draft_block_size: int
    recurrent_state: bool
    eos_token_ids: tuple[int, ...]
    graph_steps: bool
    prefill_chunk_tile: int


@dataclass(frozen=True, slots=True, kw_only=True, eq=False, weakref_slot=True)
class GraphVariant:
    """An execution variant that the backend may run as CUDA graphs: one fixed step of a stage model, its `family`
    (`decode`) and its `key` within the family (DeepSeek V4: the slot, then each compressing plan's read width and
    compress flag, then the family of a mixture of experts the step runs inside its graph, when it runs one there).

    The backend may capture `fn` the first time it meets the variant and replay that capture at every later call, so
    `fn` takes no arguments, returns None, reads only tensors whose storage outlives the variant, and comes with the
    same variant every time. Inside `fn`, a `forward` with any other variant is an eager call, which a capturing
    backend runs between two graph parts at the capture and at every replay, so its `fn` keeps the same rules and is
    held by its owner for as long as the variant lives. The variant hashes by identity, so two stage models never share
    a graph, and it can be held by a weak reference, so a stage model's graphs can go with it.
    """

    family: str
    key: tuple[int | bool | str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class BoundGraph:
    """One live graph of a backend: its variant's family and key, the CUDA graph parts its capture holds, with the
    eager calls between them, and how long its warm-up and capture took, in microseconds."""

    family: str
    key: tuple[int | bool | str, ...]
    parts: int
    capture_us: int


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamBinding:
    """The stream an operation's frames run on: the priority asked for, the device's greatest for decode and its least
    for prefill, and the priority the stream holds, as the device reports it."""

    operation: Operation
    requested: int
    priority: int


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionReport:
    """What a backend runs, observed when it is asked, never what was configured: its device, whether graphs were asked
    for and their bound, every live graph, every eager family it has run, and each operation's stream."""

    device: str
    graphs_requested: bool
    graph_bound: int
    graphs: tuple[BoundGraph, ...]
    eager: tuple[str, ...]
    streams: tuple[StreamBinding, ...]


class LinkBuffers(Protocol):
    """One side of a link (`pluralis.transport.Outbound` or `Inbound`), whose buffers stay in place while it lives."""

    def buffer_regions(self) -> list[tuple[int, int]]:
        """Every buffer's address and length in bytes, fixed while this side lives."""
        ...


class RowCopies(Protocol):
    """The copies of a frame's hidden rows between a device and the transport's buffers."""

    @property
    def zeroed_send_buffers(self) -> bool:
        """Whether a send buffer is zeroed before a frame is written into it. False only where a test proves that the
        frame's head and `write_rows` write every byte of the frame (COPY-3 on a GPU), since a byte they skipped would
        carry an earlier frame's."""
        ...

    def write_rows(self, rows: torch.Tensor, target: memoryview, offset: int) -> None:
        """Copy the bytes of `rows`, a forward's output on this device, into `target` from byte `offset` on, in
        row-major order, and return once every byte is there. `target` is a send buffer's writable view, which the
        caller holds until this returns, so the transport cannot send the buffer while the copy runs."""
        ...

    def read_rows(self, payload: memoryview, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        """The rows a received frame's `payload` holds, as a tensor of `dtype` and `shape` on this device with memory
        of its own, returned once the bytes are copied, so the caller can let the frame, its buffer and its credit
        go."""
        ...


class Completion(Protocol):
    """A point in a backend's work, taken for a test ring's frame timing record (`frames.timings`)."""

    def wait(self) -> None:
        """Return once every piece of work issued before the point has finished."""
        ...


class SideStreams(Protocol):
    """Where a verify chunk's independent chains run, after the work issued before them or beside it. A chain reads
    what was written before its `spawn` and nothing the work issued after the spawn writes; `join` comes before any
    read of what the chain writes."""

    def spawn(self, chain: str, fn: Callable[[], None]) -> None:
        """Start the named chain, whose writes are visible after `join(chain)`."""
        ...

    def join(self, chain: str) -> None:
        """Order the work issued after this call after the named chain."""
        ...


class SerialPieces(SideStreams):
    """The chains in one stream, in the order written: `spawn` runs a chain at once, `join` is empty."""

    @override
    def spawn(self, chain: str, fn: Callable[[], None]) -> None:
        del chain
        fn()

    @override
    def join(self, chain: str) -> None:
        del chain


SERIAL: Final = SerialPieces()


class ExecutionBackendPort(RowCopies, Protocol):
    """The device a stage computes on: its devices, its allocator, the one call every forward goes through, and the
    copies of a frame's hidden rows between the device and the transport's buffers."""

    def device_group(self) -> tuple[torch.device, ...]:
        """The devices this backend computes on; the first one holds the state."""
        ...

    def alloc(self, descriptor: StateDescriptor) -> torch.Tensor:
        """A tensor of the descriptor's shape and dtype on the backend's device, every element at `fill`."""
        ...

    def forward[**P, R](self, variant: Hashable, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        """Run `fn(*args, **kwargs)` as the forward of execution variant `variant`, without autograd. A
        `GraphVariant` comes with its contract's `fn`; any other variant names a family run eagerly. The CPU adapter
        ignores the variant."""
        ...

    def side_streams(self) -> SideStreams:
        """Where a verify chunk's independent chains run: beside its other kernels on a backend that captures graphs,
        one after another everywhere else, so an eager twin issues the kernels a capture records in one stream."""
        ...

    def pin(self, link: LinkBuffers) -> AbstractContextManager[None]:
        """Make `link`'s buffers ready for the row copies for as long as the returned context is open, which holds
        `link`, so its buffers stay in place until the context closes. On a GPU every buffer is page-locked when the
        context opens, and a buffer the device refuses raises `PinningRefusedError` after the ones locked before it are
        unlocked; the CPU needs nothing. Open it before the link's first frame and close it once no copy can touch the
        link's buffers."""
        ...

    def priority(self, operation: Operation) -> AbstractContextManager[None]:
        """Run the work issued inside the returned context at `operation`'s priority. It runs after the work issued
        before the context opened on the stream then current, and the work issued on that stream after the context
        closed, from any thread, sees its results (STREAM-1). Neither the opening nor the closing waits on the host. On
        a GPU a decode frame's kernels run on a stream of the device's greatest priority and a prompt chunk's on one of
        its least; the CPU runs everything in the order it is issued and needs nothing."""
        ...

    def report(self) -> ExecutionReport:
        """What runs on this backend at this call: the graphs that live, the eager families that ran, and the streams
        with the priorities they hold (GRAPH-2)."""
        ...

    def completion(self) -> Completion:
        """A point after the work issued so far on the calling thread's current stream: on a GPU an event recorded
        there, on the CPU, which has finished that work when this is called, one already passed. Only a stage that
        records frame timings asks for one, after a frame's work."""
        ...

    def annotate(self, name: str) -> AbstractContextManager[None]:
        """A range named `name` around the work issued inside, for a profiler: an NVTX range on a GPU, which with no
        profiler attached costs a call into NVTX's empty stubs, and nothing on the CPU. Only a stage that records
        frame timings opens one."""
        ...


class Reads(StrEnum):
    """The rows of a prompt chunk whose logits the tail reads: none, the chunk's last, or all of them."""

    NONE = "none"
    LAST = "last"
    ALL = "all"

    def rows(self, positions: int) -> int:
        """How many of a chunk's `positions` rows are read, its last ones."""
        match self:
            case Reads.NONE:
                return 0
            case Reads.LAST:
                return 1
            case Reads.ALL:
                return positions


@dataclass(frozen=True, slots=True, kw_only=True)
class StageOutput:
    """What one call of a stage model gives back, a row a position but for the logits.

    `hidden` is the rows the next stage takes, [positions, *position_shape], on every stage but the tail. On the tail,
    `taps` is [positions, tap width], the drafter's input; on every stage of a model with `tap_shape` it is
    [positions, *tap_shape], the taps the next stage takes, and a row's positions before its last `tap_count` are
    computed from a zero sum that nothing reads. `logits` [read rows, vocab] in fp32 holds the rows the
    caller reads in position order: every position of a decode row, and a prompt chunk's last `Reads.rows` positions,
    so a chunk that reads none gives [0, vocab], never None.
    """

    hidden: torch.Tensor | None
    logits: torch.Tensor | None
    taps: torch.Tensor | None

    def read(self, reads: Reads) -> Self:
        """These rows with the logits of the last `reads.rows` positions alone, for a model that computes them all."""
        if self.logits is None:
            return self
        rows = self.logits.size(0)
        return replace(self, logits=self.logits.narrow(0, rows - reads.rows(rows), reads.rows(rows)))


class StageModelPort(Protocol):
    """One stage's layers of a model, with the per-session state those layers read and write."""

    def new_state(self, draft_length: int) -> object:
        """A new session's state, holding the values a fresh one holds, sized so that the rewinds the state pool admits
        for K = `draft_length` never need a copy. The rewinds it admits reach up to K + 1 positions back from the
        furthest position written, or, for a recurrent state, back into the last decode row of up to K + 1 positions.
        It may be a state that an earlier session released, reset to those values (SLOT-1)."""
        ...

    def release_state(self, state: object) -> None:
        """Hand back the state of a session that has ended. The model may give the same tensors to a later session
        after a reset, so the caller never passes `state` to `run` or `prefill` again."""
        ...

    def run(
        self,
        state: object,
        start_position: int,
        token_ids: Sequence[int],
        hidden: torch.Tensor | None,
        *,
        taps: torch.Tensor | None = None,
    ) -> StageOutput:
        """Compute positions `start_position` to `start_position + len(token_ids) - 1` in order, each row from the
        positions at or before it. A stage may run its kernels once over the frame's rows, as production engines do, so
        a row may round by how many positions the frame carries, but no later position
        changes an earlier row at a fixed width.

        `start_position` is also the rewind point. State at and past it is written again, and never restored. `hidden`
        is the previous stage's rows for these positions, or None on the head, which embeds `token_ids`. `taps` is the
        previous stage's taps for the last `taps.size(0)` of these positions, [n, *tap_shape], or None for none; a
        model without `tap_shape` ignores it. Every stage reads `token_ids`, since DeepSeek V4 routes its first layers'
        experts by token id. The inputs are trusted. The frame codec checks token ids, positions and shapes at the
        boundary.
        """
        ...

    def prefill(
        self,
        state: object,
        start_position: int,
        token_ids: Sequence[int],
        hidden: torch.Tensor | None,
        reads: Reads = Reads.ALL,
        *,
        taps: torch.Tensor | None = None,
    ) -> StageOutput:
        """Compute one chunk of a prompt, positions `start_position` onwards, from the inputs `run` takes. A model
        whose layers have a chunk form computes the chunk's positions together through it, so its prefill rows depend
        on where the chunks start and need not equal the decode rows of the same positions. A model without one
        computes them as `run` does. On the tail it gives the logits of the rows `reads` names alone, and may skip the
        output head for the others."""
        ...


class DrafterPort(Protocol):
    """The tail's drafter, which takes the taps and tokens of committed positions and gives one block of drafts a call.

    The caller commits or advances each position once and in order, a prompt chunk's positions in an advance, a commit
    or the two, and a decode round's kept positions in the next commit, and it never rolls the drafter's state back
    after a rejection. A draft reads the taps of the newest `window` committed positions, so the coordinator's plan
    marks a prompt's positions from its length less `window` (`PlanRow.tap_count`), and the caller advances, never
    writes, the positions the plan leaves unmarked, which no draft reads (TAIL-5). Each slot's logits
    then depend only on the read positions' taps and tokens, the anchor and the block's earlier drafts, so a block
    never sees a draft that an earlier round's verifier rejected (MODEL-3 for DSpark, QMODEL-3 for Qwen3.5's MTP
    layer). How an adapter keeps that, and what it writes while it drafts, is the adapter's own, and its module says
    how. Unverified: the tail passes each committed position's own token, since QMODEL-3 commits the tokens itself and
    QRING-1 compares two rings that share the tail. Drafts are the caller's choice, through `propose`, so the sampler
    draws each one at its own address and keeps the law it drew it from. Each draft stays on the drafter's device,
    where the next slot reads it, so a block's slots never wait for the host.
    """

    @property
    def window(self) -> int | None:
        """How many of the newest committed positions a draft reads, or None for a drafter whose drafts read every
        committed position."""
        ...

    def new_state(self) -> object:
        """A fresh session's drafter state, with no position committed."""
        ...

    def commit(self, state: object, start_position: int, taps: torch.Tensor, token_ids: Sequence[int]) -> None:
        """Write the taps [n, tap width] of the committed positions `start_position` onwards, with the n tokens at
        those positions, into the drafter's state. `start_position` is the first position not yet committed, so no
        position is written twice, and a commit that starts anywhere else is refused (DRAFTER-1)."""
        ...

    def advance(self, state: object, start_position: int, count: int) -> None:
        """Count the `count` positions `start_position` onwards as committed without writing them, so the next commit
        or advance starts after them. `start_position` is the first position not yet committed, and an advance that
        starts anywhere else is refused, as a commit is (DRAFTER-1). The tail advances only a drafter whose `window` is
        set, so a drafter whose `window` is None may refuse an advance, as Qwen3.5's MTP layer does."""
        ...

    def draft(
        self,
        state: object,
        anchor_position: int,
        anchor_token: int,
        count: int,
        propose: Callable[[int, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Draft `count` tokens after the anchor, the newest committed token, at `anchor_position`, the first position
        whose tap is not committed. For each slot i below `count`, the drafter's logits for the token at
        `anchor_position + i + 1`, [vocab] in fp32, go to `propose(i, logits)`, whose return is the draft, an int64 []
        tensor on the logits' device, and the drafts come back in slot order as int64 [count] there (MODEL-3,
        QMODEL-3). An anchor anywhere else is refused, and so is an anchor at position 0 before any tap is committed
        (DRAFTER-2)."""
        ...

    def release_state(self, state: object) -> None:
        """Free a state from `new_state` whose session ended; the state is not passed to the drafter again."""
        ...


class PromptRefusedError(ValueError):
    """A request the model's chat template refuses to render, with the template's own fixed message."""


class ChatTextPort(Protocol):
    """A model's chat text, the coordinator's endpoint's way between text and token ids: the model's chat template,
    which renders a request into the prompt's text, and its tokenizer, which turns that text into ids and committed ids
    back into text. RENDER-1 holds each plugin's rendering to its upstream's, and TOKENIZER-1 holds a real model's
    tokenizer to its pinned file."""

    @property
    def reasoning_start_id(self) -> int | None:
        """The id of the token the model writes first to open its reasoning (MiMo-V2's `<think>`), or None when the
        prompt's generation prefix opens it, as V4's and Qwen's do."""
        ...

    @property
    def reasoning_end_id(self) -> int:
        """The id of the token that ends the reasoning (`</think>`)."""
        ...

    def prompt_ids(self, request: ChatRequest) -> tuple[int, ...]:
        """The request rendered by the model's chat template, ending in the generation prefix, then tokenized with no
        special token added, since the template writes its own; `PromptRefusedError` when the template refuses the
        request."""
        ...

    def text(self, token_ids: list[int]) -> str:
        """The text of `token_ids`, special tokens kept."""
        ...


# why: where a pinned checkpoint's folder holds its activation codec's fitted state, beside the weights
CODEC_STATE_FOLDER: Final = "activation-codec"


class ActivationCoder(StrEnum):
    """The entropy coder of a coded frame's symbols: nvCOMP's ANS over their two byte planes, or the table ANS of
    `frames.table_ans` over the int16 symbols themselves, with a table per class of channels, the shared tables or the
    frame's own, whichever codes the frame smaller."""

    NVCOMP = "nvcomp"
    TABLE_ANS = "table_ans"


@dataclass(frozen=True, slots=True, kw_only=True)
class CodecCuts:
    """A model's activation codec (`frames.activation`): at each cut, the layer whose output a frame carries, the
    quantiser step of a prefill frame's rows (`prompt_steps`) and of a decode frame's (`generated_steps`), in units of
    the root of the cut's mean spectrum, and the folder of its fitted state, or None for the checkpoint folder's
    `activation-codec`. A cut without both steps isn't coded. `prompt_steps_with_decode`, when given, are a prefill
    frame's steps on a ring that codes decode frames too, the two tables chosen together, and `prompt_steps` are then
    a prefill-only ring's alone. `shared_embedding` names the checkpoint's tensor that the state's embedding table
    equals bit for bit, so a stage that loads that tensor reads it in place of the state's copy, or None when the two
    differ or nobody has compared them. `coder` is the entropy coder every stage of the model's rings codes the
    symbols with, so both ends of a hop take the same one."""

    prompt_steps: Mapping[int, float]
    generated_steps: Mapping[int, float]
    prompt_steps_with_decode: Mapping[int, float] | None = None
    state_folder: Path | None = None
    shared_embedding: str | None = None
    coder: ActivationCoder = ActivationCoder.NVCOMP


class ModelPlugin(Protocol):
    """What a model gives the engine: its architecture, the partitions it can serve, a stage's layers, the drafter and
    the chat text."""

    def spec(self, model_id: str) -> ArchitectureSpec:
        """The architecture of `model_id`; a model the plugin does not hold is refused."""
        ...

    def check_partition(self, manifest: EpochManifest) -> None:
        """Refuse, by a named reason, a ring the plugin cannot serve, before any layer is built."""
        ...

    def stored_tensors(self, model_id: str, layers: range) -> frozenset[str]:
        """The names, as `model_id`'s checkpoint stores them, of the tensors the stage holding `layers` reads, the last
        stage with its drafter's, so a fetch takes the files that hold them; a model the plugin does not hold is
        refused."""
        ...

    def bind_kernels(self, model_id: str, device: torch.device) -> tuple[KernelBinding, ...]:
        """Load the vendored kernels `model_id`'s layers run on `device` and name each with the configuration it runs;
        a kernel that would run otherwise (another configuration, another arithmetic, another module's code) is refused
        as a `KernelMismatchError` before any layer is built. A device whose operators run fixed torch functions gives
        none."""
        ...

    def load_stage(self, manifest: EpochManifest, stage_index: int, backend: ExecutionBackendPort) -> StageModelPort:
        """The layers of `manifest.stages[stage_index]` with their weights, computing on `backend`."""
        ...

    def load_drafter(self, manifest: EpochManifest, backend: ExecutionBackendPort) -> DrafterPort:
        """The drafter, on the coordinator's stage only; a draft length above its block size is refused."""
        ...

    def graph_count(self, manifest: EpochManifest, stage_index: int) -> int:
        """A capturing backend's bound: the graphs the stage's session slots and drafter hold; 0 if it has none."""
        ...

    def activation_codec(self, model_id: str) -> CodecCuts | None:
        """The activation codec of `model_id`, its state folder resolved where the plugin was given a checkpoint
        folder, or None for a model without a fitted one; a ring that codes its frames refuses either without a state
        folder."""
        ...

    def stage_tensor(self, name: str) -> torch.Tensor:
        """The tensor the checkpoint calls `name` in the stage this plugin loaded last, the one the stage computes
        with, so the stage's activation codec reads its embedding table without a second copy; a tensor the stage
        didn't load from a checkpoint is refused."""
        ...

    def chat_text(self, model_id: str) -> ChatTextPort:
        """The chat text of `model_id`, for the coordinator's endpoint: a real model's tokenizer read from its pinned
        file, refused by name when the file is missing or changed, and a toy's built in code; a model with no tokenizer
        that fits its vocabulary is refused by name."""
        ...
