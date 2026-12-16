"""Qwen3.8-27B's three bf16 stages on one CUDA device, each loaded from the pinned checkpoint and held to the GPU
oracle on its real layers, and the tiny Qwen3.5's checkpoint load and memory on the GPU.

The real stages run only in the gpu lane's checkpoint step (`tools/check gpu --checkpoint-folder=DIR`, the `checkpoint`
marker), DIR holding Qwen/Qwen3.8-27B's files at revision 1d4bf0f2 as `tools/fetch-checkpoint qwen3.8-27b DIR` fetches
them. One module fixture runs a three-stage cut in order on one RTX 4090, each stage's two sides in turn, so only one
copy of a stage's 18.3 to 20.4 GB is ever on the card. The cut is the one a run names with `--stage-cut`, by the first
layer of its body and of its tail, or by default [0, 22), [22, 46), [46, 64); it is one of the four cuts whose
expectations `pluralis.testing.qwen_stage_cuts` works out by hand, the one the first RTX 4090 run measured and the
three that fit eight sessions at 8,192 positions on the card. The plugin's side caps the CUDA caching allocator at the
stage's budget, loads the stage through the plugin's loader and layer code and measures the load's memory. It serves a
prompt of 130 positions in chunks of 64, 64 and 2 and 19 decode positions in frames of every width from 1 to K + 1 = 4,
two of them with rejected drafts, replays the stage's real projection weights through the GEMM, then serves one
sequence to the end of the 8,192-position context; the stage is then freed and the cap lifted. The oracle's side reads
the same stage's tensors from the same files with safetensors' own reader onto the GPU, cuts transformers' model at the
stage over the same kernels (`pluralis.testing.reference.qwen3_5_stage`), runs the committed sequence with the prompt
in the same chunks and every later position alone, keeps the operands its delta rules saw, and is freed. The body and
the tail take the plugin's rows of the stage before, the plugin's side in its frames and the oracle the committed rows,
as a ring hands them on. The tests read the fixture's CPU-side record, so their order does not matter.

QLOAD-1 holds each stage's load to the tensors, files and bytes the index at 1d4bf0f2 gives it, worked out by hand.
QMEM-1 holds the CUDA allocator after the load to the stage's tensors and nothing else and one session's state at 8,192
positions to the memory model, and runs the stage to the end of the context with the allocator capped at the weights,
the state and the excess the card's measured run took for the model, less the bytes in use outside the allocator; the
allocator's peak and those bytes at the end are held to the weights, the state and the card's headroom, that excess and
the drift margin (`pluralis.testing.memory_budget`, `pluralis.engine.plugins.memory`). A measuring run caps at the
excess it names with `--measure-headroom-bytes` instead, and the record keeps each stage's excess for the card's row.
QMODEL-1 holds each stage's committed rows, and on the tail its logits and the MTP's draft logits, to the oracle's, bit
for bit. QKERNEL-1 replays the oracle's delta rule operands and the stage's real projection weights through the
engine's operators on the GPU and on the CPU, within the kernel gate. Every number goes into the JUnit record as a test
suite property. The tiny Qwen3.5's two tests run in every gpu run: its checkpoint, a stage's layers spread over shards,
loads onto the GPU through the page-locked ring bit for bit (QLOAD-1), and the allocator holds after the load exactly
the tensors returned and, for one session, the state the memory model gives (QMEM-1). The helpers repeat the ring
lane's, since a test module of another lane is not importable here.
"""

import gc
import hashlib
import json
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Final

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.checkpoint import (
    Checkpoint,
    CheckpointError,
    CheckpointFault,
    PinnedFile,
    load_tensors,
    weights_digest,
)
from pluralis.engine.plugins.memory import headroom_bytes
from pluralis.engine.plugins.qwen3_5.checkpoint_weights import CheckpointWeights, load_stage_weights
from pluralis.engine.plugins.qwen3_5.checkpoints import INDEX_NAME
from pluralis.engine.plugins.qwen3_5.checkpoints import QWEN38_27B as QWEN38_27B_CHECKPOINT
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B, QWEN38_27B_ID, TINY
from pluralis.engine.plugins.qwen3_5.model import StageModel
from pluralis.engine.plugins.qwen3_5.mtp import MtpDrafter
from pluralis.engine.plugins.qwen3_5.state import row_slots
from pluralis.engine.plugins.qwen3_5.weights import EMBEDDING, FINAL_NORM, OUTPUT_HEAD, SeededWeights, weight_specs
from pluralis.engine.ports import StageOutput
from pluralis.testing.cyclic_garbage import cyclic_garbage
from pluralis.testing.memory_budget import AllocatorCap, allocator_cap, cap_excess_bytes
from pluralis.testing.qwen_kernel_cases import chunk_case, in_slots_case, linear_case
from pluralis.testing.qwen_stage_cuts import CUTS, DEFAULT_CUT, DRAFTER_STATE_BYTES, STAGE_NAMES, HandStage, stage_name
from pluralis.testing.reference import COSINE_MIN, REL_ERR_MAX, first_difference, gate_measures
from pluralis.testing.reference.qwen3_5 import ROW_INVARIANT_GEMM, VLLM_CHUNK, VLLM_RECURRENT
from pluralis.testing.reference.qwen3_5_stage import ReferenceQwen35Stage, RuleCall, StageRun

CUDA: Final = torch.device("cuda", 0)
CPU: Final = torch.device("cpu")
K: Final = 3
CHUNK: Final = 64
LAYERS: Final = "model.language_model.layers."
VISION: Final = "model.visual."
MTP: Final = "mtp."
# why: the bodies the oracle runs on CUDA, vLLM's two delta rules, transformers' convolution update and every
# projection through the row-invariant GEMM
CUDA_BODIES: Final = frozenset({VLLM_CHUNK, VLLM_RECURRENT, "torch_causal_conv1d_update", ROW_INVARIANT_GEMM})
# why: the CUDA caching allocator's count of the bytes the code asked for, which its blocks round up and, for a large
# tensor, can hold a whole segment's tail beside, so the exact checks read it and not the allocated bytes
REQUESTED: Final = "requested_bytes.all.current"


@dataclass(frozen=True, slots=True, kw_only=True)
class Frame:
    """One call of a stage: its first position, its tokens, how many of its rows are committed (the rest carry drafts
    the round rejected), and whether it is a prompt chunk."""

    start: int
    tokens: tuple[int, ...]
    kept: int
    prefill: bool


SEQUENCE: Final = tuple(
    torch.randint(0, QWEN38_27B.vocab_size, (160,), generator=torch.Generator().manual_seed(13)).tolist()
)
PROMPT_CHUNKS: Final = (CHUNK, CHUNK, 2)
PROMPT: Final = sum(PROMPT_CHUNKS)


def schedule() -> tuple[tuple[Frame, ...], int]:
    """The prompt in chunks of 64, 64 and 2, then decode frames of 1, 2, 3 and 4 positions, a frame of 4 whose last
    two drafts are rejected, frames of 1 and 3, a frame of 4 whose three drafts are rejected and a frame of 2; a
    rejected draft's token is another than the committed one. It returns the frames and the committed count, 149."""
    frames: list[Frame] = []
    start = 0
    for count in PROMPT_CHUNKS:
        frames.append(Frame(start=start, tokens=SEQUENCE[start : start + count], kept=count, prefill=True))
        start += count
    for width, kept in ((1, 1), (2, 2), (3, 3), (4, 4), (4, 2), (1, 1), (3, 3), (4, 1), (2, 2)):
        tokens = tuple(
            SEQUENCE[p] if p < start + kept else (SEQUENCE[p] + 97) % QWEN38_27B.vocab_size
            for p in range(start, start + width)
        )
        frames.append(Frame(start=start, tokens=tokens, kept=kept, prefill=False))
        start += kept
    return tuple(frames), start


FRAMES, COMMITTED = schedule()
# why: the MTP drafts its block anchored at the last committed position
ANCHOR: Final = COMMITTED - 1
# units: positions, the served context, and a long prompt that leaves one frame of K + 1 positions at its end
CONTEXT: Final = QWEN38_27B.max_positions
LONG_PROMPT: Final = CONTEXT - K - 1
LONG_SEQUENCE: Final = tuple(
    torch.randint(0, QWEN38_27B.vocab_size, (CONTEXT,), generator=torch.Generator().manual_seed(14)).tolist()
)


def requested() -> int:
    """The bytes of every live tensor on the GPU as the code asked for them, before the allocator rounds them. It
    initialises CUDA first, since `memory_stats` returns no counts until then and a test may be the first in its
    process to touch the GPU."""
    torch.cuda.init()
    return int(torch.cuda.memory_stats(CUDA)[REQUESTED])


def layer_of(name: str) -> int | None:
    """The layer a checkpoint tensor belongs to, None for one outside the layers."""
    return int(name.removeprefix(LAYERS).split(".")[0]) if name.startswith(LAYERS) else None


class DeviceFileWeights:
    """The tensors `names` of a checkpoint folder as safetensors' own reader gives them onto `device`, from the file
    the index, parsed by `json`, names for each; the oracle's way into the checkpoint, apart from the plugin's
    loader."""

    def __init__(self, folder: Path, names: frozenset[str], device: torch.device) -> None:
        weight_map: dict[str, str] = json.loads((folder / INDEX_NAME).read_text())["weight_map"]
        self._tensors: dict[str, Tensor] = {}
        for shard in sorted({weight_map[name] for name in names}):
            with safe_open(folder / shard, framework="pt", device=str(device)) as reader:
                for name in sorted(name for name in names if weight_map[name] == shard):
                    self._tensors[name] = reader.get_tensor(name)

    def names(self) -> tuple[str, ...]:
        return tuple(self._tensors)

    def tensor(self, name: str) -> Tensor:
        return self._tensors[name]


def oracle_names(folder: Path, layers: range, layer_count: int) -> frozenset[str]:
    """By hand from the model's layout, the tensors a stage oracle of `layers` holds: its layers', the embedding on
    the head and on the tail, and on the tail the final norm, the output head and the MTP layer's."""
    tail = layers.stop == layer_count
    weight_map: dict[str, str] = json.loads((folder / INDEX_NAME).read_text())["weight_map"]
    held = set[str]()
    for name in weight_map:
        layer = layer_of(name)
        if layer is not None:
            if layer in layers:
                held.add(name)
        elif not name.startswith(VISION) and ((name == EMBEDDING and layers.start == 0) or tail):
            held.add(name)
    return frozenset(held)


@dataclass(frozen=True, slots=True, kw_only=True)
class GateCase:
    """One kernel gate case's measures: exactness by raw bits, the largest relative error and the smallest cosine
    over its outputs, and the shapes it ran at."""

    exact: bool
    rel_err: float
    cosine: float
    shapes: str


def gate(actual: Sequence[Tensor], expected: Sequence[Tensor], shapes: str) -> GateCase:
    """The kernel gate's measures over a call's outputs on the GPU against the CPU's."""
    measured = [gate_measures(got.cpu(), want) for got, want in zip(actual, expected, strict=True)]
    return GateCase(
        exact=all(each[0] for each in measured),
        rel_err=max(each[1] for each in measured),
        cosine=min(each[2] for each in measured),
        shapes=shapes,
    )


@dataclass(slots=True, kw_only=True)
class StageRecord:
    """What one stage's turn measured, on the CPU, beside what the stage holds by hand: the load's tensor names and
    report, the allocator's cap and the memory the stage took under it, the plugin's committed rows and logits and
    draft logits, the oracle's, and the kernel gate's cases."""

    hand: HandStage
    names: frozenset[str] = frozenset()
    report: dict[str, int | str] = field(default_factory=dict[str, int | str])
    tensor_nbytes: list[int] = field(default_factory=list[int])
    cap: AllocatorCap | None = None
    memory: dict[str, int] = field(default_factory=dict[str, int])
    rows: Tensor | None = None
    logits: Tensor | None = None
    drafts: Tensor | None = None
    oracle: StageRun | None = None
    gates: dict[str, GateCase] = field(default_factory=dict[str, GateCase])


@dataclass(slots=True, kw_only=True)
class Handoff:
    """The plugin's rows of a stage for the stage after it: each frame's rows as the stage sent them, the committed
    rows in order, and the long sequence's rows."""

    frames: list[Tensor]
    committed: Tensor
    long: Tensor


def frame_rows(output: StageOutput) -> Tensor:
    """A frame's rows the stage sends on, its hidden rows before the tail and its taps on the tail."""
    rows = output.hidden if output.hidden is not None else output.taps
    assert rows is not None
    return rows


def free_cuda() -> None:
    """Drop every unreferenced tensor, wait for the GPU, and hand the device's and the page-locked host's cached blocks
    back, so the next stage, or a count of what the GPU and the page-locked pool hold, starts clean. The host allocator
    counts a page-locked block freed after a non-blocking copy to or from it as in use until it processes the event the
    free records on the copy's stream, which it does only at its next allocation or when its cache is emptied, and then
    only once the copy has finished, hence the wait first; without the two, a count taken here includes blocks an
    earlier test freed."""
    gc.collect()
    torch.cuda.synchronize(CUDA)
    torch.cuda.empty_cache()
    torch.accelerator.empty_host_cache()


def plugin_side(
    folder: Path,
    backend: CudaBackend,
    layers: range,
    stage_bytes: int,
    excess_bytes: int,
    before: Handoff | None,
    record: StageRecord,
) -> Handoff:
    """The stage's load, its rows over the schedule and the long sequence, and the GEMM gate on its real weights, all
    measured into `record`, with the caching allocator capped from before the load at the stage's `stage_bytes` and
    `excess_bytes` less the bytes in use outside the allocator; the stage is freed and the cap lifted before it returns
    its rows for the stage after it."""
    tail = layers.stop == QWEN38_27B.num_hidden_layers
    free_cuda()
    free, total = torch.cuda.mem_get_info(CUDA)
    context = total - free - torch.cuda.memory_reserved(CUDA)
    record.cap = allocator_cap(
        budget_bytes=stage_bytes + headroom_bytes(excess_bytes),
        stage_bytes=stage_bytes,
        context_bytes=context,
        total_bytes=total,
    )
    record.memory |= {"context": context, "device_total": total}
    torch.cuda.set_per_process_memory_fraction(record.cap.fraction, CUDA)
    torch.cuda.reset_peak_memory_stats(CUDA)
    baseline, allocated = requested(), torch.cuda.memory_allocated(CUDA)
    weights = load_stage_weights(QWEN38_27B, QWEN38_27B_CHECKPOINT, folder, layers, drafter=tail, device=CUDA)
    torch.cuda.synchronize(CUDA)
    record.memory["after_load"] = requested() - baseline
    record.memory["after_load_allocated"] = torch.cuda.memory_allocated(CUDA) - allocated
    record.names = frozenset(weights.names())
    record.tensor_nbytes = [weights.tensor(name).nbytes for name in weights.names()]
    report = weights.report
    record.report = {
        "file_count": report.file_count,
        "byte_count": report.byte_count,
        "load_ns": report.load_ns,
        "read_ns": report.read_ns,
        "hash_ns": report.hash_ns,
        "read_wait_ns": report.read_wait_ns,
        "copy_ns": report.copy_ns,
        "planned_files_at_once": report.planned_files_at_once,
        "files_at_once": report.files_at_once,
        "usable_cpus": report.usable_cpus,
        "weights_digest": report.weights_digest,
    }
    model = StageModel(QWEN38_27B, layers.start, layers.stop, weights, backend)
    drafter = MtpDrafter(QWEN38_27B, weights, backend) if tail else None
    handoff = serve_schedule(model, drafter, before, record)
    record.gates |= gemm_gates(weights, layers, handoff, before)
    handoff.long = serve_long_sequence(model, drafter, before, record)
    del model, drafter, weights
    free_cuda()
    # why: the oracle's side runs transformers' model on the stage, which the plugin's budget does not cover
    torch.cuda.set_per_process_memory_fraction(1.0, CUDA)
    return handoff


def serve_schedule(
    model: StageModel, drafter: MtpDrafter | None, before: Handoff | None, record: StageRecord
) -> Handoff:
    """The schedule's frames through the stage, each frame's input the rows the stage before sent for it; the kept
    rows make the committed rows, and on the tail the drafter drafts its block at ANCHOR from the committed taps."""
    state = model.new_state(K)
    frames: list[Tensor] = []
    committed: list[Tensor] = []
    logits: list[Tensor] = []
    for index, frame in enumerate(FRAMES):
        hidden = None if before is None else before.frames[index].to(CUDA)
        output = (model.prefill if frame.prefill else model.run)(state, frame.start, frame.tokens, hidden)
        rows = frame_rows(output)
        frames.append(rows.cpu())
        committed.append(rows[: frame.kept].cpu())
        if output.logits is not None:
            logits.append(output.logits[: frame.kept].cpu())
    record.rows = torch.cat(committed)
    if drafter is not None:
        record.logits = torch.cat(logits)
        record.drafts = drafted(drafter, record.rows)
    del state
    return Handoff(frames=frames, committed=torch.cat(committed), long=torch.empty(0))


def drafted(drafter: MtpDrafter, taps: Tensor) -> Tensor:
    """The logits each slot of the block anchored at ANCHOR hands `propose`, [K, vocab] in fp32 on the CPU, after
    every committed tap before the anchor; each draft is its slot's argmax, as the oracle drafts."""
    state = drafter.new_state()
    drafter.commit(state, 0, taps[:ANCHOR].to(CUDA), SEQUENCE[:ANCHOR])
    seen: list[Tensor] = []

    def propose(slot: int, logits: Tensor) -> Tensor:
        del slot
        seen.append(logits.cpu())
        return logits.argmax()

    drafter.draft(state, ANCHOR, SEQUENCE[ANCHOR], K, propose)
    return torch.stack(seen)


def greedy(slot: int, logits: Tensor) -> Tensor:
    """A slot's draft, its logits' argmax, as the oracle drafts."""
    del slot
    return logits.argmax()


def serve_long_sequence(
    model: StageModel, drafter: MtpDrafter | None, before: Handoff | None, record: StageRecord
) -> Tensor:
    """One session at the served context as serving holds it: its state's bytes, and on the tail its drafter's, then
    a prompt to K + 1 positions short of the context in 64-position chunks and one round at the context's end, the
    frame of K + 1 to it. On the tail the drafter's state lives through the whole sequence, as it does until a session
    is released: it commits each frame's taps, and drafts its block at the round's anchor before the frame verifies it,
    near the context's limit. It records the allocator's allocated and reserved bytes, their peaks over the stage's
    whole turn, its load and its schedule included, and the bytes in use outside the allocator at the sequence's end,
    and returns every position's rows for the stage after it."""
    free_cuda()
    start_bytes = requested()
    state = model.new_state(K)
    record.memory["state"] = requested() - start_bytes
    drafter_state = None if drafter is None else drafter.new_state()
    if drafter is not None:
        record.memory["drafter_state"] = requested() - start_bytes - record.memory["state"]
    held = torch.cuda.memory_allocated(CUDA)
    rows: list[Tensor] = []
    calls = [(start, CHUNK, True) for start in range(0, LONG_PROMPT, CHUNK)]
    calls[-1] = (calls[-1][0], LONG_PROMPT - calls[-1][0], True)
    calls.append((LONG_PROMPT, K + 1, False))
    for start, count, prefill in calls:
        tokens = LONG_SEQUENCE[start : start + count]
        hidden = None if before is None else before.long[start : start + count].to(CUDA)
        if drafter is not None and not prefill:
            drafter.draft(drafter_state, start, tokens[0], K, greedy)
        output = (model.prefill if prefill else model.run)(state, start, tokens, hidden)
        taps = frame_rows(output)
        if drafter is not None:
            drafter.commit(drafter_state, start, taps, tokens)
        rows.append(taps.cpu())
    torch.cuda.synchronize(CUDA)
    free, total = torch.cuda.mem_get_info(CUDA)
    reserved = torch.cuda.memory_reserved(CUDA)
    record.memory |= {
        "held": held,
        "allocated": torch.cuda.memory_allocated(CUDA),
        "peak_allocated": torch.cuda.max_memory_allocated(CUDA),
        "reserved": reserved,
        "peak_reserved": torch.cuda.max_memory_reserved(CUDA),
        "context_end": total - free - reserved,
    }
    del state, drafter_state
    return torch.cat(rows)


def gemm_gates(
    weights: CheckpointWeights, layers: range, handoff: Handoff, before: Handoff | None
) -> dict[str, GateCase]:
    """The GEMM on each distinct projection shape of the stage's real weights, the first layer of each kind and on the
    tail the output head and the MTP's projection, over K + 1 rows: the stage's own input rows where the weight takes
    the model's width, and seeded rows elsewhere; on the GPU against the CPU's product."""
    first_linear = next(layer for layer in layers if QWEN38_27B.layer_types[layer] == "linear_attention")
    first_full = next(layer for layer in layers if QWEN38_27B.layer_types[layer] == "full_attention")
    chosen = {
        f"{LAYERS}{first_linear}.linear_attn.{name}.weight"
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "out_proj")
    }
    chosen |= {f"{LAYERS}{first_full}.self_attn.{name}.weight" for name in ("q_proj", "k_proj", "o_proj")}
    chosen |= {f"{LAYERS}{first_linear}.mlp.{name}.weight" for name in ("gate_proj", "down_proj")}
    if layers.stop == QWEN38_27B.num_hidden_layers:
        chosen |= {OUTPUT_HEAD, f"{MTP}fc.weight"}
    first = SEQUENCE[: K + 1]
    hidden = weights.tensor(EMBEDDING)[list(first)].cpu() if before is None else before.committed[: K + 1]
    del handoff
    generator = torch.Generator().manual_seed(15)
    gates: dict[str, GateCase] = {}
    for name in sorted(chosen):
        weight = weights.tensor(name)
        outputs, width = weight.shape
        rows = (
            hidden.view(1, K + 1, width)
            if width == QWEN38_27B.hidden_size
            else torch.randn(1, K + 1, width, generator=generator).bfloat16()
        )
        case = linear_case(width, outputs, K + 1)
        expected = case.call((rows, weight.cpu()))
        actual = case.call((rows.to(CUDA), weight))
        gates[f"gemm-{name}"] = gate(actual, expected, f"{outputs}x{width} rows {K + 1}")
    return gates


def rule_gates(calls: Mapping[str, RuleCall]) -> dict[str, GateCase]:
    """The engine's delta rule operators on the operands the oracle's layers handed its delta rules on the real stage,
    on the GPU against the CPU: each chunk call through the chunk kernels, and the recurrent call through the recurrent
    kernel writing its slots, its start state in the slot of the position before its row."""
    gates: dict[str, GateCase] = {}
    for name, call in sorted(calls.items()):
        heads, rows = call.query.shape[2], call.query.shape[1]
        if name.startswith("recurrent"):
            indices = row_slots(PROMPT, K, CPU)
            slots = torch.zeros(K + 2, 1, heads, call.query.shape[3], call.value.shape[3])
            assert call.initial is not None
            slots[int(indices[-1])] = call.initial
            case = in_slots_case(heads, rows)
            operands = (call.query, call.key, call.value, call.g, call.beta, slots, indices)
        else:
            case = chunk_case(heads, rows, after_a_state=call.initial is not None)
            initial = () if call.initial is None else (call.initial,)
            operands = (call.query, call.key, call.value, call.g, call.beta, *initial)
        expected = case.call(case.place(operands, CPU))
        actual = case.call(case.place(operands, CUDA))
        gates[f"rule-{name}"] = gate(actual, expected, f"heads {heads} rows {rows}")
    return gates


def oracle_side(folder: Path, layers: range, before: Handoff | None, record: StageRecord) -> None:
    """The stage's oracle on the same files read by safetensors onto the GPU, over the committed sequence, its run kept
    on the CPU in `record` and its delta rules' operands replayed through the kernel gate; the oracle is freed."""
    free_cuda()
    weights = DeviceFileWeights(folder, oracle_names(folder, layers, QWEN38_27B.num_hidden_layers), CUDA)
    oracle = ReferenceQwen35Stage(QWEN38_27B, weights, layers, device=CUDA)
    hidden = None if before is None else before.committed
    run = oracle.run(
        SEQUENCE[:COMMITTED],
        hidden=hidden,
        prompt_chunks=PROMPT_CHUNKS,
        anchors=(ANCHOR,),
        draft_length=K,
        capture=True,
    )
    record.oracle = replace(
        run,
        rows=run.rows.cpu(),
        logits=None if run.logits is None else run.logits.cpu(),
        taps=None if run.taps is None else run.taps.cpu(),
        drafts={anchor: block.cpu() for anchor, block in run.drafts.items()},
    )
    del oracle, weights, run
    free_cuda()
    record.gates |= rule_gates(record.oracle.rule_calls)


@pytest.fixture(scope="module")
def stages(
    checkpoint_folder: Path, stage_cut: tuple[int, ...] | None, measure_headroom_bytes: int | None
) -> list[StageRecord]:
    """Each stage of the cut the run names, or of the default cut, in order, the plugin's side and then the oracle's,
    the body and the tail taking the plugin's rows of the stage before; each stage computes on a backend of its own, as
    each stage process does, and is capped at the excess a measuring run names or else the excess the device's card
    took for Qwen3.8-27B in its measured run. A cut without expectations worked out by hand is a usage error, and a
    card no run measured, outside a measuring run, is refused by name before any stage loads."""
    cut = DEFAULT_CUT if stage_cut is None else stage_cut
    if cut not in CUTS:
        message = f"--stage-cut={','.join(map(str, cut))} is none of Qwen3.8-27B's cuts {sorted(CUTS)}"
        raise pytest.UsageError(message)
    excess = cap_excess_bytes(torch.cuda.get_device_name(CUDA), QWEN38_27B_ID, measuring=measure_headroom_bytes)
    records: list[StageRecord] = []
    before: Handoff | None = None
    for hand in CUTS[cut]:
        record = StageRecord(hand=hand)
        backend = CudaBackend(CUDA, graphs=False, graph_bound=0)
        handoff = plugin_side(checkpoint_folder, backend, hand.layers, hand.budget_bytes, excess, before, record)
        oracle_side(checkpoint_folder, hand.layers, before, record)
        records.append(record)
        before = handoff
    return records


def stage_id(record: StageRecord, index: int) -> str:
    """A stage's name in the JUnit record, with its layers, as `the-head-0-to-21` (`qwen_stage_cuts.stage_name`)."""
    return stage_name(index, record.hand.layers)


@pytest.mark.checkpoint(QWEN38_27B_ID)
@pytest.mark.assertion("QLOAD-1")
@pytest.mark.parametrize("index", range(3), ids=STAGE_NAMES)
def test_each_real_stage_loads_exactly_its_tensors_from_the_shards_its_index_names(
    stages: list[StageRecord], record_testsuite_property: Callable[[str, object], None], index: int
):
    """Each stage of Qwen3.8-27B's cut holds exactly its layers' tensors, the head's embedding and the tail's final
    norm, output head, MTP layer and embedding, 294, 318 and 255 by hand at the default cut, read from exactly the
    shards worked out by hand from the index for them, the shards' bytes and weights digest those of the pinned files,
    every shard's SHA-256 checked. A stage that served a neighbour's layer from a shard the two share, the vision
    encoder's tensors, or a shard of none of its tensors fails."""
    record = stages[index]
    files = [QWEN38_27B_CHECKPOINT.shard(name) for name in sorted(record.hand.files)]
    held_layers = {layer for name in record.names if (layer := layer_of(name)) is not None}
    outside = {name for name in record.names if layer_of(name) is None and not name.startswith(MTP)}
    expected_outside = [{EMBEDDING}, set[str](), {EMBEDDING, FINAL_NORM, OUTPUT_HEAD}][index]
    record_testsuite_property(f"qload-1[{stage_id(record, index)}]", json.dumps(record.report))
    assert (len(record.names), held_layers, outside) == (
        record.hand.tensors,
        set(record.hand.layers),
        expected_outside,
    )
    assert (record.report["file_count"], record.report["byte_count"], record.report["weights_digest"]) == (
        len(files),
        sum(file.size_bytes for file in files),
        weights_digest(files),
    )


@pytest.mark.checkpoint(QWEN38_27B_ID)
@pytest.mark.assertion("QMEM-1")
@pytest.mark.parametrize("index", range(3), ids=STAGE_NAMES)
def test_each_real_stage_takes_the_memory_the_memory_model_gives_it(
    stages: list[StageRecord], record_testsuite_property: Callable[[str, object], None], index: int
):
    """Each stage's load leaves on the GPU its tensors and nothing else, 19.30, 18.26 and 19.62 GB worked out by hand
    at the default cut, as the allocator counts the bytes asked for; one session at 8,192 positions takes the state the
    memory model gives, by hand from the layers' slots, windows and caches, and on the tail its drafter's cache too;
    and the stage ran its sequence to the end of the context with the caching allocator capped from before the load at
    those bytes and the excess its card's measured run took, less the bytes in use outside the allocator, so its
    weights, its state, the CUDA context and every block the allocator held, fragmentation included, fit what a card of
    exactly that memory gives. A skipped tensor copied to the GPU, slots kept per position where they belong per round,
    a cache in fp32, or a workspace or fragmentation past the excess runs out of memory under the cap, which fails the
    module's fixture, before a ring rents three cards for it; a run left uncapped reserves past the cap. The cap is
    set from the bytes outside the allocator before the load, and those grow as kernels load while the allocator's
    cache fills the cap, so the allocator's peak and those bytes at the sequence's end are held together to the
    stage's bytes and the card's headroom, the excess and the drift margin. The record keeps what the stage took past
    its own bytes, the excess a new row of the measured table takes from a measuring run. It qualifies one session at
    the cut, not the simultaneously resident sessions the memory model fits on a card."""
    record = stages[index]
    memory, cap = record.memory, record.cap
    assert cap is not None
    took = memory["peak_reserved"] + memory["context_end"] - record.hand.budget_bytes
    measured = {"cap": cap.allowed_bytes, "fraction": cap.fraction, "budget": cap.budget_bytes, "excess": took}
    record_testsuite_property(f"qmem-1[{stage_id(record, index)}]", json.dumps(memory | measured))
    assert sum(record.tensor_nbytes) == record.hand.tensor_bytes
    assert memory["after_load"] == sum(record.tensor_nbytes)
    assert memory["state"] == record.hand.state_bytes
    assert {key: memory[key] for key in memory if key == "drafter_state"} == (
        {"drafter_state": DRAFTER_STATE_BYTES} if record.hand.tail else {}
    )
    assert memory["peak_reserved"] <= cap.allowed_bytes
    assert memory["peak_reserved"] + memory["context_end"] <= cap.budget_bytes


@pytest.mark.checkpoint(QWEN38_27B_ID)
@pytest.mark.assertion("QMODEL-1")
@pytest.mark.parametrize("index", range(3), ids=STAGE_NAMES)
def test_each_real_stage_on_the_gpu_equals_the_oracle_on_its_real_layers_bit_for_bit(
    stages: list[StageRecord], index: int
):
    """Each real stage's committed rows, over a prompt in chunks of 64, 64 and 2 and decode frames of every width from
    1 to 4 with rejections at draft indices 1 and 0, equal the rows of transformers' model cut at that stage on the
    same files and kernels, decoding the committed sequence one position at a time, bit for bit; on the tail its logits
    and the MTP drafter's block do too, and the oracle ran exactly the device's kernel bodies. A layout rule the tiny
    model never exercised (48 value heads over 16 key heads, width 5,120, a slot chosen one off after a rejection at
    the real head count) changes a row's bits."""
    record = stages[index]
    oracle = record.oracle
    assert oracle is not None
    assert record.rows is not None
    if oracle.logits is None:
        assert first_difference(record.rows, oracle.rows) is None
    else:
        assert record.logits is not None
        assert record.drafts is not None
        assert oracle.taps is not None
        assert first_difference(record.logits, oracle.logits) is None
        assert first_difference(record.rows, oracle.taps) is None
        assert first_difference(record.drafts, oracle.drafts[ANCHOR]) is None
    assert oracle.kernels == CUDA_BODIES


@pytest.mark.checkpoint(QWEN38_27B_ID)
@pytest.mark.assertion("QKERNEL-1")
@pytest.mark.parametrize("index", range(3), ids=STAGE_NAMES)
def test_each_real_stages_kernels_on_its_real_tensors_pass_the_kernel_gate(
    stages: list[StageRecord], record_testsuite_property: Callable[[str, object], None], index: int
):
    """The engine's delta rule kernels on the operands the stage's own layers handed them, a 64-position chunk from
    zeros and after a state, a 2-position chunk and one decode position into its slot, and the GEMM on each distinct
    projection of the stage's real weights agree on the GPU with the CPU within a relative error of 0.02 and a cosine
    of 0.9999. A kernel right on random operands and wrong on real gates or real weights fails."""
    gates = stages[index].gates
    record_testsuite_property(
        f"qkernel-1[{stage_id(stages[index], index)}]",
        json.dumps({name: asdict(case) for name, case in gates.items()}),
    )
    assert {name for name in gates if name.startswith("rule-")} == {
        "rule-chunk-64-from-zeros",
        "rule-chunk-64-after-a-state",
        "rule-chunk-2-after-a-state",
        "rule-recurrent-1",
    }
    assert [name for name, case in gates.items() if case.rel_err > REL_ERR_MAX or case.cosine < COSINE_MIN] == []


# why: the tiny Qwen3.5's checkpoint for every gpu run, drawn from another seed than its configuration's, in three
# shards, so a stage of layers 2 to 5 takes its tensors from two of them and skips the rest of each
TINY_SHARDS: Final = tuple(f"model-{index:05d}-of-00003.safetensors" for index in (1, 2, 3))
TINY_STAGE: Final = range(2, 6)
# units: bytes, a chunk small enough that each shard cycles the loader's two page-locked buffers many times
TINY_CHUNK_BYTES: Final = 4096


def tiny_shard_of(name: str) -> str:
    """Layers 0 to 3 and the vision encoder's stand-in in the first shard, layers 4 to 7 and the embedding in the
    second, and the rest in the third."""
    layer = layer_of(name)
    if name.startswith(VISION) or (layer is not None and layer < 4):
        return TINY_SHARDS[0]
    if name == EMBEDDING or layer is not None:
        return TINY_SHARDS[1]
    return TINY_SHARDS[2]


def pinned(path: Path) -> PinnedFile:
    data = path.read_bytes()
    return PinnedFile(name=path.name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Checkpoint]:
    """The tiny Qwen3.5's weights from another seed and a vision stand-in, written by safetensors' own writer in the
    layout above, with an index and every file pinned."""
    folder = tmp_path_factory.mktemp("tiny-checkpoint")
    weights = SeededWeights(replace(TINY, weight_seed=TINY.weight_seed + 1))
    tensors = {name: weights.tensor(name) for name in weight_specs(TINY)}
    tensors[f"{VISION}patch_embed.proj.weight"] = torch.full((8, 3, 2, 2), 0.25, dtype=torch.bfloat16)
    files: dict[str, dict[str, Tensor]] = {shard: {} for shard in TINY_SHARDS}
    for name, tensor in tensors.items():
        files[tiny_shard_of(name)][name] = tensor.contiguous()
    for shard, held in files.items():
        save_file(held, folder / shard)
    weight_map = {name: tiny_shard_of(name) for name in tensors}
    (folder / INDEX_NAME).write_text(json.dumps({"metadata": {"total_size": 1.0}, "weight_map": weight_map}) + "\n")
    return folder, Checkpoint(
        repo="test/qwen3.8-tiny",
        revision="0" * 40,
        index=pinned(folder / INDEX_NAME),
        shards=tuple(pinned(folder / shard) for shard in TINY_SHARDS),
    )


@pytest.mark.assertion("QLOAD-1")
@pytest.mark.assertion("LOAD-12")
def test_a_stage_loads_onto_the_gpu_through_the_page_locked_ring_bit_for_bit(
    tiny_checkpoint: tuple[Path, Checkpoint],
):
    """A stage of the tiny Qwen3.5's layers 2 to 5, whose tensors sit in two shards beside tensors it skips,
    loads onto the GPU with both shards read at once, each through its own two page-locked buffers in 4 KiB chunks,
    every tensor bit for bit as safetensors reads it from its file. A copy to the GPU that returned before its bytes
    left a buffer the next read then overwrote, a chunk's offset taken from the wrong buffer, or two copies on the
    device's stream crossing between the shards' buffers, corrupts a tensor the CPU lanes, which copy on the host,
    never see."""
    folder, checkpoint = tiny_checkpoint
    loaded = load_stage_weights(
        TINY, checkpoint, folder, TINY_STAGE, drafter=False, device=CUDA, chunk_bytes=TINY_CHUNK_BYTES, files_at_once=2
    )
    weight_map: dict[str, str] = json.loads((folder / INDEX_NAME).read_text())["weight_map"]
    differ: list[str] = []
    for name in loaded.names():
        with safe_open(folder / weight_map[name], framework="pt") as reader:
            if first_difference(loaded.tensor(name).cpu(), reader.get_tensor(name)) is not None:
                differ.append(name)
    # why: by hand, layers 2, 4 and 5 are Gated DeltaNet layers of 14 tensors and layer 3 an attention layer of 11
    assert (len(loaded.names()), differ, loaded.report.files_at_once) == (3 * 14 + 11, [], 2)


# why: a file whose one tensor fills a whole 64 MiB chunk, and another whose tensor fits in the allocator's smallest
# segment, so a cap between them refuses only the larger, whichever file allocates first
LARGE_BYTES: Final = 64 * 2**20
SMALL_BYTES: Final = 1024
ACTIVE_PINNED: Final = "active_bytes.current"


@pytest.fixture
def two_files(tmp_path: Path) -> Iterator[tuple[Path, PinnedFile, PinnedFile]]:
    """A small and a large file written by safetensors' own writer and pinned, with the allocator's cap lifted once the
    test ends. One device allocation too large for the card runs first: torch's first out-of-memory error in a
    process starts NVML for its message, which opens the driver's descriptors for good, so the test's own count of
    descriptors never takes them for the loader's. Then a live block is held beside a free block larger than the large
    file in one reserved segment, which the caching allocator can hand the large file's tensor without reserving more,
    as an earlier test's cached tensor or a thread's cuBLAS workspace leaves one: a 192 MiB segment freed whole and
    32 MiB of it taken again. Last, a page-locked buffer is freed right after a non-blocking copy from it, which leaves
    a block counted as in use until its event on the copy's stream is processed, as an earlier test in the process can,
    so every case starts its count with such a block to settle."""
    with pytest.raises(torch.OutOfMemoryError, match="CUDA out of memory"):
        torch.empty(2 * torch.cuda.get_device_properties(CUDA).total_memory, dtype=torch.uint8, device=CUDA)
    save_file({"small": torch.zeros(SMALL_BYTES, dtype=torch.uint8)}, tmp_path / "model-00001-of-00002.safetensors")
    save_file({"large": torch.ones(LARGE_BYTES, dtype=torch.uint8)}, tmp_path / "model-00002-of-00002.safetensors")
    free_cuda()
    torch.empty(3 * LARGE_BYTES, dtype=torch.uint8, device=CUDA)
    held = torch.empty(LARGE_BYTES // 2, dtype=torch.uint8, device=CUDA)
    torch.ones(1, dtype=torch.uint8, pin_memory=True).to(CUDA, non_blocking=True)
    yield (
        tmp_path,
        pinned(tmp_path / "model-00001-of-00002.safetensors"),
        pinned(tmp_path / "model-00002-of-00002.safetensors"),
    )
    del held
    torch.cuda.set_per_process_memory_fraction(1.0, CUDA)


def flip_last_byte(path: Path) -> list[Tensor]:
    """Flip the large file's last byte, which is its tensor's, after the file was pinned; nothing to hold."""
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))
    return []


def leave_no_room(path: Path) -> list[Tensor]:
    """Leave the device no room for the large file's one tensor and room for the small file's. With new reservations
    capped at what the allocator holds, fillers of the large tensor's bytes take every free block that could hold it
    until the allocator refuses one, since a free block beside a live one in a reserved segment, which `empty_cache`
    cannot hand back, would take the tensor without a reservation; then the cap rises by half the large file's bytes.
    The fillers are returned, for the case to hold until its counts are taken."""
    free_cuda()
    _, total = torch.cuda.mem_get_info(CUDA)
    torch.cuda.set_per_process_memory_fraction(torch.cuda.memory_reserved(CUDA) / total, CUDA)
    fillers: list[Tensor] = []
    # why: a free block serves only its own stream, and the loader's workers allocate on the default one
    with torch.cuda.stream(torch.cuda.default_stream(CUDA)), suppress(torch.OutOfMemoryError):
        while True:
            fillers.append(torch.empty(LARGE_BYTES, dtype=torch.uint8, device=CUDA))
    cap = torch.cuda.memory_reserved(CUDA) + path.stat().st_size // 2
    torch.cuda.set_per_process_memory_fraction(cap / total, CUDA)
    return fillers


def refused(load: Callable[[], object], match: str) -> None:
    """`load`, which must end in a refusal matching `match`, and nothing kept of it once it has."""
    with pytest.raises(CheckpointError, match=match):
        load()


def loader_threads() -> list[str]:
    """The names of the loader's worker and reader threads still alive."""
    return [thread.name for thread in threading.enumerate() if thread.name.startswith("checkpoint-")]


@pytest.mark.assertion("LOAD-12")
@pytest.mark.parametrize(
    ("damage", "fault"),
    [
        pytest.param(flip_last_byte, CheckpointFault.DIGEST_MISMATCH, id="a-byte-flipped-in-the-large-file"),
        pytest.param(leave_no_room, CheckpointFault.ALLOCATION_FAILED, id="no-device-memory-for-the-large-file"),
    ],
)
def test_a_gpu_load_that_fails_in_one_of_two_files_leaves_nothing_behind(
    two_files: tuple[Path, PinnedFile, PinnedFile], damage: Callable[[Path], list[Tensor]], fault: CheckpointFault
):
    """Two files read at once onto the GPU, the large one refused by its digest or by a device without room for its
    tensor, end in that file's refusal, and once the refusal is dropped, with the cycle collector off, the allocator
    holds no tensor of either file, the page-locked pool holds no buffer in use, and no worker, reader or descriptor is
    left, so repeated failures leave nothing behind. A load that kept the small file's tensor on the GPU, released a
    buffer to the pool while its reader still wrote it, or left a worker running would show here, where the CPU lanes
    have no device memory or page-locked buffers."""
    folder, small, large = two_files
    free_cuda()
    held = damage(folder / large.name)
    baseline = (requested(), torch.cuda.host_memory_stats()[ACTIVE_PINNED], len(os.listdir("/dev/fd")))
    load = partial(load_tensors, folder, [small, large], ["small", "large"], CUDA, files_at_once=2)
    garbage = cyclic_garbage(refused, load, f"^{fault.value}: {large.name}")
    after = (requested(), torch.cuda.host_memory_stats()[ACTIVE_PINNED], len(os.listdir("/dev/fd")))
    del held
    assert (garbage.tensors, garbage.kinds, after, loader_threads()) == (0, "", baseline, [])


@pytest.mark.assertion("QMEM-1")
def test_a_stage_on_the_gpu_holds_its_tensors_and_one_sessions_state_and_nothing_else(
    tiny_checkpoint: tuple[Path, Checkpoint],
):
    """A tiny stage loaded onto the GPU leaves the allocator holding its returned tensors, by the bytes asked for, and
    nothing of the tensors it skipped; one session's state then takes the bytes the memory model gives its layers, by
    hand: three Gated DeltaNet layers of 5 slots of 6 x 128 x 128 fp32 and 6 window columns of 1,280 bf16 channels,
    and one attention layer's key and value caches of 1 head x 256 positions x 256 in bf16. A skipped tensor copied to
    the GPU, or a state allocated per position or in another dtype, takes other bytes."""
    folder, checkpoint = tiny_checkpoint
    free_cuda()
    baseline = requested()
    loaded = load_stage_weights(TINY, checkpoint, folder, TINY_STAGE, drafter=False, device=CUDA)
    after_load = requested() - baseline
    model = StageModel(TINY, TINY_STAGE.start, TINY_STAGE.stop, loaded, CudaBackend(CUDA, graphs=False, graph_bound=0))
    built = requested()
    state = model.new_state(K)
    assert after_load == sum(loaded.tensor(name).nbytes for name in loaded.names())
    assert requested() - built == 3 * (5 * 393_216 + 6 * 2_560) + 2 * 131_072
    del state
