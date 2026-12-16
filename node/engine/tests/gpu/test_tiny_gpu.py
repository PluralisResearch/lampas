"""The tiny DeepSeek V4 on one CUDA device (MODEL-1 to MODEL-3, VERIFY-1, RING-1, CYCLE-1 and MEM-1 in the gpu lane).
MODEL-1 to MODEL-3 are the ring lane's model tests (`tests/ring/test_model_conformance.py` and
`test_drafter_conformance.py`) with the plugin on the CUDA backend and DeepSeek's reference on the same GPU; the ring
lane holds both tiny configurations to the reference on the CPU. On the GPU the stage's hyper-connection mixes run
vLLM's and SGLang's kernels, which round otherwise than the reference's (vLLM's sub-layer norm takes its mean square
before the collapse is rounded to bf16), and the tiny in V4 Flash's weight formats grows any rounding change through
its fp8 activation scales and its routers' top-k: the reference's own Sinkhorn split on torch instead of DeepSeek's
tilelang kernel, a change in fp32's last place, puts 31 of a prompt's 40 rows past the kernel gate. So MODEL-1's rows
and MODEL-3's taps on the GPU go on record against the reference's, row by row, as the real stages' rows do
(`test_v4_stages.py`), and the tests hold the bug's signatures instead: a shape or dtype that differs, a value that
isn't finite, and a row nearer another position's reference row than its own. The bf16 tiny isn't compared with the
reference on the GPU, since a routing near-tie there flips under any rounding change. The drafter drafts from the
reference's taps, so MODEL-3 holds its logits at both configurations, bf16 and V4 Flash's weight formats, within
MARGIN-1 of `forward_spec` run in float64 on the CPU from those taps, each row's largest error at most 4 times the bf16
`forward_spec`'s on the same GPU, both floored at 4 ulps of fp32, and within KERNEL-1's gate of the bf16 run, since no
two arms are compared by bits. A verify frame on the GPU runs as one chunk whose rows round by their count, so
MODEL-2's rewound chunks are held bit for bit to the same session with other rejected tokens, and MODEL-1's frames of
four on three chained stages to one stage's in the same frames, within the kernel gate in V4 Flash's weight formats,
since a cut splits a stage's fused hyper-connection mixes into two kernels. KERNEL-1 (`test_kernels.py`) and MARGIN-1
(`test_frame_margins.py`) hold the kernels themselves to their references. VERIFY-1 puts each position's row inside a
verify frame of K + 1 positions, which runs as one chunk, on record against its row in a decode frame of one, in V4
Flash's weight formats, with the same signatures held. RING-1 is the ring lane's identity test with both stage
processes and the tail on the GPU, against the same three stages built in this process on the same GPU, which cut the
model where the stage processes do, since a cut changes the rounding there and a routing near-tie of the bf16 tiny
flips under it. ACODEC-2 serves RING-1's requests on the same three stages built in this process with their frames
coded by the activation codec on a test state at the tiny's shapes, and raw. CYCLE-1 serves the ring lane's two rings
a few tokens a session, drops them, and holds what reference
cycles keep of them to no tensor and the collection that frees it to no device byte. MEM-1 holds one session's state on
the GPU to the bytes the GPU floor counts for it, the tiny's, two V4 Flash 0731 stages' and V4 Pro 0813's tail's, whose
compressing layers hold their attention state in fp8 pages, as the checkpoint step's memory test holds a real stage's
turn to its card's headroom. The helpers repeat the ring lane's,
since a test module of another lane is not importable here."""

import asyncio
import itertools
import json
from collections.abc import Coroutine, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pytest
import torch

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.contracts.plan import Operation
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.contracts.round_record import RoundRecord, RoundRow
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.coordinator.delivery import FinishReason
from pluralis.engine.coordinator.endpoint import Request
from pluralis.engine.frames.activation import EMBEDDING_FILE, FAMILY, cut_file
from pluralis.engine.plugins.deepseek_v4.config import (
    CONFIGS,
    FLASH_0731_ID,
    PRO_0813_ID,
    RING_CUTS,
    RING_DRAFT_LENGTHS,
    TINY,
    TINY_CUTS,
    keeps_attention_state_in_fp8,
)
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.deepseek_v4.slots import buffer_descriptors, frame_descriptors
from pluralis.engine.plugins.deepseek_v4.state import allocate_layer, frame_rows, holds_fp8_state
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.plugins.registry import stage_memory
from pluralis.engine.ports import CODEC_STATE_FOLDER, DrafterPort, StageModelPort, StageOutput
from pluralis.telemetry.catalog import EventName
from pluralis.testing.cyclic_garbage import cyclic_garbage
from pluralis.testing.manifests import profile, ring_graph_bound
from pluralis.testing.reference import (
    first_difference,
    logits_outside_gate,
    outside_margins,
    row_records,
    rows_out_of_place,
)
from pluralis.testing.reference.deepseek_v4 import ReferenceV4
from pluralis.testing.ring import (
    Outcome,
    Ring,
    one_process_ring,
    one_process_three_stage_ring,
    outcome,
    three_stage_ring,
)
from pluralis.testing.stage_memory import HEADROOM_TESTS
from pluralis.testing.verify_frames import REJECTED_SHIFT

CUDA: Final = torch.device("cuda", 0)
MODEL_ID = "deepseek-v4-tiny"
# why: the bf16 tiny configuration and the one with V4 Flash's weight formats
MODELS = (
    pytest.param("deepseek-v4-tiny", id="bf16"),
    pytest.param("deepseek-v4-tiny-quantised", id="fp8-fp4"),
)
# why: the tiny in V4 Flash's weight formats, the configuration held to the reference within the kernel gate
QUANTISED: Final = "deepseek-v4-tiny-quantised"
DRAFT_LENGTH = 3
# why: the ring lane profile's prefill chunk, to which a slot's rings and buffers are sized beside K + 1
PROMPT_CHUNK = profile().prefill_chunk_positions
LAYERS = range(TINY.n_layers)
# why: the CUDA caching allocator's count of the bytes the code asked for, which its blocks round up
REQUESTED: Final = "requested_bytes.all.current"
# why: V4 Flash 0731's three-stage cut and its K, a session of whose head and tail MEM-1 allocates
FLASH_CUT: Final = RING_CUTS[FLASH_0731_ID][3]
FLASH_DRAFT_LENGTH: Final = RING_DRAFT_LENGTHS[FLASH_0731_ID]
FLASH_PROMPT_CHUNK: Final = HEADROOM_TESTS[FLASH_0731_ID].prompt_chunk
# why: V4 Pro 0813's tail [59, 61) at its K and prompt chunk, a session of which MEM-1 allocates
PRO_TAIL: Final = RING_CUTS[PRO_0813_ID][11][10]
PRO_DRAFT_LENGTH: Final = RING_DRAFT_LENGTHS[PRO_0813_ID]
PRO_PROMPT_CHUNK: Final = HEADROOM_TESTS[PRO_0813_ID].prompt_chunk
CHUNK = DRAFT_LENGTH + 1
BLOCK = TINY.dspark_block_size
PROMPT = tuple(torch.randint(0, TINY.vocab_size, (40,), generator=torch.Generator().manual_seed(4)).tolist())
FULL_CONTEXT = tuple(
    torch.randint(0, TINY.vocab_size, (TINY.max_positions,), generator=torch.Generator().manual_seed(5)).tolist()
)
SEQUENCE = tuple(
    torch.randint(0, TINY.vocab_size, (TINY.max_positions,), generator=torch.Generator().manual_seed(7)).tolist()
)
# why: the ring lane's verify chunks of 4 positions from `start` whose first `accepted` tokens are the prompt's, so
# rewinds of 1 to 4 positions cross the compression boundaries and the window's wrap (test_model_conformance.py)
CHUNKS = (
    (0, 4),
    (4, 2),
    (6, 3),
    (9, 0),
    (9, 1),
    (10, 4),
    (14, 4),
    (18, 1),
    (19, 2),
    (21, 1),
    (22, 3),
    (25, 0),
    (25, 4),
    (29, 2),
    (31, 3),
    (34, 2),
    (36, 4),
)
# why: the position of CHUNKS' last chunk, where the state the others left is first read alone
DECODED_ALONE = CHUNKS[-1][0]
# why: another shift than the ring lane's, so the second session's rejected positions run on other tokens
OTHER_SHIFT: Final = 31
# why: the drafter's anchors in a wrapped window, in a filling one, and to the last block whose verify row, the anchor
# and its drafts, fits the context
AFTER_40 = (40, 41, 43, 47)
AFTER_5 = (5, 6, 8, 12)
LAST_FITTING = TINY.max_positions - BLOCK - 1
AT_THE_CONTEXT_END = (LAST_FITTING - 2, LAST_FITTING - 1, LAST_FITTING)


def manifest(
    *ranges: tuple[int, int],
    draft_length: int = DRAFT_LENGTH,
    model_id: str = MODEL_ID,
) -> EpochManifest:
    """A ring of one stage per layer range, the coordinator on the tail, its stages on the batched kernels every stage
    serves; no address is ever dialled."""
    stages = tuple(
        Stage(
            node_id=f"node-{index}",
            layer_start=start,
            layer_end=end,
            address=TcpAddress(host="127.0.0.1", port=29_600 + index),
        )
        for index, (start, end) in enumerate(ranges)
    )
    execution = ExecutionProfile(
        sampling=SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950),
        drafting_rule=DraftingRule.POINT_MASS,
        draft_length=draft_length,
        prefill_chunk_positions=32,
        engine_build="dev",
        test_ring_greedy=False,
        code_prefill_frames=False,
        code_decode_frames=False,
    )
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=model_id,
        model_layer_count=TINY.n_layers,
        stages=stages,
        coordinator_stage=len(stages) - 1,
        profile=execution,
    )


def rows_in_calls(stages: list[StageModelPort], token_ids: tuple[int, ...], width: int) -> torch.Tensor:
    """Each position's logits from the tail, the positions run through the chained stages in order, `width` of them
    in each call, each stage handing its rows for the call to the next."""
    states = [stage.new_state(DRAFT_LENGTH) for stage in stages]
    rows: list[torch.Tensor] = []
    for start in range(0, len(token_ids), width):
        output = StageOutput(hidden=None, logits=None, taps=None)
        for stage, state in zip(stages, states, strict=True):
            output = stage.run(state, start, list(token_ids[start : start + width]), output.hidden)
        assert output.logits is not None
        rows.append(output.logits)
    return torch.cat(rows)


def rows_in_frames(stage: StageModelPort, token_ids: tuple[int, ...], decoded: int, width: int) -> torch.Tensor:
    """Each position's logits when the first `decoded` positions run in frames of one and the rest in frames of
    `width` positions, the last frame shorter where the sequence ends."""
    state = stage.new_state(DRAFT_LENGTH)
    starts = [*range(decoded), *range(decoded, len(token_ids), width)]
    ends = [*starts[1:], len(token_ids)]
    rows: list[torch.Tensor] = []
    for start, end in zip(starts, ends, strict=True):
        logits = stage.run(state, start, list(token_ids[start:end]), None).logits
        assert logits is not None
        rows.append(logits)
    return torch.cat(rows)


def rows_kept_by_chunks(stage: StageModelPort, state: object, token_ids: tuple[int, ...], shift: int) -> torch.Tensor:
    """Each position's row before DECODED_ALONE from the chunk that kept it, after every chunk of CHUNKS but the last
    on `state`; a rejected position runs on its token `shift` further on in the vocabulary."""
    final: dict[int, torch.Tensor] = {}
    for start, accepted in CHUNKS[:-1]:
        positions = range(start, start + CHUNK)
        tokens = [
            token_ids[p] if p < start + accepted else (token_ids[p] + shift) % TINY.vocab_size for p in positions
        ]
        logits = stage.run(state, start, tokens, None).logits
        assert logits is not None
        final.update({start + offset: logits[offset] for offset in range(accepted)})
    return torch.stack([final[position] for position in range(DECODED_ALONE)])


def decoded_alone(stage: StageModelPort, state: object, token_ids: tuple[int, ...], first: int) -> torch.Tensor:
    """The rows of the positions from `first` on, each in a frame of one on `state`."""
    rows = [
        stage.run(state, position, [token_ids[position]], None).logits for position in range(first, len(token_ids))
    ]
    assert all(row is not None for row in rows)
    return torch.cat([row for row in rows if row is not None])


@dataclass(frozen=True)
class Drafted:
    """One anchor's block. It holds the Markov-biased logits each slot handed `propose`, the tokens it chose, and
    `draft`'s return."""

    logits: torch.Tensor
    chosen: tuple[int, ...]
    returned: tuple[int, ...]


def drafted_blocks(drafter: DrafterPort, taps: torch.Tensor, anchors: tuple[int, ...]) -> dict[int, Drafted]:
    """At each anchor, after committing the taps since the last one, the block drafted there, each draft the argmax."""
    state = drafter.new_state()
    drafted: dict[int, Drafted] = {}
    committed = 0
    for anchor in anchors:
        drafter.commit(state, committed, taps[committed:anchor], SEQUENCE[committed:anchor])
        committed = anchor
        seen: list[torch.Tensor] = []
        chosen: list[int] = []

        def propose(
            slot: int, logits: torch.Tensor, seen: list[torch.Tensor] = seen, chosen: list[int] = chosen
        ) -> torch.Tensor:
            assert slot == len(seen)
            seen.append(logits.clone())
            chosen.append(int(logits.argmax()))
            return logits.argmax()

        returned = tuple(drafter.draft(state, anchor, SEQUENCE[anchor], BLOCK, propose).tolist())
        drafted[anchor] = Drafted(logits=torch.stack(seen), chosen=tuple(chosen), returned=returned)
    return drafted


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU as a stage process builds it, with graphs, deterministic algorithms and IEEE
    float32 for the whole process, bounded at the most stage models a test holds at once, three chained stages and
    one of every layer."""
    bound = ring_graph_bound(manifest((0, 3), (3, 5), (5, TINY.n_layers))) + ring_graph_bound(
        manifest((0, TINY.n_layers))
    )
    return CudaBackend(CUDA, graphs=True, graph_bound=bound)


@pytest.fixture(scope="module", params=MODELS)
def model_id(request: pytest.FixtureRequest) -> str:
    """Each tiny configuration's model id, the plugin's and the reference's."""
    return request.param


@pytest.fixture(scope="module")
def reference(model_id: str) -> ReferenceV4:
    """DeepSeek's reference on the plugin's weights, on the same GPU; each sequence runs once for every case."""
    config = CONFIGS[model_id]
    return ReferenceV4(config, SeededWeights(config), device=CUDA)


@pytest.fixture(scope="module")
def oracle_drafts(model_id: str, reference: ReferenceV4) -> dict[int, torch.Tensor]:
    """The logits DeepSeek's `forward_spec` drafts each block of SEQUENCE from, by anchor, in float64 on the CPU, the
    oracle of its declared algorithm, from the taps the reference computes on the GPU, which float64 holds exactly."""
    config = CONFIGS[model_id]
    oracle = ReferenceV4(config, SeededWeights(config), dtype=torch.float64)
    return oracle.drafts_from(SEQUENCE, reference.taps(SEQUENCE).cpu())


@pytest.mark.assertion("MODEL-1")
@pytest.mark.parametrize("model_id", [pytest.param(QUANTISED, id="fp8-fp4")], indirect=True)
@pytest.mark.parametrize(
    ("ranges", "token_ids"),
    [
        pytest.param(((0, 8),), PROMPT, id="one-stage-holding-every-layer"),
        pytest.param(((0, 3), (3, 5), (5, 8)), PROMPT, id="three-stages-chained"),
        pytest.param(((0, 8),), FULL_CONTEXT, id="to-the-last-position-of-the-context"),
    ],
)
def test_rows_on_the_gpu_go_on_record_against_the_reference_on_the_gpu(
    backend, model_id, reference, record_testsuite_property, request, ranges, token_ids
):
    """Every position's logits on the GPU, on the stages' CUDA graphs, against DeepSeek's on the same GPU: each row's
    relative error, cosine and top-1 agreement go into the suite property `model-1-tiny[<case>]`, a number and not a
    gate, and the rows have the reference's shape and dtype, are finite, and each is nearer its own position's
    reference row than any other's. A row computed from another position's state, a hyper-connection mix that writes
    over a stream another reads, or a kernel handed another stride, scale dtype or block size than its caller's,
    lands it nearer another row or none, or makes it NaN."""
    ring = manifest(*ranges, model_id=model_id)
    stages = [DeepSeekV4Plugin().load_stage(ring, index, backend) for index in range(len(ranges))]
    rows = rows_in_calls(stages, token_ids, 1)
    expected = reference.rows(token_ids)
    record_testsuite_property(f"model-1-tiny[{request.node.callspec.id}]", json.dumps(row_records(rows, expected)))
    assert (rows.shape, rows.dtype) == (expected.shape, expected.dtype)
    assert bool(torch.isfinite(rows).all())
    assert rows_out_of_place(rows, expected) is None


@pytest.mark.assertion("MODEL-1")
@pytest.mark.parametrize("model_id", [pytest.param(QUANTISED, id="fp8-fp4")], indirect=True)
def test_three_stages_chained_in_verify_frames_give_the_rows_of_one_stage_in_the_same_frames(backend, model_id):
    """Each position's logits with three stages chained in frames of 4 positions, each a verify chunk, are within the
    kernel gate of those of one stage holding every layer in the same frames, with the same top-1 token. A cut ends a
    stage's fused hyper-connection mixes, so the closing mix of its last layer and the first mix of the next stage run
    as two kernels, which round apart from the one. The head and the body hand on 4 rows a call, so a stage that kept
    each row as a view of the graphs' output buffer, which the next frame's replay writes again, moves a row past
    it."""
    ring = manifest((0, 3), (3, 5), (5, 8), model_id=model_id)
    chained = [DeepSeekV4Plugin().load_stage(ring, index, backend) for index in range(3)]
    whole = DeepSeekV4Plugin().load_stage(manifest((0, TINY.n_layers), model_id=model_id), 0, backend)
    rows = rows_in_calls(chained, PROMPT, CHUNK)
    assert logits_outside_gate(rows, rows_in_calls([whole], PROMPT, CHUNK), precision=torch.float32) is None


@pytest.mark.assertion("MODEL-2")
def test_rewound_verify_chunks_leave_the_final_rows_of_the_same_session_with_other_rejected_tokens(backend, model_id):
    """After chunks whose rejected positions ran on other tokens, each row a chunk kept, and each row of the last
    positions then decoded alone on the state the chunks left, equal bit for bit the same session's whose rejected
    positions ran on still other tokens. Both sessions run every chunk at one width, so their kept rows share their
    arithmetic. A rejected write that reaches a later read through state on the device changes those bits."""
    stage = DeepSeekV4Plugin().load_stage(manifest((0, TINY.n_layers), model_id=model_id), 0, backend)
    state, other_state = stage.new_state(DRAFT_LENGTH), stage.new_state(DRAFT_LENGTH)
    kept = rows_kept_by_chunks(stage, state, PROMPT, REJECTED_SHIFT)
    other_kept = rows_kept_by_chunks(stage, other_state, PROMPT, OTHER_SHIFT)
    alone = decoded_alone(stage, state, PROMPT, DECODED_ALONE)
    other_alone = decoded_alone(stage, other_state, PROMPT, DECODED_ALONE)
    assert (first_difference(kept, other_kept), first_difference(alone, other_alone)) == (None, None)


@pytest.fixture(scope="module")
def stage_taps(backend, model_id) -> torch.Tensor:
    """The taps the one-stage tail computes on the GPU for every position of SEQUENCE, [256, 3 * dim] in bf16."""
    ring = manifest((0, TINY.n_layers), draft_length=BLOCK, model_id=model_id)
    stage = DeepSeekV4Plugin().load_stage(ring, 0, backend)
    state = stage.new_state(BLOCK)
    taps: list[torch.Tensor] = []
    for position, token in enumerate(SEQUENCE):
        output = stage.run(state, position, [token], None).taps
        assert output is not None
        taps.append(output)
    return torch.cat(taps)


@pytest.mark.assertion("MODEL-3")
@pytest.mark.parametrize(
    "anchors",
    [
        pytest.param(AFTER_40, id="prompt-of-40-in-a-wrapped-window"),
        pytest.param(AFTER_5, id="prompt-of-5-in-a-filling-window"),
        pytest.param(AT_THE_CONTEXT_END, id="to-the-last-block-that-fits"),
    ],
)
def test_draft_logits_on_the_gpu_are_within_the_error_margins_of_the_reference_forward_spec(
    backend, model_id, reference, oracle_drafts, anchors
):
    """On the GPU, from the reference's taps, each slot's Markov-biased logits are within MARGIN-1 of DeepSeek's
    `forward_spec` run in float64 on the CPU from the same taps, each row's largest error at most 4 times that of
    `forward_spec` in bf16 on the same GPU, both floored at 4 ulps of fp32, and within KERNEL-1's gate of the bf16 run,
    and `draft` returns the tokens `propose` chose. A block whose output projection comes out doubled moves a slot's
    rows past them at both configurations."""
    ring = manifest((0, TINY.n_layers), draft_length=BLOCK, model_id=model_id)
    drafter = DeepSeekV4Plugin().load_drafter(ring, backend)
    drafted = drafted_blocks(drafter, reference.taps(SEQUENCE), anchors)
    outside = {
        anchor: outside_margins(
            drafted[anchor].logits.cpu(), reference.forward_spec(SEQUENCE, anchor).cpu(), oracle_drafts[anchor]
        )
        for anchor in anchors
    }
    assert outside == dict.fromkeys(anchors)
    assert {anchor: block.returned for anchor, block in drafted.items()} == {
        anchor: block.chosen for anchor, block in drafted.items()
    }


@pytest.mark.assertion("MODEL-3")
@pytest.mark.parametrize("model_id", [pytest.param(QUANTISED, id="fp8-fp4")], indirect=True)
def test_the_stages_taps_on_the_gpu_go_on_record_against_the_references(
    model_id, reference, record_testsuite_property, stage_taps
):
    """Each position's taps from the one-stage tail on the GPU, the mean of the streams after each tap layer, against
    the reference's on the same GPU: each row's relative error and cosine go into the suite property
    `model-3-taps-tiny`, a number and not a gate, and the taps have the reference's shape and dtype, are finite, and
    each row is nearer its own position's reference row than any other's. Taps read from another position's streams
    land a row nearer another row or none."""
    expected = reference.taps(SEQUENCE)
    record_testsuite_property("model-3-taps-tiny", json.dumps(row_records(stage_taps, expected)))
    assert (stage_taps.shape, stage_taps.dtype) == (expected.shape, expected.dtype)
    assert bool(torch.isfinite(stage_taps).all())
    assert rows_out_of_place(stage_taps, expected) is None


@pytest.mark.assertion("VERIFY-1")
@pytest.mark.parametrize(
    "decoded",
    [
        pytest.param(0, id="frames-from-position-0-closing-each-ratio-4-window"),
        pytest.param(2, id="frames-from-position-2-crossing-each-ratio-4-window"),
    ],
)
def test_a_row_in_a_verify_frame_goes_on_record_against_the_row_of_its_decode_frame_on_the_gpu(
    backend, record_testsuite_property, request, decoded
):
    """Every position's logits of the tiny V4 in V4 Flash's formats computed inside a frame of K + 1 positions, against
    its logits computed in a frame of one, with the frames' edges on and across the compression boundaries: each row's
    relative error, cosine and top-1 agreement go into the suite property `verify-1-tiny[<case>]`, a number and not a
    gate, since every kernel runs once over a frame's rows and a row may round by the row count, and the rows have the
    frame of one's shape and dtype, are finite, and each is nearer its own position's row than any other's. A verify
    path that reads another position's state, offset or mask, or a batched kernel that mixes rows, lands a row nearer
    another row or none. The bf16 tiny isn't held here, since a routing near-tie there flips under any rounding
    change."""
    ring = manifest((0, TINY.n_layers), model_id=QUANTISED)
    stage = DeepSeekV4Plugin().load_stage(ring, 0, backend)
    one_at_a_time = rows_in_frames(stage, PROMPT, len(PROMPT), CHUNK)
    in_verify_frames = rows_in_frames(stage, PROMPT, decoded, CHUNK)
    record = json.dumps(row_records(in_verify_frames, one_at_a_time))
    record_testsuite_property(f"verify-1-tiny[{request.node.callspec.id}]", record)
    assert (in_verify_frames.shape, in_verify_frames.dtype) == (one_at_a_time.shape, one_at_a_time.dtype)
    assert bool(torch.isfinite(in_verify_frames).all())
    assert rows_out_of_place(in_verify_frames, one_at_a_time) is None


# why: four sessions with prompts of 5, 17, 33 and 40 tokens, as the ring lane's RING-1 serves them
PROMPT_LENGTHS = (5, 17, 33, 40)
NEW_TOKENS = 48
SEED = 80
RATIOS = frozenset(ratio for ratio in TINY.compress_ratios[: TINY.n_layers] if ratio)
EVERY_PATH = frozenset({"rejected-at-0", "rejected-at-1", "rejected-at-2", "fully-kept", "rewound-across-a-boundary"})


def requests(new_tokens: int) -> list[Request]:
    """The four requests, their prompts uniform over the vocabulary from one fixed stream, at the card's sampling."""
    generator = np.random.default_rng(SEED)
    return [
        Request(
            prompt=tuple(int(token) for token in generator.integers(0, TINY.vocab_size, size=length)),
            max_new_tokens=new_tokens,
            seed=SEED + index,
        )
        for index, length in enumerate(PROMPT_LENGTHS)
    ]


@dataclass(frozen=True)
class Served:
    """What a ring served. It holds each session's stream and its round records."""

    outcomes: list[Outcome]
    records: list[RoundRecord]


def run[T](scenario: Coroutine[object, object, T]) -> T:
    """Run one ring's scenario on its own event loop."""
    return asyncio.run(scenario)


async def serve(ring: Ring, new_tokens: int) -> Served:
    """Serve the four requests one after another, each submitted once the one before has finished."""
    async with ring:
        outcomes = [await outcome(ring.endpoint.submit(asked)) for asked in requests(new_tokens)]
    return Served(outcomes, ring.round_records())


def rounds(records: Sequence[RoundRecord]) -> list[tuple[object, ...]]:
    """Each record's identity, operation and rows, in plan order."""
    ordered = sorted(records, key=lambda record: record.plan_id)
    return [(r.plan_id, r.operation, r.ring_epoch, r.fencing_token, r.rows) for r in ordered]


def decode_rows(records: Sequence[RoundRecord]) -> list[list[RoundRow]]:
    """Each session's decode rows, in plan order."""
    by_session: dict[str, list[RoundRow]] = {}
    for record in sorted(records, key=lambda record: record.plan_id):
        if record.operation is Operation.DECODE:
            for row in record.rows:
                by_session.setdefault(row.session_id, []).append(row)
    return list(by_session.values())


def witnesses(records: Sequence[RoundRecord]) -> set[str]:
    """The paths the records show are a rejection at each draft index, a fully kept round, and a rewind across a
    position where a compressed entry completes."""
    found: set[str] = set()
    for rows in decode_rows(records):
        for row in rows:
            if row.draft_count:
                kept = row.accepted_count == row.draft_count
                found.add("fully-kept" if kept else f"rejected-at-{row.accepted_count}")
        for row, later in itertools.pairwise(rows):
            rewritten = range(later.start_position, row.start_position + row.position_count)
            if any((position + 1) % ratio == 0 for position in rewritten for ratio in RATIOS):
                found.add("rewound-across-a-boundary")
    return found


@dataclass(frozen=True)
class Case:
    """One RING-1 row, with the drafting rule and K, the new tokens of each session, and the paths its records
    witness."""

    rule: DraftingRule
    draft_length: int
    new_tokens: int
    witnessed: frozenset[str]


@pytest.mark.assertion("RING-1")
@pytest.mark.assertion("PIPE-1")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Case(DraftingRule.SAMPLED, 3, NEW_TOKENS, EVERY_PATH), id="sampled"),
        pytest.param(
            Case(
                DraftingRule.POINT_MASS, 3, NEW_TOKENS // 3, frozenset({"rejected-at-0", "rewound-across-a-boundary"})
            ),
            id="point-mass",
        ),
        pytest.param(Case(DraftingRule.SAMPLED, 0, NEW_TOKENS, frozenset()), id="k0"),
    ],
)
def test_three_gpu_stage_processes_commit_the_tokens_of_the_same_stages_in_one_process_on_the_gpu(tmp_path, case):
    """Four sessions served by the head and the body as stage processes on the GPU and the tail on the GPU in this
    process deliver the tokens of the same three stages built in this process on the same GPU, and every round record
    has the reference's plan, operation and rows, while a prompt's chunks fly through the three stages together
    (PIPE-1). CUDA state that differs between processes, a frame's rows copied off the device before the kernels that
    make them finished, a frame that a hop between processes changes, a prompt chunk computed out of order, or an order
    of frames that the GPU's asynchrony changes, makes it fail. The reference cuts the model where the ring does, so
    both run the same arithmetic; the ring lane holds the cut itself to the one-process ring on the CPU, where it
    changes no bit, and MODEL-1 holds three chained stages to one stage within the kernel gate on the GPU."""
    execution = profile(draft_length=case.draft_length, drafting_rule=case.rule)
    reference = run(
        serve(one_process_three_stage_ring(execution, tmp_path / "reference", device=CUDA), case.new_tokens)
    )
    ring = run(serve(three_stage_ring("tcp", execution, tmp_path / "ring", device=CUDA), case.new_tokens))
    assert ring.outcomes == reference.outcomes
    assert rounds(ring.records) == rounds(reference.records)
    assert witnesses(ring.records) >= case.witnessed
    assert chunks_in_flight_together(ring.records) > 0


def chunks_in_flight_together(records: Sequence[RoundRecord]) -> int:
    """How many prompt chunks were issued before the result of the session's previous chunk came back, each stamp on
    the tail's clock."""
    chunks = sorted((record for record in records if record.operation is Operation.PREFILL), key=lambda r: r.plan_id)
    return sum(
        later.issued_us < earlier.completed_us and later.rows[0].session_id == earlier.rows[0].session_id
        for earlier, later in itertools.pairwise(chunks)
    )


# why: a few tokens a session give each ring decode rounds with drafts; what a cycle keeps is a stage's tensors, which
# do not depend on how long the ring served
CYCLE_TOKENS = 8


def write_tiny_codec_state(folder: Path) -> None:
    """A test state for the tiny's cuts in `folder`, written as the codec team's fit writes it: zero means, a random
    anchor map, an orthogonal basis and a flat spectrum."""
    folder.mkdir(parents=True)
    generator = torch.Generator().manual_seed(SEED)
    width = TINY.hc_mult * TINY.dim
    for cut in TINY_CUTS:
        basis, _ = torch.linalg.qr(torch.randn(width, width, generator=generator))
        state = {
            "mu_h": torch.zeros(width),
            "mu_e": torch.zeros(TINY.dim),
            "W": torch.randn(TINY.dim, width, generator=generator) / TINY.dim**0.5,
            "V": basis,
            "lam": torch.ones(width),
        }
        torch.save(state, folder / cut_file(cut))
    torch.save(torch.randn(TINY.vocab_size, TINY.dim, generator=generator).to(torch.bfloat16), folder / EMBEDDING_FILE)


@pytest.mark.assertion("ACODEC-2")
@pytest.mark.parametrize(
    "coded",
    [frozenset(), frozenset({Operation.PREFILL}), frozenset({Operation.PREFILL, Operation.DECODE})],
    ids=["raw", "prefill", "prefill-and-decode"],
)
def test_a_three_stage_ring_serves_every_session_with_its_frames_coded_or_raw(tmp_path, coded):
    """The three stages built in this process on the GPU serve RING-1's four requests to their ends with each arm's
    frames coded, and each stage holds the codec's graphs only when the ring codes its frames. A coded frame the
    receiver can't decode, a codec that recompiles or captures mid-serve past the stage's graph bound, a side run on
    the wrong cut, or a codec loaded with both flags off fails it."""
    checkpoint = tmp_path / "checkpoint"
    write_tiny_codec_state(checkpoint / CODEC_STATE_FOLDER)
    execution = profile(draft_length=DRAFT_LENGTH, drafting_rule=DraftingRule.SAMPLED, coded=coded)
    ring = one_process_three_stage_ring(execution, tmp_path / "ring", device=CUDA, checkpoint_folder=checkpoint)
    served = run(serve(ring, CYCLE_TOKENS))
    warmed = EventName.ENGINE_FAMILY_WARMED.value
    stage_events = [*(stage.events() for stage in ring.processes), ring.events()]
    holds_codec = [
        any(event["event_name"] == warmed and event["family"] == FAMILY for event in events) for events in stage_events
    ]
    assert {outcome.reason for outcome in served.outcomes} <= {FinishReason.MAX_TOKENS, FinishReason.STOP_TOKEN}
    assert all(outcome.tokens for outcome in served.outcomes)
    assert holds_codec == [bool(coded)] * len(stage_events)


def serve_both_rings(record_dir: Path) -> None:
    """The ring lane's two rings under the sampled rule at K = 3 on the GPU, the one-process ring and then the
    three-stage ring, each serving RING-1's four requests a few tokens each and dropped once it has served."""
    execution = profile(draft_length=DRAFT_LENGTH, drafting_rule=DraftingRule.SAMPLED)
    run(serve(one_process_ring(execution, record_dir / "reference", device=CUDA), CYCLE_TOKENS))
    run(serve(three_stage_ring("tcp", execution, record_dir / "ring", device=CUDA), CYCLE_TOKENS))


@pytest.mark.assertion("CYCLE-1")
def test_a_finished_gpu_ring_leaves_no_device_memory_to_the_cycle_collector(tmp_path: Path):
    """Once the ring lane's two rings have served on the GPU and been dropped, the cycle collector finds no tensor, and
    freeing what it finds gives the CUDA allocator back no byte. A stage object that a reference cycle holds keeps its
    weights, state slots and buffers on the device until the collector runs, device memory no measured headroom plans
    for, and fails the test, as does an object of the CUDA backend that a cycle holds with device memory behind it."""
    garbage = cyclic_garbage(serve_both_rings, tmp_path)
    assert (garbage.tensors, garbage.freed_device_bytes) == (0, 0), garbage.kinds


def requested() -> int:
    """The bytes of every live tensor on the GPU as the code asked for them, before the allocator rounds them."""
    return int(torch.cuda.memory_stats(CUDA)[REQUESTED])


@pytest.mark.assertion("MEM-1")
@pytest.mark.parametrize(
    ("model_id", "layers", "draft_length", "prompt_chunk", "expected"),
    [
        pytest.param(
            MODEL_ID, range(TINY.n_layers), DRAFT_LENGTH, PROMPT_CHUNK, 1_255_816, id="tiny-eight-layers-in-bf16"
        ),
        pytest.param(
            FLASH_0731_ID,
            FLASH_CUT[0],
            FLASH_DRAFT_LENGTH,
            FLASH_PROMPT_CHUNK,
            383_222_536,
            id="flash-head-in-fp8-pages",
        ),
        pytest.param(
            FLASH_0731_ID,
            FLASH_CUT[2],
            FLASH_DRAFT_LENGTH,
            FLASH_PROMPT_CHUNK,
            498_729_736,
            id="flash-tail-in-fp8-pages",
        ),
        pytest.param(
            PRO_0813_ID, PRO_TAIL, PRO_DRAFT_LENGTH, PRO_PROMPT_CHUNK, 68_551_432, id="pro-tail-in-fp8-pages"
        ),
    ],
)
def test_a_sessions_state_on_the_gpu_takes_the_bytes_the_gpu_floor_counts(
    backend, model_id, layers, draft_length, prompt_chunk, expected
):
    """One session's slot on a V4 stage, its state, its buffers and its own tensors allocated on the GPU through the
    backend as `slots.build_slot` allocates them for its model, less the frame index the declaration leaves to the
    card's headroom (`memory.py`), every ring and buffer at F = max(K + 1, P) rows and each layer's attention state in
    fp8 pages where the model's rule and its attention shape say so
    (`config.keeps_attention_state_in_fp8`, `state.holds_fp8_state`), takes the bytes the V4 plugin declares for a
    session (`registry.stage_memory`), by hand as the allocator counts the bytes asked for. The tiny V4's eight layers
    at K = 3 and prompt chunks of 16, F = 16, none of whose layers fits an fp8 state, 1,255,816. State, 557,056: two
    plain layers' window rings of 16 + 16 = 32 slots of 128 bf16, 8,192 bytes each; three ratio-4 layers of 139,264,
    the ring with 64 compressed entries (24,576), the compressor's 8 + 16 = 24 rows of 256 fp32 twice (49,152), the
    indexer's 64 entries of 128 bf16 (16,384) and its compressor's rows (49,152); three ratio-8 layers of 40,960, the
    ring with 32 entries (16,384) and the compressor's 8 + 16 = 24 rows of 128 fp32 twice (24,576). Buffers, 665,600:
    eight layers of 83,200, the residual and output streams of 16 x 4 x 256 bf16 (32,768 each), the mixture of
    experts' input and output of 16 x 256 bf16 (8,192 each), the post weights of 16 x 4 fp32 (256) and the
    combination of 16 x 4 x 4 fp32 (1,024). The slot's own, 33,160: the position and 16 positions, offsets and tokens
    in int64 (392) and the input streams of 16 x 4 x 256 bf16. Models `config.FP8_ATTENTION_STATE` names, at their
    served 262,144 positions and prompt chunks of 32 (RENTAL-11's figures): V4 Flash 0731's head [0, 14) and tail
    [28, 43) at K = 5, 383,222,536 and 498,729,736, and V4 Pro 0813's tail [59, 61) at K = 5, 68,551,432, with its
    7,168-wide buffers; each ratio-4 layer's ring and 65,536 entries in 1,027 pages of 64 rows of 584 bytes
    (38,385,152), each ratio-128 layer's ring and 2,048 entries in 35 pages (1,308,160), Flash's head's two window-only
    rings in 3 pages each (112,128), the
    compressors' rows and the indexer's entries as in bf16, and the buffers and the slot's own tensors at 32 rows. A
    tensor the floor leaves out, one the device holds in another dtype, a ring sized at K + 1 where the slot holds
    prompt chunks, or a slot that keeps the bf16 rows, Flash's 562,368,264 and 736,499,976 and Pro's 98,391,816, while
    the plugin declares fp8 pages would size the floor and the measured excess past another slot than a stage holds."""
    # why: a tensor an earlier test freed with stream uses recorded on it stays counted until the allocator's next
    # event check, which would otherwise fall at this test's first allocation and take its bytes off the count
    torch.cuda.empty_cache()
    config, switch = CONFIGS[model_id], keeps_attention_state_in_fp8(model_id)
    before = requested()
    rows = frame_rows(draft_length, prompt_chunk)
    slot = [
        *(
            allocate_layer(
                config,
                layer,
                draft_length,
                backend.alloc,
                prompt_chunk=prompt_chunk,
                fp8=holds_fp8_state(config, CUDA, switch=switch),
            )
            for layer in layers
        ),
        *(backend.alloc(descriptor) for layer in layers for descriptor in buffer_descriptors(config, layer, rows)),
        *(backend.alloc(descriptor) for descriptor in frame_descriptors(config, rows)),
    ]
    taken = requested() - before
    del slot
    declared = stage_memory(model_id, layers, draft_length, prompt_chunk)
    assert (taken, declared.session_bytes) == (expected, expected)
