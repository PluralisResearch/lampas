"""The tiny DeepSeek V4 on the CPU against DeepSeek's own reference model within the error margins (MODEL-1, MODEL-2),
and the partitions it refuses (PARTITION-1).

The reference is DeepSeek's `inference/model.py`, vendored byte for byte (VENDOR-1), built by
`pluralis.testing.reference.deepseek_v4.ReferenceV4` on the plugin's own seeded weights and fed one token at a time,
twice: in bf16, the reference implementation, and in float64, the oracle of its declared algorithm, with DeepSeek's
fixed fp32 steps kept. With kernels batched, the plugin's rows are never compared with the reference's by bits,
since a row may round by how a call holds it and by the CPU it runs on: each position's logits are within MARGIN-1 of
the float64 run (each row's largest error at most 4 times the bf16 run's own, both floored at 4 ulps of fp32 at the
row's largest value) and within KERNEL-1's gate of the bf16 run (`outside_margins`). The 40-token prompt crosses the
ratio-4 and ratio-8 compression boundaries, wraps the 16-slot window and takes the indexer past position 32, where its
top 8 of the compressed entries starts to choose. MODEL-1 and MODEL-2 run on both tiny configurations, one with bf16
weights and one with V4 Flash's formats (fp8 projections with a scale per 128 x 128 block, fp4 routed experts with a
scale per 32 values, e8m0 activation scales), which run the block-scaled GEMMs and their input quantisation that bf16
weights never reach. The two share the vocabulary, the context and the layers."""

import sys

import msgspec
import pytest
import torch

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.engine import kernels
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.plugins.deepseek_v4.config import CONFIGS, TINY, V4Config
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.plugins.partition import PartitionError
from pluralis.engine.ports import StageModelPort, StageOutput
from pluralis.testing.reference import outside_margins
from pluralis.testing.reference.deepseek_v4 import CPU, ReferenceV4, cpu_kernels, load_reference

MODEL_ID = "deepseek-v4-tiny"
# why: the bf16 tiny configuration and the one with V4 Flash's weight formats
MODELS = (
    pytest.param("deepseek-v4-tiny", id="bf16"),
    pytest.param("deepseek-v4-tiny-quantised", id="fp8-fp4"),
)
DRAFT_LENGTH = 3
CHUNK = DRAFT_LENGTH + 1
PROMPT = tuple(torch.randint(0, TINY.vocab_size, (40,), generator=torch.Generator().manual_seed(4)).tolist())
# why: a sequence that fills the context, so the last rows checked are those of position 255
FULL_CONTEXT = tuple(
    torch.randint(0, TINY.vocab_size, (TINY.max_positions,), generator=torch.Generator().manual_seed(5)).tolist()
)
PROFILE = ExecutionProfile(
    sampling=SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950),
    drafting_rule=DraftingRule.SAMPLED,
    draft_length=DRAFT_LENGTH,
    prefill_chunk_positions=32,
    engine_build="dev",
    test_ring_greedy=False,
    code_prefill_frames=False,
    code_decode_frames=False,
)
# why: (start, accepted) is a verify chunk of 4 positions from `start` whose first `accepted` tokens are the prompt's
# and whose others are not, so each rejected position writes state from a token the final sequence never holds; the
# next chunk starts at start + accepted, a rewind of 4 - accepted positions. Rewinds of 1 to 4 occur; stale writes
# cross the compression boundaries at 7, 11, 19, 23, 27 and 31 (7, 23 and 31 close a ratio-8 window too), and from
# position 19 on lie past the 16-slot window's wrap; positions 11, 19, 23 and 31 are computed again while a stale write
# after them still stands.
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


def manifest(
    *ranges: tuple[int, int],
    coordinator: int | None = None,
    model_id: str = MODEL_ID,
    layers: int = TINY.n_layers,
    chunk: int = PROFILE.prefill_chunk_positions,
) -> EpochManifest:
    """A ring of one stage per layer range, the coordinator on the tail unless named; no address is ever dialled."""
    stages = tuple(
        Stage(
            node_id=f"node-{index}",
            layer_start=start,
            layer_end=end,
            address=TcpAddress(host="127.0.0.1", port=29_600 + index),
        )
        for index, (start, end) in enumerate(ranges)
    )
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=model_id,
        model_layer_count=layers,
        stages=stages,
        coordinator_stage=len(stages) - 1 if coordinator is None else coordinator,
        profile=msgspec.structs.replace(PROFILE, prefill_chunk_positions=chunk),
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


def final_rows_after_rewinds(stage: StageModelPort, token_ids: tuple[int, ...]) -> torch.Tensor:
    """Each position's row from the chunk that accepted it, after running every chunk of CHUNKS in order on one state;
    a rejected position runs on another token of the vocabulary."""
    state = stage.new_state(DRAFT_LENGTH)
    final: dict[int, torch.Tensor] = {}
    for start, accepted in CHUNKS:
        positions = range(start, start + CHUNK)
        tokens = [token_ids[p] if p < start + accepted else (token_ids[p] + 97) % TINY.vocab_size for p in positions]
        logits = stage.run(state, start, tokens, None).logits
        assert logits is not None
        final.update({start + offset: logits[offset] for offset in range(accepted)})
    return torch.stack([final[position] for position in range(len(token_ids))])


@pytest.fixture(scope="module")
def backend() -> CpuBackend:
    """The CPU backend runs one thread and deterministic algorithms for the whole worker process."""
    return CpuBackend()


@pytest.fixture(scope="module", params=MODELS)
def model_id(request: pytest.FixtureRequest) -> str:
    """Each tiny configuration's model id, the plugin's and the reference's."""
    return request.param


def deepseek_rows(config: V4Config, dtype: torch.dtype, token_ids: tuple[int, ...]) -> torch.Tensor:
    """Every position's logits, [n, vocab] in fp32, from DeepSeek's reference in `dtype` (bf16, or the float64 oracle)
    fed `token_ids` one token at a time from position 0, as `ReferenceV4.rows` feeds it, without DSpark's
    `forward_spec` after each position, which these rows don't read and which takes about a third of the bf16 run's
    time."""
    model = ReferenceV4(config, SeededWeights(config), dtype=dtype).build()
    with torch.device(CPU), load_reference(CPU.type).set_dtype(dtype), torch.inference_mode():
        rows = [model(torch.tensor([[token]]), position)[1].clone() for position, token in enumerate(token_ids)]
    return torch.cat(rows)


@pytest.fixture(scope="module")
def reference_rows(model_id: str) -> torch.Tensor:
    """DeepSeek's reference in bf16 fed the prompt one token at a time: every position's logits, [40, 512] fp32."""
    return deepseek_rows(CONFIGS[model_id], torch.bfloat16, PROMPT)


@pytest.fixture(scope="module")
def oracle_rows(model_id: str) -> torch.Tensor:
    """The same reference in float64, the oracle of its declared algorithm: every position's logits, [40, 512]."""
    return deepseek_rows(CONFIGS[model_id], torch.float64, PROMPT)


@pytest.mark.assertion("MODEL-1")
@pytest.mark.parametrize(
    ("ranges", "width"),
    [
        pytest.param(((0, 8),), 1, id="one-stage-holding-every-layer"),
        pytest.param(((0, 3), (3, 5), (5, 8)), 1, id="three-stages-chained"),
        pytest.param(((0, 3), (3, 5), (5, 8)), CHUNK, id="three-stages-chained-in-frames-of-4"),
    ],
)
def test_rows_one_position_at_a_time_are_within_the_error_margins_of_the_reference(
    backend, model_id, reference_rows, oracle_rows, ranges, width
):
    """Every position's logits are within the error margins of DeepSeek's. A port error in a layer kind (a rotary
    position off by one, a window slot read before its write) moves rows past them, and in V4 Flash's formats so does a
    GEMM that applies a scale twice or takes another block's scale. The three-stage cases are the ring lane's own
    partition, which the plugin accepts. In calls of 4 positions, the head and the body hand on 4 rows a call, so a
    stage that kept each row as a view of a buffer it writes again for the next position would hand on the call's
    last row 4 times."""
    ring = manifest(*ranges, model_id=model_id)
    stages = [DeepSeekV4Plugin().load_stage(ring, index, backend) for index in range(len(ranges))]
    rows = rows_in_calls(stages, PROMPT, width)
    assert outside_margins(rows, reference_rows, oracle_rows) is None


@pytest.mark.slow
@pytest.mark.assertion("MODEL-1")
def test_rows_to_the_last_position_of_the_context_are_within_the_error_margins_of_the_reference(backend, model_id):
    """Every position's logits up to the last of the 256-position context are within the error margins of DeepSeek's.
    An oracle that stops or crashes near the context's end leaves it unchecked, and a port error that shows only there
    (the window ring after 12 wraps, the last ratio-4 and ratio-8 windows closing at position 255, the indexer choosing
    8 of 64 entries) would pass. Slow: it runs both references over the whole context, up to two minutes on a 2-CPU
    runner in V4 Flash's formats."""
    config = CONFIGS[model_id]
    stage = DeepSeekV4Plugin().load_stage(manifest((0, config.n_layers), model_id=model_id), 0, backend)
    rows = rows_in_calls([stage], FULL_CONTEXT, 1)
    reference = deepseek_rows(config, torch.bfloat16, FULL_CONTEXT)
    oracle = deepseek_rows(config, torch.float64, FULL_CONTEXT)
    assert outside_margins(rows, reference, oracle) is None


@pytest.mark.assertion("MODEL-2")
def test_rewound_verify_chunks_leave_every_final_row_within_the_error_margins_of_the_reference(
    backend, model_id, reference_rows, oracle_rows
):
    """After chunks whose rejected positions ran on other tokens, each final row is within the error margins of the
    reference's. A window ring without spare slots or a compressor row not written again would let a rejected write
    reach a later read and move that row past them."""
    stage = DeepSeekV4Plugin().load_stage(manifest((0, TINY.n_layers), model_id=model_id), 0, backend)
    rows = final_rows_after_rewinds(stage, PROMPT)
    assert outside_margins(rows, reference_rows, oracle_rows) is None


@pytest.mark.assertion("PARTITION-1")
@pytest.mark.parametrize(
    ("ring", "reason"),
    [
        pytest.param(manifest((0, 8), model_id="deepseek-v4-other"), "unknown_model", id="another-model"),
        pytest.param(manifest((0, 9), layers=9), "layer_count_mismatch", id="another-layer-count"),
        pytest.param(
            manifest((0, 3), (3, 5), (5, 8), coordinator=0), "coordinator_not_tail", id="coordinator-on-head"
        ),
        pytest.param(manifest((0, 7), (7, 8)), "taps_off_tail", id="tap-layer-5-two-before-the-tail"),
        pytest.param(manifest((0, 8), chunk=20), "prefill_chunk_unaligned", id="chunk-of-20-against-ratio-8"),
        pytest.param(manifest((0, 8), chunk=256), "prefill_chunk_too_wide", id="chunk-of-256"),
    ],
)
def test_a_partition_the_plugin_cannot_serve_is_refused_by_name(ring, reason):
    """A ring the plugin cannot serve is refused before any layer is built, whether it has another model's weights, a
    tap layer before the tail's input, the output of the layer just before it (no frame carries taps), a coordinator
    off the tail that holds the drafter, or a prefill chunk whose multiples would close the tiny V4's ratio-8 windows
    at changing offsets, or wider than any measured."""
    with pytest.raises(PartitionError, match=reason):
        DeepSeekV4Plugin().check_partition(ring)


@pytest.mark.assertion("ORACLE-1")
def test_loading_the_reference_leaves_no_module_name_bound_to_the_cpu_kernels():
    """Loading DeepSeek's reference binds its CPU kernels to the module name `kernel` only while `model.py` executes,
    and never to `fast_hadamard_transform`. A name left bound makes a later import of that module in the same
    process get the CPU transcription, as the gpu lane's KERNEL-1 imported `fast_hadamard_transform` after a MODEL
    test had loaded the reference, and timed the transcription's Hadamard in place of the CUDA extension's."""
    load_reference("cpu")
    assert sys.modules.get("kernel") is not cpu_kernels()
    assert sys.modules.get("fast_hadamard_transform") is not cpu_kernels()


@pytest.mark.assertion("TOPK-1")
@pytest.mark.parametrize(
    ("scores", "k", "chosen"),
    [
        pytest.param(
            torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]]),
            2,
            [[1, 3]],
            id="the-gate-four-experts-tied-for-two-places",
        ),
        pytest.param(
            torch.tensor([[[0, 3, 0, 0, 5, 0, 1, 0, 0, 4, 2, 0]]], dtype=torch.bfloat16),
            8,
            [[[4, 9, 1, 10, 6, 0, 2, 3]]],
            id="the-indexer-seven-zero-scores-tied-at-the-kth-place",
        ),
    ],
)
def test_tied_scores_are_ordered_by_index_also_at_the_kth_place(backend, scores, k, chosen):
    """Tied scores, at the k-th place and before it, come out by index ascending after the higher scores, in a gate's
    shape (8 experts, top 2) and the indexer's (bf16 scores floored at 0, top 8). A top-k that orders ties another way
    picks other experts or compressed entries, or reads them in another lane order, so a row would depend on the
    kernel; torch 2.14.1's CPU topk returns [7, 1] for the gate's case and takes entries 5, 0 and 7 in the indexer's.
    """
    assert kernels.ordered_topk(scores, k).tolist() == chosen
