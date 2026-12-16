"""The GPU memory a checkpoint run's box needs before its card's headroom (RENTAL-11), from each plugin's memory
declaration (`registry.stage_memory`): V4 Flash 0731's stages, as the V4 plugin declares them with `wo_a` in bf16,
the layers' attention state in fp8 and its layers' dense fp8 projections on DeepGEMM's GEMM, against the bytes each
stage's load asked an RTX PRO 6000's caching allocator for, read from the checkpoint step's JUnit record
(`stage-load[stage-<i>]`, `gpu_load_requested_gib`), and each `wo_a`'s saving under a declaration with it in fp8,
DeepGEMM's scale copies and each session's state by hand; and the Qwen plugin's for Qwen3.8-27B's default cut, against
the bytes worked out by hand from its checkpoint's headers (`pluralis.testing.qwen_stage_cuts`). Every expected value
is written by hand."""

from pathlib import Path

import pytest

from pluralis.engine.plugins import registry
from pluralis.engine.plugins.deepseek_v4 import memory
from pluralis.engine.plugins.deepseek_v4.config import (
    CONFIGS,
    FLASH_0731_ID,
    PRO_0813_ID,
    keeps_attention_state_in_fp8,
    keeps_wo_a_in_fp8,
    runs_fp8_gemms_on_deep_gemm,
)
from pluralis.engine.plugins.memory import StageMemory
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL, MIMO_V26_PRO_RL_ID
from pluralis.engine.plugins.mimo_v2.state import PROMPT_CHUNK
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B_ID
from pluralis.testing.lanes import find_root, load_lanes
from pluralis.testing.qwen_stage_cuts import CUTS as QWEN_CUTS
from pluralis.testing.qwen_stage_cuts import DEFAULT_CUT, HandStage
from pluralis.testing.registry import load_registry
from pluralis.testing.stage_memory import (
    CUTS,
    FLASH_0731_CUT,
    HEADROOM_TESTS,
    largest_stage_bytes,
    record_names,
    stage_memory,
)

# why: by hand, the fp32 copy a hash-routed layer's mixture of experts makes of its gate's 256 by 4,096 weight when its
# stage is built, after its load; a learned layer's gate scores from the bf16 weight
GATE_COPY_BYTES = 256 * 4_096 * 4
# why: by hand, what a V4 Flash layer would save with its `wo_a` kept in fp8, as for a model `config.FP8_WO_A` names:
# the bf16 weight, 8,192 by 4,096 at two bytes (67,108,864), less the fp8 values at one byte (33,554,432), the stored
# block scales, 64 by 32 e8m0 (2,048), and their copy in DeepGEMM's layout, 8 groups of 1,024 rows of 8 int32 words
# (262,144). An RTX PRO 6000's paired loads of the three stages with `wo_a` in bf16 and in fp8 held them 468,856,832,
# 473,403,392 and 603,418,624 bytes apart, within 3,670,016 of 33,552,384 a `wo_a`, this saving without the copy, which
# a stage builds after its load
WO_A_FP8_SAVING = 33_290_240
# why: by hand, vLLM's rotary table a stage builds once it's built, after the load, for each rope kind its layers use:
# the served context's 262,144 positions of 64 fp32 cosines and sines
INSERT_TABLE_BYTES = 262_144 * 64 * 4
# why: by hand, the copies of a V4 Flash layer's block scales in DeepGEMM's layout, which its projections make once
# they're built, after the load, one int32 word for every four of a row's 128-value scales: `wq_a` 1,024 rows of 8
# words (32,768 bytes), `wkv` 512 of 8 (16,384), `wq_b` 32,768 of 2 (262,144), `wo_b` 4,096 of 16 (262,144), the shared
# expert's `w1` and `w3` 2,048 of 8 each (131,072) and `w2` 4,096 of 4 (65,536), and a ratio-4 layer's indexer `wq_b`
# 8,192 of 2 (65,536) more. An RTX PRO 6000's paired loads of the head and the body with DeepGEMM off and on peaked
# 11,173,888 and 11,239,424 bytes apart, these sums to the byte
DEEP_GEMM_LAYER_COPY_BYTES = 770_048
DEEP_GEMM_INDEXER_COPY_BYTES = 65_536


# why: the bytes each V4 Flash 0731 stage's load asked an RTX PRO 6000's caching allocator for, with `wo_a` in bf16,
# past what the allocator held for the process before it: the checkpoint step's load records, `gpu_load_requested_gib`
# times 2**30, the run RENTAL-11's source names, each 33,552,384 bytes a `wo_a` past the same stage's load with `wo_a`
# in fp8, its values and stored scales, 14, 14 and 18 of them
@pytest.mark.model
@pytest.mark.assertion("RENTAL-11")
@pytest.mark.parametrize(
    ("stage", "requested", "gates", "kinds", "layers", "indexers"),
    [
        pytest.param(0, 51_608_960_720, 3, 2, 14, 6, id="head-layers-0-to-13"),
        pytest.param(1, 50_579_154_640, 0, 1, 14, 7, id="body-layers-14-to-27"),
        pytest.param(2, 68_409_813_080, 0, 1, 15, 8, id="tail-layers-28-to-42-with-dspark"),
    ],
)
def test_a_stages_bytes_are_what_its_load_asked_the_gpu_for_and_what_it_builds(
    stage, requested, gates, kinds, layers, indexers
):
    """Each V4 Flash 0731 stage's weights, as the plugin declares them with `wo_a` in bf16 and its layers' projections
    on DeepGEMM's GEMM, equal to the byte the bytes that stage's load asked an RTX PRO 6000's caching allocator for and
    the parts the stage builds once it's built: the fp32 copies of its hash-routed layers' gates, three on the head,
    vLLM's rotary table for each rope kind its layers use, two on the head and one on the body and the tail, and each
    layer's projections' block scales in DeepGEMM's layout, 14 layers with 6 indexers on the head, 14 with 7 on the
    body and 15 with 8 on the tail, whose DSpark runs DeepSeek's GEMM. The allocator holds about 0.02% more, its
    rounding of each block, which the card's measured headroom covers. Counting the fp8 projections the model takes in
    bf16 at one byte, or leaving DSpark and its embedding off the tail, would put the tail 2 to 6 GiB under what it
    holds, and a card that small would be rented and fail at the load; counting Flash's `wo_a` in fp8 puts each stage
    444 to 571 MiB under; and leaving out a part the stage builds after its load, 2 to 24 MiB, sizes the checkpoint
    step's allocator cap under what the stage holds. The loads were recorded at a context of 8,192 positions, whose
    tables vLLM's builds after the load, so the context moves none of the bytes a load asks for."""
    built = (
        gates * GATE_COPY_BYTES
        + kinds * INSERT_TABLE_BYTES
        + layers * DEEP_GEMM_LAYER_COPY_BYTES
        + indexers * DEEP_GEMM_INDEXER_COPY_BYTES
    )
    assert stage_memory(FLASH_0731_ID, FLASH_0731_CUT[stage]).weight_bytes == requested + built


@pytest.mark.model
@pytest.mark.assertion("RENTAL-11")
@pytest.mark.parametrize(
    ("model", "stage", "wo_a_count"),
    [
        pytest.param(FLASH_0731_ID, 0, 14, id="flash-head-layers-0-to-13"),
        pytest.param(FLASH_0731_ID, 1, 14, id="flash-body-layers-14-to-27"),
        pytest.param(FLASH_0731_ID, 2, 18, id="flash-tail-layers-28-to-42-with-dspark"),
    ],
)
def test_a_stage_declares_wo_a_in_bf16_and_counts_it_in_fp8_only_for_a_model_the_switch_names(
    model, stage, wo_a_count
):
    """The plugin declares each stage of V4 Flash 0731, which `config.FP8_WO_A` doesn't name, with each `wo_a` in bf16,
    the weight convert.py makes, and the same stage under the switch with each `wo_a` it holds, a layer's or a DSpark
    block's, at a byte an element with its stored block scales and their copy in DeepGEMM's layout, 33,290,240 bytes
    (31.75 MiB) less a `wo_a`: 444.47 MiB on the head and the body, 571.47 on the tail. A switch read as on for a model
    it doesn't name would size Flash's stages 444 to 571 MiB under the bf16 weights they load, and a card that small
    would be rented and fail at the load; an fp8 count that left out the layout's copy, 256 KiB a layer, would size a
    named model's allocator cap under what its stage holds."""
    layers = CUTS[model][stage]
    draft_length, chunk = registry.RING_DRAFT_LENGTHS[model], HEADROOM_TESTS[model].prompt_chunk
    declared = {
        fp8: memory.stage_memory(
            CONFIGS[model],
            layers,
            draft_length,
            prompt_chunk=chunk,
            fp8_wo_a=fp8,
            deep_gemm=runs_fp8_gemms_on_deep_gemm(model),
            fp8_attention=keeps_attention_state_in_fp8(model),
        ).weight_bytes
        for fp8 in (False, True)
    }
    served = stage_memory(model, layers).weight_bytes
    assert (served - declared[False], served - declared[True]) == (0, wo_a_count * WO_A_FP8_SAVING)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-11")
@pytest.mark.parametrize(
    ("model", "stage", "layout"),
    [
        pytest.param(
            FLASH_0731_ID, 0, 14 * DEEP_GEMM_LAYER_COPY_BYTES + 6 * DEEP_GEMM_INDEXER_COPY_BYTES, id="flash-head"
        ),
        pytest.param(
            FLASH_0731_ID, 1, 14 * DEEP_GEMM_LAYER_COPY_BYTES + 7 * DEEP_GEMM_INDEXER_COPY_BYTES, id="flash-body"
        ),
        pytest.param(
            FLASH_0731_ID,
            2,
            15 * DEEP_GEMM_LAYER_COPY_BYTES + 8 * DEEP_GEMM_INDEXER_COPY_BYTES,
            id="flash-tail-with-dspark",
        ),
        pytest.param(PRO_0813_ID, 10, 0, id="pro-tail-layers-59-and-60-with-dspark"),
    ],
)
def test_a_stage_counts_deepgemms_scale_copies_of_its_layers_only_for_a_model_the_switch_names(model, stage, layout):
    """The plugin declares a stage of V4 Flash 0731, a model `config.DEEP_GEMM_FP8_GEMM` names, with each of its
    layers' fp8 projections' block scales in DeepGEMM's layout past its declaration with DeepSeek's GEMM: 770,048
    bytes a layer and 65,536 more a ratio-4 layer's indexer (`DEEP_GEMM_LAYER_COPY_BYTES`), 11,173,888 on the head
    (14 layers, 6 indexers), 11,239,424 on the body (14, 7) and 12,075,008 on the tail (15, 8), whose DSpark blocks and
    `main_proj` run DeepSeek's GEMM and keep no copy. It declares a stage of V4 Pro 0813, which the switch doesn't
    name, with none. A count that left the copies out would size the checkpoint step's allocator cap under what the
    stage holds; one that counted DSpark's, 2,703,360 bytes on Flash's tail, or one that sized a joined pair's copy by
    the pair's rows for each part, 49,152 bytes a layer, would count bytes the stage never holds; and a switch read as
    on for every model would size Pro's stages for copies they never make."""
    config = CONFIGS[model]
    draft_length, chunk = registry.RING_DRAFT_LENGTHS[model], HEADROOM_TESTS[model].prompt_chunk
    layers = CUTS[model][stage]
    off = memory.stage_memory(
        config,
        layers,
        draft_length,
        prompt_chunk=chunk,
        fp8_wo_a=keeps_wo_a_in_fp8(model),
        deep_gemm=False,
        fp8_attention=keeps_attention_state_in_fp8(model),
    )
    assert stage_memory(model, layers).weight_bytes - off.weight_bytes == layout


@pytest.mark.model
@pytest.mark.assertion("RENTAL-11")
@pytest.mark.parametrize(
    ("stage", "state"),
    [
        pytest.param(0, 562_368_264, id="head-two-plain-six-ratio-4-six-ratio-128"),
        pytest.param(1, 649_416_456, id="body-seven-ratio-4-seven-ratio-128"),
        pytest.param(2, 736_499_976, id="tail-eight-ratio-4-seven-ratio-128"),
    ],
)
def test_a_flash_stages_session_takes_the_state_its_layers_keep(stage, state):
    """One session of V4 Flash 0731's checkpoint step, at its served 262,144 positions, K = 5 and prompt chunks of 32,
    with its attention state in bf16, takes on each stage the slot its layers keep, every ring and buffer at F = max(5
    + 1, 32) = 32 rows, by hand. State: a layer without compression a window ring of 128 + 32 = 160 slots of 512 bf16,
    163,840 bytes; a ratio-4 layer that ring and 65,536 compressed entries (67,272,704), its compressor's 8 + 32 = 40
    rows of 1,024 fp32 twice (327,680), the indexer's 65,536 entries of 128 bf16 (16,777,216) and its compressor's 40
    rows of 256 fp32 twice (81,920), 84,459,520 bytes; a ratio-128 layer the ring and 2,048 entries (2,260,992) and its
    compressor's 128 + 32 = 160 rows of 512 fp32 twice (655,360), 2,916,352 bytes. Buffers, 2,624,000 bytes a layer:
    the residual and output streams of 32 x 4 x 4,096 bf16 (1,048,576 each), the mixture of experts' input and output
    of 32 x 4,096 bf16 (262,144 each), the post weights of 32 x 4 fp32 (512) and the combination of 32 x 4 x 4 fp32
    (2,048). The slot's own, 1,049,352 bytes: the position and 32 positions, offsets and tokens in int64 (776) and the
    stage's input streams of 32 x 4 x 4,096 bf16. So 524,582,912 + 36,736,000 + 1,049,352 on the head, 611,631,104 +
    36,736,000 + 1,049,352 on the body and 696,090,624 + 39,360,000 + 1,049,352 on the tail. The V4 plugin declares
    Flash's sessions with the fp8 state, which the next test counts from these. A count of the window alone, at another
    K, with the rings at K + 1 where the slot holds prompt chunks, or without the buffers, sizes the floor and the
    measured excess past another slot than the stage holds."""
    config = CONFIGS[FLASH_0731_ID]
    draft_length = registry.RING_DRAFT_LENGTHS[FLASH_0731_ID]
    chunk = HEADROOM_TESTS[FLASH_0731_ID].prompt_chunk
    held = memory.stage_memory(
        config,
        FLASH_0731_CUT[stage],
        draft_length,
        prompt_chunk=chunk,
        fp8_wo_a=True,
        deep_gemm=True,
        fp8_attention=False,
    )
    assert held.session_bytes == state


@pytest.mark.model
@pytest.mark.assertion("RENTAL-11")
@pytest.mark.parametrize(
    ("model", "stage", "state"),
    [
        pytest.param(FLASH_0731_ID, 0, 383_222_536, id="flash-head-six-ratio-4-six-ratio-128"),
        pytest.param(FLASH_0731_ID, 1, 440_533_768, id="flash-body-seven-ratio-4-seven-ratio-128"),
        pytest.param(FLASH_0731_ID, 2, 498_729_736, id="flash-tail-eight-ratio-4-seven-ratio-128"),
        pytest.param(PRO_0813_ID, 10, 68_551_432, id="pro-tail-one-ratio-128-one-ratio-4"),
    ],
)
def test_a_session_holds_its_attention_state_in_fp8_for_a_model_the_switch_names(model, stage, state):
    """The plugin declares a session of V4 Flash 0731, a model `config.FP8_ATTENTION_STATE` names, at its checkpoint
    step's served 262,144 positions, K = 5 and prompt chunks of 32, with each layer's window ring and entries in
    584-byte rows in pages of 64, by hand: a window-only layer's 160 rows in 3 pages (112,128 against 163,840 in bf16),
    a ratio-4 layer's 160 + 65,536 = 65,696 rows in 1,027 pages of 37,376 bytes (38,385,152 against 67,272,704 in bf16,
    28,887,552 less, so 55,571,968 with its compressor and indexer), a ratio-128 layer's 160 + 2,048 = 2,208 rows in 35
    pages (1,308,160 against 2,260,992, 952,832 less, so 1,963,520); the compressors' rows, the indexer's entries, the
    buffers and the slot's own tensors as the test above counts them. It declares V4 Pro 0813's, which the switch names
    too, at K = 5 and prompt chunks of 32, F = 32, by hand: its tail's ratio-128 layer 59 a ring of 128 + 32 = 160
    slots and 2,048 entries in 35 pages (1,308,160) and its compressor's 160 rows of 512 fp32 twice (655,360), its
    ratio-4 layer 60 the ring and 65,536 entries in 1,027 pages (38,385,152), its compressor's 40 rows of 1,024 fp32
    twice (327,680), the indexer's 65,536 entries of 128 bf16 (16,777,216) and its compressor's 40 rows of 256 fp32
    twice (81,920), 57,535,488 bytes of state;
    buffers of 32 rows at Pro's 7,168 wide streams, 4,590,080 a layer (1,835,008 for each of the residual and output
    streams, 458,752 for each of the mixture of experts' input and output, 512 and 2,048), and the slot's own 776 and
    1,835,008 of input streams. A count of the bf16 rows sizes the floor past what the stage holds, 28.5 MiB on Pro's
    tail (2,260,992 and 67,272,704 for its two rings and entries) and 171 to 227 MiB on Flash's stages; a count of the
    rows without whole pages, under what the allocation takes."""
    assert stage_memory(model, CUTS[model][stage]).session_bytes == state


@pytest.mark.model
@pytest.mark.assertion("RENTAL-11")
def test_a_flash_checkpoint_runs_largest_stage_is_its_tail_with_the_sessions_its_turn_holds():
    """A V4 Flash checkpoint run's largest stage, the bytes its box needs before its card's headroom, is the tail with
    the two sessions, MAX_SESSIONS, its step's turn holds at once: 68,409,813,080 bytes of tensors by the weight specs,
    the compressors' projections and each `wo_a` in bf16, with no gate's fp32 copy, since every gate on the tail is
    learned, vLLM's rotary table for its compressing layers at the served 262,144 positions, 67,108,864, which the
    first test holds to the bytes the tail's load asked the card for, its 15 layers' projections' scales in DeepGEMM's
    layout, 12,075,008, and 498,729,736 of each session's slot with the attention state in fp8 and its rings and
    buffers at the 32-row prompt chunk, 69,486,456,424 in all. A need taken from the head, 48.9 GiB, would admit a card
    that holds the head and not the tail; one with one session, 68,987,726,688, leaves the second slot the turn holds
    out of the bytes the headroom is measured past, and one without the sessions leaves both out."""
    # why: by hand, 68,409,813,080 + 67,108,864 + 12,075,008 + 2 x 498,729,736, the session's slot by the test above
    assert largest_stage_bytes(FLASH_0731_ID) == 69_486_456_424


@pytest.mark.model
@pytest.mark.assertion("RENTAL-11")
@pytest.mark.parametrize(
    "stage",
    QWEN_CUTS[DEFAULT_CUT],
    ids=["head-layers-0-to-21", "body-layers-22-to-45", "tail-layers-46-to-63-with-mtp"],
)
def test_a_qwen_stages_declared_bytes_are_its_bytes_by_hand(stage: HandStage):
    """Each stage of Qwen3.8-27B's default cut holds, as the Qwen plugin declares it, the weights worked out by hand
    from the checkpoint's headers in bf16, 19,296,637,376, 18,264,897,408 and 19,622,657,728, and one session's state
    at 8,192 positions and K = 3 by hand, 437,248,000, 486,653,952 and, with the MTP layer's cache, 407,396,352. A tail
    without the MTP layer or the embedding it embeds through would count 3.4 GB short and rent a card that cannot hold
    it; a state without the null slot, or the MTP cache left off the tail, sizes the floor past another state than the
    stage holds."""
    expected = StageMemory(weight_bytes=stage.tensor_bytes, session_bytes=stage.session_bytes)
    assert stage_memory(QWEN38_27B_ID, stage.layers) == expected


@pytest.mark.model
@pytest.mark.assertion("RENTAL-11")
def test_a_qwen_checkpoint_runs_largest_stage_is_its_default_cuts_tail_with_its_session():
    """A Qwen3.8-27B checkpoint run's largest stage, the bytes its box needs before its card's headroom, is its default
    cut's tail with the one session the step serves: 19,622,657,728 bytes of tensors, 373,841,920 of state at 8,192
    positions and the MTP layer's 33,554,432-byte cache, 20,030,054,080 by hand, the bytes QMEM-1 measures the
    headroom past. A floor without the session leaves the 407 MB the tail's state takes out of a card that must hold
    them; one sized by another stage could not hold the tail the step loads."""
    assert largest_stage_bytes(QWEN38_27B_ID) == 20_030_054_080


# why: by hand from the checkpoint's safetensors headers at 73875d00: a routed window layer stores 8,073,578,752 bytes
# (its non-expert tensors and 384 experts of 20,054,016) and serves 3,145,728 more, the zero rows that pad its fused
# QKV's eight chunks from 3,392 to 3,456 rows of 6,144, so 8,076,724,480; a routed global layer 256 bytes less (no
# sink); layer 0 673,325,568 served; the embedding and the output head 1,874,853,888 each and the final norm 12,288;
# DFlash's layers 5,159,120,640, its two norms 24,576 and its mask embedding 12,288; and 75,497,472 for each tapped
# layer's block of `fc` (taps 0, 15, 31, 47, 69). One session at the served 262,144 positions and K = 7: a global
# layer's 262,144 rows and a window layer's 128 + max(8, 32) = 160, each 8 x (192 + 128) bf16, 1,342,177,280 and
# 819,200 bytes, and on the tail DFlash's five rings of 1,024 positions, 8 x 128 keys and values in bf16, 20,971,520
MIMO_STAGES = [
    pytest.param(range(0, 8), 59_160_748_032, 2_689_269_760, id="head-0-to-7-two-global-embedding-tap-0"),
    pytest.param(range(8, 17), 72_766_017_536, 1_348_730_880, id="body-8-to-16-tap-15"),
    pytest.param(range(17, 26), 72_690_520_064, 1_348_730_880, id="body-17-to-25"),
    pytest.param(range(26, 35), 72_766_017_536, 1_348_730_880, id="body-26-to-34-tap-31"),
    pytest.param(range(35, 44), 72_690_520_064, 1_348_730_880, id="body-35-to-43"),
    pytest.param(range(44, 53), 72_766_017_536, 1_348_730_880, id="body-44-to-52-tap-47"),
    pytest.param(range(53, 62), 72_690_520_064, 1_348_730_880, id="body-53-to-61"),
    pytest.param(range(62, 70), 73_598_170_368, 2_710_241_280, id="tail-62-to-69-two-global-head-dflash-tap-69"),
]


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-11")
@pytest.mark.parametrize(("layers", "weights", "session"), MIMO_STAGES)
def test_a_mimo_stages_declared_bytes_are_its_bytes_by_hand(layers, weights, session):
    """Each stage of MiMo-V2.6-Pro-RL's eight-stage cut holds, as the MiMo plugin declares it, the bytes worked out by
    hand from its checkpoint's headers: its layers with the padded QKV, the embedding on the head and the tail, the
    output head, the final norm and DFlash on the tail, and a tapped layer's block of `fc`, not the whole; and one
    session's caches at the served 262,144 positions and K = 7, a window ring holding the window and a 32-position
    prompt chunk.
    Counting `fc` whole would put 302 MB on each tapping stage, leaving DFlash or the embedding off the tail would rent
    a card 7 GB short, and a window ring sized for rewinds alone would let a prompt chunk overwrite keys its first row
    reads."""
    draft_length = MIMO_V26_PRO_RL.drafter.block_size - 1
    declared = registry.stage_memory(MIMO_V26_PRO_RL_ID, layers, draft_length, PROMPT_CHUNK)
    assert declared == StageMemory(weight_bytes=weights, session_bytes=session)


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-2")
def test_each_model_a_measuring_run_serves_names_a_registered_gpu_memory_test():
    """Every model a measuring run serves names the clause of its checkpoint step's memory test, a clause the registry
    holds for the gpu lane, MEM-1 for V4 Flash 0731 and V4 Pro 0813 and QMEM-1 for Qwen3.8-27B. A model mapped to a
    clause no gpu test claims would rent a measuring run whose step caps and records nothing, so the run would pretend
    to measure."""
    root = find_root(Path(__file__))
    registry = load_registry(root, load_lanes(root))
    gpu_clauses = {model: "gpu" in registry[test.clause].lanes for model, test in HEADROOM_TESTS.items()}
    assert gpu_clauses == {FLASH_0731_ID: True, PRO_0813_ID: True, QWEN38_27B_ID: True}


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-2")
def test_a_measuring_runs_verdict_expects_the_names_its_models_memory_test_records():
    """A measuring run's verdict expects each stage of the model's cut by the name its memory test records it under:
    V4 Flash's place in the cut, and Qwen3.8-27B's place and layers in the default cut, as the fifth RTX 4090 run's
    record names its head, `qmem-1[the-head-0-to-21]`. A verdict expecting other names refuses every measuring run of
    the model, whatever it measured."""
    flash = ("mem-1[stage-0]", "mem-1[stage-1]", "mem-1[stage-2]")
    qwen = ("qmem-1[the-head-0-to-21]", "qmem-1[the-body-22-to-45]", "qmem-1[the-tail-46-to-63]")
    assert (record_names(FLASH_0731_ID), record_names(QWEN38_27B_ID)) == (flash, qwen)
