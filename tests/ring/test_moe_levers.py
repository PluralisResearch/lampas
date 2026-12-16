"""The mixture of experts' levers on the CPU: the loop within the error margins of DeepSeek's reference (LEVER-1), a
stage's rows and DSpark's blocks, and a request a stage cannot serve refused when it is built (LEVER-2).

The loop is the dispatch the CPU serves. The grouped dispatch runs the fused kernel on sm_120 alone, so on the CPU it
is refused, and `node/engine/tests/gpu/test_moe_levers.py` holds it against the loop on a GPU. Since kernels run
batched, the loop isn't compared with DeepSeek's run by bits: it is held to DeepSeek's model driven twice on the same
weights and inputs, in bf16, the reference implementation, and in float64, the oracle of its declared algorithm with
DeepSeek's fixed fp32 steps kept (`ReferenceV4`'s `dtype`). Each row is within MARGIN-1 of the oracle, its largest
error at most 4 times the bf16 run's own, both floored at 4 ulps of the output's dtype at the row's largest value, and
within KERNEL-1's gate of the bf16 run (`outside_margins`). Left out: a frame run as one chunk. It rounds by its row
count, which on this model moves 9 of 13 frames past the gate of the one-position bf16 run, 4 of them through a routed
expert that flips at layer 5, and MARGIN-1 alone is too loose on these streams to catch a chunk's own faults: each
expert added into only the first row that chose it, or every row weighted by the first row's routing weights, stays
inside it. Unverified: a slot summed out of expert order, a gate run over several rows at once, and six experts' fp32
adds in the other order, which change only rounding and stay inside the margins."""

from typing import Final

import pytest
import torch

from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.kernels.binding import KernelMismatchError
from pluralis.engine.plugins.deepseek_v4.config import (
    CONFIGS,
    TINY,
    keeps_attention_state_in_fp8,
    runs_fp8_gemms_on_deep_gemm,
)
from pluralis.engine.plugins.deepseek_v4.drafter import DRAFT_VARIANT, DSparkDrafter
from pluralis.engine.plugins.deepseek_v4.model import StageModel
from pluralis.engine.plugins.deepseek_v4.moe import MoeDispatch, MoeLevers, fastest_levers
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.testing.reference import outside_margins
from pluralis.testing.reference.deepseek_v4 import ReferenceV4, load_reference
from pluralis.testing.verify_frames import verify_frames

CUDA: Final = torch.device("cuda", 0)
CPU: Final = torch.device("cpu")
FLASH: Final = "deepseek-ai/DeepSeek-V4-Flash-0731"
BF16: Final = "deepseek-v4-tiny"
# why: the reference's levers spelled out, so the expectation doesn't follow the dataclass's defaults
LOOP: Final = MoeLevers(dispatch=MoeDispatch.LOOP, in_graph=False)
QUANTISED: Final = "deepseek-v4-tiny-quantised"
TOKENS: Final = tuple(torch.randint(0, TINY.vocab_size, (40,), generator=torch.Generator().manual_seed(4)).tolist())
# why: the first seven layers hold the hash layers, both compressors and no output head, so their rows are streams
BEFORE_THE_TAIL: Final = 7
DRAFT_LENGTH: Final = 5
FRAMES: Final = verify_frames(TOKENS, DRAFT_LENGTH, TINY.vocab_size)
# why: the bf16 reference implementation and the float64 oracle of its declared algorithm
PRECISIONS: Final = (torch.bfloat16, torch.float64)
# why: the anchors of the drafter's blocks, after commits of 12, 1, 2 and 4 positions, the window wrapping past 16
ANCHORS: Final = (12, 13, 15, 19, 23, 27, 31, 35)
TAPS: Final = torch.randn(
    len(TOKENS),
    len(CONFIGS[QUANTISED].dspark_target_layer_ids) * CONFIGS[QUANTISED].dim,
    generator=torch.Generator().manual_seed(7),
).to(torch.bfloat16)


def stage(model_id: str, levers: MoeLevers, *, chunks: bool) -> StageModel:
    """Layers 0 to 6 of the tiny model on the CPU on `levers`, a verify frame in chunks or a position at a time."""
    config = CONFIGS[model_id]
    weights = SeededWeights(config)
    fp8_state = keeps_attention_state_in_fp8(model_id)
    return StageModel(
        config,
        0,
        BEFORE_THE_TAIL,
        weights,
        CpuBackend(),
        verify_chunks=chunks,
        levers=levers,
        fp8_attention=fp8_state,
        prompt_chunk=1,
        deep_gemm=runs_fp8_gemms_on_deep_gemm(model_id),
    )


def streams_of_frames(dtype: torch.dtype) -> list[torch.Tensor]:
    """The streams DeepSeek's model in `dtype`, on the tiny quantised model's seeded weights, has at each position of
    each of FRAMES after layer 6, [K + 1, hc, dim] a frame, the frames fed one token at a time on one state. Each
    frame is rewound to the positions it keeps by putting every buffer back as it was before the frame and running
    those again, as `ReferenceStage.frames` rewinds a cut, so the next frame starts from the kept sequence alone."""
    config = CONFIGS[QUANTISED]
    model = ReferenceV4(config, SeededWeights(config), dtype=dtype).build()
    seen: list[torch.Tensor] = []
    hook = model.layers[BEFORE_THE_TAIL - 1].register_forward_hook(
        lambda _layer, _inputs, streams: seen.append(streams.reshape(1, config.hc_mult, config.dim).clone())
    )
    ends = [start for start, _ in FRAMES[1:]] + [len(TOKENS)]
    frames: list[torch.Tensor] = []
    with load_reference(CPU.type).set_dtype(dtype), torch.inference_mode():
        for (start, tokens), kept_end in zip(FRAMES, ends, strict=True):
            before = {name: buffer.clone() for name, buffer in model.named_buffers()}
            seen.clear()
            for offset, token in enumerate(tokens):
                model(torch.tensor([[token]]), start + offset)
            frames.append(torch.cat(seen))
            for name, buffer in model.named_buffers():
                buffer.copy_(before[name])
            for offset, token in enumerate(tokens[: kept_end - start]):
                model(torch.tensor([[token]]), start + offset)
    hook.remove()
    return frames


@pytest.fixture(scope="module")
def reference_streams() -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Each frame's streams after layer 6 from DeepSeek's model in bf16 and in float64, once for every case."""
    expected, truth = (streams_of_frames(dtype) for dtype in PRECISIONS)
    return expected, truth


def stage_streams(levers: MoeLevers) -> list[torch.Tensor]:
    """The streams after layer 6 of each of FRAMES, a stage on `levers` run over them on one state."""
    model = stage(QUANTISED, levers, chunks=False)
    state = model.new_state(DRAFT_LENGTH)
    streams: list[torch.Tensor] = []
    for start, tokens in FRAMES:
        rows = model.run(state, start, tokens, None).hidden
        assert rows is not None
        streams.append(rows)
    return streams


@pytest.mark.assertion("LEVER-1")
def test_the_loop_a_position_at_a_time_gives_streams_within_the_error_margins_of_deepseeks_reference(
    reference_streams,
):
    """Every row of every frame of a session with rewinds at K = 5 on the tiny quantised model, a stage on the loop
    running each position alone: the streams after the hash and score-routed layers are within MARGIN-1 of DeepSeek's
    model in float64 and within KERNEL-1's gate of it in bf16. A weight of another slot moves rows past the gate."""
    expected, truth = reference_streams
    streams = stage_streams(LOOP)
    outside = {
        start: outside_margins(rows, want, true)
        for (start, _), rows, want, true in zip(FRAMES, streams, expected, truth, strict=True)
    }
    assert outside == dict.fromkeys(outside)


def host_counts(drafter: DSparkDrafter) -> int:
    """How many times one draft of `drafter` counted experts' rows with `aten::bincount`, the loop's host read, under
    torch's profiler."""
    config = CONFIGS[QUANTISED]
    width = len(config.dspark_target_layer_ids) * config.dim
    state = drafter.new_state()
    drafter.commit(state, 0, torch.zeros(4, width, dtype=torch.bfloat16), TOKENS[:4])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiled:
        drafter.draft(state, 4, TOKENS[4], config.dspark_block_size, lambda slot, logits: logits.argmax())
    return sum(event.name == "aten::bincount" for event in profiled.events() or ())


def drafted(drafter: DSparkDrafter) -> dict[int, torch.Tensor]:
    """Each block's Markov-biased logits [block, vocab] in fp32 by anchor, each draft the argmax, at ANCHORS after
    committing TAPS since the anchor before."""
    config = CONFIGS[QUANTISED]
    state = drafter.new_state()
    blocks: dict[int, torch.Tensor] = {}
    committed = 0
    for anchor in ANCHORS:
        drafter.commit(state, committed, TAPS[committed:anchor], TOKENS[committed:anchor])
        committed = anchor
        seen: list[torch.Tensor] = []

        def propose(slot: int, logits: torch.Tensor, seen: list[torch.Tensor] = seen) -> torch.Tensor:
            del slot
            seen.append(logits.clone())
            return logits.argmax()

        drafter.draft(state, anchor, TOKENS[anchor], config.dspark_block_size, propose)
        blocks[anchor] = torch.stack(seen)
    return blocks


@pytest.fixture(scope="module")
def reference_drafts() -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """The logits DeepSeek's `forward_spec` drafts each block from, by anchor, from TAPS, in bf16 and in float64."""
    config = CONFIGS[QUANTISED]
    expected, truth = (
        ReferenceV4(config, SeededWeights(config), dtype=dtype).drafts_from(TOKENS, TAPS) for dtype in PRECISIONS
    )
    return expected, truth


@pytest.mark.assertion("LEVER-1")
def test_the_drafter_on_the_loop_drafts_within_the_error_margins_and_names_its_family(reference_drafts):
    """DSpark on the tiny quantised model with each block's mixture of experts on the loop: every slot's logits, over
    blocks drafted from a filling and a wrapped window, are within MARGIN-1 of DeepSeek's `forward_spec` in float64
    and within KERNEL-1's gate of it in bf16, the draft; each block counts its experts' rows on the host once a DSpark
    layer, and the drafter's report names the reference's draft family. A weight of another slot in the loop, or each
    row of a block routed by its first row, moves slots past the margins. The grouped dispatch is refused on the CPU,
    so `node/engine/tests/gpu/test_flash_drafter.py` holds the real drafter on its served levers."""
    config = CONFIGS[QUANTISED]
    backend = CpuBackend()
    drafter = DSparkDrafter(config, SeededWeights(config), backend, LOOP)
    blocks = drafted(drafter)
    expected, truth = reference_drafts
    outside = {anchor: outside_margins(logits, expected[anchor], truth[anchor]) for anchor, logits in blocks.items()}
    assert outside == dict.fromkeys(ANCHORS)
    assert host_counts(drafter) == config.n_mtp_layers
    assert backend.report().eager == ("dspark-commit", DRAFT_VARIANT)


@pytest.mark.assertion("LEVER-2")
@pytest.mark.parametrize(
    ("model_id", "levers", "refusal"),
    [
        pytest.param(
            BF16, MoeLevers(dispatch=MoeDispatch.GROUPED), "the grouped dispatch reads fp4", id="bf16-experts"
        ),
        pytest.param(
            QUANTISED,
            MoeLevers(dispatch=MoeDispatch.GROUPED),
            r"layer 0's routed experts can't run on the fused kernel .*the device is cpu",
            id="grouped-on-the-cpu",
        ),
        pytest.param(
            QUANTISED,
            MoeLevers(dispatch=MoeDispatch.LOOP, in_graph=True),
            "dispatch reads the host, so no graph can hold it",
            id="the-loop-in-a-graph",
        ),
        pytest.param(
            QUANTISED,
            MoeLevers(dispatch=MoeDispatch.LOOP, megamoe=True),
            "loop dispatch has no bank for MegaMoE to read",
            id="megamoe-on-the-loop",
        ),
    ],
)
def test_a_lever_the_stage_cannot_serve_is_refused_when_it_is_built(model_id, levers, refusal):
    """A request no layer of the stage can serve stops the stage as it is built, naming why, instead of serving the
    loop under the lever's name: a stage that read as grouped and ran the loop would put the loop's cost into every
    measurement labelled with the lever."""
    with pytest.raises(KernelMismatchError, match=refusal):
        stage(model_id, levers, chunks=True)


@pytest.mark.assertion("LEVER-1")
@pytest.mark.parametrize(
    ("model_id", "device", "served"),
    [
        pytest.param(
            FLASH, CUDA, MoeLevers(dispatch=MoeDispatch.GROUPED, in_graph=True, megamoe=True), id="flash-on-cuda"
        ),
        pytest.param(BF16, CUDA, LOOP, id="bf16-experts-on-cuda"),
        pytest.param(FLASH, CPU, LOOP, id="flash-on-the-cpu"),
    ],
)
def test_a_stage_serves_the_fastest_levers_its_experts_and_device_allow(model_id, device, served):
    """The levers a plugin's stage serves: on a CUDA device and fp4 experts the grouped dispatch inside the step's
    graph, on the fused kernel and on MegaMoE at frames of 32 rows or more; the loop for bf16 experts and on the CPU.
    A default that left the MoE eager or sent the CPU to a CUDA kernel serves other than these."""
    assert fastest_levers(CONFIGS[model_id], device) == served
