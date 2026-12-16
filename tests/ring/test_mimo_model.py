"""The tiny MiMo-V2 on the CPU against Xiaomi's own model (MMODEL-1), a rejected draft and an ended session leaving no
state and a step rerun over its own buffers sending the same rows (MSLOT-1), and the rings the plugin refuses
(MPARTITION-1).

The oracle is Xiaomi's `modeling_mimo_v2.py` at revision 73875d00, driven by `pluralis.testing.reference.mimo_v2` on
the plugin's own seeded weights, dequantised, with the served activation quantisation (fp32 scales into an FP8
projection, power-of-two scales into a routed expert's MXFP4 one): once in bf16, the reference implementation, and once
in float64, the oracle of the declared algorithm. Since kernels run batched, nothing is compared by bits: each row of
the plugin's must be within the kernel rule (`outside_kernel_rule`), its largest error against the float64 model at
most 4 times the bf16 model's own on that row. The sequence is a 70-token prompt in prompt chunks of 32, 32 and 6
positions, then 30 positions in five verify-shaped frames of K + 1 = 4 and ten frames of one, through the ring lane's
three stages chained in one process, so the window layers' 40-slot rings wrap twice and the global layers read every
position. The rule catches a window off by one, a dropped sink or value scale, the rotary embedding on the wrong 64
dimensions and a missing correction bias, each checked by planting it. Two errors stay inside the rule there, so
they're held closer: the router's picks and weights, whose missing renormalisation moves a row less than 4 times the
bf16 model's own error, are held to the error margins of Xiaomi's router on the same rows, and a routed expert's input
scales, which a layer's other rounding hides, to Xiaomi's projection on the same rows. Moving the combine's weight
before `down_proj` changes only rounding, so no test claims it. Every stage is the plugin's, loaded from a ring's
manifest as a node loads it. Nothing of ours is faked.
"""

from collections.abc import Callable, Hashable
from pathlib import Path
from typing import Final, override

import pytest
import torch

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.backends.cuda_graphs import WARMUP_RUNS
from pluralis.engine.kernels import mimo_layer
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID, MIMO_V26_PRO_RL, MIMO_V26_PRO_RL_ID, ROUTED, TINY
from pluralis.engine.plugins.mimo_v2.model import FrameWidthError
from pluralis.engine.plugins.mimo_v2.moe import RoutedExperts
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.mimo_v2.slots import Slot
from pluralis.engine.plugins.mimo_v2.state import PROMPT_CHUNK
from pluralis.engine.plugins.mimo_v2.weights import LAYERS, SeededWeights
from pluralis.engine.plugins.partition import PartitionError
from pluralis.engine.ports import GraphVariant, StageModelPort, StageOutput
from pluralis.testing.manifests import profile
from pluralis.testing.reference import outside_kernel_rule, outside_margins
from pluralis.testing.reference.mimo_v2 import ReferenceMiMo, ReferenceRows, reference_expert, reference_router

K: Final = 3
PROMPT_CHUNKS: Final = (32, 32, 6)
# why: verify-shaped frames of K + 1 and decode frames of one after the prompt, 100 positions in all, which wrap the
# window layers' rings of 8 + max(K + 1, 32) = 40 slots twice
FRAMES: Final = (*PROMPT_CHUNKS, *(K + 1,) * 5, *(1,) * 10)
SEQUENCE: Final = tuple(
    torch.randint(0, TINY.vocab_size, (sum(FRAMES),), generator=torch.Generator().manual_seed(6)).tolist()
)
# why: the ring lane's cuts: a head with the dense global layer and two window layers, a body opening on global layer
# 3, and a tail ending on global layer 7
STAGES: Final = ((0, 3), (3, 6), (6, TINY.num_hidden_layers))
# why: each decode frame after the prompt is K + 1 wide with its last 4, 1, 1, 2, 2, 3 and 3 tokens rejected, twice
# over, so the next frame starts at the first rejected position: every rewind depth from 1 to K + 1 leads into a frame
# whose kept rows are compared, and the kept rows take the sequence to position 94, past the window rings' second wrap
# at 80
REJECTED: Final = (4, 1, 1, 2, 2, 3, 3) * 2


def manifest(
    *ranges: tuple[int, int],
    coordinator: int | None = None,
    model_id: str = MIMO_V2_TINY_ID,
    layers: int = TINY.num_hidden_layers,
    chunk: int = PROMPT_CHUNK,
    draft_length: int = K,
) -> EpochManifest:
    """A ring of one stage per layer range at K = 3 unless named, the coordinator on the tail unless named; no
    address is ever dialled."""
    stages = tuple(
        Stage(
            node_id=f"node-{index}",
            layer_start=start,
            layer_end=end,
            address=TcpAddress(host="127.0.0.1", port=29_700 + index),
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
        profile=profile(draft_length=draft_length, prefill_chunk_positions=chunk),
    )


def loaded(ring: EpochManifest, backend: CpuBackend) -> list[StageModelPort]:
    """Each stage of `ring` as the plugin loads it for a node."""
    return [MiMoV2Plugin().load_stage(ring, index, backend) for index in range(len(ring.stages))]


def chained(stages: list[StageModelPort], frames: tuple[int, ...]) -> list[torch.Tensor]:
    """Each stage's output over SEQUENCE in `frames`: the residual rows of the head's and the body's frames and the
    tail's logits, the prompt chunks through `prefill` and the rest through `run`."""
    states = [stage.new_state(K) for stage in stages]
    outputs: list[list[torch.Tensor]] = [[] for _ in stages]
    start = 0
    for index, count in enumerate(frames):
        hidden = taps = None
        for stage, state, kept in zip(stages, states, outputs, strict=True):
            compute = stage.prefill if index < len(PROMPT_CHUNKS) else stage.run
            output = compute(state, start, SEQUENCE[start : start + count], hidden, taps=taps)
            hidden, taps = output.hidden, output.taps
            sent = output.hidden if output.hidden is not None else output.logits
            assert sent is not None
            kept.append(sent)
        start += count
    return [torch.cat(parts) for parts in outputs]


@pytest.fixture(scope="module")
def weights() -> SeededWeights:
    """The tiny configuration's seeded weights in their served forms."""
    return SeededWeights(TINY)


@pytest.fixture(scope="module")
def plugin_rows() -> list[torch.Tensor]:
    """The three chained stages' outputs over the sequence."""
    return chained(loaded(manifest(*STAGES), CpuBackend()), FRAMES)


@pytest.fixture(scope="module")
def references(weights) -> tuple[ReferenceRows, ReferenceRows]:
    """Xiaomi's model over the same frames, in bf16 and in float64."""
    bf16, float64 = (ReferenceMiMo(TINY, weights, dtype) for dtype in (torch.bfloat16, torch.float64))
    return bf16.rows(SEQUENCE, FRAMES), float64.rows(SEQUENCE, FRAMES)


@pytest.mark.assertion("MMODEL-1")
@pytest.mark.parametrize(
    "stage",
    [0, 1, 2],
    ids=["head stage [0, 3) hidden rows", "body stage [3, 6) with global layer 3", "tail stage [6, 8) logits"],
)
def test_each_stage_is_within_the_kernel_rule_of_xiaomis_model(plugin_rows, references, stage):
    """Every prompt and decode row a stage sends is within 4 times the bf16 reference's own error of Xiaomi's model in
    float64: wrong layer math (the rotary embedding on other dimensions, a window off by one, a dropped sink or value
    scale, a missing correction bias, a wrong softmax scale) moves rows far past the bf16 model's rounding."""
    bf16, float64 = references
    layer_end = STAGES[stage][1]
    tail = layer_end == TINY.num_hidden_layers
    reference = bf16.logits if tail else bf16.layers[layer_end - 1]
    oracle = float64.logits if tail else float64.layers[layer_end - 1]
    assert outside_kernel_rule(plugin_rows[stage], reference, oracle) is None


def over_the_experts(picked: torch.Tensor, weights: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """A router's picks [n, picks] and weights [n, picks] as one row a token over the experts, [n, experts] in `dtype`,
    each pick's weight in its expert's column and zero elsewhere, so a pick of another expert puts a whole weight into
    the row's error, as the gpu lane's MKERNEL-1 holds the router."""
    return torch.zeros(len(picked), TINY.n_routed_experts, dtype=dtype).scatter(1, picked, weights.detach().to(dtype))


@pytest.mark.assertion("MMODEL-1")
def test_the_router_picks_and_weighs_experts_within_the_error_margins_of_xiaomis_router(weights):
    """On the same 64 rows, each routed layer's picks and weights, one row a token over the experts, are within
    MARGIN-1 of Xiaomi's router as the model's float64 run holds it and within KERNEL-1's gate of it as the bf16 run
    does. Xiaomi's router scores in fp32 at either precision and the float64 run adds the correction bias in float64,
    so a near tie of two experts' choice scores the oracle breaks the other way puts a whole weight into the bf16 run's
    own error on that row and lets either pick through, while any other pick of another expert puts a whole weight
    past 4 times the floor of 4 fp32 ulps. A correction bias left in the weights, weights not renormalised, or a bias
    left out of the pick each fail."""
    rows = torch.randn(1, 64, TINY.hidden_size, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    outside = {}
    for layer in (index for index, kind in enumerate(TINY.mlp_types) if kind == ROUTED):
        gate = f"{LAYERS}{layer}.mlp.gate."
        bias = weights.tensor(f"{gate}e_score_correction_bias")
        picked, weight = mimo_layer.route(rows[0], weights.tensor(f"{gate}weight"), bias, TINY.num_experts_per_tok)
        expected = over_the_experts(*reference_router(TINY, weights, layer)(rows), torch.float32)
        truth = over_the_experts(*reference_router(TINY, weights, layer).double()(rows.double()), torch.float64)
        outside[layer] = outside_margins(over_the_experts(picked, weight, torch.float32), expected, truth)
    assert outside == dict.fromkeys(outside)


@pytest.mark.assertion("MMODEL-1")
def test_a_routed_expert_quantises_its_input_under_power_of_two_scales(weights):
    """On the same 64 rows, quantised as a layer quantises its routed block's input, expert 0's SwiGLU from its bank
    is within the kernel rule of Xiaomi's expert with each input quantised to E4M3 under power-of-two scales, the W4A8
    the October ring ran: fp32 scales, the dense projections' recipe, put the rows past the rule."""
    rows = torch.randn(64, TINY.hidden_size, generator=torch.Generator().manual_seed(8)).to(torch.bfloat16)
    values, scales = mimo_layer.quantise(rows, RoutedExperts.scales)
    bank = weights.bank(f"{LAYERS}1.mlp.")
    expert_zero = torch.zeros(64, 1, dtype=torch.int64)
    plugin = mimo_layer.experts(values, scales, expert_zero, bank)
    reference = reference_expert(TINY, weights, 1, 0, torch.float32)(rows)
    oracle = reference_expert(TINY, weights, 1, 0, torch.float64)(rows.double())
    assert outside_kernel_rule(plugin, reference, oracle) is None


def logits_of(output: StageOutput) -> torch.Tensor:
    """The tail's logits of a frame."""
    assert output.logits is not None
    return output.logits


@pytest.mark.assertion("MSLOT-1")
def test_a_session_rewound_to_each_depth_of_rejected_drafts_keeps_a_clean_sessions_rows(references):
    """A session on one stage of all eight layers runs the prompt, then frames of K + 1 whose last 4, 1, 2 or 3 tokens
    are replaced, each next frame starting at the first replaced position; beside it a second session runs the same
    frames with the true tokens. Every kept row's logits equal the clean session's exactly, so a replaced row never
    moves an earlier row of its frame and no rejected key or value stays in a global row or a window slot through a
    rewind of 1 to K + 1 positions and the rings' second wrap. Every kept row is also within the kernel rule of
    Xiaomi's model, which never rewinds, so a fault both sessions share fails it when it moves a row past 4 times the
    bf16 model's own error, as a wrong token written at a rewind's first position does. A frame-wide activation scale,
    or a rewind that skips rewriting a position already written, fails it. Unverified: a read of the wrong window slot
    after a rewind, shared by both sessions, which moves a row by less than that bound."""
    bf16, float64 = references
    (stage,) = loaded(manifest((0, TINY.num_hidden_layers)), CpuBackend())
    clean, dirty = stage.new_state(K), stage.new_state(K)
    start = 0
    for count in PROMPT_CHUNKS:
        stage.prefill(clean, start, SEQUENCE[start : start + count], None)
        stage.prefill(dirty, start, SEQUENCE[start : start + count], None)
        start += count
    first, kept_rows = start, []
    for rejected in REJECTED:
        tokens = list(SEQUENCE[start : start + K + 1])
        kept = K + 1 - rejected
        replaced = tokens[:kept] + [(token + 1) % TINY.vocab_size for token in tokens[kept:]]
        expected = logits_of(stage.run(clean, start, tokens, None))
        actual = logits_of(stage.run(dirty, start, replaced, None))
        assert torch.equal(actual[:kept], expected[:kept]), f"the frame at position {start}, {rejected} rejected"
        kept_rows.append(actual[:kept])
        start += kept
    rows = torch.cat(kept_rows)
    assert outside_kernel_rule(rows, bf16.logits[first:start], float64.logits[first:start]) is None


@pytest.mark.assertion("MSLOT-1")
def test_a_released_slot_comes_back_to_the_next_session_fresh_over_the_same_tensors():
    """A session runs a prompt chunk and a verify frame and ends; the next session gets a slot whose every cache
    tensor holds its descriptor's value, as a never-used one does, at the address the first session's had. A slot
    handed back without its reset would leave the first session's keys for a reader that reads before it writes, as
    DFlash's context rings will; a stage that made each session a new slot would capture the slot's graphs again for
    every session on a GPU, until the backend's bound on live graphs refused the next."""
    (stage,) = loaded(manifest((0, TINY.num_hidden_layers)), CpuBackend())
    first = stage.new_state(K)
    stage.prefill(first, 0, SEQUENCE[:PROMPT_CHUNK], None)
    stage.run(first, PROMPT_CHUNK, SEQUENCE[PROMPT_CHUNK : PROMPT_CHUNK + K + 1], None)
    assert isinstance(first, Slot)
    addresses = [tensor.data_ptr() for _, tensor in first.state]
    stage.release_state(first)
    second = stage.new_state(K)
    assert isinstance(second, Slot)
    assert [tensor.data_ptr() for _, tensor in second.state] == addresses
    assert all(bool((tensor == descriptor.fill).all()) for descriptor, tensor in second.state)


class _RerunningBackend(CpuBackend):
    """The CPU backend running each graph step as the CUDA graph backend runs a step it captures: its warm-up runs
    and then the replay, all over the slot's same buffers. Every other call runs once."""

    @override
    def forward[**P, R](self, variant: Hashable, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        if isinstance(variant, GraphVariant):
            for _ in range(WARMUP_RUNS):
                super().forward(variant, fn, *args, **kwargs)
        return super().forward(variant, fn, *args, **kwargs)


def sent_of(output: StageOutput) -> tuple[torch.Tensor, ...]:
    """What a stage sends of a frame: the head's or the body's hidden rows and running sums, each position's, or the
    tail's logits and taps."""
    assert output.taps is not None
    if output.hidden is not None:
        return (output.hidden, output.taps)
    assert output.logits is not None
    return (output.logits, output.taps)


def everything_sent(stages: list[StageModelPort], frames: tuple[int, ...]) -> list[torch.Tensor]:
    """What the chained stages send over SEQUENCE in `frames`, each part joined over the frames: the head's and the
    body's hidden rows and running sums, the tail's logits and the tail's taps."""
    states = [stage.new_state(K) for stage in stages]
    sent: list[list[tuple[torch.Tensor, ...]]] = [[] for _ in stages]
    start = 0
    for index, count in enumerate(frames):
        hidden = taps = None
        for stage, state, kept in zip(stages, states, sent, strict=True):
            compute = stage.prefill if index < len(PROMPT_CHUNKS) else stage.run
            output = compute(state, start, SEQUENCE[start : start + count], hidden, taps=taps)
            hidden, taps = output.hidden, output.taps
            kept.append(sent_of(output))
        start += count
    return [torch.cat(part) for kept in sent for part in zip(*kept, strict=True)]


@pytest.mark.assertion("MSLOT-1")
def test_a_step_run_again_over_its_own_buffers_sends_what_one_run_sends():
    """The ring lane's three stages, each step run four times over its slot's buffers, as the CUDA graph backend's
    three warm-up runs and its replay run a step it captures, send every hidden row, running sum, logit and tap of a
    prompt, a verify frame and a decode frame exactly as stages that run each step once (REPEAT), so a rerun over the
    slot's buffers changes nothing a stage sends: no step reads a frame buffer it writes, and its cache writes repeat.
    A stage whose running sum left in the buffer it arrived in would add its taps' product once a run and fail it on
    the body and the tail, which hold taps 3 and 7."""
    frames = (*PROMPT_CHUNKS, K + 1, 1)
    once = everything_sent(loaded(manifest(*STAGES), CpuBackend()), frames)
    replayed = everything_sent(loaded(manifest(*STAGES), _RerunningBackend()), frames)
    parts = (
        "the head's hidden rows",
        "the head's running sums",
        "the body's hidden rows",
        "the body's running sums",
        "the tail's logits",
        "the tail's taps",
    )
    assert [part for part, a, b in zip(parts, replayed, once, strict=True) if not torch.equal(a, b)] == []


@pytest.mark.assertion("MSLOT-1")
@pytest.mark.parametrize("entry", ["prefill", "run"], ids=["a-prompt-chunk", "a-decode-frame"])
def test_a_frame_wider_than_the_rings_were_sized_for_is_refused_before_any_layer_runs(entry: str):
    """A frame of 33 positions, one past the widest a session at K = 3 sends (a 32-position prompt chunk), is refused
    by name through both entry points and leaves every cache as allocated, all zeros, so no layer ran: the window
    rings hold 8 + 32 slots, sized for frames of up to 32, and from 34 positions on a frame would overwrite slots its
    first rows read and send wrong rows with no error. The 32-position chunks of the other tests run."""
    (stage,) = loaded(manifest((0, TINY.num_hidden_layers)), CpuBackend())
    state = stage.new_state(K)
    with pytest.raises(FrameWidthError, match=r"^a frame of 33 positions is wider than the 32 "):
        getattr(stage, entry)(state, 0, SEQUENCE[: PROMPT_CHUNK + 1], None)
    assert isinstance(state, Slot)
    assert not any(cache.keys.any() or cache.values.any() for cache in state.caches)


@pytest.mark.assertion("MPARTITION-1")
@pytest.mark.parametrize(
    ("ring", "reason"),
    [
        pytest.param(manifest((0, 8), model_id="mimo-v2-other"), "unknown_model", id="another-model"),
        pytest.param(
            manifest((0, 35), (35, 71), model_id=MIMO_V26_PRO_RL_ID, layers=MIMO_V26_PRO_RL.num_hidden_layers + 1),
            "layer_count_mismatch",
            id="mimo-v2.6-pro-rl-at-71-layers",
        ),
        pytest.param(manifest(*STAGES, coordinator=0), "coordinator_not_tail", id="coordinator-on-head"),
        pytest.param(manifest(*STAGES, draft_length=8), "draft_length_above_block", id="k-of-8"),
        pytest.param(manifest(*STAGES, chunk=PROMPT_CHUNK + 1), "prefill_chunk_above_ring", id="chunk-of-33"),
    ],
)
def test_a_ring_the_plugin_cannot_serve_is_refused_by_name_before_a_file_is_read(
    tmp_path: Path, ring: EpochManifest, reason: str
):
    """A stage of a ring the plugin cannot serve is refused by its reason before any layer is built or checkpoint file
    read, from a plugin given an empty folder: another model's weights; MiMo-V2.6-Pro-RL at 71 layers, whose load would
    otherwise look for its index in the folder or read layers it doesn't have; a coordinator off the tail, which
    holds the output head DFlash drafts through; K = 8, one past the 7 drafts DFlash's block of 8 holds after its
    anchor, which only the tail's drafter would otherwise refuse, after every other stage had loaded; and a prompt
    chunk wider than the window rings are sized for, which a stage refuses at its first chunk. The ring lane's own
    partition at K = 3 and 32-position chunks loads in the tests above."""
    with pytest.raises(PartitionError, match=rf"^{reason}: "):
        MiMoV2Plugin(tmp_path).load_stage(ring, 0, CpuBackend())
