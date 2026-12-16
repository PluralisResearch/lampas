"""MiMo-V2's DFlash drafter at the tail of the tiny configuration on the CPU against vLLM's speculator (MMODEL-3), the
summed taps a ring's stages hand the tail against `fc` over the joined taps in float64 (MTAPS-1), and the frames that
carry the summed taps of the positions a draft reads alone (MTAPS-2).

The taps are the plugin's own. A 42-token sequence is prefilled in chunks of 32 and 10 positions through eight
one-layer stages chained in one process; the residual rows of the frames after layers 0 and 3 are those layers' taps,
and the plugin's decoder layer 7 over the rows after layer 6 gives the last, since a tail sends no hidden rows. Each
cut's summed taps come from its own stages chained the same way, and on the CPU a layer's rows are the same whatever
the cut.

MMODEL-3's oracle is vLLM's speculator written out in float64 (`pluralis.testing.reference.mimo_dflash`, `ORACLE`), its
slots' logits the final rows times the output head, and its reference implementation is the same speculator rounded as
vLLM serves it in bf16 (`VLLM_BF16`); both read the raw taps and join them through `fc` themselves. The plugin's
drafter reads the ring lane's cut's summed taps as its tail hands them over, so its error includes the sum's three
roundings. Since kernels run batched, nothing is compared by bits: every slot's logits must be within the kernel rule
(`outside_kernel_rule`). The commits are 5 positions, under the 16-slot context ring, then 27, more than it holds, then
1 and 8, with a block of 7 drafts anchored after each but the third and of 3 after the third, as the tail commits a
short prompt, a long one and then the rounds that keep no draft and seven. A second row advances the long prompt's
positions 5 to 15 and commits 16 to 31, as the tail writes a prompt longer than the window (TAIL-5). MTAPS-2 runs the
ring lane's cut as `Stage`s whose frames go through each stage's frame codec, the prompt's positions a draft reads
marked by the coordinator's rule, against the same cut chained with every position's sum. Nothing of ours is faked.
"""

import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.profile import DraftingRule
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.config import MAX_SESSIONS
from pluralis.engine.coordinator.scheduler import tap_count
from pluralis.engine.executor import SessionPolicy
from pluralis.engine.frames.codec import FrameCodec, Work
from pluralis.engine.kernels.fused_experts import SharedWorkspace
from pluralis.engine.plugins.mimo_v2.attention import Rotary
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID, TINY
from pluralis.engine.plugins.mimo_v2.drafter import DraftShapeError
from pluralis.engine.plugins.mimo_v2.layer import DecoderLayer
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.mimo_v2.state import allocate_layer
from pluralis.engine.plugins.mimo_v2.weights import FC, SeededWeights
from pluralis.engine.sampling.rows import SamplingParams
from pluralis.engine.stage.stage import Stage as EngineStage
from pluralis.engine.state.pool import StatePool
from pluralis.testing.frames import hop
from pluralis.testing.manifests import profile
from pluralis.testing.reference import outside_kernel_rule
from pluralis.testing.reference.mimo_dflash import ORACLE, VLLM_BF16, slot_logits

K: Final = 7
FRAMES: Final = (32, 10)
SEQUENCE: Final = tuple(
    torch.randint(0, TINY.vocab_size, (sum(FRAMES),), generator=torch.Generator().manual_seed(1)).tolist()
)
TAPS: Final = TINY.drafter.taps
HIDDEN: Final = TINY.hidden_size
LAST: Final = TINY.num_hidden_layers - 1
type Cut = tuple[tuple[int, int], ...]
ONE_LAYER_STAGES: Final[Cut] = tuple((layer, layer + 1) for layer in range(TINY.num_hidden_layers))
LANE_CUT: Final[Cut] = ((0, 3), (3, 6), (6, TINY.num_hidden_layers))


@dataclass(frozen=True, slots=True, kw_only=True)
class Block:
    """The next `committed` positions, the first `advanced` of them advanced and the rest committed with their summed
    taps, then a block of `count` drafts anchored at the first uncommitted position."""

    committed: int
    count: int
    advanced: int = 0


# why: the block at 5 reads a context ring of 16 slots with 11 never written, a commit of 27 positions writes only the
# last 16, the block at 33 drafts 3 of its 7 slots, and the block at 41 reads a context written by three commits
BLOCKS: Final = (
    Block(committed=5, count=K),
    Block(committed=27, count=K),
    Block(committed=1, count=3),
    Block(committed=8, count=K),
)
# why: as the tail writes a 32-token prompt into a 16-slot ring (TAIL-5), positions 5 to 15 are advanced and 16 to 31
# committed, the last 16 that the full commit of 27 writes too
ADVANCED: Final = (BLOCKS[0], Block(committed=27, count=K, advanced=11), *BLOCKS[2:])
ANCHORS: Final = tuple(itertools.accumulate(block.committed for block in BLOCKS))
# why: the verify row after anchor a holds positions a to a + K, so a + K + 1 <= 256 makes 248 the last anchor
LAST_FITTING: Final = TINY.max_positions - K - 1


@dataclass(frozen=True, slots=True, kw_only=True)
class Chained:
    """A cut's stages chained over SEQUENCE: each non-tail stage's residual rows [42, hidden] and the tail's summed
    taps [42, hidden] in bf16, with the ring's manifest and the plugin that loaded its stages."""

    residuals: tuple[Tensor, ...]
    taps: Tensor
    ring: EpochManifest
    plugin: MiMoV2Plugin


def manifest(cut: Cut) -> EpochManifest:
    """A ring of one stage per layer range of `cut` at K = 7 and 32-position prompt chunks, the coordinator on the
    tail; no address is ever dialled."""
    stages = tuple(
        Stage(
            node_id=f"node-{index}",
            layer_start=start,
            layer_end=end,
            address=TcpAddress(host="127.0.0.1", port=29_800 + index),
        )
        for index, (start, end) in enumerate(cut)
    )
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=MIMO_V2_TINY_ID,
        model_layer_count=TINY.num_hidden_layers,
        stages=stages,
        coordinator_stage=len(stages) - 1,
        profile=profile(draft_length=K, prefill_chunk_positions=FRAMES[0]),
    )


@cache
def chained(cut: Cut, chunks: tuple[int, ...] = FRAMES) -> Chained:
    """The stages of `cut`, each loaded by one plugin from the ring's manifest as a node loads it, chained over
    SEQUENCE in prompt chunks of `chunks` positions, each stage handed every position's sum."""
    ring, plugin, backend = manifest(cut), MiMoV2Plugin(), CpuBackend()
    stages = [plugin.load_stage(ring, index, backend) for index in range(len(cut))]
    states = [stage.new_state(K) for stage in stages]
    residuals: list[list[Tensor]] = [[] for _ in cut[:-1]]
    taps: list[Tensor] = []
    start = 0
    for count in chunks:
        hidden = summed = None
        for stage, state, kept in zip(stages[:-1], states[:-1], residuals, strict=True):
            sent = stage.prefill(state, start, SEQUENCE[start : start + count], hidden, taps=summed)
            hidden, summed = sent.hidden, sent.taps
            assert hidden is not None
            kept.append(hidden)
        tail = stages[-1].prefill(states[-1], start, SEQUENCE[start : start + count], hidden, taps=summed)
        assert tail.taps is not None
        taps.append(tail.taps)
        start += count
    return Chained(
        residuals=tuple(torch.cat(rows) for rows in residuals), taps=torch.cat(taps), ring=ring, plugin=plugin
    )


@pytest.fixture(scope="module")
def weights() -> SeededWeights:
    """The tiny configuration's seeded weights in their served forms, every layer's and the drafter's."""
    return SeededWeights(TINY)


@pytest.fixture(scope="module")
def raw_taps(weights) -> dict[int, Tensor]:
    """The residual rows [42, hidden] in bf16 after each tapped layer, from the eight one-layer stages and, for the
    last layer, the plugin's decoder layer 7 over the rows after layer 6 with a fresh cache, frame by frame."""
    one_layer = chained(ONE_LAYER_STAGES).residuals
    device = torch.device("cpu")
    rotaries = (
        Rotary(TINY.rope_theta, TINY.rotary_dim, TINY.max_positions, device),
        Rotary(TINY.swa_rope_theta, TINY.rotary_dim, TINY.max_positions, device),
    )
    layer = DecoderLayer(TINY, weights, LAST, rotaries, SharedWorkspace())
    layer_cache = allocate_layer(TINY, LAST, K, CpuBackend().alloc)
    frames = torch.split(one_layer[LAST - 1], list(FRAMES))
    starts = (0, FRAMES[0])
    last = [
        layer(rows, torch.arange(start, start + len(rows)), layer_cache)
        for start, rows in zip(starts, frames, strict=True)
    ]
    return {**{tap: one_layer[tap] for tap in TAPS if tap != LAST}, LAST: torch.cat(last)}


def partial_sums(cut: Cut, raw: Mapping[int, Tensor], fc: Tensor) -> list[Tensor]:
    """The exact running sum in float64 [42, hidden] after each stage of `cut` that holds a tap: each tap's rows times
    its block of `fc`, the hidden-wide columns at the tap's place in the drafter's tap order, summed over every tap
    held up to that stage."""
    total = torch.zeros(len(SEQUENCE), HIDDEN, dtype=torch.float64)
    sums = []
    for start, end in cut:
        held = [order for order, tap in enumerate(TAPS) if start <= tap < end]
        for order in held:
            block = fc[:, order * HIDDEN : (order + 1) * HIDDEN].double()
            total = total + raw[TAPS[order]].double() @ block.T
        if held:
            sums.append(total)
    return sums


@pytest.mark.assertion("MTAPS-1")
@pytest.mark.parametrize(
    "cut",
    [
        pytest.param(((0, 8),), id="one-stage-holding-every-tap"),
        pytest.param(((0, 4), (4, 8)), id="head-holding-taps-0-and-3"),
        pytest.param(((0, 3), (3, 8)), id="tail-holding-taps-3-and-7"),
        pytest.param(LANE_CUT, id="one-tap-a-stage"),
        pytest.param(ONE_LAYER_STAGES, id="eight-stages-bodies-without-taps"),
    ],
)
def test_the_tails_summed_taps_are_fc_over_the_joined_taps_within_one_rounding_per_producing_stage(
    weights, raw_taps, cut
):
    """Each row of the summed taps the tail hands its drafter is within one bf16 rounding per stage that holds a tap
    of `fc` over the joined raw taps in float64: at most bf16's epsilon times the largest entry of that row of the
    running sum each such stage sends, which covers a half-unit rounding of every entry and the fp32 products. A tap
    summed twice or dropped, the wrong block of `fc` for a tap, a body that sends its own share without the sum it
    received or a body without taps that drops the sum, each move a row by about a whole tap's share."""
    sums = partial_sums(cut, raw_taps, weights.tensor(FC))
    epsilon = torch.finfo(torch.bfloat16).eps
    bound = sum(epsilon * partial.abs().amax(dim=1) for partial in sums)
    error = (chained(cut).taps.double() - sums[-1]).abs().amax(dim=1)
    worst = float((error / bound).max())
    assert worst <= 1, f"a row's error is {worst:.2f} times its bound over {len(sums)} producing stages"


# why: DFlash's 16-position window over the 42-token prompt starts at position 26, so a draft reads 26 to 41 alone
WINDOW_START: Final = 26
# units: bytes; a frame of the lane's prompt chunks fits well inside, its hidden rows of 32 positions 16,384 of them
SEND_BUFFER_BYTES: Final = 1 << 16


@dataclass(frozen=True, slots=True, kw_only=True)
class Served:
    """The lane's cut served one prompt as `Stage`s with each hop through the frame codecs: each chunk's tap count,
    each hop's payload bytes over the prompt, and the tail's summed taps at the marked positions, joined in order."""

    counts: tuple[int, ...]
    payloads: tuple[int, ...]
    marked: Tensor


def served(chunks: tuple[int, ...]) -> Served:
    """SEQUENCE as one session's 42-token prompt at K = 7 through the lane cut's stages, each a `Stage` with its state
    pool as a node builds it, in prompt chunks of `chunks` positions, each row's tap count the coordinator's rule's at
    the drafter's window, each hop encoded by the sender's codec and decoded by the receiver's."""
    reference = chained(LANE_CUT, chunks)
    ring, plugin, backend = reference.ring, reference.plugin, CpuBackend()
    spec, window = plugin.spec(MIMO_V2_TINY_ID), plugin.load_drafter(ring, backend).window
    models = [plugin.load_stage(ring, index, backend) for index in range(len(LANE_CUT))]
    stages = [
        EngineStage(model, StatePool(model, K, MAX_SESSIONS.value, recurrent=False), backend) for model in models
    ]
    codecs = [FrameCodec(spec, head=index == 0, copies=backend) for index in range(len(stages))]
    policy = SessionPolicy(
        seed=1,
        namespace=1,
        params=SamplingParams(temperature=1.0, top_p=1.0),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=K,
        prompt_length=len(SEQUENCE),
        max_new_tokens=8,
        stop_token_ids=(),
    )
    counts: list[int] = []
    payloads = [0] * (len(stages) - 1)
    marked: list[Tensor] = []
    start = 0
    for plan_id, count in enumerate(chunks, start=1):
        tapped = tap_count(policy, Operation.PREFILL, start, count, window)
        row = PlanRow(
            session_id="s-1",
            session_epoch=1,
            start_position=start,
            position_count=count,
            tap_count=tapped,
            token_ids=SEQUENCE[start : start + count],
        )
        plan = Plan(
            ring_epoch=1,
            fencing_token=1,
            plan_id=plan_id,
            operation=Operation.PREFILL,
            rows=(row,),
            released_sessions=(),
        )
        work = Work(plan=plan, stamps=(), arrival_us=0, received=b"", read_rows=None)
        for index, stage in enumerate(stages[:-1]):
            buffer = memoryview(bytearray(SEND_BUFFER_BYTES))
            work, sent = hop(codecs[index], codecs[index + 1], plan, stage.execute(work), buffer)
            payloads[index] += sent
        taps = stages[-1].execute(work).taps
        assert taps is not None
        counts.append(tapped)
        marked.append(taps[count - tapped :])
        start += count
    return Served(counts=tuple(counts), payloads=tuple(payloads), marked=torch.cat(marked))


@pytest.mark.assertion("MTAPS-2")
@pytest.mark.parametrize(
    ("chunks", "counts"),
    [
        pytest.param((32, 10), (6, 10), id="a-chunk-straddling-the-windows-start"),
        pytest.param((10, 32), (0, 16), id="a-frame-without-taps-then-a-chunk-wider-than-the-window"),
    ],
)
def test_frames_carry_the_sums_a_draft_reads_alone_with_the_bits_every_sum_travelling_gives(chunks, counts):
    """The tail's summed taps at positions 26 to 41, the ones a draft reads, equal by bits those of the same stages
    chained at the same chunk widths with every position's sum handed on, and each hop carries 42 positions' hidden
    rows and 16 positions' sums, 256 bf16 values each, 29,696 bytes, where every position's sum is 43,008. A frame that
    still carries every sum fails the bytes; a received sum copied into a row's leading positions, or a codec that
    sends a row's leading sums, moves a marked sum; a count taken from anything but the plan is refused as a payload
    mismatch."""
    result = served(chunks)
    assert result.counts == counts
    assert result.payloads == (29_696, 29_696)
    assert torch.equal(result.marked, chained(LANE_CUT, chunks).taps[WINDOW_START:])


@dataclass(frozen=True, slots=True, kw_only=True)
class Drafted:
    """What the plugin's drafter gave over BLOCKS: each slot's logits [vocab] in fp32 in block order, the slots each
    block's `propose` saw in the order it saw them, and each block's drafts."""

    logits: Tensor
    slots: tuple[tuple[int, ...], ...]
    drafts: tuple[tuple[int, ...], ...]


def drafted(chain: Chained, blocks: tuple[Block, ...]) -> Drafted:
    """The tail's drafter, loaded by the plugin that loaded the chain's stages, advancing and committing the chain's
    summed taps and drafting each block of `blocks` through a `propose` that keeps each slot's logits and returns 100 +
    the slot."""
    drafter = chain.plugin.load_drafter(chain.ring, CpuBackend())
    state = drafter.new_state()
    logits: list[Tensor] = []
    slots: list[tuple[int, ...]] = []
    drafts: list[tuple[int, ...]] = []
    start = 0
    for block in blocks:
        end, written = start + block.committed, start + block.advanced
        if block.advanced:
            drafter.advance(state, start, block.advanced)
        drafter.commit(state, written, chain.taps[written:end], SEQUENCE[written:end])
        seen: list[int] = []

        def propose(slot: int, slot_logits: Tensor, seen: list[int] = seen) -> Tensor:
            seen.append(slot)
            logits.append(slot_logits)
            return torch.tensor(100 + slot)

        drafts.append(tuple(drafter.draft(state, end, SEQUENCE[end], block.count, propose).tolist()))
        slots.append(tuple(seen))
        start = end
    return Drafted(logits=torch.stack(logits), slots=tuple(slots), drafts=tuple(drafts))


@pytest.mark.assertion("MMODEL-3")
@pytest.mark.parametrize(
    "blocks",
    [pytest.param(BLOCKS, id="every-position-committed"), pytest.param(ADVANCED, id="positions-5-to-15-advanced")],
)
def test_dflash_slot_logits_are_within_the_kernel_rule_of_vllms_speculator(weights, raw_taps, blocks):
    """After commits of 5, 27, 1 and 8 positions of the ring lane's summed taps, or the 27 as an advance of positions 5
    to 15 and a commit of 16 to 31 as the tail writes a prompt longer than the window, every slot's logits of the
    blocks anchored at 5, 32, 33 and 41 are within 4 times the bf16 speculator's own error of the oracle (vLLM's
    speculator in float64), the block of 3 drafts held to the first 3 slots of the full block; and each block calls
    `propose` once a slot, in slot order, for its first `count` slots only, and returns its choices in that order. A
    dropped sink or value scale, the window off by one, the mask's row taken from the vocabulary's embedding, a context
    key from the wrong ring slot, a block before the ring fills reading its never-written slots, a shorter block for
    fewer drafts, or a tap's block of `fc` swapped moves a slot far past the bf16 drafter's rounding; a drafter that
    drafts every slot for 3 would draw past the sampler's stream for the round. In the advanced row, an advance that
    counts other than its positions gets the commit after it refused."""
    plugin = drafted(chained(LANE_CUT), blocks)
    reference, oracle = (
        torch.cat(
            [
                slot_logits(TINY, weights, raw_taps, anchor, SEQUENCE[anchor], precision)[: block.count]
                for anchor, block in zip(ANCHORS, BLOCKS, strict=True)
            ]
        )
        for precision in (VLLM_BF16, ORACLE)
    )
    assert outside_kernel_rule(plugin.logits, reference, oracle) is None
    assert plugin.slots == ((0, 1, 2, 3, 4, 5, 6), (0, 1, 2, 3, 4, 5, 6), (0, 1, 2), (0, 1, 2, 3, 4, 5, 6))
    assert plugin.drafts == (
        (100, 101, 102, 103, 104, 105, 106),
        (100, 101, 102, 103, 104, 105, 106),
        (100, 101, 102),
        (100, 101, 102, 103, 104, 105, 106),
    )


@pytest.mark.assertion("MCONTEXT-1")
def test_the_drafter_drafts_a_block_only_when_its_verify_row_fits_the_context():
    """At K = 7 in the 256-position context, anchor 248 is the last whose verify row, the anchor and seven drafts at
    positions 248 to 255, fits, and the drafter drafts 7 there; after position 248's commit it refuses the block at
    249 by name, whose row would reach position 256 and which the tail's frame codec would refuse (QCONTEXT-1). The
    commits are the lane cut's 42 summed taps over and over, since the guard reads no tap. A guard one position looser
    hands the coordinator a block whose verify frame the stages refuse, and one position stricter drops the context's
    last block."""
    chain = chained(LANE_CUT)
    drafter = chain.plugin.load_drafter(chain.ring, CpuBackend())
    taps, tokens = chain.taps.repeat(6, 1), SEQUENCE * 6
    state = drafter.new_state()
    drafter.commit(state, 0, taps[:LAST_FITTING], tokens[:LAST_FITTING])
    drafts = drafter.draft(state, LAST_FITTING, tokens[LAST_FITTING], K, lambda _, logits: logits.argmax())
    drafter.commit(state, LAST_FITTING, taps[LAST_FITTING : LAST_FITTING + 1], tokens[LAST_FITTING : LAST_FITTING + 1])
    with pytest.raises(DraftShapeError, match="from anchor 249 ends at position 257, past the 256-position context"):
        drafter.draft(state, LAST_FITTING + 1, tokens[LAST_FITTING + 1], K, lambda _, logits: logits.argmax())
    assert len(drafts) == K
