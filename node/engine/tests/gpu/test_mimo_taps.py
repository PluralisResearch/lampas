"""MiMo-V2's summed taps on a CUDA device, each stage's sum from its own captured step (MTAPS-1), and the frames that
carry the sums of the positions a draft reads alone (MTAPS-2), in the gpu lane.

On the CPU a tap's product widens both operands to fp32 (`slots._tap_product`), and the ring lane's MTAPS-1 holds that
path; on CUDA the step runs one bf16 product with fp32 output, which only this lane reaches. The tiny MiMo-V2 is cut
into [0, 1) holding tap 0, [1, 3) holding none, [3, 4) holding tap 3 and the tail [4, 8), and its first three stages
load on the GPU with graphs, each on a backend of its own as each stage process has one. Each of the three ends on its
tapped layer when it holds one, so the residual rows its frames carry are the rows its tap multiplies, and its sum is
checked from its own frames: the head's against tap 0's rows times its block of `fc` in float64, the third stage's
against the sum it received plus tap 3's rows times its block, each row within one bf16 rounding (bf16's epsilon times
the row's largest entry), and the tapless stage's sum equal to the one it received, byte for byte. Tap 7 multiplies
rows inside the tail, which sends none, so the tail's product is the ring lane's to hold.

MTAPS-2 runs the same three stages as `Stage`s, each hop through the sender's and the receiver's frame codecs into a
page-locked send buffer, the prompt's positions a draft reads marked by the coordinator's rule, against the same
stages handed every position's sum. On CUDA alone the zero fill and the copy of the received sums into the step's
static input could run after the graph's replay, and the codec's narrowed rows are copied to the host by the row
copies, so this lane holds both.
"""

from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.cli.ring_cut import RingModel
from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.profile import DraftingRule
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.config import MAX_SESSIONS
from pluralis.engine.coordinator.scheduler import tap_count
from pluralis.engine.executor import SessionPolicy
from pluralis.engine.frames.codec import FrameCodec, Work
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID, TINY
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.mimo_v2.state import PROMPT_CHUNK
from pluralis.engine.plugins.mimo_v2.weights import FC, SeededWeights
from pluralis.engine.ports import StageModelPort
from pluralis.engine.sampling.rows import SamplingParams
from pluralis.engine.stage.stage import Stage
from pluralis.engine.state.pool import StatePool
from pluralis.testing.frames import hop
from pluralis.testing.manifests import RingStage, manifest, profile

CUDA: Final = torch.device("cuda", 0)
K: Final = 3
CUTS: Final = ((0, 1), (1, 3), (3, 4), (4, TINY.num_hidden_layers))
# why: two prompt chunks, then a verify frame of K + 1 and a decode frame of one, so the steps of four widths run
PROMPT_CHUNKS: Final = (PROMPT_CHUNK, 10)
FRAMES: Final = (*PROMPT_CHUNKS, K + 1, 1)
SEQUENCE: Final = tuple(
    torch.randint(0, TINY.vocab_size, (sum(FRAMES),), generator=torch.Generator().manual_seed(8)).tolist()
)
HIDDEN: Final = TINY.hidden_size
# why: DFlash's 16-position window over the 42-token prompt starts at position 26, and every decode position is read
FIRST_MARKED: Final = 26
# units: bytes; a frame of the prompt chunk of 32 positions fits well inside, its hidden rows 16,384 of them
SEND_BUFFER_BYTES: Final = 1 << 16


def ring() -> EpochManifest:
    """The ring of CUTS at K = 3 and prompt chunks of PROMPT_CHUNK positions; no address is ever dialled."""
    stages = [
        RingStage(node_id=f"node-{index}", address=f"127.0.0.1:{9 + index}", layer_start=start, layer_end=end)
        for index, (start, end) in enumerate(CUTS)
    ]
    return manifest(
        stages,
        model=RingModel(
            model_id=MIMO_V2_TINY_ID,
            layers=TINY.num_hidden_layers,
            partition=tuple((stage.node_id, stage.layer_start, stage.layer_end) for stage in stages),
        ),
        execution=profile(draft_length=K, prefill_chunk_positions=PROMPT_CHUNK),
    )


def first_three(cut: EpochManifest) -> list[tuple[StageModelPort, CudaBackend]]:
    """The ring's first three stages, each loaded on the GPU with graphs on a backend of its own."""
    bound = MiMoV2Plugin().graph_count
    backends = [CudaBackend(CUDA, graphs=True, graph_bound=bound(cut, index)) for index in range(3)]
    return [(MiMoV2Plugin().load_stage(cut, index, backend), backend) for index, backend in enumerate(backends)]


def frames_sent() -> list[tuple[Tensor, Tensor]]:
    """The hidden rows and the running sums [positions, hidden] in bf16 each of the first three stages sends over
    FRAMES, joined and copied to the host, each stage handed every position's sum: the prompt chunks through
    `prefill` and the rest through `run`."""
    loaded = [stage for stage, _ in first_three(ring())]
    states = [stage.new_state(K) for stage in loaded]
    sent: list[list[tuple[Tensor, Tensor]]] = [[] for _ in loaded]
    start = 0
    for index, count in enumerate(FRAMES):
        hidden = summed = None
        for stage, state, kept in zip(loaded, states, sent, strict=True):
            compute = stage.prefill if index < len(PROMPT_CHUNKS) else stage.run
            output = compute(state, start, SEQUENCE[start : start + count], hidden, taps=summed)
            hidden, summed = output.hidden, output.taps
            assert hidden is not None
            assert summed is not None
            kept.append((hidden.cpu(), summed.cpu()))
        start += count
    return [(torch.cat([rows for rows, _ in frames]), torch.cat([sums for _, sums in frames])) for frames in sent]


def block_of(tap: int) -> Tensor:
    """Tap `tap`'s block [hidden, hidden] of the seeded `fc` in float64, the hidden-wide columns at the tap's place in
    the drafter's tap order."""
    order = TINY.drafter.taps.index(tap)
    return SeededWeights(TINY).tensor(FC)[:, order * HIDDEN : (order + 1) * HIDDEN].double()


def worst_over_one_rounding(sent: Tensor, exact: Tensor) -> float:
    """The largest row error of `sent` against `exact` over that row's bound, bf16's epsilon times the row's largest
    entry of `exact`."""
    bound = torch.finfo(torch.bfloat16).eps * exact.abs().amax(dim=1)
    return float(((sent.double() - exact).abs().amax(dim=1) / bound).max())


@pytest.mark.assertion("MTAPS-1")
def test_each_cuda_stage_sends_the_sum_it_received_plus_its_taps_product_within_one_rounding():
    """The head's sum is tap 0's rows times its block of `fc`, the tapless stage passes the head's sum on unchanged,
    and the stage holding tap 3 sends that sum plus tap 3's rows times its block, each tapped stage's every row within
    one bf16 rounding of the float64 sum, over prompt chunks of 32 and 10, a verify frame of 4 and a decode frame of 1,
    each on its captured step. A CUDA product with its block untransposed, the wrong tap's block, a stage that drops
    the sum it received, or a tapless stage that zeroes it moves a row far past its bound."""
    (head, head_sum), (_, body_sum), (third, third_sum) = frames_sent()
    head_exact = head.double() @ block_of(0).T
    third_exact = body_sum.double() + third.double() @ block_of(3).T
    assert torch.equal(body_sum, head_sum), "the tapless stage changed the sum it received"
    worst = (
        worst_over_one_rounding(head_sum, head_exact),
        worst_over_one_rounding(third_sum, third_exact),
    )
    assert max(worst) <= 1, (
        f"the head's worst row is {worst[0]:.2f} and tap 3's stage's {worst[1]:.2f} times its bound"
    )


def marked_sums() -> tuple[tuple[int, ...], list[Tensor]]:
    """Each frame's tap count and each of the first three stages' sums at its frames' marked positions, joined and
    copied to the host, over FRAMES as one session's 42-token prompt and then its frames of 4 and 1, the stages run as
    `Stage`s with their state pools and each hop through the frame codecs into a page-locked send buffer."""
    cut = ring()
    window = MiMoV2Plugin().load_drafter(cut, CpuBackend()).window
    spec = MiMoV2Plugin().spec(MIMO_V2_TINY_ID)
    loaded = first_three(cut)
    stages = [
        Stage(model, StatePool(model, K, MAX_SESSIONS.value, recurrent=False), backend) for model, backend in loaded
    ]
    codecs = [FrameCodec(spec, head=index == 0, copies=backend) for index, (_, backend) in enumerate(loaded)]
    policy = SessionPolicy(
        seed=1,
        namespace=1,
        params=SamplingParams(temperature=1.0, top_p=1.0),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=K,
        prompt_length=sum(PROMPT_CHUNKS),
        max_new_tokens=8,
        stop_token_ids=(),
    )
    pinned = torch.empty(SEND_BUFFER_BYTES, dtype=torch.uint8, pin_memory=True)
    buffer = memoryview(pinned.numpy())
    counts: list[int] = []
    sums: list[list[Tensor]] = [[] for _ in stages]
    start = 0
    for plan_id, count in enumerate(FRAMES, start=1):
        operation = Operation.PREFILL if plan_id <= len(PROMPT_CHUNKS) else Operation.DECODE
        tapped = tap_count(policy, operation, start, count, window)
        row = PlanRow(
            session_id="s-1",
            session_epoch=1,
            start_position=start,
            position_count=count,
            tap_count=tapped,
            token_ids=SEQUENCE[start : start + count],
        )
        plan = Plan(
            ring_epoch=1, fencing_token=1, plan_id=plan_id, operation=operation, rows=(row,), released_sessions=()
        )
        work = Work(plan=plan, stamps=(), arrival_us=0, received=b"", read_rows=None)
        for index, stage in enumerate(stages):
            output = stage.execute(work)
            assert output.taps is not None
            sums[index].append(output.taps[count - tapped :].cpu())
            if index + 1 < len(stages):
                work, _ = hop(codecs[index], codecs[index + 1], plan, output, buffer)
        counts.append(tapped)
        start += count
    return tuple(counts), [torch.cat(parts) for parts in sums]


@pytest.mark.assertion("MTAPS-2")
def test_cuda_frames_carry_the_sums_a_draft_reads_alone_with_the_bits_every_sum_travelling_gives():
    """Prompt chunks of 32 and 10 of a 42-token prompt mark 6 and 10 positions, the frames of 4 and 1 after it all of
    theirs, and each of the three CUDA stages' sums at positions 26 to 46 equal by bits those of the same stages
    handed every position's sum. A received sum copied into a row's leading positions, a codec that sends a row's
    leading sums, a zero fill or a copy into the step's static input ordered after the graph's replay, or a narrowed
    view the row copies misread each moves a marked sum."""
    counts, marked = marked_sums()
    expected = [sums[FIRST_MARKED:] for _, sums in frames_sent()]
    assert counts == (6, 10, 4, 1)
    assert [torch.equal(got, want) for got, want in zip(marked, expected, strict=True)] == [True, True, True]
