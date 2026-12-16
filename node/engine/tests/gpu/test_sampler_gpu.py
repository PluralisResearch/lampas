"""The sampler's tensor operations on one CUDA device (RNG-5's CUDA arm, SAMPLER-14), the tail's reads there
(TAIL-1), a tail on a second GPU (TAIL-3) and a block refused for its drafter's logits (TAIL-4).

On a GPU the integer map, the acceptance comparison, the round's decisions and the draws are the declared rules
exactly, so their cases are SAMPLER-5's and SAMPLER-6's oracles, written in Python integers and floats, run on CUDA.
The processed rows are torch's float64 softmax and top-p running mass in the GPU's own arithmetic: they are held to the
CPU's within a relative tolerance, with the same kept tokens, the same tie order and the same bits on a second run.
TAIL-1 runs the tail's verify and draft under torch's synchronisation debug mode set to raise, so a decision read on
the host fails there, while each call's one read waits on an event, which the mode does not count; the stage that
computes the rows runs outside that watch, since its mixture of experts reads the host to route. DSpark's pass before
its first slot routes the same way, so over the real drafter the watch opens at the first slot's proposal and closes
when the drafter returns (`SlotWatch`). TAIL-3 steps a tail on cuda:1 from a fresh thread, whose current device is
cuda:0 as the engine's worker's is, and runs on a box of two GPUs of one model only. The helpers repeat the unit
lane's, since a test module of another lane is not importable here.
"""

import bisect
import gc
import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Final

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.contracts.profile import DraftingRule
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.executor import SessionPolicy
from pluralis.engine.frames.codec import Work
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, TINY
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.ports import DrafterPort, Reads, StageModelPort
from pluralis.engine.sampling.address import DrawAddress, Role, draw, draw_each, top53, top53_each
from pluralis.engine.sampling.device import (
    DrawTable,
    picks,
    processed_rows,
    proposal,
    proposal_rows,
    rows_under,
    verify_round,
)
from pluralis.engine.sampling.graphs import SamplerGraphs
from pluralis.engine.sampling.rows import NonFiniteLogitsError, SamplingParams, processed_row
from pluralis.engine.stage.tail import Tail
from pluralis.engine.stage.verifier import Verifier
from pluralis.testing.manifests import RingStage, manifest, profile

CUDA: Final = torch.device("cuda", 0)
SECOND: Final = torch.device("cuda", 1)
# why: TAIL-3 holds a tail on cuda:1 to the same tail on cuda:0 bit for bit, which two cards of one model give, since
# they run the same kernels in the same order; the sampler's rows are not the same bits across card models
TWO_OF_ONE_MODEL: Final = torch.cuda.device_count() >= 2 and len({torch.cuda.get_device_name(i) for i in (0, 1)}) == 1
SCALE: Final = 1 << 53
# units: 53-bit draws. Every 16-bit cell's midpoint, u = (g + 0.5) / 2^16, and both ends of the range
SIXTEEN_BIT_DRAWS: Final = [(g << 37) + (1 << 36) for g in range(1 << 16)] + [0, SCALE - 1]
# units: 53-bit draws at u = (g + 0.5) / 8, a grid of eight points a draw
EIGHT_POINTS: Final = [(2 * g + 1) << 49 for g in range(8)]
ROUND_TARGETS: Final = [[0.6, 0.4, 0, 0], [0.1, 0.2, 0.3, 0.4], [0.3, 0.3, 0.2, 0.2]]
ROUND_PROPOSALS: Final = [[0.1, 0.9, 0, 0], [0.25, 0.25, 0.25, 0.25]]
# why: a float64 softmax's value is within about (log2 V + 2) units in the last place of its exact value on either
# device, 19 units or 2e-15 relative at V4's 129,280 tokens, so two devices differ by about 4e-15; 1e-13 holds that
# with room for the cut's renormalisation, and a wrong temperature or a lost logit is off by far more
ROW_TOLERANCE: Final = 1e-13
# why: N(0, 1) logits times these scales give the measurement's peaked, spread and flat rows (tail_round.SHAPES)
SHAPES: Final = {"peaked": 8.0, "spread": 3.0, "flat": 1.0}
PROMPT: Final = (17, 301, 4, 99, 250)
# why: the newest committed token a block is drafted after; any token of the tiny vocabulary serves
ANCHOR_TOKEN: Final = 9
# units: decode rounds the two GPUs' tails serve after the prompt's chunk
ROUNDS_ON_TWO: Final = 4
# why: one sampler's calls as (temperature, top-p); the cut's graphs meet three top-p values in turn, and temperature
# 0's greedy graphs, whose top-p cuts nothing, and the whole row's come between them
CAPTURED_CALLS: Final = ((1.0, 0.95), (0.7, 0.8), (0.0, 0.9), (1.3, 1.0), (0.9, 0.9))
SEED: Final = 48
SESSION: Final = SessionRef(session_id="s-1", session_epoch=1)
# why: one stage holding every layer, so it is the tail; no address is ever dialled
ONE_STAGE: Final = (RingStage(node_id="node-0", address="127.0.0.1:29600", layer_start=0, layer_end=TINY.n_layers),)
U64 = st.integers(min_value=0, max_value=(1 << 64) - 1)


def tensor(values: Sequence[float] | Sequence[Sequence[float]]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def declared_accepts(p: Sequence[float], q: Sequence[float], draft: int, draws: Sequence[int]) -> list[bool]:
    """The declared acceptance test passes when u = k x 2^-53 is below min(1, p(x) / q(x)), in float64."""
    threshold = min(1.0, p[draft] / q[draft])
    return [k * 2**-53 < threshold for k in draws]


def declared_picks(row: Sequence[float], draws: Sequence[int]) -> list[int]:
    """The declared integer inverse CDF in Python integers: weights floor(r x 2^53), their running sums C and total W,
    t = (k x W) >> 53, and the first token whose running sum passes t."""
    cumulative = list(itertools.accumulate(math.floor(r * SCALE) for r in row))
    return [bisect.bisect_right(cumulative, (k * cumulative[-1]) >> 53) for k in draws]


def declared_residual(p: Sequence[float], q: Sequence[float]) -> list[float]:
    """max(p - q, 0) over its float64 sum, or p when that sum is 0."""
    excess = [max(pi - qi, 0.0) for pi, qi in zip(p, q, strict=True)]
    total = sum(excess)
    return [e / total for e in excess] if total > 0 else list(p)


def pick_boundaries(row: Sequence[float]) -> list[int]:
    """The draws on both sides of every running sum C_i below the total, where a scaled draw off by one changes the
    token."""
    cumulative = list(itertools.accumulate(math.floor(r * SCALE) for r in row))
    smallest = [-(-(c * SCALE) // cumulative[-1]) for c in cumulative[:-1]]
    return [d for k in smallest for d in (k - 1, k) if 0 <= d < SCALE]


def algorithm_2(
    targets: Sequence[Sequence[float]],
    proposals: Sequence[Sequence[float]],
    drafts: Sequence[int],
    firsts: Sequence[int],
    last: int,
) -> tuple[int, tuple[int, ...]]:
    """Chen et al. 2023, Algorithm 2, with the declared draw mapping; the accepted count and the committed tokens."""
    accepted: list[int] = []
    for j, (draft, u) in enumerate(zip(drafts, firsts, strict=True)):
        p, q = targets[j], proposals[j]
        if declared_accepts(p, q, draft, [u])[0]:
            accepted.append(draft)
            continue
        return j, (*accepted, declared_picks(declared_residual(p, q), [last])[0])
    return len(drafts), (*accepted, declared_picks(targets[len(drafts)], [last])[0])


def gpu_round(
    targets: Sequence[Sequence[float]],
    proposals: Sequence[Sequence[float]],
    drafts: Sequence[int],
    firsts: Sequence[int],
    last: int,
) -> tuple[int, tuple[int, ...]]:
    """The tensor round on the GPU for rows given as lists, the acceptance draws `firsts` and one draw `last` for the
    residual and the bonus; the accepted count and the committed tokens."""
    count = len(drafts)
    laws = torch.cat((tensor(proposals), torch.zeros(1, len(targets[0]), dtype=torch.float64))).to(CUDA)
    acceptance = (torch.tensor(firsts, dtype=torch.int64).to(torch.float64) * 2.0**-53).to(CUDA)
    finals = torch.full((count + 1,), last, dtype=torch.int64, device=CUDA)
    zero = torch.zeros((), dtype=torch.int64, device=CUDA)
    drafted = torch.tensor(list(drafts), dtype=torch.int64).to(CUDA)
    accepted, _nonfinite, *rest = verify_round(
        tensor(targets).to(CUDA), zero, laws, drafted, acceptance, finals
    ).tolist()
    return accepted, tuple(rest[count:][: accepted + 1])


@contextmanager
def no_synchronisation() -> Iterator[None]:
    """Torch raises at a synchronising CUDA call while the context is open: a scalar read of a tensor on the GPU, a
    pageable copy or a stream's synchronisation, never an event's. The mode is process-wide, so it is set inside the
    `try`, and whatever the setting raises, the process leaves the context in the default mode."""
    try:
        torch.cuda.set_sync_debug_mode("error")
        yield
    finally:
        torch.cuda.set_sync_debug_mode("default")


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, which turns deterministic algorithms on for the process, as a stage does,
    its stage steps eager, since these cases take only a stage's rows and the sampler's graphs are its own."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


@pytest.mark.assertion("RNG-5")
@given(
    seed=U64,
    namespace=U64,
    varied=st.lists(st.tuples(U64, U64, st.sampled_from(Role)), min_size=1, max_size=64),
)
def test_the_tensor_chain_on_the_gpu_draws_what_the_scalar_chain_draws(backend, seed, namespace, varied):
    """On the GPU, for up to 64 addresses in one call with every field anywhere in [0, 2^64), the tensor chain gives
    each address's 64-bit draw and its top 53 bits. A device whose shifts or multiplies do not wrap as int64 on the CPU
    does gives another draw for some address."""
    del backend

    def column(index: int) -> torch.Tensor:
        words = [value[index] - (1 << 64) if value[index] >= 1 << 63 else value[index] for value in varied]
        return torch.tensor([int(word) for word in words], dtype=torch.int64).to(CUDA)

    words = draw_each(seed=seed, namespace=namespace, position=column(0), branch=column(1), role=column(2))
    expected = [
        draw(
            DrawAddress(
                version=1, seed=seed, namespace=namespace, position=position, branch=branch, role=role, index=0
            )
        )
        for position, branch, role in varied
    ]
    assert ([value % 2**64 for value in words.tolist()], top53_each(words).tolist()) == (
        expected,
        [top53(value) for value in expected],
    )


@pytest.mark.assertion("SAMPLER-14")
@pytest.mark.parametrize(
    "row",
    [
        pytest.param([0.7, 0.3, 0, 0], id="two-tokens"),
        pytest.param([0.5, 0.5, 0, 0], id="two-equal-tokens"),
        pytest.param([0.4, 0.3, 0.2, 0.1], id="four-tokens-falling"),
        pytest.param([0.3, 0, 0.4, 0.3], id="a-zero-weight-token-between"),
    ],
)
def test_picks_on_the_gpu_are_the_declared_integer_inverse_cdf_on_every_16_bit_draw(backend, row):
    """On the GPU a token drawn from a row is the declared integer inverse CDF of its weights on every 16-bit draw and
    on both sides of every running sum; a device scan or search that rounded, or a scaled draw off by one, drifts."""
    del backend
    draws = SIXTEEN_BIT_DRAWS + pick_boundaries(row)
    rows = tensor(row).to(CUDA).expand(len(draws), len(row))
    assert picks(rows, torch.tensor(draws).to(CUDA)).tolist() == declared_picks(row, draws)


@pytest.mark.assertion("SAMPLER-14")
@pytest.mark.parametrize("drafts", list(itertools.product([0, 1], range(4))), ids=lambda d: f"drafts-{d[0]}-{d[1]}")
def test_the_round_on_the_gpu_is_algorithm_2_on_an_8_point_draw_grid(backend, drafts):
    """For each draft pair, at every point of an 8-point grid per draw, the round on the GPU gives Algorithm 2's count
    and tokens; a device path that counted kept drafts past the first rejection, took the residual of another row or
    the bonus from the anchor's row, differs."""
    del backend
    grid = list(itertools.product(EIGHT_POINTS, EIGHT_POINTS, EIGHT_POINTS))
    expected = [algorithm_2(ROUND_TARGETS, ROUND_PROPOSALS, drafts, (a, b), c) for a, b, c in grid]
    assert [gpu_round(ROUND_TARGETS, ROUND_PROPOSALS, drafts, (a, b), c) for a, b, c in grid] == expected


@pytest.mark.assertion("SAMPLER-14")
@pytest.mark.parametrize(
    ("p", "q", "draft"),
    [
        pytest.param(
            [0.25 + 2**-54, 0.25 + 2**-54, 0.25 - 2**-54, 0.25 - 2**-54], [0.25] * 4, 2, id="residual-of-2-to-the-54"
        ),
        pytest.param([0.5, 0.5 - 2**-54, 0, 0], [0.5, 0.5, 0, 0], 1, id="residual-sum-zero-falls-back-to-p"),
    ],
)
def test_the_residuals_corners_on_the_gpu_draw_as_declared(backend, p, q, draft):
    """A rejected draft whose residual has a mass of 2^-54 a token draws from it normalised to (0.5, 0.5, 0, 0), and
    one whose residual's float64 sum is 0 draws from p, on 4,096 draws of the residual each. Flooring the residual
    before normalising it sends the draw outside its support, and dividing by a sum of 0 gives no token."""
    del backend
    draws = SIXTEEN_BIT_DRAWS[::16]
    rejecting = SCALE - 1
    got = [gpu_round([p, p], [q], [draft], [rejecting], k) for k in draws]
    assert got == [(0, (token,)) for token in declared_picks(declared_residual(p, q), draws)]


@pytest.mark.assertion("SAMPLER-14")
def test_a_rejected_drafts_residual_on_the_gpu_is_drawn_at_its_own_offset(backend):
    """On the GPU, two drafts of token 0 against SAMPLER-6's rows, the first kept at u = 0 and the second rejected at
    u = 1 - 2^-53, take the second's residual, (0, 0, 0.25, 0.75), with its own offset's draw, 2^53 - 1, token 3; the
    first offset's draw, 0, picks token 2, so a device round that read another offset's residual draw commits
    (0, 2)."""
    del backend
    laws = torch.cat((tensor(ROUND_PROPOSALS), torch.zeros(1, 4, dtype=torch.float64))).to(CUDA)
    acceptance = torch.tensor([0.0, 1.0 - 2.0**-53], dtype=torch.float64).to(CUDA)
    finals = torch.tensor([0, SCALE - 1, 0], dtype=torch.int64).to(CUDA)
    zero = torch.zeros((), dtype=torch.int64, device=CUDA)
    drafts = torch.tensor([0, 0], dtype=torch.int64).to(CUDA)
    accepted, _nonfinite, *rest = verify_round(
        tensor(ROUND_TARGETS).to(CUDA), zero, laws, drafts, acceptance, finals
    ).tolist()
    assert (accepted, tuple(rest[2:][: accepted + 1])) == (1, (0, 3))


TIE_ROWS = [
    pytest.param([1, 1, 1, 1], 1.0, 0.5, id="ties-at-the-cut-keep-the-lowest-ids"),
    pytest.param([0, 0, 2.0**-52], 1.5, 0.5, id="a-logit-larger-by-2-to-the-minus-52-goes-first"),
    pytest.param([0, 2.0**-57], 0.6, 0.5, id="probabilities-rounded-to-a-tie-keep-the-logits-order"),
    pytest.param([-0.0, 0.0, -0.0, -1.0], 1.0, 0.5, id="minus-zero-ties-plus-zero"),
    pytest.param([0.0, -0.0, 3.0, 3.0], 1.0, 0.6, id="tied-maxima-before-signed-zeros"),
]


@pytest.mark.assertion("SAMPLER-14")
@pytest.mark.parametrize(("logits", "temperature", "top_p"), TIE_ROWS)
def test_the_cut_on_the_gpu_keeps_the_cpus_tokens_in_logit_then_id_order(backend, logits, temperature, top_p):
    """On the GPU the top-p cut keeps the tokens the CPU keeps on rows of tied logits, logits closer than the float64
    row resolves and -0.0 beside +0.0, and their values agree within the row tolerance. A device sort that put -0.0
    after +0.0, broke a tie by anything but the token id, or ordered by the rounded row, keeps another set."""
    del backend
    row = torch.tensor(logits, dtype=torch.float32)
    params = SamplingParams(temperature=temperature, top_p=top_p)
    expected = processed_row(row, params)
    got = processed_rows(row.to(CUDA), params)[0].cpu()
    assert ((got > 0).tolist(), got.tolist()) == (
        (expected > 0).tolist(),
        pytest.approx(expected.tolist(), rel=ROW_TOLERANCE),
    )


@pytest.mark.assertion("SAMPLER-14")
@pytest.mark.parametrize("temperature", [0.6, 1.0, 1.7], ids=["temperature-0-6", "temperature-1-0", "temperature-1-7"])
@pytest.mark.parametrize("top_p", [1.0, 0.95], ids=["whole-row", "top-p-cut"])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_rows_on_the_gpu_agree_with_the_cpus_at_v4s_vocabulary(backend, shape, top_p, temperature):
    """At V4's 129,280 tokens on peaked, spread and flat rows, the GPU's processed rows are within ROW_TOLERANCE of the
    CPU's relative to each value, keep the same tokens, and come out with the same bits a second time on the card. A
    temperature applied twice, a cut ordered or summed wrongly on the device, or a kernel that varies between runs on
    one card, fails."""
    del backend
    generator = torch.Generator().manual_seed(SEED)
    logits = torch.randn(2, FLASH_0731.vocab_size, generator=generator) * SHAPES[shape]
    params = SamplingParams(temperature=temperature, top_p=top_p)
    expected = torch.stack([processed_row(row, params) for row in logits])
    first, second = (processed_rows(logits.to(CUDA), params)[0] for _ in range(2))
    got = first.cpu()
    relative = ((got - expected).abs() / expected.where(expected > 0, 1.0)).max()
    assert (
        bool(torch.equal(got > 0, expected > 0)),
        float(relative) <= ROW_TOLERANCE,
        torch.equal(first, second),
    ) == (
        True,
        True,
        True,
    )


@pytest.mark.assertion("SAMPLER-14")
def test_a_point_mass_law_on_the_gpu_sits_at_the_lowest_tied_argmax(backend):
    """On the GPU a point-mass law sits at the argmax, the lowest token id among tied maxima at both ends of a V4-sized
    row; a device argmax that returned the last maximum would draft another token than the CPU."""
    del backend
    logits = torch.zeros(FLASH_0731.vocab_size, dtype=torch.float32)
    logits[[7, 100_000, FLASH_0731.vocab_size - 1]] = 2.0
    law, _ = proposal_rows(logits.to(CUDA), DraftingRule.POINT_MASS, SamplingParams(temperature=1.0, top_p=1.0))
    assert law.nonzero().flatten().tolist() == [7]


@pytest.mark.assertion("SAMPLER-14")
def test_temperature_zeros_rows_on_the_gpu_are_the_cpus_point_masses(backend):
    """At temperature 0 and top-p 0.95, a V4-sized row with three tied maxima, at both ends and between, and a row of
    -inf but one logit give on the GPU the CPU's rows bit for bit, the point masses at token 7 and at the finite logit,
    with a count of 0, and a row of NaN counts 1. A device argmax that kept the last maximum, a temperature 0 that
    divided the logits, or a cut of the point mass gives other rows."""
    del backend
    params = SamplingParams(temperature=0.0, top_p=0.95)
    tied = torch.zeros(FLASH_0731.vocab_size)
    tied[[7, 100_000, FLASH_0731.vocab_size - 1]] = 2.0
    masked = torch.full((FLASH_0731.vocab_size,), -math.inf)
    masked[64_000] = 0.0
    rows, nonfinite = processed_rows(torch.stack((tied, masked)).to(CUDA), params)
    refused = processed_rows(torch.full((1, FLASH_0731.vocab_size), math.nan).to(CUDA), params)[1]
    expected = torch.stack([processed_row(row, params) for row in (tied, masked)])
    assert (torch.equal(rows.cpu(), expected), int(nonfinite), int(refused)) == (True, 0, 1)


class FixedLogits:
    """A drafter that hands each slot's `propose` its own fixed row on the GPU and keeps no state."""

    def __init__(self, slots: torch.Tensor) -> None:
        self._slots = slots

    @property
    def window(self) -> None:
        return None

    def new_state(self) -> object:
        return self

    def release_state(self, state: object) -> None:
        del state

    def commit(self, state: object, start_position: int, taps: torch.Tensor, token_ids: Sequence[int]) -> None:
        del state, start_position, taps, token_ids

    def advance(self, state: object, start_position: int, count: int) -> None:
        del state, start_position, count

    def draft(
        self,
        state: object,
        anchor_position: int,
        anchor_token: int,
        count: int,
        propose: Callable[[int, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        del state, anchor_position, anchor_token
        return torch.stack([propose(slot, self._slots[slot]) for slot in range(count)])


class SlotWatch:
    """A real drafter under torch's synchronisation debug mode set to raise from its first slot's proposal until its
    block returns, so the watch covers its slots, each draft handed to the next slot and the sampler's calls. Its pass
    before the first slot runs outside the watch, since DSpark's mixture of experts reads the host to route there."""

    def __init__(self, drafter: DrafterPort) -> None:
        self._drafter = drafter

    @property
    def window(self) -> int | None:
        return self._drafter.window

    def new_state(self) -> object:
        return self._drafter.new_state()

    def release_state(self, state: object) -> None:
        self._drafter.release_state(state)

    def commit(self, state: object, start_position: int, taps: torch.Tensor, token_ids: Sequence[int]) -> None:
        self._drafter.commit(state, start_position, taps, token_ids)

    def advance(self, state: object, start_position: int, count: int) -> None:
        self._drafter.advance(state, start_position, count)

    def draft(
        self,
        state: object,
        anchor_position: int,
        anchor_token: int,
        count: int,
        propose: Callable[[int, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        def watched(slot: int, logits: torch.Tensor) -> torch.Tensor:
            if slot == 0:
                torch.cuda.set_sync_debug_mode("error")
            return propose(slot, logits)

        try:
            return self._drafter.draft(state, anchor_position, anchor_token, count, watched)
        finally:
            torch.cuda.set_sync_debug_mode("default")


def policy(draft_length: int, top_p: float) -> SessionPolicy:
    """SESSION's policy after the 5-token PROMPT, at the card's temperature and `top_p`, sampled drafts."""
    return SessionPolicy(
        seed=SEED,
        namespace=1,
        params=SamplingParams(temperature=1.0, top_p=top_p),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=draft_length,
        prompt_length=len(PROMPT),
        max_new_tokens=64,
        stop_token_ids=(),
    )


def work(operation: Operation, start_position: int, token_ids: tuple[int, ...], session: SessionRef = SESSION) -> Work:
    """The frame the tail's worker takes for one plan row of `session`, with no rows of its own on the tail."""
    row = PlanRow(
        session_id=session.session_id,
        session_epoch=session.session_epoch,
        start_position=start_position,
        position_count=len(token_ids),
        tap_count=len(token_ids),
        token_ids=token_ids,
    )
    plan = Plan(ring_epoch=1, fencing_token=1, plan_id=1, operation=operation, rows=(row,), released_sessions=())
    return Work(plan=plan, stamps=(), arrival_us=0, received=b"", read_rows=None)


@pytest.fixture(scope="module")
def stage(backend: CudaBackend) -> StageModelPort:
    """The tiny V4 as one stage holding every layer, the tail, on the GPU."""
    return DeepSeekV4Plugin().load_stage(manifest(ONE_STAGE, execution=profile(draft_length=0)), 0, backend)


@pytest.mark.assertion("TAIL-1")
# why: torch warns once a process that its synchronisation debug mode is a prototype, which sees scalar reads,
# pageable copies and stream synchronisations but not every synchronising call; those three are a sampler's
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature:UserWarning")
def test_a_tail_that_only_verifies_reads_the_host_once_a_round(backend, stage):
    """At K = 0 the tail's step over the chunk that ends a 5-token prompt, then over the decode row of its first token,
    runs with every synchronising CUDA call refused, and each commits the token the verifier draws from the same
    logits on the CPU, the chunk's last row for the first. A sampler that read a decision on the host, by a scalar
    read or a pageable copy, raises there; a tail that verified another row of the chunk commits another token. A
    first session's step captures the tail's verification graph before the watch, since a capture waits for its
    stream once."""
    ring = manifest(ONE_STAGE, execution=profile(draft_length=0))
    tail = Tail(DeepSeekV4Plugin().load_drafter(ring, backend), SystemClock())
    warming = SessionRef(session_id="s-0", session_epoch=1)
    tail.reserve(warming, policy(0, 1.0))
    tail.reserve(SESSION, policy(0, 1.0))
    state = stage.new_state(0)
    chunk = stage.prefill(state, 0, PROMPT, None, Reads.LAST)
    tail.step(work(Operation.PREFILL, 0, PROMPT, warming), chunk, 0)
    with no_synchronisation():
        first = tail.step(work(Operation.PREFILL, 0, PROMPT), chunk, 0)
    token = first.rows[0].committed[0]
    decode = stage.run(state, len(PROMPT), [token], None)
    with no_synchronisation():
        second = tail.step(work(Operation.DECODE, len(PROMPT), (token,)), decode, 0)
    assert chunk.logits is not None
    assert decode.logits is not None
    expected = (
        Verifier().verify(policy(0, 1.0), len(PROMPT) - 1, chunk.logits[-1:].cpu(), ()).tokens,
        Verifier().verify(policy(0, 1.0), len(PROMPT), decode.logits.cpu(), ()).tokens,
    )
    assert [result.rows[0].committed for result in (first, second)] == list(expected)


@pytest.mark.assertion("TAIL-1")
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature:UserWarning")
@pytest.mark.parametrize("top_p", [1.0, 0.95], ids=["whole-row", "top-p-cut"])
def test_a_block_is_drafted_and_verified_on_the_gpu_with_one_read_each(backend, top_p):
    """K = 3 drafts from a stand-in drafter's GPU rows at V4's vocabulary, then their verification against GPU target
    rows, run with every synchronising CUDA call refused, and give the drafts and the verdict the CPU draws from the
    same rows. A slot that read its draft on the host, or a decision read inside the round, raises; a draft drawn at
    another slot's address differs from the CPU's. A first block on the same graphs captures them before the watch."""
    del backend
    generator = torch.Generator().manual_seed(SEED)
    slots = torch.randn(3, FLASH_0731.vocab_size, generator=generator) * SHAPES["spread"]
    targets = torch.randn(4, FLASH_0731.vocab_size, generator=generator) * SHAPES["spread"]
    anchor, anchor_token = len(PROMPT), 9
    graphs = SamplerGraphs()

    def served(
        rows: torch.Tensor, verified: torch.Tensor, graphs: SamplerGraphs | None
    ) -> tuple[tuple[int, ...], tuple[int, tuple[int, ...]]]:
        verifier, drafter = Verifier(graphs), FixedLogits(rows)
        drafts = verifier.draft(policy(3, top_p), drafter, drafter.new_state(), anchor, anchor_token)
        verdict = verifier.verify(policy(3, top_p), anchor, verified, drafts)
        return drafts, (verdict.accepted_count, verdict.tokens)

    expected = served(slots, targets, None)
    on_gpu = (slots.to(CUDA), targets.to(CUDA))
    served(*on_gpu, graphs)
    with no_synchronisation():
        got = served(*on_gpu, graphs)
    assert got == expected


@pytest.mark.assertion("SAMPLER-14")
def test_a_captured_call_gives_the_eager_calls_bits(backend):
    """A slot's proposal under both drafting rules, a round's verification and a draw table's window, replayed from one
    sampler's graphs on five calls with other rows, other draws, other temperatures and other top-p values, give the
    eager calls' bits on the GPU; the cut's graphs meet top-p 0.95, 0.8 and 0.9 in turn, with temperature 0's greedy
    graphs and the whole row's between. A replay that read a stale input, kept the temperature or top-p it was captured
    with, returned an output the next call had overwritten, read memory its capture left unfilled, or served a greedy
    call from a softmax's graph or the reverse, differs on a later call."""
    del backend
    graphs = SamplerGraphs()
    table = DrawTable(seed=SEED, namespace=1, draft_length=3, device=CUDA)
    replayed = DrawTable(seed=SEED, namespace=1, draft_length=3, device=CUDA, rows=graphs.table_rows)
    generator = torch.Generator().manual_seed(SEED)
    rows = [torch.randn(4, FLASH_0731.vocab_size, generator=generator).mul_(3.0).to(CUDA) for _ in CAPTURED_CALLS]
    drafts = torch.tensor([5, 6, 7], dtype=torch.int64).to(CUDA)
    got: list[torch.Tensor] = []
    expected: list[torch.Tensor] = []
    for call, ((temperature, top_p), logits) in enumerate(zip(CAPTURED_CALLS, rows, strict=True)):
        params = SamplingParams(temperature=temperature, top_p=top_p)
        cut = top_p if top_p < 1 else None
        # units: branches. why: each call's block is outside the last window, so each replays the table's graph
        block, replayed_block = table.block(call * 100), replayed.block(call * 100)
        got.append(torch.cat((replayed_block.finals, replayed_block.bonuses, replayed_block.proposals)).double())
        expected.append(torch.cat((block.finals, block.bonuses, block.proposals)).double())
        # why: a block's uniforms are a view of its table, which the next window's refill overwrites in place
        got.append(replayed_block.acceptance.clone())
        expected.append(block.acceptance.clone())
        for rule in DraftingRule:
            law, nonfinite, draft = graphs.proposal(logits[0], block.proposals[0], rule, params)
            got.append(torch.cat((law.view(-1), nonfinite.view(1).double(), draft.view(1).double())))
            eager = proposal(logits[0], block.proposals[0], rule, temperature, cut)
            expected.append(torch.cat((eager[0].view(-1), eager[1].view(1).double(), eager[2].view(1).double())))
        laws = torch.cat(
            (rows_under(logits[1:], temperature, cut)[0], torch.zeros_like(logits[:1], dtype=torch.float64))
        )
        got.append(graphs.verify(logits, laws, drafts, block.acceptance, block.finals, params).double())
        target_rows, refused = rows_under(logits, temperature, cut)
        expected.append(verify_round(target_rows, refused, laws, drafts, block.acceptance, block.finals).double())
    assert [torch.equal(a, b) for a, b in zip(got, expected, strict=True)] == [True] * len(expected)


@pytest.mark.assertion("TAIL-1")
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature:UserWarning")
@pytest.mark.parametrize("top_p", [1.0, 0.95], ids=["whole-row", "top-p-cut"])
def test_dsparks_slots_hand_their_drafts_on_without_the_host(backend, stage, top_p):
    """The tiny V4's DSpark drafter drafts K = 3 after the 5-token prompt from captured proposals with every
    synchronising CUDA call refused from its first slot's proposal to its return, and drafts what an eager verifier
    draws on a twin state. A slot loop that read the previous draft on the host for the Markov head raises there,
    and a slot handed the graph's own output, which the next replay overwrites, drafts another block. A first block
    on the same graphs captures them before the watch."""
    drafter = DeepSeekV4Plugin().load_drafter(manifest(ONE_STAGE, execution=profile(draft_length=3)), backend)
    taps = stage.prefill(stage.new_state(0), 0, PROMPT, None).taps
    assert taps is not None
    graphs = SamplerGraphs()

    def drafted(verifier: Verifier, port: DrafterPort) -> tuple[int, ...]:
        state = port.new_state()
        port.commit(state, 0, taps, PROMPT)
        return verifier.draft(policy(3, top_p), port, state, len(PROMPT), ANCHOR_TOKEN)

    expected = drafted(Verifier(), drafter)
    drafted(Verifier(graphs), drafter)
    assert drafted(Verifier(graphs), SlotWatch(drafter)) == expected


@pytest.mark.assertion("TAIL-4")
@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
def test_a_block_whose_logits_give_no_distribution_is_refused_after_its_last_slot(backend, stage, captured):
    """A K = 3 block of the tiny V4's DSpark drafter over a window whose newest tap is NaN, so every slot's logits are
    NaN, raises NonFiniteLogitsError from the verifier's draft, eagerly and from captured proposals. A refused slot
    that drafted the token picked from its NaN law would hand the next slot's Markov embedding the vocabulary's size,
    an index outside the table, which the GPU refuses with a device-side assert instead."""
    drafter = DeepSeekV4Plugin().load_drafter(manifest(ONE_STAGE, execution=profile(draft_length=3)), backend)
    taps = stage.prefill(stage.new_state(0), 0, PROMPT, None).taps
    assert taps is not None
    poisoned = taps.clone()
    poisoned[-1] = math.nan
    state = drafter.new_state()
    drafter.commit(state, 0, poisoned, PROMPT)
    verifier = Verifier(SamplerGraphs() if captured else None)
    with pytest.raises(NonFiniteLogitsError, match="the logits give no distribution"):
        verifier.draft(policy(3, 1.0), drafter, state, len(PROMPT), ANCHOR_TOKEN)


def served_on_a_worker(tail: Tail, backend: CudaBackend, stage: StageModelPort) -> list[tuple[tuple[int, ...], ...]]:
    """Each step's committed tokens and next drafts for SESSION through `tail` over `stage` at K = 3 and top-p 0.95:
    the prompt's chunk, then ROUNDS_ON_TWO decode rounds. The steps run on a fresh thread, as the engine's worker runs
    them, whose current device is the first GPU whatever the stage's is."""

    def serve() -> list[tuple[tuple[int, ...], ...]]:
        tail.reserve(SESSION, policy(3, 0.95))
        state = stage.new_state(3)
        chunk = stage.prefill(state, 0, PROMPT, None, Reads.LAST)
        row = tail.step(work(Operation.PREFILL, 0, PROMPT), chunk, 0).rows[0]
        steps = [(row.committed, row.next_drafts)]
        start = len(PROMPT)
        for _ in range(ROUNDS_ON_TWO):
            tokens = (row.committed[-1], *row.next_drafts)
            output = stage.run(state, start, tokens, None)
            row = tail.step(work(Operation.DECODE, start, tokens), output, 0).rows[0]
            steps.append((row.committed, row.next_drafts))
            start += len(row.committed)
        return steps

    with ThreadPoolExecutor(max_workers=1) as worker:
        return worker.submit(serve).result()


def live_graphs() -> int:
    """How many CUDA graphs this process holds. The type is compared, not `isinstance`, which asks a module's lazy
    attributes for their class, and torch's deprecated ones warn when asked."""
    return sum(type(held) is torch.cuda.CUDAGraph for held in gc.get_objects())


@pytest.mark.assertion("TAIL-3")
def test_a_tails_captures_never_make_torchs_shared_capture_stream(backend, monkeypatch):
    """The tiny V4's tail on the first GPU, stepped on a fresh worker thread over the prompt's chunk and four decode
    rounds at K = 3 and top-p 0.95, captures its sampler calls, so CUDA graphs live while it does, and leaves torch's
    process-wide default capture stream unmade. Torch makes that stream on the device current at the process's first
    capture made without a stream, so a sampler that captured on it from the engine's worker, whose current device
    is the first GPU, recorded none of the kernels of a tail on any other GPU (the two-GPU case below)."""
    # why: the class attribute is process-wide; starting it unmade lets the case see whether the tail's captures make
    # it, whatever an earlier case in this process captured
    monkeypatch.setattr(torch.cuda.graph, "default_capture_stream", None)
    ring = manifest(ONE_STAGE, execution=profile(draft_length=3))
    tail = Tail(DeepSeekV4Plugin().load_drafter(ring, backend), SystemClock())
    stage = DeepSeekV4Plugin().load_stage(ring, 0, backend)
    # why: each capture collects first (`_captured` in sampling/graphs.py), so graphs an earlier case left unreachable
    # would count in the baseline and then be freed while the tail serves, offsetting the graphs it makes
    gc.collect()
    graphs = live_graphs()
    steps = served_on_a_worker(tail, backend, stage)
    made = torch.cuda.graph.default_capture_stream
    assert (len(steps), live_graphs() > graphs, made) == (ROUNDS_ON_TWO + 1, True, None)


@pytest.mark.assertion("TAIL-3")
@pytest.mark.skipif(not TWO_OF_ONE_MODEL, reason="a tail on a second GPU needs a box of two GPUs of one model")
def test_a_tail_on_the_second_gpu_samples_there_from_a_worker_on_the_first(backend):
    """The tiny V4 as one stage with its DSpark drafter on cuda:1, stepped on a fresh thread whose current device is
    cuda:0, as the engine's worker's is, commits and drafts what the same tail on cuda:0, a card of the same model,
    does over the prompt's chunk and four decode rounds at K = 3 and top-p 0.95. A sampler that captured on the
    thread's current device recorded none of the tail's kernels there, so its replays handed back each graph's first
    outputs and the second GPU's drafts repeat its first slot's."""
    ring = manifest(ONE_STAGE, execution=profile(draft_length=3))
    first = DeepSeekV4Plugin().load_stage(ring, 0, backend)
    on_first = (Tail(DeepSeekV4Plugin().load_drafter(ring, backend), SystemClock()), backend, first)
    # why: the composition root builds a stage after its backend set the building thread's device, as here, and
    # the context gives this thread the first GPU back, so only the worker's device differs from the stage's
    with torch.cuda.device(SECOND):
        second = CudaBackend(SECOND, graphs=False, graph_bound=0)
        tail = Tail(DeepSeekV4Plugin().load_drafter(ring, second), SystemClock())
        on_second = (tail, second, DeepSeekV4Plugin().load_stage(ring, 0, second))
    expected = served_on_a_worker(*on_first)
    assert served_on_a_worker(*on_second) == expected
