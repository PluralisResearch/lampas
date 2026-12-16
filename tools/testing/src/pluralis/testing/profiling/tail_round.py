"""The tail's round at a real vocabulary on one GPU: the sampler's work on the GPU, against the phase-4 plan's decision
row 5, which bounds it at 2% of the measured round.

`python -m pluralis.testing.profiling.tail_round --out DIR` runs from the repository root on the first CUDA device with
the CUDA backend's settings, prints one line a case as it ends and writes `tail-round.json` into DIR, the measurements
in microseconds. `--vocab` sets the vocabulary, V4 Flash's 129,280 by default, so a later step can take Qwen3.8-27B's.

Each case serves ROUNDS decode rounds of one session through the tail itself (`pluralis.engine.stage.tail.Tail`) after
WARMUP rounds, at K drafts a round, under the card's temperature 1.0 and the case's top-p, with the sampled drafting
rule. The target's logits [K + 1, vocabulary] and the drafter's [K, vocabulary] are fixed on the GPU, in fp32, drawn
N(0, 1) and multiplied by the case's scale (SHAPES): peaked rows, whose top-p 0.95 keeps a few tokens as a confident
position does; spread rows, whose top-p 0.95 keeps about 12,000, as the flat row of the top-p cut's measurement did;
and flat rows, whose top-p 0.95 keeps most of the vocabulary, the cut's worst case. The record keeps how many tokens
top-p 0.95 keeps of each. The two draw from different seeds, so most rounds reject a draft and draw a residual, the
costlier ending. A drafter that hands each slot's `propose` the same GPU row stands in for DSpark, so a round times
the sampler alone; DSpark's own pass is GPU time the ring measures. Every case runs at the one intra-op thread the
CUDA backend sets for a GPU stage (`GPU_INTRA_OP_THREADS`), which the record keeps.

For each case the record keeps the median, the 90th and the 99th percentile of the tail's verify and draft durations
from the round's own result, the verify one the K + 1 processed target rows, the round's decisions and their one read,
the draft one the K proposal laws, their K draws and their one read, and of the round's sampler, their sum. The draws
come from the session's draw table, made again every 64 branches, so a case's rounds include the rounds that make
it, which the 99th percentile shows. Beside them stand the bounds of row 5, 2% of V4 Flash's 72 ms round and of V4
Pro's 161 ms.

Precedent: the frame path's `measure` (`frame_hops.py`), medians of many repetitions by the host's clock after a
warm-up, in one process; and the measurement behind the top-p cut (code repository #33), a K = 3 round at V4's
vocabulary on one core. Left out: the drafter's and the target's GPU time, which the ring's round records hold, and
the rows of a real checkpoint, whose shapes the three cases bracket.
"""

import argparse
import itertools
import os
import shutil
import statistics
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

import msgspec
import torch
from torch import Tensor

from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.contracts.profile import DraftingRule
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.executor import RoundResult, SessionPolicy
from pluralis.engine.frames.codec import Work
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731
from pluralis.engine.ports import StageOutput
from pluralis.engine.sampling.rows import SamplingParams, processed_row
from pluralis.engine.stage.tail import Tail

CUDA: Final = torch.device("cuda", 0)
RECORD: Final = "tail-round.json"
# units: rounds a case serves before and while it measures
WARMUP: Final = 5
# why: a round moves the draw table's branch by the tokens it commits, so a window lasts 16 to 64 rounds, and a 99th
# percentile needs several of its refills
ROUNDS: Final = 300
DRAFT_LENGTHS: Final = (3, 5)
TOP_PS: Final = (1.0, 0.95)
# why: the scales of N(0, 1) logits whose top-p 0.95 keeps 4, 11,887 and 95,716 of V4's 129,280 tokens at TARGET_SEED,
# the top token's probability 0.90, 0.068 and 0.0004
SHAPES: Final = {"peaked": 8.0, "spread": 3.0, "flat": 1.0}
# units: microseconds. why: the phase-4 plan's decision row 5 bounds the sampler at 2% of the measured round, V4
# Flash's 72 ms and V4 Pro's 161 ms
BOUNDS_US: Final = {"v4-flash": 1_440.0, "v4-pro": 3_220.0}
TARGET_SEED: Final = 4_808
DRAFTER_SEED: Final = 4_809
SESSION: Final = SessionRef(session_id="s-1", session_epoch=1)
# why: a session no round's cut ends, since the rounds measured never reach its token limit
TOKEN_LIMIT: Final = 1 << 30


class Spread(msgspec.Struct, frozen=True, kw_only=True):
    """A duration's median, 90th and 99th percentile over a case's repetitions, in microseconds."""

    median_us: float
    p90_us: float
    p99_us: float


class Case(msgspec.Struct, frozen=True, kw_only=True):
    """One case's measurements: its K, top-p, row shape and intra-op threads, the tokens top-p keeps of its rows, the
    rounds it served and the drafts they kept, and its durations."""

    draft_length: int
    top_p: float
    shape: str
    threads: int
    kept_tokens: int
    rounds: int
    drafts_verified: int
    drafts_kept: int
    verify: Spread
    draft: Spread
    sampler: Spread


class Box(msgspec.Struct, frozen=True, kw_only=True):
    """The machine the cases ran on: the commit, the GPU, the CPU's model, the cores the process may use and the
    intra-op threads the cases ran at."""

    commit: str
    gpu: str
    cpu: str
    cores: int
    threads: int
    torch: str


class TailRound(msgspec.Struct, frozen=True, kw_only=True):
    """The record: the box, the vocabulary, row 5's bounds and every case."""

    box: Box
    vocab: int
    bounds_us: dict[str, float]
    cases: list[Case]


class FixedLogits:
    """A drafter that hands each slot's `propose` the same GPU row every block and keeps no state, so a round's draft
    duration holds the sampler's work alone."""

    def __init__(self, slots: Tensor) -> None:
        self._slots = slots

    @property
    def window(self) -> None:
        """None, so the tail commits every position and never advances; no draft reads them."""
        return None

    def new_state(self) -> object:
        """A state the tail holds for the session; none of this drafter's calls reads it."""
        return self

    def release_state(self, state: object) -> None:
        """Nothing to free, since the state is the drafter itself."""
        del state

    def commit(self, state: object, start_position: int, taps: Tensor, token_ids: Sequence[int]) -> None:
        """Nothing, since the rows never change."""
        del state, start_position, taps, token_ids

    def advance(self, state: object, start_position: int, count: int) -> None:
        """Nothing, since the rows never change."""
        del state, start_position, count

    def draft(
        self,
        state: object,
        anchor_position: int,
        anchor_token: int,
        count: int,
        propose: Callable[[int, Tensor], Tensor],
    ) -> Tensor:
        """`count` drafts on the GPU, slot i's from `propose(i, row i)`."""
        del state, anchor_position, anchor_token
        return torch.stack([propose(slot, self._slots[slot]) for slot in range(count)])


def spread(samples_ns: Sequence[int]) -> Spread:
    """The median, the 90th and the 99th percentile of `samples_ns`, nanoseconds, in microseconds to a tenth."""
    percentiles = statistics.quantiles(samples_ns, n=100, method="inclusive")
    return Spread(
        median_us=round(statistics.median(samples_ns) / 1e3, 1),
        p90_us=round(percentiles[89] / 1e3, 1),
        p99_us=round(percentiles[98] / 1e3, 1),
    )


def drawn(rows: int, vocab: int, scale: float, seed: int) -> Tensor:
    """Logits [rows, vocab] in fp32 on the GPU, N(0, 1) from `seed` times `scale`."""
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, vocab, generator=generator) * scale).to(CUDA)


def work(operation: Operation, start_position: int, token_ids: tuple[int, ...]) -> Work:
    """The frame the tail's worker takes for one row of SESSION."""
    row = PlanRow(
        session_id=SESSION.session_id,
        session_epoch=SESSION.session_epoch,
        start_position=start_position,
        position_count=len(token_ids),
        tap_count=len(token_ids),
        token_ids=token_ids,
    )
    plan = Plan(ring_epoch=1, fencing_token=1, plan_id=1, operation=operation, rows=(row,), released_sessions=())
    return Work(plan=plan, stamps=(), arrival_us=0, received=b"", read_rows=None)


def served(backend: CudaBackend, targets: Tensor, slots: Tensor, top_p: float) -> list[RoundResult]:
    """WARMUP and then ROUNDS decode rounds of SESSION through the tail, after the one-token prompt's chunk, each round
    verifying the K drafts the round before drafted against `targets`; the measured rounds' results."""
    draft_length = slots.size(0)
    tail = Tail(FixedLogits(slots), SystemClock())
    policy = SessionPolicy(
        seed=TARGET_SEED,
        namespace=1,
        params=SamplingParams(temperature=1.0, top_p=top_p),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=draft_length,
        prompt_length=1,
        max_new_tokens=TOKEN_LIMIT,
        stop_token_ids=(),
    )
    tail.reserve(SESSION, policy)
    taps = torch.zeros(draft_length + 1, 1, device=CUDA)
    first = StageOutput(hidden=None, logits=targets[:1], taps=taps[:1])
    row = tail.step(work(Operation.PREFILL, 0, (0,)), first, 0).rows[0]
    start = 1
    results: list[RoundResult] = []
    for _ in range(WARMUP + ROUNDS):
        tokens = (row.committed[-1], *row.next_drafts)
        output = StageOutput(hidden=None, logits=targets, taps=taps)
        result = tail.step(work(Operation.DECODE, start, tokens), output, 0)
        results.append(result)
        row = result.rows[0]
        start += len(row.committed)
    return results[WARMUP:]


def measured(backend: CudaBackend, vocab: int, draft_length: int, top_p: float, shape: str) -> Case:
    """One case at torch's present intra-op threads."""
    scale = SHAPES[shape]
    targets = drawn(draft_length + 1, vocab, scale, TARGET_SEED)
    slots = drawn(draft_length, vocab, scale, DRAFTER_SEED)
    rounds = served(backend, targets, slots, top_p)
    rows = [result.rows[0] for result in rounds]
    verify_ns = [result.verify_us * 1_000 for result in rounds]
    draft_ns = [result.draft_us * 1_000 for result in rounds]
    cut = processed_row(targets[0].cpu(), SamplingParams(temperature=1.0, top_p=TOP_PS[-1]))
    return Case(
        draft_length=draft_length,
        top_p=top_p,
        shape=shape,
        threads=torch.get_num_threads(),
        kept_tokens=int((cut > 0).sum()),
        rounds=len(rounds),
        drafts_verified=sum(row.draft_count for row in rows),
        drafts_kept=sum(row.accepted_count for row in rows),
        verify=spread(verify_ns),
        draft=spread(draft_ns),
        sampler=spread([verify + draft for verify, draft in zip(verify_ns, draft_ns, strict=True)]),
    )


def cases(backend: CudaBackend, vocab: int) -> list[Case]:
    """Every case at the intra-op threads the CUDA backend set; each case's line is printed as it ends."""
    found: list[Case] = []
    for draft_length, top_p, shape in itertools.product(DRAFT_LENGTHS, TOP_PS, SHAPES):
        case = measured(backend, vocab, draft_length, top_p, shape)
        sys.stdout.write(f"{line(case)}\n")
        sys.stdout.flush()
        found.append(case)
    return found


def line(case: Case) -> str:
    """One case's medians in microseconds, on one line."""
    return (
        f"K={case.draft_length} top-p={case.top_p} {case.shape} threads={case.threads} kept={case.kept_tokens}: "
        f"verify {case.verify.median_us} us, draft {case.draft.median_us}, sampler {case.sampler.median_us} us "
        f"(p90 {case.sampler.p90_us}, p99 {case.sampler.p99_us})"
    )


def head() -> str:
    """The commit at HEAD of the repository this process runs from, or `unknown` without git or a commit."""
    git = shutil.which("git")
    if git is None:
        return "unknown"
    done = subprocess.run((git, "rev-parse", "HEAD"), capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def cores() -> int:
    """The cores this process may run on, which a container's limit can hold below the machine's count."""
    if sys.platform == "linux":
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 0


def box() -> Box:
    """The facts of the machine this process runs on."""
    model = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
            if line.startswith("model name")
        ),
        "unknown",
    )
    return Box(
        commit=head(),
        gpu=torch.cuda.get_device_name(CUDA),
        cpu=model,
        cores=cores(),
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
    )


def main(argv: Sequence[str]) -> int:
    """Measure every case and write the record."""
    parser = argparse.ArgumentParser(description="The tail's sampler on one GPU at a real vocabulary.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab", type=int, default=FLASH_0731.vocab_size)
    args = parser.parse_args(argv)
    backend = CudaBackend(CUDA, graphs=False, graph_bound=0)
    record = TailRound(box=box(), vocab=args.vocab, bounds_us=dict(BOUNDS_US), cases=cases(backend, args.vocab))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / RECORD).write_bytes(msgspec.json.encode(record) + b"\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
