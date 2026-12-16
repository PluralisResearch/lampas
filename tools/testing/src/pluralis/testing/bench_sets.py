"""The first launch's two benchmark sets beside E2E-1: which calibration prompts the long-output set takes, and where
each time-to-first-token (TTFT) prompt is cut from its text. The E2E-1 builder (`e2e_workload`) renders both and writes
them with its other files.

The long-output set is 17 prose, 17 reasoning and 16 novel code prompts of the calibration set, each class's prompts
after its first CHECK_PER_CLASS, which the 20-prompt check takes, so the two share no prompt. A prompt is kept only
when its rendering under every model leaves room for LONG_NEW_TOKENS and MAX_DRAFT_LENGTH, the most drafts a round
verifies, since the endpoint admits new tokens only up to a model's served positions less the prompt and K; every
model's copy holds the same prompts, in one order seeded by ORDER_SEED, so the classes mix and a drift in the ring
over a session (clocks, a link's latency) falls on every class alike.

The TTFT set is TTFT_WARMUPS warm-up prompts at each of TTFT_LENGTHS, shortest first, so the first use of each length's
graphs lands on them (their class WARMUP_PREFIX and the length's label, so their cold times stay in their records and,
through the endpoint, their own classes' TTFT, and out of the first-token buckets), then TTFT_MEASURED prompts at each
length in one order seeded by ORDER_SEED (labelled `ttft-*`). Each is one user message holding a slice of one text, the
slices in turn and never overlapping, so no two prompts hold the same span of it; past the chat template's ids every
prompt starts with, two share at most a few, so an engine that caches prefixes by token serves only those from its
cache. Each model's slices are cut for its own tokenizer: a slice ends where its message first renders to its length's
ids, found by doubling then halving the slice, and when that rendering isn't exactly the length (a character at the cut
adds two ids) the slice starts one character later, at most MAX_SHIFTS times. So every prompt's count is exact under
its model, and each model's prompts hold its own cut of the same text.

The precedents are the benchmark plan's: SPEED-Bench's fixed-length inputs, real text tokenized outside the engine,
since random-token prompts overstate throughput, and the IETF benchmarking draft's warm-up before timed requests, cut
here to TTFT_WARMUPS at each length, since its 100 requests would cost V4 Pro about an hour of decode.
"""

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from pluralis.cli.workload import WARMUP_PREFIX
from pluralis.contracts.limits import MAX_DRAFT_LENGTH

# units: tokens. A long output's cap
LONG_NEW_TOKENS: Final = 2048
# why: the seed of the long set's order and of the TTFT set's measured prompts' order
ORDER_SEED: Final = 20261112
# why: the 20-prompt check takes five prompts of each gate class from the calibration set, its first five
# (`workload_select --per-class 5`), so the long set starts after them
CHECK_PER_CLASS: Final = 5
LONG_COUNTS: Final[Mapping[str, int]] = {"prose": 17, "reasoning": 17, "novel code": 16}
# units: positions. why: the context the benchmarks' prompts and new tokens fit in, whatever context a model is served
# at, so a benchmark's prompts and its records' digests stay the same on a build that serves a longer one
BENCHMARK_POSITIONS: Final = 8192
# units: tokens. Each TTFT label's exact prompt length; 8,000 leaves room in BENCHMARK_POSITIONS for the new tokens and
# MAX_DRAFT_LENGTH
TTFT_LENGTHS: Final[Mapping[str, int]] = {"1k": 1024, "4k": 4096, "8k": 8000}
# why: twenty at the gate's length, 1,024 tokens, where p95 is read, and ten at each longer one
TTFT_MEASURED: Final[Mapping[str, int]] = {"1k": 20, "4k": 10, "8k": 10}
TTFT_WARMUPS: Final = 2
# units: tokens. A TTFT prompt needs its first token only; 16 keep its run short and still show the decode starting
TTFT_NEW_TOKENS: Final = 16
# units: characters. How far past the last slice's end a TTFT slice may start, when no cut from an earlier start gives
# the exact count
MAX_SHIFTS: Final = 64


@dataclass(frozen=True, slots=True, kw_only=True)
class LongSet:
    """The long-output set: the prompts it takes of each class from the calibration set, after the first `skip` of
    each, the new tokens each asks for and the seed of their order."""

    counts: Mapping[str, int] = field(default_factory=lambda: LONG_COUNTS)
    skip: int = CHECK_PER_CLASS
    new_tokens: int = LONG_NEW_TOKENS
    seed: int = ORDER_SEED


@dataclass(frozen=True, slots=True, kw_only=True)
class TtftSet:
    """The TTFT set: the population whose tool results its prompts are cut from, each label's exact prompt length in
    tokens, the measured prompts at each, the warm-ups at each before them, the new tokens each asks for and the seed
    of the measured prompts' order."""

    source: str = "swe-rebench"
    lengths: Mapping[str, int] = field(default_factory=lambda: TTFT_LENGTHS)
    measured: Mapping[str, int] = field(default_factory=lambda: TTFT_MEASURED)
    warmups: int = TTFT_WARMUPS
    new_tokens: int = TTFT_NEW_TOKENS
    seed: int = ORDER_SEED


class ShortLongSetError(ValueError):
    """A class of the long set that holds fewer calibration prompts with room for its new tokens than it asks for."""

    def __init__(self, label: str, kept: int, asked: int) -> None:
        super().__init__(f"long {label}: {kept} prompts fit, {asked} asked")


class TtftSetError(ValueError):
    """A TTFT prompt that can't be cut: its length leaves a model no room for its new tokens and drafts, the text runs
    out before it, or no slice near its start renders to exactly its length."""

    def __init__(self, identity: str, reason: str) -> None:
        super().__init__(f"{identity}: {reason}; nothing is built")


def long_selection[T](
    long: LongSet, calibration: Mapping[str, Sequence[T]], fits: Callable[[T, int], bool]
) -> list[T]:
    """The long set's prompts in the order `long.seed` gives: each class's calibration prompts, in their order, after
    the first `long.skip`, that `fits` with the set's new tokens and MAX_DRAFT_LENGTH after them, the first
    `long.counts` of each; `ShortLongSetError` when a class holds too few."""
    chosen: list[T] = []
    for label, count in long.counts.items():
        room = long.new_tokens + MAX_DRAFT_LENGTH
        kept = [prompt for prompt in calibration.get(label, ())[long.skip :] if fits(prompt, room)][:count]
        if len(kept) < count:
            raise ShortLongSetError(label, len(kept), count)
        chosen += kept
    random.Random(long.seed).shuffle(chosen)  # noqa: S311  # why: a reproducible order, not a secret
    return chosen


def check_lengths(ttft: TtftSet, positions: Mapping[str, int]) -> None:
    """`TtftSetError` for a TTFT length whose prompt, new tokens and MAX_DRAFT_LENGTH drafts pass a model's served
    positions, by model, since the endpoint would refuse it."""
    for model, served in positions.items():
        for label, length in ttft.lengths.items():
            if length + ttft.new_tokens + MAX_DRAFT_LENGTH > served:
                reason = f"{length} prompt tokens, {ttft.new_tokens} new and {MAX_DRAFT_LENGTH} drafts pass {model}'s"
                raise TtftSetError(f"ttft-{label}", f"{reason} {served} positions")


@dataclass(frozen=True, slots=True, kw_only=True)
class Cut:
    """One TTFT prompt: its label, its id and its slice of the text, characters `start` to `end`."""

    label: str
    identity: str
    start: int
    end: int


def ttft_cuts(ttft: TtftSet, text: str, count: Callable[[str], int]) -> list[Cut]:
    """The TTFT set's prompts: the warm-ups, shortest first, then the measured prompts in the set's seeded order, each
    a slice of `text` cut after the one before it whose message `count` renders to exactly its length's ids
    (`exact_slice`)."""
    warmups = [
        (f"{WARMUP_PREFIX}{label}", f"{WARMUP_PREFIX}{label}-{index}", length)
        for index in range(ttft.warmups)
        for label, length in ttft.lengths.items()
    ]
    measured = [
        (f"ttft-{label}", f"ttft-{label}-{index:02d}", length)
        for label, length in ttft.lengths.items()
        for index in range(ttft.measured[label])
    ]
    cuts: list[Cut] = []
    cursor = 0
    for label, identity, length in [*warmups, *measured]:
        start, cursor = exact_slice(count, text, cursor, length, identity)
        cuts.append(Cut(label=label, identity=identity, start=start, end=cursor))
    timed = cuts[len(warmups) :]
    random.Random(ttft.seed).shuffle(timed)  # noqa: S311  # why: a reproducible order, not a secret
    return [*cuts[: len(warmups)], *timed]


def exact_slice(count: Callable[[str], int], text: str, cursor: int, length: int, identity: str) -> tuple[int, int]:
    """The slice of `text`, as (start, end), from the first start at or past `cursor`, fewer than MAX_SHIFTS characters
    on, whose shortest end rendering to `length` ids or more renders to exactly `length` under `count`;
    `TtftSetError` when the rest of the text renders to fewer, or no start gives the exact count."""
    for start in range(cursor, cursor + MAX_SHIFTS):
        end = _shortest_end(count, text, start, length)
        if end is None:
            raise TtftSetError(identity, f"the text from character {start} on renders to fewer than {length} ids")
        if count(text[start:end]) == length:
            return start, end
    reason = f"no slice starting within {MAX_SHIFTS} characters of character {cursor} renders to {length} ids"
    raise TtftSetError(identity, reason)


def _shortest_end(count: Callable[[str], int], text: str, start: int, length: int) -> int | None:
    """An end at which the slice from `start` renders to `length` ids or more, found by doubling the slice from
    `length` characters, then bisecting between `start` and that end; the least such end where the count grows with
    the slice, which a merge at the cut can break, so the caller checks the count. None when the whole rest renders
    to fewer."""
    span = length
    while count(text[start : start + span]) < length:
        if start + span >= len(text):
            return None
        span *= 2
    low, high = start, min(start + span, len(text))
    while low < high:
        middle = (low + high) // 2
        if count(text[start:middle]) < length:
            low = middle + 1
        else:
            high = middle
    return low
