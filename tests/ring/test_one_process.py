"""The tail and the coordinator in one process (ENDPOINT-1, DIST-1, RECORD-1, LIMIT-1, FENCE-2, PIPE-1, TELEMETRY-1).

The one-process ring is one stage holding every layer of the tiny DeepSeek V4 with the coordinator on it, its link
to itself over the memory adapter (`pluralis.testing.ring.one_process_ring`). The test calls the coordinator's
endpoint directly, as phase 3's decision 6 has it, and reads what a client and an operator would read. That is the
session's stream, the node's event record and the round records. DIST-1's oracle is the same model run in this
process as plain prefill over each committed sequence, with the target rows processed by numpy, independently of the
engine's sampler. Nothing of ours is faked."""

import asyncio
import dataclasses
import itertools
import math
from collections.abc import Coroutine, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import cast

import msgspec
import numpy as np
import pytest

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.contracts.profile import DraftingRule
from pluralis.contracts.round_record import RoundRecord, RoundRow
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.coordinator.endpoint import (
    CoordinatorStoppedError,
    FinishReason,
    Request,
    RequestRefused,
    TeacherForcing,
    TeacherPath,
)
from pluralis.engine.coordinator.role import PromptOrderError
from pluralis.engine.executor import RoundResult, RowResult
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.ports import StageModelPort
from pluralis.engine.sampling.address import ADDRESS_VERSION, DrawAddress, Role, draw, uniform
from pluralis.telemetry.catalog import EVENTS, EventName
from pluralis.testing.manifests import DEEPSEEK_V4_TINY_LONG, RingStage, manifest, profile
from pluralis.testing.ring import Outcome, Ring, one_process_ring, outcome

K = 3
PROMPT = (5, 17, 300, 42, 9)
# why: the envelope's fields in order, spelled here independently of the sink
ENVELOPE = ["schema_version", "ts", "event_name", "level", "outcome", "subsystem", "phase", "evidence_kind", "offset"]
PROCESS_IDS = {"node_run_id", "ring_id", "epoch"}


def run[T](scenario: Coroutine[object, object, T]) -> T:
    """Run one scenario on its own event loop, as each test is its own client."""
    return asyncio.run(scenario)


def named(events: list[dict[str, object]], name: EventName, *fields: str) -> list[tuple[object, ...]]:
    """The given fields of every event of one name, in record order."""
    return [tuple(event[key] for key in fields) for event in events if event["event_name"] == name.value]


def request(**changes: object) -> Request:
    """The valid request of the refusal cases, with one option changed."""
    return dataclasses.replace(Request(prompt=PROMPT, max_new_tokens=4, seed=11), **changes)


REFUSED = [
    pytest.param(request(temperature=math.nan), "temperature_out_of_range", id="temperature-nan"),
    pytest.param(request(temperature=2.5), "temperature_out_of_range", id="temperature-above-two"),
    pytest.param(request(temperature=-0.0006), "temperature_out_of_range", id="temperature-rounding-below-zero"),
    pytest.param(request(temperature=-0.5), "temperature_out_of_range", id="temperature-negative"),
    pytest.param(request(temperature=1e308), "temperature_out_of_range", id="temperature-of-1e308"),
    pytest.param(request(temperature=-1e308), "temperature_out_of_range", id="temperature-of-minus-1e308"),
    pytest.param(request(top_p=math.nan), "top_p_out_of_range", id="top-p-nan"),
    pytest.param(request(top_p=1e308), "top_p_out_of_range", id="top-p-of-1e308"),
    pytest.param(request(top_p=-1e308), "top_p_out_of_range", id="top-p-of-minus-1e308"),
    pytest.param(request(top_p=0.0), "top_p_out_of_range", id="top-p-zero"),
    pytest.param(request(top_p=1.5), "top_p_out_of_range", id="top-p-above-one"),
    pytest.param(request(top_k=40), "top_k_unsupported", id="a-top-k"),
    pytest.param(request(repetition_penalty=1.1), "penalties_unsupported", id="a-repetition-penalty"),
    pytest.param(request(presence_penalty=0.5), "penalties_unsupported", id="a-presence-penalty"),
    pytest.param(request(frequency_penalty=0.5), "penalties_unsupported", id="a-frequency-penalty"),
    pytest.param(request(grammar='root ::= "yes"'), "grammar_unsupported", id="a-grammar"),
    pytest.param(request(prompt=()), "empty_prompt", id="an-empty-prompt"),
    pytest.param(request(prompt=(5, TINY.vocab_size, 9)), "token_out_of_vocabulary", id="a-prompt-token-at-the-vocab"),
    pytest.param(request(prompt=(5, -1, 9)), "token_out_of_vocabulary", id="a-negative-prompt-token"),
    pytest.param(
        request(stop_token_ids=(TINY.vocab_size,)), "token_out_of_vocabulary", id="a-stop-token-at-the-vocab"
    ),
    pytest.param(
        request(prompt=(1,) * (TINY.max_positions - 4 - K + 1)),
        "context_too_long",
        id="prompt-limit-and-k-one-past-the-context",
    ),
    pytest.param(request(seed=2**64), "seed_out_of_range", id="a-seed-of-2-to-the-64"),
    pytest.param(request(seed=-1), "seed_out_of_range", id="a-negative-seed"),
    pytest.param(request(max_new_tokens=0), "max_tokens_invalid", id="a-token-limit-of-0"),
    pytest.param(request(max_new_tokens=cast("int", math.nan)), "max_tokens_invalid", id="a-token-limit-of-nan"),
    pytest.param(request(forced=TeacherForcing(continuation=())), "forced_continuation_invalid", id="no-continuation"),
    pytest.param(
        request(forced=TeacherForcing(continuation=cast("tuple[int, ...]", None))),
        "forced_continuation_invalid",
        id="a-continuation-of-none",
    ),
    pytest.param(
        request(forced=TeacherForcing(continuation=(1, 2, 3))),
        "forced_continuation_invalid",
        id="a-continuation-shorter-than-the-limit",
    ),
    pytest.param(
        request(stop_token_ids=(2,), forced=TeacherForcing(continuation=(1, 2, 3, 4))),
        "forced_continuation_invalid",
        id="a-continuation-with-stop-tokens",
    ),
    pytest.param(
        request(forced=TeacherForcing(continuation=(1, 2, 3, 4), path=cast("TeacherPath", "prefill"))),
        "forced_continuation_invalid",
        id="a-path-that-is-a-string",
    ),
    pytest.param(
        request(forced=TeacherForcing(continuation=(1, TINY.vocab_size, 3, 4))),
        "token_out_of_vocabulary",
        id="a-continuation-token-at-the-vocab",
    ),
]


@pytest.mark.assertion("ENDPOINT-1")
@pytest.mark.parametrize(("refused", "reason"), REFUSED)
def test_a_request_the_engine_cannot_serve_is_refused_by_name_before_anything_is_issued(tmp_path, refused, reason):
    """The refused request raises with its reason and `session.request.refused`, and leaves nothing in flight; the
    valid request after it is the ring's first, its first round record plan 1 and session s-1. An unsupported option
    served silently, a value out of range (NaN, and a temperature rounding below 0, included) or a context overrun
    reaching the ring fails."""

    async def scenario() -> tuple[int, Outcome, list[dict[str, object]], list[int]]:
        async with one_process_ring(profile(), tmp_path) as ring:
            with pytest.raises(RequestRefused, match=reason):
                ring.endpoint.submit(refused)
            in_flight = len(ring.coordinator.in_flight)
            served = await outcome(ring.endpoint.submit(request()))
        return in_flight, served, ring.events(), [record.plan_id for record in ring.round_records()]

    in_flight, served, events, plan_ids = run(scenario())
    assert in_flight == 0
    assert named(events, EventName.SESSION_REQUEST_REFUSED, "reason", "prompt_count") == [
        (reason, len(refused.prompt))
    ]
    assert named(events, EventName.SESSION_REQUEST_ADMITTED, "session_id") == [("s-1",)]
    assert plan_ids[0] == 1
    assert served.reason is FinishReason.MAX_TOKENS
    assert len(served.tokens) == 4


@pytest.mark.assertion("ENDPOINT-3")
@pytest.mark.parametrize(
    ("greedy", "temperature", "admitted_milli"),
    [
        pytest.param(True, None, 0, id="a-greedy-test-ring-decodes-a-request-without-a-temperature-at-zero"),
        pytest.param(True, 0.7, 700, id="a-greedy-test-ring-serves-a-named-temperature"),
        pytest.param(False, None, 1000, id="a-sampled-ring-decodes-a-request-without-a-temperature-at-the-cards"),
        pytest.param(False, 0.0, 0, id="a-sampled-ring-serves-a-named-temperature-of-zero"),
        pytest.param(False, -0.0, 0, id="a-sampled-ring-serves-a-named-temperature-of-negative-zero"),
        pytest.param(False, 0.0004, 0, id="a-sampled-ring-serves-a-temperature-rounding-to-zero-as-zero"),
    ],
)
def test_a_request_without_a_temperature_takes_the_profiles_which_is_zero_on_a_greedy_test_ring(
    tmp_path, greedy, temperature, admitted_milli
):
    """A request that names no temperature is admitted at the profile's, 0 on a greedy test ring and the card's 1.0
    elsewhere, and one that names a temperature at that temperature on either ring, 0 included, as
    session.request.admitted records it, and each is served; the sampled ring is built as a served ring's node, as
    production runs it. A greedy test ring whose default reached the sampler as another temperature would run its
    identity check sampled, one that overrode a named temperature would serve greedy rows to a request that asked for
    sampled ones, and a served ring that refused 0 or took its own default in its place would deny a client greedy
    decoding."""

    async def scenario() -> tuple[Outcome, list[dict[str, object]]]:
        async with one_process_ring(profile(test_ring_greedy=greedy), tmp_path, test_ring=greedy) as ring:
            served = await outcome(ring.endpoint.submit(request(temperature=temperature)))
        return served, ring.events()

    served, events = run(scenario())
    assert named(events, EventName.SESSION_REQUEST_ADMITTED, "temperature_milli") == [(admitted_milli,)]
    assert served.reason is FinishReason.MAX_TOKENS


FALSE_ALARM = 1e-4
SESSIONS = 10
# why: the nightly job's DIST-1 commits ten times the pull-request tokens (phase 3's row 16), through ten times the
# sessions, so each band narrows by the square root of ten
NIGHTLY_SCALE = 10
# why: the first token is one of a session's many, too few to move the pooled transform, so its own case runs one-token
# sessions at 0.05, where the prompt's last row and the row before it differ most. A first token taken from the row
# before measured 0.45 against the band's 0.20 at 120 sessions.
FIRST_TOKEN_TEMPERATURE = 0.05
FIRST_TOKEN_PROMPTS = 24
FIRST_TOKEN_SEEDS = 5


@dataclass(frozen=True)
class Setting:
    """One DIST-1 setting names the ring's K and drafting rule, the requests' temperature and top-p, each session's new
    tokens, the stream its prompts, seeds and the transform's uniforms come from, and the fewest rounds that keep
    every draft, where a bonus is drawn, that its sessions must show."""

    draft_length: int
    rule: DraftingRule
    temperature: float
    top_p: float
    new_tokens: int
    stream: int
    kept_every_draft: int = 0


# why: the seeded rows are near uniform at the card's temperature 1.0 (entropy 6.18 of 6.24 nats), where any token
# looks typical, so each setting takes the temperature at which its planted defect moves the served law most, sized for
# a minute or less a case on a 2-CPU runner under coverage. At these sizes, measured as KS distance against the band,
# top-p 0.7 at 0.1 catches top-p skipped on the target (0.26 against 0.14) and the target rows off by one (0.49); point
# mass at 0.5 catches q kept as the softmax for a point-mass draft (0.23 against 0.12); top-p 1.0 at 0.25 keeps a fifth
# of the drafts, and K = 0 serves every token as a bonus. A bonus is drawn only in a round that keeps every draft, too
# rare at those temperatures for a bonus drawn from the wrong row to move the law, so the case at 1.0 serves such
# rounds, 31 to 33 of about 74 in three streams, and each of them must replay its bonus from its draw address and its
# row; it asks for 10 of them, and the wrong row missed in 74 of 93.
SETTINGS = [
    pytest.param(Setting(3, DraftingRule.SAMPLED, 0.25, 1.0, 30, 1), id="k3-sampled-top-p-1"),
    pytest.param(Setting(3, DraftingRule.SAMPLED, 0.1, 0.7, 25, 2), id="k3-sampled-top-p-0-7"),
    pytest.param(Setting(3, DraftingRule.POINT_MASS, 0.5, 1.0, 35, 3), id="k3-point-mass"),
    pytest.param(Setting(0, DraftingRule.SAMPLED, 0.25, 1.0, 40, 4), id="k0"),
    pytest.param(
        Setting(3, DraftingRule.SAMPLED, 1.0, 1.0, 20, 6, kept_every_draft=10),
        id="k3-sampled-at-the-cards-temperature",
    ),
]
# units: probability mass. A row that top-p does not truncate moves its inverse CDF by at most 2 x delta / T when its
# logits move by delta, and the tiny model's logits stay below 2, so the few fp32 ulps by which another platform's
# prefill may differ from the ring's rounds move it near 1e-6; a top-p row whose cutoff such a change crosses keeps
# another support, which this bound does not cover, so a replay miss on another platform is checked against the
# cutoff first; a bonus drawn from the wrong row missed its interval by 2e-3 at the median
REPLAY_TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def scale(nightly: bool) -> int:
    """How many times the pull-request sessions this run serves. It is ten in the nightly run and one otherwise."""
    return NIGHTLY_SCALE if nightly else 1


@pytest.fixture(scope="module")
def oracle() -> StageModelPort:
    """The tiny V4's eight layers in this process, run as plain prefill over each committed sequence."""
    ring = manifest([RingStage(node_id="node-0", address="127.0.0.1:9", layer_start=0, layer_end=TINY.n_layers)])
    return DeepSeekV4Plugin().load_stage(ring, 0, CpuBackend())


def prompts(count: int, stream: int, lengths: tuple[int, int]) -> list[tuple[int, ...]]:
    """`count` prompts of lengths in [lengths[0], lengths[1]], their tokens uniform over the vocabulary."""
    generator = np.random.default_rng(stream)
    sizes = generator.integers(lengths[0], lengths[1] + 1, size=count)
    return [tuple(int(token) for token in generator.integers(0, TINY.vocab_size, size=size)) for size in sizes]


def target_rows(model: StageModelPort, sequence: Sequence[int], temperature: float, top_p: float) -> np.ndarray:
    """The target's processed row at every position after the first, [len(sequence) - 1, vocab] float64, computed in
    numpy. It takes the plain prefill's logits over the temperature, a softmax, then top-p keeping each token, in
    probability order with ties by token id, while the mass before it is below top-p."""
    state = model.new_state(0)
    logits = model.run(state, 0, list(sequence[:-1]), None).logits
    model.release_state(state)
    assert logits is not None
    z = logits.numpy().astype(np.float64) / temperature
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    if top_p < 1:
        order = np.argsort(-p, axis=1, kind="stable")
        ordered = np.take_along_axis(p, order, axis=1)
        before = np.cumsum(ordered, axis=1) - ordered
        keep = np.zeros_like(p, dtype=bool)
        np.put_along_axis(keep, order, before < top_p, axis=1)
        p = np.where(keep, p, 0.0)
        p /= p.sum(axis=1, keepdims=True)
    return p


def transform(row: np.ndarray, token: int, v: float) -> float:
    """The randomised probability integral transform of `token` under `row`, in the order top-p uses (probability
    descending, ties by token id), is the mass of the tokens before it plus `v` times its own."""
    ids = np.arange(row.size)
    before = (row > row[token]) | ((row == row[token]) & (ids < token))
    return float(row[before].sum() + v * row[token])


def ks_distance(values: np.ndarray) -> float:
    """sup abs(F_n - F) between the empirical CDF of `values` and U(0, 1)."""
    ordered = np.sort(values)
    n = ordered.size
    steps = np.arange(1, n + 1) / n
    return float(max((steps - ordered).max(), (ordered - (steps - 1 / n)).max()))


def dkw_band(n: int) -> float:
    """The Dvoretzky-Kiefer-Wolfowitz bound on sup abs(F_n - F) at the false-alarm rate FALSE_ALARM."""
    return math.sqrt(math.log(2 / FALSE_ALARM) / (2 * n))


def session_rows(
    model: StageModelPort, served: Sequence[tuple[tuple[int, ...], Outcome]], temperature: float, top_p: float
) -> list[np.ndarray]:
    """Each session's target rows over its prompt and its committed tokens."""
    return [target_rows(model, (*prompt, *result.tokens), temperature, top_p) for prompt, result in served]


def transforms(
    rows: Sequence[np.ndarray], served: Sequence[tuple[tuple[int, ...], Outcome]], stream: int
) -> np.ndarray:
    """The transform of every committed token of every session under its target row, with uniforms from a fixed
    stream that the engine never sees."""
    uniforms = np.random.default_rng(stream + 1_000)
    values: list[float] = []
    for held, (prompt, result) in zip(rows, served, strict=True):
        for offset, token in enumerate(result.tokens):
            values.append(transform(held[len(prompt) - 1 + offset], token, float(uniforms.random())))
    return np.array(values)


def bonus_misses(
    rows: Sequence[np.ndarray],
    served: Sequence[tuple[tuple[int, ...], Outcome]],
    records: Sequence[RoundRecord],
    events: Sequence[dict[str, object]],
) -> list[float]:
    """For each round that kept all its drafts, one at least, and was not cut, how far the uniform of its bonus draw
    lies outside the bonus token's interval in its row's inverse CDF in token-id order, by the kernel's rule. The
    distance is 0 when the bonus is the draw at (anchor + K + 1, anchor, bonus) from that row under the seed and
    namespace that the session's admitted event records."""
    admitted = [event for event in events if event["event_name"] == EventName.SESSION_REQUEST_ADMITTED.value]
    sessions = sessions_records(records).values()
    misses: list[float] = []
    for held, (prompt, result), rounds, event in zip(rows, served, sessions, admitted, strict=True):
        seed, namespace = int(str(event["seed_hex"]), 16), int(str(event["namespace"]))
        for _, row in rounds:
            if not 0 < row.draft_count == row.accepted_count == row.committed_count - 1:
                continue
            position = row.start_position + row.draft_count + 1
            token = result.tokens[position - len(prompt)]
            address = DrawAddress(
                version=ADDRESS_VERSION,
                seed=seed,
                namespace=namespace,
                position=position,
                branch=row.start_position,
                role=Role.BONUS,
                index=0,
            )
            u = uniform(draw(address))
            high = float(held[position - 1][: token + 1].sum())
            low = high - float(held[position - 1][token])
            misses.append(max(low - u, u - high, 0.0))
    return misses


@pytest.mark.slow
@pytest.mark.assertion("DIST-1")
@pytest.mark.parametrize("setting", SETTINGS)
def test_the_committed_tokens_follow_the_target_rows_in_every_setting(tmp_path, oracle, scale, setting):
    """The committed tokens of ten sessions, a hundred in the nightly run, give transforms inside the DKW band of U(0,
    1), and the bonus of every round that kept all its drafts replays from its draw address and its row, in as many
    such rounds as the setting asks for. An off-by-one between a draft and the row that verifies it, a q that is not
    the law the draft was drawn from, or top-p skipped on the target moves the served law off the target's, and a
    bonus drawn from the wrong row misses its interval; each fails."""
    asked = prompts(SESSIONS * scale, setting.stream, (4, 12))

    async def scenario() -> tuple[list[tuple[tuple[int, ...], Outcome]], list[RoundRecord], list[dict[str, object]]]:
        execution = profile(draft_length=setting.draft_length, drafting_rule=setting.rule)
        served: list[tuple[tuple[int, ...], Outcome]] = []
        async with one_process_ring(execution, tmp_path) as ring:
            for index, prompt in enumerate(asked):
                session = Request(
                    prompt=prompt,
                    max_new_tokens=setting.new_tokens,
                    seed=setting.stream * 1_000 + index,
                    temperature=setting.temperature,
                    top_p=setting.top_p,
                )
                served.append((prompt, await outcome(ring.endpoint.submit(session))))
        return served, ring.round_records(), ring.events()

    served, records, events = run(scenario())
    rows = session_rows(oracle, served, setting.temperature, setting.top_p)
    values = transforms(rows, served, setting.stream)
    misses = bonus_misses(rows, served, records, events)
    assert values.size == SESSIONS * scale * setting.new_tokens
    assert ks_distance(values) < dkw_band(values.size)
    assert len(misses) >= setting.kept_every_draft
    assert max(misses, default=0.0) <= REPLAY_TOLERANCE


@pytest.mark.slow
@pytest.mark.assertion("DIST-1")
def test_the_first_token_follows_the_row_of_the_prompts_last_position(tmp_path, oracle, scale):
    """120 one-token sessions over 24 prompts, ten times as many in the nightly run, give first tokens whose transforms
    stay inside the DKW band. A first token taken from another row than the prompt's last position's fails."""
    asked = prompts(FIRST_TOKEN_PROMPTS * scale, 5, (3, 3))

    async def scenario() -> list[tuple[tuple[int, ...], Outcome]]:
        served: list[tuple[tuple[int, ...], Outcome]] = []
        async with one_process_ring(profile(), tmp_path) as ring:
            for index, prompt in enumerate(asked):
                for seed in range(FIRST_TOKEN_SEEDS):
                    session = Request(
                        prompt=prompt,
                        max_new_tokens=1,
                        seed=index * FIRST_TOKEN_SEEDS + seed,
                        temperature=FIRST_TOKEN_TEMPERATURE,
                    )
                    served.append((prompt, await outcome(ring.endpoint.submit(session))))
        return served

    served = run(scenario())
    values = transforms(session_rows(oracle, served, FIRST_TOKEN_TEMPERATURE, 1.0), served, 5)
    assert values.size == FIRST_TOKEN_PROMPTS * scale * FIRST_TOKEN_SEEDS
    assert ks_distance(values) < dkw_band(values.size)


# why: another torch build computes other rows, so one seed gives each platform its own stream, and a cut found in one
# platform's stream can fall elsewhere in another's; the three cuts are therefore taken from the running platform's
# own stream, which a probe session of the same request commits first
PROBE = Request(prompt=PROMPT, max_new_tokens=40, seed=21)
PROBE_SESSION = "s-1"


def sessions_records(records: Sequence[RoundRecord]) -> dict[str, list[tuple[RoundRecord, RoundRow]]]:
    """Each session's records with its row, in plan order."""
    by_session: dict[str, list[tuple[RoundRecord, RoundRow]]] = {}
    for record in sorted(records, key=lambda record: record.plan_id):
        for row in record.rows:
            by_session.setdefault(row.session_id, []).append((record, row))
    return by_session


def cut_mid_block(row: RoundRow) -> bool:
    """Whether the coordinator applied fewer tokens than the verdict committed, which is always the kept plus one."""
    return row.committed_count < row.accepted_count + 1


def later_rounds(records: Sequence[RoundRecord]) -> list[tuple[int, int]]:
    """The probe's decode rounds after its first that committed two tokens or more and that the probe's own token limit
    did not cut, as pairs of (the offset of the round's first token in the stream, the round's committed count), in
    order."""
    rounds: list[tuple[int, int]] = []
    offset, decoded = 0, 0
    for record, row in sessions_records(records)[PROBE_SESSION]:
        if record.operation is Operation.DECODE:
            if decoded and row.committed_count >= 2 and not cut_mid_block(row):
                rounds.append((offset, row.committed_count))
            decoded += 1
        offset += row.committed_count
    return rounds


def cuts(probed: Outcome, records: Sequence[RoundRecord]) -> tuple[Request, Request, Request]:
    """Three requests that the probe's stream cuts. One sets the limit one token into the last round of two tokens or
    more, so the round is cut mid-block. Another puts a stop token at a place in such a round before its last token
    that the stream has not committed before, cut mid-block too. The last sets the limit at that last round's end,
    which no round passes."""
    rounds = later_rounds(records)
    assert rounds, "the probe's stream holds no later round of two tokens or more"
    offset, count = rounds[-1]
    tokens = probed.tokens
    places = [at for start, size in rounds for at in range(start, start + size - 1)]
    stops = [tokens[at] for at in places if tokens[at] not in tokens[:at]]
    assert stops, "no token before a later round's last is the first of its kind in the stream"
    at_the_limit = dataclasses.replace(PROBE, max_new_tokens=offset + 1)
    at_a_stop = dataclasses.replace(PROBE, stop_token_ids=(stops[0],))
    on_a_boundary = dataclasses.replace(PROBE, max_new_tokens=offset + count)
    return at_the_limit, at_a_stop, on_a_boundary


@pytest.fixture(scope="module")
def three_sessions(
    tmp_path_factory,
) -> tuple[tuple[Request, ...], list[Outcome], list[RoundRecord], list[RoundRecord]]:
    """The probe served alone, then the three requests cut from its stream served one after another by another
    one-process ring. The result holds the requests, their streams, that ring's round records and the probe's."""

    async def probe() -> tuple[Outcome, list[RoundRecord]]:
        async with one_process_ring(profile(), tmp_path_factory.mktemp("probe")) as ring:
            probed = await outcome(ring.endpoint.submit(PROBE))
        return probed, ring.round_records()

    probed, probe_records = run(probe())
    asked = cuts(probed, probe_records)

    async def scenario() -> tuple[list[Outcome], list[RoundRecord]]:
        async with one_process_ring(profile(), tmp_path_factory.mktemp("three-sessions")) as ring:
            served = [await outcome(ring.endpoint.submit(request)) for request in asked]
        return served, ring.round_records()

    served, records = run(scenario())
    return asked, served, records, probe_records


def verdict(row: RoundRow) -> tuple[int, int, int, int]:
    """What the tail's verdict fixed for a decode row, which no cut by the coordinator changes, is its start,
    positions, drafts and kept count."""
    return row.start_position, row.position_count, row.draft_count, row.accepted_count


@pytest.mark.assertion("RECORD-1")
def test_the_round_records_count_what_the_coordinator_applied_and_the_client_received(three_sessions):
    """Per session the records' committed counts sum to the tokens delivered, at offsets 0, 1, 2 without a gap; a
    decode row's draft count is its drafts and each kept count is the verdict's, as the next start shows and, for the
    round a cut ends, as the probe's round at that start shows, which served the same stream uncut there; the limit
    and stop sessions are cut mid-block and the third ends on a round's end. Acceptance evidence that inflates E[c],
    clamps a cut round's kept count, disagrees with what the client got, or delivers a token twice fails."""
    asked, served, records, probe_records = three_sessions
    by_session = sessions_records(records)
    probe = [
        verdict(row)
        for record, row in sessions_records(probe_records)[PROBE_SESSION]
        if record.operation is Operation.DECODE
    ]
    assert list(by_session) == ["s-1", "s-2", "s-3"]
    for result, rows in zip(served, by_session.values(), strict=True):
        decode = [row for record, row in rows if record.operation is Operation.DECODE]
        assert sum(row.committed_count for _, row in rows) == len(result.tokens)
        assert result.offsets == tuple(range(len(result.tokens)))
        assert {row.draft_count for row in decode} == {K}
        assert all(row.draft_count == row.position_count - 1 for row in decode)
        assert all(
            later.start_position - row.start_position == row.accepted_count + 1 == row.committed_count
            for row, later in itertools.pairwise(decode)
        )
        assert [verdict(row) for row in decode] == probe[: len(decode)]
    reasons = [FinishReason.MAX_TOKENS, FinishReason.STOP_TOKEN, FinishReason.MAX_TOKENS]
    assert [result.reason for result in served] == reasons
    assert served[1].tokens[-1] == asked[1].stop_token_ids[0]
    assert [cut_mid_block(rows[-1][1]) for rows in by_session.values()] == [True, True, False]


@pytest.mark.assertion("LIMIT-1")
def test_a_session_that_ends_mid_block_drafts_no_next_block(three_sessions):
    """The sessions cut at their limit and at a stop token record draft time in every decode round but their last,
    which drafted nothing. A tail that drafts past a session's end, wasting a pass for a request that has ended or
    reading past the context, fails."""
    _, _, records, _ = three_sessions
    by_session = sessions_records(records)
    for session_id in ("s-1", "s-2"):
        decode = [record for record, _ in by_session[session_id] if record.operation is Operation.DECODE]
        assert [record.draft_us > 0 for record in decode] == [True] * (len(decode) - 1) + [False]


@pytest.mark.assertion("LIMIT-1")
@pytest.mark.parametrize(
    ("model", "prompt_length"),
    [
        pytest.param(DEEPSEEK_V4_TINY, 200, id="tiny-200-and-53-and-3-fill-256"),
        pytest.param(DEEPSEEK_V4_TINY_LONG, 968, id="tiny-long-968-and-53-and-3-fill-1024"),
    ],
)
def test_a_prompt_that_fills_the_context_up_to_its_limit_finishes_at_the_limit(tmp_path, model, prompt_length):
    """A prompt with 53 new tokens, prompt + 53 + K = the context's positions, finishes max_tokens with 53 tokens and
    no draft time in its last round, and the ring serves the next request: the tiny's 256, and the long tiny's 1,024,
    whose prompt crosses the indexer's rung past 64 entries at position 259 and the plain compressor's at 519. A
    drafter run past its position table, a block drafted after the limit, or a read the context's keys don't hold (a
    frame index without its rung's lanes, a stage without its key's step) fails."""
    filling = Request(prompt=prompts(1, 9, (prompt_length, prompt_length))[0], max_new_tokens=53, seed=31)

    async def scenario() -> tuple[Outcome, Outcome, list[RoundRecord]]:
        async with one_process_ring(profile(), tmp_path, model=model) as ring:
            full = await outcome(ring.endpoint.submit(filling))
            after = await outcome(ring.endpoint.submit(request()))
        return full, after, ring.round_records()

    full, after, records = run(scenario())
    last = sessions_records(records)["s-1"][-1][0]
    assert full.reason is FinishReason.MAX_TOKENS
    assert len(full.tokens) == filling.max_new_tokens
    assert last.draft_us == 0
    assert after.reason is FinishReason.MAX_TOKENS


FORGED_STAMP = StageStamp(arrival_us=1, started_us=2, departure_us=3)


def forged(plan: Plan, row: PlanRow, **identity: int) -> RoundResult:
    """A result for `plan` under another identity, committing a token and a block no tail made."""
    session = SessionRef(session_id=row.session_id, session_epoch=row.session_epoch)
    committed = RowResult(
        session=session,
        start_position=row.start_position,
        position_count=row.position_count,
        draft_count=0,
        accepted_count=0,
        committed=(7,),
        next_drafts=(1, 2, 3),
    )
    return RoundResult(
        plan=msgspec.structs.replace(plan, **identity),
        rows=(committed,),
        stage_stamps=(FORGED_STAMP,),
        verify_us=0,
        draft_us=0,
    )


@pytest.mark.assertion("FENCE-2")
def test_a_result_that_names_no_plan_in_flight_is_dropped_and_changes_nothing(tmp_path):
    """While the session's first plan flies, results forged from it under fencing token 2, ring epoch 2 and a plan id
    never issued are each dropped by reason, and the session then delivers and records exactly what the same request
    does served alone. A stale or foreign result that commits tokens fails."""
    asked = request(max_new_tokens=12)

    async def scenario() -> tuple[Outcome, Outcome, list[dict[str, object]], list[RoundRecord]]:
        async with one_process_ring(profile(), tmp_path) as ring:
            handle = ring.endpoint.submit(asked)
            (flying,) = ring.coordinator.in_flight
            for identity in ({"fencing_token": 2}, {"ring_epoch": 2}, {"plan_id": 99}):
                ring.coordinator.complete(forged(flying, flying.rows[0], **identity))
            fenced = await outcome(handle)
            alone = await outcome(ring.endpoint.submit(asked))
        return fenced, alone, ring.events(), ring.round_records()

    fenced, alone, events, records = run(scenario())
    by_session = sessions_records(records)
    counts = {
        session_id: [(row.start_position, row.accepted_count, row.committed_count) for _, row in rows]
        for session_id, rows in by_session.items()
    }
    assert named(events, EventName.COORDINATOR_RESULT_DROPPED, "plan_id", "reason") == [
        (1, "fencing_token"),
        (1, "ring_epoch"),
        (99, "unknown_plan"),
    ]
    assert fenced == alone
    assert counts["s-1"] == counts["s-2"]
    assert 99 not in {record.plan_id for record in records}


# units: tokens; two blocks of K + 1, so a round that commits them moves the anchor past every position the stage wrote
PAST_THE_STAGE = 2 * (K + 1)
PATIENCE_S = 30.0
# units: seconds between two looks at the coordinator's plans in flight; a decode round takes tens of milliseconds
POLL_S = 0.005


def decode_flies(ring: Ring) -> bool:
    """Whether a decode plan is in flight."""
    return any(plan.operation is Operation.DECODE for plan in ring.coordinator.in_flight)


async def decoding(ring: Ring) -> Plan:
    """The coordinator's plan in flight once it is a decode plan; `TimeoutError` past PATIENCE_S."""
    async with asyncio.timeout(PATIENCE_S):
        while not decode_flies(ring):  # noqa: ASYNC110  # why: plans in flight are state, and no event marks one
            await asyncio.sleep(POLL_S)
    (flying,) = ring.coordinator.in_flight
    return flying


def past_the_stage(plan: Plan) -> RoundResult:
    """A result under `plan`'s own identity whose row commits two blocks of tokens, so the coordinator's next plan
    starts past every position the stage wrote."""
    result = forged(plan, plan.rows[0])
    (row,) = result.rows
    return dataclasses.replace(result, rows=(dataclasses.replace(row, committed=(7,) * PAST_THE_STAGE),))


@pytest.mark.assertion("ENDPOINT-2")
def test_a_coordinator_whose_link_closed_refuses_requests_and_changes_nothing_at_a_cancel(tmp_path):
    """A result under the decode plan's own identity commits two blocks, so the next plan starts past the positions the
    stage wrote; the stage refuses it and closes its link with that plan in flight, and the coordinator stops. The
    served and the queued session's streams end with CoordinatorStoppedError, a new request is refused by name, and
    a cancel of either session then changes nothing. A coordinator that admits after it stopped opens a stream
    nothing finishes, and a cancel that reaches a stream the stop closed raises KeyError."""

    async def scenario() -> tuple[tuple[Plan, ...], list[dict[str, object]]]:
        async with one_process_ring(profile(), tmp_path) as ring:
            served = ring.endpoint.submit(request(max_new_tokens=40))
            queued = ring.endpoint.submit(request(seed=12))
            flying = await decoding(ring)
            ring.coordinator.complete(past_the_stage(flying))
            with pytest.raises(CoordinatorStoppedError, match="'s-1'"):
                await outcome(served)
            with pytest.raises(CoordinatorStoppedError, match="'s-2'"):
                await outcome(queued)
            stalled = ring.coordinator.in_flight
            with pytest.raises(RequestRefused, match="coordinator_stopped"):
                ring.endpoint.submit(request())
            ring.endpoint.cancel(served.session.session_id)
            ring.endpoint.cancel(queued.session.session_id)
        return stalled, ring.events()

    stalled, events = run(scenario())
    assert [plan.operation for plan in stalled] == [Operation.DECODE]
    assert named(events, EventName.STAGE_FRAME_REFUSED, "reason") == [("position_gap",)]
    assert named(events, EventName.SESSION_REQUEST_REFUSED, "reason") == [("coordinator_stopped",)]
    assert named(events, EventName.SESSION_REQUEST_FINISHED, "session_id") == []


# why: three 16-position chunks, of which the one-process ring's depth, its one stage plus one, puts two in flight at
# the submit, the third once the first is back
CHUNKED_PROMPT = tuple(range(1, 41))


@pytest.mark.assertion("PIPE-1")
def test_a_prompt_chunks_result_ahead_of_its_predecessors_fails_the_role_and_delivers_nothing(tmp_path):
    """While a 40-token prompt's first two chunks fly, a result for the second, under its own plan's identity and
    committing a token, fails the role with PromptOrderError; once the first chunk's own result is applied, the third
    chunk's, starting past the forged one, fails it the same way. The client receives nothing before the stop, and the
    round records hold the first chunk alone. A coordinator that applied a chunk wherever it starts would move the
    prompt past a gap and deliver the forged token."""

    async def forge_ahead(ring: Ring) -> None:
        async with ring:
            handle = ring.endpoint.submit(request(prompt=CHUNKED_PROMPT))
            _, second = ring.coordinator.in_flight
            with pytest.raises(PromptOrderError, match="'s-1': a prompt chunk from 16 came back with 0 applied"):
                ring.coordinator.complete(forged(second, second.rows[0]))
            with pytest.raises(CoordinatorStoppedError, match="'s-1'"):
                await handle.next()

    async def scenario() -> tuple[pytest.ExceptionInfo[ExceptionGroup], list[RoundRecord]]:
        ring = one_process_ring(profile(), tmp_path)
        with pytest.raises(ExceptionGroup, match="unhandled errors in a TaskGroup") as failed:
            await forge_ahead(ring)
        return failed, ring.round_records()

    failed, records = run(scenario())
    assert failed.group_contains(PromptOrderError, match="from 32 came back with 16 applied")
    assert [(record.plan_id, record.rows[0].start_position) for record in records] == [(1, 0)]


SESSION_SCOPED = {
    EventName.SESSION_REQUEST_ADMITTED.value,
    EventName.SESSION_REQUEST_FINISHED.value,
    EventName.STAGE_STATE_RELEASED.value,
}


@pytest.mark.assertion("TELEMETRY-1")
def test_every_line_of_the_coordinators_record_is_a_catalog_event_with_its_ids(tmp_path):
    """After a refused request, a dropped result, two finished sessions and a stop, every line of the one-process
    ring's record is a catalog event, with the envelope in order, offsets 0, 1, 2 without a gap, a UTC timestamp,
    the catalog's level, outcome, subsystem and phase, the ring's ids, a session's id exactly on its session's
    events, and exactly the event's catalog fields. A coordinator event outside the catalog, an id leaking past its
    scope, or a field that could carry request text fails."""

    async def scenario() -> list[dict[str, object]]:
        async with one_process_ring(profile(), tmp_path) as ring:
            with pytest.raises(RequestRefused, match="temperature_out_of_range"):
                ring.endpoint.submit(request(temperature=2.5))
            handle = ring.endpoint.submit(request())
            (flying,) = ring.coordinator.in_flight
            ring.coordinator.complete(forged(flying, flying.rows[0], fencing_token=2))
            await outcome(handle)
            await outcome(ring.endpoint.submit(request(seed=12)))
        return ring.events()

    lines = run(scenario())
    assert {line["event_name"] for line in lines} == {
        "session.request.refused",
        "session.request.admitted",
        "session.request.finished",
        "coordinator.result.dropped",
        "stage.state.released",
        "transport.endpoint.bound",
        "transport.link.opened",
        "transport.link.closed",
    }
    assert [line["offset"] for line in lines] == list(range(len(lines)))
    assert len({line["node_run_id"] for line in lines}) == 1
    for line in lines:
        spec = EVENTS[EventName(line["event_name"])]
        keys = list(line)
        ids = set(keys[len(ENVELOPE) : len(keys) - len(spec.fields)])
        stamp = datetime.fromisoformat(str(line["ts"]))
        expected_ids = PROCESS_IDS | ({"session_id"} if line["event_name"] in SESSION_SCOPED else set())
        assert keys[: len(ENVELOPE)] == ENVELOPE
        assert keys[len(keys) - len(spec.fields) :] == list(spec.fields)
        assert ids == expected_ids
        assert (line["ring_id"], line["epoch"]) == ("ring-1", "1")
        assert stamp.utcoffset() == timedelta(0)
        assert (line["schema_version"], line["evidence_kind"]) == (2, "self_report")
        assert (line["subsystem"], line["phase"]) == (spec.subsystem, spec.phase.value)
        routine = line.get("reason") in spec.info_reasons
        assert line["level"] == ("INFO" if routine else spec.level.value)
        assert line["outcome"] == ("success" if routine else spec.outcome.value)
