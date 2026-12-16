"""The benchmark's statistics against values computed by hand (BENCH-1 to BENCH-3), and the identity check over two
runs' records written by hand (IDENTITY-1).

Each expected value is derived in the test's docstring or its table from each statistic's definition, never by the code
under test.
"""

import json
import re
from dataclasses import replace
from pathlib import Path

import msgspec
import pytest

from pluralis.cli.bench_results import RequestRecord, summaries
from pluralis.cli.metrics import (
    Delivery,
    Round,
    acceptance,
    effective_rate,
    interval_rate,
    median_lower_bound,
    median_lower_bound_rank,
    quantile,
)
from pluralis.cli.workload import WorkloadRequest
from pluralis.contracts.limits import MAX_DRAFT_LENGTH, MAX_TOKEN_ID
from pluralis.contracts.plan import Operation
from pluralis.engine.coordinator.endpoint import Request
from pluralis.testing import identity
from pluralis.testing.bench import Settings, deliveries, record_of
from pluralis.testing.bench_client import Streamed


@pytest.mark.unit
@pytest.mark.assertion("BENCH-1")
@pytest.mark.parametrize(
    ("counts", "times_s", "expected"),
    [
        ([1, 3, 0, 4], [0.5, 1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5], 7.0),
        ([1, 2], [2.0, 2.25, 2.25], 8.0),
        ([5], [1.0] * 5, None),
        ([1, 1], [3.0, 3.0], None),
    ],
    ids=["three-deliveries-one-empty-round", "two-deliveries", "one-delivery", "one-instant"],
)
def test_the_rate_counts_the_tokens_after_the_first_delivery_over_the_deliveries_span(counts, times_s, expected):
    """Rounds committing 1, 3, nothing and 4 tokens arrive at 0.5 s, 1.0 s and 1.5 s: (8 - 1) / (1.5 - 0.5) = 7.0
    tok/s; rounds of 1 and 2 at 2.0 s and 2.25 s give 2 / 0.25 = 8.0; one delivery, or deliveries at one instant, have
    no rate. A rate that counts the first delivery's tokens, times a delivery by its last token, or calls a one-burst
    answer zero fails."""
    assert interval_rate(deliveries(counts, times_s)) == expected


@pytest.mark.unit
@pytest.mark.assertion("BENCH-15")
@pytest.mark.parametrize(
    ("found", "ttft_s", "expected"),
    [
        ([Delivery(at_s=1.0, tokens=2), Delivery(at_s=2.5, tokens=6)], 1.0, 3.2),
        ([Delivery(at_s=2.0, tokens=5)], 2.0, 2.5),
        ([Delivery(at_s=0.5, tokens=1), Delivery(at_s=1.5, tokens=4)], 1.5, 5 / 1.5),
        ([Delivery(at_s=1.0, tokens=2), Delivery(at_s=2.0, tokens=3)], 2.5, 2.0),
        ([Delivery(at_s=1.0, tokens=2), Delivery(at_s=1.0, tokens=6)], 1.0, 8.0),
        ([Delivery(at_s=1.0, tokens=2), Delivery(at_s=2.5, tokens=6)], None, None),
        ([], 1.0, None),
    ],
    ids=[
        "paced-after-the-first-delivery",
        "one-delivery",
        "first-delivery-without-text",
        "first-text-after-the-last-delivery",
        "the-rest-at-one-instant",
        "no-first-text",
        "no-delivery",
    ],
)
def test_the_effective_rate_is_the_tokens_over_the_turn_from_submission_to_the_last_delivery(found, ttft_s, expected):
    """Submitted at 0 s: 8 tokens, 2 with the first text at 1.0 s and 6 more at 2.5 s, take 2.5 s, so 3.2 tok/s; 5 in
    one delivery at 2.0 s are 2.5 tok/s; a first delivery at 0.5 s that renders no text, then 4 tokens with the text
    at 1.5 s, take 1.5 s, 3.33 tok/s; 5 tokens by 2.0 s whose text shows at 2.5 s take 2.5 s, 2.0 tok/s; 8 tokens all
    by 1.0 s, 8.0 tok/s; no first text or no delivery give none. Pacing from the first delivery while F waits for the
    text counts the 1.0 s gap twice (2.0), the rate itself (4.0) or the first token's wait left out (5.33) read other
    numbers, and a missing time taken as zero would rate an in-process request."""
    assert effective_rate(found, ttft_s, 0.0) == pytest.approx(expected, abs=1e-12)


@pytest.mark.unit
@pytest.mark.assertion("BENCH-15")
def test_a_record_through_the_endpoint_takes_its_effective_rate_from_its_submission():
    """Eight tokens submitted at 1.0 s, the prefill's one arriving at 1.5 s with no text, a round's four at 2.5 s with
    the first text, 1.5 s after submission, and a round's three at 3.5 s: the rate is 7 / 2.0 = 3.5 tok/s and the
    effective rate 8 over the 2.5 s turn, 3.2 tok/s. Timed from the driver's clock's 0, or with the first text's wait
    counted twice, it would be 8 / 3.5 = 2.286; from the first delivery 4.0, and from the last 5.333."""
    asked = WorkloadRequest(id="p", gates_label="prose", prompt_ids=(1, 2), seed=7, max_new=8, temp=1.0, top_p=1.0)
    stream = Streamed(
        session_id="s",
        tokens=(1, 2, 3, 4, 5, 6, 7, 8),
        times_s=(1.5, *[2.5] * 4, *[3.5] * 3),
        finish="length",
        submitted_s=1.0,
        ttft_s=1.5,
    )
    rows = [(Operation.PREFILL, 0, 0, 1), (Operation.DECODE, 3, 3, 4), (Operation.DECODE, 3, 2, 3)]
    settings = Settings(draft_length=3, temperature=None, top_p=None, max_new_tokens=None, endpoint=True)

    record = record_of(asked, Request(prompt=(1, 2), max_new_tokens=8), stream, rows, (1.0, 1.0, "sampled"), settings)

    assert (record.rate_tok_s, record.effective_tok_s) == pytest.approx((3.5, 3.2), abs=1e-12)


@pytest.mark.unit
@pytest.mark.assertion("BENCH-1")
def test_a_round_that_commits_nothing_makes_no_delivery():
    """A prefill chunk that commits no token is no delivery; the next round's tokens are timed by their first token."""
    assert deliveries([0, 1, 2], [0.75, 1.25, 1.5]) == [Delivery(at_s=0.75, tokens=1), Delivery(at_s=1.25, tokens=2)]


@pytest.mark.unit
@pytest.mark.assertion("BENCH-2")
@pytest.mark.parametrize(
    ("n", "rank"),
    [(50, 19), (100, 42), (200, 88), (5, 1), (4, None)],
    ids=["n-50", "n-100", "n-200", "n-5-first-bound", "n-4-no-bound"],
)
def test_the_lower_bound_of_the_median_is_the_order_statistic_gates_names(n, rank):
    """The bound is the k-th smallest rate, k = 19 at 50 rates, 42 at 100 and 88 at 200. At 5 rates P(Binomial(5, 0.5)
    <= 0) = 1/32 is at most 0.05 and P(<= 1) = 6/32 is not, so k = 1; at 4, 1/16 already exceeds 0.05, so there is no
    bound. A rank off by one, a two-sided level or a bound invented where none exists fails."""
    assert median_lower_bound_rank(n) == rank


@pytest.mark.unit
@pytest.mark.assertion("BENCH-2")
def test_the_bound_and_the_quantiles_are_read_from_the_sorted_rates():
    """At five rates the bound is the smallest, 1.0; the median of 1, 2, 3, 4 is 2.5 and the tenth percentile 1.3,
    interpolated at position 0.3. A bound read from the unsorted rates, or a quantile without interpolation, fails."""
    rates = [5.0, 1.0, 4.0, 2.0, 3.0]
    assert median_lower_bound(rates) == 1.0
    assert quantile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.5
    assert quantile([4.0, 1.0, 3.0, 2.0], 0.1) == pytest.approx(1.3, abs=1e-12)


@pytest.mark.unit
@pytest.mark.assertion("BENCH-3")
def test_acceptance_reads_full_rounds_that_did_not_end_their_request_for_e_c_and_every_drafted_round_for_the_rest():
    """At K = 3, rounds (drafted, kept, committed) of (3, 3, 4), (3, 1, 2) and (3, 0, 1) are full and did not end
    their request, so the survival is 2/3, 1/3, 1/3 and E[C] = 1 + 4/3 = 7/3. (3, 2, 1) ended its request cut by the
    stop, (3, 3, 4) ended its request with its kept drafts and one committed, and (2, 2, 3) offered two drafts, so none
    of them enters E[C], as the previous harness's analyser leaves every round that ended a request; all count as
    drafted: 11 kept of 17 offered over 6 drafted rounds, 11/6 kept a round, and 5 of 6 kept their first draft. The
    undrafted (0, 0, 1) counts only as a round. An E[C] over a round that ended its request, which the old analyser
    left out though it committed in full, a share over the rounds rather than the drafts, or a first-draft rate over
    undrafted rounds fails."""
    rounds = [
        Round(drafted=3, accepted=3, committed=4, terminal=False),
        Round(drafted=3, accepted=1, committed=2, terminal=False),
        Round(drafted=3, accepted=0, committed=1, terminal=False),
        Round(drafted=3, accepted=2, committed=1, terminal=True),
        Round(drafted=3, accepted=3, committed=4, terminal=True),
        Round(drafted=2, accepted=2, committed=3, terminal=False),
        Round(drafted=0, accepted=0, committed=1, terminal=False),
    ]
    taken = acceptance(rounds, 3)
    assert taken.survival == pytest.approx((2 / 3, 1 / 3, 1 / 3), abs=1e-12)
    assert taken.expected_committed == pytest.approx(7 / 3, abs=1e-12)
    assert taken.accepted_per_round == pytest.approx(11 / 6, abs=1e-12)
    assert taken.share_accepted == pytest.approx(11 / 17, abs=1e-12)
    assert taken.first_draft_acceptance == pytest.approx(5 / 6, abs=1e-12)
    assert (taken.rounds, taken.drafted_rounds) == (7, 6)


@pytest.mark.unit
@pytest.mark.assertion("BENCH-3")
def test_plain_decoding_commits_one_token_a_round_and_has_no_draft_to_accept():
    """At K = 0 every round commits one token, so E[C] is 1 and nothing was offered to accept."""
    taken = acceptance([Round(drafted=0, accepted=0, committed=1, terminal=False)] * 3, 0)
    assert (taken.expected_committed, taken.survival, taken.share_accepted) == (1.0, (), None)


# why: two prompt digests, the SHA-256 of two different prompts' token ids, as the driver records each request's
PROMPT = "a" * 64
# why: every request's token limit, which SAME's eight tokens reach
LIMIT = 8
OTHER_PROMPT = "b" * 64
# why: the stop token every run here records, a token id none of the streams below holds but where it ends one
STOP = 0


def write_run(
    folder: Path,
    *,
    draft_length: int,
    greedy: bool,
    requests: list[tuple[str, list[int], int]],
    model_id: str = "deepseek-v4-tiny",
    prompt: str = PROMPT,
    counted: int | None = None,
) -> Path:
    """A run folder as the driver writes it: the result's run id, model, settings, its stop token STOP among them, and
    request count (`counted`, the lines written by default), and one line per request, each at the greedy setting or
    the card's, its prompt's digest, its tokens and their count, finished at its limit of eight or on a stop token
    before it, and the decode rounds that committed its tokens after the prefill's first, one a round, the first
    drafting `drafted` drafts."""
    folder.mkdir()
    settings = {"draft_length": draft_length, "temperature": None, "top_p": None, "stop_token_ids": [STOP]}
    result = {
        "run_id": f"{folder.name}-0a1b2c3d",
        "settings": settings,
        "manifest": {"ring_id": "r", "model_id": model_id, "stages": ["head", "body", "tail"]},
        "requests": len(requests) if counted is None else counted,
    }
    (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
    # why: a greedy test ring admits temperature 0 and its profile's top-p of 1; the card's run admits 1 and 1
    temperature, top_p = (0.0, 1.0) if greedy else (1.0, 1.0)
    lines = [
        {
            "id": key,
            "occurrence": 0,
            "prompt_sha256": prompt,
            "max_new_tokens": LIMIT,
            "temperature": temperature,
            "top_p": top_p,
            "seed": 7,
            "tokens": tokens,
            "committed": len(tokens),
            "finish": "max_tokens" if len(tokens) == LIMIT else "stop_token",
            "rounds": [[drafted if index == 0 else 0, 0, 1] for index in range(len(tokens) - 1)],
        }
        for key, tokens, drafted in requests
    ]
    (folder / "requests.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return folder


SAME = [5, 9, 9, 2, 4, 7, 1, 3]


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
@pytest.mark.parametrize(
    ("on_tokens", "passed", "divergent_at"),
    [
        (SAME, True, []),
        ([5, 9, 9, 2, 4, 8, 1, 3], False, [5]),
        ([*SAME[:6], STOP], False, [6]),
    ],
    ids=["identical", "token-5-differs", "stream-ends-early"],
)
def test_the_identity_check_refuses_a_divergence_at_its_first_token(tmp_path, on_tokens, passed, divergent_at):
    """Request b's drafting stream against its plain stream: equal passes; a token changed at index 5 is refused at
    5; a stream that ends on its stop token after 6 tokens is refused at 6. Request a stays equal. A check that
    compares only lengths, stops at the first request, or reports the last difference fails."""
    on = write_run(tmp_path / "on", draft_length=3, greedy=True, requests=[("a", SAME, 3), ("b", on_tokens, 3)])
    off = write_run(tmp_path / "off", draft_length=0, greedy=True, requests=[("a", SAME, 0), ("b", SAME, 0)])
    found = identity.compare(identity.read_run(on), identity.read_run(off))
    assert (found.passed, [d.index for d in found.divergences], found.compared) == (passed, divergent_at, 2)


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
@pytest.mark.parametrize(
    ("on", "off", "refusal"),
    [
        ((3, True, 3), (0, True, 3), "the off run drafted"),
        ((3, True, 0), (0, True, 0), "the on run drafted nothing"),
        ((3, False, 3), (0, True, 0), "the on run did not serve the greedy setting"),
        ((1, True, 2), (0, True, 0), "the on run drafted more than its K in a round"),
    ],
    ids=["off-run-drafted", "on-run-drafted-nothing", "on-run-sampled", "on-run-drafted-past-its-k"],
)
def test_the_identity_check_refuses_runs_that_are_not_the_greedy_on_and_off_pair(tmp_path, on, off, refusal):
    """Equal tokens prove nothing when the plain run drafted, the drafting run never drafted, a run sampled, or the
    drafting run's records offer more drafts in a round than its K, so the pair is refused by name before any token is
    compared. A check that passes such a pair fails."""
    on_k, on_greedy, on_drafted = on
    off_k, off_greedy, off_drafted = off
    on_run = write_run(tmp_path / "on", draft_length=on_k, greedy=on_greedy, requests=[("a", SAME, on_drafted)])
    off_run = write_run(tmp_path / "off", draft_length=off_k, greedy=off_greedy, requests=[("a", SAME, off_drafted)])
    found = identity.compare(identity.read_run(on_run), identity.read_run(off_run))
    assert (found.passed, refusal in found.refusals) == (False, True)


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
@pytest.mark.parametrize(
    ("off_changes", "refusal"),
    [
        ({"model_id": "qwen3.8-tiny"}, "the runs served different models: deepseek-v4-tiny and qwen3.8-tiny"),
        ({"prompt": OTHER_PROMPT}, "the runs served different prompts for a#0"),
    ],
    ids=["another-model", "another-prompt-under-the-same-id"],
)
def test_the_identity_check_refuses_runs_of_another_experiment_before_any_token(tmp_path, off_changes, refusal):
    """Two runs whose request ids and token limits match but whose model, or whose prompt under one request id,
    differs are not one experiment: the pair is refused by name and no token is compared, even though their tokens
    agree. A check that paired requests by id and limit alone would pass two unrelated runs that happened to agree."""
    on_run = write_run(tmp_path / "on", draft_length=3, greedy=True, requests=[("a", SAME, 3)])
    off_run = write_run(tmp_path / "off", draft_length=0, greedy=True, requests=[("a", SAME, 0)], **off_changes)
    found = identity.compare(identity.read_run(on_run), identity.read_run(off_run))
    assert (found.passed, found.compared, refusal in found.refusals) == (False, 0, True)


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
def test_the_identity_check_refuses_runs_that_stopped_at_other_stop_tokens(tmp_path):
    """Two runs alike in every request, whose results record another stop token each, STOP and 6, which neither run's
    tokens hold: they are not one experiment, so the pair is refused by name before any token is compared. A check that
    ignored the stop tokens would take two runs of other end rules as identical whenever no stream stopped."""
    on_run = write_run(tmp_path / "on", draft_length=3, greedy=True, requests=[("a", SAME, 3)])
    off_run = write_run(tmp_path / "off", draft_length=0, greedy=True, requests=[("a", SAME, 0)])
    result = json.loads((off_run / "result.json").read_text())
    (off_run / "result.json").write_text(
        json.dumps(result | {"settings": result["settings"] | {"stop_token_ids": [6]}})
    )

    found = identity.compare(identity.read_run(on_run), identity.read_run(off_run))

    assert (found.passed, found.compared, found.refusals) == (
        False,
        0,
        ("the runs stopped their requests at different stop tokens",),
    )


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
def test_a_drafting_run_one_of_whose_decoded_requests_never_drafted_is_refused(tmp_path):
    """The drafting run's request a drafted, but b decoded with no drafted round at all, its tokens equal to the plain
    run's: the pair is refused naming b before any token is compared. A check that took one drafted round anywhere in
    the run as drafting evidence would pass b's equal tokens, which no speculation produced."""
    on = write_run(tmp_path / "on", draft_length=3, greedy=True, requests=[("a", SAME, 3), ("b", SAME, 0)])
    off = write_run(tmp_path / "off", draft_length=0, greedy=True, requests=[("a", SAME, 0), ("b", SAME, 0)])

    found = identity.compare(identity.read_run(on), identity.read_run(off))

    assert (found.passed, found.refusals) == (False, ("the on run decoded b#0 without drafting in any round",))


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
@pytest.mark.parametrize(
    ("changes", "refusal"),
    [
        (
            {"tokens": SAME[:6]},
            "a#0 holds 6 tokens but committed 8, its decode rounds committed 7 after the first, finished at its limit",
        ),
        ({"tokens": SAME[:6], "committed": 6}, "a#0 holds 6 tokens but its decode rounds committed 7 after the first"),
        ({"finish": "cancelled"}, "a#0 holds 8 tokens but was cancelled"),
        ({"tokens": [], "committed": 0, "rounds": [], "finish": "stop_token"}, "stopped outside 1 to its limit of 8"),
        (
            {"tokens": [], "committed": 0, "rounds": [], "max_new_tokens": 1, "finish": "max_tokens"},
            "a#0 holds 0 tokens but holds no token, finished at its limit of 1",
        ),
        ({"rounds": [[3, 0, 0], *[[0, 0, 1]] * 7]}, "its decode rounds [0] keep more than they drafted or commit"),
        ({"rounds": [[1, 2, 1], *[[0, 0, 1]] * 6]}, "its decode rounds [0] keep more than they drafted or commit"),
        (
            {"tokens": [5, 9], "committed": 2, "rounds": [[0, 0, 1]], "finish": "stop_token"},
            "a#0 holds 2 tokens but stopped on a token that is no stop token",
        ),
        (
            {"tokens": [5, STOP, 9, STOP], "committed": 4, "rounds": [[0, 0, 1]] * 3, "finish": "stop_token"},
            "a#0 holds 4 tokens but a stop token at [1] before its end",
        ),
        ({"tokens": [*SAME[:7], STOP]}, "a#0 holds 8 tokens but finished at its limit on a stop token"),
        (
            {"rounds": [[3, 1, 1], *[[0, 0, 1]] * 6]},
            (
                "its decode rounds [0] keep more than they drafted or commit other than 1 to kept + 1, "
                "kept + 1 before the last"
            ),
        ),
    ],
    ids=[
        "tokens-cut-under-their-own-counts",
        "tokens-cut-under-their-rounds",
        "cancelled",
        "stopped-with-none",
        "none-at-a-limit-of-one",
        "a-round-that-commits-none",
        "a-round-that-keeps-more-than-it-drafted",
        "a-stop-finish-on-no-stop-token",
        "a-stop-token-before-its-end",
        "a-limit-finish-on-a-stop-token",
        "a-round-before-the-last-cut-short",
    ],
)
def test_a_request_whose_tokens_are_not_the_stream_its_own_line_describes_is_refused_by_name(
    tmp_path, changes, refusal
):
    """Request a's line in both runs holds the same tokens cut to six while its committed count, its rounds and its
    finish at the limit still describe eight; or the count cut too, the rounds still eight; or a cancelled stream; or a
    stop with no token; or a stop finish whose last token is no stop token, a stop token before a stream's end, or a
    finish at the limit on a stop token, which the engine names a stop. Each run is refused naming the request and
    what disagrees. A check that compared the token arrays alone would pass two runs cut the same way."""
    folders = {}
    for side, k in (("on", 3), ("off", 0)):
        folder = write_run(tmp_path / side, draft_length=k, greedy=True, requests=[("a", SAME, k)])
        line = json.loads((folder / "requests.jsonl").read_text()) | changes
        (folder / "requests.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
        folders[side] = folder

    for folder in folders.values():
        with pytest.raises(identity.RunRecordError, match=re.escape(refusal)):
            identity.read_run(folder)


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
def test_a_drafting_stream_whose_last_round_is_cut_at_its_limit_is_compared(tmp_path):
    """The drafting run's last decode round kept two of its three drafts but commits one token, the limit reached, as
    the coordinator trims a request's last round: the stream is the one its line describes, and the pair passes. A
    check that held the last round to kept + 1 too would refuse every stream its limit cut mid-round."""
    on = write_run(tmp_path / "on", draft_length=3, greedy=True, requests=[("a", SAME, 3)])
    line = json.loads((on / "requests.jsonl").read_text()) | {"rounds": [[3, 0, 1], *[[0, 0, 1]] * 5, [3, 2, 1]]}
    (on / "requests.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    off = write_run(tmp_path / "off", draft_length=0, greedy=True, requests=[("a", SAME, 0)])

    assert identity.compare(identity.read_run(on), identity.read_run(off)).passed


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
@pytest.mark.parametrize(
    ("changes", "field"),
    [
        (
            {"tokens": [], "committed": 0, "max_new_tokens": 0, "finish": "max_tokens", "rounds": [[3, 0, 0]]},
            "max_new_tokens",
        ),
        ({"committed": -1}, "committed"),
        ({"rounds": [[3, -1, 1]]}, "rounds"),
        ({"prompt_sha256": ""}, "prompt_sha256"),
        ({"prompt_sha256": "a" * 63}, "prompt_sha256"),
        ({"prompt_sha256": "g" * 64}, "prompt_sha256"),
        ({"prompt_sha256": "A" * 64}, "prompt_sha256"),
        ({"prompt_sha256": "a" * 63 + "\n"}, "prompt_sha256"),
        ({"prompt_sha256": "a" * 64 + "\n"}, "prompt_sha256"),
    ],
    ids=[
        "an-empty-stream-at-a-limit-of-none",
        "a-negative-count",
        "a-negative-round-counter",
        "an-empty-prompt-digest",
        "a-prompt-digest-cut-short",
        "a-prompt-digest-that-is-not-hex",
        "an-uppercase-prompt-digest",
        "a-prompt-digest-cut-short-by-a-newline",
        "a-prompt-digest-with-a-newline-after-it",
    ],
)
def test_a_request_line_outside_its_fields_domains_is_refused_naming_the_field(tmp_path, changes, field):
    """A request line with a token limit of none and an empty stream finished at it, a drafting round committing
    nothing beside it, a count or round counter below zero, or a prompt digest that is not a SHA-256's 64 lowercase
    hex digits, empty, cut short, not hex, in capitals, or ending in a newline in a digit's place or after the last,
    is refused naming the field before any request is compared. A reader that took such a pair would certify two
    empty, impossible streams as identical, or two runs with no prompt digest between them as serving the same
    prompts."""
    folder = write_run(tmp_path / "on", draft_length=3, greedy=True, requests=[("a", SAME, 3)])
    line = json.loads((folder / "requests.jsonl").read_text()) | changes
    (folder / "requests.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")

    with pytest.raises(msgspec.ValidationError, match=field):
        identity.read_run(folder)


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
def test_a_run_whose_request_lines_fall_short_of_its_result_is_refused_by_name(tmp_path):
    """A run whose result counts two requests but whose request file holds one line, as a file cut at a request's
    boundary does, is refused naming the folder and both counts. A reader that took whatever lines remained could
    pass two runs cut at the same request."""
    run = write_run(tmp_path / "on", draft_length=3, greedy=True, requests=[("a", SAME, 3)], counted=2)
    with pytest.raises(identity.RunRecordError, match="holds 1 request lines; its result counts 2"):
        identity.read_run(run)


def served(key: str, occurrence: int, rate: float, rounds: tuple[tuple[int, int, int], ...]) -> RequestRecord:
    """A served prose request: its occurrence of prompt `key`, its rate and its decode rounds."""
    return RequestRecord(
        id=key,
        occurrence=occurrence,
        gates_label="prose",
        prompt_sha256=PROMPT,
        prompt_tokens=4,
        max_new_tokens=8,
        temperature=1.0,
        top_p=1.0,
        seed=7,
        session_id=f"s-{key}-{occurrence}",
        finish="length",
        tokens=(1, 2, 3, 4),
        committed=4,
        deliveries=2,
        first_delivery_tokens=1,
        t_first_s=0.0,
        t_last_s=1.0,
        rate_tok_s=rate,
        first_token_s=0.0,
        ttft_s=None,
        effective_tok_s=None,
        prefill_chunks=1,
        rounds=rounds,
    )


@pytest.mark.unit
@pytest.mark.assertion("BENCH-5")
def test_the_class_statistics_read_each_prompts_first_occurrence_as_the_old_analyser_does():
    """Prompt p served twice, its second occurrence at 2 tok/s with all three drafts kept, and prompt q once: the prose
    class and the whole run each read p's and q's first occurrences, so 2 requests, a median of 15.0 tok/s (halfway
    between 10 and 20) and 0.0 drafts kept a round. Every occurrence would give 3 requests, a median of 10 and 1.0
    kept a round, and weigh a repeated panel prompt twice against the run it repeats."""
    records = [
        served("p", 0, 10.0, ((3, 0, 1),)),
        served("p", 1, 2.0, ((3, 3, 4),)),
        served("q", 0, 20.0, ((3, 0, 1),)),
    ]

    classes = summaries(records, 3)

    for label in ("prose", "all"):
        summary = classes[label]
        assert (summary.requests, summary.median_tok_s) == (2, pytest.approx(15.0, abs=1e-9))
        assert summary.acceptance.accepted_per_round == pytest.approx(0.0, abs=1e-9)


@pytest.mark.unit
@pytest.mark.assertion("BENCH-15")
def test_a_class_reports_its_effective_rates_and_first_texts_tails_without_the_requests_that_have_none():
    """Five requests effective at 2 to 10 tok/s with first texts at 1 to 5 s, and a sixth with neither: the effective
    rate's median is 6, its p10 2 + 0.4 x 2 = 2.8, p5 2.4 and p1 2.08, of 5 rated; the first text's p50 3, p95 4.8 and
    p99 4.96 s, of 5. A tail read from the fast end (the effective rates' p95, 9.6) or a missing value read as zero
    moves a figure."""
    records = [
        replace(served(key, 0, 10.0, ((3, 0, 1),)), effective_tok_s=effective, ttft_s=ttft)
        for key, effective, ttft in zip("abcde", (2.0, 4.0, 6.0, 8.0, 10.0), (1.0, 2.0, 3.0, 4.0, 5.0), strict=True)
    ]
    records.append(served("f", 0, 10.0, ((3, 0, 1),)))

    summary = summaries(records, 3)["prose"]

    effective, ttft = summary.effective, summary.ttft
    assert (effective.rated, ttft.requests) == (5, 5)
    tails = (effective.p50_tok_s, effective.p10_tok_s, effective.p5_tok_s, effective.p1_tok_s)
    assert tails == pytest.approx((6.0, 2.8, 2.4, 2.08), abs=1e-12)
    assert (ttft.p50_s, ttft.p95_s, ttft.p99_s) == pytest.approx((3.0, 4.8, 4.96), abs=1e-12)


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
@pytest.mark.parametrize("token", [-1, MAX_TOKEN_ID + 1], ids=["negative", "past-the-contracts-most"])
def test_a_run_recording_a_token_id_no_model_emits_is_refused_when_read(tmp_path, token):
    """A request whose tokens hold -1, or one past MAX_TOKEN_ID, the contracts' bound on a token id, is refused naming
    the field when the run is read, before any token is compared. A reader that took any integer would compare, and
    pass, two streams that hold the same token no engine can commit."""
    run = write_run(tmp_path / "on", draft_length=3, greedy=True, requests=[("a", [*SAME[:7], token], 3)])

    with pytest.raises(msgspec.ValidationError, match=r"tokens\[7\]"):
        identity.read_run(run)


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
@pytest.mark.parametrize("draft_length", [-1, MAX_DRAFT_LENGTH + 1], ids=["negative", "past-the-frame-formats-most"])
def test_a_run_recording_a_draft_length_the_driver_never_serves_is_refused_when_read(tmp_path, draft_length):
    """A result whose K is -1, or one past MAX_DRAFT_LENGTH, is refused naming the field when the run is read, before
    any token is compared. A reader that took any integer would pass a pair whose drafting run records an impossible K
    beside a round that drafted."""
    run = write_run(tmp_path / "on", draft_length=draft_length, greedy=True, requests=[("a", SAME, 1)])

    with pytest.raises(msgspec.ValidationError, match=r"settings\.draft_length"):
        identity.read_run(run)


@pytest.mark.unit
@pytest.mark.assertion("IDENTITY-1")
def test_a_run_drafting_the_most_a_frame_carries_is_compared(tmp_path):
    """A drafting run at K = MAX_DRAFT_LENGTH, the most a frame carries, and a plain run with equal tokens pass. A
    bound short of MAX_DRAFT_LENGTH would refuse a K the driver serves."""
    on = write_run(tmp_path / "on", draft_length=MAX_DRAFT_LENGTH, greedy=True, requests=[("a", SAME, 3)])
    off = write_run(tmp_path / "off", draft_length=0, greedy=True, requests=[("a", SAME, 0)])

    assert identity.compare(identity.read_run(on), identity.read_run(off)).passed
