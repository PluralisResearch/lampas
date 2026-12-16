"""A teacher-forced continuation on the ring lane's three stage processes (TEACHER-1).

The ring lane's partition runs as an operator would run it (`pluralis.testing.ring.three_stage_ring`): the head [0, 3)
and the body [3, 5) as `python -m pluralis.engine` processes and the tail [5, 8) with the coordinator in the test
process, over TCP. A test ring's endpoint takes the forced request, and the test reads what the client and the rows
record give. The reference is DeepSeek's own model on the tiny V4's seeded weights (`ReferenceV4`), fed the prompt and
the continuation one token at a time, in bf16, the reference implementation, and in float64, the oracle of its declared
algorithm. Since kernels run batched, a recorded row is never compared with another run's by bits or tokens: each row's
logits are within MARGIN-1 of the float64 run and within KERNEL-1's gate of the bf16 run (`outside_margins`), whichever
frame carried it. Nothing of ours is faked."""

import asyncio
from collections.abc import Coroutine
from typing import Final

import pytest
import torch

from pluralis.cli.workload import prompt_digest
from pluralis.contracts.plan import Operation
from pluralis.contracts.round_record import RoundRecord
from pluralis.engine.coordinator.endpoint import FinishReason, Request, RequestRefused, TeacherForcing, TeacherPath
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.stage.teacher_rows import PATH_CODES, TEACHER_ROWS_FILE
from pluralis.testing.manifests import profile
from pluralis.testing.reference import outside_margins
from pluralis.testing.reference.deepseek_v4 import ReferenceV4
from pluralis.testing.ring import Outcome, one_process_ring, outcome, three_stage_ring
from pluralis.testing.teacher import read_rows

# why: 20 tokens fill one 16-position chunk and start a second, so the prefill path's rows come from three chunks
PROMPT: Final = (5, 17, 300, 42, 9, 77, 1, 250, 3, 64, 128, 7, 19, 400, 2, 33, 81, 6, 222, 11)
# why: 13 tokens after the first one leave K = 3's rounds as 4, 4, 4 and 1, the last committing what remains
CONTINUATION: Final = (8, 260, 14, 91, 300, 5, 5, 47, 199, 3, 70, 412, 16, 58)
# why: the rows at positions m - 1 to m + L - 2 read the prompt and every continuation token but the last
FORCED: Final = (*PROMPT, *CONTINUATION[:-1])


def run[T](scenario: Coroutine[object, object, T]) -> T:
    """Run one scenario on its own event loop."""
    return asyncio.run(scenario)


@pytest.fixture(scope="module")
def reference() -> ReferenceV4:
    """DeepSeek's reference in bf16 on the tiny V4's seeded weights, the model the three stages split; it runs FORCED
    once for every case."""
    return ReferenceV4(TINY, SeededWeights(TINY))


@pytest.fixture(scope="module")
def oracle() -> ReferenceV4:
    """The same reference in float64, the oracle of its declared algorithm; it runs FORCED once for every case."""
    return ReferenceV4(TINY, SeededWeights(TINY), dtype=torch.float64)


@pytest.mark.slow
@pytest.mark.assertion("TEACHER-1")
@pytest.mark.parametrize(
    ("path", "draft_length", "tokens", "decode_rounds"),
    [
        pytest.param(TeacherPath.VERIFY, 3, CONTINUATION, [(3, 3, 4)] * 3 + [(0, 0, 1)], id="verify-k3"),
        pytest.param(TeacherPath.VERIFY, 0, CONTINUATION, [(0, 0, 1)] * 13, id="verify-k0"),
        pytest.param(TeacherPath.PREFILL, 3, CONTINUATION[-1:], [], id="prefill-k3"),
    ],
)
def test_a_forced_continuation_commits_its_tokens_and_records_the_rows_the_ring_computes(
    tmp_path, reference, oracle, path, draft_length, tokens, decode_rounds
):
    """Over three stage processes a forced request's stream is its continuation (on the prefill path the last token,
    the rest prefilled as prompt), each decode round keeps its K drafts and commits K + 1 tokens and the last round
    drafts none and commits the one that remains, and the rows record holds one row per position from m - 1 to
    m + L - 2 with its teacher token, the prompt's and the continuation's digests and the path, its logits within the
    error margins of the reference's, its argmax the top-1 token of its own logits, and the teacher token's
    log-probability under their fp64 log-softmax. A forced pass whose rows are one position off, conditioned on drafts
    other than the continuation, or stored in a narrower dtype fails, and so does a round that rejects a forced draft
    or a block that drafts past the token limit."""
    request = Request(
        prompt=PROMPT, max_new_tokens=len(CONTINUATION), forced=TeacherForcing(continuation=CONTINUATION, path=path)
    )

    async def scenario() -> tuple[Outcome, list[RoundRecord]]:
        async with three_stage_ring("tcp", profile(draft_length=draft_length), tmp_path) as ring:
            served = await outcome(ring.endpoint.submit(request))
        return served, ring.round_records()

    served, records = run(scenario())
    decoded = [record.rows[0] for record in records if record.operation is Operation.DECODE]
    rounds = [(row.draft_count, row.accepted_count, row.committed_count) for row in decoded]
    rows = read_rows(tmp_path / "tail" / TEACHER_ROWS_FILE)
    table, m = rows.table, len(PROMPT)
    logits = torch.from_numpy(table["logits"].copy())
    expected, truth = reference.rows(FORCED)[m - 1 :], oracle.rows(FORCED)[m - 1 :]
    assert (served.tokens, served.reason, rounds) == (tokens, FinishReason.MAX_TOKENS, decode_rounds)
    assert table["position"].tolist() == list(range(m - 1, m + len(CONTINUATION) - 1))
    assert table["teacher"].tolist() == list(CONTINUATION)
    names = {(bytes(row["prompt"]).hex(), bytes(row["continuation"]).hex()) for row in table}
    assert names == {(prompt_digest(PROMPT), prompt_digest(CONTINUATION))}
    assert set(table["path"].tolist()) == {PATH_CODES[path]}
    assert set(table["length"].tolist()) == {len(CONTINUATION)}
    assert rows.header.logits_dtype == "float32"
    assert outside_margins(logits, expected, truth) is None
    assert table["argmax"].tolist() == logits.argmax(dim=-1).tolist()
    teacher_logprobs = torch.log_softmax(logits.double(), dim=-1)[range(len(CONTINUATION)), list(CONTINUATION)]
    assert table["logprob"].tolist() == pytest.approx(teacher_logprobs.tolist(), abs=1e-12)


@pytest.mark.assertion("TEACHER-1")
def test_a_forced_continuation_is_refused_off_a_test_ring(tmp_path):
    """A served ring's endpoint refuses a forced request with forced_continuation_not_allowed, issues nothing and
    writes no rows record, so a ring outside the test lane never commits tokens its rows did not choose."""
    request = Request(prompt=PROMPT, max_new_tokens=4, forced=TeacherForcing(continuation=CONTINUATION[:4]))

    async def scenario() -> int:
        async with one_process_ring(profile(), tmp_path, test_ring=False) as ring:
            with pytest.raises(RequestRefused, match="forced_continuation_not_allowed"):
                ring.endpoint.submit(request)
            return len(ring.coordinator.in_flight)

    assert run(scenario()) == 0
    assert not (tmp_path / TEACHER_ROWS_FILE).exists()
