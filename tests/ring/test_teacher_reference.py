"""The whole-model teacher-forcing reference on the tiny V4 on the CPU (TEACHER-3's ring-lane arm).

`pluralis.testing.reference.deepseek_v4_whole` decodes prompts in one batch as DeepSeek's generate.py does and writes
their rows through the tail's writer. Two checks hold its rows. The lockstep oracle is DeepSeek's model.py, built by
`ReferenceV4.build` at the batch's width, fed the same prompts in the same slots one position a step from position 0,
each prompt followed by its continuation and a slot past its end by the model's own draw, as generate.py's loop feeds
it; the prompts' shortest is one token, so the loop under test also runs one position a step, the same calls on the
same model, and a row one position off or started at the wrong position differs from the oracle's bits. The permuted
run decodes the same prompts with two slots swapped, so a slot that reads another slot's token, cache or row moves its
prompt's rows, which the lockstep oracle, sharing the batched model, would not catch. A row may round by where a batch
holds it, so the permuted rows are never compared with the first run's by bits: each prompt's are within MARGIN-1 of
DeepSeek's model in float64 fed that prompt and its continuation alone, which no other slot can reach, each row's
largest error at most 4 times the first run's own, and within KERNEL-1's gate of the first run's (`outside_margins`).

No bf16 run of a prompt alone is a reference here. On x86 CI hosts a batch's width changes which GEMM kernel runs, and
the tiny V4's router has near-tied experts (gaps between the k-th and the (k+1)-th expert score of 1e-5 to 4e-4 on
these prompts), so a row computed alone parts from its batched row on some hosts and not on others; #239's ring run
failed on one. The first run is DeepSeek's bf16 code at the batch's width, as the permuted run is. That rounding of a
batch against a prompt alone is measured where it matters, by the noise floor on real weights and the gpu lane's arms.
Nothing of ours is faked."""

from collections.abc import Sequence
from typing import Final

import pytest
import torch

from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.executor import ForcedContinuation, TeacherPath, token_digest
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.stage.teacher_rows import TeacherRows
from pluralis.engine.stage.verifier import teacher_scores
from pluralis.testing.reference import first_difference, outside_margins
from pluralis.testing.reference.deepseek_v4 import CPU, ReferenceV4, load_reference
from pluralis.testing.reference.deepseek_v4_whole import (
    Asked,
    Decoded,
    Whole,
    batches,
    decode,
    parse_arguments,
    refusal,
    write_rows,
)
from pluralis.testing.teacher import compare, read_rows

# why: two prompts of one token and one of four, so the batch's first forward is one position for all three, the
# oracle's own first step, and the longer prompt's last three run as decode steps before its continuation starts
PROMPTS: Final = ((5,), (250, 3, 64, 128), (81,))
LENGTH: Final = 12
TINY_ID: Final = "deepseek-v4-tiny"


def lockstep(reference: ReferenceV4, sequences: Sequence[Sequence[int]]) -> list[torch.Tensor]:
    """Each sequence's rows [n, vocab] from one fresh batch of len(sequences) slots, fed one position a step from
    position 0, a slot past its sequence fed the model's own draw, under the dtype and device generate.py sets."""
    total = max(map(len, sequences))
    model = reference.build(batch=len(sequences))
    with torch.device(CPU), load_reference(CPU.type).set_dtype(torch.bfloat16), torch.inference_mode():
        tokens = torch.zeros((len(sequences), total), dtype=torch.long)
        for slot, sequence in enumerate(sequences):
            tokens[slot, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        rows = []
        for position in range(total - 1):
            drawn, logits, _ = model.forward(tokens[:, position : position + 1], position)
            ended = torch.tensor([len(sequence) <= position + 1 for sequence in sequences])
            tokens[:, position + 1] = torch.where(ended, drawn, tokens[:, position + 1])
            rows.append(logits.cpu())
    stacked = torch.stack(rows, dim=1)
    return [stacked[slot, : len(sequence) - 1] for slot, sequence in enumerate(sequences)]


@pytest.fixture(scope="module")
def reference() -> ReferenceV4:
    """DeepSeek's reference on the tiny V4's seeded weights."""
    return ReferenceV4(TINY, SeededWeights(TINY))


@pytest.fixture(scope="module")
def oracle() -> ReferenceV4:
    """The same reference in float64, the oracle of its declared algorithm, fed one sequence at a time."""
    return ReferenceV4(TINY, SeededWeights(TINY), dtype=torch.float64)


@pytest.mark.assertion("TEACHER-3")
def test_a_batch_gives_each_prompt_the_rows_of_the_lockstep_oracle(reference, tmp_path):
    """Three prompts of one and four tokens decoded greedily in one batch: each continuation is its rows' argmax at
    every position, each row from m - 1 to m + L - 2 is the lockstep oracle's row of the prompt and its continuation
    in the same slot bit for bit, and the two rows files pair one for one, every judged row with the reference row of
    its prompt, continuation and position. A loop whose rows sit one position off, take another prompt's slot of the
    batch, or start a longer prompt's continuation at the shortest prompt's length gives other rows or files that
    don't pair."""
    whole = decode(reference.build(batch=len(PROMPTS)), PROMPTS, LENGTH, None, device=CPU, keep=True)
    oracle = lockstep(
        reference, [prompt + decoded.continuation for prompt, decoded in zip(PROMPTS, whole, strict=True)]
    )
    whole_rows = TeacherRows(tmp_path / "whole.bin", TINY_ID, SystemClock())
    oracle_rows = TeacherRows(tmp_path / "oracle.bin", TINY_ID, SystemClock())

    for prompt, decoded, rows in zip(PROMPTS, whole, oracle, strict=True):
        expected = rows[len(prompt) - 1 : len(prompt) + LENGTH - 1]
        assert decoded.logits is not None
        assert first_difference(decoded.logits, expected) is None
        assert decoded.argmax == decoded.continuation
        write_rows(whole_rows, prompt, decoded)
        forced = ForcedContinuation.of(prompt, decoded.continuation, TeacherPath.VERIFY)
        argmax, logprobs = teacher_scores(expected, decoded.continuation)
        oracle_rows.write(forced, len(prompt) - 1, expected, decoded.continuation, argmax, logprobs)

    written = read_rows(tmp_path / "whole.bin").table
    assert [bytes(digest) for digest in written["prompt"][::LENGTH]] == [token_digest(prompt) for prompt in PROMPTS]
    assert written["position"][:LENGTH].tolist() == list(range(len(PROMPTS[0]) - 1, len(PROMPTS[0]) + LENGTH - 1))
    statistics = compare(read_rows(tmp_path / "whole.bin"), read_rows(tmp_path / "oracle.bin"))
    assert (statistics.positions, statistics.prompts) == (3 * LENGTH, 3)


@pytest.mark.assertion("TEACHER-3")
def test_a_forced_pass_commits_its_continuations_and_gives_the_lockstep_oracles_rows(reference):
    """The batch forced to continuations the model would not draw, tokens drawn at random, commits them and gives each
    row the lockstep oracle's row of the prompt and its forced continuation in the same slot bit for bit, so a held-out
    run fed the reference's tokens computes its rows on those tokens. A forced pass that let the model's own draw
    through, or placed the continuation one position off, commits other tokens or gives other rows."""
    drawn = torch.randint(0, TINY.vocab_size, (len(PROMPTS), LENGTH), generator=torch.Generator().manual_seed(3))
    given = [tuple(row) for row in drawn.tolist()]

    forced = decode(reference.build(batch=len(PROMPTS)), PROMPTS, LENGTH, given, device=CPU, keep=True)

    oracle = lockstep(reference, [prompt + continuation for prompt, continuation in zip(PROMPTS, given, strict=True)])
    for prompt, continuation, decoded, rows in zip(PROMPTS, given, forced, oracle, strict=True):
        assert decoded.continuation == continuation
        assert decoded.logits is not None
        assert first_difference(decoded.logits, rows[len(prompt) - 1 : len(prompt) + LENGTH - 1]) is None


def kept(decoded: Decoded) -> torch.Tensor:
    """A decoded prompt's rows, which `keep` has decode hold."""
    assert decoded.logits is not None
    return decoded.logits


def alone(oracle: ReferenceV4, prompt: tuple[int, ...], continuation: tuple[int, ...]) -> torch.Tensor:
    """The rows of positions m - 1 to m + L - 2 of `prompt` and its `continuation` fed alone, one token a step."""
    return oracle.rows(prompt + continuation)[len(prompt) - 1 : len(prompt) + LENGTH - 1]


# why: slots 0 and 1 swapped, a transposition, since a cyclic shift commutes with a leak from each slot to the next
SWAP: Final = (1, 0, 2)
# why: random tokens the model would not draw, from a fixed seed, so a forced run's rows sit off the greedy path
DRAWN: Final = torch.randint(0, TINY.vocab_size, (len(PROMPTS), LENGTH), generator=torch.Generator().manual_seed(3))


@pytest.mark.assertion("TEACHER-3")
@pytest.mark.parametrize("given", [None, [tuple(row) for row in DRAWN.tolist()]], ids=["greedy", "forced"])
def test_a_prompts_rows_do_not_move_with_its_slot(reference, oracle, given):
    """The three prompts decoded again with slots 0 and 1 swapped, greedily and forced to random tokens: each prompt's
    continuation is its rows' argmax or its given tokens, and its rows are within MARGIN-1 of the float64 reference fed
    the prompt and the first run's continuation alone and within KERNEL-1's gate of the first run's rows, so no slot
    reads another slot's token, cache or row. A loop or a model that feeds slot i slot i - 1's token, or gives every
    slot slot 0's attention cache, which the lockstep oracle shares, moves the rows past the gate."""
    swapped_given = None if given is None else [given[slot] for slot in SWAP]

    first = decode(reference.build(batch=len(PROMPTS)), PROMPTS, LENGTH, given, device=CPU, keep=True)
    second = decode(
        reference.build(batch=len(PROMPTS)),
        [PROMPTS[slot] for slot in SWAP],
        LENGTH,
        swapped_given,
        device=CPU,
        keep=True,
    )

    committed = [moved.argmax for moved in second] if swapped_given is None else swapped_given
    outside = {
        slot: outside_margins(
            kept(moved),
            kept(first[slot]),
            alone(oracle, PROMPTS[slot], first[slot].continuation),
        )
        for slot, moved in zip(SWAP, second, strict=True)
    }
    assert [moved.continuation for moved in second] == committed
    assert outside == dict.fromkeys(SWAP)


@pytest.mark.assertion("TEACHER-3")
@pytest.mark.parametrize(
    ("lengths", "max_batch", "prefill_tokens", "spread", "expected"),
    [
        pytest.param((9, 6, 6, 40), 16, 1_000, 128, [[1, 2, 0, 3]], id="one-batch"),
        pytest.param((9, 6, 6, 40), 2, 1_000, 128, [[1, 2], [0, 3]], id="at-most-two"),
        pytest.param((9, 6, 6, 40), 16, 12, 128, [[1, 2], [0], [3]], id="prefill-bound"),
        pytest.param((9, 6, 6, 40), 16, 1_000, 3, [[1, 2, 0], [3]], id="spread-bound"),
        pytest.param((5_000,), 16, 1_000, 128, [[0]], id="a-prompt-past-the-bound-alone"),
    ],
)
def test_batches_take_every_prompt_once_in_order_of_length_within_their_bounds(
    lengths, max_batch, prefill_tokens, spread, expected
):
    """Every prompt is in exactly one batch, in order of length, each batch holding at most `max_batch`, its shortest
    length times its count at most `prefill_tokens` and its lengths within `spread`; a prompt past the prefill bound
    goes alone. A rule that dropped or repeated a prompt would lose or double its rows."""
    assert batches(lengths, max_batch=max_batch, prefill_tokens=prefill_tokens, spread=spread) == expected


@pytest.mark.assertion("TEACHER-3")
def test_a_batch_after_another_gives_the_rows_a_fresh_model_gives(reference):
    """A one-token prompt decoded first, then a two-token prompt, both forced, on one reference: the second batch's
    rows equal bit for bit those of a fresh model fed the same batch, since each batch starts from the buffers as
    loaded. A prefill shorter than the compressor's ratio leaves the open window as it was, so a batch run on the
    first's state reads that prompt's tokens and gives other rows."""
    whole = Whole(reference.build(batch=1), CPU)
    whole.decode([(2,)], LENGTH, [(3,) * LENGTH], keep=True)

    second = whole.decode([(4, 5)], LENGTH, [(6,) * LENGTH], keep=True)

    fresh = decode(reference.build(batch=1), [(4, 5)], LENGTH, [(6,) * LENGTH], device=CPU, keep=True)
    assert second[0].logits is not None
    assert fresh[0].logits is not None
    assert first_difference(second[0].logits, fresh[0].logits) is None


def asked(prompt: tuple[int, ...], forced: tuple[int, ...] | None = None) -> Asked:
    """One prompt of a run, forced to `forced` when given."""
    return Asked(id="p", occurrence=0, gates_label="prose", prompt_ids=prompt, forced=forced)


@pytest.mark.assertion("TEACHER-3")
@pytest.mark.parametrize(
    ("line", "length", "reason"),
    [
        pytest.param(asked((1,) * (TINY.max_positions - LENGTH)), LENGTH, None, id="fills-the-positions"),
        pytest.param(asked((1,) * (TINY.max_positions - LENGTH + 1)), LENGTH, "positions", id="past-the-positions"),
        pytest.param(asked((1, -1, 2)), LENGTH, "vocabulary", id="a-negative-prompt-token"),
        pytest.param(asked((1, 2), (3, TINY.vocab_size)), 2, "vocabulary", id="a-forced-token-past-the-vocabulary"),
    ],
)
def test_a_run_refuses_a_prompt_past_the_positions_or_a_token_outside_the_vocabulary(line, length, reason):
    """A prompt whose continuation would pass the model's positions, and a prompt or forced token outside the
    vocabulary, are refused by name before any model loads; the loop reads -1 as a position to draw, so a negative
    forced token would be replaced by the model's own."""
    found = refusal([line], length, TINY)

    assert found is None if reason is None else reason in found


@pytest.mark.assertion("TEACHER-3")
@pytest.mark.parametrize(
    ("value", "accepted"),
    [("0", True), ("1.0", True), ("nan", False), ("inf", False), ("-0.5", False)],
    ids=["greedy", "sampled", "nan", "infinite", "negative"],
)
def test_a_generate_run_takes_only_a_finite_temperature_of_at_least_zero(value, accepted):
    """`generate` takes temperature 0 and 1.0 and refuses NaN, an infinity and a negative value at parse, since the
    sampler would draw token 0 or nonsense from them while the rows stay finite."""
    command = ["generate", "converted", "--out", "out", "--workload", "w.jsonl", "--temperature", value]
    if accepted:
        assert parse_arguments(command).temperature == float(value)
    else:
        with pytest.raises(SystemExit, match="2"):
            parse_arguments(command)
