"""TEACHER-3's tiny arm on the GPU: the whole-model teacher-forcing reference's batch loop over DeepSeek's CUDA kernels
puts each prompt's rows on record against the rows DeepSeek's reference gives it alone on the same GPU, one token at a
time.

The loop is the ring lane's arm's (`tests/ring/test_teacher_reference.py`), here on DeepSeek's tilelang kernels and
fast_hadamard_transform. The prompts' shortest is one token, so every row is one decode step on both sides and the two
differ by the batch's width alone. A row's result may depend on how many rows a call holds, and on the bf16 tiny that
rounding breaks a near tie between two routed experts now and then: on an RTX PRO 6000, prompt (81,)'s row at position
9 takes expert 4 for expert 0 at the last layer, alone 1.9e-3 apart, and sits at a relative error of 0.107 and a cosine
of 0.994. So each row's gap and each router flip go on record, as a stage's gap at real weights does, and the test
holds the bug's signatures: a row past the margin with no flip behind it, a first flip whose router inputs part by more
than rounding moves them, a value that isn't finite, a row nearer another position's or prompt's row than its own, and
a greedy continuation that isn't its rows' argmax. KERNEL-1 and MARGIN-1 hold our kernels; this arm runs none. The
real-checkpoint arm (`test_flash_teacher.py`) holds a box's sharded reference to the noise floor.
"""

import json
from typing import Final

import pytest
import torch

from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.testing.reference import flips, jump_without_flip, row_records, rows_out_of_place
from pluralis.testing.reference.deepseek_v4 import ReferenceV4, RouteRecord
from pluralis.testing.reference.deepseek_v4_whole import decode

CUDA: Final = torch.device("cuda", 0)
# why: the ring arm's prompts, two of one token and one of four, and its continuation length
PROMPTS: Final = ((5,), (250, 3, 64, 128), (81,))
LENGTH: Final = 12
# why: a row one position off sits at a relative error of 0.094 and a cosine of 0.79 at best, while rounding alone
# moves a row by at most 1.14e-2 and 0.999956, and a router's input by 1.32e-2, on an RTX PRO 6000
REL_ERR_MAX: Final = 0.05
COSINE_MIN: Final = 0.999


@pytest.mark.assertion("TEACHER-3")
def test_a_batch_on_the_gpu_puts_each_prompts_rows_on_record_against_it_alone_and_holds_the_bugs_signatures(
    record_testsuite_property,
):
    """Three prompts of one and four tokens decoded greedily in one batch on the GPU, against each prompt and its
    continuation fed alone: each row's relative error, cosine and top-1 agreement, and each prompt's router flips, go
    into the suite property `teacher-3-tiny-gpu`; every row is finite and nearer its own alone row than any other of
    the 36; a row past 0.05 or 0.999 has a flip at or before its position, and the first flip's router inputs sit
    within the same margin; each continuation is its rows' argmax. A loop whose rows sit one position off, take another
    prompt's slot or feed a row another token on the CUDA kernels breaks one of them."""
    reference = ReferenceV4(TINY, SeededWeights(TINY), device=CUDA)
    model = reference.build(batch=len(PROMPTS))

    with RouteRecord(model, batch=len(PROMPTS)) as record:
        decoded = decode(model, PROMPTS, LENGTH, None, device=CUDA, keep=True)

    batched = [row.logits for row in decoded if row.logits is not None]
    sequences = [prompt + row.continuation for prompt, row in zip(PROMPTS, decoded, strict=True)]
    alone = [
        reference.rows(sequence)[len(prompt) - 1 : len(prompt) + LENGTH - 1].cpu()
        for prompt, sequence in zip(PROMPTS, sequences, strict=True)
    ]
    routes = [(found, reference.routes(s)) for found, s in zip(record.routes(), sequences, strict=True)]
    ends = [len(prompt) + LENGTH - 1 for prompt in PROMPTS]
    measured = [
        {"rows": row_records(found, want), "flips": flips(*pair, end)}
        for found, want, pair, end in zip(batched, alone, routes, ends, strict=True)
    ]
    record_testsuite_property("teacher-3-tiny-gpu", json.dumps(measured))
    jumps = [
        jump_without_flip(found, want, *pair, first=len(p) - 1, rel_err_max=REL_ERR_MAX, cosine_min=COSINE_MIN)
        for found, want, pair, p in zip(batched, alone, routes, PROMPTS, strict=True)
    ]
    assert all(bool(torch.isfinite(rows).all()) for rows in batched)
    assert rows_out_of_place(torch.cat(batched), torch.cat(alone)) is None
    assert jumps == [None] * len(PROMPTS)
    assert [row.argmax for row in decoded] == [row.continuation for row in decoded]
