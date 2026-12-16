"""The pieces a V4 prompt chunk runs as (PIECES-1), each table row derived by hand from the rule: a prompt chunk of P
where one starts at a multiple of P and fits, else a frame of K + 1 before the call's end and the next multiple of P,
else one position; and each piece's width among the row counts a stage builds its kernels at as it binds them
(V4WARM-1)."""

import pytest

from pluralis.engine.plugins.deepseek_v4.config import (
    CONFIGS,
    FLASH_0731_ID,
    PRO_0813_ID,
    frame_widths,
    prompt_chunk_widths,
)
from pluralis.engine.plugins.deepseek_v4.model import prompt_pieces


@pytest.mark.unit
@pytest.mark.assertion("PIECES-1")
@pytest.mark.parametrize(
    ("start", "count", "frame", "prompt", "pieces"),
    [
        (0, 32, 6, 32, ((0, 32),)),
        (0, 33, 6, 32, ((0, 32), (32, 1))),
        (0, 31, 6, 32, ((0, 6), (6, 6), (12, 6), (18, 6), (24, 6), (30, 1))),
        (0, 20, 4, 16, ((0, 16), (16, 4))),
        (20, 20, 4, 16, ((0, 4), (4, 4), (8, 4), (12, 4), (16, 4))),
        (13, 13, 4, 16, ((0, 1), (1, 1), (2, 1), (3, 4), (7, 4), (11, 1), (12, 1))),
        (0, 10, 6, 4, ((0, 4), (4, 4), (8, 1), (9, 1))),
        (0, 13, 6, 6, ((0, 6), (6, 6), (12, 1))),
        (0, 18, 1, 16, ((0, 16), (16, 1), (17, 1))),
        (0, 13, 4, 1, ((0, 4), (4, 4), (8, 4), (12, 1))),
    ],
    ids=[
        "an-aligned-call-of-p",
        "p-plus-one",
        "p-minus-one",
        "a-call-of-20-from-0",
        "a-call-of-20-from-20",
        "a-call-of-13-from-13",
        "p-smaller-than-the-frame",
        "p-equal-to-the-frame",
        "k-0",
        "no-prompt-chunks",
    ],
)
def test_a_prompt_runs_as_the_pieces_the_rule_gives(start, count, frame, prompt, pieces):
    """Each piece's offset and width. A prompt chunk taken off a multiple of P, which would meet keys no slot's
    enumeration holds, a chunk one position too wide or narrow, a frame that crosses the next multiple of P, or a
    position dropped at the call's end gives other pieces."""
    assert prompt_pieces(start, count, frame, prompt) == pieces


@pytest.mark.unit
@pytest.mark.assertion("V4WARM-1")
@pytest.mark.parametrize("model_id", [FLASH_0731_ID, PRO_0813_ID], ids=["v4-flash-0731", "v4-pro-0813"])
def test_each_piece_a_prompt_runs_as_is_a_width_the_stage_builds_its_kernels_at(model_id):
    """Each piece of a prompt, at every K from 0 to DSpark's block and every prompt chunk width the partition check
    accepts, over calls that start on and off a chunk's boundary, is a row count `config.frame_widths` names, the
    counts a stage builds DeepGEMM's kernels at as it binds them. A width the list leaves out, a prompt chunk of 64 or
    a frame of K + 1 at the block's K, would compile with nvcc on a request's path, and fails here."""
    config = CONFIGS[model_id]
    built = set(frame_widths(config))
    for prompt in prompt_chunk_widths(config):
        for frame in range(1, config.dspark_block_size + 2):
            for start in (0, 1, prompt - 1):
                for count in (1, frame, prompt, prompt + frame + 1, 3 * prompt + 1):
                    widths = {width for _, width in prompt_pieces(start, count, frame, prompt)}
                    assert widths <= built, (prompt, frame, start, count, sorted(widths - built))
