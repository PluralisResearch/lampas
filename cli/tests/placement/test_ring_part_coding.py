"""A session part that asks for the activation codec: its bench command on the tail names each operation whose frames
are coded, so the ring's manifest turns the codec on for that part alone.
"""

import pytest

from pluralis.cli import ring_part
from pluralis.cli.ring_args import parse_session_arguments
from pluralis.cli.ring_part import Session


@pytest.mark.unit
@pytest.mark.assertion("SESSION-12")
@pytest.mark.parametrize(
    ("words", "coded"),
    [
        ([], []),
        (["--code-frames", "prefill"], ["prefill"]),
        (["--code-frames", "decode", "--code-frames", "prefill", "--code-frames", "decode"], ["decode", "prefill"]),
    ],
    ids=["a-plain-part-codes-none", "prompts-alone", "both-each-named-once"],
)
def test_a_parts_bench_run_codes_the_frames_of_each_operation_it_asks_for(tmp_path, words, coded):
    """A part's bench command on the tail carries `--code-frames` once for each operation the part names, in the order
    named, and none for a part that names none, so a part's frames travel coded only when its operator asked. A part
    that dropped the option would measure raw frames under a coded part's name, and one that added it unasked would
    serve lossy activations in a part recorded as exact."""
    base = ["part", "--place-dir", str(tmp_path), "--run-dir", str(tmp_path), "--name", "x1", "--workload", "w.jsonl"]
    args = parse_session_arguments([*base, *words])

    script = ring_part.part_of(args, Session(draft_length=5, commit="c0ffee"), tmp_path).script

    command = next(line for line in script.splitlines() if "--draft-length" in line).split()
    assert [command[at + 1] for at, word in enumerate(command) if word == "--code-frames"] == coded


@pytest.mark.unit
@pytest.mark.assertion("SESSION-13")
@pytest.mark.parametrize(
    ("words", "chunk", "coder"),
    [([], None, None), (["--prefill-chunk", "128", "--activation-coder", "nvcomp"], "128", "nvcomp")],
    ids=["plan-and-model", "given"],
)
def test_a_parts_bench_run_takes_the_prefill_chunk_and_coder_it_asks_for(tmp_path, words, chunk, coder):
    """A part given --prefill-chunk N and --activation-coder C carries both on its bench command, so its manifest's
    chunk is N and its stages code with C; a part given neither carries neither and runs at the plan's chunk with the
    model's coder. A part that dropped either would time another chunk or coder under its name."""
    base = ["part", "--place-dir", str(tmp_path), "--run-dir", str(tmp_path), "--name", "x1", "--workload", "w.jsonl"]
    args = parse_session_arguments([*base, *words])

    script = ring_part.part_of(args, Session(draft_length=5, commit="c0ffee"), tmp_path).script

    command = next(line for line in script.splitlines() if "--draft-length" in line).split()
    given = [command[at + 1] for at, word in enumerate(command) if word == "--prefill-chunk"]
    assert given == ([] if chunk is None else [chunk])
    coders = [command[at + 1] for at, word in enumerate(command) if word == "--activation-coder"]
    assert coders == ([] if coder is None else [coder])
