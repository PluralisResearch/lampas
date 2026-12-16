"""`python -m pluralis.testing.workload_select` (WORKSELECT-1): lines selected from workload files by class and count,
byte for byte, or refused with every problem named."""

import json

import pytest

from pluralis.testing.workload_select import main


def line(identity: str, label: str, occurrence: int = 0) -> str:
    """One workload line of the previous harness's format, its keys in an order the encoder would not choose."""
    fields = {"seed": 1, "id": identity, "gates_label": label, "occurrence": occurrence, "prompt_ids": [5]}
    return json.dumps(fields | {"max_new": 8, "temp": 1.0, "top_p": 1.0}) + "\n"


@pytest.mark.unit
@pytest.mark.assertion("WORKSELECT-1")
@pytest.mark.parametrize(
    ("words", "kept"),
    [
        ([], ["p1", "r1", "p2", "r2", "c1", "p3", "q1"]),
        (["--class", "prose", "--class", "reasoning", "--per-class", "2"], ["p1", "r1", "p2", "r2"]),
    ],
    ids=["every-first-occurrence-of-both-files-in-order", "the-first-two-of-each-named-class"],
)
def test_a_selection_keeps_the_first_occurrences_asked_for_in_order_byte_for_byte(tmp_path, words, kept):
    """Two files, the first with a repeat of p1 and a canonical-code line: the selection keeps first occurrences only,
    in file order across both files, the named classes at most N each, every kept line as its file wrote it. A
    selection that re-encoded the lines would change the bytes the builder's digests pin, and one that took repeats
    or another order would serve other prompts than the plan sampled."""
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    rows = {"p1": "prose", "r1": "reasoning", "p2": "prose", "r2": "reasoning", "c1": "canonical code"}
    first.write_text("".join(line(i, c) for i, c in rows.items()) + line("p1", "prose", 1), encoding="utf-8")
    second.write_text(line("p3", "prose") + line("q1", "reasoning"), encoding="utf-8")
    classes = rows | {"p3": "prose", "q1": "reasoning"}
    out = tmp_path / "out.jsonl"

    status = main(["--workload", str(first), "--workload", str(second), *words, "--out", str(out)])

    assert status == 0
    assert out.read_text(encoding="utf-8") == "".join(line(i, classes[i]) for i in kept)


@pytest.mark.unit
@pytest.mark.assertion("WORKSELECT-1")
def test_a_selection_short_of_a_class_or_naming_a_request_twice_is_refused_naming_each_problem(tmp_path, capsys):
    """One request in both files, a class holding one prompt where two are asked, and a class with none: exit 2, all
    three named, no file written. A selection that went on would weigh a class less than the plan says, or serve one
    prompt twice."""
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text(line("p1", "prose") + line("p2", "prose") + line("r1", "reasoning"), encoding="utf-8")
    second.write_text(line("p1", "prose"), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    words = ["--class", "prose", "--class", "reasoning", "--class", "agentic turn", "--per-class", "2"]

    with pytest.raises(SystemExit, match="2"):
        main(["--workload", str(first), "--workload", str(second), *words, "--out", str(out)])

    said = capsys.readouterr().err
    assert "p1 is in more than one workload" in said
    assert "the class reasoning holds 1, fewer than 2" in said
    assert "no first occurrence is of the class agentic turn" in said
    assert not out.exists()
