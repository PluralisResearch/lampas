"""The E2E-1 workload builder draws each class from its own population, fits every prompt to the context under each
model, keeps the calibration set apart from the gate, gives agentic turns their top-p, builds the same files twice,
takes the long set after the 20-prompt check's prompts, cuts every TTFT prompt to exactly its length under each model
and holds what it writes to its pins (WORKLOAD-1).

The sources are small files in each source's own format, written here, with prompts the toy models' byte tokenizers
render one token a byte, so a prompt's fit is worked out from its length by hand. Nothing of ours is faked.
"""

import hashlib
import itertools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from pluralis.cli.gate_classes import Draw
from pluralis.cli.workload import read_workload
from pluralis.contracts.limits import MAX_DRAFT_LENGTH
from pluralis.testing import e2e_workload
from pluralis.testing.bench_sets import MAX_SHIFTS, LongSet, ShortLongSetError, TtftSet, TtftSetError, long_selection
from pluralis.testing.e2e_workload import (
    BuiltDigestError,
    Recipe,
    ShortPopulationError,
    Source,
    SourceDigestError,
    build,
)

MODELS = {"deepseek-v4-tiny": None, "qwen3.8-tiny": None}
# why: the toys' byte tokenizers render an episode's first tool result in about 1,100 tokens, their tool preamble, so
# the build is given 1,400 positions for each; with NEW_TOKENS after it a prompt holds at most 1,368 tokens, a byte
# each, and no model's rendering of LONG fits
POSITIONS = 1400
NEW_TOKENS = 32
LONG = "x" * (POSITIONS - NEW_TOKENS)
# why: 2,100 bytes, so no model fits the episode it ends, and one or two ids a character under the byte tokenizers, so
# a TTFT cut can land past its length and must start a character later
MIXED = "x\u00e9" * 700
GATE = (
    Draw(source="arena-hard-v2", label="prose", count=2, calibration=2),
    Draw(source="math500", label="reasoning", count=1, calibration=1),
    Draw(source="swe-rebench", label="agentic turn", count=1, calibration=1),
)
DIAGNOSTICS = (Draw(source="mbpp", label="novel code", count=1),)
LONG_SET = LongSet(counts={"prose": 1}, skip=1, new_tokens=64)
TTFT_SET = TtftSet(lengths={"s": 40, "l": 90}, measured={"s": 2, "l": 1}, warmups=1, new_tokens=4, seed=7)


def recipe(pins: dict[str, Source], **changed: Any) -> Recipe:
    """The test's draws and sets over `pins`, each E2E-1 prompt leaving room for NEW_TOKENS, both models written
    unpinned, with `changed` fields."""
    fields = {"long": LONG_SET, "ttft": TTFT_SET, "built": {}, "unpinned": frozenset(MODELS)} | changed
    return Recipe(pins=pins, gate=GATE, diagnostics=DIAGNOSTICS, new_tokens=NEW_TOKENS, **fields)


def tool_turns(*observations: str) -> list[dict[str, Any]]:
    """An episode's messages: the system prompt, the issue, then a tool call and its result for each observation."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": "agent"}, {"role": "user", "content": "fix it"}]
    for index, observation in enumerate(observations):
        call = {"id": f"c{index}", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
        messages += [{"role": "assistant", "content": "", "tool_calls": [call]}]
        messages += [{"role": "tool", "content": observation, "tool_call_id": f"c{index}"}]
    return messages


def write_sources(folder: Path) -> dict[str, Source]:
    """Each population's file and its pin: arena's four creative prompts that fit, one too long and a hard prompt;
    MATH-500's two that fit and one too long; four episodes, the first fitting, the second never, the third of the
    first's issue, the fourth fitting after its first tool result alone; mbpp's one prompt."""
    turns = {
        "math500": ["what is 2 + 2", "what is 3 + 3", LONG],
        "mbpp": ["sort a list"],
    }
    files: dict[str, list[dict[str, Any]]] = {
        f"deepspec/{name}.jsonl": [{"turns": [text]} for text in texts] for name, texts in turns.items()
    }
    creative = [("tell a story", "creative_writing"), ("write a poem", "creative_writing"), (LONG, "creative_writing")]
    files["arena-hard-auto/question.jsonl"] = [
        {"prompt": prompt, "category": category}
        for prompt, category in [
            *creative,
            ("a hard one", "hard_prompt"),
            ("write a song", "creative_writing"),
            ("write a limerick", "creative_writing"),
        ]
    ]
    files["swe-rebench/episodes.jsonl"] = [
        {"instance_id": "a-1", "messages": tool_turns("a.py")},
        {"instance_id": "b-1", "messages": tool_turns(MIXED)},
        {"instance_id": "a-1", "messages": tool_turns("b.py")},
        {"instance_id": "c-1", "messages": tool_turns("c.py", LONG)},
    ]
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    pins = {}
    for path, rows in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (folder / "swe-rebench/tools.json").write_text(json.dumps(tools), encoding="utf-8")
    names = {"arena-hard-auto/question.jsonl": "arena-hard-v2", "swe-rebench/episodes.jsonl": "swe-rebench"}
    for path in [*files, "swe-rebench/tools.json"]:
        name = names.get(path) or ("swe-rebench-tools" if path.endswith("tools.json") else Path(path).stem)
        digest = hashlib.sha256((folder / path).read_bytes()).hexdigest()
        pins[name] = Source(path=path, sha256=digest, origin="written by the test", licence=f"{name} licence")
    return pins


def lines(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in folder.read_text(encoding="utf-8").splitlines()]


@pytest.mark.unit
@pytest.mark.assertion("WORKLOAD-1")
def test_the_builder_draws_fitting_prompts_into_disjoint_sets_and_builds_the_same_files_twice(tmp_path):
    """Built twice for the tiny V4 and the tiny Qwen, the second build held to the first's digests as its pins, every
    file's SHA-256 is the same both times; each model's gate holds prose 2, reasoning 1 and agentic 1 and its
    calibration set prose 2 and one of the others, the two sets sharing no prompt and together holding arena's four
    short creative prompts and never its hard prompt; no prompt too long for the
    context with its new tokens after it is drawn; the agentic turns are one of issue a-1's two episodes and the fourth
    episode cut after its first tool result, since its second leaves no room, the second never fitting, each ending in
    a tool result with top-p 0.95 and the episode's tools; every line reads as a workload
    line; and the manifest names each file's digest and its sources' licences. A builder that infers a class, lets a
    prompt into both sets, keeps a prompt the context can't hold, cuts an episode past its fit, gives an agentic turn
    the prose top-p or builds other bytes from the same sources fails."""
    sources = tmp_path / "sources"
    pins = write_sources(sources)
    first = build(sources, MODELS, tmp_path / "a", recipe(pins), dict.fromkeys(MODELS, POSITIONS))
    held: dict[str, dict[str, str]] = {}
    for path, digest in first.items():
        folder_name, name = path.split("/")
        held.setdefault(folder_name, {})[name] = digest
    second = recipe(pins, built=held, unpinned=frozenset())
    built = [first, build(sources, MODELS, tmp_path / "b", second, dict.fromkeys(MODELS, POSITIONS))]
    folder = tmp_path / "a" / "deepseek-v4-tiny"
    gate, calibration = lines(folder / e2e_workload.GATE_FILE), lines(folder / e2e_workload.CALIBRATION_FILE)
    manifest = json.loads((folder / e2e_workload.MANIFEST_FILE).read_text())
    agentic = [line for line in gate + calibration if line["gates_label"] == "agentic turn"]
    prose = {line["prompt_text"] for line in gate + calibration if line["gates_label"] == "prose"}

    assert built[0] == built[1]
    assert len(built[0]) == 12
    assert [line["gates_label"] for line in gate] == ["prose", "prose", "reasoning", "agentic turn"]
    assert [line["gates_label"] for line in calibration] == ["prose", "prose", "reasoning", "agentic turn"]
    assert not {line["id"] for line in gate} & {line["id"] for line in calibration}
    assert prose == {"tell a story", "write a poem", "write a song", "write a limerick"}
    assert all(len(line["prompt_ids"]) + NEW_TOKENS <= POSITIONS for line in gate + calibration)
    assert sorted(line["issue"] for line in agentic) == ["a-1", "c-1"]
    assert [line["messages"][-1]["content"] for line in agentic if line["issue"] == "c-1"] == ["c.py"]
    assert {(line["messages"][-1]["role"], line["top_p"], len(line["tools"])) for line in agentic} == {
        ("tool", 0.95, 1)
    }
    assert {line["top_p"] for line in gate + calibration if line["gates_label"] != "agentic turn"} == {1.0}
    assert len(read_workload(folder / e2e_workload.GATE_FILE)) == 4
    assert (
        manifest["files"][e2e_workload.GATE_FILE]["sha256"] == built[0][f"deepseek-v4-tiny/{e2e_workload.GATE_FILE}"]
    )
    assert manifest["files"][e2e_workload.GATE_FILE]["licences"] == [
        "arena-hard-v2 licence",
        "math500 licence",
        "swe-rebench licence",
    ]


@pytest.mark.unit
@pytest.mark.assertion("WORKLOAD-1")
def test_the_long_set_follows_the_check_and_every_ttft_prompt_is_exactly_its_length_under_each_model(tmp_path):
    """Built for the tiny V4 and the tiny Qwen, each model's long set is its calibration set's second prose prompt, the
    first being the 20-prompt check's, with the same ids, set "long" and 64 new tokens; each model's TTFT set is the
    warm-ups at 40 and 90 tokens, then the one measured at 90 and the two at 40 in the order seed 7 gives, every
    prompt rendering to exactly its length under its own model, one user message of a slice of the episodes' tool
    results, the slices in order with none overlapping and each starting fewer than 64 characters past the last
    one's end, with 4 new tokens, read as a workload. A long set that takes the check's prompts or another cap, or a
    TTFT prompt a token off its length (the mixed one-and-two-byte text puts some cuts past it), or one sharing text
    with another, or measured prompts left in the order they're cut, fails."""
    sources = tmp_path / "sources"
    build(sources, MODELS, tmp_path / "out", recipe(write_sources(sources)), dict.fromkeys(MODELS, POSITIONS))

    for model in MODELS:
        folder = tmp_path / "out" / model
        calibration, long = lines(folder / e2e_workload.CALIBRATION_FILE), lines(folder / e2e_workload.LONG_FILE)
        ttft = lines(folder / e2e_workload.TTFT_FILE)
        second = [line for line in calibration if line["gates_label"] == "prose"][1]
        spans = sorted(line["source_chars"] for line in ttft)

        assert [(line["id"], line["prompt_ids"], line["set"], line["max_new"]) for line in long] == [
            (second["id"], second["prompt_ids"], "long", 64)
        ]
        assert [line["id"] for line in ttft[:2]] == ["warmup-s-0", "warmup-l-0"]
        assert [line["id"] for line in ttft[2:]] == ["ttft-l-00", "ttft-s-00", "ttft-s-01"]
        assert [len(line["prompt_ids"]) for line in ttft] == [
            {"s": 40, "l": 90}[line["id"].split("-")[1]] for line in ttft
        ]
        assert all(line["messages"] == [{"role": "user", "content": line["prompt_text"]}] for line in ttft)
        gaps = [after[0] - before[1] for before, after in itertools.pairwise(spans)]
        assert all(0 <= gap < MAX_SHIFTS for gap in gaps)
        assert {line["max_new"] for line in ttft} == {4}
        assert len(read_workload(folder / e2e_workload.TTFT_FILE)) == 5


@pytest.mark.unit
@pytest.mark.assertion("WORKLOAD-1")
def test_the_long_set_keeps_room_for_its_drafts_and_mixes_its_classes_in_a_seeded_order():
    """Of 100 served positions, a prompt leaves room for 60 new tokens and MAX_DRAFT_LENGTH drafts only at 100 - 60 -
    MAX_DRAFT_LENGTH tokens or fewer, so past each class's first prompt, the 20-prompt check's, prose's 40-token one
    fits the new tokens alone and is passed over: the set is prose's next four and reasoning's first four after the
    check's, in an order that isn't one class then the other, the same on a second draw and another under the next
    seed. A selection that leaves the drafts out takes the 40-token prompt, and one that takes the check's prompt,
    keeps each class together or shuffles with no seed or a fixed one fails."""
    served, new_tokens = 100, 60
    short, without_drafts = served - new_tokens - MAX_DRAFT_LENGTH, served - new_tokens
    prose = [("p0", short), ("p1", without_drafts), ("p2", short), ("p3", short), ("p4", short), ("p5", short)]
    calibration = {"prose": prose, "reasoning": [(f"r{index}", short) for index in range(6)]}
    long = LongSet(counts={"prose": 4, "reasoning": 4}, skip=1, new_tokens=new_tokens)

    def fits(prompt: tuple[str, int], room: int) -> bool:
        return prompt[1] + room <= served

    chosen = long_selection(long, calibration, fits)

    assert sorted(name for name, _ in chosen) == ["p2", "p3", "p4", "p5", "r1", "r2", "r3", "r4"]
    assert [name[0] for name, _ in chosen] not in (list("pppprrrr"), list("rrrrpppp"))
    assert long_selection(long, calibration, fits) == chosen
    assert long_selection(replace(long, seed=long.seed + 1), calibration, fits) != chosen


def one_issue(sources: Path, pins: dict[str, Source]) -> Recipe:
    """The episodes replaced by two of one issue, both fitting, with the file's pin."""
    path = sources / pins["swe-rebench"].path
    rows = [{"instance_id": "a-1", "messages": tool_turns(observation)} for observation in ("a.py", "b.py")]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return recipe(pins | {"swe-rebench": Source(path=pins["swe-rebench"].path, sha256=digest, origin="", licence="")})


def changed_byte(sources: Path, pins: dict[str, Source]) -> Recipe:
    """The MATH-500 file with one byte appended to it, its pin kept."""
    with (sources / pins["math500"].path).open("a", encoding="utf-8") as file:
        file.write(" ")
    return recipe(pins)


def wrong_pin(_: Path, pins: dict[str, Source]) -> Recipe:
    """Both models unpinned, the tiny V4's TTFT file, its last, pinned to a digest no file has."""
    return recipe(pins, built={"deepseek-v4-tiny": {e2e_workload.TTFT_FILE: "0" * 64}})


def no_pins(_: Path, pins: dict[str, Source]) -> Recipe:
    """The tiny V4 written unpinned and the tiny Qwen, with no pins, not."""
    return recipe(pins, unpinned=frozenset({"deepseek-v4-tiny"}))


def no_room(_: Path, pins: dict[str, Source]) -> Recipe:
    """A long set whose new tokens are all 1,400 positions, so no prompt leaves room for them."""
    return recipe(pins, long=LongSet(counts={"prose": 1}, skip=1, new_tokens=POSITIONS))


def past_the_context(_: Path, pins: dict[str, Source]) -> Recipe:
    """A TTFT length of 1,365 tokens, which with 4 new and 32 drafts is 1,401 positions, one past 1,400."""
    return recipe(pins, ttft=TtftSet(lengths={"s": 1365}, measured={"s": 1}, warmups=0, new_tokens=4, seed=7))


def text_runs_out(_: Path, pins: dict[str, Source]) -> Recipe:
    """A thousand measured prompts of 40 tokens, about 40,000 ids, from tool results of about 6,000 bytes."""
    return recipe(pins, ttft=TtftSet(lengths={"s": 40}, measured={"s": 1000}, warmups=0, new_tokens=4, seed=7))


@pytest.mark.unit
@pytest.mark.assertion("WORKLOAD-1")
@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        (changed_byte, SourceDigestError, r"math500\.jsonl: SHA-256 [0-9a-f]{64}, pinned"),
        (one_issue, ShortPopulationError, r"swe-rebench: 1 prompts fit, 2 asked"),
        (wrong_pin, BuiltDigestError, r"^deepseek-v4-tiny/ttft\.jsonl: SHA-256 [0-9a-f]{64}, pinned 0{64}"),
        (
            no_pins,
            BuiltDigestError,
            r"^qwen3\.8-tiny/e2e-1\.jsonl: SHA-256 [0-9a-f]{64}, pinned none; .* --unpinned qwen3\.8-tiny ",
        ),
        (no_room, ShortLongSetError, r"^long prose: 0 prompts fit, 1 asked$"),
        (past_the_context, TtftSetError, r"^ttft-s: 1365 prompt tokens, 4 new and 32 drafts pass deepseek-v4-tiny's"),
        (text_runs_out, TtftSetError, r"^ttft-s-\d+: the text from character \d+ on renders to fewer than 40 ids"),
    ],
    ids=[
        "source-not-its-pin",
        "two-episodes-of-one-issue",
        "built-file-not-its-pin",
        "model-without-pins",
        "long-set-without-room",
        "ttft-length-past-the-context",
        "ttft-text-runs-out",
    ],
)
def test_a_build_that_cannot_keep_its_sets_whole_and_pinned_is_refused_before_anything_is_written(
    tmp_path, change, error, match
):
    """A MATH-500 file one byte longer than its pin is refused naming the file; episodes all of one issue, where the
    agentic draw asks for a gate turn and a calibration turn, are refused as too few, since the two would be one
    issue's near-identical prompts in both sets; a built file other than its pin, its model unpinned and the file
    its last, or one with no pin whose model isn't named unpinned, is refused naming it; a long set no prompt leaves
    room for, a TTFT length one position past the context with its new tokens and drafts, and TTFT prompts the text
    runs out before are each refused by name; no model's folder is made in any case. A builder that reads an
    unpinned source builds a workload no digest describes, one that keeps two episodes of an issue lets one prompt
    into the gate and the calibration set, one that writes past its pins or without them gives runs other files than
    the ones measured, and one that writes a set short, past the context or cut from too little text gives a run
    prompts the endpoint refuses or fewer than it asks for."""
    sources = tmp_path / "sources"
    built = change(sources, write_sources(sources))

    with pytest.raises(error, match=match):
        build(sources, MODELS, tmp_path / "out", built, dict.fromkeys(MODELS, POSITIONS))
    assert not (tmp_path / "out").exists()
