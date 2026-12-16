"""The output checks over real outputs (OUTPUT-1 to OUTPUT-4): turns V4 Flash 0731's, Qwen3.8-27B's and
MiMo-V2.6-Pro-RL's rings committed, read back from their request records with each model's real tokenizer, cut to the
entries these outputs use and kept at their real ids.

The fixtures in `data/outputs/` are whole record lines: two agentic turns that call SWE-rebench's tools in DeepSeek's
tool-call markup (the episodes' own tools, their names and schemas kept and their descriptions dropped), a MATH-500
answer whose reasoning holds a `θ`, an Arena-Hard answer the token limit cut inside a katakana character, and two
Qwen3.8 turns: one from a ring whose stop set lacked `<|im_end|>`, which ran two tokens past its turn's end, and one
cut at its limit, and a MiMo agentic turn that opens its own reasoning with `<think>`, as MiMo's template leaves the
opener to the model, and calls two of the same tools in its template's `<tool_call>` grammar. A planted fault edits a
real output as a broken ring would write it, and every index below is counted by hand from the output's tokens: in
MATH-500's, `</think>` is token 48 and the stop token 54; in Arena-Hard's, token 255 holds the cut character's first
two bytes; in the agentic turns, the tool-call markup starts at token 26 and at token 3, and the second's `view` is
token 30, the markup of its closing `</...tool_calls>` token 68; in MiMo's, `<think>` is token 0, `</think>` token 8,
its two blocks run from `<tool_call>` at 9 to `</tool_call>` at 53 and from 54 to 89, and the stop token is 90. The
last case keeps the checked turns as the CLI's reproduce keeps a part's outputs (REPRODUCE-1).
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

import msgspec
import pytest
from tokenizers import Tokenizer

from pluralis.cli.record import OUTPUTS_FILE, kept_outputs
from pluralis.cli.ring_part import MAIN, OUTPUT_CHECKS
from pluralis.engine.coordinator.delivery import FinishReason
from pluralis.engine.plugins.chat_text import byte_tokenizer
from pluralis.engine.plugins.mimo_v2.chat import REASONING_START
from pluralis.engine.plugins.registry import model_plugin
from pluralis.testing.output_checks import (
    Checks,
    ClassCounts,
    Fault,
    NoToolGrammarError,
    Output,
    OutputRecordError,
    Turn,
    UnpairedRecordError,
    check_session,
    classes,
    outputs_of,
    read_offered,
    read_outputs,
)

DATA = Path(__file__).parent / "data" / "outputs"
V4, QWEN, MIMO = "deepseek-ai/DeepSeek-V4-Flash-0731", "qwen3.8-27b", "mimo-v2.6-pro-rl"
FIXTURES = {"v4": "v4-flash-0731", "qwen": "qwen3.8-27b", "mimo": "mimo-v2.6-pro-rl"}
# invariant: V4's real ids, which the cut tokenizer keeps, of the tokens the planted faults write: its user-turn token,
# the byte 0xA9 alone, "delete", "view" and "false"
USER, BYTE_A9, DELETE, VIEW, FALSE = 128803, 105, 23565, 1764, 19836
# invariant: MiMo's real id of `<think>`, which the cut tokenizer keeps
THINK = 151667
STOP, CUT, CANCELLED = FinishReason.STOP_TOKEN, FinishReason.MAX_TOKENS, FinishReason.CANCELLED
# invariant: MATH-500's turn as its tokenizer decodes it with special tokens kept, read by hand: its reasoning,
# `</think>`, its answer and V4's stop token, whose full-width bars and lower blocks are escaped
MATH_TEXT = (
    "We need answer. Question: For constant c, in cylindrical coordinates (r,θ,z), equation z=c. This describes a"
    " plane z=c in Cartesian coordinates (horizontal plane). So (C) Plane. Final with boxed C.</think>\\boxed{C}"
    "<\uff5cend\u2581of\u2581sentence\uff5c>"
)


def checks_of(model_id: str, name: str, opener: str | None = None) -> Checks:
    """The checks over `model_id`'s turn: its cut tokenizer, its plugin's stop tokens, `</think>`, and the opener the
    model writes itself, None when its prompt opens the reasoning."""
    tokenizer = Tokenizer.from_file(str(DATA / f"{name}-tokenizer.json"))
    stops = frozenset(model_plugin(model_id).spec(model_id).eos_token_ids)
    start = None if opener is None else tokenizer.token_to_id(opener)
    end = tokenizer.token_to_id("</think>")
    return Checks(Turn(tokenizer=tokenizer, reasoning_start_id=start, reasoning_end_id=end, stop_ids=stops))


@pytest.fixture(scope="module")
def v4() -> Checks:
    return checks_of(V4, "v4-flash-0731")


@pytest.fixture(scope="module")
def qwen() -> Checks:
    return checks_of(QWEN, "qwen3.8-27b")


@pytest.fixture(scope="module")
def mimo() -> Checks:
    return checks_of(MIMO, "mimo-v2.6-pro-rl", REASONING_START)


def output(name: str, request: str) -> Output:
    return next(line for line in read_outputs(DATA / f"{name}.jsonl") if line.id == request)


def tools(name: str, request: str) -> Sequence[dict[str, object]]:
    return read_offered(DATA / f"{name}-workload.jsonl")[request, 0]


def kept(tokens: Sequence[int]) -> Sequence[int]:
    return tokens


def stopped(tokens: Sequence[int]) -> Sequence[int]:
    return [*tokens, 1]


def without(*indices: int) -> Callable[[Sequence[int]], Sequence[int]]:
    return lambda tokens: [token for index, token in enumerate(tokens) if index not in indices]


def put(index: int, token: int, *, replace: bool = False) -> Callable[[Sequence[int]], Sequence[int]]:
    return lambda tokens: [*tokens[:index], token, *tokens[index + replace :]]


def cut(count: int) -> Callable[[Sequence[int]], Sequence[int]]:
    return lambda tokens: tokens[:count]


def looped(tokens: Sequence[int]) -> Sequence[int]:
    return [*tokens[:16], *tokens[:16], *tokens]


def cycled(tokens: Sequence[int]) -> Sequence[int]:
    return [*(token for k in range(10) for token in (*tokens[:12], tokens[12 + k])), *tokens[48:]]


@pytest.mark.unit
@pytest.mark.assertion("OUTPUT-1")
@pytest.mark.parametrize(
    ("model", "request_id", "plant", "finish", "offer", "expected"),
    [
        ("v4", "math500-0227", without(48), STOP, True, [(Fault.THINKING, 53)]),
        ("v4", "math500-0227", put(52, USER), STOP, True, [(Fault.SPECIAL_TOKEN, 52)]),
        ("qwen", "alpaca-02", kept, STOP, True, [(Fault.SPECIAL_TOKEN, 62)]),
        ("v4", "math500-0227", put(50, BYTE_A9), STOP, True, [(Fault.INVALID_UTF8, 50)]),
        ("v4", "arena-hard-v2-0513", stopped, STOP, True, [(Fault.INVALID_UTF8, 255)]),
        ("v4", "arena-hard-v2-0513", kept, CANCELLED, True, []),
        ("v4", "swe-rebench-0003", without(1), STOP, True, [(Fault.TOOL_CALL, 2)]),
        ("v4", "swe-rebench-0003", without(68), STOP, True, [(Fault.TOOL_CALL, 3)]),
        ("v4", "swe-rebench-0003", without(*range(66, 73)), STOP, True, [(Fault.TOOL_CALL, 3)]),
        ("v4", "swe-rebench-0003", put(73, VIEW), STOP, True, [(Fault.TOOL_CALL, 3)]),
        ("v4", "swe-rebench-0584", cut(100), CUT, True, []),
        ("v4", "swe-rebench-0003", put(30, DELETE, replace=True), STOP, True, [(Fault.TOOL_SCHEMA, 3)]),
        ("v4", "swe-rebench-0003", put(28, FALSE, replace=True), STOP, True, [(Fault.TOOL_SCHEMA, 3)]),
        ("v4", "swe-rebench-0584", kept, STOP, False, [(Fault.TOOL_SCHEMA, 26)] * 2),
        ("v4", "math500-0227", looped, STOP, True, [(Fault.REPETITION, 0)]),
        ("v4", "math500-0227", cycled, STOP, True, [(Fault.REPETITION, 13)]),
        ("mimo", "check-swe-rebench-0117", without(0), STOP, True, [(Fault.SPECIAL_TOKEN, 7)]),
        ("mimo", "check-swe-rebench-0117", put(1, THINK), STOP, True, [(Fault.SPECIAL_TOKEN, 1)]),
        ("mimo", "check-swe-rebench-0117", without(53), STOP, True, [(Fault.TOOL_CALL, 9)]),
        ("mimo", "check-swe-rebench-0117", kept, STOP, False, [(Fault.TOOL_SCHEMA, 9)] * 2),
    ],
    ids=[
        "reasoning-end-lost",
        "user-token-in-the-answer",
        "qwen-turn-past-its-end",
        "lone-continuation-byte",
        "cut-character-before-a-stop",
        "cancelled-mid-character-not-judged",
        "blank-line-before-the-block-lost",
        "block-never-closes",
        "block-stops-inside-its-markup",
        "text-after-the-block",
        "block-cut-at-the-limit-not-judged",
        "command-outside-its-enum",
        "argument-not-json",
        "tools-not-offered",
        "16-tokens-three-times-running",
        "most-4-grams-repeat",
        "mimo-opener-lost",
        "mimo-opener-written-twice",
        "mimo-first-block-never-closes",
        "mimo-tools-not-offered",
    ],
)
def test_each_fault_is_flagged_at_its_first_token(request, model, request_id, plant, finish, offer, expected):
    """Each fault the protocol names is flagged once, at its first token, and nothing else is: a turn whose `</think>`
    is lost stops at token 53 with its reasoning open; V4's user-turn token written at 52 is a special token, and so is
    the Qwen turn's `<|im_end|>` at 62, two tokens before the stop it ran on to; a lone 0xA9 at 50 starts no character,
    and a stop after the cut katakana leaves token 255's character unfinished, though a cancel there is no fault; a
    block that lost its blank line puts its markup, from token 2, outside a block; a block whose closing markup is
    lost, that stops right after its last `</...invoke` or that `view` follows breaks the template; a `view` turned
    `delete` leaves str_replace_editor's enum, a `view` marked `string="false"` isn't JSON, and execute_bash called
    twice with no tools offered names a tool its request doesn't offer, each at its block's first markup token, while a
    block the token limit cut at token 100 isn't judged; the reasoning's first 16 tokens written three times running
    loop from token 0, and its first 12 written 10 times, each copy followed by the next of its tokens 12 to 21, repeat
    81 of 133 4-grams (9 in each copy after the first) from token 13 with no stretch three times running. In MiMo's
    turn, which writes its own opener, a turn that lost it starts its answer at once, so the `</think>` now at 7 is a
    special token, and a second `<think>` at 1 is one inside the reasoning; a first block whose `</tool_call>` is lost
    reaches the second block's and doesn't parse, and its two calls with no tools offered name tools its request
    doesn't offer, each at the first block's markup at 9. A mutation that drops one check, moves its index or flags a
    sound neighbour fails a row."""
    real = output(FIXTURES[model], request_id)
    planted = msgspec.structs.replace(real, tokens=tuple(plant(real.tokens)), finish=finish)
    flags = request.getfixturevalue(model).check(planted, tools(FIXTURES[model], request_id) if offer else ())
    assert [(flag.fault, flag.at) for flag in flags] == expected


@pytest.mark.unit
@pytest.mark.assertion("OUTPUT-2")
@pytest.mark.parametrize(
    ("model", "request_id"),
    [
        ("v4", "swe-rebench-0584"),
        ("v4", "swe-rebench-0003"),
        ("v4", "math500-0227"),
        ("v4", "arena-hard-v2-0513"),
        ("qwen", "aime25-01"),
        ("mimo", "check-swe-rebench-0117"),
    ],
    ids=[
        "two-calls-after-reasoning",
        "call-after-empty-reasoning",
        "finished-answer",
        "cut-mid-character",
        "qwen-cut",
        "mimo-calls-after-its-own-opener",
    ],
)
def test_turns_a_ring_served_correctly_raise_no_flag(request, model, request_id):
    """Real turns raise no flag: tool calls in DeepSeek's markup whose arguments fit the episodes' schemas, which write
    null for each field a tool lacks; an empty reasoning; a closed reasoning before a finished answer; a character the
    token limit cut at the turn's end, for V4 and for Qwen3.8's other tokenizer and stop set; and MiMo's turn, which
    opens its reasoning with its own `<think>` and calls the same tools in its `<tool_call>` grammar. A check that
    counted `</think>`, the model's own opener or a block's markup as stray, read a null schema keyword as a rule, or
    flagged a cut at the limit would flag these."""
    real = output(FIXTURES[model], request_id)
    assert request.getfixturevalue(model).check(real, tools(FIXTURES[model], request_id)) == ()


@pytest.mark.unit
@pytest.mark.assertion("OUTPUT-3")
def test_records_another_workload_served_are_refused(v4):
    """A session whose workload holds no line for one of its records is refused before any output is checked, since
    its calls would be judged against another request's tools."""
    outputs = read_outputs(DATA / "v4-flash-0731.jsonl")
    offered = read_offered(DATA / "v4-flash-0731-workload.jsonl")
    del offered["math500-0227", 0]
    with pytest.raises(UnpairedRecordError, match=r"holds no line for 1 recorded requests \(math500-0227#0\)"):
        check_session(v4, outputs, offered, DATA / "v4-flash-0731-workload.jsonl")


@pytest.mark.unit
@pytest.mark.assertion("OUTPUT-3")
def test_tools_offered_to_a_model_with_no_tool_call_grammar_are_refused():
    """A workload offering tools to a model whose tokenizer holds neither grammar's markup, a toy byte-level one with
    only the reasoning and stop tokens added, is refused before any output is checked, since its calls would all show
    as special tokens."""
    tokenizer = byte_tokenizer(("<think>", "</think>", "<|im_end|>"), 512)
    turn = Turn(tokenizer=tokenizer, reasoning_start_id=None, reasoning_end_id=1, stop_ids=frozenset({2}))
    outputs = read_outputs(DATA / "qwen3.8-27b.jsonl")
    offered = {key: tools("v4-flash-0731", "swe-rebench-0584") for key in [("alpaca-02", 0), ("aime25-01", 0)]}
    with pytest.raises(NoToolGrammarError, match=r"holds no tool-call grammar the checks read, and 2 requests"):
        check_session(Checks(turn), outputs, offered, DATA / "qwen3.8-27b-workload.jsonl")


@pytest.mark.unit
@pytest.mark.assertion("OUTPUT-3")
def test_a_stop_finish_without_its_stop_token_is_refused(v4):
    """A record that says it stopped but doesn't end with a stop token is refused, since reading it as cut would hide a
    stop inside the reasoning."""
    real = output("v4-flash-0731", "math500-0227")
    with pytest.raises(OutputRecordError, match=r"math500-0227#0 finished on a stop token, but its last token"):
        v4.check(msgspec.structs.replace(real, tokens=real.tokens[:-1]), ())


@pytest.mark.unit
@pytest.mark.assertion("OUTPUT-3")
def test_a_resumed_parts_second_copy_of_a_request_is_checked_as_well(v4, tmp_path):
    """A resumed part's outputs as `main` reads them with its held file (`outputs_of`), which holds swe-rebench-0003,
    while this attempt's file holds math500-0227 twice, the second copy finishing on a stop token without one: that
    copy is refused, naming it, as a lone one is. Checks that took each request once, its first copy standing, would
    pass the part clean."""
    lines = {json.loads(line)["id"]: line for line in (DATA / "v4-flash-0731.jsonl").read_text().splitlines()}
    math = json.loads(lines["math500-0227"])
    held, requests = tmp_path / "held.jsonl", tmp_path / "requests.jsonl"
    held.write_text(lines["swe-rebench-0003"] + "\n")
    requests.write_text(lines["math500-0227"] + "\n" + json.dumps(math | {"tokens": math["tokens"][:-1]}) + "\n")
    workload = DATA / "v4-flash-0731-workload.jsonl"

    with pytest.raises(OutputRecordError, match=r"math500-0227#0 finished on a stop token, but its last token"):
        check_session(v4, outputs_of(requests, held), read_offered(workload), workload)


@pytest.mark.unit
@pytest.mark.assertion("OUTPUT-4")
def test_a_sessions_classes_count_their_flagged_outputs_and_faults(v4):
    """V4's four turns, one agentic turn offered no tools, give each class its outputs, its flagged outputs and its
    outputs per fault: that turn's two calls are two schema flags on one output, so the agentic class has two outputs,
    one flagged, one for its schema; the reasoning and prose classes have one clean output each. Counting flags, not
    outputs, would give the agentic class two."""
    offered = read_offered(DATA / "v4-flash-0731-workload.jsonl") | {("swe-rebench-0584", 0): ()}
    checked = check_session(v4, read_outputs(DATA / "v4-flash-0731.jsonl"), offered, DATA / "workload.jsonl")
    assert classes(checked) == {
        "agentic turn": ClassCounts(outputs=2, flagged=1, faults={"tool_schema": 1}),
        "reasoning": ClassCounts(outputs=1, flagged=0, faults={}),
        "prose": ClassCounts(outputs=1, flagged=0, faults={}),
    }


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-1")
def test_a_parts_kept_outputs_hold_each_records_token_ids_and_their_text(v4, tmp_path):
    """V4's four real turns, checked and written as `main` writes its result, then kept as the CLI's reproduce keeps a
    part's outputs, give the outputs file each record's token ids in order and their text, `</think>` and the stop
    token kept. A result missing either field, a cut that drops the stop token, a text with special tokens skipped, or
    a reader whose fields drift from the checks' would fail."""
    records = read_outputs(DATA / "v4-flash-0731.jsonl")
    workload = DATA / "v4-flash-0731-workload.jsonl"
    checked = check_session(v4, records, read_offered(workload), workload)
    part = tmp_path / "ring" / "parts" / "t1" / MAIN
    part.mkdir(parents=True)
    (part / OUTPUT_CHECKS).write_text(json.dumps({"outputs": len(checked), "checked": [asdict(c) for c in checked]}))
    kept_outputs(tmp_path, tmp_path / "ring", "t1")
    kept = [json.loads(line) for line in (tmp_path / OUTPUTS_FILE).read_text().splitlines()]
    assert [(k["part"], k["id"], k["tokens"]) for k in kept] == [("t1", r.id, [*r.tokens]) for r in records]
    assert kept[2]["text"] == MATH_TEXT
