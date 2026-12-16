"""The benchmark's automatic output checks: every output a session committed, from either arm's request records,
flagged for text that isn't UTF-8, a special token where the chat template writes none, a thinking block or tool call
that breaks the template or its tool's schema, and repetition.

    python -m pluralis.testing.output_checks --model ID=FOLDER --workload FILE --requests FILE [--held FILE] --out FILE

The first launch's protocol runs these on both arms, our ring's and the reference engine's, before any number leaves a
run: every flag is read, and flag rates are compared like lengths. A record line gives a request's id, occurrence,
class, finish and committed token ids, its stop token last when it stopped on one, as the driver writes it
(`bench_results.RequestRecord`), and the workload gives each request's tools. The model's tokenizer, read from FOLDER
and held to its pin, gives each token's bytes and the tokenizer's added tokens; its plugin gives the token that ends
the reasoning and the tokens that end the turn.

A turn reads as the endpoint's text stream reads it (`coordinator.text_stream`): the prompt opens the reasoning, or,
for a model that writes its own opener (MiMo-V2's `<think>`), the opener as the turn's first token opens it and any
other first token starts the answer; the first reasoning end closes the reasoning and starts the answer, and a stop
token ends the turn. Each flag names the index of the output's token where its fault starts:

- `invalid_utf8`: the reasoning's or the answer's bytes, each part decoded alone as the stream decodes it, aren't
  UTF-8, except a character cut at the end of a turn the token limit or a cancel ended.
- `special_token`: an added token of the tokenizer where the template writes none: in the reasoning or the answer, a
  second reasoning end or opener, a stop token before the turn's end, or a token inside a tool-call block other than
  its markup.
  V4's tokenizer marks `<think>`, `</think>`, its user and assistant turn tokens and its tool-call markup as added but
  not special, so every added token counts, not only those marked special.
- `thinking`: the turn stops with its reasoning still open.
- `tool_call`: tool-call markup outside a block, a block the template's own parser refuses or that doesn't close, or
  text after the block. A block the token limit or a cancel cut before its end isn't judged.
- `tool_schema`: a call to a tool its request doesn't offer, or whose arguments aren't JSON or break the tool's JSON
  schema (`tool_calls.calls_broken`).
- `repetition`: a stretch of LOOP_TOKENS or more tokens written LOOP_COPIES times running, or a turn whose 4-grams
  repeat an earlier one more than REPEATED_SHARE of the time (seq-rep-4).

Precedents: DeepSeek V4's chat encoding, vendored in its plugin, whose `parse_message_from_completion_text` refuses a
completion whose thinking block, tool calls or end break the template or whose reasoning or content holds a special
token, and whose `parse_tool_calls` reads the block here. Holtzman et al., "The Curious Case of Neural Text
Degeneration" (2020), count a text as looping when a phrase repeats three times at its end, and Welleck et al.,
"Neural Text Generation with Unlikelihood Training" (2020), define seq-rep-4, the share of a sequence's 4-grams that
repeat. Tool calls are read in the model's own grammar, where its tokenizer holds the grammar's markup (`tool_calls`:
DeepSeek's DSML, or MiMo-V2's and Qwen3.5's `<tool_call>` blocks), and a workload offering tools to a model whose
tokenizer holds no grammar's markup is refused by name before any output is read, since its calls would show as
special tokens.

The result holds each output's token ids, their text as the endpoint's chat text decodes it, so a reader can judge
whether it makes sense, and its flags, and each class's count of outputs, of flagged outputs and of outputs per fault;
exit 0 when no output is flagged, 1 when one is.
"""

import argparse
import bisect
import codecs
import hashlib
import itertools
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Protocol, cast

import msgspec
import numpy as np
from tokenizers import Tokenizer, decoders

from pluralis.cli.workload import RepeatedRequestError
from pluralis.contracts.plan import TokenId
from pluralis.engine.coordinator.delivery import FinishReason
from pluralis.engine.plugins.chat_text import byte_alphabet, pinned_tokenizer
from pluralis.engine.plugins.registry import CHECKPOINTS, model_plugin
from pluralis.testing.e2e_workload import model_folder
from pluralis.testing.tool_calls import calls_broken, grammar_of

# why: the protocol's loop, a stretch of at least 16 tokens written three times back to back
LOOP_TOKENS: Final = 16
LOOP_COPIES: Final = 3
# why: the protocol's other repetition, seq-rep-4 over half: more than half of a turn's 4-grams repeat an earlier one
NGRAM: Final = 4
REPEATED_SHARE: Final = 0.5
EXIT_CLEAN, EXIT_FLAGGED = 0, 1
type Key = tuple[str, int]


class Fault(StrEnum):
    """What a flag found, the module's docstring defining each."""

    INVALID_UTF8 = "invalid_utf8"
    SPECIAL_TOKEN = "special_token"  # noqa: S105  # why: a fault's name, not a credential
    THINKING = "thinking"
    TOOL_CALL = "tool_call"
    TOOL_SCHEMA = "tool_schema"
    REPETITION = "repetition"


@dataclass(frozen=True, slots=True, kw_only=True)
class Flag:
    """One fault of an output: what it is, the index of the output's token where it starts, and a line naming it."""

    fault: Fault
    at: int
    detail: str


class Output(msgspec.Struct, frozen=True, kw_only=True):
    """One request's committed output as either arm's record line gives it, other fields ignored."""

    id: str
    occurrence: int
    gates_label: str
    finish: FinishReason
    tokens: tuple[TokenId, ...]


class Offered(msgspec.Struct, frozen=True, kw_only=True):
    """The tools a workload line offers its request, in OpenAI's wire format, other fields ignored."""

    id: str
    occurrence: int = 0
    tools: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class Checked:
    """One output's identity, its finish, its committed count and token ids with their text (`Checks.text`), and its
    flags, none when the checks found nothing."""

    id: str
    occurrence: int
    gates_label: str
    finish: str
    committed: int
    tokens: tuple[TokenId, ...]
    text: str
    flags: tuple[Flag, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Turn:
    """What the checks read of a model's turn: its tokenizer, the token the model writes first to open its reasoning
    (None when the prompt opens it), the token that ends the reasoning, and the tokens that end the turn."""

    tokenizer: Tokenizer
    reasoning_start_id: int | None
    reasoning_end_id: int
    stop_ids: frozenset[int]


class _Added(Protocol):
    """An added token as the tokenizers library gives it, typed, since the library's stubs carry no types."""

    @property
    def content(self) -> str:
        """The token's text."""
        ...


class _Vocabulary(Protocol):
    """The part of a tokenizers `Tokenizer` the checks read, typed, since the library's stubs carry no types."""

    @property
    def decoder(self) -> object:
        """The tokenizer's decoder."""
        ...

    def get_added_tokens_decoder(self) -> dict[int, _Added]:
        """Each added token by its id."""
        ...

    def id_to_token(self, token: int, /) -> str | None:
        """The vocabulary entry of `token`, None for an id outside the vocabulary."""
        ...

    def token_to_id(self, text: str, /) -> int | None:
        """The id of the token `text`, None when the vocabulary holds no such token."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ClassCounts:
    """One class's outputs, its flagged outputs and its outputs flagged for each fault, an output counted once a
    fault however many flags of it it holds."""

    outputs: int
    flagged: int
    faults: dict[str, int]


class OutputRecordError(ValueError):
    """A record line that says it stopped on a stop token but doesn't end with one."""

    def __init__(self, output: Output, detail: str) -> None:
        super().__init__(f"refused: {output.id}#{output.occurrence} {detail}; check the records are this model's")


class UnpairedRecordError(ValueError):
    """Records of requests the workload doesn't hold, so it isn't the workload they served."""

    def __init__(self, workload: Path, keys: Sequence[Key]) -> None:
        named = ", ".join(f"{name}#{occurrence}" for name, occurrence in keys[:3])
        super().__init__(
            f"refused: {workload} holds no line for {len(keys)} recorded requests ({named}); pass the workload the "
            "records served"
        )


class NoToolGrammarError(ValueError):
    """A workload offering tools to a model whose tool-call grammar the checks don't hold, so no call can be read."""

    def __init__(self, keys: Sequence[Key]) -> None:
        named = ", ".join(f"{name}#{occurrence}" for name, occurrence in keys[:3])
        super().__init__(
            f"refused: the model's tokenizer holds no tool-call grammar the checks read, and {len(keys)} requests are "
            f"offered tools ({named}); add the model's grammar to pluralis.testing.output_checks"
        )


class UnknownTokenError(ValueError):
    """A token id the tokenizer doesn't hold, so the records aren't the model's."""

    def __init__(self, token: int) -> None:
        super().__init__(
            f"refused: token {token} is outside the tokenizer's vocabulary; check the records are this model's"
        )


class NotByteLevelError(ValueError):
    """A tokenizer whose decoder isn't byte-level, so a token's bytes aren't its vocabulary entry's characters."""

    def __init__(self, decoder: object) -> None:
        super().__init__(
            f"refused: the tokenizer's decoder is {type(decoder).__name__}; the checks read byte-level tokenizers only"
        )


class Checks:
    """The output checks over one model's turn."""

    def __init__(self, turn: Turn) -> None:
        vocabulary = cast("_Vocabulary", turn.tokenizer)
        if not isinstance(vocabulary.decoder, decoders.ByteLevel):
            raise NotByteLevelError(vocabulary.decoder)
        self._turn = turn
        self._vocabulary = vocabulary
        self._added = {token: added.content for token, added in vocabulary.get_added_tokens_decoder().items()}
        self._bytes = {char: byte for byte, char in enumerate(byte_alphabet())}
        self._pieces: dict[int, bytes] = {}
        self._grammar = grammar_of(vocabulary.token_to_id)

    @property
    def reads_tool_calls(self) -> bool:
        """Whether the model's tokenizer holds the markup of a tool-call grammar the checks read."""
        return self._grammar is not None

    def check(self, output: Output, tools: Sequence[Mapping[str, Any]]) -> tuple[Flag, ...]:
        """The flags of `output`, whose request was offered `tools`."""
        body = self._body(output)
        stopped = output.finish is FinishReason.STOP_TOKEN
        start = self._reasoning_start(body)
        flags: list[Flag] = []
        answer = 0
        if start is not None:
            end_id = self._turn.reasoning_end_id
            end = body.index(end_id, start) if end_id in body[start:] else None
            reasoning = body[start:end]
            flags += self._special(reasoning, start, "the reasoning")
            flags += self._utf8(output, reasoning, start, open_end=end is None)
            if end is None:
                if stopped:
                    flags.append(
                        Flag(fault=Fault.THINKING, at=len(body), detail="the turn stops with its reasoning open")
                    )
                return (*flags, *repetition(body))
            answer = end + 1
        flags += self._utf8(output, body[answer:], answer, open_end=True)
        flags += self._answer(body[answer:], answer, stopped=stopped, tools=tools)
        return (*flags, *repetition(body))

    def text(self, tokens: Sequence[int]) -> str:
        """The text of `tokens`, special tokens kept and bytes that form no character replaced, as the endpoint's
        chat text decodes it."""
        return b"".join(self._piece(token) for token in tokens).decode("utf-8", errors="replace")

    def _body(self, output: Output) -> tuple[int, ...]:
        """The turn's tokens before its stop token, or all of a turn the token limit or a cancel cut;
        `OutputRecordError` when a stop isn't its last token."""
        if output.finish is not FinishReason.STOP_TOKEN:
            return output.tokens
        if not output.tokens or output.tokens[-1] not in self._turn.stop_ids:
            raise OutputRecordError(output, "finished on a stop token, but its last token is none of the model's")
        return output.tokens[:-1]

    def _reasoning_start(self, body: Sequence[int]) -> int | None:
        """The index in `body` where the turn's reasoning starts, None when the turn has none: 0 when the prompt opens
        it, 1 when the model writes its own opener first, and none when its first token is any other, which starts the
        answer, as the endpoint's text stream reads a turn."""
        opener = self._turn.reasoning_start_id
        if opener is None:
            return 0
        return 1 if body and body[0] == opener else None

    def _piece(self, token: int) -> bytes:
        """The bytes of `token`: an added token's text, else its vocabulary entry's characters, one byte each."""
        piece = self._pieces.get(token)
        if piece is None:
            added = self._added.get(token)
            if added is None:
                entry = self._vocabulary.id_to_token(token)
                if entry is None:
                    raise UnknownTokenError(token)
                piece = bytes(self._bytes[char] for char in entry)
            else:
                piece = added.encode()
            self._pieces[token] = piece
        return piece

    def _special(
        self, tokens: Sequence[int], offset: int, where: str, allowed: frozenset[int] = frozenset()
    ) -> list[Flag]:
        """One flag for the added tokens in `tokens`, which start at the output's token `offset`, but `allowed`."""
        found = [index for index, token in enumerate(tokens) if token in self._added and token not in allowed]
        if not found:
            return []
        first = self._added[tokens[found[0]]]
        detail = f"{len(found)} added token(s) in {where}, the first {first}"
        return [Flag(fault=Fault.SPECIAL_TOKEN, at=offset + found[0], detail=detail)]

    def _utf8(self, output: Output, tokens: Sequence[int], offset: int, *, open_end: bool) -> list[Flag]:
        """A flag when the bytes of `tokens`, a part of the turn starting at the output's token `offset`, aren't
        UTF-8; a character cut at the part's end is no fault when the part is open (`open_end`) at the end of a turn
        the token limit or a cancel cut."""
        pieces = [self._piece(token) for token in tokens]
        data = b"".join(pieces)
        decoder = codecs.getincrementaldecoder("utf-8")()
        ends = list(itertools.accumulate(len(piece) for piece in pieces))
        try:
            decoder.decode(data, final=False)
        except UnicodeDecodeError as error:
            at = offset + bisect.bisect_right(ends, error.start)
            return [Flag(fault=Fault.INVALID_UTF8, at=at, detail=f"{error.reason} at byte {error.start}")]
        held = decoder.getstate()[0]
        if not held or (open_end and output.finish is not FinishReason.STOP_TOKEN):
            return []
        at = offset + bisect.bisect_right(ends, len(data) - len(held))
        return [Flag(fault=Fault.INVALID_UTF8, at=at, detail="a character cut before the part ends")]

    def _answer(
        self, answer: Sequence[int], offset: int, *, stopped: bool, tools: Sequence[Mapping[str, Any]]
    ) -> list[Flag]:
        """The flags of the answer, which starts at the output's token `offset`: its special tokens and those of its
        tool calls, read from its grammar's first markup token on."""
        grammar = self._grammar
        markup = grammar.markup if grammar is not None else frozenset[int]()
        first = next((index for index, token in enumerate(answer) if token in markup), None)
        if grammar is None or first is None:
            return self._special(answer, offset, "the answer")
        at = offset + first
        flags = self._special(answer[:first], offset, "the answer")
        flags += self._special(answer[first:], at, "the tool-call block", markup)
        calls, broken = grammar.read(self.text(answer[:first]), self.text(answer[first:]), stopped=stopped)
        if broken is not None:
            flags.append(Flag(fault=Fault.TOOL_CALL, at=at, detail=broken))
        return flags + [Flag(fault=Fault.TOOL_SCHEMA, at=at, detail=why) for why in calls_broken(calls, tools)]


def repetition(tokens: Sequence[int]) -> list[Flag]:
    """The repetition flags of a turn's `tokens`: its first loop, and its 4-grams' repeated share past
    REPEATED_SHARE."""
    flags: list[Flag] = []
    found = loop(tokens)
    if found is not None:
        start, length = found
        detail = f"{length} tokens written {LOOP_COPIES} times running"
        flags.append(Flag(fault=Fault.REPETITION, at=start, detail=detail))
    grams = len(tokens) - NGRAM + 1
    seen: set[tuple[int, ...]] = set()
    repeats: list[int] = []
    for start in range(grams):
        gram = tuple(tokens[start : start + NGRAM])
        if gram in seen:
            repeats.append(start)
        seen.add(gram)
    if grams > 0 and len(repeats) > REPEATED_SHARE * grams:
        detail = f"{len(repeats)} of its {grams} {NGRAM}-grams repeat an earlier one"
        flags.append(Flag(fault=Fault.REPETITION, at=repeats[0], detail=detail))
    return flags


def loop(tokens: Sequence[int]) -> tuple[int, int] | None:
    """The first stretch of at least LOOP_TOKENS tokens written LOOP_COPIES times back to back, as its start and its
    length, the shortest length first; None when the turn holds none."""
    ids = np.asarray(tokens, dtype=np.int64)
    for length in range(LOOP_TOKENS, len(ids) // LOOP_COPIES + 1):
        # why: ids[i : i + COPIES * length] is COPIES copies of its first `length` ids exactly when ids[j] equals
        # ids[j + length] for each of the (COPIES - 1) * length positions j from i
        need = (LOOP_COPIES - 1) * length
        same = np.concatenate(([0], np.cumsum(ids[length:] == ids[:-length])))
        starts = np.flatnonzero(same[need:] - same[:-need] == need)
        if starts.size:
            return int(starts[0]), length
    return None


def read_outputs(path: Path) -> list[Output]:
    """Every output of a request record file, in file order; `msgspec.ValidationError` naming `$[i]`, line i + 1, for
    a line missing a field or holding one of another type."""
    lines = path.read_bytes().splitlines()
    return msgspec.json.decode(b"[" + b",".join(line for line in lines if line.strip()) + b"]", type=list[Output])


def read_offered(path: Path) -> dict[Key, tuple[dict[str, Any], ...]]:
    """Each request's tools from a workload file; `RepeatedRequestError` for a request named on more than one line."""
    lines = [line for line in path.read_bytes().splitlines() if line.strip()]
    offered = msgspec.json.decode(b"[" + b",".join(lines) + b"]", type=list[Offered])
    named = Counter((line.id, line.occurrence) for line in offered)
    if repeated := sorted(f"{name}#{occurrence}" for (name, occurrence), count in named.items() if count > 1):
        raise RepeatedRequestError(path, repeated)
    return {(line.id, line.occurrence): line.tools for line in offered}


def check_session(
    checks: Checks, outputs: Sequence[Output], offered: Mapping[Key, Sequence[Mapping[str, Any]]], workload: Path
) -> list[Checked]:
    """Each output's flags, its tools from `offered`, the workload file `workload` read; `UnpairedRecordError` when the
    workload holds no line for some output, and `NoToolGrammarError` when it offers tools to a model whose tool-call
    grammar the checks don't hold, each before any output is checked."""
    keys = [(output.id, output.occurrence) for output in outputs]
    if unpaired := [key for key in keys if key not in offered]:
        raise UnpairedRecordError(workload, unpaired)
    if not checks.reads_tool_calls and (tooled := [key for key in keys if offered[key]]):
        raise NoToolGrammarError(tooled)
    return [
        Checked(
            id=output.id,
            occurrence=output.occurrence,
            gates_label=output.gates_label,
            finish=output.finish.value,
            committed=len(output.tokens),
            tokens=output.tokens,
            text=checks.text(output.tokens),
            flags=checks.check(output, offered[output.id, output.occurrence]),
        )
        for output in outputs
    ]


def classes(checked: Sequence[Checked]) -> dict[str, ClassCounts]:
    """Each class's counts, in the order classes first appear."""
    found: dict[str, ClassCounts] = {}
    for label in dict.fromkeys(c.gates_label for c in checked):
        members = [c for c in checked if c.gates_label == label]
        faults = Counter(fault for c in members for fault in dict.fromkeys(flag.fault.value for flag in c.flags))
        found[label] = ClassCounts(
            outputs=len(members), flagged=sum(bool(c.flags) for c in members), faults=dict(faults)
        )
    return found


def turn_of(model_id: str, folder: Path) -> Turn:
    """`model_id`'s turn: its pinned tokenizer read from `folder` and held to its pin, its plugin's reasoning opener
    and end and its stop tokens; a model with no pinned checkpoint is refused by name."""
    plugin = model_plugin(model_id, folder)
    checkpoint = CHECKPOINTS.get(model_id)
    if checkpoint is None:
        detail = f"refused: {model_id} has no pinned checkpoint, so no tokenizer to read; name a served model"
        raise ValueError(detail)
    chat = plugin.chat_text(model_id)
    return Turn(
        tokenizer=pinned_tokenizer(folder, checkpoint),
        reasoning_start_id=chat.reasoning_start_id,
        reasoning_end_id=chat.reasoning_end_id,
        stop_ids=frozenset(plugin.spec(model_id).eos_token_ids),
    )


def summary_text(checked: Sequence[Checked]) -> str:
    """A few lines for the operator: the count flagged, each class's counts, then each flag."""
    flagged = [c for c in checked if c.flags]
    lines = [f"{len(flagged)} of {len(checked)} outputs flagged"]
    for label, counts in classes(checked).items():
        lines.append(f"{label}: {counts.outputs} outputs, {counts.flagged} flagged, by fault {counts.faults}")
    lines += [
        f"{c.id}#{c.occurrence} ({c.gates_label}, {c.finish}): {flag.fault.value} at token {flag.at}: {flag.detail}"
        for c in flagged
        for flag in c.flags
    ]
    return "\n".join(lines) + "\n"


def outputs_of(requests: Path, held: Path | None) -> list[Output]:
    """The outputs a part's checks judge: `held`'s, its earlier attempt's, then this attempt's in `requests`, each
    file whole, a second copy of a request among them, as the resume and the report read records."""
    return [*(read_outputs(held) if held is not None else []), *read_outputs(requests)]


def main(argv: Sequence[str]) -> int:
    """Check every output in the request records and any held from an earlier attempt, and write the result."""
    parser = argparse.ArgumentParser(prog="output_checks", description="flag broken outputs in a session's records")
    parser.add_argument("--model", type=model_folder, required=True, help="ID=FOLDER, the folder its tokenizer is in")
    parser.add_argument("--workload", type=Path, required=True, help="the workload file the records served")
    parser.add_argument("--requests", type=Path, required=True, help="the arm's request records, requests.jsonl")
    parser.add_argument("--held", type=Path, help="the records this part kept from its earlier attempt")
    parser.add_argument("--out", type=Path, required=True, help="the result's JSON file, which mustn't exist")
    args = parser.parse_args(argv)
    model_id, folder = cast("tuple[str, Path]", args.model)
    workload, requests, out = cast("Path", args.workload), cast("Path", args.requests), cast("Path", args.out)
    checks = Checks(turn_of(model_id, folder))
    held = cast("Path | None", args.held)
    outputs = outputs_of(requests, held)
    held_source = {"held": str(held), "held_sha256": hashlib.sha256(held.read_bytes()).hexdigest()} if held else {}
    checked = check_session(checks, outputs, read_offered(workload), workload)
    flagged = sum(bool(c.flags) for c in checked)
    result = {
        "model_id": model_id,
        "requests": str(requests),
        "requests_sha256": hashlib.sha256(requests.read_bytes()).hexdigest(),
        **held_source,
        "workload": str(workload),
        "workload_sha256": hashlib.sha256(workload.read_bytes()).hexdigest(),
        "outputs": len(checked),
        "flagged": flagged,
        "classes": {label: asdict(counts) for label, counts in classes(checked).items()},
        "checked": [asdict(c) for c in checked],
    }
    with out.open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, indent=2) + "\n")
    sys.stdout.write(summary_text(checked))
    return EXIT_FLAGGED if flagged else EXIT_CLEAN


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
