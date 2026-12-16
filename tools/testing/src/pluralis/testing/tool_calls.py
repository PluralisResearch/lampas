"""A model's tool-call grammar as the output checks read it (`output_checks`), and each call's arguments against its
request's tools.

A grammar is its chat template's own, so it is read where the model's tokenizer holds its markup (`grammar_of`):
DeepSeek V4's DSML, one block of calls after a blank line, read by the encoding's own `parse_tool_calls`, vendored in
its plugin; or the `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>` blocks
MiMo-V2's and Qwen3.5's templates write one after another at the answer's end, read as vLLM's and SGLang's
`qwen3_coder` tool-call parsers read them (vLLM's `Qwen3CoderToolParser`, SGLang's `Qwen3CoderDetector`): one call a
block, and a value without the newline Qwen3.5's template writes on each side of it. A call breaks its request's
tools when it names a tool the request doesn't offer, or its arguments aren't JSON or break the tool's JSON schema
(`calls_broken`). The templates write a parameter's value as it stands when it is a string and as JSON otherwise, so a
value whose parameter the schema types as other than a string is read as JSON, as the parsers convert it by its type. A
schema keyword whose value is null reads as absent, since the SWE-rebench rows write null for each field a tool lacks.
Left out: a call the token limit or a cancel cut, which isn't judged, and a grammar no served model's template writes.
"""

import importlib
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol, cast

from jsonschema import Draft202012Validator

from pluralis.engine.plugins.deepseek_v4.chat import ENCODING

# why: the markup of MiMo-V2's and Qwen3.5's tool calls, added tokens of their tokenizers around each call's block
CALL_OPEN: Final = "<tool_call>"
CALL_CLOSE: Final = "</tool_call>"
# why: a block holds one function and its parameters, the whitespace Qwen3.5's template writes between them allowed
_FUNCTION: Final = re.compile(r"\s*<function=([^>\n]+)>(.*)</function>\s*", re.DOTALL)
_PARAMETER: Final = re.compile(r"\s*<parameter=([^>\n]+)>(.*?)</parameter>", re.DOTALL)


@dataclass(frozen=True, slots=True, kw_only=True)
class Call:
    """One tool call as its block writes it: the tool's name, and its arguments, one JSON text in DeepSeek's DSML or
    each parameter's text by its name in the `<tool_call>` grammar."""

    name: str
    arguments: str | Mapping[str, str]


class _Encoding(Protocol):
    """The part of DeepSeek V4's chat encoding the grammar reads: its tool-call markup and its block parser, which
    returns the index past the block, the last markup it read and each call's name and arguments as JSON text."""

    dsml_token: str
    tool_calls_block_name: str
    parse_tool_calls: Callable[[int, str], tuple[int, str | None, list[dict[str, str]]]]


class _SchemaError(Protocol):
    """A JSON Schema validation error as jsonschema gives it, typed, since the library's types are partial."""

    @property
    def message(self) -> str:
        """What failed, in jsonschema's words."""
        ...


class _Validator(Protocol):
    """A JSON Schema validator as jsonschema gives it, typed, since the library's types are partial."""

    def iter_errors(self, instance: object, /) -> Iterator[_SchemaError]:
        """Every way `instance` fails the schema, lazily."""
        ...


class Grammar(Protocol):
    """A model's tool-call grammar as the output checks read it."""

    @property
    def markup(self) -> frozenset[int]:
        """The ids of its markup's added tokens."""
        ...

    def read(self, lead: str, block: str, *, stopped: bool) -> tuple[list[Call], str | None]:
        """The calls of `block`, the answer's text from its first markup token on, which `lead` precedes, and why they
        break the template, None when they don't; no call for calls that break it, and none for a block the token
        limit or a cancel cut before its end (`stopped` False), which isn't judged."""
        ...


class Dsml:
    """DeepSeek V4's DSML: one block of calls after a blank line, read by the encoding's own parser."""

    def __init__(self, encoding: _Encoding, markup: int) -> None:
        self.markup = frozenset({markup})
        self._encoding = encoding

    def read(self, lead: str, block: str, *, stopped: bool) -> tuple[list[Call], str | None]:
        """The block's calls and why it breaks the template, as `Grammar.read` gives them."""
        encoding = self._encoding
        opener = f"<{encoding.dsml_token}{encoding.tool_calls_block_name}"
        closer = f"</{encoding.dsml_token}{encoding.tool_calls_block_name}>"
        # why: the template opens a block with a blank line and its opener, and the opener's `<` precedes its markup
        block = "<" + block
        if not lead.endswith("\n\n<") or not block.startswith(opener):
            return [], "tool-call markup outside a tool-call block"
        if not stopped and closer not in block:
            return [], None
        try:  # boundary: DeepSeek's parser refuses a malformed block with ValueError, its message naming the markup
            index, last, parsed = encoding.parse_tool_calls(len(opener), block)
        except ValueError as error:
            return [], f"the block doesn't parse: {error}"
        if last != closer:
            return [], "the block doesn't close"
        calls = [Call(name=call["name"], arguments=call["arguments"]) for call in parsed]
        return calls, f"text after the block: {block[index:][:40]!r}" if block[index:] else None


class Tagged:
    """MiMo-V2's and Qwen3.5's `<tool_call>` grammar: blocks one after another at the answer's end, one call each,
    after any text."""

    def __init__(self, opener: int, closer: int) -> None:
        self.markup = frozenset({opener, closer})

    def read(self, lead: str, block: str, *, stopped: bool) -> tuple[list[Call], str | None]:
        """The blocks' calls and why they break the template, as `Grammar.read` gives them, whatever `lead` holds,
        since the templates write the calls straight after the answer's text; the calls of the blocks before one the
        token limit or a cancel cut stand."""
        calls: list[Call] = []
        rest = block
        while rest:
            if not rest.startswith(CALL_OPEN):
                return (
                    [],
                    f"text after the block: {rest[:40]!r}" if calls else "tool-call markup outside a tool-call block",
                )
            end = rest.find(CALL_CLOSE)
            if end < 0:
                return ([], "the block doesn't close") if stopped else (calls, None)
            call = _tagged_call(rest[len(CALL_OPEN) : end])
            if isinstance(call, str):
                return [], f"the block doesn't parse: {call}"
            calls.append(call)
            rest = rest[end + len(CALL_CLOSE) :].lstrip()
        return calls, None


def _tagged_call(inner: str) -> Call | str:
    """The call a `<tool_call>` block's text between its markup writes, or why it doesn't parse: one function and its
    parameters, with nothing between them but whitespace, each value without the newline Qwen3.5's template writes on
    each side of it."""
    function = _FUNCTION.fullmatch(inner)
    if function is None:
        return f"no <function=...> ... </function> in {inner[:40]!r}"
    body, at, arguments = function.group(2), 0, dict[str, str]()
    while (parameter := _PARAMETER.match(body, at)) is not None:
        arguments[parameter.group(1)] = parameter.group(2).removeprefix("\n").removesuffix("\n")
        at = parameter.end()
    if body[at:].strip():
        return f"text that isn't a parameter: {body[at:][:40]!r}"
    return Call(name=function.group(1), arguments=arguments)


def grammar_of(token_to_id: Callable[[str], int | None]) -> Grammar | None:
    """The tool-call grammar whose markup a tokenizer holds, `token_to_id` giving the id of a token's text or None,
    DeepSeek's DSML or the `<tool_call>` grammar; None when it holds neither's."""
    encoding = cast("_Encoding", importlib.import_module(ENCODING))
    dsml = token_to_id(encoding.dsml_token)
    if dsml is not None:
        return Dsml(encoding, dsml)
    opener, closer = token_to_id(CALL_OPEN), token_to_id(CALL_CLOSE)
    return Tagged(opener, closer) if opener is not None and closer is not None else None


def calls_broken(calls: Sequence[Call], tools: Sequence[Mapping[str, Any]]) -> list[str]:
    """Why each call breaks its request's tools: a tool not offered, arguments that aren't JSON, or arguments outside
    the tool's parameter schema."""
    schemas: dict[str, object] = {}
    for tool in tools:
        function = cast("Mapping[str, object]", tool["function"])
        schemas[cast("str", function["name"])] = function.get("parameters") or dict[str, object]()
    broken: list[str] = []
    for index, call in enumerate(calls):
        name = call.name
        if name not in schemas:
            broken.append(f"call {index} names {name}, a tool its request doesn't offer")
            continue
        schema = cast("Mapping[str, Any]", _present(schemas[name]))
        try:  # boundary: a value written as JSON text (a DSML call's, or a typed parameter's) may not parse
            arguments = _arguments(call, schema)
        except json.JSONDecodeError as error:
            broken.append(f"call {index} to {name} has arguments that aren't JSON: {error.msg}")
            continue
        error = next(cast("_Validator", Draft202012Validator(schema)).iter_errors(arguments), None)
        if error is not None:
            broken.append(f"call {index} to {name} breaks its schema: {error.message}")
    return broken


def _arguments(call: Call, schema: Mapping[str, Any]) -> object:
    """The call's arguments as JSON values: DSML's JSON text decoded, or each `<tool_call>` parameter's text as it
    stands, and decoded as JSON for a parameter the schema types as other than a string, as the templates write a
    value; `json.JSONDecodeError` when a text written as JSON doesn't decode."""
    if isinstance(call.arguments, str):
        return json.loads(call.arguments)
    properties = cast("Mapping[str, object]", schema.get("properties") or {})
    return {
        name: json.loads(text) if _json_typed(properties.get(name)) else text for name, text in call.arguments.items()
    }


def _json_typed(schema: object) -> bool:
    """Whether a parameter of `schema` holds a value the templates write as JSON: its schema names a type, and none of
    its types is a string."""
    kind = cast("Mapping[str, object]", schema).get("type") if isinstance(schema, Mapping) else None
    kinds = [kind] if isinstance(kind, str) else cast("list[object]", kind) if isinstance(kind, list) else []
    return bool(kinds) and "string" not in kinds


def _present(value: object) -> object:
    """`value` with each of its mappings' keys whose value is null left out, at every depth."""
    if isinstance(value, Mapping):
        items = cast("Mapping[str, object]", value).items()
        return {key: _present(item) for key, item in items if item is not None}
    if isinstance(value, list):
        return [_present(item) for item in cast("list[object]", value)]
    return value
