"""The OpenAI chat completions request the coordinator's endpoint reads, decoded once at the boundary.

Precedent: OpenAI's API reference for `POST /v1/chat/completions`, which defines every field here but one and its
meaning, and vLLM's OpenAI protocol (`vllm/entrypoints/openai/protocol.py`), whose structs take a request's fields with
their OpenAI names and refuse what the server doesn't serve. The structs hold only the fields the endpoint honours, so
msgspec refuses any other field by its name (`unsupported_field`, the field's path as `param`). A field the endpoint
takes only at its default value, `n` 1, `tool_choice` "auto", `parallel_tool_calls` true and a tool's `strict` false,
is a one-value literal, so any other value is refused at its path. A message is one of four structs tagged by its
`role`: `system`, `user`, `assistant` and `tool`; its content is a string, and an assistant's may be null. A tool's
`parameters` is the JSON Schema the client wrote, kept as JSON values in the client's order and never interpreted,
since the template writes it into the prompt. The one field that isn't OpenAI's is `pluralis`, this endpoint's
extension (`ChatExtension`, version `EXTENSION_VERSION`), whose field names are glossary terms.

`decode_chat_request` refuses a body over `MAX_CHAT_REQUEST_BYTES` before it parses, then one nested past
`MAX_CHAT_DEPTH` levels, since msgspec recurses once per level with no limit of its own below Python 3.14, and a deep
enough document overflows the C stack (`canonical.nesting_depth`), and a string that isn't UTF-8 is refused as the
body's JSON. The types hold at most `MAX_CHAT_MESSAGES` messages, so the schema shows the bound. After the types it
checks what no one field says alone: a system message only first, the last message a user's turn or a tool's
result, so a template always ends the prompt in a generation prefix, the two token limits equal when both are given,
and every tool call's arguments a JSON object within the same nesting bound. msgspec refuses a string that holds a lone
surrogate, so no decoded text is one a tokenizer can't take. These structs are OpenAI's wire format, not canonical
documents, so they sit apart from the canonical contracts: their JSON Schema is generated and drift-checked
(`schemas.PROTOCOLS`), and they have no goldens and no Rust decoder. Left out: the response, which the endpoint writes.
"""

import re
from collections.abc import Buffer
from enum import StrEnum
from typing import Annotated, Any, Final, Literal

import msgspec

from pluralis.contracts.canonical import byte_view, nesting_depth

# units: bytes. why: a prompt of 262,144 tokens, the longest context a model is served at, is 1 MiB at the 4 bytes a
# token the preliminary workloads averaged, and up to 3 MiB where each token's characters are JSON-escaped non-Latin
# text at 12 bytes; 4 MiB holds that with its tool schemas
MAX_CHAT_REQUEST_BYTES: Final = 2**22
# units: array and object levels. why: a request nests 6 deep to a tool call and a tool's schema of nested objects
# about 12 more; 64 leaves room, far below the depth that overflows the C stack
MAX_CHAT_DEPTH: Final = 64
# units: messages. why: DeepSeek's encoder scans every message for each one it renders, so its work grows with the
# square of the count, about 15 ms at 512; 512 messages of a 262,144-position context average 512 tokens each, and a
# longer conversation is mostly longer messages
MAX_CHAT_MESSAGES: Final = 512
EXTENSION_VERSION: Final = 1
# why: a tool's JSON Schema and a tool call's arguments are any JSON values, which only `Any` describes to msgspec's
# schema generator; they are written into the prompt and never read field by field
type JsonObject = dict[str, Any]
# why: msgspec ends a validation error with the path of the value at fault, " - at `$.messages[0].content`", and names
# an unknown field as "unknown field `name`"; the path is the refusal's `param`
_AT: Final = re.compile(r" - at `\$\.?(?P<path>[^`]*)`$")
_UNKNOWN: Final = re.compile(r"unknown field `(?P<name>[^`]*)`")


class ChatFault(StrEnum):
    """Why a chat request's body is refused."""

    TOO_LARGE = "request_too_large"
    NOT_JSON = "invalid_json"
    INVALID = "invalid_request"
    UNSUPPORTED_FIELD = "unsupported_field"
    SYSTEM_NOT_FIRST = "system_message_not_first"
    NO_TURN_TO_ANSWER = "last_message_not_a_turn"
    LIMITS_DISAGREE = "token_limits_disagree"
    ARGUMENTS_INVALID = "tool_call_arguments_invalid"


class ChatRefusedError(ValueError):
    """A chat request's body refused by `fault`; `param` names the field at fault as OpenAI's error does
    (`messages[0].content`), None when no one field is."""

    def __init__(self, fault: ChatFault, detail: str, param: str | None = None) -> None:
        self.fault = fault
        self.param = param
        super().__init__(f"{fault.value}: {detail}")


class _Strict(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The base of every request struct: immutable, keyword-only, and refusing unknown fields."""


class FunctionCall(_Strict, frozen=True):
    """The function an assistant's earlier tool call named, with its arguments as the JSON text the model wrote."""

    name: str
    arguments: str


class ToolCall(_Strict, frozen=True):
    """One tool call of an assistant's earlier turn."""

    id: str
    type: Literal["function"]
    function: FunctionCall


class SystemMessage(_Strict, frozen=True, tag="system", tag_field="role"):
    """The system prompt, which comes first when there is one."""

    content: str


class UserMessage(_Strict, frozen=True, tag="user", tag_field="role"):
    """A user's turn."""

    content: str


class AssistantMessage(_Strict, frozen=True, tag="assistant", tag_field="role"):
    """An earlier assistant turn: its text, its reasoning when the client kept it, and its tool calls."""

    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()


class ToolMessage(_Strict, frozen=True, tag="tool", tag_field="role"):
    """A tool's result, for the call `tool_call_id` names."""

    content: str
    tool_call_id: str


type Message = SystemMessage | UserMessage | AssistantMessage | ToolMessage


class FunctionSpec(_Strict, frozen=True, omit_defaults=True):
    """A function a tool offers: its name, its description and its parameters' JSON Schema, as the client wrote them.
    `strict` is taken only false, since no grammar holds the model to the schema, and a false one is never written."""

    name: str
    description: str | None = None
    parameters: JsonObject | None = None
    strict: Literal[False] = False


class Tool(_Strict, frozen=True):
    """A tool the model may call."""

    type: Literal["function"]
    function: FunctionSpec


class StreamOptions(_Strict, frozen=True):
    """What a stream adds before its end: the usage chunk, when asked."""

    include_usage: bool = False


class ChatExtension(_Strict, frozen=True):
    """This endpoint's extension of a request: `return_token_ids`, vLLM's name for the same request, asks the
    response to carry the prompt's and the completion's token ids."""

    return_token_ids: bool = False


class ChatRequest(_Strict, frozen=True):
    """A chat completions request, with only the fields the endpoint honours. `max_completion_tokens` and its older
    name `max_tokens` are the token limit, None when neither is given."""

    model: str
    messages: Annotated[tuple[Message, ...], msgspec.Meta(min_length=1, max_length=MAX_CHAT_MESSAGES)]
    tools: tuple[Tool, ...] = ()
    tool_choice: Literal["auto"] = "auto"
    parallel_tool_calls: Literal[True] = True
    stream: bool = False
    stream_options: StreamOptions | None = None
    max_completion_tokens: int | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    n: Literal[1] = 1
    pluralis: ChatExtension = ChatExtension()

    @property
    def token_limit(self) -> int | None:
        """The token limit the request names, None when it names none."""
        return self.max_completion_tokens if self.max_completion_tokens is not None else self.max_tokens

    @property
    def agentic(self) -> bool:
        """Whether the request is an agentic turn: it offers tools or carries a tool's result."""
        return bool(self.tools) or any(isinstance(message, ToolMessage) for message in self.messages)


def decode_chat_request(data: Buffer) -> ChatRequest:
    """The chat request in `data`, or `ChatRefusedError` naming why it is refused: its size, its nesting, its JSON, a
    field's type or value at its path, a field the endpoint doesn't take by its name, then the checks across fields.
    A buffer of another layout raises `TypeError` (`canonical.byte_view`)."""
    view = byte_view(data)
    if view.nbytes > MAX_CHAT_REQUEST_BYTES:
        detail = f"{view.nbytes} bytes exceed the bound of {MAX_CHAT_REQUEST_BYTES}"
        raise ChatRefusedError(ChatFault.TOO_LARGE, detail)
    request = _decode(view, ChatRequest, None)
    _check(request)
    return request


def decode_arguments(text: str, param: str | None = None) -> JsonObject:
    """A tool call's arguments, the JSON object `text` holds, within the nesting bound; `ChatRefusedError` naming
    `param` for anything else."""
    return _decode(memoryview(text.encode()), dict[str, Any], param)


def _decode[T](view: memoryview, kind: type[T], arguments: str | None) -> T:
    """`view` decoded as `kind` once its nesting is within the bound, each fault its named refusal: text that isn't
    JSON, or nests too deep, is `invalid_json`, and a tool call's `arguments`, named by their path, that are JSON but
    not an object are `tool_call_arguments_invalid`. msgspec stops at the first value of the wrong type before it
    reads the rest, so the text is parsed whole with no type first and converted after, and text that isn't JSON is
    never refused as a type."""
    if (depth := nesting_depth(view)) > MAX_CHAT_DEPTH:
        raise ChatRefusedError(
            ChatFault.NOT_JSON, f"{depth} levels of nesting exceed the bound of {MAX_CHAT_DEPTH}", arguments
        )
    # boundary: msgspec reports a value of the wrong type or shape as a ValidationError naming its path, anything that
    # is not JSON as its parent DecodeError, and bytes inside a string that are not UTF-8 as a UnicodeDecodeError; each
    # becomes the request's named refusal, as the canonical decoder's do
    try:
        return msgspec.convert(msgspec.json.decode(view), type=kind)
    except msgspec.ValidationError as error:
        raise _refusal(str(error), arguments) from error
    except (msgspec.DecodeError, UnicodeDecodeError) as error:
        raise ChatRefusedError(ChatFault.NOT_JSON, str(error), arguments) from error


def _refusal(message: str, arguments: str | None) -> ChatRefusedError:
    """The refusal of a msgspec validation error: a tool call's arguments by their path, an unknown field by its path
    and name, any other fault by its path."""
    if arguments is not None:
        return ChatRefusedError(ChatFault.ARGUMENTS_INVALID, message, arguments)
    at = _AT.search(message)
    path = at["path"] if at is not None else ""
    unknown = _UNKNOWN.search(message)
    if unknown is not None:
        name = unknown["name"]
        return ChatRefusedError(ChatFault.UNSUPPORTED_FIELD, message, f"{path}.{name}" if path else name)
    return ChatRefusedError(ChatFault.INVALID, message, path or None)


def _check(request: ChatRequest) -> None:
    """The checks no one field can make: the system prompt first, the last message a turn to answer, the two token
    limits equal, and each tool call's arguments a JSON object."""
    messages = request.messages
    late = next((at for at, message in enumerate(messages) if at > 0 and isinstance(message, SystemMessage)), None)
    if late is not None:
        detail = "a system message comes first or not at all"
        raise ChatRefusedError(ChatFault.SYSTEM_NOT_FIRST, detail, f"messages[{late}]")
    if not isinstance(messages[-1], UserMessage | ToolMessage):
        detail = "the last message is a user's turn or a tool's result, the turn the model answers"
        raise ChatRefusedError(ChatFault.NO_TURN_TO_ANSWER, detail, f"messages[{len(messages) - 1}]")
    limits = (request.max_completion_tokens, request.max_tokens)
    if None not in limits and limits[0] != limits[1]:
        detail = "max_completion_tokens and max_tokens name different limits"
        raise ChatRefusedError(ChatFault.LIMITS_DISAGREE, detail, "max_tokens")
    for at, message in enumerate(messages):
        if isinstance(message, AssistantMessage):
            for index, call in enumerate(message.tool_calls):
                decode_arguments(call.function.arguments, f"messages[{at}].tool_calls[{index}].function.arguments")
