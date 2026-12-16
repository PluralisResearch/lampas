"""A client's chat request is decoded once, by the contracts package, or refused by name with the field at fault
(CHATREQ-1).

The bodies are written out as a client would send them, each refusal's fault and `param` worked out by hand from the
fields the endpoint honours. The hostile nesting runs on a small thread stack, so a decoder that let msgspec recurse on
it would kill the process instead of refusing the body.
"""

import json
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest

from pluralis.contracts.chat import (
    MAX_CHAT_DEPTH,
    MAX_CHAT_MESSAGES,
    MAX_CHAT_REQUEST_BYTES,
    AssistantMessage,
    ChatFault,
    ChatRefusedError,
    ToolMessage,
    UserMessage,
    decode_chat_request,
)

MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
HI = {"role": "user", "content": "hi"}
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
WEATHER = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}
# units: bytes of thread stack, small enough that msgspec's unbounded recursion over 5,000 levels would overflow it
SMALL_STACK = 256 * 1024


def body(**fields: object) -> bytes:
    """A request for MODEL with one user turn, `fields` added or replacing its own."""
    return json.dumps({"model": MODEL, "messages": [HI]} | fields).encode()


def calling(arguments: str) -> bytes:
    """A request whose earlier assistant turn called a tool with `arguments` as its JSON text, then its result."""
    call = CALL | {"function": {"name": "get_weather", "arguments": arguments}}
    return body(
        messages=[
            HI,
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "content": "x", "tool_call_id": "call_1"},
        ]
    )


@pytest.mark.assertion("CHATREQ-1")
def test_an_agentic_request_decodes_with_its_tools_calls_and_limits():
    """A request with every honoured field decodes to its values: the tool's schema kept as the client wrote it, the
    earlier call's arguments kept as their JSON text, the limit under either name, and the request agentic. A decoder
    that dropped a field or reordered the schema would render another prompt than the client sent."""
    sent = body(
        messages=[
            {"role": "system", "content": "be brief"},
            HI,
            {"role": "assistant", "content": None, "tool_calls": [CALL]},
            {"role": "tool", "content": "sunny", "tool_call_id": "call_1"},
        ],
        tools=[WEATHER],
        tool_choice="auto",
        parallel_tool_calls=True,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=64,
        temperature=0.7,
        top_p=0.9,
        seed=11,
        n=1,
        pluralis={"return_token_ids": True},
    )
    request = decode_chat_request(sent)
    assistant = request.messages[2]
    assert isinstance(assistant, AssistantMessage)
    assert isinstance(request.messages[3], ToolMessage)
    assert (assistant.tool_calls[0].function.arguments, request.tools[0].function.parameters) == (
        '{"city": "Paris"}',
        {"type": "object", "properties": {}},
    )
    assert (request.token_limit, request.temperature, request.top_p, request.seed) == (64, 0.7, 0.9, 11)
    assert (request.stream, request.pluralis.return_token_ids, request.agentic) == (True, True, True)


@pytest.mark.assertion("CHATREQ-1")
def test_a_request_with_one_user_turn_and_no_tools_is_not_agentic():
    """A plain chat turn takes the profile's plain top-p; one counted agentic would run at the agentic top-p."""
    request = decode_chat_request(body())
    assert (request.messages, request.agentic, request.token_limit) == ((UserMessage(content="hi"),), False, None)


@pytest.mark.assertion("CHATREQ-1")
@pytest.mark.parametrize(
    ("sent", "fault", "param"),
    [
        (b"{", ChatFault.NOT_JSON, None),
        (body(top_k=20), ChatFault.UNSUPPORTED_FIELD, "top_k"),
        (body(stop=["\n"]), ChatFault.UNSUPPORTED_FIELD, "stop"),
        (body(presence_penalty=0.0), ChatFault.UNSUPPORTED_FIELD, "presence_penalty"),
        (body(response_format={"type": "json_object"}), ChatFault.UNSUPPORTED_FIELD, "response_format"),
        (body(messages=[HI | {"name": "ann"}]), ChatFault.UNSUPPORTED_FIELD, "messages[0].name"),
        (body(messages=[{"role": "developer", "content": "hi"}]), ChatFault.INVALID, "messages[0].role"),
        (
            body(messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}]),
            ChatFault.INVALID,
            "messages[0].content",
        ),
        (body(messages=[]), ChatFault.INVALID, "messages"),
        (body(n=2), ChatFault.INVALID, "n"),
        (body(tool_choice="none"), ChatFault.INVALID, "tool_choice"),
        (
            body(tools=[WEATHER | {"function": WEATHER["function"] | {"strict": True}}]),
            ChatFault.INVALID,
            "tools[0].function.strict",
        ),
        (body(messages=[HI] * (MAX_CHAT_MESSAGES + 1)), ChatFault.INVALID, "messages"),
        (body(messages=[HI, {"role": "system", "content": "late"}, HI]), ChatFault.SYSTEM_NOT_FIRST, "messages[1]"),
        (body(messages=[HI, {"role": "assistant", "content": "ok"}]), ChatFault.NO_TURN_TO_ANSWER, "messages[1]"),
        (body(messages=[{"role": "system", "content": "alone"}]), ChatFault.NO_TURN_TO_ANSWER, "messages[0]"),
        (body(max_tokens=8, max_completion_tokens=9), ChatFault.LIMITS_DISAGREE, "max_tokens"),
        (
            body(
                messages=[
                    HI,
                    {"role": "assistant", "tool_calls": [CALL | {"function": {"name": "f", "arguments": "[1]"}}]},
                    {"role": "tool", "content": "x", "tool_call_id": "call_1"},
                ]
            ),
            ChatFault.ARGUMENTS_INVALID,
            "messages[1].tool_calls[0].function.arguments",
        ),
        (calling("{"), ChatFault.NOT_JSON, "messages[1].tool_calls[0].function.arguments"),
        (calling("[1,"), ChatFault.NOT_JSON, "messages[1].tool_calls[0].function.arguments"),
        (
            calling("[" * (MAX_CHAT_DEPTH + 1) + "]" * (MAX_CHAT_DEPTH + 1)),
            ChatFault.NOT_JSON,
            "messages[1].tool_calls[0].function.arguments",
        ),
        (b'{"model": 5, "messages": [', ChatFault.NOT_JSON, None),
        (b'{"model": "m", "messages": [{"role": "user", "content": "a\\ud800b"}]}', ChatFault.NOT_JSON, None),
        (b'{"model": "m", "messages": [{"role": "user", "content": "a\xffb"}]}', ChatFault.NOT_JSON, None),
        (b" " * (MAX_CHAT_REQUEST_BYTES + 1), ChatFault.TOO_LARGE, None),
    ],
    ids=[
        "not-json",
        "top-k",
        "stop-strings",
        "a-zero-penalty",
        "a-grammar",
        "a-message-name",
        "the-developer-role",
        "content-parts",
        "no-messages",
        "n-2",
        "tool-choice-none",
        "a-strict-tool",
        "513-messages",
        "a-late-system-message",
        "an-assistant-turn-last",
        "a-system-message-alone",
        "two-limits-that-differ",
        "arguments-not-an-object",
        "arguments-not-json",
        "arguments-an-unclosed-array",
        "arguments-nested-past-64-levels",
        "a-wrong-type-in-text-that-isnt-json",
        "a-lone-surrogate",
        "a-byte-that-is-not-utf-8",
        "a-body-past-1-mib",
    ],
)
def test_a_request_outside_what_the_endpoint_serves_is_refused_by_name(sent, fault, param):
    """Each body is refused with its fault and the field at fault, so the client can tell what to change; a decoder
    that ignored the field would serve a request other than the one sent, one that let an assistant turn come last
    would render a prompt with no generation prefix to answer, one that let a byte that isn't UTF-8 escape as a
    UnicodeDecodeError would fail the coordinator over one client's request, and one that checked types before the
    text was whole would call text that isn't JSON a wrong type."""
    with pytest.raises(ChatRefusedError, match=rf"^{fault.value}: ") as refused:
        decode_chat_request(sent)
    assert refused.value.param == param


def nested(levels: int) -> bytes:
    """A request whose tool schema holds `levels` arrays, one inside the next, under five levels of the request: the
    body, its tools, a tool, its function and the parameters."""
    return body(tools=[WEATHER | {"function": {"name": "f", "parameters": {"deep": "D"}}}]).replace(
        b'"D"', b"[" * levels + b"]" * levels
    )


@pytest.fixture
def small_stack() -> Iterator[None]:
    """Threads started inside the test get a 256 KiB stack; the previous size is restored afterwards."""
    previous = threading.stack_size(SMALL_STACK)
    yield
    threading.stack_size(previous)


@pytest.mark.assertion("CHATREQ-1")
def test_a_request_nested_64_levels_deep_decodes_with_its_schema_whole():
    """59 arrays under the request's five levels make 64, the bound, so the request decodes and its schema keeps all
    59; a bound counted one level short would refuse a request the endpoint serves."""
    parameters = decode_chat_request(nested(59)).tools[0].function.parameters
    assert json.dumps(parameters, separators=(",", ":")) == '{"deep":' + "[" * 59 + "]" * 59 + "}"


@pytest.mark.assertion("CHATREQ-1")
@pytest.mark.parametrize(("levels", "depth"), [(60, 65), (5_000, 5_005)], ids=["65-levels", "5005-levels"])
def test_a_request_nested_past_64_levels_is_refused_before_msgspec_parses_it(small_stack, levels, depth):
    """One level past the bound is refused by name, and so are 5,005 on a 256 KiB thread stack, which msgspec's
    unbounded recursion would overflow, killing the process instead of refusing the body."""
    del small_stack
    with ThreadPoolExecutor(max_workers=1) as pool:
        decoding = pool.submit(decode_chat_request, nested(levels))
        with pytest.raises(
            ChatRefusedError, match=rf"^invalid_json: {depth} levels of nesting exceed the bound of 64$"
        ):
            decoding.result()
