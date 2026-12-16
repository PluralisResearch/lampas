"""Each plugin renders a chat request as its upstream renders it, and a toy tokenizes it to ids worked out by hand
(RENDER-1).

DeepSeek V4's oracle is DeepSeek's own: the encoding's first two cases and their gold prompts at revision 7872f01b,
vendored in `tools/testing/vendor/deepseek_v4/encoding_tests/`. Each case ends in an assistant turn, so the request
sent here leaves that turn out, and the expected text is the gold cut by hand after its last assistant token and
`<think>`, the generation prefix the left-out turn followed. Qwen's oracle is transformers 5.10.1's
`render_jinja_template` over the same vendored template, fed the case's messages as the JSON holds them, each tool
call's arguments decoded as transformers' callers decode them. MiMo-V2's oracle is transformers'
`apply_chat_template` over the checkpoint's own template, the `chat_template` of its vendored `tokenizer_config.json`,
with `enable_thinking` true, tokenized by transformers over the file MiMo-V2.6-Pro-RL's record pins: a byte-level
tokenizer.json with the toy's specials in reverse order, pinned here by its own size and SHA-256 in place of the real
11 MB file, so the ids show that file was read and used. Every request goes through the contracts' decoder, as the
endpoint's does.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import pytest
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from transformers.utils.chat_template_utils import render_jinja_template

from pluralis.contracts.chat import ChatRequest, decode_chat_request
from pluralis.engine.plugins.chat_text import TokenizerText, byte_tokenizer
from pluralis.engine.plugins.checkpoint import PinnedFile
from pluralis.engine.plugins.deepseek_v4 import chat as v4_chat
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.plugins.mimo_v2 import chat as mimo_chat
from pluralis.engine.plugins.mimo_v2 import config as mimo_config
from pluralis.engine.plugins.mimo_v2.checkpoints import MIMO_V26_PRO_RL
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.qwen3_5 import chat as qwen_chat
from pluralis.engine.plugins.qwen3_5.config import VENDOR
from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin
from pluralis.engine.ports import ChatTextPort
from pluralis.testing.lanes import find_root

CASES: Final = (
    find_root(Path(__file__).resolve().parent) / "tools" / "testing" / "vendor" / "deepseek_v4" / "encoding_tests"
)
# why: DeepSeek's assistant token and `<think>`, the prefix a generation starts after, spelled with U+FF5C
GENERATION: Final = "<\uff5cAssistant\uff5c><think>"
HI: Final = {"role": "user", "content": "hi"}
WEATHER: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "the weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}
# why: the checkpoint's own chat template as transformers reads it, the `chat_template` of its tokenizer_config.json,
# its folder named here by hand
MIMO_TEMPLATE: Final = json.loads(
    (mimo_config.VENDOR / "MiMo-V2.6-Pro-RL" / "tokenizer_config.json").read_text(encoding="utf-8")
)["chat_template"]
# why: an earlier assistant turn the client kept no reasoning for, which the template writes with an empty <think>
WITHOUT_REASONING: Final = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there! How can I help you?"},
    {"role": "user", "content": "What is the capital of France?"},
]
# why: a call whose arguments hold a list with a character outside ASCII and a number, which the template writes
# through tojson, and a string, which it writes as it is
STRUCTURED_CALL: Final = [
    {"role": "user", "content": "The weather in Zürich for two days, in °C?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Zürich", "units": ["°C"], "days": 2}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "sunny, 21"},
]


def case(number: int) -> tuple[list[Any], list[Any]]:
    """DeepSeek's case `number`: its messages without the last, an assistant turn, and its tools, none for case 2."""
    data = json.loads((CASES / f"test_input_{number}.json").read_text(encoding="utf-8"))
    messages, tools = (data["messages"], data["tools"]) if isinstance(data, dict) else (data, [])
    return messages[:-1], tools


def request(messages: list[Any], tools: list[Any]) -> ChatRequest:
    """The request a client sends with these messages and tools, decoded by the endpoint's decoder."""
    return decode_chat_request(json.dumps({"model": "m", "messages": messages, "tools": tools}).encode())


def v4_text() -> v4_chat.V4ChatText:
    tokenizer = byte_tokenizer(v4_chat.TOY_SPECIALS, TINY.vocab_size)
    return v4_chat.V4ChatText(TokenizerText(tokenizer, v4_chat.REASONING_END, reasoning_start=v4_chat.REASONING_START))


def mimo_toy_text() -> ChatTextPort:
    """The chat text the MiMo-V2 plugin selects for its toy."""
    return MiMoV2Plugin().chat_text(mimo_config.MIMO_V2_TINY_ID)


def qwen_text(model_id: str = "qwen3.8-tiny") -> ChatTextPort:
    """The chat text the Qwen plugin selects for `model_id`."""
    return Qwen35Plugin().chat_text(model_id)


@pytest.mark.unit
@pytest.mark.assertion("RENDER-1")
@pytest.mark.parametrize("number", [1, 2], ids=["tools-a-call-and-its-result", "two-turns-of-reasoning"])
def test_v4_renders_deepseeks_cases_as_deepseeks_gold_prompts(number):
    """Case 1 puts the request's tools on the system prompt, merges the tool's result into a user turn and keeps every
    turn's reasoning, since the request has tools; case 2 drops the first turn's reasoning. A mapping that put the
    tools elsewhere, lost the BOS or the reasoning rule would render a prompt DeepSeek's model wasn't trained on."""
    gold = (CASES / f"test_output_{number}.txt").read_text(encoding="utf-8")
    expected = gold[: gold.rindex(GENERATION) + len(GENERATION)]
    assert v4_text().render(request(*case(number))) == expected


def decoded(messages: list[Any]) -> list[Any]:
    """The messages as transformers' callers hand them to a template, each tool call's arguments decoded."""
    return [
        message
        | {
            "tool_calls": [
                call | {"function": call["function"] | {"arguments": json.loads(call["function"]["arguments"])}}
                for call in message["tool_calls"]
            ]
        }
        if "tool_calls" in message
        else message
        for message in messages
    ]


def transformers_text(messages: list[Any], tools: list[Any], revision: str) -> str:
    """The prompt transformers renders from the revision's vendored template, each tool call's arguments decoded
    first."""
    template = (VENDOR / revision / qwen_chat.TEMPLATE_FILE).read_text(encoding="utf-8")
    rendered, _ = render_jinja_template(
        [decoded(messages)], tools=tools or None, chat_template=template, add_generation_prompt=True
    )
    return rendered[0]


@pytest.mark.unit
@pytest.mark.assertion("RENDER-1")
@pytest.mark.parametrize(
    ("model_id", "revision", "messages", "tools"),
    [
        ("qwen3.8-tiny", "Qwen3.8-27B", *case(1)),
        ("qwen3.8-tiny", "Qwen3.8-27B", *case(2)),
        ("qwen3.8-tiny", "Qwen3.8-27B", [HI], [WEATHER]),
        ("qwen3.8-tiny-tied", "Qwen3.5-4B", [HI], [WEATHER]),
    ],
    ids=[
        "tools-a-call-and-its-result",
        "two-turns-of-reasoning",
        "one-turn-with-tools-and-no-system-prompt",
        "a-toy-of-qwen3.5-4b-with-that-revisions-template",
    ],
)
def test_qwen_renders_a_request_as_transformers_renders_it(model_id, revision, messages, tools):
    """The same requests, and one with tools and no system prompt, render through the chat text the plugin selects
    for the model to transformers' text byte for byte over that model's revision's vendored template, named here by
    hand: Qwen3.8-27B's for the toy, Qwen3.5-4B's for the tied toy that mirrors it, whose templates differ. An
    environment missing one of transformers' settings, or arguments left as text, would render other whitespace or
    fail on the template's tool calls, and a plugin that selected another revision's template would render a prompt
    the model wasn't trained on."""
    assert qwen_text(model_id).render(request(messages, tools)) == transformers_text(messages, tools, revision)


@pytest.fixture
def mimo(tmp_path: Path) -> tuple[ChatTextPort, PreTrainedTokenizerFast]:
    """MiMo-V2.6-Pro-RL's chat text over a checkpoint folder whose pinned tokenizer.json is a byte-level tokenizer with
    the toy's specials in reverse order, and transformers' tokenizer over the same file."""
    data = byte_tokenizer(mimo_chat.TOY_SPECIALS[::-1], mimo_config.TINY.vocab_size).to_str().encode()
    (tmp_path / "tokenizer.json").write_bytes(data)
    pinned = PinnedFile(name="tokenizer.json", size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    plugin = MiMoV2Plugin(tmp_path, {mimo_config.MIMO_V26_PRO_RL_ID: replace(MIMO_V26_PRO_RL, tokenizer=pinned)})
    hub = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_buffer(data))
    return plugin.chat_text(mimo_config.MIMO_V26_PRO_RL_ID), hub


@pytest.mark.unit
@pytest.mark.assertion("RENDER-1")
@pytest.mark.parametrize(
    ("messages", "tools"),
    [case(1), case(2), (WITHOUT_REASONING, []), (STRUCTURED_CALL, [WEATHER])],
    ids=[
        "a-system-prompt-tools-a-call-and-its-result",
        "a-system-prompt-and-an-earlier-turn-with-its-reasoning",
        "an-earlier-turn-without-reasoning",
        "a-call-with-structured-arguments-and-no-system-prompt",
    ],
)
def test_mimo_renders_a_request_to_the_ids_its_checkpoints_template_gives(mimo, messages, tools):
    """MiMo-V2.6-Pro-RL's chat text gives each request the ids transformers' apply_chat_template gives it over the
    checkpoint's own template with thinking on, tokenized over the same pinned file. A render with thinking off would
    end in <think></think>, a lost reasoning or an earlier turn's missing empty <think></think> would drop tokens, a
    tojson that escaped the degree sign or arguments left as text would write other bytes, another revision's template
    another layout, and a chat text that tokenized with the toy's own layout instead of the pinned file other ids."""
    chat, hub = mimo
    expected = hub.apply_chat_template(
        decoded(messages),
        tools=tools or None,
        chat_template=MIMO_TEMPLATE,
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=True,
    )["input_ids"]
    assert chat.prompt_ids(request(messages, tools)) == tuple(expected)


@pytest.mark.unit
@pytest.mark.assertion("RENDER-1")
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # why: V4's toy holds its specials at 0 to 6 (BOS, EOS, User, Assistant, <think>, </think>, DSML) and byte b
        # at 7 + b
        (v4_text, [0, 2, 111, 112, 3, 4]),
        # why: Qwen's toy holds its specials at 0 to 9 (endoftext, im_start, im_end, <think>, </think>, the tool tags,
        # the xhigh sentence at 9) and byte b at 10 + b; the template writes the xhigh system prompt, the turn, then
        # the assistant's prefix with <think>
        (
            qwen_text,
            [
                1,
                125,
                131,
                125,
                126,
                111,
                119,
                20,
                9,
                2,
                20,
                1,
                127,
                125,
                111,
                124,
                20,
                114,
                115,
                2,
                20,
                1,
                107,
                125,
                125,
                115,
                125,
                126,
                107,
                120,
                126,
                20,
                3,
                20,
            ],
        ),
        # why: MiMo's toy holds its specials at 0 to 5 (im_start, im_end, the tool-call tags, <think>, </think>) and
        # byte b at 6 + b; the template writes the turn, then the assistant's prefix, which <think> doesn't follow
        (
            mimo_toy_text,
            [0, 123, 121, 107, 120, 16, 110, 111, 1, 0, 103, 121, 121, 111, 121, 122, 103, 116, 122, 16],
        ),
    ],
    ids=["v4-toy", "qwen-toy", "mimo-toy"],
)
def test_a_toy_tokenizes_one_user_turn_to_the_ids_worked_out_by_hand(text, expected):
    """A toy's prompt for "hi" is its specials and its bytes at the ids its layout gives; a tokenizer that added a
    special token, split a special, or shifted the bytes would hand the ring other ids."""
    assert text().prompt_ids(request([HI], [])) == tuple(expected)
