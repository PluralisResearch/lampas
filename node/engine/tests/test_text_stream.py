"""A session's committed tokens become text as they commit: reasoning until `</think>`, then the answer, a character
cut between deliveries held until it completes, the stop token never written, and an opener the model writes itself
written to neither part (DECODE-1).

The tokens are the toys', decoded by the chat text each plugin selects, so each delivery's text is worked out by hand
from its bytes. V4's byte-level tokenizer holds the end of sentence, the toy's stop id, at 1, `</think>` at 5 and byte
b at 7 + b; MiMo-V2's holds `<think>` at 4, `</think>` at 5 and byte b at 6 + b; Qwen's holds `</think>` at 4 and
byte b at 10 + b. Neither MiMo-V2's toy nor Qwen's has a stop id.
"""

import pytest

from pluralis.engine.coordinator.text_stream import Delta, TextStream
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.mimo_v2 import config as mimo_config
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin
from pluralis.engine.ports import ChatTextPort

# why: the V4 toy's ids for the bytes of "h", "i", "o", "k", and the two bytes of "é", C3 then A9
BYTE_H, BYTE_I, BYTE_O, BYTE_K, E_FIRST, E_SECOND = 111, 112, 118, 114, 202, 176
END_OF_THINKING, END_OF_SENTENCE = 5, 1
# why: the MiMo-V2 toy's ids for `<think>`, `</think>` and the bytes of "h", "i", "o", "k"
MIMO_THINK, MIMO_END_OF_THINKING, MIMO_H, MIMO_I, MIMO_O, MIMO_K = 4, 5, 110, 111, 117, 113
# why: the Qwen toy's ids for `</think>` and the bytes of "h", "i", "o", "k"
QWEN_END_OF_THINKING, QWEN_H, QWEN_I, QWEN_O, QWEN_K = 4, 114, 115, 121, 117


def stream() -> TextStream:
    """A stream over the chat text the V4 plugin selects for its toy, ending at the toy's end of sentence."""
    return TextStream(DeepSeekV4Plugin().chat_text("deepseek-v4-tiny"), stop_token_ids=TINY.eos_token_ids)


def delta(reasoning: str = "", content: str = "") -> Delta:
    return Delta(reasoning=reasoning, content=content)


def mimo_text() -> ChatTextPort:
    """The chat text the MiMo-V2 plugin selects for its toy."""
    return MiMoV2Plugin().chat_text(mimo_config.MIMO_V2_TINY_ID)


def qwen_text() -> ChatTextPort:
    """The chat text the Qwen plugin selects for its toy."""
    return Qwen35Plugin().chat_text("qwen3.8-tiny")


@pytest.mark.unit
@pytest.mark.assertion("DECODE-1")
@pytest.mark.parametrize(
    ("deliveries", "deltas", "finished"),
    [
        (
            [[BYTE_H, BYTE_I], [END_OF_THINKING], [BYTE_O, BYTE_K, END_OF_SENTENCE]],
            [delta("hi"), delta(), delta(content="ok")],
            delta(),
        ),
        ([[BYTE_H, BYTE_I, END_OF_THINKING, BYTE_O, BYTE_K]], [delta("hi", "ok")], delta()),
        ([[BYTE_H, E_FIRST], [E_SECOND, BYTE_I]], [delta("h"), delta("éi")], delta()),
        ([[END_OF_THINKING, BYTE_O, E_FIRST], [E_SECOND]], [delta(content="o"), delta(content="é")], delta()),
        ([[BYTE_H, E_FIRST]], [delta("h")], delta("\ufffd")),
        ([[END_OF_THINKING], [END_OF_THINKING]], [delta(), delta(content="</think>")], delta()),
    ],
    ids=[
        "the-reasoning-end-alone-in-a-delivery",
        "reasoning-and-answer-in-one-delivery",
        "a-character-cut-across-two-reasoning-deliveries",
        "a-character-cut-across-two-answer-deliveries",
        "a-finish-inside-a-cut-character",
        "a-second-reasoning-end-is-answer-text",
    ],
)
def test_each_delivery_writes_the_text_its_tokens_complete(deliveries, deltas, finished):
    """Each delivery adds exactly the text its tokens complete, in the part they belong to, and the finish writes what
    is still held. A stream that put the reasoning in the answer, wrote `</think>` or the end of sentence, split a
    character into two replacement characters or dropped a held one at the finish would show it here."""
    text = stream()
    assert ([text.push(tokens) for tokens in deliveries], text.finish()) == (deltas, finished)


@pytest.mark.unit
@pytest.mark.assertion("DECODE-1")
@pytest.mark.parametrize(
    ("chat", "deliveries", "deltas"),
    [
        (
            mimo_text,
            [[MIMO_THINK], [MIMO_H, MIMO_I], [MIMO_END_OF_THINKING, MIMO_O, MIMO_K]],
            [delta(), delta("hi"), delta(content="ok")],
        ),
        (mimo_text, [[MIMO_O, MIMO_K]], [delta(content="ok")]),
        (qwen_text, [[QWEN_H, QWEN_I, QWEN_END_OF_THINKING, QWEN_O, QWEN_K]], [delta("hi", "ok")]),
    ],
    ids=[
        "mimo-the-opener-then-reasoning-and-answer",
        "mimo-a-first-token-other-than-the-opener-starts-the-answer",
        "qwen-the-prompt-opens-the-reasoning",
    ],
)
def test_a_stream_starts_where_its_plugins_prompt_leaves_the_reasoning(chat, deliveries, deltas):
    """MiMo-V2's prompt ends at the assistant's prefix, so the model writes `<think>` before its reasoning: the opener
    goes to neither part, and a first token other than it starts the answer. Qwen's prompt ends in `<think>\\n`, so its
    first token is reasoning. A MiMo stream that started inside the reasoning would give the client reasoning that
    begins with `<think>`, stamp its first-token time on a chunk with no reasoning in it, and put an answer the model
    gave without reasoning into the reasoning; a Qwen stream that waited for an opener would put its reasoning in the
    answer."""
    text = TextStream(chat(), stop_token_ids=())
    assert ([text.push(tokens) for tokens in deliveries], text.finish()) == (deltas, delta())
