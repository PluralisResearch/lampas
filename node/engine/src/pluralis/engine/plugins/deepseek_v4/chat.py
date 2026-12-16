"""DeepSeek V4's chat text: DeepSeek's own prompt encoding, then the revision's tokenizer.

Precedent: DeepSeek's `encoding/encoding_dsv4.py` at revision 7872f01b of `deepseek-ai/DeepSeek-V4-Flash-0731` (MIT),
vendored byte for byte in `plugins/vendor/deepseek_v4/` (VENDOR-1), and vLLM's V4 adapter
(`vllm/tokenizers/deepseek_v4.py`), which maps an OpenAI request onto the same `encode_messages`. A request renders in
thinking mode with the encoding's own defaults: the low reasoning effort, which writes no prefix, and the reasoning of
turns before the last user turn dropped, except when the request has tools, when every turn keeps its reasoning.
Request tools go on the first message when it is the system prompt, else on an empty system prompt put first, as vLLM
does; the encoding merges tool results into the user turns and orders them by their calls. The contracts package lets
through only a request whose last message is a user's or a tool's, so the prompt ends in the assistant token and
`<think>`, and the first tokens are reasoning until `</think>`. A real configuration tokenizes with its checkpoint's
pinned tokenizer, a toy one with a byte-level tokenizer over its own vocabulary, V4's begin and end of sentence at ids
0 and 1 as in the real one, so the toy's stop id stays its end of sentence. Left out: the chat mode, the high and max
reasoning efforts, the `developer` and `latest_reminder` roles and DeepSeek's quick tasks, none of which a request can
name.
"""

import importlib
from collections.abc import Callable
from typing import Final, Protocol, cast

import msgspec

from pluralis.contracts.chat import ChatRequest, SystemMessage
from pluralis.engine.plugins.chat_text import TokenizerText

# why: DeepSeek's encoding, vendored byte for byte and imported by name, so no gate reads its source
ENCODING: Final = "pluralis.engine.plugins.vendor.deepseek_v4.encoding_dsv4"
THINKING: Final = "thinking"
# why: the prompt ends in `<think>`, so the model writes no opener of its own
REASONING_START: Final = None
REASONING_END: Final = "</think>"
# why: DeepSeek's special tokens spell U+FF5C, a fullwidth vertical line, and U+2581, the block that stands for a space
_BAR, _SPACE = "\uff5c", "\u2581"
# why: the special tokens V4's encoding writes, in the toy's id order; the begin and end of sentence take V4's ids
TOY_SPECIALS: Final = (
    f"<{_BAR}begin{_SPACE}of{_SPACE}sentence{_BAR}>",
    f"<{_BAR}end{_SPACE}of{_SPACE}sentence{_BAR}>",
    f"<{_BAR}User{_BAR}>",
    f"<{_BAR}Assistant{_BAR}>",
    "<think>",
    REASONING_END,
    f"{_BAR}DSML{_BAR}",
)


class _Encoding(Protocol):
    """The part of DeepSeek's encoding module the plugin calls."""

    encode_messages: Callable[..., str]


class V4ChatText:
    """DeepSeek V4's chat text over one configuration's tokenizer."""

    def __init__(self, tokens: TokenizerText) -> None:
        self._tokens = tokens
        self._encode = cast("_Encoding", importlib.import_module(ENCODING)).encode_messages

    @property
    def reasoning_start_id(self) -> int | None:
        """None, since the prompt opens the reasoning."""
        return self._tokens.reasoning_start_id

    @property
    def reasoning_end_id(self) -> int:
        """The id of `</think>`."""
        return self._tokens.reasoning_end_id

    def render(self, request: ChatRequest) -> str:
        """The prompt's text: the request's messages and tools encoded by DeepSeek's encoding in thinking mode."""
        return self._encode(_messages(request), thinking_mode=THINKING)

    def prompt_ids(self, request: ChatRequest) -> tuple[int, ...]:
        """The prompt's text, tokenized with no special token added."""
        return self._tokens.ids(self.render(request))

    def text(self, token_ids: list[int]) -> str:
        """The text of `token_ids`, special tokens kept."""
        return self._tokens.text(token_ids)


def _messages(request: ChatRequest) -> list[dict[str, object]]:
    """The request's messages as DeepSeek's encoding reads them, with the request's tools on the system prompt."""
    messages = [cast("dict[str, object]", msgspec.to_builtins(message)) for message in request.messages]
    if request.tools:
        if not isinstance(request.messages[0], SystemMessage):
            messages.insert(0, {"role": "system", "content": ""})
        messages[0]["tools"] = [msgspec.to_builtins(tool) for tool in request.tools]
    return messages
