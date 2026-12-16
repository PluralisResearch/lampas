"""The OpenAI chat completions response the coordinator's endpoint writes: a whole completion, a stream's chunks and
an error body, each with this endpoint's extension, the `pluralis` object.

Precedent: OpenAI's API reference for the chat completion object, the chat completion chunk object and the error
object, which define every field here but the extension, and vLLM's `ChatCompletionResponse` and
`ChatCompletionStreamResponse` (`vllm/entrypoints/openai/protocol.py`), whose `return_token_ids` extension adds a
prompt's and a completion's token ids. The extension is version `chat.EXTENSION_VERSION`, named by the company root
wherever a client reads it (`Pluralis-Version` in the headers, a `pluralis` object in the body), and its field names
are glossary terms: `session_id`, the session the coordinator's records name; a chunk's `offset`
and `token_count`, where its committed tokens start among the session's and how many it carries; and, when the request
asked, `prompt_token_ids` and `token_ids`. A chunk's delta holds only what it adds, so an absent field adds nothing,
and the fields OpenAI writes as null (`finish_reason`, `logprobs`) are written as null. The answer's text is
`content` and the reasoning before it `reasoning_content`, DeepSeek's API's name, which vLLM uses too. These structs
are OpenAI's wire format, not canonical documents, so their JSON Schemas are generated and drift-checked
(`schemas.PROTOCOLS`) and they have no goldens.
"""

from typing import Literal

import msgspec


class _Written(msgspec.Struct, frozen=True, kw_only=True):
    """The base of every response struct: immutable and keyword-only."""


class ResponseMessage(_Written, frozen=True, omit_defaults=True):
    """A whole completion's assistant message: the answer, and the reasoning before it when there was any."""

    role: Literal["assistant"]
    content: str
    reasoning_content: str | None = None


class Usage(_Written, frozen=True):
    """The prompt's tokens and the committed tokens, the stop token included, as the rate counts them."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class Choice(_Written, frozen=True):
    """A whole completion's one choice."""

    index: int
    message: ResponseMessage
    finish_reason: Literal["stop", "length"]
    logprobs: None


class CompletionExtension(_Written, frozen=True, omit_defaults=True):
    """A whole completion's extension: its session, and its token ids when the request asked for them."""

    session_id: str
    prompt_token_ids: tuple[int, ...] | None = None
    token_ids: tuple[int, ...] | None = None


class ChatCompletion(_Written, frozen=True):
    """A whole chat completion."""

    id: str
    object: Literal["chat.completion"]
    created: int
    model: str
    choices: tuple[Choice, ...]
    usage: Usage
    pluralis: CompletionExtension


class Delta(_Written, frozen=True, omit_defaults=True):
    """What one chunk adds: the role, on the first chunk alone, the answer's text and the reasoning's text."""

    role: Literal["assistant"] | None = None
    content: str | None = None
    reasoning_content: str | None = None


class ChunkChoice(_Written, frozen=True):
    """A chunk's one choice: its delta, and the finish reason on the last."""

    index: int
    delta: Delta
    finish_reason: Literal["stop", "length"] | None
    logprobs: None


class ChunkExtension(_Written, frozen=True, omit_defaults=True):
    """A chunk's extension: the session on the first chunk, with the prompt's ids when asked; the offset and count of
    a delivery's committed tokens on each delivery's chunk, with their ids when asked."""

    session_id: str | None = None
    prompt_token_ids: tuple[int, ...] | None = None
    offset: int | None = None
    token_count: int | None = None
    token_ids: tuple[int, ...] | None = None


class ChatCompletionChunk(_Written, frozen=True, omit_defaults=True):
    """One server-sent event of a streamed completion; the usage chunk, last before the end, has no choice."""

    id: str
    object: Literal["chat.completion.chunk"]
    created: int
    model: str
    choices: tuple[ChunkChoice, ...]
    pluralis: ChunkExtension
    usage: Usage | None = None


class ErrorDetail(_Written, frozen=True):
    """Why a request failed: a message for a person, OpenAI's error type, the field at fault when one is, and the
    refusal's code."""

    message: str
    type: Literal["invalid_request_error", "server_error"]
    param: str | None
    code: str


class ErrorBody(_Written, frozen=True):
    """An error answer, alone as a body or as a stream's last event."""

    error: ErrorDetail
