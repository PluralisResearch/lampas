"""The benchmark driver's client of the coordinator's OpenAI endpoint, for `bench run --endpoint`: each workload line
sent as one chat request through openai-python's `AsyncOpenAI`, with no retries, streamed with its usage and the
endpoint's token ids (`pluralis.return_token_ids`).

Precedent: the previous harness's client (`v4ring/client.py`), which streamed each request from vLLM's OpenAI server
and timed every chunk as it arrived. The conversation is the line's `messages` and `tools`, or one user message of its
`prompt_text`, and the seed, the token limit, the temperature and the top-p are the in-process request's
(`bench.request_of`), so both paths serve the same request, and a greedy test ring's request names neither sampling
value. The stream's first chunk names the session and the prompt ids the endpoint rendered, which must equal the line's
`prompt_ids`, or the run stops naming the line (RENDER-2), since the rates would be measured on another prompt. Each
chunk's token ids are timed at its arrival, and the request's time to first token (`ttft_s`) runs from its submission
to the first chunk whose answer or reasoning text isn't empty, the benchmark's first content event. The finish is
written as the session's own reason, so the two paths' records read alike.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, cast

from openai import AsyncOpenAI, omit
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolUnionParam

from pluralis.cli.workload import WorkloadRequest
from pluralis.engine.coordinator.endpoint import FinishReason, Request
from pluralis.testing.ring import UnfinishedStreamError

_NS_PER_S: Final = 1e9
# why: OpenAI's finish reasons, written back as the session's own, which the in-process path records
FINISHED: Final = MappingProxyType({"length": FinishReason.MAX_TOKENS.value, "stop": FinishReason.STOP_TOKEN.value})


class NoConversationError(ValueError):
    """A workload line with neither messages nor prompt text, so no chat request can carry it."""

    def __init__(self, line: WorkloadRequest) -> None:
        super().__init__(f"{line.id}#{line.occurrence}: the line holds neither messages nor prompt_text")


class RenderMismatchError(RuntimeError):
    """A workload line whose prompt ids are not the ids the endpoint rendered its conversation to (RENDER-2)."""

    def __init__(self, line: WorkloadRequest, rendered: Sequence[int]) -> None:
        super().__init__(
            f"{line.id}#{line.occurrence}: the endpoint rendered {len(rendered)} prompt ids, other than the line's "
            f"{len(line.prompt_ids)}, so its rate would be measured on another prompt"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Streamed:
    """What the client read of one request: its session, its committed tokens and each token's arrival in seconds from
    the run's start, its finish as the session's reason, its submission in seconds from the run's start, and its time
    to first token from the submission, None when no chunk held text."""

    session_id: str
    tokens: tuple[int, ...]
    times_s: tuple[float, ...]
    finish: str
    submitted_s: float
    ttft_s: float | None = None


def conversation(line: WorkloadRequest) -> list[ChatCompletionMessageParam]:
    """The line's messages, or one user message of its prompt text."""
    if line.messages is not None:
        # why: the workload's messages are OpenAI's wire format, which the endpoint's decoder checks, not the client
        return cast("list[ChatCompletionMessageParam]", list(line.messages))
    if line.prompt_text is None:
        raise NoConversationError(line)
    return [{"role": "user", "content": line.prompt_text}]


async def streamed(
    client: AsyncOpenAI, model_id: str, line: WorkloadRequest, request: Request, start_ns: int
) -> Streamed:
    """Send `line` as `request` asks, stream it to its end and time it; `RenderMismatchError` at its first chunk when
    the endpoint rendered other prompt ids than the line's, and `UnfinishedStreamError` for a stream with no finish."""
    tools = cast("list[ChatCompletionToolUnionParam]", list(line.tools))
    submitted_s = (time.monotonic_ns() - start_ns) / _NS_PER_S
    stream = await client.chat.completions.create(
        model=model_id,
        messages=conversation(line),
        tools=tools or omit,
        seed=request.seed,
        max_tokens=request.max_new_tokens,
        temperature=omit if request.temperature is None else request.temperature,
        top_p=omit if request.top_p is None else request.top_p,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"pluralis": {"return_token_ids": True}},
    )
    session_id, finish, ttft_s = "", "", None
    tokens: list[int] = []
    times_s: list[float] = []
    async with stream:
        async for chunk in stream:
            # why: every time is a difference of seconds from the run's start, so a first text in the first token's
            # own chunk is exactly as late as that token
            arrived_s = (time.monotonic_ns() - start_ns) / _NS_PER_S
            data: dict[str, Any] = chunk.to_dict()
            extension: dict[str, Any] = data.get("pluralis", {})
            if "session_id" in extension:
                session_id = extension["session_id"]
                if tuple(extension["prompt_token_ids"]) != line.prompt_ids:
                    raise RenderMismatchError(line, extension["prompt_token_ids"])
            ids: list[int] = extension.get("token_ids", [])
            tokens.extend(ids)
            times_s.extend(arrived_s for _ in ids)
            for choice in chunk.choices:
                text = choice.delta.content or getattr(choice.delta, "reasoning_content", None)
                if ttft_s is None and text:
                    ttft_s = arrived_s - submitted_s
                if choice.finish_reason is not None:
                    finish = FINISHED[choice.finish_reason]
    if not finish:
        raise UnfinishedStreamError(session_id)
    return Streamed(
        session_id=session_id,
        tokens=tuple(tokens),
        times_s=tuple(times_s),
        finish=finish,
        submitted_s=submitted_s,
        ttft_s=ttft_s,
    )
