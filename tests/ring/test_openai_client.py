"""openai-python against the coordinator's OpenAI endpoint on the tiny V4's and the tiny Qwen's one-process rings
(OPENAI-2).

openai-python 3.35.1, the client most callers use, streams and answers whole with no retries. It builds its objects
without validating them, so a field the endpoint misnamed or left out would reach a caller as a missing attribute, not
an error; each chunk and body is therefore held, as the client parsed it (`to_dict`), to OpenAI's shape written out
here from the API reference for the chat completion and chunk objects, with the endpoint's `pluralis` extension. The
tokens are checked against the one-process ring without the endpoint, sent the same prompt ids and seed in process.
Nothing of ours is faked.
"""

import asyncio
from dataclasses import dataclass
from typing import Any, Final

import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionUserMessageParam

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, QWEN_TINY, RingModel
from pluralis.contracts.profile import ExecutionProfile
from pluralis.engine.coordinator.endpoint import FinishReason, Request
from pluralis.engine.plugins.deepseek_v4.config import TINY as V4_TINY
from pluralis.engine.plugins.qwen3_5.config import CHUNK_TILE
from pluralis.engine.plugins.qwen3_5.config import TINY as QWEN_TINY_CONFIG
from pluralis.testing.manifests import profile
from pluralis.testing.ring import Outcome, Ring, one_process_ring, outcome

SEED: Final = 33
LIMIT: Final = 12
HI: Final[ChatCompletionUserMessageParam] = {"role": "user", "content": "hi"}
FINISH: Final = {FinishReason.MAX_TOKENS: "length", FinishReason.STOP_TOKEN: "stop"}


@dataclass(frozen=True)
class Maybe:
    """A key a body may leave out; where present, its value has `shape`."""

    shape: object


@dataclass(frozen=True)
class Each:
    """A list of any length, the empty one among them, whose every item has `shape`."""

    shape: object


def fits(value: object, shape: object) -> bool:
    """Whether `value` has `shape`: a type is an instance of it, a dict holds every key its shape requires and no key
    its shape lacks, each value fitting, a list holds exactly its shape's items in order, each fitting, `Each` any
    number of fitting items, and anything else is equal."""
    if isinstance(shape, Maybe):
        return fits(value, shape.shape)
    if isinstance(shape, Each):
        return isinstance(value, list) and all(fits(item, shape.shape) for item in value)
    if isinstance(shape, type):
        return isinstance(value, shape) and not isinstance(value, bool)
    if isinstance(shape, dict):
        required = {key for key, kind in shape.items() if not isinstance(kind, Maybe)}
        keys = value.keys() if isinstance(value, dict) else set()
        return (
            isinstance(value, dict)
            and required <= keys <= shape.keys()
            and all(fits(value[k], shape[k]) for k in keys)
        )
    if isinstance(shape, list):
        return (
            isinstance(value, list)
            and len(value) == len(shape)
            and all(fits(item, kind) for item, kind in zip(value, shape, strict=True))
        )
    return value == shape


def chunk(choices: object, pluralis: object, **more: object) -> dict[str, object]:
    """A chat completion chunk of the model, OpenAI's fields, the extension and `more`."""
    head = {"id": str, "object": "chat.completion.chunk", "created": int, "model": str}
    return head | {"choices": choices, "pluralis": pluralis} | more


def choice(delta: object, finish: object = None) -> list[object]:
    return [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}]


TEXT: Final = {"content": Maybe(str), "reasoning_content": Maybe(str)}
USAGE: Final = {"prompt_tokens": int, "completion_tokens": int, "total_tokens": int}
ROLE_CHUNK: Final = chunk(
    choice({"role": "assistant", "content": ""}), {"session_id": str, "prompt_token_ids": Each(int)}
)
TEXT_CHUNK: Final = chunk(
    choice(TEXT), {"offset": Maybe(int), "token_count": Maybe(int), "token_ids": Maybe(Each(int))}
)
USAGE_CHUNK: Final = chunk([], {}, usage=USAGE)


def finish_chunk(finish: str) -> dict[str, object]:
    return chunk(choice({}, finish), {})


def completion(finish: str) -> dict[str, object]:
    """A whole chat completion that ended with `finish`, its token ids asked for."""
    message = {"role": "assistant", "content": str, "reasoning_content": Maybe(str)}
    return {
        "id": str,
        "object": "chat.completion",
        "created": int,
        "model": str,
        "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": None}],
        "usage": USAGE,
        "pluralis": {"session_id": str, "prompt_token_ids": Each(int), "token_ids": Each(int)},
    }


async def ask(ring: Ring, model_id: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One request streamed with its usage and token ids, then the same request answered whole, each as openai-python
    parsed it."""
    extension = {"pluralis": {"return_token_ids": True}}
    async with ring, AsyncOpenAI(base_url=ring.api_url, api_key="unused", max_retries=0) as client:
        stream = await client.chat.completions.create(
            model=model_id,
            messages=[HI],
            seed=SEED,
            max_tokens=LIMIT,
            stream=True,
            stream_options={"include_usage": True},
            extra_body=extension,
        )
        chunks = [part.to_dict() async for part in stream]
        whole = await client.chat.completions.create(
            model=model_id, messages=[HI], seed=SEED, max_tokens=LIMIT, extra_body=extension
        )
    return chunks, whole.to_dict()


async def alone(ring: Ring, request: Request) -> Outcome:
    async with ring:
        return await outcome(ring.endpoint.submit(request))


@pytest.mark.slow
@pytest.mark.assertion("OPENAI-2")
@pytest.mark.parametrize(
    ("model", "execution", "stop_token_ids"),
    [
        (DEEPSEEK_V4_TINY, profile(), V4_TINY.eos_token_ids),
        # why: Qwen's prefill chunk is a multiple of its chunk form's tile
        (QWEN_TINY, profile(prefill_chunk_positions=CHUNK_TILE), QWEN_TINY_CONFIG.eos_token_ids),
    ],
    ids=["v4", "qwen"],
)
def test_openai_python_streams_and_answers_whole_what_the_in_process_ring_commits(
    tmp_path, model: RingModel, execution: ExecutionProfile, stop_token_ids: tuple[int, ...]
):
    """The client parses the stream into the role chunk, text chunks, the finish and the usage, and the whole answer,
    each in OpenAI's shape with the extension, and both carry the in-process ring's ids for the same prompt ids and
    seed. A misnamed or missing field, an event the client can't parse, or a stream that ends without the finish or
    the usage would show here, on either model's chat text."""
    chunks, whole = asyncio.run(
        ask(one_process_ring(execution, tmp_path / "api", model=model, api=True), model.model_id)
    )
    prompt = tuple(whole["pluralis"]["prompt_token_ids"])
    request = Request(prompt=prompt, max_new_tokens=LIMIT, stop_token_ids=stop_token_ids, seed=SEED)
    committed = asyncio.run(alone(one_process_ring(execution, tmp_path / "reference", model=model), request))
    finish = FINISH[committed.reason]
    role, *texts, finished, usage = chunks
    streamed = [token for text in texts for token in text["pluralis"].get("token_ids", [])]
    assert fits(role, ROLE_CHUNK)
    assert [text for text in texts if not fits(text, TEXT_CHUNK)] == []
    assert fits(finished, finish_chunk(finish))
    assert fits(usage, USAGE_CHUNK)
    assert fits(whole, completion(finish))
    assert streamed == whole["pluralis"]["token_ids"] == list(committed.tokens)
