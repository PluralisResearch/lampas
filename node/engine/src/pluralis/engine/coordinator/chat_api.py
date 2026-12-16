"""The coordinator's OpenAI-compatible endpoint: chat completions over HTTP on the coordinator's machine, the network
adapter of `coordinator.endpoint`, served by `coordinator.http`.

Precedent: vLLM's OpenAI server (`vllm/entrypoints/openai/api_server.py` and `serving_chat.py`), which renders a
request with the model's chat template, submits it, writes each step's new tokens as one server-sent event (SSE) or
gathers the whole answer, and aborts the request when its client disconnects. FastAPI serves it there; Starlette serves
it here, so the contracts' msgspec structs stay the one validation path, where FastAPI would add pydantic's.

One route, `POST /v1/chat/completions`. A request goes through these steps in order, and each refusal is an OpenAI
error body with its code, its status and the field at fault: the server's connection bounds, a loopback `Host`, no
`Origin`, a JSON body of at most 1 MiB sent within `API_BODY_TIMEOUT_S`, the contracts' decoder, the ring's model, the
idempotency key, the member's one slot, the rendering on a worker thread, and the endpoint's own checks
(`Endpoint.check`). Only then does a stream flush its headers, which Starlette sends before the body's first step, and
admit the request, which issues its first plan, so no refusal follows a 200 but the coordinator's own stop. A whole
answer is admitted at once and waits for its end, its status the outcome's. Each delivery, one round's commit, becomes
one chunk with its text (`TextStream`), its offset and count, and its token ids when asked; an SSE comment goes out
whenever `API_KEEPALIVE_S` pass with nothing sent. A client's disconnect cancels its session: Starlette cancels the
stream when its client goes, and a whole answer watches for the disconnect while it waits.

The endpoint serves one member, the machine its socket's loopback address is on, and one request per member, which
bounds the coordinator's queue of admitted requests, so another request in flight gets 429; no key is checked, ring
access staying membership, so any process on the machine is that member. The idempotency key of an admitted request is
kept, the newest `API_IDEMPOTENCY_KEYS`, and a request that repeats it gets 409 and starts nothing. Each refusal of its
own is recorded as `api.request.refused` with its code and status, never the request's text; the endpoint's checks
record theirs as `session.request.refused`. Left out: the estimate, its 503 with Retry-After and the long-wait profile,
which come with a bound on how long a queued request may wait; bearer keys; tool-call parsing; and the prefix hash,
acknowledgements and resume token of a resumable stream.
"""

import asyncio
import secrets
import socket
from collections import OrderedDict
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final, Literal

import msgspec
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from starlette.requests import Request as HttpRequest
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from pluralis.contracts.chat import (
    EXTENSION_VERSION,
    MAX_CHAT_REQUEST_BYTES,
    ChatFault,
    ChatRefusedError,
    ChatRequest,
    decode_chat_request,
)
from pluralis.contracts.chat_response import (
    ChatCompletion,
    ChatCompletionChunk,
    Choice,
    ChunkChoice,
    ChunkExtension,
    CompletionExtension,
    Delta,
    ErrorBody,
    ErrorDetail,
    ResponseMessage,
    Usage,
)
from pluralis.engine.config import API_BODY_TIMEOUT_S, API_IDEMPOTENCY_KEYS, API_KEEPALIVE_S
from pluralis.engine.coordinator.endpoint import (
    CoordinatorStoppedError,
    Delivered,
    Endpoint,
    Finished,
    FinishReason,
    RefusalReason,
    Request,
    RequestRefused,
    SessionHandle,
)
from pluralis.engine.coordinator.http import serve_app
from pluralis.engine.coordinator.text_stream import TextStream
from pluralis.engine.ports import ChatTextPort, ClockPort, PromptRefusedError
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import Sink

ROUTE: Final = "/v1/chat/completions"
# why: the names a loopback socket's Host header may give, with any port; any other name is a page that rebound a
# domain of its own to this address
LOOPBACK_HOSTS: Final = frozenset({"127.0.0.1", "localhost", "[::1]"})
# why: an idempotency key is 1 to 255 printable ASCII characters, space to tilde, the length a client's UUID or hash
# takes many times
_KEY_LENGTH: Final = range(1, 256)
_SSE_DONE: Final = b"data: [DONE]\n\n"
_SSE_KEEPALIVE: Final = b": keep-alive\n\n"
type _FinishName = Literal["stop", "length"]
# invariant: only this endpoint cancels a session, once its response is over, so a response reads a stop token or the
# token limit alone; a cancel read here is a defect, and its KeyError reaches the fatal channel
_FINISH: Final[Mapping[FinishReason, _FinishName]] = MappingProxyType(
    {FinishReason.STOP_TOKEN: "stop", FinishReason.MAX_TOKENS: "length"}
)
_HEADERS: Final = MappingProxyType({"pluralis-version": str(EXTENSION_VERSION)})
_STREAM_HEADERS: Final = MappingProxyType(_HEADERS | {"cache-control": "no-cache"})


class ApiFault(StrEnum):
    """Why the endpoint refused a request before the coordinator's own checks."""

    INVALID_HOST = "invalid_host"
    ORIGIN_REFUSED = "origin_refused"
    UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
    REQUEST_TIMEOUT = "request_timeout"
    MODEL_NOT_FOUND = "model_not_found"
    IDEMPOTENCY_KEY_INVALID = "idempotency_key_invalid"
    IDEMPOTENCY_KEY_REUSED = "idempotency_key_reused"
    REQUEST_IN_FLIGHT = "request_in_flight"
    PROMPT_NOT_RENDERABLE = "prompt_not_renderable"
    NOT_FOUND = "not_found"
    METHOD_NOT_ALLOWED = "method_not_allowed"


class _Refused(Exception):
    """A refusal the route answers as an OpenAI error body: its status, code, message and the field at fault."""

    def __init__(self, status: int, code: str, message: str, param: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.param = param


@dataclass(slots=True)
class _Exchange:
    """One request's hold on the member's slot: its session once admitted, whether the session ended, and whether the
    slot is still held."""

    handle: SessionHandle | None = None
    ended: bool = False
    holding: bool = True


def _error(status: int, code: str, message: str, param: str | None = None) -> Response:
    """An OpenAI error body with its status."""
    kind = "server_error" if status >= 500 else "invalid_request_error"  # noqa: PLR2004  # why: HTTP's server range
    body = ErrorBody(error=ErrorDetail(message=message, type=kind, param=param, code=code))
    return Response(msgspec.json.encode(body), status_code=status, media_type="application/json", headers=_HEADERS)


def _sse(value: msgspec.Struct) -> bytes:
    """One server-sent event holding `value`."""
    return b"data: " + msgspec.json.encode(value) + b"\n\n"


def _error_event(code: str, message: str) -> bytes:
    """A stream's last event when the coordinator stops first: an OpenAI error body, and no `[DONE]` after it."""
    return _sse(ErrorBody(error=ErrorDetail(message=message, type="server_error", param=None, code=code)))


class ChatApi:
    """The OpenAI chat completions endpoint of one coordinator, over its `Endpoint` and its model's chat text, served
    on the loopback socket `sock`."""

    def __init__(
        self,
        endpoint: Endpoint,
        chat: ChatTextPort,
        *,
        model_id: str,
        clock: ClockPort,
        sink: Sink,
        sock: socket.socket,
    ) -> None:
        self._endpoint = endpoint
        self._chat = chat
        self._model_id = model_id
        self._clock = clock
        self._sink = sink
        self._sock = sock
        self._stop_token_ids = endpoint.spec.eos_token_ids
        self._holder: _Exchange | None = None
        self._keys: OrderedDict[str, None] = OrderedDict()
        self._app = Starlette(
            routes=[Route(ROUTE, self._completions, methods=["POST"])],
            exception_handlers={HTTPException: self._http_error},
        )
        # why: Starlette answers the route with a trailing slash by a redirect of its own; that path is another one,
        # answered 404 as an OpenAI error body
        self._app.router.redirect_slashes = False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """The ASGI app."""
        await self._app(scope, receive, send)

    async def serve(self, stop: asyncio.Event) -> None:
        """Serve on the socket until `stop` is set; an exception the endpoint failed to name ends the serving and
        fails the caller (`http.serve_app`)."""
        await serve_app(self, self._sock, stop, self._sink)

    def _refuse(self, status: int, code: str, message: str, param: str | None = None) -> Response:
        """A refusal of the endpoint's own: its event, with no text of the request's, and its error body."""
        self._sink.emit(EventName.API_REQUEST_REFUSED, code=code, status_code=status)
        return _error(status, code, message, param)

    async def _http_error(self, request: HttpRequest, error: Exception) -> Response:
        """Starlette's 404 and 405 as OpenAI error bodies."""
        del request
        status = error.status_code if isinstance(error, HTTPException) else 500
        code = ApiFault.NOT_FOUND if status == 404 else ApiFault.METHOD_NOT_ALLOWED  # noqa: PLR2004  # why: HTTP's
        return self._refuse(status, code.value, f"only POST {ROUTE} is served")

    async def _completions(self, request: HttpRequest) -> Response:
        """One chat completions request, refused by name, streamed or answered whole."""
        # boundary: each named refusal becomes its error body; a client that went before its body arrived gets
        # nothing, since no response can reach it
        try:
            return await self._answer(request)
        except _Refused as refused:
            return self._refuse(refused.status, refused.code, str(refused), refused.param)
        except ChatRefusedError as refused:
            status = 413 if refused.fault is ChatFault.TOO_LARGE else 400
            return self._refuse(status, refused.fault.value, str(refused), refused.param)
        except PromptRefusedError as error:
            return self._refuse(400, ApiFault.PROMPT_NOT_RENDERABLE.value, str(error), "messages")
        except RequestRefused as refused:
            # why: the endpoint recorded this refusal itself, as session.request.refused
            status = 503 if refused.reason is RefusalReason.COORDINATOR_STOPPED else 400
            return _error(status, refused.reason.value, str(refused))
        except ClientDisconnect:
            return Response(status_code=499, headers=_HEADERS)

    async def _answer(self, request: HttpRequest) -> Response:
        """The module's steps in order, then the stream or the whole answer; the slot is freed at once unless a
        stream holds it, which frees it once its response is over."""
        chat = decode_chat_request(await self._body(request))
        if chat.model != self._model_id:
            raise _Refused(404, ApiFault.MODEL_NOT_FOUND, f"the ring serves {self._model_id}", "model")
        key = self._key(request)
        exchange = self._take_slot()
        streaming = False
        try:
            engine_request = await self._engine_request(chat)
            self._endpoint.check(engine_request)
            if key is not None:
                self._remember(key)
            if not chat.stream:
                return await self._whole(request, chat, engine_request, exchange)
            streaming = True
            return StreamingResponse(
                self._stream(chat, engine_request, exchange),
                media_type="text/event-stream",
                headers=_STREAM_HEADERS,
                background=BackgroundTask(self._closed, exchange),
            )
        finally:
            if not streaming:
                self._close(exchange)

    async def _body(self, request: HttpRequest) -> bytes:
        """The request's body once its headers pass, at most `MAX_CHAT_REQUEST_BYTES` within `API_BODY_TIMEOUT_S`."""
        headers = request.headers
        host = headers.get("host", "")
        name = host[: host.index("]") + 1] if host.startswith("[") and "]" in host else host.rpartition(":")[0] or host
        if name not in LOOPBACK_HOSTS:
            raise _Refused(400, ApiFault.INVALID_HOST, "the endpoint answers a loopback Host alone", "Host")
        if "origin" in headers:
            raise _Refused(403, ApiFault.ORIGIN_REFUSED, "the endpoint answers no browser page", "Origin")
        if headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
            raise _Refused(415, ApiFault.UNSUPPORTED_MEDIA_TYPE, "the body is application/json", "Content-Type")
        too_large = f"the body passes {MAX_CHAT_REQUEST_BYTES} bytes"
        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_CHAT_REQUEST_BYTES:
            raise _Refused(413, ChatFault.TOO_LARGE, too_large)
        parts: list[bytes] = []
        size = 0
        try:
            async with asyncio.timeout(API_BODY_TIMEOUT_S.value):
                async for part in request.stream():
                    size += len(part)
                    if size > MAX_CHAT_REQUEST_BYTES:
                        raise _Refused(413, ChatFault.TOO_LARGE, too_large)
                    parts.append(part)
        except TimeoutError as error:
            detail = f"the body didn't arrive within {API_BODY_TIMEOUT_S.value:.0f} s"
            raise _Refused(408, ApiFault.REQUEST_TIMEOUT, detail) from error
        return b"".join(parts)

    def _key(self, request: HttpRequest) -> str | None:
        """The request's idempotency key, refused when malformed or when an admitted request gave it."""
        key = request.headers.get("idempotency-key")
        if key is None:
            return None
        if len(key) not in _KEY_LENGTH or not all(" " <= char <= "~" for char in key):
            detail = "an idempotency key is 1 to 255 printable ASCII characters"
            raise _Refused(400, ApiFault.IDEMPOTENCY_KEY_INVALID, detail, "Idempotency-Key")
        if key in self._keys:
            detail = "a request with this idempotency key was admitted; this one starts nothing"
            raise _Refused(409, ApiFault.IDEMPOTENCY_KEY_REUSED, detail, "Idempotency-Key")
        return key

    def _remember(self, key: str) -> None:
        self._keys[key] = None
        while len(self._keys) > API_IDEMPOTENCY_KEYS.value:
            self._keys.popitem(last=False)

    def _take_slot(self) -> _Exchange:
        """The member's one slot, or 429 while another request holds it."""
        if self._holder is not None:
            raise _Refused(429, ApiFault.REQUEST_IN_FLIGHT, "the member has a request in flight")
        self._holder = _Exchange()
        return self._holder

    def _close(self, exchange: _Exchange) -> None:
        """End an exchange however it ended: cancel its session if it is still running, and free the slot."""
        if exchange.handle is not None and not exchange.ended:
            exchange.ended = True
            self._endpoint.cancel(exchange.handle.session.session_id)
        if exchange.holding:
            exchange.holding = False
            self._holder = None

    async def _closed(self, exchange: _Exchange) -> None:
        """`_close` as a stream's background task, on the coordinator's loop, where the endpoint is called."""
        self._close(exchange)

    async def _engine_request(self, chat: ChatRequest) -> Request:
        """The endpoint's request for `chat`: its prompt rendered and tokenized on a worker thread, its limit or the
        room left, the model's stop ids, its sampling, and whether it is agentic."""
        prompt = await asyncio.to_thread(self._chat.prompt_ids, chat)
        limit = chat.token_limit
        return Request(
            prompt=prompt,
            max_new_tokens=max(self._endpoint.room(len(prompt)), 1) if limit is None else limit,
            stop_token_ids=self._stop_token_ids,
            seed=chat.seed,
            temperature=chat.temperature,
            top_p=chat.top_p,
            agentic=chat.agentic,
        )

    def _identity(self) -> tuple[str, int]:
        return f"chatcmpl-{secrets.token_hex(12)}", int(self._clock.wall().timestamp())

    def _text(self) -> TextStream:
        return TextStream(self._chat, stop_token_ids=self._stop_token_ids)

    async def _stream(self, chat: ChatRequest, engine_request: Request, exchange: _Exchange) -> AsyncIterator[bytes]:
        """The stream's events: the role chunk once admitted, a chunk per delivery, the finish, the usage when asked,
        then `[DONE]`; an error event and no `[DONE]` when the coordinator stops first."""
        ident, created = self._identity()

        def chunk(delta: Delta, extension: ChunkExtension, finish: _FinishName | None = None) -> bytes:
            choice = ChunkChoice(index=0, delta=delta, finish_reason=finish, logprobs=None)
            return _sse(
                ChatCompletionChunk(
                    id=ident,
                    object="chat.completion.chunk",
                    created=created,
                    model=self._model_id,
                    choices=(choice,),
                    pluralis=extension,
                )
            )

        asked = chat.pluralis.return_token_ids
        prompt = engine_request.prompt
        try:
            handle = self._endpoint.submit(engine_request)
        except RequestRefused as refused:
            # why: only the coordinator's stop refuses a request whose checks passed; the endpoint recorded it
            yield _error_event(refused.reason.value, str(refused))
            return
        exchange.handle = handle
        session = ChunkExtension(session_id=handle.session.session_id, prompt_token_ids=prompt if asked else None)
        yield chunk(Delta(role="assistant", content=""), session)
        text = self._text()
        committed = 0
        # why: each pass takes one delivery, the end, or one keep-alive tick; the session's token limit bounds the
        # deliveries, and a ring that stops ends the stream with the coordinator's stop
        while True:
            try:
                event = await asyncio.wait_for(handle.next(), API_KEEPALIVE_S.value)
            except TimeoutError:
                yield _SSE_KEEPALIVE
                continue
            except CoordinatorStoppedError as stopped:
                exchange.ended = True
                yield _error_event(RefusalReason.COORDINATOR_STOPPED.value, str(stopped))
                return
            match event:
                case Delivered(offset=offset, token_ids=tokens):
                    committed += len(tokens)
                    piece = text.push(tokens)
                    added = Delta(content=piece.content or None, reasoning_content=piece.reasoning or None)
                    ids = tokens if asked else None
                    yield chunk(added, ChunkExtension(offset=offset, token_count=len(tokens), token_ids=ids))
                case Finished(reason=reason):
                    exchange.ended = True
                    tail = text.finish()
                    if tail.content or tail.reasoning:
                        held = Delta(content=tail.content or None, reasoning_content=tail.reasoning or None)
                        yield chunk(held, ChunkExtension())
                    yield chunk(Delta(), ChunkExtension(), _FINISH[reason])
                    if chat.stream_options is not None and chat.stream_options.include_usage:
                        usage = Usage(
                            prompt_tokens=len(prompt),
                            completion_tokens=committed,
                            total_tokens=len(prompt) + committed,
                        )
                        last = ChatCompletionChunk(
                            id=ident,
                            object="chat.completion.chunk",
                            created=created,
                            model=self._model_id,
                            choices=(),
                            pluralis=ChunkExtension(),
                            usage=usage,
                        )
                        yield _sse(last)
                    yield _SSE_DONE
                    return

    async def _whole(
        self, request: HttpRequest, chat: ChatRequest, engine_request: Request, exchange: _Exchange
    ) -> Response:
        """The whole answer once the session ends; 503 when the coordinator stops first, and nothing when the client
        goes."""
        handle = self._endpoint.submit(engine_request)
        exchange.handle = handle
        collecting = asyncio.create_task(_collect(handle))
        watching = asyncio.create_task(_disconnected(request))
        # why: neither task outlives the answer, however the wait ends
        try:
            await asyncio.wait((collecting, watching), return_when=asyncio.FIRST_COMPLETED)
        finally:
            watching.cancel()
            collecting.cancel()
        if not collecting.done():
            return Response(status_code=499, headers=_HEADERS)
        exchange.ended = True
        if isinstance(collecting.exception(), CoordinatorStoppedError):
            detail = "the coordinator stopped before the session ended"
            return _error(503, RefusalReason.COORDINATOR_STOPPED.value, detail)
        ids, reason = collecting.result()
        return self._completion(chat, engine_request, handle.session.session_id, ids, reason)

    def _completion(
        self, chat: ChatRequest, engine_request: Request, session_id: str, ids: list[int], reason: FinishReason
    ) -> Response:
        """A whole completion: the text of `ids`, its finish, its usage, and its token ids when asked."""
        text = self._text()
        written, tail = text.push(ids), text.finish()
        reasoning = written.reasoning + tail.reasoning
        message = ResponseMessage(
            role="assistant", content=written.content + tail.content, reasoning_content=reasoning or None
        )
        ident, created = self._identity()
        prompt = engine_request.prompt
        asked = chat.pluralis.return_token_ids
        extension = CompletionExtension(
            session_id=session_id, prompt_token_ids=prompt if asked else None, token_ids=tuple(ids) if asked else None
        )
        body = ChatCompletion(
            id=ident,
            object="chat.completion",
            created=created,
            model=self._model_id,
            choices=(Choice(index=0, message=message, finish_reason=_FINISH[reason], logprobs=None),),
            usage=Usage(prompt_tokens=len(prompt), completion_tokens=len(ids), total_tokens=len(prompt) + len(ids)),
            pluralis=extension,
        )
        return Response(msgspec.json.encode(body), media_type="application/json", headers=_HEADERS)


async def _collect(handle: SessionHandle) -> tuple[list[int], FinishReason]:
    """Every committed token of the session, and why it ended."""
    ids: list[int] = []
    while True:
        event = await handle.next()
        if isinstance(event, Finished):
            return ids, event.reason
        ids.extend(event.token_ids)


async def _disconnected(request: HttpRequest) -> None:
    """Return once the client has disconnected; the body is read already, so the next message is the disconnect."""
    while (await request.receive())["type"] != "http.disconnect":
        continue
