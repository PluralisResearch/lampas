"""One turn of `up`'s chat, a client of the ring's OpenAI endpoint as any other program on this machine is: one POST
of the conversation to `<endpoint>/chat/completions` over the standard library's `http.client`, streamed with its
usage and the endpoint's token ids (`pluralis.return_token_ids`, for the prompt's token count before its first token),
with no sampling setting, so the model card's apply (`coordinator.endpoint`). A reply runs to the smaller of
REPLY_TOKENS and the endpoint's room: the request names that limit while the context surely holds it (`reply_limit`),
and otherwise the turn stops the reply itself once it reaches the limit (`Turn`). A `Conversation` holds the turns the
chat sends and the context they fill, and says why a reply ended at its limit.

The endpoint serves this machine one request at a time, since every client here reaches it through the one tunnel as
one member, and refuses another with 429 `request_in_flight` (`coordinator.chat_api`). A turn waits that out, asking
again every BUSY_LOOK_S, so the chat queues behind the other clients' requests. Each chunk that carries a delivery, one
round's committed tokens (its `token_count`), is timed as it arrives (`metrics.Delivery`), so a reply's rate is the
benchmark's: its committed tokens after the first delivery over the seconds from the first delivery to the last
(`metrics.interval_rate`), and its E[C] is the tokens after the first delivery over the deliveries after it.

A turn's events come to the caller as they happen (`Event`). `Turn.cancel`, from any thread, ends the turn: the wait
ends and the connection's socket is shut, which the endpoint takes as its client going, so it cancels the session and
the ring is free for the next request.

Precedent: the openai package's `Stream`, which reads the server-sent events line by line and ends at `[DONE]`, and
the benchmark driver's client (`pluralis.testing.bench_client`), which times each chunk's tokens as it arrives. Left
out: tools, which the chat never offers the model, and resuming a stream the link cut.
"""

import contextlib
import http.client
import socket
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal
from urllib.parse import urlsplit

import msgspec

from pluralis.cli import models
from pluralis.cli.metrics import Delivery
from pluralis.contracts.chat_response import ChatCompletionChunk, ErrorBody, ErrorDetail, Usage

CHAT_PATH: Final = "/chat/completions"
# units: seconds a read of the stream waits for its next line: three of the endpoint's 10 s keep-alives, so a tunnel
# that died ends the turn, and a reply waiting its turn on a busy ring doesn't
READ_TIMEOUT_S: Final = 30.0
# units: seconds between the asks of a turn that another client's request is ahead of
BUSY_LOOK_S: Final = 0.5
# units: bytes a prompt id takes in the first chunk's list: up to six digits, every vocabulary a model holds being
# under a million ids, and its comma
_ID_BYTES: Final = 7
# units: bytes. The longest line of the stream read: the first chunk holds the prompt's ids, as many as the longest
# context a model holds, 1.8 MB at 262,144, with 64 KiB for the chunk's other fields; an error body is a few hundred
MAX_LINE_BYTES: Final = _ID_BYTES * max(model.max_positions for model in models.table().models.values()) + 2**16
# why: the endpoint's code for a request refused while another of this machine's holds its one slot
BUSY: Final = "request_in_flight"
# why: the finish of a reply its token limit cut, OpenAI's name
LENGTH: Final = "length"
# units: tokens a reply the chat asks for runs to at most, its reasoning included. The endpoint runs a request that
# names no limit to the context's end, which at 262,144 positions holds its one slot for hours; a V4 or MiMo answer
# with its reasoning routinely runs past 2,048 tokens, and 8,192 holds the slot for at most about 9 min at V4 Pro's
# 15 tok/s per sequence
REPLY_TOKENS: Final = 8192
_DATA: Final = b"data: "
_DONE: Final = b"[DONE]"

type Role = Literal["user", "assistant"]


@dataclass(frozen=True, slots=True)
class Waiting:
    """Another client's request holds the endpoint, so the turn asks again."""


@dataclass(frozen=True, slots=True)
class Admitted:
    """The endpoint admitted the turn: its session, and the prompt's tokens as the endpoint rendered them."""

    session_id: str
    prompt_tokens: int


@dataclass(frozen=True, slots=True)
class Piece:
    """One chunk's text, the reasoning's and the answer's, each empty when it adds none."""

    reasoning: str
    content: str


@dataclass(frozen=True, slots=True)
class Ended:
    """The reply's end, with why the session ended (`stop`, `length`)."""

    finish: str


@dataclass(frozen=True, slots=True)
class Stopped:
    """The turn ended short of a reply: `refused` by the endpoint before anything ran, `failed` on the way, or
    `stopped` by `Turn.cancel`; why in the user's words, and the endpoint's code when it gave one."""

    outcome: Literal["refused", "failed", "stopped"]
    reason: str
    code: str = ""


type Event = Waiting | Admitted | Piece | Ended | Stopped


@dataclass(slots=True)
class Timing:
    """What a turn's stream showed of its reply: the prompt's tokens as the endpoint rendered them, 0 until it admitted
    the turn; each delivery's arrival in seconds from the turn's start and its tokens, when the first text came, the
    deliveries before the chunk that started the answer, None until one did, and the usage."""

    prompt_tokens: int = 0
    deliveries: list[Delivery] = field(default_factory=list[Delivery])
    first_text_s: float | None = None
    answer_after: int | None = None
    answer_s: float | None = None
    usage: Usage | None = None


def reply_limit(room: int) -> int | None:
    """The token limit a turn names when the chat estimates `room` tokens left after its prompt (`Conversation.room`):
    REPLY_TOKENS while the estimate holds it twice over, so the few tokens the estimate leaves uncounted never take the
    limit past the endpoint's room, where the endpoint would refuse a conversation that still fits; else none, and the
    turn stops the reply itself at REPLY_TOKENS (`Conversation.turn`)."""
    return REPLY_TOKENS if room >= 2 * REPLY_TOKENS else None


def request_body(model: str, turns: Sequence[tuple[Role, str]], *, room: int) -> bytes:
    """The request for `turns`, the conversation as `(role, text)` with the user's newest last: streamed, with its
    usage and the endpoint's token ids, no sampling setting, and the token limit `reply_limit` gives for `room`."""
    body: dict[str, object] = {
        "model": model,
        "messages": [{"role": role, "content": text} for role, text in turns],
        "stream": True,
        "stream_options": {"include_usage": True},
        "pluralis": {"return_token_ids": True},
    }
    if (limit := reply_limit(room)) is not None:
        body["max_tokens"] = limit
    return msgspec.json.encode(body)


class Turn:
    """One turn against the endpoint at `url`, `<base>/v1` as `up` prints it, of the request `body`, timed on `clock`,
    in seconds. With `stop_after`, the turn ends its reply itself once the committed tokens reach it, as a token limit
    would (`LENGTH`), its connection closed, which the endpoint takes as its client going."""

    def __init__(
        self, url: str, body: bytes, *, stop_after: int | None = None, clock: Callable[[], float] = time.monotonic
    ) -> None:
        parts = urlsplit(url)
        self._host, self._port, self._path = parts.hostname or "localhost", parts.port, f"{parts.path}{CHAT_PATH}"
        self._body, self._stop_after, self._committed = body, stop_after, 0
        self._clock = clock
        self._started_s = clock()
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._connection: http.client.HTTPConnection | None = None
        # why: the connection's own socket, kept from its connect, since `http.client` lets go of it once a response
        # that closes the connection (HTTP/1.0, `Connection: close`) is read, while the stream still reads it
        self._sock: socket.socket | None = None
        self.timing = Timing()

    def cancel(self) -> None:
        """End the turn from any thread: a wait ends at once, and a stream's socket is shut, so its read ends."""
        self._cancelled.set()
        with self._lock:
            sock = self._sock
        if sock is not None:
            _shut(sock)

    def events(self) -> Iterator[Event]:
        """The turn's events as they come: Waiting while another request holds the endpoint, then Admitted, a Piece
        for each chunk's text and Ended, or a Stopped that ends the turn wherever it comes."""
        while not self._cancelled.is_set():
            answered = self._post()
            if isinstance(answered, Stopped):
                yield answered
                return
            status = answered.status
            if status == http.client.OK:
                yield from self._streamed(answered)
                return
            error = _error(answered.read(MAX_LINE_BYTES))
            self._close()
            if status == http.client.TOO_MANY_REQUESTS and error is not None and error.code == BUSY:
                yield Waiting()
                self._cancelled.wait(BUSY_LOOK_S)
                continue
            outcome = "refused" if status < http.client.INTERNAL_SERVER_ERROR else "failed"
            reason = error.message if error else f"the endpoint answered HTTP {status}"
            yield Stopped(outcome, reason, error.code if error else "")
            return
        yield Stopped("stopped", "Ctrl-C ended the wait")

    def _post(self) -> http.client.HTTPResponse | Stopped:
        """The endpoint's answer to the request, its headers read, or why it never came."""
        connection = http.client.HTTPConnection(self._host, self._port, timeout=READ_TIMEOUT_S)
        try:  # boundary: the tunnel to the ring, which may be down or drop the connection; named, never retried here
            connection.connect()
            with self._lock:
                self._connection, self._sock = connection, connection.sock
            if self._cancelled.is_set():
                _shut(connection.sock)
            connection.request("POST", self._path, self._body, {"content-type": "application/json"})
            return connection.getresponse()
        except (OSError, http.client.HTTPException) as error:
            self._close()
            return self._broken(error)

    def _streamed(self, response: http.client.HTTPResponse) -> Iterator[Event]:
        """The stream's events, chunk by chunk, until `[DONE]`, an error event, or a stream that breaks off."""
        finish = ""
        try:  # boundary: the tunnel to the ring, whose stream may break off; named, never retried
            while line := response.readline(MAX_LINE_BYTES):
                if not line.startswith(_DATA):
                    continue
                payload = line[len(_DATA) :].strip()
                if payload == _DONE:
                    yield Ended(finish)
                    return
                event, finished = self._chunk(payload)
                if isinstance(event, Stopped):
                    yield event
                    return
                finish = finished or finish
                if event is not None:
                    yield event
                if self._stop_after is not None and self._committed >= self._stop_after:
                    yield Ended(LENGTH)
                    return
        except (OSError, http.client.HTTPException) as error:
            yield self._broken(error)
            return
        finally:
            self._close()
        yield self._broken(None)

    def _chunk(self, payload: bytes) -> tuple[Event | None, str]:
        """One data line's event and its finish reason, its delivery and the first text and answer timed; an error
        event, or a line that is neither a chunk nor an error, is a Stopped that ends the turn."""
        try:  # boundary: a line from a rented box's endpoint, untrusted; one that isn't a chunk ends the turn
            chunk = msgspec.json.decode(payload, type=ChatCompletionChunk)
        except msgspec.DecodeError:
            error = _error(payload)
            if error is None:
                return Stopped("failed", "the endpoint sent a line that isn't a chunk"), ""
            return Stopped("failed", error.message, error.code), ""
        at_s, timing, extension = self._clock() - self._started_s, self.timing, chunk.pluralis
        timing.usage = chunk.usage or timing.usage
        if extension.token_count is not None:
            timing.deliveries.append(Delivery(at_s=at_s, tokens=extension.token_count))
            self._committed += extension.token_count
        if extension.session_id is not None:
            timing.prompt_tokens = len(extension.prompt_token_ids or ())
            return Admitted(extension.session_id, timing.prompt_tokens), ""
        if not chunk.choices:
            return None, ""
        choice = chunk.choices[0]
        reasoning, content = choice.delta.reasoning_content or "", choice.delta.content or ""
        if (reasoning or content) and timing.first_text_s is None:
            timing.first_text_s = at_s
        if content and timing.answer_after is None:
            timing.answer_after = len(timing.deliveries) - (0 if extension.token_count is None else 1)
            timing.answer_s = at_s
        piece = Piece(reasoning, content) if reasoning or content else None
        return piece, choice.finish_reason or ""

    def _broken(self, error: Exception | None) -> Stopped:
        """Why the turn ended without its reply: Ctrl-C's cancel, or the connection, named."""
        if self._cancelled.is_set():
            return Stopped("stopped", "Ctrl-C ended the reply")
        why = "the stream ended before the reply did" if error is None else f"{type(error).__name__}: {error}"
        return Stopped("failed", f"the connection to the ring broke off ({why})")

    def _close(self) -> None:
        """Close the turn's connection, if it has one."""
        with self._lock:
            connection, self._connection, self._sock = self._connection, None, None
        if connection is not None:
            connection.close()


@dataclass(slots=True)
class Conversation:
    """The conversation a chat sends, in a context of `positions` tokens on a ring that drafts `draft_length` a round,
    which the endpoint keeps free past every prompt: its turns as `(role, text)`, each answer's reasoning left out, and
    the tokens they fill as the endpoint counted them, the last kept turn's prompt and committed tokens. The chat's
    thread owns it once the chat opens."""

    positions: int
    draft_length: int
    turns: list[tuple[Role, str]] = field(default_factory=list[tuple[Role, str]])
    filled: int = 0

    @property
    def context(self) -> str:
        """The model's context in the user's words, as every line about the conversation's fit says it."""
        return f"the model's {self.positions:,} tokens of context"

    def room(self, typed: str) -> int:
        """The tokens the context has left for a reply to `typed`, as the endpoint counts its room, estimated low but
        for a few: the positions less K, the turns' tokens and the new line's. The turns' count holds the last reply's
        reasoning, which the turns leave out, and the line's is its UTF-8 bytes, which bound its tokens, every token of
        a byte-level tokenizer holding one byte or more. Unverified: the few role tokens the chat template adds a turn
        go uncounted, which the left-out reasoning covers but after a reply that had none, and `reply_limit`'s margin
        covers always."""
        return self.positions - self.draft_length - self.filled - len(typed.encode())

    def request(self, model: str, typed: str) -> bytes:
        """The request for the turn `typed` after the conversation's turns (`request_body`), at the room its reply
        has (`room`)."""
        return request_body(model, [*self.turns, ("user", typed)], room=self.room(typed))

    def turn(self, url: str, model: str, typed: str) -> Turn:
        """The turn `typed` against the endpoint at `url` (`request`): one whose request names no token limit stops
        its reply itself at REPLY_TOKENS, so either way a reply runs to the smaller of REPLY_TOKENS and the endpoint's
        room."""
        named = reply_limit(self.room(typed)) is not None
        return Turn(url, self.request(model, typed), stop_after=None if named else REPLY_TOKENS)

    def keep(self, typed: str, answer: str, timing: Timing) -> None:
        """Keep the turn `typed` with its `answer`, and the tokens the conversation now fills, from its `timing`."""
        self.turns.extend((("user", typed), ("assistant", answer)))
        self.filled = timing.prompt_tokens + sum(delivery.tokens for delivery in timing.deliveries)

    def clear(self) -> None:
        """Start the conversation afresh."""
        self.turns.clear()
        self.filled = 0

    def cut(self, finish: str, timing: Timing) -> str | None:
        """Why a reply ended at its token limit (`finish`), from its `timing`, in the user's words with what to do;
        None for one that ended otherwise: the chat's limit once its committed tokens reached REPLY_TOKENS, with its
        answer kept so far when one began, which the model can go on from, or with only its reasoning, which no
        later turn holds; else the context's end."""
        if finish != LENGTH:
            return None
        if sum(delivery.tokens for delivery in timing.deliveries) < REPLY_TOKENS:
            return f"stopped: the conversation filled {self.context}; /new starts another"
        if timing.answer_after is None:
            limit = f"the reasoning reached the chat's limit of {REPLY_TOKENS:,} tokens before an answer"
            return f"stopped: {limit}; ask a narrower question"
        return f"stopped: the reply reached the chat's limit of {REPLY_TOKENS:,} tokens; ask the model to go on"


def _shut(sock: socket.socket) -> None:
    """Shut `sock` both ways, so a read waiting on it ends and the endpoint sees its client go."""
    # why: a socket the turn closed meanwhile refuses the shutdown, and is closed already
    with contextlib.suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


def _error(body: bytes) -> ErrorDetail | None:
    """The error the error body `body` holds, None for one that doesn't read as one."""
    try:  # boundary: a body from a rented box's endpoint, untrusted; one that isn't an error body names nothing
        return msgspec.json.decode(body, type=ErrorBody).error
    except msgspec.DecodeError:
        return None
