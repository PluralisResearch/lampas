"""The coordinator's HTTP server: uvicorn on its h11 protocol, on the coordinator's own asyncio loop, serving one ASGI
app on a loopback socket the caller bound.

Precedent: uvicorn's programmatic server (`uvicorn.Server.serve(sockets=...)`), the call gunicorn's uvicorn worker
makes with the sockets its arbiter bound, here on the coordinator's loop instead of a loop of its own, so the app's
calls into the coordinator need no lock. uvicorn counts a connection before it checks its concurrency limit, checks the
limit only once a request is complete and arms its keep-alive timeout only after a response, so a process that opened
connections and never finished a head would hold them all; `_OneRequestProtocol` closes a connection past
`API_MAX_CONNECTIONS` open ones at once and one whose head isn't whole within `API_HEAD_TIMEOUT_S`, and h11 bounds a
head at `HEAD_BYTES`. uvicorn answers a message h11 can't parse with its own 400, even one whose head started the app,
whose own answer would then fail in h11 as a second response; the protocol retires that request first, so the app reads
the disconnect and its answer is dropped, and when the app has answered already it only closes the connection. Every
response closes its connection, the server adding `Connection: close` to any response start that lacks it, a
framework's own redirect or error among them, so the deadline covers every request.

uvicorn runs each request in a task of its own and answers an escaped exception with a 500, so `serve_app` hands any
exception the app lets escape to a fatal channel and raises it, which fails the caller crash-only, whether it escaped
while serving or while the server drained its requests after the stop. uvicorn's own logs go to the sink as fixed
events (`library_logs`), so no request's text reaches stderr, and its signal capture is off, so SIGTERM keeps the
operating system's default. At a stop it waits `API_SHUTDOWN_S` for the open connections, then cancels their tasks.
"""

import asyncio
import contextlib
import socket
from collections.abc import Generator
from typing import Final, cast, override

import uvicorn
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from uvicorn.protocols.http.h11_impl import H11Protocol, RequestResponseCycle

from pluralis.engine.config import API_HEAD_TIMEOUT_S, API_MAX_CONNECTIONS, API_SHUTDOWN_S
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import Sink, library_logs

# why: the loggers uvicorn writes to, each taken over by the sink while the server serves
UVICORN_LOGGERS: Final = ("uvicorn", "uvicorn.error", "uvicorn.access", "uvicorn.asgi")
# units: bytes. why: h11's bound on a request head still arriving; a head is a few hundred bytes from a local client
HEAD_BYTES: Final = 16 * 1024
_CLOSE: Final = (b"connection", b"close")


class _OneRequestProtocol(H11Protocol):
    """uvicorn's h11 protocol with the server's bounds on a connection: at most `API_MAX_CONNECTIONS` open, a request
    head whole within `API_HEAD_TIMEOUT_S` of the connection's start, and a malformed message's request retired."""

    _head_deadline: asyncio.TimerHandle | None = None

    @override
    def connection_made(self, transport: asyncio.Transport) -> None:
        super().connection_made(transport)
        if len(self.connections) > API_MAX_CONNECTIONS.value:
            transport.close()
            return
        self._head_deadline = self.loop.call_later(API_HEAD_TIMEOUT_S.value, self._head_late)

    @override
    def handle_events(self) -> None:
        super().handle_events()
        if self._cycle() is not None:
            self._settle_head()

    @override
    def send_400_response(self, msg: str) -> None:
        cycle = self._cycle()
        if cycle is not None and cycle.response_started:
            self.transport.close()
            return
        if cycle is not None:
            cycle.disconnected = True
            cycle.message_event.set()
        super().send_400_response(msg)

    @override
    def connection_lost(self, exc: Exception | None) -> None:
        self._settle_head()
        super().connection_lost(exc)

    def _settle_head(self) -> None:
        if self._head_deadline is not None:
            self._head_deadline.cancel()
            self._head_deadline = None

    def _head_late(self) -> None:
        """Close a connection whose request head didn't arrive whole in time."""
        if self._cycle() is None:
            self.transport.close()

    def _cycle(self) -> RequestResponseCycle | None:
        """The request whose head arrived whole, None before one did."""
        # why: uvicorn annotates `cycle` as never None, and it is None until the first head is whole
        return cast("RequestResponseCycle | None", self.cycle)


class _Server(uvicorn.Server):
    """uvicorn's server with its signal capture off, so the process keeps the operating system's defaults."""

    @override
    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None]:
        yield


async def serve_app(app: ASGIApp, sock: socket.socket, stop: asyncio.Event, sink: Sink) -> None:
    """Serve `app` on `sock` until `stop` is set, then wait for the open connections; an exception the app let escape
    ends the serving and is raised here."""
    fatal: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    async def guarded(scope: Scope, receive: Receive, send: Send) -> None:
        async def closing(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", ()))
                if not any(name.lower() == _CLOSE[0] for name, _ in headers):
                    message = {**message, "headers": [*headers, _CLOSE]}
            await send(message)

        # boundary: the supervisor's channel; an exception the app doesn't name is a defect, so the caller fails
        try:
            await app(scope, receive, closing)
        except Exception as error:
            if not fatal.done():
                fatal.set_exception(error)
            raise

    config = uvicorn.Config(
        guarded,
        http=_OneRequestProtocol,
        ws="none",
        lifespan="off",
        log_config=None,
        access_log=False,
        proxy_headers=False,
        server_header=False,
        timeout_graceful_shutdown=int(API_SHUTDOWN_S.value),
        h11_max_incomplete_event_size=HEAD_BYTES,
    )
    server = _Server(config)
    host, port = sock.getsockname()[:2]
    with library_logs(sink, UVICORN_LOGGERS):
        async with asyncio.TaskGroup() as group:
            group.create_task(server.serve(sockets=[sock]))
            sink.emit(EventName.API_SERVER_LISTENING, host=host, port=port)
            group.create_task(_stop_at(stop, server, fatal))
    # why: a request the server drained after the stop may have failed after `_stop_at` returned
    if fatal.done():
        fatal.result()


async def _stop_at(stop: asyncio.Event, server: uvicorn.Server, fatal: asyncio.Future[None]) -> None:
    """Stop the server at `stop`, or at a fatal exception, which it then raises to fail the task group."""
    stopping = asyncio.ensure_future(stop.wait())
    try:
        await asyncio.wait((stopping, fatal), return_when=asyncio.FIRST_COMPLETED)
    finally:
        stopping.cancel()
    server.should_exit = True
    if fatal.done():
        fatal.result()
