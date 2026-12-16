"""The coordinator's OpenAI endpoint over raw HTTP on the tiny V4's one-process ring (OPENAI-1).

The ring serves on 127.0.0.1 port 0 (`one_process_ring(api=True)`), and the client is this module's own: it writes each
request's bytes and reads the response to the end, which the endpoint's `Connection: close` marks, so what the test
reads is every byte the endpoint wrote, with no client library between. The reference is the one-process ring without
the endpoint, sent the same prompt ids, seed and limit in process and in the same order; its stream and the API ring's
round records are what the HTTP stream must match, one chunk per round. Each refusal row is a request a client can
send, its status, code and field worked out by hand. A whole answer at temperature 0 is held to the target's own rows
of the tokens it committed, teacher-forced on a test ring of the same model (TEACHER-1 holds those rows to DeepSeek's
reference within its error margins), whose argmax at each position must be the token committed there. Left out: the
30 s body deadline and the coordinator's stop mid-stream, which need a wait or a stop no client controls. Nothing of
ours is faked.
"""

import asyncio
import itertools
import json
import socket
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import pytest

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.contracts.round_record import RoundRecord
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.composition_root import CompositionRoot, StartRefusedError
from pluralis.engine.coordinator.endpoint import FinishReason, Request, TeacherForcing
from pluralis.engine.plugins.chat_text import byte_tokenizer
from pluralis.engine.plugins.deepseek_v4 import chat
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.engine.stage.teacher_rows import TEACHER_ROWS_FILE
from pluralis.telemetry.catalog import EventName
from pluralis.testing.manifests import RingStage, manifest, profile
from pluralis.testing.ring import Outcome, Ring, one_process_ring, outcome
from pluralis.testing.teacher import read_rows
from pluralis.transport import Transport

ROUTE: Final = "/v1/chat/completions"
MODEL: Final = DEEPSEEK_V4_TINY.model_id
HI: Final = {"role": "user", "content": "hi"}
CALL: Final = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
SEED: Final = 21
LIMIT: Final = 10
STREAMED: Final = {
    "model": MODEL,
    "messages": [HI],
    "seed": SEED,
    "max_tokens": LIMIT,
    "stream": True,
    "stream_options": {"include_usage": True},
    "pluralis": {"return_token_ids": True},
}
WHOLE: Final = {
    "model": MODEL,
    "messages": [HI],
    "seed": SEED,
    "max_tokens": LIMIT,
    "pluralis": {"return_token_ids": True},
}
SHORT: Final = {"model": MODEL, "messages": [HI], "seed": SEED, "max_tokens": 2}
# why: OpenAI clients send temperature 0 for greedy decoding, and the profile's own temperature is the card's 1.0, so
# an answer that sampled would show at once
GREEDY: Final = WHOLE | {"temperature": 0}
# why: a tool's result makes the request agentic, so it takes the profile's agentic top-p, 950 thousandths, not the
# plain 1000; tools themselves would put DeepSeek's tool instructions in the prompt, about 950 of the toy's byte
# tokens, past the tiny V4's 256 positions
AGENTIC: Final = SHORT | {
    "messages": [
        HI,
        {"role": "assistant", "tool_calls": [CALL]},
        {"role": "tool", "content": "sunny", "tool_call_id": "call_1"},
    ]
}
# why: no limit, so the session runs to the room the context leaves, tens of rounds past its first delivery, which is
# when the client goes
UNLIMITED: Final = {"model": MODEL, "messages": [HI], "seed": SEED, "stream": True}
FINISH: Final = {FinishReason.MAX_TOKENS: "length", FinishReason.STOP_TOKEN: "stop"}
TOY: Final = byte_tokenizer(chat.TOY_SPECIALS, TINY.vocab_size)
# why: the toy's `</think>` and end of sentence, ids 5 and 1 of its layout (RENDER-1)
END_OF_THINKING, END_OF_SENTENCE = 5, 1
PATIENCE_S: Final = 30.0
# units: seconds between two reads of the event record while a cancel lands
POLL_S: Final = 0.01
SENTINEL: Final = "sentinel-7f3a9c"
# why: a space is printable ASCII, so a key may hold one; a tab isn't, and the refusal rows send one
KEY: Final = "retry 1"
EVERY_INTERFACE: Final = "0.0.0.0"  # noqa: S104  # why: the address the refusal is about


def post(payload: object, headers: Mapping[str, str | None] = MappingProxyType({})) -> bytes:
    """A request to the route as a client writes it: `payload` as its JSON body, bytes as they are, under a loopback
    `Host`, JSON's content type and the body's length, each replaced by `headers` or, where None, left out."""
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    fields = {"Host": "127.0.0.1", "Content-Type": "application/json", "Content-Length": str(len(body))} | dict(
        headers
    )
    head = "".join(f"{name}: {value}\r\n" for name, value in fields.items() if value is not None)
    return f"POST {ROUTE} HTTP/1.1\r\n{head}\r\n".encode() + body


@dataclass(frozen=True)
class Answer:
    """A response as the client read it: the status, the headers by lowercase name and the body, its chunked
    framing removed."""

    status: int
    headers: dict[str, str]
    body: bytes

    def error(self) -> dict[str, Any]:
        """The OpenAI error body's `error` object."""
        return json.loads(self.body)["error"]

    def events(self) -> list[Any]:
        """The stream's events in order: each `data:` line's JSON, and `[DONE]` as that string; comments left out."""
        lines = [event.removeprefix(b"data: ") for event in self.body.split(b"\n\n") if event.startswith(b"data: ")]
        return [line.decode() if line == b"[DONE]" else json.loads(line) for line in lines]


def dechunked(body: bytes) -> bytes:
    """HTTP/1.1's chunked framing removed: each chunk's size line, then its bytes, until the chunk of size 0."""
    data = bytearray()
    while True:
        size_line, _, body = body.partition(b"\r\n")
        size = int(size_line, 16)
        if size == 0:
            return bytes(data)
        data += body[:size]
        body = body[size + 2 :]


async def send(address: tuple[str, int], raw: bytes) -> Answer:
    """`raw` sent on a connection of its own, and the response read to the connection's end."""
    reader, writer = await asyncio.open_connection(*address)
    writer.write(raw)
    await writer.drain()
    data = await reader.read()
    writer.close()
    await writer.wait_closed()
    head, _, body = data.partition(b"\r\n\r\n")
    status_line, *lines = head.decode("latin-1").split("\r\n")
    headers = {name.lower(): value.strip() for name, _, value in (line.partition(":") for line in lines)}
    chunked = headers.get("transfer-encoding") == "chunked"
    return Answer(int(status_line.split()[1]), headers, dechunked(body) if chunked else body)


# why: each row is one request a client can send and what section 7's table answers it; none is admitted
REFUSALS: Final = {
    "a-host-not-loopback": (post(WHOLE, {"Host": "evil.example"}), 400, "invalid_host", "Host"),
    "an-origin": (post(WHOLE, {"Origin": "http://127.0.0.1"}), 403, "origin_refused", "Origin"),
    "text-plain": (post(WHOLE, {"Content-Type": "text/plain"}), 415, "unsupported_media_type", "Content-Type"),
    "a-length-past-4-mib": (post(b"", {"Content-Length": str(2**22 + 1)}), 413, "request_too_large", None),
    "not-json": (post(b"{"), 400, "invalid_json", None),
    "a-seed-of-text": (post(WHOLE | {"seed": "x"}), 400, "invalid_request", "seed"),
    "top-k": (post(WHOLE | {"top_k": 20}), 400, "unsupported_field", "top_k"),
    "a-late-system-message": (
        post(WHOLE | {"messages": [HI, {"role": "system", "content": "late"}, HI]}),
        400,
        "system_message_not_first",
        "messages[1]",
    ),
    "another-model": (post(WHOLE | {"model": "gpt-4o"}), 404, "model_not_found", "model"),
    "a-temperature-above-two": (post(WHOLE | {"temperature": 2.5}), 400, "temperature_out_of_range", None),
    "a-key-with-a-tab": (post(WHOLE, {"Idempotency-Key": "a\tb"}), 400, "idempotency_key_invalid", "Idempotency-Key"),
    "a-key-past-255-characters": (
        post(WHOLE, {"Idempotency-Key": "k" * 256}),
        400,
        "idempotency_key_invalid",
        "Idempotency-Key",
    ),
    "a-get": (b"GET /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", 405, "method_not_allowed", None),
    "another-route": (post(WHOLE).replace(ROUTE.encode(), b"/v1/completions", 1), 404, "not_found", None),
    "a-trailing-slash": (post(WHOLE).replace(ROUTE.encode(), ROUTE.encode() + b"/", 1), 404, "not_found", None),
}


@dataclass(frozen=True)
class Served:
    """What the API ring answered, its events and round records, and the reference ring's outcomes for the stream's
    request and the whole answer's."""

    streamed: Answer
    whole: Answer
    agentic: Answer
    retried: tuple[Answer, Answer]
    in_flight: Answer
    after_disconnect: Answer
    greedy: Answer
    refusals: dict[str, Answer]
    events: list[dict[str, object]]
    records: list[RoundRecord]
    reference: tuple[Outcome, Outcome]


def toy_text(ids: tuple[int, ...]) -> tuple[str, str]:
    """The answer and the reasoning of committed ids as the toy's tokenizer decodes them whole, independent of the
    endpoint's stream: the ids after the first `</think>`, and those before it, the end of sentence left out."""
    kept = list(ids[:-1] if ids and ids[-1] == END_OF_SENTENCE else ids)
    cut = kept.index(END_OF_THINKING) if END_OF_THINKING in kept else len(kept)
    reasoning, answer = kept[:cut], kept[cut + 1 :]
    return TOY.decode(answer, skip_special_tokens=False), TOY.decode(reasoning, skip_special_tokens=False)


def named(events: list[dict[str, object]], name: EventName) -> list[dict[str, object]]:
    return [event for event in events if event["event_name"] == name.value]


async def cancelled(ring: Ring) -> None:
    """Return once a session has finished cancelled; `TimeoutError` past PATIENCE_S."""
    async with asyncio.timeout(PATIENCE_S):
        finished = EventName.SESSION_REQUEST_FINISHED
        while not any(event["reason"] == "cancelled" for event in named(ring.events(), finished)):  # noqa: ASYNC110  # why: the record is a file, and no event marks a line written
            await asyncio.sleep(POLL_S)


async def answers(ring: Ring) -> tuple[Answer, ...]:
    """The scenario's answers in order: the stream, the whole answer, the agentic answer, a key's first use and its
    reuse, a request while a stream runs, the request after that stream's client went, the answer at temperature 0,
    then every refusal row."""
    async with ring:
        address = ring.api_address
        streamed = await send(address, post(STREAMED))
        whole = await send(address, post(WHOLE))
        agentic = await send(address, post(AGENTIC))
        first = await send(address, post(SHORT, {"Idempotency-Key": KEY}))
        reused = await send(address, post(SHORT, {"Idempotency-Key": KEY}))
        reader, writer = await asyncio.open_connection(*address)
        writer.write(post(UNLIMITED))
        await writer.drain()
        await reader.readuntil(b'"offset":')
        in_flight = await send(address, post(SHORT))
        writer.close()
        await writer.wait_closed()
        await cancelled(ring)
        after = await send(address, post(SHORT))
        greedy = await send(address, post(GREEDY))
        refused = [await send(address, raw) for raw, *_ in REFUSALS.values()]
    return streamed, whole, agentic, first, reused, in_flight, after, greedy, *refused


async def alone(ring: Ring, requests: list[Request]) -> list[Outcome]:
    async with ring:
        return [await outcome(ring.endpoint.submit(request)) for request in requests]


def target_argmax(record_dir: Path, prompt: list[int], continuation: list[int]) -> list[int]:
    """The target's argmax at each position of `continuation` after `prompt`, from the rows a test ring's tail
    records when the continuation is teacher-forced."""
    forced = TeacherForcing(continuation=tuple(continuation))
    request = Request(prompt=tuple(prompt), max_new_tokens=len(continuation), forced=forced)
    asyncio.run(alone(one_process_ring(profile(), record_dir), [request]))
    return read_rows(record_dir / TEACHER_ROWS_FILE).table["argmax"].tolist()


@pytest.fixture(scope="module")
def served(tmp_path_factory: pytest.TempPathFactory) -> Served:
    """The scenario on the API ring, then the stream's and the whole answer's requests on the reference ring, each
    with the prompt ids the endpoint rendered for it."""
    ring = one_process_ring(profile(), tmp_path_factory.mktemp("api"), api=True)
    streamed, whole, agentic, first, reused, in_flight, after, greedy, *refused = asyncio.run(answers(ring))
    prompts = (
        streamed.events()[0]["pluralis"]["prompt_token_ids"],
        json.loads(whole.body)["pluralis"]["prompt_token_ids"],
    )
    requests = [
        Request(prompt=tuple(ids), max_new_tokens=LIMIT, stop_token_ids=TINY.eos_token_ids, seed=SEED)
        for ids in prompts
    ]
    reference = asyncio.run(alone(one_process_ring(profile(), tmp_path_factory.mktemp("reference")), requests))
    return Served(
        streamed=streamed,
        whole=whole,
        agentic=agentic,
        retried=(first, reused),
        in_flight=in_flight,
        after_disconnect=after,
        greedy=greedy,
        refusals=dict(zip(REFUSALS, refused, strict=True)),
        events=ring.events(),
        records=ring.round_records(),
        reference=(reference[0], reference[1]),
    )


@pytest.mark.slow
@pytest.mark.assertion("OPENAI-1")
def test_a_stream_carries_each_rounds_commit_as_the_in_process_ring_commits_it(served):
    """The stream is SSE under the extension's version header: the role chunk names the session and the prompt's ids;
    each round that committed tokens is one chunk, its offset and count the round record's, its ids the in-process
    ring's for the same seed in order; then the finish the in-process session ended with, the usage over the prompt
    and every committed token, and `[DONE]`. A stream that split or merged rounds, lost a token, sent ids other than
    the ring committed, or ignored the limit or the seed would show here."""
    events = served.streamed.events()
    session = events[0]["pluralis"]["session_id"]
    records = sorted(served.records, key=lambda record: record.plan_id)
    rows = [row for record in records for row in record.rows if row.session_id == session]
    counts = [row.committed_count for row in rows if row.committed_count]
    deliveries = [event["pluralis"] for event in events[:-1] if "offset" in event["pluralis"]]
    prompt = events[0]["pluralis"]["prompt_token_ids"]
    committed = served.reference[0].tokens
    assert (served.streamed.status, served.streamed.headers["content-type"]) == (
        200,
        "text/event-stream; charset=utf-8",
    )
    assert (served.streamed.headers["pluralis-version"], served.streamed.headers["connection"]) == ("1", "close")
    assert [(delivery["offset"], delivery["token_count"]) for delivery in deliveries] == list(
        zip(itertools.accumulate(counts[:-1], initial=0), counts, strict=True)
    )
    assert [token for delivery in deliveries for token in delivery["token_ids"]] == list(committed)
    assert events[-3]["choices"][0]["finish_reason"] == FINISH[served.reference[0].reason]
    assert events[-2]["usage"] == {
        "prompt_tokens": len(prompt),
        "completion_tokens": len(committed),
        "total_tokens": len(prompt) + len(committed),
    }
    assert events[-1] == "[DONE]"


@pytest.mark.slow
@pytest.mark.assertion("OPENAI-1")
def test_a_whole_answer_holds_the_in_process_rings_tokens_and_the_streams_text(served):
    """The same request answered whole holds the in-process ring's ids, the finish and the usage, and its answer and
    reasoning are the toy tokenizer's own decoding of those ids, split at `</think>`, as the stream's chunks are; an
    answer or a stream that decoded otherwise, or put the reasoning in the answer, would show here."""
    body = json.loads(served.whole.body)
    message = body["choices"][0]["message"]
    chunks = [event["choices"][0]["delta"] for event in served.streamed.events()[1:-2]]
    committed = served.reference[1].tokens
    assert served.whole.status == 200
    assert body["pluralis"]["token_ids"] == list(committed)
    assert body["choices"][0]["finish_reason"] == FINISH[served.reference[1].reason]
    assert body["usage"]["completion_tokens"] == len(committed)
    streamed = (
        "".join(chunk.get("content", "") for chunk in chunks),
        "".join(chunk.get("reasoning_content", "") for chunk in chunks),
    )
    assert (message["content"], message.get("reasoning_content", "")) == toy_text(committed) == streamed


@pytest.mark.slow
@pytest.mark.assertion("OPENAI-1")
def test_an_answer_at_temperature_zero_commits_the_targets_argmax_at_every_position(served, tmp_path):
    """A request at temperature 0 on a ring whose profile samples at 1.0 is answered 200 and admitted at 0, and each
    token it committed is the argmax of the target's row at the position before it, the prompt and the tokens before
    it teacher-forced. An endpoint that refused temperature 0 or served the profile's temperature in its place fails,
    and so does a sampler that sampled at 0 or kept a draft or drew a residual other than the target's argmax."""
    admitted = named(served.events, EventName.SESSION_REQUEST_ADMITTED)
    assert (served.greedy.status, admitted[-1]["temperature_milli"]) == (200, 0)
    body = json.loads(served.greedy.body)["pluralis"]
    committed = body["token_ids"]
    assert committed
    assert target_argmax(tmp_path, body["prompt_token_ids"], committed) == committed


@pytest.mark.slow
@pytest.mark.assertion("OPENAI-1")
def test_a_temperature_out_of_range_is_refused_with_the_range(served):
    """The refusal of a temperature of 2.5 is one line that names the range a client may send, so the client can
    correct it, and not the value it sent; a refusal that named only its code would leave the client guessing the
    range, and one that echoed the value would break the endpoint design's rule for its own refusal lines."""
    message = served.refusals["a-temperature-above-two"].error()["message"]
    assert "the temperature is outside 0 to 2" in message
    assert "2.5" not in message
    assert "\n" not in message


@pytest.mark.slow
@pytest.mark.assertion("OPENAI-1")
def test_a_request_carrying_a_tools_result_is_admitted_at_the_agentic_top_p(served):
    """The plain stream is admitted at the profile's top-p, 1000 thousandths, and the request carrying a tool's result
    at its agentic top-p, 950; an endpoint that dropped the agentic signal would admit it at 1000."""
    admitted = named(served.events, EventName.SESSION_REQUEST_ADMITTED)
    assert (served.agentic.status, admitted[0]["top_p_milli"], admitted[2]["top_p_milli"]) == (200, 1000, 950)


@pytest.mark.slow
@pytest.mark.assertion("OPENAI-1")
def test_a_reused_idempotency_key_starts_nothing(served):
    """A key with a space, printable ASCII, is admitted with its first request, and its reuse refused with 409 before
    anything is issued; an endpoint that forgot admitted keys would start the retried request again, and one that
    refused the space would answer the first request 400."""
    first, reused = served.retried
    assert (first.status, reused.status, reused.error()["code"]) == (200, 409, "idempotency_key_reused")


@pytest.mark.slow
@pytest.mark.assertion("OPENAI-1")
def test_a_client_that_goes_cancels_its_session_and_frees_the_slot(served):
    """While a stream runs, another request is refused 429; once its client closes the connection the session ends
    cancelled and the next request is answered. An endpoint that kept serving a gone client would run the session to
    its limit, and one that kept the slot would refuse every request after."""
    finished = [event["reason"] for event in named(served.events, EventName.SESSION_REQUEST_FINISHED)]
    assert (served.in_flight.status, served.in_flight.error()["code"]) == (429, "request_in_flight")
    assert finished.count("cancelled") == 1
    assert served.after_disconnect.status == 200


@pytest.mark.slow
@pytest.mark.assertion("OPENAI-1")
@pytest.mark.parametrize("row", list(REFUSALS), ids=list(REFUSALS))
def test_a_request_the_endpoint_doesnt_serve_is_refused_by_name_and_issues_nothing(served, row):
    """Each request gets its status and an OpenAI error body naming the code and the field at fault, under the
    extension's version header and `Connection: close`, and none is admitted: the scenario admits its seven answered
    requests alone. A check missing or out of order would answer 200, issue a session, or name another code."""
    _, status, code, param = REFUSALS[row]
    answer = served.refusals[row]
    error = answer.error()
    admitted = named(served.events, EventName.SESSION_REQUEST_ADMITTED)
    assert (answer.status, error["code"], error["param"], error["type"]) == (
        status,
        code,
        param,
        "invalid_request_error",
    )
    assert (answer.headers["pluralis-version"], answer.headers["connection"]) == ("1", "close")
    assert len(admitted) == 7


async def idle(ring: Ring, count: int) -> list[float]:
    """Open `count` connections that send nothing, and the seconds from the last opening until each one closes."""
    async with ring:
        opened = [await asyncio.open_connection(*ring.api_address) for _ in range(count)]
        start = time.monotonic()

        async def closed(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> float:
            assert await reader.read() == b""
            seconds = time.monotonic() - start
            writer.close()
            await writer.wait_closed()
            return seconds

        return list(await asyncio.gather(*(closed(reader, writer) for reader, writer in opened)))


@pytest.mark.slow
@pytest.mark.assertion("OPENAI-1")
def test_idle_connections_past_the_cap_or_the_head_deadline_are_closed(tmp_path):
    """Of nine connections that send nothing, the ninth, past the cap of eight, is closed at once, and the eight at
    the 10 s head deadline, not before; a server without the cap would hold any number open, and one without the
    deadline would hold the eight for good, so no client could connect."""
    closed = asyncio.run(idle(one_process_ring(profile(), tmp_path, api=True), 9))
    assert closed[8] < 2.0
    assert all(9.0 < seconds < 15.0 for seconds in closed[:8])


# why: a whole head for a route the app refuses at once, then chunked framing whose size line is the sentinel, which
# isn't hexadecimal, in the same write, so h11 fails the body after the head started the app
MALFORMED_BODY: Final = (
    f"POST /nope HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n{SENTINEL}\r\n".encode()
)


async def sentinel_answers(ring: Ring) -> list[Answer]:
    async with ring:
        return [
            await send(ring.api_address, post(WHOLE | {"messages": [{"role": SENTINEL, "content": "hi"}]})),
            await send(
                ring.api_address,
                post(WHOLE | {"messages": [{"role": "user", "content": SENTINEL}], "temperature": 2.5}),
            ),
            await send(ring.api_address, post(WHOLE).replace(ROUTE.encode(), f"/{SENTINEL}".encode(), 1)),
            await send(ring.api_address, f"POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1\r\n{SENTINEL}\r\n\r\n".encode()),
            await send(ring.api_address, MALFORMED_BODY),
            await send(ring.api_address, post(SHORT)),
        ]


@pytest.mark.slow
@pytest.mark.assertion("OPENAI-1")
def test_no_request_text_reaches_an_event_or_stderr(tmp_path, capfd):
    """A sentinel sent as a role, as a refused prompt, as a route, as a head line h11 can't parse and as the chunk
    framing of a body after a whole head appears in no event, the endpoint writes nothing to stderr while it serves
    them, uvicorn's warning about each malformed message landing as its fixed event instead, and the node serves the
    next request. A refusal event that named a field's value, uvicorn's loggers left to Python's fallback handler, or
    an app answer after uvicorn's own 400 reaching the fatal channel would show here."""
    ring = one_process_ring(profile(), tmp_path, api=True)
    capfd.readouterr()
    statuses = [answer.status for answer in asyncio.run(sentinel_answers(ring))]
    written = capfd.readouterr()
    logged = named(ring.events(), EventName.ENGINE_LIBRARY_LOGGED)
    assert statuses == [400, 400, 404, 400, 400, 200]
    assert SENTINEL not in json.dumps(ring.events())
    assert (written.out, written.err) == ("", "")
    assert [(event["logger_name"], event["level_name"]) for event in logged] == [("uvicorn.error", "WARNING")] * 2


@pytest.mark.assertion("OPENAI-1")
@pytest.mark.parametrize(
    ("node_id", "host", "refusal"),
    [("tail", EVERY_INTERFACE, r"^api_bind_not_loopback: "), ("head", "127.0.0.1", r"^api_not_on_coordinator: ")],
    ids=["off-loopback", "on-the-head"],
)
def test_an_endpoint_socket_off_loopback_or_off_the_coordinator_is_refused_at_start(tmp_path, node_id, host, refusal):
    """A socket bound to every interface, or handed to a stage that isn't the coordinator's, is refused before the
    node is built; a root that served it would answer from the network, or on a stage with no coordinator to admit."""
    stages = [
        RingStage(node_id=name, address=f"127.0.0.1:{port}", layer_start=start, layer_end=end)
        for port, (name, start, end) in enumerate(DEEPSEEK_V4_TINY.partition, start=9001)
    ]
    transport = Transport("memory", f"memory-{uuid.uuid4().hex}:1")
    with socket.create_server((host, 0)) as sock:
        root = CompositionRoot(manifest(stages), node_id, transport, SystemClock(), tmp_path, api_socket=sock)
        with pytest.raises(StartRefusedError, match=refusal):
            root.build()
