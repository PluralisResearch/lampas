"""The coordinator's endpoint checks a client's request and admits it, or refuses it by name before anything is issued.

Precedent: the OpenAI-compatible request vLLM serves (`vllm/entrypoints/openai/protocol.py`), its sampling fields
validated before a request reaches the engine; an unsupported sampling mode is refused with a named error, and
temperature 0 is greedy decoding there too. A request carries the prompt's token ids, the token limit, the stop tokens,
and optionally a seed, a temperature, a top-p and the agentic flag. A request's temperature runs from 0 to 2.0 on every
ring, and 0 is greedy decoding, each committed token the target's argmax (`sampling.rows`). A temperature outside that
range is refused with a line naming the range. The options the sampler does not apply (top-k, the
penalties, a grammar) are refused rather than ignored. A request that names no temperature takes the profile's default,
the model card's temperature, where a ring's rates are claimed, or 0 on a greedy test ring
(`ExecutionProfile.test_ring_greedy`). Every range check is written so that NaN fails it. The temperature and top-p are
served in thousandths, the unit of the profile's defaults, so a request's values are rounded to the nearest thousandth
before their range checks, and the admitted event then holds the exact values the sampler uses; a temperature that
rounds to 0 is greedy decoding. An agentic request takes the profile's agentic top-p unless it names its own. A prompt,
its token limit and K must fit in the model's positions together, so no block a session may draft passes the context. A
request that names no seed takes 64 bits from the operating system's entropy. Once the coordinator has stopped, every
request is refused with `coordinator_stopped`, since no ring is left to serve it; a request submitted before the
coordinator serves is admitted. A request may carry a teacher-forced continuation (`TeacherForcing`) on a test ring's
coordinator alone, which the composition root builds from the process's `--test-ring`; every other ring refuses it with
`forced_continuation_not_allowed`, since its rows go to a record a served ring never keeps. Its token limit is the
continuation's length L, it names no stop token, since the continuation fixes every token, and each token is in the
vocabulary. On the verify path the session is the prompt with a limit of L; on the prefill path it is the prompt and
the continuation's first L - 1 tokens, all of it prefilled, with a limit of 1, the continuation's last token. Either
way the prompt, L and K fit in the positions as any request's do. `check` runs the same checks and refusal without
admitting, so the network adapter (`coordinator.chat_api`) can answer a refusal before it flushes a stream's headers,
and admit after. Call the endpoint from the coordinator's loop. Left out: admission control over many sessions.
"""

import secrets
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, get_args

from pluralis.contracts.profile import ExecutionProfile, TemperatureMilli, TopPMilli
from pluralis.engine.coordinator.delivery import (
    CoordinatorStoppedError,
    Delivered,
    Finished,
    FinishReason,
    SessionHandle,
)
from pluralis.engine.coordinator.role import CoordinatorRole
from pluralis.engine.executor import ForcedContinuation, SessionPolicy, TeacherPath
from pluralis.engine.ports import ArchitectureSpec
from pluralis.engine.sampling.rows import SamplingParams
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import Sink

__all__ = [
    "CoordinatorStoppedError",
    "Delivered",
    "Endpoint",
    "FinishReason",
    "Finished",
    "RefusalReason",
    "Request",
    "RequestRefused",
    "SessionHandle",
    "TeacherForcing",
    "TeacherPath",
]

# units: thousandths, the unit of the profile's sampling values
_MILLI: Final = 1_000


def _bounds(kind: object) -> tuple[int, int]:
    """The inclusive range of an annotated integer contract type, read from its msgspec metadata."""
    meta = get_args(kind)[1]
    return int(meta.ge), int(meta.le)


# why: the ranges come from the contracts' types, so a request's temperature and top-p meet the profile's bounds
_TEMPERATURE_MILLI: Final = _bounds(TemperatureMilli)
_TOP_P_MILLI: Final = _bounds(TopPMilli)
_SEED_BITS: Final = 64
# why: a session's first generation; regeneration within a session would take the next namespace
_FIRST_NAMESPACE: Final = 1


class RefusalReason(StrEnum):
    """Why the endpoint refused a request."""

    TEMPERATURE_OUT_OF_RANGE = "temperature_out_of_range"
    TOP_P_OUT_OF_RANGE = "top_p_out_of_range"
    TOP_K_UNSUPPORTED = "top_k_unsupported"
    PENALTIES_UNSUPPORTED = "penalties_unsupported"
    GRAMMAR_UNSUPPORTED = "grammar_unsupported"
    EMPTY_PROMPT = "empty_prompt"
    TOKEN_OUT_OF_VOCABULARY = "token_out_of_vocabulary"  # noqa: S105  # why: a refusal reason, not a credential
    CONTEXT_TOO_LONG = "context_too_long"
    SEED_OUT_OF_RANGE = "seed_out_of_range"
    MAX_TOKENS_INVALID = "max_tokens_invalid"
    COORDINATOR_STOPPED = "coordinator_stopped"
    FORCED_CONTINUATION_NOT_ALLOWED = "forced_continuation_not_allowed"
    FORCED_CONTINUATION_INVALID = "forced_continuation_invalid"


class RequestRefused(ValueError):
    """A request the endpoint refused, by `reason`, before anything was issued for it; `message` is the line a client
    reads, the reason's name when None."""

    def __init__(self, reason: RefusalReason, message: str | None = None) -> None:
        self.reason = reason
        super().__init__(message or f"the request is refused: {reason.value}")


@dataclass(frozen=True, slots=True, kw_only=True)
class TeacherForcing:
    """A teacher-forced request's continuation, the tokens the ring commits after the prompt whatever its rows rank
    first, and the path they take, as the drafts of decode frames or as prompt chunks."""

    continuation: tuple[int, ...]
    path: TeacherPath = TeacherPath.VERIFY


@dataclass(frozen=True, slots=True, kw_only=True)
class Request:
    """A client's request: the prompt's token ids, the token limit and the stop tokens, and the sampling options.

    `seed` is the request's 64-bit draw seed, `temperature` and `top_p` override the profile's defaults, and `agentic`
    marks an agentic turn, which takes the profile's agentic top-p. `top_k`, the penalties and `grammar` exist so a
    request that sets one is refused by name rather than served without it. `forced` is a teacher-forced request's
    continuation, served on a test ring alone.
    """

    prompt: tuple[int, ...]
    max_new_tokens: int
    stop_token_ids: tuple[int, ...] = ()
    seed: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    agentic: bool = False
    top_k: int | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    grammar: str | None = None
    forced: TeacherForcing | None = None


def _is_index(value: object, end: int) -> bool:
    """Whether a client's `value`, checked as it arrived whatever its annotation says, is an integer, not a bool, in
    [0, end)."""
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < end


def _is_count(value: object) -> bool:
    """Whether a client's `value`, checked as it arrived, is an integer, not a bool, of at least 1; NaN is not."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _is_path(value: object) -> bool:
    """Whether a client's `value`, checked as it arrived whatever its annotation says, is a `TeacherPath`, so a string
    equal to a path's value is refused rather than served as another path."""
    return isinstance(value, TeacherPath)


def _message(reason: RefusalReason) -> str | None:
    """The line a client reads for a temperature out of range, naming the range and not the value a request sent; None
    for every other reason."""
    if reason is not RefusalReason.TEMPERATURE_OUT_OF_RANGE:
        return None
    low, high = (bound / _MILLI for bound in _TEMPERATURE_MILLI)
    allowed = f"{low:g} to {high:g}"
    return f"refused: the temperature is outside {allowed} ({reason.value}); send a temperature from {allowed}"


def _milli(value: float) -> int:
    """A value that `_in_milli` admitted, in thousandths, rounded to the nearest."""
    return round(value * _MILLI)


def _in_milli(value: float, bounds: tuple[int, int]) -> bool:
    """Whether `value`, in thousandths rounded to the nearest, is inside `bounds`. A value more than a thousandth
    outside `bounds` fails before it is scaled, so no finite value overflows the scaling (1e308 would), and the rounded
    check decides every other; NaN and the infinities fail the first comparison."""
    low, high = bounds
    return (low - 1) / _MILLI <= value <= (high + 1) / _MILLI and low <= _milli(value) <= high


class Endpoint:
    """Requests in for one coordinator, checked against the model's vocabulary and positions and the profile."""

    def __init__(
        self,
        role: CoordinatorRole,
        *,
        spec: ArchitectureSpec,
        profile: ExecutionProfile,
        sink: Sink,
        test_ring: bool = False,
    ) -> None:
        self._role = role
        self._spec = spec
        self._profile = profile
        self._sink = sink
        self._test_ring = test_ring

    @property
    def spec(self) -> ArchitectureSpec:
        """The architecture of the model this endpoint serves, which its checks hold a request to."""
        return self._spec

    def room(self, prompt_length: int) -> int:
        """The most new tokens a prompt of `prompt_length` tokens may ask for: the model's positions less the prompt
        and K, so no block a session may draft passes the context; below 1 when the prompt leaves none."""
        return self._spec.max_positions - prompt_length - self._profile.draft_length

    def check(self, request: Request) -> None:
        """Refuse a request as `submit` would, raising `RequestRefused` with `session.request.refused`, and admit
        nothing either way. A request is refused once the coordinator has stopped, or when the checks refuse it."""
        reason = RefusalReason.COORDINATOR_STOPPED if self._role.stopped else self._refusal(request)
        if reason is not None:
            self._sink.emit(EventName.SESSION_REQUEST_REFUSED, reason=reason.value, prompt_count=len(request.prompt))
            raise RequestRefused(reason, _message(reason))

    def submit(self, request: Request) -> SessionHandle:
        """Admit a request and return its session's handle. Otherwise, raise `RequestRefused` with
        `session.request.refused` and issue nothing (`check`)."""
        self.check(request)
        sampling = self._profile.sampling
        temperature_milli = sampling.temperature_milli if request.temperature is None else _milli(request.temperature)
        default_top_p = sampling.agentic_top_p_milli if request.agentic else sampling.top_p_milli
        top_p_milli = default_top_p if request.top_p is None else _milli(request.top_p)
        prompt, max_new_tokens, forced = request.prompt, request.max_new_tokens, None
        if request.forced is not None:
            continuation, path = request.forced.continuation, request.forced.path
            forced = ForcedContinuation.of(prompt, continuation, path)
            if path is TeacherPath.PREFILL:
                prompt, max_new_tokens = (*prompt, *continuation[:-1]), 1
        policy = SessionPolicy(
            seed=secrets.randbits(_SEED_BITS) if request.seed is None else request.seed,
            namespace=_FIRST_NAMESPACE,
            params=SamplingParams(temperature=temperature_milli / _MILLI, top_p=top_p_milli / _MILLI),
            drafting_rule=self._profile.drafting_rule,
            draft_length=self._profile.draft_length,
            prompt_length=len(prompt),
            max_new_tokens=max_new_tokens,
            stop_token_ids=request.stop_token_ids,
            forced=forced,
        )
        return self._role.admit(prompt, policy)

    def cancel(self, session_id: str) -> None:
        """Cancel a session. Nothing more is delivered, its stream ends `cancelled`, and an ended or unknown session is
        left as it is."""
        self._role.cancel(session_id)

    def _refusal(self, request: Request) -> RefusalReason | None:
        """The first reason to refuse the request, in a fixed order, or None."""
        options = self._options_refusal(request) or self._forced_refusal(request)
        if options is not None:
            return options
        if not _is_count(request.max_new_tokens):
            return RefusalReason.MAX_TOKENS_INVALID
        if not request.prompt:
            return RefusalReason.EMPTY_PROMPT
        vocabulary = self._spec.vocab_size
        continuation = () if request.forced is None else request.forced.continuation
        tokens = (*request.prompt, *request.stop_token_ids, *continuation)
        if not all(_is_index(token, vocabulary) for token in tokens):
            return RefusalReason.TOKEN_OUT_OF_VOCABULARY
        if request.max_new_tokens > self.room(len(request.prompt)):
            return RefusalReason.CONTEXT_TOO_LONG
        return None

    def _forced_refusal(self, request: Request) -> RefusalReason | None:
        """Why a teacher-forced request can't be served: off a test ring, or a path that isn't a `TeacherPath`, a
        continuation that is empty or whose length isn't the token limit, or stop tokens; None for a request without
        one."""
        if request.forced is None:
            return None
        if not self._test_ring:
            return RefusalReason.FORCED_CONTINUATION_NOT_ALLOWED
        continuation, path = request.forced.continuation, request.forced.path
        malformed = not continuation or not _is_path(path) or len(continuation) != request.max_new_tokens
        if malformed or request.stop_token_ids:
            return RefusalReason.FORCED_CONTINUATION_INVALID
        return None

    @staticmethod
    def _options_refusal(request: Request) -> RefusalReason | None:  # noqa: PLR0911  # why: one return per reason
        """The first sampling option the request names that the sampler does not serve, or that is out of range."""
        if request.top_k is not None:
            return RefusalReason.TOP_K_UNSUPPORTED
        penalties = (request.repetition_penalty, request.presence_penalty, request.frequency_penalty)
        if any(penalty is not None for penalty in penalties):
            return RefusalReason.PENALTIES_UNSUPPORTED
        if request.grammar is not None:
            return RefusalReason.GRAMMAR_UNSUPPORTED
        temperature, top_p = request.temperature, request.top_p
        if temperature is not None and not _in_milli(temperature, _TEMPERATURE_MILLI):
            return RefusalReason.TEMPERATURE_OUT_OF_RANGE
        if top_p is not None and not _in_milli(top_p, _TOP_P_MILLI):
            return RefusalReason.TOP_P_OUT_OF_RANGE
        if request.seed is not None and not _is_index(request.seed, 1 << _SEED_BITS):
            return RefusalReason.SEED_OUT_OF_RANGE
        return None
