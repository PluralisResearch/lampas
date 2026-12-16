"""A session's committed tokens stop after its first stop token, or at its token limit.

A round's verdict commits one or more tokens. A stop token ends the session after it, and the tokens after it in the
same round are not delivered; the token limit cuts the same way. The tail reads the cut to draft no block for a
session that ends, and the coordinator to deliver and record what it applied; both call this one function, so the two
agree on where every session ends. When one token both is a stop token and reaches the limit, the stop token names
the end, since the model chose it.

Precedent: vLLM v1's `check_stop` (`vllm/v1/core/sched/utils.py`), which ends a request at a stop token id or at its
`max_tokens` after each new token, and the scheduler's loop over a round's new tokens, which drops the ones after the
stop. Left out: stop strings, which need a tokenizer, and vLLM's context-length stop, which the coordinator's
admission makes unreachable here (a request's prompt, token limit and K fit in the model's positions).
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from enum import StrEnum


class EndReason(StrEnum):
    """A cut ends its session on a committed stop token, or at the token limit."""

    STOP_TOKEN = "stop_token"  # noqa: S105  # why: an end reason, not a credential
    MAX_TOKENS = "max_tokens"


@dataclass(frozen=True, slots=True, kw_only=True)
class Cut:
    """The tokens of a round the session takes, in order, and why the session ends after them, or None when it goes
    on."""

    applied: tuple[int, ...]
    reason: EndReason | None


def cut(tokens: Sequence[int], *, committed_count: int, max_new_tokens: int, stop_token_ids: Collection[int]) -> Cut:
    """The cut of a round's committed `tokens` for a session that has committed `committed_count` tokens before them.
    It runs up to and including the first stop token, and at most up to `max_new_tokens` in all."""
    applied: list[int] = []
    for token in tokens[: max(max_new_tokens - committed_count, 0)]:
        applied.append(token)
        if token in stop_token_ids:
            return Cut(applied=tuple(applied), reason=EndReason.STOP_TOKEN)
    if committed_count + len(applied) >= max_new_tokens:
        return Cut(applied=tuple(applied), reason=EndReason.MAX_TOKENS)
    return Cut(applied=tuple(applied), reason=None)
