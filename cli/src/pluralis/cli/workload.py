"""The benchmark's workload: requests in the previous harness's JSONL format, one object per line.

The format is the one the 2026-10-01 V4 Flash run froze (schema `v4ring-workload-deep/1`). A line names a request by
`id` and `occurrence`, its prompt class by `gates_label` (the classes fixed before measurement: prose, reasoning, novel
code and canonical code), the prompt's token ids, the request's seed, `max_new` tokens, `temp` and `top_p`, and whether
it belongs to the identity panel (`panel`). The reader takes those fields, each of its type, and leaves the others
(`prompt_text`, `dataset`, `block` and the rest) unread; a line without one of them, with one of another type or with
an empty prompt is refused with msgspec's `DecodeError`, whose path `$[i]` names line i + 1, and a request, an id and
an occurrence, named on more than one line with `RepeatedRequestError`, since a run would weigh it twice or serve two
prompts as one. `fit` makes a workload a small model can serve from one written for a large one, keeping every field it
reads but the prompt, whose token ids are taken modulo the model's vocabulary and cut to its first `max_prompt_tokens`;
such a workload proves mechanics only, and no rate from it is performance. A line whose class starts with WARMUP_PREFIX
warms its prompt length's first use: its times stay in its records and its own class, and the first-token buckets of
the measured requests leave it out (`metrics.first_tokens`).
"""

import hashlib
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Final

import msgspec

# why: the class a warm-up line's label starts with, so every reader tells it from a measured one
WARMUP_PREFIX: Final = "warmup-"


class WorkloadRequest(msgspec.Struct, frozen=True, kw_only=True):
    """One request of a workload, with the fields of the previous harness's line that the driver reads: through the
    endpoint (`bench run --endpoint`), its conversation is its `messages` and `tools`, OpenAI's wire format, or one
    user message of its `prompt_text`, and `prompt_ids` the ids the endpoint must render it to."""

    id: str
    occurrence: int = 0
    gates_label: str
    prompt_ids: Annotated[tuple[int, ...], msgspec.Meta(min_length=1)]
    seed: int
    max_new: int
    temp: float
    top_p: float
    panel: bool = False
    prompt_text: str | None = None
    messages: tuple[dict[str, Any], ...] | None = None
    tools: tuple[dict[str, Any], ...] = ()


# why: a prompt's digest as a request's record holds it (`prompt_digest`), a SHA-256 in its 64 lowercase hex digits,
# so a record whose digest is empty, cut short or anything else is refused naming the field when it is read; \A and
# \Z anchor the whole string, since $ also matches before a trailing newline
type PromptDigest = Annotated[str, msgspec.Meta(pattern=r"\A[0-9a-f]{64}\Z")]


def prompt_digest(prompt_ids: Sequence[int]) -> PromptDigest:
    """The SHA-256 of a prompt's token ids, written in decimal and joined by commas, as a request's record names the
    prompt it served, so two runs can show they served the same prompt without holding it twice."""
    return hashlib.sha256(",".join(map(str, prompt_ids)).encode()).hexdigest()


class RepeatedRequestError(ValueError):
    """A workload that names one request, its id and occurrence, on more than one line."""

    def __init__(self, path: Path, repeated: Sequence[str]) -> None:
        super().__init__(f"{path}: {', '.join(repeated)} each named on more than one line, so no request is served")


def read_workload(path: Path) -> list[WorkloadRequest]:
    """Every request of the workload file, in file order; `msgspec.DecodeError` naming `$[i]`, line i + 1, for a line
    the reader refuses, and `RepeatedRequestError` naming each request on more than one line."""
    lines = path.read_bytes().splitlines()
    requests = msgspec.json.decode(b"[" + b",".join(lines) + b"]", type=list[WorkloadRequest])
    named = Counter(f"{request.id}#{request.occurrence}" for request in requests)
    if repeated := sorted(key for key, count in named.items() if count > 1):
        raise RepeatedRequestError(path, repeated)
    return requests


def fit(requests: Sequence[WorkloadRequest], *, vocab_size: int, max_prompt_tokens: int) -> list[WorkloadRequest]:
    """The requests with each prompt's token ids taken modulo `vocab_size` and cut to its first `max_prompt_tokens`,
    every other field kept."""
    return [
        msgspec.structs.replace(
            request, prompt_ids=tuple(token % vocab_size for token in request.prompt_ids[:max_prompt_tokens])
        )
        for request in requests
    ]


def write_workload(requests: Sequence[WorkloadRequest], path: Path) -> Path:
    """Write the requests as a workload file in the same format, one object per line, and return its path."""
    encoder = msgspec.json.Encoder()
    path.write_bytes(b"".join(encoder.encode(request) + b"\n" for request in requests))
    return path
