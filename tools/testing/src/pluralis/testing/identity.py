"""The identity check: the same prompts served at the greedy setting with drafting on and with drafting off commit the
same tokens.

The precedent is the previous harness's `v4ring/identity.py`, whose 18 panel prompts gave 18 of 18 identical on V4
Flash. Its provenance rules are kept. The two runs prove from their own records that they are this experiment: both
served one model, every request at the greedy setting, temperature 0 with a greedy test ring's top-p
(`GREEDY_TEMPERATURE`, `GREEDY_TOP_P`), as each request's own line records it, the drafting run's ring drafted (K above
0, and some round offered a draft, none more than K), the plain run's did not (K = 0, and no round offered one), K
within what the driver serves (0 to MAX_DRAFT_LENGTH, `bench_args.draft_length`), refused when the run is read
otherwise, and both served the same requests, each once, with the same prompt (its digest), token limit and seed, and
stopped them at the same stop tokens. Two plain runs, two drafting runs, a sampled run, or runs of another model or
other prompts under the same ids would agree for the wrong reasons or differ for the wrong reasons, so each is refused
before any token is compared. Each run's records are read strictly (`read_run`): a field missing or of another type is
refused by msgspec naming it, a request file that holds fewer or more lines than its result counts is refused by name,
and so is a request whose tokens are not the whole stream its own line describes (`unfinished`): its committed count,
its decode rounds' committed tokens after the prefill's first and its finish, at its token limit or on a stop token
within it, each agree with its tokens, a cancelled request is no finished stream, and the engine's stop rule holds for
the run's stop tokens: a stream ends at its first one, a stop finish ends on one, and a finish at the limit ends on
none. Then each request's tokens are compared, and the first index where they differ is reported, a stream that ends
early differing at its end. The check passes only with no refusal and no divergence. Left out: the target's top-two
logit gap at a divergence, which tells a near-tie the exactness policy allows from a defect. The ring's records hold no
logits, so it waits for a teacher-forced pass of the one-process reference over the divergent prefix."""

import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Final

import msgspec

from pluralis.cli.workload import PromptDigest
from pluralis.contracts.limits import MAX_DRAFT_LENGTH
from pluralis.contracts.plan import TokenId
from pluralis.engine.coordinator.delivery import FinishReason
from pluralis.testing.manifests import profile

# units: thousandths, the unit of a profile's sampling values and of the admitted event's temperature_milli and
# top_p_milli
MILLI: Final = 1000
# why: a greedy test ring's sampling, as its profile gives it (`profile(test_ring_greedy=True)`, the decision
# "temperature 0 for test rings"): temperature 0, under which the sampler takes each row's argmax, and the profile's
# top-p, which temperature 0 leaves unused; a request names neither and takes both, as its line records them
GREEDY_SAMPLING: Final = profile(test_ring_greedy=True).sampling
GREEDY_TEMPERATURE: Final = GREEDY_SAMPLING.temperature_milli / MILLI
GREEDY_TOP_P: Final = GREEDY_SAMPLING.top_p_milli / MILLI
REQUESTS_FILE: Final = "requests.jsonl"
RESULT_FILE: Final = "result.json"
IDENTITY_FILE: Final = "identity.json"
EXIT_PASS, EXIT_FAIL = 0, 1

type Key = tuple[str, int]
# why: a count a request line records, never below zero, and a token limit, at least one token
type Count = Annotated[int, msgspec.Meta(ge=0)]
type Limit = Annotated[int, msgspec.Meta(ge=1)]
# why: K as the driver serves it, 0 for plain decoding up to the frame format's MAX_DRAFT_LENGTH
type DraftLength = Annotated[int, msgspec.Meta(ge=0, le=MAX_DRAFT_LENGTH)]


class ServedRequest(msgspec.Struct, frozen=True, kw_only=True):
    """The fields of one request line of a run that the check reads, each required: the request's identity, its
    prompt's digest, its token limit, sampling and seed, its tokens, their count and how the stream finished
    (`FinishReason`'s values), and its decode rounds as (drafted, kept, committed)."""

    id: str
    occurrence: int
    prompt_sha256: PromptDigest
    max_new_tokens: Limit
    temperature: float | None
    top_p: float | None
    seed: int
    tokens: tuple[TokenId, ...]
    committed: Count
    finish: FinishReason
    rounds: tuple[tuple[Count, Count, Count], ...]


class RunSettings(msgspec.Struct, frozen=True, kw_only=True):
    """The settings a run's result records: K, the drafts a round, and the token ids its requests stopped at."""

    draft_length: DraftLength
    stop_token_ids: tuple[Count, ...]


class RunManifest(msgspec.Struct, frozen=True, kw_only=True):
    """The ring a run's result records: the model it served."""

    model_id: str


class RunResult(msgspec.Struct, frozen=True, kw_only=True):
    """The part of a run's result the check reads, each field required: the settings, the ring and the count of
    requests served."""

    settings: RunSettings
    manifest: RunManifest
    requests: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Run:
    """A run's result and its served requests, in order."""

    result: RunResult
    requests: tuple[ServedRequest, ...]


class RunRecordError(ValueError):
    """A run's records that do not agree with each other, such as a request file cut short of its result's count."""

    def __init__(self, folder: Path, why: str) -> None:
        super().__init__(f"{folder}: {why}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Divergence:
    """A request whose two streams differ, from token `index` on; the streams' lengths."""

    id: str
    occurrence: int
    index: int
    on_tokens: int
    off_tokens: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Identity:
    """The check's outcome: why the runs are not this experiment, the requests compared and identical, and each
    divergence."""

    refusals: tuple[str, ...]
    compared: int
    identical: int
    divergences: tuple[Divergence, ...]

    @property
    def passed(self) -> bool:
        """No refusal and no divergence."""
        return not self.refusals and not self.divergences


def read_run(folder: Path) -> Run:
    """A run's result and its requests from its request lines, each decoded strictly; `RunRecordError` when the
    request lines are not as many as the result counts, or a request's tokens are not its whole stream."""
    result = msgspec.json.decode((folder / RESULT_FILE).read_bytes(), type=RunResult)
    lines = (folder / REQUESTS_FILE).read_bytes().splitlines()
    requests = msgspec.json.decode(b"[" + b",".join(lines) + b"]", type=tuple[ServedRequest, ...])
    if len(requests) != result.requests:
        why = f"{REQUESTS_FILE} holds {len(requests)} request lines; its result counts {result.requests}"
        raise RunRecordError(folder, why)
    stops = result.settings.stop_token_ids
    if broken := [why for request in requests if (why := unfinished(request, stops)) is not None]:
        raise RunRecordError(folder, "; ".join(broken))
    return Run(result=result, requests=requests)


def unfinished(request: ServedRequest, stop_token_ids: Sequence[int]) -> str | None:
    """Why a request's tokens are not the whole stream its own line describes, or None when they are: it holds a token,
    each decode round keeps no more drafts than it drafted and commits one to its kept drafts and one more, each round
    before its stream's last, which the coordinator may trim, commits exactly its kept drafts and one more, the count
    it committed, its rounds' committed tokens after the first, which its prefill commits, and its finish, at its token
    limit or on a stop token within it, each agree with its tokens; and the engine's stop rule (`sampling.stop`) holds
    for its run's `stop_token_ids`: no stop token but its last, a stop finish on one, and none at a limit's finish,
    which a stop token there would have named."""
    count, limit = len(request.tokens), request.max_new_tokens
    stops = [index for index, token in enumerate(request.tokens) if token in stop_token_ids]
    on_stop = bool(stops) and stops[-1] == count - 1
    early = stops[:-1] if on_stop else stops
    decoded = sum(committed for _, _, committed in request.rounds)
    last = len(request.rounds) - 1
    # why: a round commits its kept drafts and the target's own next token; only a stream's last round, which the
    # coordinator trims at the limit or a stop token, may commit fewer
    unsound = [
        index
        for index, (drafted, kept, committed) in enumerate(request.rounds)
        if kept > drafted or not 1 <= committed <= kept + 1 or (index < last and committed != kept + 1)
    ]
    problems = [
        *(["holds no token"] if count == 0 else []),
        *(
            [
                (
                    f"its decode rounds {unsound} keep more than they drafted or commit other than 1 to kept + 1, "
                    "kept + 1 before the last"
                )
            ]
            if unsound
            else []
        ),
        *([f"committed {request.committed}"] if request.committed != count else []),
        *([f"its decode rounds committed {decoded} after the first"] if count and decoded != count - 1 else []),
        *(["was cancelled"] if request.finish is FinishReason.CANCELLED else []),
        *(
            [f"finished at its limit of {limit}"]
            if request.finish is FinishReason.MAX_TOKENS and count != limit
            else []
        ),
        *(
            [f"stopped outside 1 to its limit of {limit}"]
            if request.finish is FinishReason.STOP_TOKEN and not 0 < count <= limit
            else []
        ),
        *([f"a stop token at {early} before its end"] if early else []),
        *(
            ["stopped on a token that is no stop token"]
            if request.finish is FinishReason.STOP_TOKEN and count and not on_stop
            else []
        ),
        *(["finished at its limit on a stop token"] if request.finish is FinishReason.MAX_TOKENS and on_stop else []),
    ]
    return f"{request.id}#{request.occurrence} holds {count} tokens but {', '.join(problems)}" if problems else None


def first_divergence(on: Sequence[int], off: Sequence[int]) -> int | None:
    """The first index where the streams differ, or where the shorter one ends; None when they are equal."""
    index = next((i for i, (a, b) in enumerate(zip(on, off, strict=False)) if a != b), None)
    if index is not None or len(on) == len(off):
        return index
    return min(len(on), len(off))


def refusals(on: Run, off: Run) -> list[str]:
    """Why the two runs are not the greedy drafting-on and drafting-off pair of one experiment, or nothing when they
    are."""
    found: list[str] = []
    models = (on.result.manifest.model_id, off.result.manifest.model_id)
    if models[0] != models[1]:
        found.append(f"the runs served different models: {models[0]} and {models[1]}")
    for side, run in (("on", on), ("off", off)):
        if any((r.temperature, r.top_p) != (GREEDY_TEMPERATURE, GREEDY_TOP_P) for r in run.requests):
            found.append(f"the {side} run did not serve the greedy setting")
        keys = [(r.id, r.occurrence) for r in run.requests]
        if len(set(keys)) != len(keys):
            found.append(f"the {side} run served a request more than once")
        if any(drafted > run.result.settings.draft_length for r in run.requests for drafted, _, _ in r.rounds):
            found.append(f"the {side} run drafted more than its K in a round")
    drafted_on = any(drafted for r in on.requests for drafted, _, _ in r.rounds)
    drafted_off = any(drafted for r in off.requests for drafted, _, _ in r.rounds)
    if on.result.settings.draft_length == 0 or not drafted_on:
        found.append("the on run drafted nothing")
    # why: each request the drafting run decoded is drafting evidence of its own, as the precedent's per-request check
    # holds it (v4ring/identity.py:127); a request its prefill's token finished decoded nothing to draft
    if undrafted := [f"{r.id}#{r.occurrence}" for r in on.requests if r.rounds and not any(d for d, _, _ in r.rounds)]:
        found.append(f"the on run decoded {', '.join(undrafted)} without drafting in any round")
    if off.result.settings.draft_length != 0 or drafted_off:
        found.append("the off run drafted")
    if on.result.settings.stop_token_ids != off.result.settings.stop_token_ids:
        found.append("the runs stopped their requests at different stop tokens")
    prompts_on = {(r.id, r.occurrence): r.prompt_sha256 for r in on.requests}
    prompts_off = {(r.id, r.occurrence): r.prompt_sha256 for r in off.requests}
    changed = sorted(
        f"{i}#{n}" for i, n in prompts_on.keys() & prompts_off.keys() if prompts_on[i, n] != prompts_off[i, n]
    )
    if changed:
        found.append(f"the runs served different prompts for {', '.join(changed)}")
    limits_on = {(r.id, r.occurrence): (r.max_new_tokens, r.seed) for r in on.requests}
    limits_off = {(r.id, r.occurrence): (r.max_new_tokens, r.seed) for r in off.requests}
    if limits_on != limits_off:
        found.append("the runs served different requests, token limits or seeds")
    return found


def compare(on: Run, off: Run) -> Identity:
    """The identity of the drafting run `on` against the plain run `off`."""
    refused = refusals(on, off)
    if refused:
        return Identity(refusals=tuple(refused), compared=0, identical=0, divergences=())
    plain: dict[Key, ServedRequest] = {(r.id, r.occurrence): r for r in off.requests}
    divergences: list[Divergence] = []
    for request in on.requests:
        other = plain[request.id, request.occurrence]
        index = first_divergence(request.tokens, other.tokens)
        if index is not None:
            divergences.append(
                Divergence(
                    id=request.id,
                    occurrence=request.occurrence,
                    index=index,
                    on_tokens=len(request.tokens),
                    off_tokens=len(other.tokens),
                )
            )
    compared = len(on.requests)
    return Identity(
        refusals=(), compared=compared, identical=compared - len(divergences), divergences=tuple(divergences)
    )


def main(on_dir: Path, off_dir: Path) -> int:
    """Compare the two runs, write `identity.json` beside the drafting run's records and one line to stdout; exit 0
    when the check passes."""
    found = compare(read_run(on_dir), read_run(off_dir))
    report = asdict(found) | {"passed": found.passed}
    (on_dir / IDENTITY_FILE).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"identity: {found.identical} of {found.compared} identical, {len(found.divergences)} divergent, "
        f"refused: {'; '.join(found.refusals) or 'nothing'}\n"
    )
    return EXIT_PASS if found.passed else EXIT_FAIL
