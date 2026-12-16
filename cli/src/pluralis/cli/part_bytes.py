"""The most a part's records may hold, derived from the part: the bound on each file its tail copies home and the
bound on all of them the laptop unpacks.

A part's records grow with its ring's stages and its workload, so a bound set apart from both refuses a long part's
records. Each stage, the tail among them, writes its box samples, which its sampler stops at SAMPLES_BYTES; its
events, a fixed part as it starts and a line a request; and, when the part records them, its frame digests, two lines
a round. The tail also writes a round record a round and a request line a request. A round is a prompt chunk or a
decode step, so a request takes at most its prompt's chunks at the ring's prefill chunk and one round for each token
it may add. Each bound below is at least twice the largest size its file or line reached on V4 Pro's 11-stage ring and
MiMo's 8-stage one, with one row a round, since a part serves its requests one at a time.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli.plan import read_plan
from pluralis.cli.prereg import PartAsked, Prereg
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_part import ASKED, PART_COPY_BYTES, WORKLOAD
from pluralis.cli.runs import RING

PLAN: Final = "plan.json"
RECORD_FILE: Final = "record.json"

# units: bytes. The sampler's bound on a box's samples file (`box_samples.Sampling.max_bytes`), which the CLI can't
# import; a test holds the sampler's bound no larger
SAMPLES_BYTES: Final = 32 * 2**20
# units: bytes. A stage's events as it starts and its record's manifests: 0.12 MB on a Pro stage, most of it the
# bindings of its graphs
STAGE_BYTES: Final = 2**20
# units: bytes. A stage's events a request: 1.3 kB on MiMo's tail, which also writes the part's result
REQUEST_EVENT_BYTES: Final = 4096
# units: bytes. A round record: at most 940 B on MiMo's 8 stages and 1,168 B on Pro's 11, so 332 B and 76 B a stage
ROUND_BYTES, ROUND_STAGE_BYTES = 640, 160
# units: bytes. A stage's frame digests a round: two lines of at most 156 B on MiMo's check part
DIGEST_BYTES: Final = 640
# units: bytes. A request line: at most 1,063 B and 12 B for each token it may add, on MiMo's and Pro's parts
REQUEST_BYTES, TOKEN_BYTES = 4096, 24


class _Request(msgspec.Struct, frozen=True):
    """What a workload's line says of its request's size (`workload.WorkloadRequest`): its prompt's token ids and the
    most tokens it may add."""

    prompt_ids: tuple[int, ...]
    max_new: int


@dataclass(frozen=True, slots=True)
class Bounds:
    """The most one file of a part's records holds, which its tail's end pack and minute pulls copy home within
    (`ring_part.brought_home`, `part_pull.pulled`), never under PART_COPY_BYTES; and the most all of them hold
    unpacked, which the laptop reads them within (`record.unpacked`)."""

    file_bytes: int
    total_bytes: int


# units: bytes. A standalone ring-run part uses its end pull's fixed file bound and as much again for the archive.
SESSION_BOUNDS: Final = Bounds(file_bytes=PART_COPY_BYTES, total_bytes=2 * PART_COPY_BYTES)


class _Run(msgspec.Struct, frozen=True):
    """The part settings a reproduce record keeps even when its preregistration has since moved."""

    preregistration: Prereg


def bounds_for(ring_dir: Path, name: str) -> Bounds:
    """The bounds of a saved reproduce part, or the standalone ring-run part's fixed copy bounds."""
    record = ring_dir.parent / RECORD_FILE
    if ring_dir.name == RING and record.is_file():
        parts = msgspec.json.decode(record.read_bytes(), type=_Run).preregistration.parts
        if (asked := next((part for part in parts if part.name == name), None)) is not None:
            return kept_bounds(ring_dir, asked)
    return SESSION_BOUNDS


def file_data(path: Path, limit: int) -> bytes:
    """The bytes of a request file within its part's own file bound."""
    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size <= limit:
            return handle.read(size)
    reason = f"{path} holds more than {limit} B, the most one file of its part's records may hold"
    raise PreconditionError(reason)


def bounds_of(workload: Path, ring_dir: Path, asked: PartAsked) -> Bounds:
    """The bounds of the part `asked` serving the whole `workload` on the session in `ring_dir`, whose plan names its
    ring's stages and prefill chunk: each stage's samples, events and frame digests, the tail's round records and its
    request lines, each request's rounds at most its prompt's chunks and the tokens it may add, the part's own limit
    on those when it sets one."""
    plan, lines = read_plan(ring_dir / PLAN), workload.read_bytes().splitlines()
    requests = [msgspec.json.decode(line, type=_Request) for line in lines if line.strip()]
    chunk, stages = plan.prefill_chunk_positions, len(plan.partition)
    added = sum(asked.max_new_tokens or request.max_new for request in requests)
    rounds = sum(-(-len(request.prompt_ids) // chunk) for request in requests) + added
    round_records = rounds * (ROUND_BYTES + stages * ROUND_STAGE_BYTES)
    records = len(requests) * REQUEST_BYTES + added * TOKEN_BYTES
    digests = rounds * DIGEST_BYTES if asked.frame_digests else 0
    stage = [SAMPLES_BYTES, STAGE_BYTES + len(requests) * REQUEST_EVENT_BYTES, digests]
    return Bounds(
        file_bytes=max(PART_COPY_BYTES, round_records, records, *stage),
        total_bytes=stages * sum(stage) + round_records + records,
    )


def kept_bounds(ring_dir: Path, asked: PartAsked) -> Bounds:
    """The bounds of the part `asked` as its folder in `ring_dir` keeps its workload (`ring_part.sent_part`): the
    whole one it was asked to serve, its ASKED copy when it resumed an earlier part and its WORKLOAD copy otherwise."""
    folder = ring_dir / "parts" / asked.name
    whole = folder / ASKED
    return bounds_of(whole if whole.is_file() else folder / WORKLOAD, ring_dir, asked)
