"""A preregistration: what `reproduce PREREG.json` measures, the record of a measured run without its results. It is
JSON, version 1, decoded strictly, so an unknown field is refused rather than ignored: the record's name, which labels
its boxes (`rental.PURPOSE`); the model; the earliest commit its run accepts, since its boxes run this command's own
commit, which must be it or a later one unless the release publishes its record (`reproduce.refusal`); the ring's stage
count, a head and a tail at least, which the model's layers bound (`ring_cut.cut_refusal`), its K and its transport;
the seed's own options; each workload by its name, a path relative to the preregistration's folder with its SHA-256;
the rule a check part meets; the parts in the order they run, each a workload with its own sampling, token limit, K,
drafting rule, decode keep-warm and bench options where it names them; and the spend the operator approved, which the
vast balance must cover. A part's `keep_warm` starts its stages with their decode keep-warm on (true) or off (false),
and one that leaves it out runs the transport's production switch (`pluralis.transport.DECODE_KEEP_WARM`), so two parts
on one ring can differ in it alone.

`read_prereg` refuses, before anything rents, a file that doesn't read or decode, a part named twice, a part naming a
workload the preregistration lacks, a check part without a check rule, more than one TTFT part, a temperature or top-p
the coordinator wouldn't admit (`ring_args.admitted`), a keep-warm turned on for a transport whose links never pad, a
seed option the run sets itself (`up_inputs.taken_options`), and a workload whose bytes don't match their SHA-256. Each
refusal is one line, `refused: <reason>; <action>`.
"""

import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

import msgspec

from pluralis.cli.blocks import ARM_NAME
from pluralis.cli.placement.choice import MIN_RING
from pluralis.cli.rental import PURPOSE
from pluralis.cli.ring_args import TEMPERATURE_MILLI, TOP_P_MILLI, admitted
from pluralis.cli.up_inputs import SET_BY_REPRODUCE, taken_options
from pluralis.contracts.limits import MAX_DRAFT_LENGTH
from pluralis.contracts.transports import KEYED, TRANSPORTS

VERSION: Final = 1
# units: bytes. A preregistration is a page of JSON; past this it's no preregistration, and nothing larger is read
PREREG_BYTES: Final = 1 << 20
SHA256: Final = r"\A[0-9a-f]{64}\Z"
COMMIT: Final = r"\A[0-9a-f]{40}\Z"


class Workload(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A workload as the preregistration names it: its path, relative to the preregistration's folder, and the
    SHA-256 of its bytes."""

    path: str
    sha256: Annotated[str, msgspec.Meta(pattern=SHA256)]


class CheckRule(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The rule each check part meets before the next part starts: E[C], the expected committed tokens a round, at or
    over `min_e_c` in every prompt class."""

    min_e_c: Annotated[float, msgspec.Meta(ge=0)]


class PartAsked(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A part as the preregistration asks it: its name, which names its folder; its workload by name; and what it sets
    for every request or for its ring, each left out for the workload's or the ring's own; whether it is the TTFT part,
    whose first tokens the record buckets, and whether it is a check part."""

    name: Annotated[str, msgspec.Meta(pattern=ARM_NAME)]
    workload: str
    temperature: float | None = None
    top_p: float | None = None
    max_new_tokens: Annotated[int, msgspec.Meta(ge=1)] | None = None
    draft_length: Annotated[int, msgspec.Meta(ge=0, le=MAX_DRAFT_LENGTH)] | None = None
    drafting_rule: Literal["sampled", "point-mass"] | None = None
    keep_warm: bool | None = None
    endpoint: bool = False
    frame_digests: bool = False
    ttft: bool = False
    check: bool = False


class Prereg(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A preregistration as decoded (the module's fields), version 1."""

    version: Literal[1]
    name: Annotated[str, msgspec.Meta(pattern=PURPOSE.pattern)]
    model: str
    commit: Annotated[str, msgspec.Meta(pattern=COMMIT)]
    stages: Annotated[int, msgspec.Meta(ge=MIN_RING)]
    draft_length: Annotated[int, msgspec.Meta(ge=1, le=MAX_DRAFT_LENGTH)]
    transport: str = "tls"
    seed_options: tuple[str, ...] = ()
    workloads: dict[str, Workload]
    check: CheckRule | None = None
    parts: Annotated[tuple[PartAsked, ...], msgspec.Meta(min_length=1)]
    expected_usd: Annotated[float, msgspec.Meta(gt=0)]


@dataclass(frozen=True, slots=True, kw_only=True)
class Read:
    """A preregistration read and checked: its file, or the name of the published record that holds it, its bytes and
    their SHA-256, what it decodes to, and each workload's file by its name, its bytes proven to be the ones it
    names."""

    path: Path
    data: bytes
    sha256: str
    prereg: Prereg
    workloads: dict[str, Path]

    def part(self, name: str) -> PartAsked:
        """The part named `name`."""
        return next(part for part in self.prereg.parts if part.name == name)


class PreregError(Exception):
    """A preregistration refused before anything rents: why, and what to do, the one line the command says."""

    def __init__(self, reason: str, action: str) -> None:
        super().__init__(f"refused: {reason}; {action}")


def read_prereg(path: Path) -> Read:
    """The preregistration in `path`, read and checked as the module says; `PreregError` for one refused."""
    try:  # boundary: the operator's preregistration and workloads: missing, unreadable, or not a preregistration
        return checked(path)
    except OSError as error:
        reason = f"{error.filename} doesn't read ({error.strerror})"
        raise PreregError(reason, "give the preregistration and the workloads it names") from error
    except msgspec.DecodeError as error:
        reason = f"{path} isn't a preregistration ({error})"
        raise PreregError(reason, "fix the field it names") from error


def checked(path: Path) -> Read:
    """The preregistration in `path` read, decoded and checked, each workload's bytes against the SHA-256 it names;
    `PreregError` for one refused, `OSError` for a file that doesn't read and `msgspec.DecodeError` for JSON that
    isn't a preregistration."""
    with path.open("rb") as file:
        data = file.read(PREREG_BYTES + 1)
    if len(data) > PREREG_BYTES:
        reason = f"{path} is over {PREREG_BYTES // 1024} KiB"
        raise PreregError(reason, "give the preregistration's JSON")
    prereg = msgspec.json.decode(data, type=Prereg)
    if problems := prereg_problems(prereg):
        reason = f"{path}: {'; '.join(problems)}"
        raise PreregError(reason, "fix the preregistration")
    workloads = {name: (path.parent / workload.path) for name, workload in prereg.workloads.items()}
    for name, workload in prereg.workloads.items():
        with workloads[name].open("rb") as file:
            found = hashlib.file_digest(file, "sha256").hexdigest()
        if found != workload.sha256:
            reason = (
                f"the workload {name}, {workloads[name]}, has SHA-256 {found[:12]}, not the {workload.sha256[:12]} "
                f"{path} names"
            )
            raise PreregError(reason, "give the workload the preregistration was written for")
    return Read(path=path, data=data, sha256=hashlib.sha256(data).hexdigest(), prereg=prereg, workloads=workloads)


def prereg_problems(prereg: Prereg) -> list[str]:
    """What a decoded preregistration can't serve as written: each problem the module names, but the workloads'
    bytes."""
    twice = sorted(name for name, count in Counter(part.name for part in prereg.parts).items() if count > 1)
    problems = [f"the part {name} is named twice" for name in twice]
    if prereg.transport not in KEYED:
        problems.append(f"the transport {prereg.transport} is none of {', '.join(KEYED)}")
    if taken := taken_options(prereg.seed_options, SET_BY_REPRODUCE, passed=frozenset()):
        problems.append(f"its seed options {', '.join(taken)} are the preregistration's own fields or set by the run")
    if sum(part.ttft for part in prereg.parts) > 1:
        problems.append("more than one part is the TTFT part")
    for part in prereg.parts:
        if part.workload not in prereg.workloads:
            problems.append(f"the part {part.name} names the workload {part.workload}, which it lacks")
        if part.check and prereg.check is None:
            problems.append(f"the part {part.name} is a check part, and no check rule is given")
        if part.temperature is not None and not admitted(part.temperature, TEMPERATURE_MILLI):
            problems.append(
                f"the part {part.name}'s temperature {part.temperature:g} isn't one the coordinator admits"
            )
        if part.top_p is not None and not admitted(part.top_p, TOP_P_MILLI):
            problems.append(f"the part {part.name}'s top-p {part.top_p:g} isn't one the coordinator admits")
        if part.keep_warm and prereg.transport in TRANSPORTS and not TRANSPORTS[prereg.transport].keeps_warm:
            problems.append(
                f"the part {part.name} turns the decode keep-warm on, and {prereg.transport} links never pad"
            )
    return problems
