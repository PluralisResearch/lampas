"""The rings that served a part, as its record keeps them (`record.Served.ring`): what each attempt left of the ring
it ran on, and the part's label and decode rounds over the attempts whose requests it counts.

A part resumed after its ring was lost mid-part (`part_resume`) counts the requests of two rings or more, and its
classes' rates pool them all, so a figure that belongs to a ring comes from every ring that served the part, never from
the last alone. Each attempt's ring is described once, from what the attempt left in its own session's folder, when its
entry is written: its label, why and the bar its gate held it to, those its `bench run` wrote in its result, or, for a
ring lost before that run ended, which writes its result only at its end, the label `metrics.run_label` gives the two
files the run labels its ring from, the gate record the part was sent behind (`ring_part.HOPS`) and the session's plan,
and that gate's bar; and its decode rounds attributed (`attribution.ring_attribution`) from the tail's round records,
the whole lines a minute pull brought home among them. That label is the one every reader of a run's records gives a
ring (`gate_label`): `rejudge` reads the same gate copy, only as the bytes the part's record names by SHA-256, and a
gate written before gates recorded each stage's cluster takes them from its run's seed, each the entry it was made
from (`clustered`). An attempt that recorded none of the part's requests left nothing the part counts, so it is left
out. The part is a validation only when every ring whose requests it counts is one, each other ring's reasons kept, an
earlier one's naming its run; and its decode rounds pool those rings' by their rounds (`attribution.pooled`), none
when one ring has none, so a class's rate is projected with the round and lap of the rings that served its requests
(`judge.projected`).

The precedent is `bench compare` (`pluralis.testing.compare`), which combines a plan's runs the same way: a working
check when any run is one, each run's reasons under its name, and their attributions pooled by their rounds.
"""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import msgspec

from pluralis.cli import attribution, metrics
from pluralis.cli.bench_report import PartError
from pluralis.cli.bench_results import RESULT_FILE, RING_DIR, ROUND_RECORDS
from pluralis.cli.link_shape import read_part_gate
from pluralis.cli.part_resume import PLAN
from pluralis.cli.placement import entries, records, sites
from pluralis.cli.placement.choice import Bar
from pluralis.cli.placement.records import Gate
from pluralis.cli.placement.seed_records import Seed
from pluralis.cli.ring_part import HOPS
from pluralis.cli.runs import PLACE
from pluralis.contracts.round_record import decode_round_record


class Ring(msgspec.Struct, frozen=True, kw_only=True):
    """The ring one attempt of a part ran on, as the attempt left it: its label and why, the bar its gate held it to
    (None without a gate, or from a result written before results named it), and its decode rounds attributed, None
    without one."""

    label: metrics.Label
    label_reasons: tuple[str, ...]
    bar: Bar | None = None
    attributed: attribution.Attribution | None


class Serving(Protocol):
    """An attempt as a part's record keeps it (`record.Served`): its run, the requests it recorded itself and the ring
    it ran on, None for an attempt whose records didn't read or an entry written before rings were kept."""

    @property
    def run_id(self) -> str: ...

    @property
    def recorded(self) -> int: ...

    @property
    def ring(self) -> Ring | None: ...


class _Labelled(msgspec.Struct, frozen=True):
    """The fields of a part's result that give its ring's label and the bar its gate held it to (`bench run`)."""

    label: metrics.Label
    label_reasons: tuple[str, ...]
    bar: Bar | None = None


class _Place(msgspec.Struct, frozen=True):
    """A stage's addresses in a session's plan (`plan.StagePlan`, `plan.TailPlan`)."""

    bind: str
    advertise: str | None = None


class _Placed(msgspec.Struct, frozen=True):
    """The addresses a session's plan gives its stages and its tail (`plan.RingPlan`), all of the plan a ring's label
    reads."""

    stages: tuple[_Place, ...]
    tail: _Place


def ring_of(folder: Path, main: Path, run_id: str, tail: str | None) -> Ring:
    """The ring the attempt `run_id` of the part in `folder` ran on (the module's figures), read from its bench run's
    folder `main`, `tail` the node id of its ring's tail, None when its records name no ring. `msgspec.DecodeError`,
    `ContractError`, `OSError` or `PartError` for a file that doesn't read: a result, gate record or plan that doesn't
    decode, a round record that isn't one, or an older gate whose clusters its seed doesn't show (`gate_label`)."""
    result = main / RESULT_FILE
    if result.is_file():
        found = msgspec.json.decode(result.read_bytes(), type=_Labelled)
        label, reasons, bar = found.label, found.label_reasons, found.bar
    else:
        label, reasons, bar = gate_label(folder)
    rounds = main / RING_DIR / tail / ROUND_RECORDS if tail is not None else None
    # why: a minute pull brings a file as the bytes it held, so a line it caught being written has no newline yet
    lines: list[bytes] = rounds.read_bytes().split(b"\n")[:-1] if rounds is not None and rounds.is_file() else []
    records = [decode_round_record(line) for line in lines]
    attributed = attribution.ring_attribution(run_id, records, ())
    return Ring(label=label, label_reasons=reasons, bar=bar, attributed=attributed)


def gate_label(folder: Path, sha256: str | None = None) -> tuple[metrics.Label, tuple[str, ...], Bar | None]:
    """The label, why and bar `bench run` gives the ring of the part in `folder`: `metrics.run_label` over the two
    files it reads, the gate record the part was sent behind, none when it passed no gate, with each stage's cluster
    from the run's own records (`clustered`), and the addresses the session's plan gives its stages, the tail's last;
    and that gate's bar, None without one. Given `sha256`, the SHA-256 a part's record names the gate by, the gate is
    read only as those bytes (`verified`); PartError for a gate that isn't them or whose clusters the seed doesn't
    show."""
    path, what, session = folder / HOPS, f"part {folder.name}'s gate", folder.parent.parent
    gate = None
    if sha256 is not None or path.is_file():
        data = verified(path, sha256, what) if sha256 is not None else path.read_bytes()
        gate = clustered(read_part_gate(data), session.parent / PLACE, what)
    label, reasons = metrics.run_label(gate, addresses_of(session))
    return label, reasons, gate.bar if gate is not None else None


def verified(path: Path, sha256: str | None, what: str) -> bytes:
    """The bytes of `path` once they are the ones a record names by `sha256`, `what` naming the file in a line;
    PartError for a file that's gone or holds others."""
    data = path.read_bytes() if path.is_file() else None
    if data is None or sha256 is None or hashlib.sha256(data).hexdigest() != sha256:
        found = "is gone" if data is None else f"has SHA-256 {hashlib.sha256(data).hexdigest()[:12]}"
        reason = f"{what} at {path} {found}, where the record names {sha256[:12] if sha256 else 'none'}"
        raise PartError(reason, "give the run folder as its run left it")
    return data


def clustered(gate: Gate, place: Path, what: str) -> Gate:
    """`gate`, the gate `what` names, with each stage's cluster from the run's own records: its own, or for a gate
    written before gates recorded them, those of the ring's boxes, its hops' sources, from their entries in the seed of
    the placement folder `place`, each authenticated by its own SHA-256 among the gate's inputs or by the whole seed's,
    since a whole record named covers its entries (`entries.why_stale`), as a gate made before steps read the seed
    entry by entry names it, and clustered as the gate step clusters them now (`sites.staged`); PartError for a seed
    that holds another entry for one of them than the gate was made from, or none."""
    if gate.clusters is not None:
        return gate
    names = [hop.src for hop in gate.hops]
    path = place / records.SEED
    if not path.is_file():
        reason = f"{what} records no cluster and {path} is gone"
        raise PartError(reason, "give the run folder as its run left it")
    data = path.read_bytes()
    held = entries.within(msgspec.json.decode(data, type=Seed), names)
    whole = gate.inputs.get(records.SEED) == records.digest(data)
    read = {
        key for key, sha256 in entries.digests(records.SEED, held).items() if whole or gate.inputs.get(key) == sha256
    }
    if other := [name for name in names if f"{records.SEED}{entries.ENTRY_MARK}{name}" not in read]:
        reason = f"{what} was made from other entries for {', '.join(other)} than {path} holds"
        raise PartError(reason, "give the run folder as its run left it")
    boxes = held.entries()
    return msgspec.structs.replace(gate, clusters=sites.staged([boxes[name] for name in names]))


def addresses_of(session: Path) -> list[str]:
    """The addresses the plan of the session in `session` gives its stages in ring order, the tail's last, each its
    advertised one or else its bound one, as `bench run` labels its ring by them."""
    plan = msgspec.json.decode((session / PLAN).read_bytes(), type=_Placed)
    return [place.advertise or place.bind for place in (*plan.stages, plan.tail)]


def counted[S: Serving](attempts: Sequence[S]) -> list[S]:
    """The attempts whose requests a part counts, of its `attempts`, the last the one that measured it: each earlier
    one that recorded any, then that one."""
    return [*(attempt for attempt in attempts[:-1] if attempt.recorded), attempts[-1]]


def part_label(attempts: Sequence[Serving]) -> tuple[metrics.Label, tuple[str, ...]]:
    """The label and why of a part over its `attempts`, the last the one that measured it (the module's rule): a
    working check when a ring whose requests it counts is one or isn't known, each such ring's reasons kept, an
    earlier ring's in one reason naming its run."""
    reasons: list[str] = []
    working = False
    for attempt in counted(attempts):
        ring = attempt.ring
        if ring is not None and ring.label is metrics.Label.VALIDATION:
            continue
        working = True
        why = ring.label_reasons if ring is not None else ("its record holds no ring",)
        reasons += list(why) if attempt is attempts[-1] else [f"run {attempt.run_id}'s ring: {', '.join(why)}"]
    return (metrics.Label.WORKING_CHECK if working else metrics.Label.VALIDATION), tuple(reasons)


def part_rounds(name: str, attempts: Sequence[Serving]) -> attribution.Attribution | None:
    """The decode rounds of the part `name` over its `attempts`, attributed: those of each ring whose requests it
    counts, pooled by their rounds (`attribution.pooled`); None when one of those rings has none."""
    rings = [attempt.ring.attributed if attempt.ring is not None else None for attempt in counted(attempts)]
    found = [ring for ring in rings if ring is not None]
    return attribution.pooled(name, found) if len(found) == len(rings) else None
