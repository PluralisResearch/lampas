"""The entries of a placement record: what one box, or one directed pair of boxes, holds in it (a seed's candidate, a
host check, a probe's listener or visit, a burst's copy or edge), keyed by the box's name or the pair's
`<src>><dst>`, and the record's terms, the record with every entry emptied and a step's inputs and outcome left out. A
record made from another names each entry and term it read as an input key, `<record>#<entry>` or `<record>#terms`,
beside its digest, and an entry over some boxes was made from the inputs over those boxes alone, so an entry upstream
that changes stales only the entries over its own boxes (`records.Reading`). A record read over the boxes a run holds
is held to every input it names over them, and to what the records it was made from now hold over them, so one made
before a box joined the run, or before a pair of its boxes was measured, is refused (`why_stale`).
"""

import hashlib
from collections.abc import Collection, Mapping
from typing import Final, Protocol, Self, runtime_checkable

import msgspec

# why: an input key names an entry as `<record>#<entry>` and a record's terms as `<record>#terms`, and a pair's key
# joins its two boxes' names, which hold neither mark
ENTRY_MARK: Final = "#"
PAIR_MARK: Final = ">"
TERMS: Final = "terms"
# why: a step's inputs and its outcome, which no terms hold and which alone make up a refusal's record
OUTCOME: Final = frozenset({"inputs", "problems"})


@runtime_checkable
class Entried(Protocol):
    """A record of entries: what each of its boxes, or each directed pair of them, holds, by its key."""

    def entries(self) -> Mapping[str, object]:
        """Every entry by its key: a box's name, or a pair's (`pair`)."""
        ...

    def only(self, keys: Collection[str]) -> Self:
        """The record with only the entries `keys` names."""
        ...


def pair(src: str, dst: str) -> str:
    """A directed pair's key among a record's entries."""
    return f"{src}{PAIR_MARK}{dst}"


def over(entry: str) -> frozenset[str]:
    """The boxes an entry's key is over: its box, or its pair's two."""
    return frozenset(entry.split(PAIR_MARK))


def boxes(key: str) -> frozenset[str]:
    """The boxes an input key names: its entry's box or its pair's two; none for a record's terms or a whole record."""
    _, mark, entry = key.partition(ENTRY_MARK)
    return over(entry) if mark and entry != TERMS else frozenset()


def within[E: Entried](record: E, held: Collection[str]) -> E:
    """`record` with only its entries over boxes in `held`: a box's, or a pair's whose two boxes both are."""
    kept = frozenset(held)
    return record.only([key for key in record.entries() if over(key) <= kept])


def relevant(inputs: Mapping[str, str], record: Entried) -> dict[str, str]:
    """The inputs among `inputs` that `record`'s entries were made from: a record's terms, a whole record, and every
    entry over boxes that one of them is over. An entry is over one box or a pair, so an input over a box counts when
    some entry is over that box, and one over a pair only when an entry is over that pair."""
    spans = {over(key) for key in record.entries()}
    covered = frozenset[str]().union(*spans)
    return {
        key: held
        for key, held in inputs.items()
        if (named := boxes(key)) <= covered and (len(named) <= 1 or named in spans)
    }


def read_over(inputs: Mapping[str, str], held: Collection[str] | None) -> dict[str, str]:
    """The inputs among `inputs` over the boxes `held` alone, a record's terms and a whole record among them, which a
    step reading a record over those boxes holds it to; every one when `held` is None."""
    if held is None:
        return dict(inputs)
    kept = frozenset(held)
    return {key: was for key, was in inputs.items() if boxes(key) <= kept}


def why_stale(
    name: str, needed: Mapping[str, str], now: Mapping[str, str], held: Collection[str] | None
) -> str | None:
    """Why the record `name`, made from the inputs `needed`, is not current against `now`, the digests the run folder
    holds of the records `needed` names and of their entries: an input that has changed since, or, read over the boxes
    `held`, an entry now upstream over them it was never made from, as a record made before a box joined the run, or
    before a pair of them was measured, lacks; None when it is current. A whole record named covers its entries."""
    if changed := sorted(key for key, was in needed.items() if now.get(key) != was):
        return f"{name} was made from a {' and a '.join(changed)} that has changed since; run its step again"
    if held is None:
        return None
    kept = frozenset(held)
    unread = [
        key
        for key in now
        if boxes(key) and boxes(key) <= kept and key not in needed and key.partition(ENTRY_MARK)[0] not in needed
    ]
    if not unread:
        return None
    named = frozenset[str]().union(*map(boxes, needed))
    missed = sorted(frozenset[str]().union(*map(boxes, unread)) - named) or sorted(unread)
    return f"{name} was made without {' and '.join(missed)}; run its step again"


def terms_of(record: Entried) -> dict[str, object]:
    """`record`'s terms: the record with every entry emptied, and a step's inputs and outcome left out."""
    return {field: value for field, value in msgspec.to_builtins(record.only(())).items() if field not in OUTCOME}


def digests(name: str, record: Entried) -> dict[str, str]:
    """The SHA-256 of `record`'s terms and of each of its entries, by the input key a record made from it, the record
    `name`, names each by."""
    found = {f"{name}{ENTRY_MARK}{TERMS}": _sha256(terms_of(record))}
    return found | {f"{name}{ENTRY_MARK}{key}": _sha256(entry) for key, entry in record.entries().items()}


def decoded[R: msgspec.Struct](data: bytes, kind: type[R]) -> R | None:
    """The record `data` holds, decoded strictly as `kind`, or None for a refusal's, which holds its outcome alone."""
    if set(msgspec.json.decode(data, type=dict[str, msgspec.Raw])) <= OUTCOME:
        return None
    return msgspec.json.decode(data, type=kind)


def on_terms[R: msgspec.Struct](data: bytes, terms: R) -> R | None:
    """The record `data` holds, decoded strictly as `terms`' kind, when it holds entries measured on the terms `terms`
    holds; None for a refusal's or one made on other terms, whose entries measured something else."""
    held = decoded(data, type(terms))
    same = isinstance(held, Entried) and isinstance(terms, Entried) and terms_of(held) == terms_of(terms)
    return held if same else None


def _sha256(value: object) -> str:
    return hashlib.sha256(msgspec.json.encode(value)).hexdigest()
