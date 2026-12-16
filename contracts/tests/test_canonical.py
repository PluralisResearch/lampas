"""The canonical form is RFC 8785's for the values the contracts hold: sorted ASCII keys, integers, escaped strings.
Decoding never lets msgspec recurse without a bound."""

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import msgspec
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pluralis.contracts.canonical import encode_canonical, nesting_depth
from pluralis.contracts.errors import ContractError
from pluralis.contracts.limits import SAFE_INTEGER_MAX
from pluralis.contracts.manifest import decode_manifest
from pluralis.contracts.probe_report import decode_probe_report
from pluralis.contracts.schemas import CONTRACTS
from pluralis.testing.hostile import deep_manifest_case, deep_probe_report_case

# why: the ASCII control characters RFC 8785 writes with a two-character escape, as ECMAScript's JSON.stringify does
SHORT_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
# units: bytes. why: half of macOS's default for a secondary thread; 5,000 levels of msgspec's skip overflow it
SMALL_STACK = 256 * 1024
# why: the manifest's and the probe report's decoders check nesting depth before msgspec reads them, so only they may
# hold a union
DEPTH_CHECKED = frozenset({"epoch-manifest", "probe-report"})


class Text(msgspec.Struct, frozen=True):
    """A one-string document, the shape of RFC 8785's string example."""

    string: str


class Keys(msgspec.Struct, frozen=True):
    """Fields declared out of order; the canonical form sorts them by UTF-16 code unit, here the ASCII order."""

    b: int
    a_: int
    a1: int
    a: int
    B: int


class Document(msgspec.Struct, frozen=True):
    """A nested document of the kinds the contracts hold: strings, integers and tuples of structs."""

    texts: tuple[Text, ...]
    numbers: tuple[int, ...]


def reference_string(value: str) -> str:
    """RFC 8785 section 3.2.2.2, written from the text. It escapes the quote, the backslash and every control
    character, using the short forms for the five that have one and lowercase \\u00xx for the rest. Every other
    character stays as it is."""
    out = []
    for character in value:
        if character in SHORT_ESCAPES:
            out.append(SHORT_ESCAPES[character])
        elif ord(character) < 0x20:
            out.append(f"\\u{ord(character):04x}")
        else:
            out.append(character)
    return '"' + "".join(out) + '"'


def reference_document(document: Document) -> str:
    """The canonical text of a `Document`, built by hand: keys in sorted order, no whitespace, decimal integers."""
    texts = ",".join("{" + '"string":' + reference_string(text.string) + "}" for text in document.texts)
    numbers = ",".join(str(number) for number in document.numbers)
    return '{"numbers":[' + numbers + '],"texts":[' + texts + "]}"


def skip_faults(info: msgspec.inspect.Type, path: str, *, unions: bool) -> Iterator[str]:
    """Every place in a type where msgspec could skip a value: a struct that admits unknown fields, a union where
    `unions` is false, and any field that isn't a string, integer, boolean, enum, null, tuple or struct."""
    match info:
        case msgspec.inspect.Metadata():
            yield from skip_faults(info.type, path, unions=unions)
        case msgspec.inspect.StructType():
            if not info.forbid_unknown_fields:
                yield f"{path}: {info.cls.__name__} admits unknown fields"
            for field in info.fields:
                yield from skip_faults(field.type, f"{path}.{field.name}", unions=unions)
        case msgspec.inspect.VarTupleType():
            yield from skip_faults(info.item_type, f"{path}[]", unions=unions)
        case msgspec.inspect.UnionType() if unions:
            for member in info.types:
                yield from skip_faults(member, path, unions=unions)
        case msgspec.inspect.UnionType():
            yield f"{path}: a union in a contract whose decoder doesn't check nesting depth"
        case (
            msgspec.inspect.StrType()
            | msgspec.inspect.IntType()
            | msgspec.inspect.BoolType()
            | msgspec.inspect.EnumType()
            | msgspec.inspect.LiteralType()
            | msgspec.inspect.NoneType()
        ):
            pass
        case _:
            yield f"{path}: {type(info).__name__}"


@pytest.fixture
def small_stack() -> Iterator[None]:
    """Threads started inside the test get a 256 KiB stack; the previous size is restored afterwards."""
    previous = threading.stack_size(SMALL_STACK)
    yield
    threading.stack_size(previous)


@pytest.mark.assertion("CANONICAL-1")
def test_the_rfc_string_example_encodes_to_the_rfc_bytes():
    """RFC 8785 section 3.2.2.2's string value. A different escape for one of its characters would make the bytes
    the server signs differ from the bytes a node checks."""
    backslash, quote, euro = chr(0x5C), chr(0x22), chr(0x20AC)
    value = euro + "$" + chr(0x0F) + chr(0x0A) + "A'B" + quote + backslash + backslash + quote + "/"
    escaped = euro + "$" + backslash + "u000f" + backslash + "nA'B" + (backslash + quote) + backslash * 4
    expected = "{" + quote + "string" + quote + ":" + quote + escaped + backslash + quote + "/" + quote + "}"
    assert encode_canonical(Text(string=value)) == expected.encode()


@pytest.mark.assertion("CANONICAL-1")
def test_keys_sort_in_ascii_order_and_integers_print_whole():
    """Fields in declaration order, or 2^53 - 1 printed with an exponent, would give one value two encodings."""
    assert encode_canonical(Keys(b=0, a_=1, a1=2, a=3, B=SAFE_INTEGER_MAX)) == (
        b'{"B":9007199254740991,"a":3,"a1":2,"a_":1,"b":0}'
    )


@pytest.mark.assertion("CANONICAL-2")
@given(
    texts=st.lists(st.text(alphabet=st.characters(exclude_categories=["Cs"])).map(Text), max_size=4).map(tuple),
    numbers=st.lists(st.integers(min_value=0, max_value=SAFE_INTEGER_MAX), max_size=6).map(tuple),
)
def test_the_encoder_matches_an_independent_rfc_8785_reference(texts, numbers):
    """Any string and safe integer the contracts can hold encodes as the reference writes it; an escape, a key order
    or a number format that drifts from RFC 8785 on an input the vectors miss fails here."""
    document = Document(texts=texts, numbers=numbers)
    assert encode_canonical(document) == reference_document(document).encode()


@pytest.mark.assertion("CANONICAL-4")
@pytest.mark.parametrize(
    ("text", "depth"),
    [
        pytest.param(b"7", 0, id="a-bare-number"),
        pytest.param(b'"[{"', 0, id="a-bare-string"),
        pytest.param(b"{}", 1, id="an-empty-object"),
        pytest.param(b'{"a":[{"b":[]}]}', 4, id="four-levels"),
        pytest.param(b'{"a":"[[[[[["}', 1, id="brackets-in-a-string"),
        pytest.param(b'{"a":"\\"[[[[["}', 1, id="brackets-after-an-escaped-quote"),
        pytest.param(b'{"a":"\\\\","b":[[]]}', 3, id="an-escaped-backslash-before-the-closing-quote"),
    ],
)
def test_nesting_depth_counts_the_brackets_outside_strings(text, depth):
    """A bracket inside a string counted, or an escaped quote or backslash misread at a string's end, would refuse a
    valid manifest (an IPv6 direct address is written in brackets) or let a deep one through."""
    assert nesting_depth(text) == depth


@pytest.mark.assertion("CANONICAL-4")
@pytest.mark.parametrize(
    ("decode", "data", "refusal"),
    [
        pytest.param(
            decode_manifest,
            deep_manifest_case().data,
            r"^manifest_invalid: 5004 levels of nesting exceed the bound of 16$",
            id="manifest-address",
        ),
        pytest.param(
            decode_probe_report,
            deep_probe_report_case().data,
            r"^probe_report_invalid: 1702 levels of nesting exceed the bound of 16$",
            id="probe-report-class",
        ),
    ],
)
def test_a_deep_document_is_refused_by_name_on_a_small_thread_stack(small_stack, decode, data, refusal):
    """msgspec skips the arrays nested before a union's tag by recursing once per level. The manifest's 5,000 before
    an address's `kind` overflow a 256 KiB stack without the depth bound, killing the process instead of refusing the
    manifest; the probe report holds 1,700 before its class's under its 4 KiB size bound, and the depth bound refuses
    them by name before msgspec recurses at all."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        decoding = pool.submit(decode, data)
        with pytest.raises(ContractError, match=refusal):
            decoding.result()


@pytest.mark.assertion("CANONICAL-5")
@pytest.mark.parametrize("name", sorted(CONTRACTS))
def test_only_a_depth_checked_contract_makes_msgspec_skip_a_value(name):
    """A struct that admits unknown fields, a union, or an untyped field (`Raw` or `dict`) in a frame header or a
    round record would let a peer make msgspec skip a value by recursing without a bound on every frame."""
    faults = skip_faults(msgspec.inspect.type_info(CONTRACTS[name]), name, unions=name in DEPTH_CHECKED)
    assert list(faults) == []
