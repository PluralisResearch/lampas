"""Hostile frames, manifests and probe reports are the inputs a fuzzer reaches first, kept as golden cases so both
languages refuse them by name.

Deep nesting, deep nesting inside an unknown key, a 401-digit integer, a 10,000-character session id, a byte-order
mark, bytes that are not UTF-8, a raw control character, NaN, a lone surrogate escape, 200 rows, a shape whose element
count overflows 64 bits, an empty input, two frames back to back and a prefix claiming the largest lengths with no body
behind it; a manifest whose address nests 5,000 arrays before its `kind` tag; and a probe report whose class nests
1,700 before its own. The unknown key and the tags are the places msgspec would skip a value by recursing once per
level. They join the corpus (`pluralis.testing.corpus`), so the Rust replay checks them too, and the frames seed the
fuzz lane's corpus.
"""

from collections.abc import Iterator

import msgspec

from pluralis.contracts.errors import ErrorCode
from pluralis.contracts.frame import PREFIX_BYTES, Codec, Dtype, TensorDescriptor, encode_frame
from pluralis.contracts.limits import MAX_DIMENSION, MAX_HEADER_BYTES, MAX_PAYLOAD_BYTES, MAX_TENSOR_RANK
from pluralis.contracts.manifest import encode_manifest
from pluralis.contracts.probe_report import encode_probe_report
from pluralis.testing.corpus_values import (
    FRAME_DECODE,
    FRAME_DECODE_PAYLOAD,
    FRAME_PLAN,
    MANIFEST_IROH,
    PROBE_REACHABLE,
    RAW_PREFIX,
    Case,
    Kind,
)

ROWS_PAST_THE_BOUND = 200
LONG_IDENTIFIER = 10_000
NESTING_DEPTH = 5_000
HUGE_DIGITS = 401
NESTED = b"[" * NESTING_DEPTH + b"]" * NESTING_DEPTH
# why: 1,700 levels are as many as a probe report holds beside its other fields under its 4 KiB size bound, so the
# depth bound refuses it and not the size bound
REPORT_NESTING_DEPTH = 1_700


def hostile_cases() -> Iterator[Case]:
    """Every hostile frame, manifest and probe report with the code both decoders must refuse it with."""
    plan_frame = encode_frame(FRAME_PLAN, b"")
    header = plan_frame[PREFIX_BYTES:]
    texts = (
        ("empty-header", b"", "a zero-length header"),
        ("deep-nesting", b'{"plan":' + NESTED + b"}", "5,000 nested arrays"),
        ("deep-unknown-key", b'{"aaa":' + NESTED + b"," + header[1:], "5,000 nested arrays inside an unknown key"),
        (
            "huge-integer",
            header.replace(b'"ring_epoch":3', b'"ring_epoch":' + b"9" * HUGE_DIGITS, 1),
            "a 401-digit integer",
        ),
        (
            "long-session-id",
            header.replace(b'"s-a"', b'"' + b"a" * LONG_IDENTIFIER + b'"', 1),
            "a 10,000-character session id",
        ),
        ("byte-order-mark", b"\xef\xbb\xbf" + header, "a byte-order mark before the header"),
        ("invalid-utf8", header.replace(b'"s-a"', b'"s-\xff"', 1), "a byte that is not UTF-8"),
        ("raw-control", header.replace(b'"s-a"', b'"s-\x00"', 1), "a raw NUL inside a string"),
        ("nan", header.replace(b'"ring_epoch":3', b'"ring_epoch":NaN', 1), "NaN for an integer"),
        ("lone-surrogate", header.replace(b'"s-a"', b'"\\ud800"', 1), "an escaped lone surrogate"),
    )
    for name, text, clause in texts:
        data = RAW_PREFIX.pack(b"LMPF", 1, len(text), 0) + text
        yield _case(name, ErrorCode.HEADER_INVALID, data, clause)
    rows = FRAME_PLAN.plan.rows[:1] * ROWS_PAST_THE_BOUND
    many = msgspec.structs.replace(FRAME_PLAN, plan=msgspec.structs.replace(FRAME_PLAN.plan, rows=rows))
    yield _case("many-rows", ErrorCode.HEADER_INVALID, encode_frame(many, b""), "200 rows against a bound of 64")
    shape = (MAX_DIMENSION,) * MAX_TENSOR_RANK
    wide = TensorDescriptor(name="wide", dtype=Dtype.U8, shape=shape, codec=Codec.RAW, byte_offset=0, byte_length=2)
    overflow = msgspec.structs.replace(FRAME_DECODE, tensors=(wide,))
    yield _case(
        "shape-overflow",
        ErrorCode.TENSOR_SIZE_MISMATCH,
        encode_frame(overflow, b"\x00\x00"),
        "a shape whose element count overflows 64 bits",
    )
    yield _case("empty-input", ErrorCode.TRUNCATED, b"", "no bytes at all")
    good = encode_frame(FRAME_DECODE, FRAME_DECODE_PAYLOAD)
    yield _case("two-frames", ErrorCode.TRAILING_BYTES, good + good, "a second frame after the first")
    largest = RAW_PREFIX.pack(b"LMPF", 1, MAX_HEADER_BYTES, MAX_PAYLOAD_BYTES)
    yield _case("largest-lengths", ErrorCode.TRUNCATED, largest, "the largest lengths the bounds admit, no body")
    yield deep_manifest_case()
    yield deep_probe_report_case()


def deep_manifest_case() -> Case:
    """The Iroh manifest with its first stage's direct addresses replaced by 5,000 nested arrays. In canonical order
    `direct_addresses` comes before the address's `kind` tag, so msgspec would skip it to find the tag."""
    manifest = encode_manifest(MANIFEST_IROH)
    start = manifest.index(b'"direct_addresses":') + len(b'"direct_addresses":')
    end = manifest.index(b',"endpoint_id":', start)
    return Case(
        case_id="manifest-hostile-deep-nesting",
        kind=Kind.MANIFEST,
        expect=ErrorCode.MANIFEST_INVALID.value,
        clause="5,000 nested arrays before an address's kind tag",
        data=manifest[:start] + NESTED + manifest[end:],
    )


def deep_probe_report_case() -> Case:
    """The reachable probe report with its class's advertised address replaced by 1,700 nested arrays. In canonical
    order `advertised` comes before the class's `kind` tag, so msgspec would skip it to find the tag."""
    report = encode_probe_report(PROBE_REACHABLE)
    start = report.index(b'"class":{"advertised":') + len(b'"class":{"advertised":')
    end = report.index(b',"kind":"reachable"', start)
    return Case(
        case_id="probe-report-hostile-deep-nesting",
        kind=Kind.PROBE_REPORT,
        expect=ErrorCode.PROBE_REPORT_INVALID.value,
        clause="1,700 nested arrays before a class's kind tag, under the size bound",
        data=report[:start] + b"[" * REPORT_NESTING_DEPTH + b"]" * REPORT_NESTING_DEPTH + report[end:],
    )


def _case(name: str, code: ErrorCode, data: bytes, clause: str) -> Case:
    return Case(case_id=f"frame-hostile-{name}", kind=Kind.FRAME, expect=code.value, clause=clause, data=data)
