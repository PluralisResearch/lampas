"""The contracts' golden corpus holds every case's bytes, built from named values, and the outcome both languages
give.

Each case is a file under `contracts/goldens/<contract>/<id>.bin` and an entry in `contracts/goldens/corpus.json`
(`id`, `contract`, `file`, `expect`, `clause`). A valid case is the encoding of a value written by hand (in
`pluralis.testing.corpus_values`); Python's decoder must return that value and re-encode the exact bytes, and the
Rust crates must re-encode them too. A malformed case is a valid case changed in one place, and both languages must
refuse it with the code in `expect`. The cases named `<contract>-bound-...` are generated. For every integer field
with a range, they include one value below and one above it; for every patterned string, the empty string; and for
every bounded list, one too few and one too many items. The manifest's cases come from the TCP, the TLS and the Iroh
manifest, so every address kind is walked, the frame's from both the decode frame and the release frame, so the
released sessions are walked too, and the probe report's from a report of each class and of each refusal that holds
a field. Both decoders must refuse each as a schema fault, which keeps every bound identical in the two languages.

The contracts lane checks that each builder still produces its committed file (the drift check); `pytest
--run-contracts --update-goldens -n 0` rewrites the files and the corpus manifest from these builders for review.
"""

import hashlib
import json
from collections.abc import Callable, Iterator
from functools import cache

import msgspec

from pluralis.contracts.errors import ErrorCode
from pluralis.contracts.frame import (
    FRAME_VERSION,
    MAGIC,
    PREFIX_BYTES,
    Codec,
    Dtype,
    FrameHeader,
    TensorDescriptor,
    decode_frame,
    encode_frame,
)
from pluralis.contracts.limits import MAX_HEADER_BYTES, MAX_PAYLOAD_BYTES
from pluralis.contracts.manifest import EpochManifest, IrohAddress, decode_manifest, encode_manifest
from pluralis.contracts.plan import Operation, PlanRow, SessionRef
from pluralis.contracts.probe_report import ProbeReport, decode_probe_report, encode_probe_report
from pluralis.contracts.round_record import RoundRecord, decode_round_record, encode_round_record
from pluralis.testing.bounds import schema_faults
from pluralis.testing.codec_corpus import coded_cases
from pluralis.testing.corpus_values import (
    FRAME_DECODE,
    FRAME_DECODE_PAYLOAD,
    FRAME_DTYPES,
    FRAME_DTYPES_PAYLOAD,
    FRAME_EMPTY,
    FRAME_FP8,
    FRAME_FP8_PAYLOAD,
    FRAME_PLAN,
    FRAME_RELEASE,
    FRAME_RELEASE_ONLY,
    MANIFEST_FLASH,
    MANIFEST_GREEDY,
    MANIFEST_IROH,
    MANIFEST_TLS,
    PROBE_ADVERTISED_UNREACHABLE,
    PROBE_CARRIER_NAT,
    PROBE_EIM,
    PROBE_ONLY_RESPONDER_SILENT,
    PROBE_REACHABLE,
    PROBE_SYMMETRIC,
    PROBE_VPN,
    RAW_PREFIX,
    ROUND_DECODE,
    SCHEMA_FAULT,
    VALID,
    Case,
    Kind,
)
from pluralis.testing.hostile import hostile_cases
from pluralis.testing.probe_report_corpus import probe_report_cases
from pluralis.testing.tls_address_corpus import tls_address_cases


def decode_case(kind: Kind, data: bytes) -> object:
    """Decode a golden with its kind's decoder; a frame becomes its header and its payload's bytes."""
    match kind:
        case Kind.FRAME:
            frame = decode_frame(data)
            return (frame.header, bytes(frame.payload))
        case Kind.MANIFEST:
            return decode_manifest(data)
        case Kind.ROUND_RECORD:
            return decode_round_record(data)
        case Kind.PROBE_REPORT:
            return decode_probe_report(data)


def encode_case(kind: Kind, value: object) -> bytes:
    """Encode a value `decode_case` returned, with its kind's encoder."""
    match kind, value:
        case Kind.FRAME, (FrameHeader() as header, bytes() as payload):
            return encode_frame(header, payload)
        case Kind.MANIFEST, EpochManifest():
            return encode_manifest(value)
        case Kind.ROUND_RECORD, RoundRecord():
            return encode_round_record(value)
        case Kind.PROBE_REPORT, ProbeReport():
            return encode_probe_report(value)
        case _:
            message = f"no {kind} encoder takes a {type(value).__name__}"
            raise TypeError(message)


def render(kind: Kind, data: bytes) -> str:
    """A reviewable rendering for a golden's diff. A frame renders its prefix fields, its header one member per
    line, and its payload's digest. A document renders one member per line. Malformed bytes render too, since
    malformed cases have goldens.
    """
    if kind is not Kind.FRAME or len(data) < PREFIX_BYTES:
        return _members(data)
    magic, version, header_length, payload_length = RAW_PREFIX.unpack_from(data)
    header = data[PREFIX_BYTES : PREFIX_BYTES + header_length]
    payload = data[PREFIX_BYTES + header_length :]
    lines = [
        f"prefix: magic {bytes(magic)!r}, version {version}, header {header_length} B, payload {payload_length} B",
        _members(header),
        f"payload: {len(payload)} B, sha256 {hashlib.sha256(payload).hexdigest()}",
    ]
    return "\n".join(lines)


def _members(data: bytes) -> str:
    return data.decode("utf-8", errors="backslashreplace").replace(",", ",\n").replace("{", "{\n")


def corpus_json(cases: tuple[Case, ...]) -> str:
    """The corpus manifest is what both languages read. It lists every case's id, contract, file, expected outcome
    and clause."""
    entries = [
        {
            "id": case.case_id,
            "contract": case.kind.value,
            "file": str(case.file),
            "expect": case.expect,
            "clause": case.clause,
        }
        for case in cases
    ]
    return json.dumps({"cases": entries}, indent=2) + "\n"


@cache
def cases() -> tuple[Case, ...]:
    """Every golden case. The valid, hand-written malformed and hostile ones come first, then the generated bound
    cases."""
    return (
        *_frame_cases(),
        *coded_cases(),
        *hostile_cases(),
        *_manifest_cases(),
        *_round_record_cases(),
        *probe_report_cases(),
        *_bound_cases(),
    )


def _valid(case_id: str, kind: Kind, value: object, clause: str) -> Case:
    return Case(case_id=case_id, kind=kind, expect=VALID, clause=clause, data=encode_case(kind, value), value=value)


def _refused(case_id: str, kind: Kind, code: ErrorCode, data: bytes, clause: str) -> Case:
    return Case(case_id=case_id, kind=kind, expect=code.value, clause=clause, data=data)


def _frame_with_header_bytes(header: bytes, payload: bytes) -> bytes:
    return RAW_PREFIX.pack(MAGIC, FRAME_VERSION, len(header), len(payload)) + header + payload


def _frame_cases() -> Iterator[Case]:
    frame = Kind.FRAME
    decode_value = (FRAME_DECODE, FRAME_DECODE_PAYLOAD)
    yield _valid("frame-decode", frame, decode_value, "a decode round's frame: one row, one bf16 tensor, two stamps")
    yield _valid(
        "frame-plan-prefill", frame, (FRAME_PLAN, b""), "the plan sent to the head: two prefill rows, no tensors"
    )
    yield _valid(
        "frame-fp8", frame, (FRAME_FP8, FRAME_FP8_PAYLOAD), "two tensors packed in order: fp8 values, f32 scales"
    )
    yield _valid(
        "frame-empty-tensors",
        frame,
        (FRAME_EMPTY, b""),
        "two empty tensors whose other dimensions overflow 64 bits, the zero last and first",
    )
    yield _valid(
        "frame-every-dtype",
        frame,
        (FRAME_DTYPES, FRAME_DTYPES_PAYLOAD),
        "one tensor of each dtype, every byte length written from the dtype's width",
    )
    yield _valid(
        "frame-plan-release",
        frame,
        (FRAME_RELEASE, FRAME_DECODE_PAYLOAD),
        "a decode round that runs one session and releases another",
    )
    yield _valid(
        "frame-plan-release-only",
        frame,
        (FRAME_RELEASE_ONLY, b""),
        "a plan that releases two sessions and runs no row, at decode priority",
    )
    good = encode_frame(FRAME_DECODE, FRAME_DECODE_PAYLOAD)
    header = good[PREFIX_BYTES : len(good) - len(FRAME_DECODE_PAYLOAD)]
    yield _refused("frame-truncated-prefix", frame, ErrorCode.TRUNCATED, good[:10], "10 bytes hold no prefix")
    yield _refused("frame-bad-magic", frame, ErrorCode.BAD_MAGIC, b"LMPX" + good[4:], "a foreign magic")
    version_two = RAW_PREFIX.pack(MAGIC, 2, len(header), len(FRAME_DECODE_PAYLOAD)) + good[PREFIX_BYTES:]
    yield _refused("frame-version-2", frame, ErrorCode.UNSUPPORTED_VERSION, version_two, "a frame version not read")
    huge_header = RAW_PREFIX.pack(MAGIC, FRAME_VERSION, MAX_HEADER_BYTES + 1, 0)
    yield _refused(
        "frame-header-too-large", frame, ErrorCode.HEADER_TOO_LARGE, huge_header, "a header length over its bound"
    )
    huge_payload = RAW_PREFIX.pack(MAGIC, FRAME_VERSION, 2, MAX_PAYLOAD_BYTES + 1)
    yield _refused(
        "frame-payload-too-large", frame, ErrorCode.PAYLOAD_TOO_LARGE, huge_payload, "a payload length over its bound"
    )
    yield _refused("frame-truncated-body", frame, ErrorCode.TRUNCATED, good[:-1], "one byte short of the lengths")
    yield _refused(
        "frame-trailing-bytes", frame, ErrorCode.TRAILING_BYTES, good + b"\x00", "one byte past the lengths"
    )
    yield from _frame_header_text_cases(header)
    yield from _frame_semantic_cases()
    yield from _release_cases()


def _frame_header_text_cases(header: bytes) -> Iterator[Case]:
    frame, fault = Kind.FRAME, ErrorCode.HEADER_INVALID
    payload = FRAME_DECODE_PAYLOAD
    texts = (
        ("frame-header-not-json", b"not json", "a header that is not JSON"),
        ("frame-header-unknown-field", header[:-1] + b',"zz":1}', "a field the header does not define"),
        ("frame-header-whitespace", _pretty(header), "the header's value, not in canonical form"),
        (
            "frame-header-duplicate-key",
            header.replace(b'"plan_id":41', b'"plan_id":41,"plan_id":41', 1),
            "a key given twice",
        ),
        ("frame-header-float", header.replace(b'"ring_epoch":3', b'"ring_epoch":3.0', 1), "a float for an integer"),
        ("frame-header-unknown-dtype", header.replace(b'"BF16"', b'"Q4"', 1), "a dtype safetensors does not name"),
        ("frame-header-escaped-letter", header.replace(b'"hidden"', b'"\\u0068idden"', 1), "an escaped letter"),
    )
    for case_id, text, clause in texts:
        yield _refused(case_id, frame, fault, _frame_with_header_bytes(text, payload), clause)


def _frame_semantic_cases() -> Iterator[Case]:
    frame, plan, row, hidden = Kind.FRAME, FRAME_DECODE.plan, FRAME_DECODE.plan.rows[0], FRAME_DECODE.tensors[0]
    second = msgspec.structs.replace(row, start_position=200)
    duplicate = msgspec.structs.replace(FRAME_DECODE, plan=msgspec.structs.replace(plan, rows=(row, second)))
    short_tokens = _with_row(msgspec.structs.replace(row, token_ids=row.token_ids[:5]))
    many_taps = _with_row(msgspec.structs.replace(row, tap_count=7))
    payload = FRAME_DECODE_PAYLOAD
    gap = msgspec.structs.replace(FRAME_DECODE, tensors=(msgspec.structs.replace(hidden, byte_offset=8),))
    flag = TensorDescriptor(name="flag", dtype=Dtype.U8, shape=(3,), codec=Codec.RAW, byte_offset=0, byte_length=3)
    misaligned = msgspec.structs.replace(FRAME_DECODE, tensors=(flag, msgspec.structs.replace(hidden, byte_offset=3)))
    twice = msgspec.structs.replace(FRAME_DECODE, tensors=(hidden, msgspec.structs.replace(hidden, byte_offset=384)))
    lying = msgspec.structs.replace(FRAME_DECODE, tensors=(msgspec.structs.replace(hidden, shape=(6, 4, 9)),))
    semantic = (
        ("frame-duplicate-session", ErrorCode.DUPLICATE_SESSION, duplicate, payload, "one session in two rows"),
        ("frame-token-count", ErrorCode.ROW_TOKEN_COUNT_MISMATCH, short_tokens, payload, "5 token ids, 6 positions"),
        ("frame-tap-count", ErrorCode.ROW_TAP_COUNT_TOO_LARGE, many_taps, payload, "taps for 7 of 6 positions"),
        ("frame-tensor-gap", ErrorCode.TENSOR_LAYOUT_INVALID, gap, bytes(8) + payload, "a gap before a tensor"),
        (
            "frame-tensor-misaligned",
            ErrorCode.TENSOR_LAYOUT_INVALID,
            misaligned,
            bytes(3) + payload,
            "a bf16 at byte 3",
        ),
        ("frame-tensor-short", ErrorCode.TENSOR_LAYOUT_INVALID, FRAME_DECODE, payload + b"\x00", "an unclaimed byte"),
        ("frame-tensor-name-twice", ErrorCode.TENSOR_LAYOUT_INVALID, twice, payload * 2, "two tensors, one name"),
        ("frame-tensor-lying-shape", ErrorCode.TENSOR_SIZE_MISMATCH, lying, payload, "a shape the bytes contradict"),
    )
    for case_id, code, header, body, clause in semantic:
        yield _refused(case_id, frame, code, encode_frame(header, body), clause)


def _release_cases() -> Iterator[Case]:
    """A plan that names no session; a plan that only releases under the prefill operation, which would take the
    prefill lane; and plans that name one session twice through a release, either as a row and a release at the
    row's epoch, or as two releases at two epochs, so a check that compares epochs too misses it."""
    frame = Kind.FRAME
    running, releasing = FRAME_RELEASE.plan, FRAME_RELEASE_ONLY.plan
    row = running.rows[0]
    empty = msgspec.structs.replace(releasing, released_sessions=())
    prefill = msgspec.structs.replace(releasing, operation=Operation.PREFILL)
    also_run = (SessionRef(session_id=row.session_id, session_epoch=row.session_epoch),)
    twice = (SessionRef(session_id="s-b", session_epoch=2), SessionRef(session_id="s-b", session_epoch=3))
    plans = (
        ("frame-plan-empty", ErrorCode.PLAN_EMPTY, FRAME_RELEASE_ONLY, empty, b"", "no row and no release"),
        (
            "frame-release-only-prefill",
            ErrorCode.RELEASE_OPERATION_INVALID,
            FRAME_RELEASE_ONLY,
            prefill,
            b"",
            "a plan that only releases, under the prefill operation",
        ),
        (
            "frame-release-running-session",
            ErrorCode.DUPLICATE_SESSION,
            FRAME_RELEASE,
            msgspec.structs.replace(running, released_sessions=also_run),
            FRAME_DECODE_PAYLOAD,
            "a session both run and released",
        ),
        (
            "frame-release-twice",
            ErrorCode.DUPLICATE_SESSION,
            FRAME_RELEASE_ONLY,
            msgspec.structs.replace(releasing, released_sessions=twice),
            b"",
            "one session released twice, at two epochs",
        ),
    )
    for case_id, code, header, plan, payload, clause in plans:
        yield _refused(case_id, frame, code, encode_frame(msgspec.structs.replace(header, plan=plan), payload), clause)


def _with_row(row: PlanRow) -> FrameHeader:
    return msgspec.structs.replace(FRAME_DECODE, plan=msgspec.structs.replace(FRAME_DECODE.plan, rows=(row,)))


def _pretty(data: bytes) -> bytes:
    return json.dumps(json.loads(data), indent=2, sort_keys=True).encode()


def _manifest_cases() -> Iterator[Case]:
    kind, fault = Kind.MANIFEST, ErrorCode.MANIFEST_INVALID
    yield _valid("manifest-flash-tcp", kind, MANIFEST_FLASH, "V4 Flash on three TCP stages, the profile's defaults")
    yield _valid("manifest-pro-iroh", kind, MANIFEST_IROH, "two Iroh stages; point-mass drafts, the comparison arm")
    yield _valid("manifest-flash-tls", kind, MANIFEST_TLS, "V4 Flash on three TLS stages, the body at an IPv6 host")
    yield _valid(
        "manifest-test-ring-greedy", kind, MANIFEST_GREEDY, "a greedy test ring's: its flag with temperature 0"
    )
    text = encode_manifest(MANIFEST_FLASH)
    edits = (
        ("manifest-whitespace", _pretty(text), "the manifest's value, not in canonical form"),
        ("manifest-unknown-field", text[:-1] + b',"zz":1}', "a field the manifest does not define"),
        (
            "manifest-float-temperature",
            text.replace(b'"temperature_milli":1000', b'"temperature_milli":1000.0', 1),
            "a float in a signed document",
        ),
        (
            "manifest-greedy-drafting",
            text.replace(b'"sampled"', b'"greedy"', 1),
            "a drafting rule that does not exist",
        ),
        ("manifest-udp-address", text.replace(b'"kind":"tcp"', b'"kind":"udp"', 1), "an address kind with no adapter"),
        (
            "manifest-prefill-share-cap",
            text.replace(b'"prefill_chunk_positions":32,', b'"prefill_chunk_positions":32,"prefill_share_cap":20,', 1),
            "the removed prefill share cap, refused as an unknown field",
        ),
        (
            "manifest-test-ring-greedy-integer",
            text.replace(b'"test_ring_greedy":false', b'"test_ring_greedy":1', 1),
            "the test ring's flag written as the integer 1, not a boolean",
        ),
        (
            "manifest-test-ring-greedy-missing",
            text.replace(b',"test_ring_greedy":false', b"", 1),
            "a profile without the test ring's flag, as a manifest from before it, refused rather than read as false",
        ),
        (
            "manifest-batch-variant-kernels",
            text.replace(b'"profile":{', b'"profile":{"batch_variant_kernels":false,', 1),
            "the removed batch-variant kernels flag, refused as an unknown field",
        ),
    )
    for case_id, data, clause in edits:
        yield _refused(case_id, kind, fault, data, clause)
    stages = MANIFEST_FLASH.stages
    variants = (
        ("manifest-version-2", ErrorCode.UNSUPPORTED_VERSION, {"version": 2}, "a manifest version not read"),
        (
            "manifest-layer-gap",
            ErrorCode.LAYER_RANGES_INVALID,
            _layers((0, 15), (16, 30), (30, 43)),
            "layer 15 unserved",
        ),
        (
            "manifest-layer-overlap",
            ErrorCode.LAYER_RANGES_INVALID,
            _layers((0, 15), (14, 30), (30, 43)),
            "layer 14 twice",
        ),
        (
            "manifest-empty-range",
            ErrorCode.LAYER_RANGES_INVALID,
            _layers((0, 15), (15, 15), (15, 43)),
            "a stage with none",
        ),
        (
            "manifest-not-from-zero",
            ErrorCode.LAYER_RANGES_INVALID,
            _layers((1, 15), (15, 30), (30, 43)),
            "layer 0 unserved",
        ),
        ("manifest-short-of-model", ErrorCode.LAYER_RANGES_INVALID, {"model_layer_count": 44}, "layer 43 unserved"),
        (
            "manifest-duplicate-node",
            ErrorCode.DUPLICATE_NODE,
            {"stages": (*stages[:2], msgspec.structs.replace(stages[2], node_id="node-head"))},
            "one node holding two stages",
        ),
        ("manifest-coordinator-past-end", ErrorCode.COORDINATOR_STAGE_INVALID, {"coordinator_stage": 3}, "no stage 3"),
    )
    for case_id, code, changes, clause in variants:
        yield _refused(
            case_id, kind, code, encode_manifest(msgspec.structs.replace(MANIFEST_FLASH, **changes)), clause
        )
    yield from _direct_address_cases()
    yield from tls_address_cases()
    yield from _engine_build_cases()
    yield from _greedy_test_ring_cases()


def _greedy_test_ring_cases() -> Iterator[Case]:
    """A temperature of 0 without the greedy test ring's flag, and the flag with the least temperature above 0. The
    same temperature in a version-2 manifest is refused as manifest_invalid too, since both languages check the pair
    with the other fields, before they read the version."""
    kind, fault = Kind.MANIFEST, ErrorCode.MANIFEST_INVALID
    unflagged = _with_temperature(MANIFEST_FLASH, 0)
    pairs = (
        ("manifest-temperature-zero-unflagged", unflagged, "temperature 0, greedy decoding, without the flag"),
        (
            "manifest-test-ring-greedy-sampled",
            _with_temperature(MANIFEST_GREEDY, 1),
            "the greedy test ring's flag at temperature 0.001, the least above 0",
        ),
        (
            "manifest-temperature-zero-unflagged-version-2",
            msgspec.structs.replace(unflagged, version=2),
            "temperature 0 without the flag in a version-2 manifest, refused before the version is read",
        ),
    )
    for case_id, manifest, clause in pairs:
        yield _refused(case_id, kind, fault, encode_manifest(manifest), clause)


def _with_temperature(manifest: EpochManifest, temperature_milli: int) -> EpochManifest:
    profile = manifest.profile
    sampling = msgspec.structs.replace(profile.sampling, temperature_milli=temperature_milli)
    return msgspec.structs.replace(manifest, profile=msgspec.structs.replace(profile, sampling=sampling))


def _direct_address_cases() -> Iterator[Case]:
    """The Iroh manifest with its first direct address replaced by one that its characters allow but that is not an
    IP address and a port from 1 to 65,535, or by a zone index, which both languages' socket parsers would take; and
    with a valid first address before a malformed second, which a check that stops after the first would take."""
    kind, fault = Kind.MANIFEST, ErrorCode.MANIFEST_INVALID
    head, rest = MANIFEST_IROH.stages[0], MANIFEST_IROH.stages[1:]
    iroh = _as(head.address, IrohAddress)
    first, *others = iroh.direct_addresses
    lists = (
        ("not-an-address", ("deadbeef", *others), "hex digits, neither an IP address nor a port"),
        ("no-port", ("192.0.2.10", *others), "an IPv4 address with no port"),
        ("port-above", ("192.0.2.10:70000", *others), "port 70000, above 65535"),
        ("port-zero", ("[::1]:0", *others), "port 0 on a bracketed IPv6 address"),
        ("unbracketed-ipv6", ("2001:db8::10:4433", *others), "an IPv6 address and a port with no brackets"),
        (
            "zone-index",
            ("[fe80::1%2]:4433", *others),
            "a zone index, which the characters refuse and the parsers would take",
        ),
        ("second-not-an-address", (first, "deadbeef"), "a valid first address, then hex digits that are not one"),
    )
    for name, addresses, clause in lists:
        changed = msgspec.structs.replace(iroh, direct_addresses=addresses)
        manifest = msgspec.structs.replace(
            MANIFEST_IROH, stages=(msgspec.structs.replace(head, address=changed), *rest)
        )
        yield _refused(f"manifest-direct-address-{name}", kind, fault, encode_manifest(manifest), clause)


def _engine_build_cases() -> Iterator[Case]:
    """The TCP manifest with the longest engine build its pattern takes, and with builds that only the pattern's
    length, its first character or its character set refuses, so both languages hold one pattern. The generated
    bound cases try only the empty string and a trailing newline. "0.1.0+" is 6 characters."""
    kind, fault = Kind.MANIFEST, ErrorCode.MANIFEST_INVALID
    longest = _with_build("0.1.0+" + "a" * 122)
    yield _valid("manifest-engine-build-longest", kind, longest, "the longest engine build, 128 characters")
    builds = (
        ("too-long", "0.1.0+" + "a" * 123, "129 characters, one past the pattern"),
        ("sign-first", "+0.1.0", "a plus sign before any letter or digit"),
        ("slash", "0.1.0/1a2b3c4d", "a slash, outside the pattern's characters"),
    )
    for name, build, clause in builds:
        yield _refused(f"manifest-engine-build-{name}", kind, fault, encode_manifest(_with_build(build)), clause)


def _with_build(build: str) -> EpochManifest:
    profile = msgspec.structs.replace(MANIFEST_FLASH.profile, engine_build=build)
    return msgspec.structs.replace(MANIFEST_FLASH, profile=profile)


def _layers(*ranges: tuple[int, int]) -> dict[str, object]:
    stages = tuple(
        msgspec.structs.replace(stage, layer_start=start, layer_end=end)
        for stage, (start, end) in zip(MANIFEST_FLASH.stages, ranges, strict=True)
    )
    return {"stages": stages}


def _round_record_cases() -> Iterator[Case]:
    kind = Kind.ROUND_RECORD
    yield _valid("round-record-decode", kind, ROUND_DECODE, "a decode round: 5 drafts, 3 accepted, 4 committed")
    text = encode_round_record(ROUND_DECODE)
    yield _refused("round-record-whitespace", kind, ErrorCode.ROUND_RECORD_INVALID, _pretty(text), "not canonical")
    row = ROUND_DECODE.rows[0]
    other = msgspec.structs.replace(row, start_position=300)
    variants: tuple[tuple[str, ErrorCode, dict[str, object], str], ...] = (
        ("round-record-version-2", ErrorCode.UNSUPPORTED_VERSION, {"version": 2}, "a record version not read"),
        ("round-record-duplicate-session", ErrorCode.DUPLICATE_SESSION, {"rows": (row, other)}, "one session twice"),
        (
            "round-record-drafts-fill-row",
            ErrorCode.ROUND_COUNTS_INVALID,
            {"rows": (msgspec.structs.replace(row, draft_count=6),)},
            "6 drafts in 6 positions leave no anchor",
        ),
        (
            "round-record-accepted-past-drafts",
            ErrorCode.ROUND_COUNTS_INVALID,
            {"rows": (msgspec.structs.replace(row, accepted_count=6, draft_count=5),)},
            "6 accepted of 5 drafts",
        ),
        (
            "round-record-committed-past-accepted",
            ErrorCode.ROUND_COUNTS_INVALID,
            {"rows": (msgspec.structs.replace(row, committed_count=5),)},
            "5 committed from 3 accepted plus one",
        ),
    )
    for case_id, code, changes, clause in variants:
        data = encode_round_record(msgspec.structs.replace(ROUND_DECODE, **changes))
        yield _refused(case_id, kind, code, data, clause)


def _bound_cases() -> Iterator[Case]:
    # why: the generator walks the fields a value holds, and an address is TCP, TLS or Iroh, so each manifest reaches
    # one branch; the TLS manifest adds its public key, the Iroh manifest its endpoint id and direct addresses, the
    # release frame adds the released sessions the decode frame leaves empty, each probe report its class's fields,
    # and a field two roots reach keeps the first root's case
    roots: tuple[tuple[Kind, msgspec.Struct, Callable[[msgspec.Struct], bytes]], ...] = (
        (Kind.FRAME, FRAME_DECODE, _encode_header_root),
        (Kind.FRAME, FRAME_RELEASE, _encode_header_root),
        (Kind.MANIFEST, MANIFEST_FLASH, _encode_manifest_root),
        (Kind.MANIFEST, MANIFEST_TLS, _encode_manifest_root),
        (Kind.MANIFEST, MANIFEST_IROH, _encode_manifest_root),
        (Kind.ROUND_RECORD, ROUND_DECODE, _encode_record_root),
        *(
            (Kind.PROBE_REPORT, report, _encode_probe_root)
            for report in (
                PROBE_REACHABLE,
                PROBE_EIM,
                PROBE_SYMMETRIC,
                PROBE_VPN,
                PROBE_ONLY_RESPONDER_SILENT,
                PROBE_ADVERTISED_UNREACHABLE,
                PROBE_CARRIER_NAT,
            )
        ),
    )
    seen: set[str] = set()
    for kind, root, encode in roots:
        for path, suffix, mutated, clause in schema_faults(root, ()):
            case_id = "-".join((kind.value, "bound", *path, suffix)).replace("_", "-")
            if case_id not in seen:
                seen.add(case_id)
                yield _refused(case_id, kind, SCHEMA_FAULT[kind], encode(mutated), clause)


def _encode_header_root(value: msgspec.Struct) -> bytes:
    return encode_frame(_as(value, FrameHeader), FRAME_DECODE_PAYLOAD)


def _encode_manifest_root(value: msgspec.Struct) -> bytes:
    return encode_manifest(_as(value, EpochManifest))


def _encode_record_root(value: msgspec.Struct) -> bytes:
    return encode_round_record(_as(value, RoundRecord))


def _encode_probe_root(value: msgspec.Struct) -> bytes:
    return encode_probe_report(_as(value, ProbeReport))


def _as[T](value: object, kind: type[T]) -> T:
    if not isinstance(value, kind):
        message = f"expected a {kind.__name__}, got a {type(value).__name__}"
        raise TypeError(message)
    return value
