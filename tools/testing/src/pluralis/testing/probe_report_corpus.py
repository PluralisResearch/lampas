"""The probe report's golden cases: a valid report of each class and of each refusal, and one whose spare answered in
a silent responder's place; then the symmetric-NAT report's bytes edited where a lax decoder would take them, the
reachable report at version 2 against the checks on either side of the version, addresses in a spelling either
language's parser reads but writes back otherwise, one address of the other family in each place a report holds one,
and spares that stand in for anything but a silent responder asked at once.

They join the corpus (`pluralis.testing.corpus`), so both languages decode or refuse each alike.
"""

import json
from collections.abc import Iterator

import msgspec

from pluralis.contracts.errors import ErrorCode
from pluralis.contracts.probe_report import (
    AdvertisedUnreachable,
    CarrierNat,
    DialBack,
    EndpointIndependentNat,
    Family,
    NoQualifyingPath,
    Observation,
    OnlyResponderSilent,
    ProbeReport,
    Reachable,
    SilentResponder,
    SymmetricNat,
    encode_probe_report,
)
from pluralis.testing.corpus_values import (
    PROBE_ADVERTISED_UNREACHABLE,
    PROBE_CARRIER_NAT,
    PROBE_EIM,
    PROBE_ONLY_RESPONDER_SILENT,
    PROBE_REACHABLE,
    PROBE_SILENT_RESPONDER,
    PROBE_SPARE_ANSWERED,
    PROBE_SYMMETRIC,
    PROBE_UDP_BLOCKED,
    PROBE_VPN,
    VALID,
    Case,
    Kind,
)


def probe_report_cases() -> Iterator[Case]:
    """The probe report's cases: a valid report of each class and refusal, then its malformed ones."""
    kind = Kind.PROBE_REPORT
    valid = (
        ("reachable", PROBE_REACHABLE, "a rented box whose listed mapping a stranger's dial-back reached, in IPv4"),
        (
            "endpoint-independent-nat",
            PROBE_EIM,
            "a firewalled IPv6 box on Wi-Fi, an address with two zero runs and an IPv4-mapped hop",
        ),
        ("symmetric-nat", PROBE_SYMMETRIC, "two ports at two responders, no dial-back"),
        ("vpn", PROBE_VPN, "a WireGuard egress interface"),
        ("udp-blocked", PROBE_UDP_BLOCKED, "neither responder answered"),
        ("only-responder-silent", PROBE_ONLY_RESPONDER_SILENT, "a listed box's one responder silent"),
        ("silent-responder", PROBE_SILENT_RESPONDER, "the second of two responders silent"),
        ("advertised-unreachable", PROBE_ADVERTISED_UNREACHABLE, "the dial-back to the listed address unanswered"),
        ("carrier-nat", PROBE_CARRIER_NAT, "100.64.0.1 at the second traced hop"),
        (
            "spare-answered",
            PROBE_SPARE_ANSWERED,
            "a rented box whose responder B was silent and whose spare in B's place saw the listed address",
        ),
    )
    for name, report, clause in valid:
        data = encode_probe_report(report)
        yield Case(case_id=f"probe-report-{name}", kind=kind, expect=VALID, clause=clause, data=data, value=report)
    yield from _probe_report_text_cases()
    yield from _probe_address_form_cases()
    yield from _probe_family_cases()
    yield from _probe_spare_cases()


def _probe_report_text_cases() -> Iterator[Case]:
    """The symmetric-NAT report's bytes edited where a decoder that fills a default or skips a check would take them,
    the null `listed` left out among them, which serde reads as absent and re-encodes, and the blocked-UDP report's
    with a refusal reason not defined. Then the reachable report at version 2 against the other checks: an address in
    another spelling and a spare for a responder that answered are refused before the version, a family mismatch
    after it."""
    kind, fault = Kind.PROBE_REPORT, ErrorCode.PROBE_REPORT_INVALID
    text = encode_probe_report(PROBE_SYMMETRIC)
    edits = (
        ("whitespace", _pretty(text), "the report's value, not in canonical form"),
        ("unknown-field", text[:-1] + b',"zz":1}', "a field the report does not define"),
        ("listed-missing", text.replace(b'"listed":null,', b"", 1), "the null listed address left out"),
        ("unknown-family", text.replace(b'"ipv4"', b'"ipv5"', 1), "a family that does not exist"),
        ("unknown-class", text.replace(b'"symmetric_nat"', b'"full_cone_nat"', 1), "a class kind not defined"),
        (
            "unknown-refusal",
            encode_probe_report(PROBE_UDP_BLOCKED).replace(b'"udp_blocked"', b'"firewalled"', 1),
            "a refusal reason not defined",
        ),
    )
    for name, data, clause in edits:
        yield _refused(f"probe-report-{name}", kind, fault, data, clause)
    later = msgspec.structs.replace(PROBE_REACHABLE, version=2)
    answered, silent, spare = PROBE_SPARE_ANSWERED.observations
    versions = (
        ("version-2", ErrorCode.UNSUPPORTED_VERSION, later, "a report version not read"),
        (
            "version-2-address-form",
            fault,
            msgspec.structs.replace(later, bound="10.0.0.05:4433"),
            "an octet with a leading zero in a version-2 report, refused before the version is read",
        ),
        (
            "version-2-spare",
            fault,
            _with(later, observations=(answered, silent, _with(spare, spare_for=answered.responder))),
            "a spare for the responder that answered in a version-2 report, refused before the version is read",
        ),
        (
            "version-2-family",
            ErrorCode.UNSUPPORTED_VERSION,
            msgspec.structs.replace(later, bound="[2001:db8::5]:4433"),
            "an IPv6 address in a version-2 IPv4 report, refused for the version first",
        ),
    )
    for name, code, report, clause in versions:
        yield _refused(f"probe-report-{name}", kind, code, encode_probe_report(report), clause)


def _probe_address_form_cases() -> Iterator[Case]:
    """Addresses each language's parser reads but writes back otherwise, so Rust refuses them by the re-encoding and
    Python by name, and addresses neither parser reads: on the bound socket of the IPv4 and the IPv6 report, on a
    traced hop, the second one too, so a check of the first hop alone misses it, and on a spare's `spare_for`, which
    Rust's parser reads as the silent responder's address."""
    kind, fault = Kind.PROBE_REPORT, ErrorCode.PROBE_REPORT_INVALID
    v4, v6 = PROBE_REACHABLE, PROBE_EIM
    hops = v6.first_hops
    answered, silent, spare = PROBE_SPARE_ANSWERED.observations
    spare_zero = (answered, silent, _with(spare, spare_for="198.51.100.20:04433"))
    forms: tuple[tuple[str, ProbeReport, str], ...] = (
        ("uppercase", _with(v6, bound="[2001:DB8::1:0:0:1]:4433"), "uppercase hex"),
        ("uncompressed", _with(v6, bound="[2001:db8:0:0:1:0:0:1]:4433"), "two zero runs, neither written as ::"),
        ("second-zero-run", _with(v6, bound="[2001:db8:0:0:1::1]:4433"), "the second of two equal zero runs as ::"),
        ("leading-zero-group", _with(v6, bound="[2001:db8::01:0:0:1]:4433"), "a group with a leading zero"),
        ("zone-index", _with(v6, bound="[fe80::1%2]:4433"), "a zone index, which Rust's parser takes"),
        ("unbracketed-ipv6", _with(v6, bound="2001:db8::1:0:0:1:4433"), "an IPv6 address and a port, no brackets"),
        ("mapped-hex", _with(v6, bound="[::ffff:c000:201]:4433"), "an IPv4-mapped address in hex groups"),
        ("ipv4-compatible", _with(v6, bound="[::192.0.2.1]:4433"), "a dotted tail that is not IPv4-mapped"),
        ("port-zero", _with(v4, bound="10.0.0.5:0"), "port 0, which Rust's parser takes"),
        ("port-above", _with(v4, bound="10.0.0.5:65536"), "port 65536"),
        ("port-leading-zero", _with(v4, bound="10.0.0.5:04433"), "a port with a leading zero"),
        ("no-port", _with(v4, bound="10.0.0.5"), "an IPv4 address with no port"),
        ("octet-leading-zero", _with(v4, bound="10.0.0.05:4433"), "an octet with a leading zero"),
        ("octet-above", _with(v4, bound="10.0.0.256:4433"), "octet 256"),
        ("bracketed-ipv4", _with(v4, bound="[10.0.0.5]:4433"), "an IPv4 address in brackets"),
        ("hop-with-port", _with(v4, first_hops=("10.0.0.1:53", *v4.first_hops[1:])), "a traced hop with a port"),
        ("hop-bracketed", _with(v6, first_hops=("[2001:db8:ffff::1]", *hops[1:])), "a traced hop in brackets"),
        ("hop-uncompressed", _with(v6, first_hops=("2001:db8:ffff:0:0:0:0:1", *hops[1:])), "a hop's zeros written"),
        ("second-hop-mapped-hex", _with(v6, first_hops=(hops[0], "::ffff:c000:201")), "the second hop in hex"),
        (
            "spare-for-port-leading-zero",
            _with(PROBE_SPARE_ANSWERED, observations=spare_zero),
            "a spare for its silent responder, the port written with a leading zero",
        ),
    )
    for name, report, clause in forms:
        yield _refused(f"probe-report-form-{name}", kind, fault, encode_probe_report(report), clause)


def _probe_family_cases() -> Iterator[Case]:
    """One address of the other family in each place a report holds one, the second observation's for a check that
    reads only the first, and a report whose family names the other one. A spare names the responder it stands in
    for, so the spare's case gives that responder the other family's address too, and the decoder meets it there
    first."""
    kind, code = Kind.PROBE_REPORT, ErrorCode.ADDRESS_FAMILY_MISMATCH
    v4, v6, other = PROBE_REACHABLE, "[2001:db8::99]:4433", "2001:db8::99"
    first, second = v4.observations
    answered, silent, spare = PROBE_SPARE_ANSWERED.observations
    spared = (answered, _with(silent, responder=v6), _with(spare, spare_for=v6))
    dial_back = _dial_back(v4)
    places: tuple[tuple[str, ProbeReport], ...] = (
        ("family", _with(v4, family=Family.IPV6)),
        ("bound", _with(v4, bound=v6)),
        ("listed", _with(v4, listed=v6)),
        ("third-hop", _with(v4, first_hops=(*v4.first_hops[:2], other))),
        ("second-responder", _with(v4, observations=(first, _with(second, responder=v6)))),
        ("second-observed", _with(v4, observations=(first, _with(second, observed=v6)))),
        ("spare-for", _with(PROBE_SPARE_ANSWERED, observations=spared)),
        ("dial-back-target", _with(v4, dial_back=msgspec.structs.replace(dial_back, target=v6))),
        ("dial-back-source", _with(v4, dial_back=msgspec.structs.replace(dial_back, source=v6))),
        ("advertised", _with(v4, class_=Reachable(advertised=v6))),
        ("endpoint-independent-observed", _with(PROBE_EIM, class_=EndpointIndependentNat(observed="192.0.2.9:4433"))),
        ("symmetric-observed", _with(PROBE_SYMMETRIC, class_=SymmetricNat(observed=v6))),
        ("only-responder", _with(PROBE_ONLY_RESPONDER_SILENT, class_=_refusal(OnlyResponderSilent(responder=v6)))),
        ("silent-responder", _with(PROBE_SILENT_RESPONDER, class_=_refusal(SilentResponder(responder=v6)))),
        ("unreachable", _with(PROBE_ADVERTISED_UNREACHABLE, class_=_refusal(AdvertisedUnreachable(advertised=v6)))),
        ("carrier-nat-at", _with(PROBE_CARRIER_NAT, class_=_refusal(CarrierNat(at=other, hop=2)))),
    )
    for name, report in places:
        clause = f"an address of the other family: {name.replace('-', ' ')}"
        yield _refused(f"probe-report-family-{name}", kind, code, encode_probe_report(report), clause)


def _probe_spare_cases() -> Iterator[Case]:
    """The spare-answered report with its spare standing in for something other than an earlier responder asked at
    once that didn't answer: the silent responder listed after the spare, responder A, which answered, and a first
    spare that was silent too. The probe writes none of them, and a decoder that takes one hands the classifier an
    answer it counts for the wrong responder."""
    kind, fault = Kind.PROBE_REPORT, ErrorCode.PROBE_REPORT_INVALID
    answered, silent, spare = PROBE_SPARE_ANSWERED.observations
    # why: a second spare in B's place, asked after the first was silent too, that names the first spare and not B
    second = Observation(responder="192.0.2.40:4433", observed=spare.observed, spare_for=spare.responder)
    lists = (
        ("before-its-responder", (answered, spare, silent), "a spare listed before the silent responder it names"),
        (
            "for-an-answer",
            (answered, silent, _with(spare, spare_for=answered.responder)),
            "a spare for A, which answered",
        ),
        (
            "for-a-spare",
            (answered, silent, _with(spare, observed=None), second),
            "a second spare that names the first, silent spare, not the responder both stand in for",
        ),
    )
    for name, observations, clause in lists:
        report = _with(PROBE_SPARE_ANSWERED, observations=observations)
        yield _refused(f"probe-report-spare-{name}", kind, fault, encode_probe_report(report), clause)


def _with[T: msgspec.Struct](value: T, **changes: object) -> T:
    return msgspec.structs.replace(value, **changes)


def _refusal(refusal: AdvertisedUnreachable | CarrierNat | OnlyResponderSilent | SilentResponder) -> NoQualifyingPath:
    return NoQualifyingPath(refusal=refusal)


def _refused(case_id: str, kind: Kind, code: ErrorCode, data: bytes, clause: str) -> Case:
    return Case(case_id=case_id, kind=kind, expect=code.value, clause=clause, data=data)


def _pretty(data: bytes) -> bytes:
    return json.dumps(json.loads(data), indent=2, sort_keys=True).encode()


def _dial_back(report: ProbeReport) -> DialBack:
    if report.dial_back is None:
        message = "the report holds no dial-back"
        raise TypeError(message)
    return report.dial_back
