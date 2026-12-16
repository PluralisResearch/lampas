"""The named values the contracts' golden corpus is built from, and the shape of one corpus case.

Each value is written by hand, never produced by the code under test: a decode round's frame, the plan frame sent to
the head, an fp8 frame with two tensors, a frame of two empty tensors, a frame with one tensor of each dtype, a decode
frame that also releases a session, a release-only frame, DeepSeek V4 Flash on three TCP stages, the same as a greedy
test ring's, V4 Flash on three TLS stages, V4 Pro on two Iroh stages, one round record, a probe report of each class
and each refusal, and one whose spare answered in a silent responder's place. Tensors are small so the files stay
readable; their shapes follow V4's (positions, streams, hidden). The TLS stages' hosts and the probe reports' public
addresses come from the documentation ranges (RFC 5737's 192.0.2.0/24, 198.51.100.0/24 and 203.0.113.0/24, and RFC
3849's 2001:db8::/32).
"""

import struct
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Final

import msgspec

from pluralis.contracts.errors import ErrorCode
from pluralis.contracts.frame import Codec, Dtype, FrameHeader, TensorDescriptor
from pluralis.contracts.manifest import EpochManifest, IrohAddress, Stage, TcpAddress, TlsAddress
from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.contracts.probe_report import (
    AdvertisedUnreachable,
    CarrierNat,
    DialBack,
    DialBackKind,
    EgressInterface,
    EndpointIndependentNat,
    Family,
    InterfaceKind,
    NoQualifyingPath,
    Observation,
    OnlyResponderSilent,
    ProbeReport,
    Reachable,
    SilentResponder,
    SymmetricNat,
    UdpBlocked,
    Vpn,
)
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.contracts.round_record import RoundRecord, RoundRow
from pluralis.contracts.stamps import StageStamp

GOLDENS: Final = PurePosixPath("contracts/goldens")
CORPUS_FILE: Final = GOLDENS / "corpus.json"
VALID: Final = "valid"
# why: the prefix layout, repeated here so a malformed case can carry lengths and a version the encoder never writes
RAW_PREFIX: Final = struct.Struct("<4sHII")


class Kind(StrEnum):
    """Which decoder a case is for."""

    FRAME = "frame"
    MANIFEST = "manifest"
    ROUND_RECORD = "round-record"
    PROBE_REPORT = "probe-report"


SCHEMA_FAULT: Final = {
    Kind.FRAME: ErrorCode.HEADER_INVALID,
    Kind.MANIFEST: ErrorCode.MANIFEST_INVALID,
    Kind.ROUND_RECORD: ErrorCode.ROUND_RECORD_INVALID,
    Kind.PROBE_REPORT: ErrorCode.PROBE_REPORT_INVALID,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Case:
    """One golden: its bytes, the outcome both decoders must give, and for a valid case the value it decodes to."""

    case_id: str
    kind: Kind
    expect: str
    clause: str
    data: bytes
    value: object = None

    @property
    def file(self) -> PurePosixPath:
        """The golden's path relative to `contracts/goldens`."""
        return PurePosixPath(self.kind.value) / f"{self.case_id}.bin"


FRAME_DECODE: Final = FrameHeader(
    plan=Plan(
        ring_epoch=3,
        fencing_token=2,
        plan_id=41,
        operation=Operation.DECODE,
        rows=(
            PlanRow(
                session_id="s-7f3a",
                session_epoch=1,
                start_position=128,
                position_count=6,
                tap_count=6,
                token_ids=(1201, 88, 4097, 17, 2, 30001),
            ),
        ),
        released_sessions=(),
    ),
    tensors=(
        TensorDescriptor(
            name="hidden", dtype=Dtype.BF16, shape=(6, 4, 8), codec=Codec.RAW, byte_offset=0, byte_length=384
        ),
    ),
    # why: the second departure wrapped past 2^32 microseconds after its start; the residence is departure - arrival
    # mod 2^32, the queue wait started - arrival (2,000 us), and the compute and send departure - started mod 2^32
    stage_stamps=(
        StageStamp(arrival_us=1_000_250, started_us=1_000_410, departure_us=1_012_730),
        StageStamp(arrival_us=4_294_960_000, started_us=4_294_962_000, departure_us=5_904),
    ),
)
FRAME_DECODE_PAYLOAD: Final = bytes(range(256)) + bytes(range(128))

FRAME_PLAN: Final = FrameHeader(
    plan=Plan(
        ring_epoch=3,
        fencing_token=2,
        plan_id=42,
        operation=Operation.PREFILL,
        rows=(
            PlanRow(
                session_id="s-a",
                session_epoch=1,
                start_position=0,
                position_count=4,
                tap_count=0,
                token_ids=(0, 1, 2, 3),
            ),
            PlanRow(
                session_id="s-b",
                session_epoch=2,
                start_position=32,
                position_count=4,
                tap_count=4,
                token_ids=(9, 8, 7, 6),
            ),
        ),
        released_sessions=(),
    ),
    tensors=(),
    stage_stamps=(),
)

FRAME_FP8: Final = FrameHeader(
    plan=Plan(
        ring_epoch=3,
        fencing_token=2,
        plan_id=43,
        operation=Operation.DECODE,
        rows=(
            PlanRow(
                session_id="s-c",
                session_epoch=1,
                start_position=10,
                position_count=2,
                tap_count=2,
                token_ids=(5, 6),
            ),
        ),
        released_sessions=(),
    ),
    tensors=(
        TensorDescriptor(
            name="values", dtype=Dtype.F8_E4M3, shape=(2, 4, 8), codec=Codec.RAW, byte_offset=0, byte_length=64
        ),
        TensorDescriptor(
            name="scales", dtype=Dtype.F32, shape=(2, 4), codec=Codec.RAW, byte_offset=64, byte_length=32
        ),
    ),
    stage_stamps=(
        StageStamp(arrival_us=10, started_us=12, departure_us=20),
        StageStamp(arrival_us=30, started_us=31, departure_us=40),
        StageStamp(arrival_us=50, started_us=55, departure_us=60),
    ),
)
FRAME_FP8_PAYLOAD: Final = bytes(range(96))

# why: two tensors with no elements whose other dimensions multiply past 2^64, the zero last and then first; a decoder
# that multiplies before it meets the zero refuses a frame the other language accepts
FRAME_EMPTY: Final = FrameHeader(
    plan=FRAME_DECODE.plan,
    tensors=(
        TensorDescriptor(
            name="empty_last",
            dtype=Dtype.U8,
            shape=(2_147_483_647, 2_147_483_647, 2_147_483_647, 0),
            codec=Codec.RAW,
            byte_offset=0,
            byte_length=0,
        ),
        TensorDescriptor(
            name="empty_first",
            dtype=Dtype.U8,
            shape=(0, 2_147_483_647, 2_147_483_647, 2_147_483_647),
            codec=Codec.RAW,
            byte_offset=0,
            byte_length=0,
        ),
    ),
    stage_stamps=(),
)

# why: one tensor of each dtype, the wider elements first so each offset stays a multiple of its size, with every
# byte length written from the dtype's width, so each language's size table is checked against the same numbers
FRAME_DTYPES: Final = FrameHeader(
    plan=FRAME_DECODE.plan,
    tensors=(
        TensorDescriptor(name="i64", dtype=Dtype.I64, shape=(2,), codec=Codec.RAW, byte_offset=0, byte_length=16),
        TensorDescriptor(name="f32", dtype=Dtype.F32, shape=(2,), codec=Codec.RAW, byte_offset=16, byte_length=8),
        TensorDescriptor(name="i32", dtype=Dtype.I32, shape=(2,), codec=Codec.RAW, byte_offset=24, byte_length=8),
        TensorDescriptor(name="bf16", dtype=Dtype.BF16, shape=(2,), codec=Codec.RAW, byte_offset=32, byte_length=4),
        TensorDescriptor(name="f16", dtype=Dtype.F16, shape=(2,), codec=Codec.RAW, byte_offset=36, byte_length=4),
        TensorDescriptor(
            name="f8_e4m3", dtype=Dtype.F8_E4M3, shape=(2,), codec=Codec.RAW, byte_offset=40, byte_length=2
        ),
        TensorDescriptor(
            name="f8_e5m2", dtype=Dtype.F8_E5M2, shape=(2,), codec=Codec.RAW, byte_offset=42, byte_length=2
        ),
        TensorDescriptor(name="u8", dtype=Dtype.U8, shape=(2,), codec=Codec.RAW, byte_offset=44, byte_length=2),
    ),
    stage_stamps=(),
)
FRAME_DTYPES_PAYLOAD: Final = bytes(range(46))

# why: a decode round that runs one session and frees another's state on every stage, as the body receives it. It
# carries the running session's hidden rows (the payload is FRAME_DECODE_PAYLOAD) and the head's stamp
FRAME_RELEASE: Final = FrameHeader(
    plan=Plan(
        ring_epoch=3,
        fencing_token=2,
        plan_id=44,
        operation=Operation.DECODE,
        rows=FRAME_DECODE.plan.rows,
        released_sessions=(SessionRef(session_id="s-a", session_epoch=1),),
    ),
    tensors=FRAME_DECODE.tensors,
    stage_stamps=FRAME_DECODE.stage_stamps[:1],
)

# why: a release with no row to run, as the head receives it. It has no tensor and no stamp, and its operation is
# decode, so it travels at decode priority
FRAME_RELEASE_ONLY: Final = FrameHeader(
    plan=Plan(
        ring_epoch=3,
        fencing_token=2,
        plan_id=45,
        operation=Operation.DECODE,
        rows=(),
        released_sessions=(
            SessionRef(session_id="s-7f3a", session_epoch=1),
            SessionRef(session_id="s-b", session_epoch=2),
        ),
    ),
    tensors=(),
    stage_stamps=(),
)

PROFILE: Final = ExecutionProfile(
    sampling=SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950),
    drafting_rule=DraftingRule.SAMPLED,
    draft_length=5,
    prefill_chunk_positions=32,
    engine_build="0.1.0+1a2b3c4d",
    test_ring_greedy=False,
    code_prefill_frames=False,
    code_decode_frames=False,
)

MANIFEST_FLASH: Final = EpochManifest(
    version=1,
    ring_id="ring-flash-1",
    ring_epoch=1,
    model_id="deepseek-ai/DeepSeek-V4-Flash",
    model_layer_count=43,
    stages=(
        Stage(node_id="node-head", layer_start=0, layer_end=15, address=TcpAddress(host="10.0.0.1", port=7000)),
        Stage(node_id="node-body", layer_start=15, layer_end=30, address=TcpAddress(host="10.0.0.2", port=7000)),
        Stage(node_id="node-tail", layer_start=30, layer_end=43, address=TcpAddress(host="10.0.0.3", port=7000)),
    ),
    coordinator_stage=2,
    profile=PROFILE,
)

# why: a greedy test ring's profile holds temperature 0 with the test ring's flag, the only pair that admits either
MANIFEST_GREEDY: Final = msgspec.structs.replace(
    MANIFEST_FLASH,
    profile=msgspec.structs.replace(
        PROFILE, sampling=msgspec.structs.replace(PROFILE.sampling, temperature_milli=0), test_ring_greedy=True
    ),
)

# why: the body listens on an IPv6 address, so the decoders parse both families; 40003 is the ring's TCP port on AWS
# and GCP boxes
TLS_BODY: Final = TlsAddress(public_key="9c1b07de5a443f2a" * 4, host="2001:db8::20", port=40003)
MANIFEST_TLS: Final = msgspec.structs.replace(
    MANIFEST_FLASH,
    ring_id="ring-flash-tls-1",
    stages=(
        Stage(
            node_id="node-head",
            layer_start=0,
            layer_end=15,
            address=TlsAddress(public_key="3f2a1c9b07de5a44" * 4, host="192.0.2.10", port=40003),
        ),
        Stage(
            node_id="node-body",
            layer_start=15,
            layer_end=30,
            address=TLS_BODY,
        ),
        Stage(
            node_id="node-tail",
            layer_start=30,
            layer_end=43,
            address=TlsAddress(public_key="77e0a1b2c3d41a2b" * 4, host="203.0.113.30", port=40003),
        ),
    ),
)

MANIFEST_IROH: Final = EpochManifest(
    version=1,
    ring_id="ring-pro-1",
    ring_epoch=7,
    model_id="deepseek-ai/DeepSeek-V4-Pro",
    model_layer_count=61,
    stages=(
        Stage(
            node_id="node-a",
            layer_start=0,
            layer_end=31,
            address=IrohAddress(
                endpoint_id="0123456789abcdef" * 4, direct_addresses=("192.0.2.10:4433", "[2001:db8::10]:4433")
            ),
        ),
        Stage(
            node_id="node-b",
            layer_start=31,
            layer_end=61,
            address=IrohAddress(endpoint_id="fedcba9876543210" * 4, direct_addresses=()),
        ),
    ),
    coordinator_stage=1,
    profile=msgspec.structs.replace(PROFILE, drafting_rule=DraftingRule.POINT_MASS, draft_length=3),
)

ROUND_DECODE: Final = RoundRecord(
    version=1,
    ring_epoch=3,
    fencing_token=2,
    plan_id=41,
    operation=Operation.DECODE,
    rows=(
        RoundRow(
            session_id="s-7f3a",
            session_epoch=1,
            start_position=128,
            position_count=6,
            draft_count=5,
            accepted_count=3,
            committed_count=4,
        ),
    ),
    stage_stamps=(
        StageStamp(arrival_us=1_000_250, started_us=1_000_410, departure_us=1_012_730),
        StageStamp(arrival_us=4_294_960_000, started_us=4_294_962_000, departure_us=5_904),
        StageStamp(arrival_us=77_000, started_us=77_300, departure_us=91_500),
    ),
    issued_us=2_000_000,
    completed_us=2_051_400,
    verify_us=900,
    draft_us=1_200,
)

# why: a rented box behind its provider's NAT, with a listed port mapping that a stranger's dial-back reached; the
# provider's NAT keeps the port, so A and B see the listed address, and the traced hops miss TTL 2
PROBE_REACHABLE: Final = ProbeReport(
    version=1,
    family=Family.IPV4,
    endpoint_id="0123456789abcdef" * 4,
    bound="10.0.0.5:4433",
    listed="203.0.113.7:41733",
    egress_interface=EgressInterface(name="eth0", kind=InterfaceKind.OTHER),
    first_hops=("10.0.0.1", None, "198.51.100.1"),
    observations=(
        Observation(responder="192.0.2.10:4433", observed="203.0.113.7:41733", spare_for=None),
        Observation(responder="198.51.100.20:4433", observed="203.0.113.7:41733", spare_for=None),
    ),
    dial_back=DialBack(target="203.0.113.7:41733", kind=DialBackKind.LISTED, source="192.0.2.30:50112"),
    class_=Reachable(advertised="203.0.113.7:41733"),
)

# why: a home box on Wi-Fi with a global IPv6 address behind its router's firewall, which drops the unsolicited
# dial-back, so it classes as an endpoint-independent NAT. Its address has two runs of two zero groups, which Rust and
# Python both write with the first as `::`, and its second hop is IPv4-mapped, which both write with the last 32 bits
# dotted
PROBE_EIM: Final = ProbeReport(
    version=1,
    family=Family.IPV6,
    endpoint_id="fedcba9876543210" * 4,
    bound="[2001:db8::1:0:0:1]:4433",
    listed=None,
    egress_interface=EgressInterface(name="wlp3s0", kind=InterfaceKind.WLAN),
    first_hops=("2001:db8:ffff::1", "::ffff:192.0.2.1"),
    observations=(
        Observation(responder="[2001:db8:a::10]:4433", observed="[2001:db8::1:0:0:1]:4433", spare_for=None),
        Observation(responder="[2001:db8:b::20]:4433", observed="[2001:db8::1:0:0:1]:4433", spare_for=None),
    ),
    dial_back=DialBack(target="[2001:db8::1:0:0:1]:4433", kind=DialBackKind.INTERFACE, source=None),
    class_=EndpointIndependentNat(observed="[2001:db8::1:0:0:1]:4433"),
)

# why: a home box behind a router that gives each destination a new port
PROBE_SYMMETRIC: Final = ProbeReport(
    version=1,
    family=Family.IPV4,
    endpoint_id="00112233445566778899aabbccddeeff" * 2,
    bound="192.168.1.20:4433",
    listed=None,
    egress_interface=EgressInterface(name="enp0s31f6", kind=InterfaceKind.OTHER),
    first_hops=("192.168.1.1", "198.51.100.1"),
    observations=(
        Observation(responder="192.0.2.10:4433", observed="203.0.113.50:60001", spare_for=None),
        Observation(responder="198.51.100.20:4433", observed="203.0.113.50:60002", spare_for=None),
    ),
    dial_back=None,
    class_=SymmetricNat(observed="203.0.113.50:60001"),
)

# why: each refusal on the report whose measurements produce it: a WireGuard egress, no responder answering, the one
# responder of a box with a listed address silent, one of two responders silent, a listed address the dial-back
# doesn't reach, and a carrier NAT's 100.64.0.0/10 address at the second traced hop
PROBE_VPN: Final = msgspec.structs.replace(
    PROBE_SYMMETRIC,
    egress_interface=EgressInterface(name="wg0", kind=InterfaceKind.WIREGUARD),
    class_=NoQualifyingPath(refusal=Vpn(interface="wg0", kind=InterfaceKind.WIREGUARD)),
)
PROBE_UDP_BLOCKED: Final = msgspec.structs.replace(
    PROBE_SYMMETRIC,
    observations=(
        Observation(responder="192.0.2.10:4433", observed=None, spare_for=None),
        Observation(responder="198.51.100.20:4433", observed=None, spare_for=None),
    ),
    class_=NoQualifyingPath(refusal=UdpBlocked()),
)
PROBE_ONLY_RESPONDER_SILENT: Final = msgspec.structs.replace(
    PROBE_REACHABLE,
    observations=(Observation(responder="192.0.2.10:4433", observed=None, spare_for=None),),
    dial_back=None,
    class_=NoQualifyingPath(refusal=OnlyResponderSilent(responder="192.0.2.10:4433")),
)
PROBE_SILENT_RESPONDER: Final = msgspec.structs.replace(
    PROBE_SYMMETRIC,
    observations=(
        Observation(responder="192.0.2.10:4433", observed="203.0.113.50:60001", spare_for=None),
        Observation(responder="198.51.100.20:4433", observed=None, spare_for=None),
    ),
    class_=NoQualifyingPath(refusal=SilentResponder(responder="198.51.100.20:4433")),
)
PROBE_ADVERTISED_UNREACHABLE: Final = msgspec.structs.replace(
    PROBE_REACHABLE,
    dial_back=DialBack(target="203.0.113.7:41733", kind=DialBackKind.LISTED, source=None),
    class_=NoQualifyingPath(refusal=AdvertisedUnreachable(advertised="203.0.113.7:41733")),
)
PROBE_CARRIER_NAT: Final = msgspec.structs.replace(
    PROBE_SYMMETRIC,
    first_hops=("192.168.1.1", "100.64.0.1", "198.51.100.1"),
    class_=NoQualifyingPath(refusal=CarrierNat(at="100.64.0.1", hop=2)),
)

# why: the rented box of PROBE_REACHABLE with responder B silent; the spare asked in B's place saw the listed address,
# as A did, and the dial-back reached it, so the box is reachable, where B's silence alone would refuse it
PROBE_SPARE_ANSWERED: Final = msgspec.structs.replace(
    PROBE_REACHABLE,
    observations=(
        Observation(responder="192.0.2.10:4433", observed="203.0.113.7:41733", spare_for=None),
        Observation(responder="198.51.100.20:4433", observed=None, spare_for=None),
        Observation(responder="198.51.100.30:4433", observed="203.0.113.7:41733", spare_for="198.51.100.20:4433"),
    ),
)
