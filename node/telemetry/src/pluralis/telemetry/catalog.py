"""The closed event catalog of the node's Python processes lists each event's level, outcome, subsystem, phase and
fields.

Precedent: the events envelope and the one-event transaction of the observability skill (a `subsystem.object.verb`
name, severity as impact, the on-call question written first), on structlog's event dictionaries. An event's spec
fixes the envelope fields the sink adds (level, outcome, subsystem, phase) and the payload fields an emission
carries, exactly those and no others, so a field that could carry request text cannot ride along. Correlation ids
(`node_run_id`, `ring_id`, `epoch`, `session_id`) are bound by the caller, never listed here. Left out: the per-
subsystem JSON Schema files and the generated enums of the skill's transaction, since this module is the one source
until a Rust component emits; fixed messages, since an event's name says what happened; and sampling, since nothing
is emitted per frame. The coordinator's events say how each request began and ended, which results it dropped, and when
its ring stalled and resumed; a request's admission carries what a replay needs besides its prompt (the draw seed and
namespace, the sampling values in thousandths, the drafting rule and K, the limits and the admission time on the tail's
clock), and no event holds a token id or request text. A stage that loads its weights from a checkpoint says which
weights it loaded, by the weights digest's first `DIGEST_HEX` hex digits, and how long the load took; the stage's fetch
says where each of its files came from. Each QUIC link says whether its start check found it on its manifest's
addresses and which address it moved to if it left them, each address as the transport renders it and the allowed set
as its IPs joined by commas, since an event's values are text or integers. A stage says which connections its TLS
acceptor refused before its predecessor's link formed, by reason, source IP and cumulative count. The coordinator's
OpenAI endpoint says where it listens and which HTTP requests it refused by code and status, and a library's log record
becomes an event naming its logger, level and exception type alone, so no message a library formats from a request
reaches the record.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final

# why: the envelope carries a digest as its first 12 hex digits, enough to tell the checkpoints and builds of a fleet
# apart in a record, as the observability skill's envelope prescribes
DIGEST_HEX: Final = 12


class Level(StrEnum):
    """Severity as impact: INFO a handled condition, WARNING a fail-closed guard engaged, ERROR no designed handler."""

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class Outcome(StrEnum):
    """Whether the operation an event records succeeded."""

    SUCCESS = "success"
    FAILURE = "failure"


class Phase(StrEnum):
    """The part of a process's life an event belongs to."""

    START = "start"
    SERVE = "serve"
    STOP = "stop"


class EventName(StrEnum):
    """Every event a node's Python process may emit."""

    ENGINE_PROCESS_STARTED = "engine.process.started"
    ENGINE_PROCESS_STOPPED = "engine.process.stopped"
    ENGINE_PROCESS_FAILED = "engine.process.failed"
    ENGINE_DEVICE_BOUND = "engine.device.bound"
    ENGINE_KERNEL_BOUND = "engine.kernel.bound"
    ENGINE_GRAPH_BOUND = "engine.graph.bound"
    ENGINE_FAMILY_WARMED = "engine.family.warmed"
    ENGINE_EAGER_BOUND = "engine.eager.bound"
    ENGINE_STREAM_BOUND = "engine.stream.bound"
    ENGINE_WEIGHTS_LOADED = "engine.weights.loaded"
    ENGINE_PINNING_REFUSED = "engine.pinning.refused"
    ENGINE_WEIGHTS_FETCHED = "engine.weights.fetched"
    ENGINE_WEIGHTS_MISSED = "engine.weights.missed"
    ENGINE_WEIGHTS_RETRIED = "engine.weights.retried"
    ENGINE_SOURCE_FAILED = "engine.source.failed"
    TRANSPORT_ENDPOINT_BOUND = "transport.endpoint.bound"
    TRANSPORT_LINK_OPENED = "transport.link.opened"
    TRANSPORT_LINK_CLOSED = "transport.link.closed"
    TRANSPORT_PATH_CHECKED = "transport.path.checked"
    TRANSPORT_PATH_LEFT = "transport.path.left"
    STAGE_FRAME_FENCED = "stage.frame.fenced"
    STAGE_FRAME_REFUSED = "stage.frame.refused"
    STAGE_FRAME_TIMING = "stage.frame.timing"
    STAGE_FRAME_TIMINGS_ENDED = "stage.frame.timings.ended"
    STAGE_READY = "stage.ready"
    STAGE_STATE_RELEASED = "stage.state.released"
    SESSION_REQUEST_ADMITTED = "session.request.admitted"
    SESSION_REQUEST_REFUSED = "session.request.refused"
    SESSION_REQUEST_FINISHED = "session.request.finished"
    COORDINATOR_RESULT_DROPPED = "coordinator.result.dropped"
    ENGINE_RING_STALLED = "engine.ring.stalled"
    ENGINE_RING_RESUMED = "engine.ring.resumed"
    API_SERVER_LISTENING = "api.server.listening"
    API_REQUEST_REFUSED = "api.request.refused"
    ENGINE_LIBRARY_LOGGED = "engine.library.logged"


@dataclass(frozen=True, slots=True, kw_only=True)
class EventSpec:
    """One event's spec gives its level and outcome, its subsystem and phase, the payload fields every emission
    carries, and the question it answers. An emission whose `reason` is one of `info_reasons` records routine operation
    instead, at INFO and as a success (a link this side closed)."""

    level: Level
    outcome: Outcome
    subsystem: str
    phase: Phase
    fields: tuple[str, ...]
    question: str
    info_reasons: frozenset[str] = frozenset()


EVENTS: Final[Mapping[EventName, EventSpec]] = MappingProxyType(
    {
        EventName.ENGINE_PROCESS_STARTED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="engine",
            phase=Phase.START,
            fields=("node_id", "stage_index", "layer_start", "layer_end", "adapter", "address"),
            question="which stage is this process, with which layers and which address?",
        ),
        EventName.ENGINE_PROCESS_STOPPED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="engine",
            phase=Phase.STOP,
            fields=("reason",),
            question="did the process stop cleanly, and why: its input closed (input_closed) or a link (link_closed)?",
        ),
        EventName.ENGINE_PROCESS_FAILED: EventSpec(
            level=Level.ERROR,
            outcome=Outcome.FAILURE,
            subsystem="engine",
            phase=Phase.STOP,
            fields=("reason",),
            question="which invariant failed: a refusal's code (engine_build_mismatch), a lost link's cause "
            "(key_refused) or the exception's type?",
        ),
        EventName.ENGINE_DEVICE_BOUND: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="engine",
            phase=Phase.START,
            fields=("device", "capability", "arch_list", "kernel_image"),
            question="which GPU does a stage compute on (cuda:N, its capability as 8.9), which architectures does its "
            "torch build carry (sm_86 sm_90 ...), and which of them runs torch's kernels on it?",
        ),
        EventName.ENGINE_KERNEL_BOUND: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="engine",
            phase=Phase.START,
            fields=("operator", "kernel", "config"),
            question="which vendored kernel computes each operator on a GPU stage, and in which configuration (BV=32 "
            "num_warps=4 num_stages=2), so a measurement names the kernels it measured?",
        ),
        EventName.ENGINE_GRAPH_BOUND: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="engine",
            phase=Phase.START,
            fields=("family", "key", "parts", "capture_us"),
            question="which CUDA graphs does a GPU stage replay (each step's family and key, the graph parts its "
            "capture holds, its warm-up and capture time in microseconds), so a measurement names the graphs it ran?",
        ),
        EventName.ENGINE_FAMILY_WARMED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="engine",
            phase=Phase.START,
            fields=("family", "graphs", "warm_ms"),
            question="how long did a GPU stage's start spend warming and capturing each family of its steps (decode, "
            "verify-chunk, prefill-chunk, the drafter's), with the kernels each family's first run built, so a start "
            "that outlasts its neighbours' names the family that slowed it?",
        ),
        EventName.ENGINE_EAGER_BOUND: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="engine",
            phase=Phase.START,
            fields=("family",),
            question="which execution families does a stage run eagerly (moe, per-position), so a measurement names "
            "what ran outside its graphs?",
        ),
        EventName.ENGINE_STREAM_BOUND: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="engine",
            phase=Phase.START,
            fields=("operation", "requested_priority", "priority"),
            question="at which stream priority does each operation's work run on a GPU stage, the end of the device's "
            "range it asked for (-3 greatest, 0 least) beside the priority its stream holds?",
        ),
        EventName.ENGINE_WEIGHTS_LOADED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="engine",
            phase=Phase.START,
            fields=(
                "file_count",
                "byte_count",
                "load_ms",
                "read_ms",
                "hash_ms",
                "read_wait_ms",
                "copy_ms",
                "files_at_once",
                "usable_cpus",
                "weights_digest",
            ),
            question="which weights did the stage load from its checkpoint (the weights digest), from how many files "
            "and bytes, how long did the load take, how long did its files take reading, hashing, waiting for reads "
            "and copying, summed over the files it read at once, and how many files did it read at once on how many "
            "usable CPUs?",
        ),
        EventName.ENGINE_PINNING_REFUSED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.FAILURE,
            subsystem="engine",
            phase=Phase.START,
            fields=("planned_files_at_once", "files_at_once"),
            question="did a stage's checkpoint load read fewer files at once than it planned, because the host would "
            "not pin the page-locked buffers of the rest, and how many did it read at once?",
        ),
        EventName.ENGINE_WEIGHTS_FETCHED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="engine",
            phase=Phase.START,
            fields=("file_name", "byte_count", "fetch_ms", "store_range_count", "hub_range_count", "store_failure"),
            question="where did each checkpoint file a stage fetched come from (ranges from the store and from the "
            "Hub, none for a file already in place), how many bytes, how long from the fetch's start until it was in "
            "place, and why the store first failed it?",
        ),
        EventName.ENGINE_WEIGHTS_MISSED: EventSpec(
            level=Level.WARNING,
            outcome=Outcome.FAILURE,
            subsystem="engine",
            phase=Phase.START,
            fields=("file_name", "reason"),
            question="which checkpoint file did a stage's fetch not place, and how did each source fail its range?",
        ),
        EventName.ENGINE_WEIGHTS_RETRIED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.FAILURE,
            subsystem="engine",
            phase=Phase.START,
            fields=("file_name", "source", "attempt", "reason", "wait_ms"),
            question="how often does a source throttle or drop a stage's fetch, why, and how long did each retry "
            "wait?",
        ),
        EventName.ENGINE_SOURCE_FAILED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.FAILURE,
            subsystem="engine",
            phase=Phase.START,
            fields=("file_name", "source", "reason", "next_source"),
            question="why did a source fail a checkpoint file a stage fetched, and which source took it over, written "
            "before that source starts, so a fetch killed in its fallback keeps the cause?",
        ),
        EventName.TRANSPORT_ENDPOINT_BOUND: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="transport",
            phase=Phase.START,
            fields=("address", "decode_keep_warm"),
            question="which address does this stage's endpoint run on, and do the links it dials pad their idle "
            "decode connections (decode_keep_warm 1) or not (0), as the endpoint bound it?",
        ),
        EventName.TRANSPORT_LINK_OPENED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="transport",
            phase=Phase.START,
            fields=("direction", "peer", "incarnation"),
            question="did each hop come up, and with which peer?",
        ),
        EventName.TRANSPORT_LINK_CLOSED: EventSpec(
            level=Level.WARNING,
            outcome=Outcome.FAILURE,
            subsystem="transport",
            phase=Phase.SERVE,
            fields=("direction", "reason", "cause", "incarnation", "paths_opened", "paths_selected"),
            question="why did a hop close: this side (local), its peer (peer), a protocol fault (protocol) or I/O "
            "(io), and what caused an I/O close: no packet within the idle or user timeout (timed_out), the peer's "
            "stateless reset or a TCP reset (reset), the peer's close of the connection or a stream, or a TLS alert "
            "(closed_by_peer), a TLS record that failed authentication (bad_record), the TLS successor's refusal of "
            "this stage's key (key_refused), a TLS stream that ended without close_notify (truncated), a QUIC "
            "transport error (transport_error), this side's close (locally_closed), the peer's refusal of the link's "
            "start path (path_refused), a watchdog's close on a path outside the link's set at either end "
            "(path_left) or another failure (other), with none for the other kinds; and did the link change path "
            "inside its traced set, and how often (the admitted path openings and selections its watchdog read, 0 on "
            "a link no check ran on)?",
            info_reasons=frozenset({"local"}),
        ),
        EventName.TRANSPORT_PATH_CHECKED: EventSpec(
            level=Level.WARNING,
            outcome=Outcome.FAILURE,
            subsystem="transport",
            phase=Phase.START,
            fields=("direction", "peer", "reason", "local_address", "remote_address", "allowed_addresses"),
            question="did each end of this hop start on its traced pair (admitted), and if not, which address did it "
            "see (path_outside_manifest) against those the manifest allowed?",
            info_reasons=frozenset({"admitted"}),
        ),
        EventName.TRANSPORT_PATH_LEFT: EventSpec(
            level=Level.WARNING,
            outcome=Outcome.FAILURE,
            subsystem="transport",
            phase=Phase.SERVE,
            fields=("direction", "peer", "remote_address", "allowed_addresses", "incarnation"),
            question="which address did this link move to, at which end, and what did its manifest allow?",
        ),
        EventName.STAGE_FRAME_FENCED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.FAILURE,
            subsystem="stage",
            phase=Phase.SERVE,
            fields=("reason", "plan_id"),
            question="how many frames did a stage drop, and why (ring_epoch, fencing_token, session_epoch, "
            "unknown_session)?",
        ),
        EventName.STAGE_FRAME_REFUSED: EventSpec(
            level=Level.WARNING,
            outcome=Outcome.FAILURE,
            subsystem="stage",
            phase=Phase.SERVE,
            fields=("reason", "peer", "source", "count"),
            question="what malformed input or refused connection arrived, by contract error code or engine reason, "
            "from which peer (the key or address its link proved; empty for a connection the TLS acceptor refused "
            "before a link existed) and which source (the IP the acceptor refused it from, others for sources past "
            "the record's bound; empty for a frame or link, whose peer names it), and how often (the acceptor's "
            "cumulative count for that reason and source, or 1 for one frame or link): an address no expected peer "
            "names (address_refused), a key the manifest doesn't name (unexpected_peer) or a failed handshake "
            "(handshake_failed)?",
        ),
        EventName.STAGE_FRAME_TIMING: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="stage",
            phase=Phase.SERVE,
            fields=(
                "ring_epoch",
                "fencing_token",
                "plan_id",
                "priority",
                "first_us",
                "last_us",
                "receive_us",
                "queue_us",
                "compute_us",
                "encode_us",
                "credit_wait_us",
                "egress_us",
                "received_bytes",
                "sent_bytes",
            ),
            question="on a profiled test ring, where did a stage's share of a round go: receiving, queues, compute, "
            "encoding, the successor's credit or the send?",
        ),
        EventName.STAGE_FRAME_TIMINGS_ENDED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="stage",
            phase=Phase.STOP,
            fields=("lost_count",),
            question="did a profiled stage's timing events cover every frame it handled, or how many did it lose?",
        ),
        EventName.STAGE_READY: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="stage",
            phase=Phase.START,
            fields=("control_version", "ring_epoch", "warm_ms", "graphs"),
            question="is this stage built, how long did its build take, and how many graphs does it hold?",
        ),
        EventName.STAGE_STATE_RELEASED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="stage",
            phase=Phase.SERVE,
            fields=("positions_count",),
            question="was each session's state freed on each stage, and how many positions did it hold?",
        ),
        EventName.SESSION_REQUEST_ADMITTED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="session",
            phase=Phase.SERVE,
            fields=(
                "seed_hex",
                "namespace",
                "temperature_milli",
                "top_p_milli",
                "drafting_rule",
                "draft_length",
                "prompt_count",
                "max_new_tokens",
                "stop_count",
                "admitted_us",
            ),
            question="with which draw seed (16 hex digits), namespace, sampling values, drafting rule, K and limits "
            "was each request admitted, and when on the tail's clock, so its run can be replayed from the records?",
        ),
        EventName.SESSION_REQUEST_REFUSED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.FAILURE,
            subsystem="session",
            phase=Phase.SERVE,
            fields=("reason", "prompt_count"),
            question="which requests did the endpoint refuse before issuing anything, and why (an unsupported option, "
            "a value out of range, a token outside the vocabulary, context_too_long, coordinator_stopped)?",
        ),
        EventName.SESSION_REQUEST_FINISHED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="session",
            phase=Phase.SERVE,
            fields=("reason", "prompt_count", "committed_count"),
            question="why did a request end (stop_token, max_tokens, cancelled), and with how many tokens?",
        ),
        EventName.COORDINATOR_RESULT_DROPPED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.FAILURE,
            subsystem="coordinator",
            phase=Phase.SERVE,
            fields=("plan_id", "reason"),
            question="which results arrived stale, and why (ring_epoch, fencing_token, unknown_plan, row_mismatch, "
            "session_ended)?",
        ),
        EventName.ENGINE_RING_STALLED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.FAILURE,
            subsystem="engine",
            phase=Phase.SERVE,
            fields=("waited_ms", "deadline_ms", "in_flight_count"),
            question="when did the coordinator's oldest plan in flight pass a tenth of its result deadline, so the "
            "ring stopped returning results, how long will it wait before it ends the ring, and how many plans were "
            "waiting?",
        ),
        EventName.ENGINE_RING_RESUMED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="engine",
            phase=Phase.SERVE,
            fields=("stalled_ms",),
            question="how long did a stall last, from the issue of the plan that stalled to the moment every plan in "
            "flight was younger than the notice again?",
        ),
        EventName.API_SERVER_LISTENING: EventSpec(
            level=Level.INFO,
            outcome=Outcome.SUCCESS,
            subsystem="api",
            phase=Phase.START,
            fields=("host", "port"),
            question="is the coordinator's OpenAI endpoint up, and on which loopback address and port?",
        ),
        EventName.API_REQUEST_REFUSED: EventSpec(
            level=Level.INFO,
            outcome=Outcome.FAILURE,
            subsystem="api",
            phase=Phase.SERVE,
            fields=("code", "status_code"),
            question="which HTTP requests did the endpoint refuse before the coordinator saw them, by code and status "
            "(unsupported_field, request_in_flight, invalid_host and the rest); never a field's value or a prompt?",
        ),
        EventName.ENGINE_LIBRARY_LOGGED: EventSpec(
            level=Level.WARNING,
            outcome=Outcome.FAILURE,
            subsystem="engine",
            phase=Phase.SERVE,
            fields=("logger_name", "level_name", "error_type"),
            question="what did a library on the engine's path, the HTTP server among them, report at WARNING or "
            "above, by its logger, level and exception type, its message and traceback never written?",
        ),
    }
)
