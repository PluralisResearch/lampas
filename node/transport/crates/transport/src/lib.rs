//! The transport is the port a stage uses to send frames to its successor and receive them from its
//! predecessor, along with its adapters, which are memory (tests), TCP (the benchmark), TCP inside
//! TLS (a ring's links) and Iroh QUIC (built, and off a ring until its burst-pacing fix has numbers).
//!
//! A link carries frame v1 messages one way, in two priorities of one traffic class. Decode never
//! waits behind prefill, and the egress owner writes prefill in bounded slices. Every buffer is a
//! lease from a pool sized to its priority's window. A [`SendBuffer`] is acquired, filled,
//! submitted and becomes reusable once written, and a [`ReceivedFrame`] is received and, when
//! dropped, consumed, which grants its credit back to the sender. Credits are the receiver's
//! cumulative frame limits and belong to one link incarnation, so a buffer, frame or ticket of one
//! incarnation is refused by any other. The shape follows the pair benchmark's transport (one
//! connection protocol under every adapter, the endpoint settings written once with their sources)
//! and QUIC's own flow control (cumulative limits, RFC 9000 section 4). It leaves out the
//! benchmark's striping and acknowledgements, which measure the network rather than carry the ring.

pub mod buffers;
mod burst;
pub mod config;
pub mod counters;
mod egress;
pub mod error;
pub mod inbound;
mod ingress;
pub mod keep_warm;
pub mod link;
pub mod memory;
pub mod outbound;
pub mod path;
pub mod port;
pub mod probe;
mod queue;
pub mod quic;
pub mod received;
mod sync;
pub mod tcp;
pub mod tls;
pub mod wire;

pub use buffers::{BUFFER_ALIGN, BufferRegion, SendBuffer};
pub use config::{
    PROBE_PRODUCTION, PRODUCTION, ProbeSettings, QUIC_PRODUCTION, QuicSettings, TLS_PRODUCTION,
    TlsSettings, TransportConfig,
};
pub use counters::{PathCounters, PathStats, TransportAddr};
pub use error::{CloseReason, Error, IoCause, Refusal, RefusalReason};
pub use inbound::Inbound;
pub use keep_warm::{KEEP_WARM_PRODUCTION, KeepWarm};
pub use outbound::{Credit, Outbound, SendTicket, TicketId};
pub use path::{LinkFault, LinkPath, PathSet};
pub use port::{EndpointState, Incarnation, LinkId, LinkState, Priority, TransportPort};
pub use received::ReceivedFrame;
