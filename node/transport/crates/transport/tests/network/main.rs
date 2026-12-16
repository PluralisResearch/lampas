//! The network suite runs the transport over real sockets on localhost, TCP, TCP inside TLS and
//! Iroh, beside the memory adapter.
//!
//! `every_adapter` is the buffer-lifetime suite. Every adapter passes the same cases. Each case is
//! one async function over an `Adapter` that `on_every_adapter!` turns into one test per adapter,
//! named with the case's registry id. `paths` holds the cases of a QUIC link's start checks and
//! watchdog. `settings`, `quic`, `tcp`, `tls`, `tls_frames` and `tls_keep_warm` hold the cases of
//! the socket adapters' settings and of each adapter against a raw peer, which `tls_peer` builds
//! for TLS. The frames are whole frame v1 messages by their prefix (the transport reads nothing
//! else), with a fill byte per frame so a recycled or torn buffer shows as a wrong byte.

#![expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::arithmetic_side_effects,
    reason = "the suite's helpers sit outside a #[test] function, where a failed unwrap is the test's failure"
)]

mod every_adapter;
mod paths;
mod probe;
mod probe_command;
mod quic;
mod settings;
mod support;
mod tcp;
mod tls;
mod tls_frames;
mod tls_keep_warm;
mod tls_netns;
mod tls_peer;
