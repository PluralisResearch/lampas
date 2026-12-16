//! The socket adapters' settings. An endpoint refuses a setting outside its range before it binds
//! anything.

use std::time::Duration;

use pluralis_transport::config::Pacing;
use pluralis_transport::quic::QuicEndpoint;
use pluralis_transport::tcp::TcpEndpoint;
use pluralis_transport::tls::TlsEndpoint;
use pluralis_transport::{
    Error, PRODUCTION, QUIC_PRODUCTION, QuicSettings, TLS_PRODUCTION, TlsSettings, TransportConfig,
};

use crate::support::{LOCALHOST, case};

/// A QUIC setting changed from the production settings.
type Change = fn(&mut QuicSettings);

/// The QUIC cases each name the setting that a change must be refused by, or the name of an
/// accepted one, and whether it binds.
const QUIC_CASES: [(&str, Change, bool); 30] = [
    (
        "stream_receive_window",
        |s| s.stream_receive_window.value = 0,
        false,
    ),
    (
        "stream_receive_window",
        |s| s.stream_receive_window.value = (8 << 20) + 1,
        false,
    ),
    ("send_window", |s| s.send_window.value = 0, false),
    (
        "send_window",
        |s| s.send_window.value = (16 << 20) + 1,
        false,
    ),
    (
        "send_window",
        |s| s.send_window.value = (16 << 20) - 1,
        false,
    ),
    (
        "a send window of twice a narrowed stream window",
        |s| {
            s.stream_receive_window.value = 1 << 20;
            s.send_window.value = 2 << 20;
        },
        true,
    ),
    (
        "idle_timeout",
        |s| s.idle_timeout.value = Duration::ZERO,
        false,
    ),
    (
        "idle_timeout",
        |s| s.idle_timeout.value = Duration::from_nanos(3_000_000_001),
        false,
    ),
    (
        "idle_timeout",
        |s| {
            s.idle_timeout.value = Duration::from_micros(500);
            s.keep_alive.value = Duration::from_micros(100);
        },
        false,
    ),
    ("keep_alive", |s| s.keep_alive.value = Duration::ZERO, false),
    (
        "keep_alive",
        |s| s.keep_alive.value = Duration::from_micros(100),
        false,
    ),
    (
        "keep_alive",
        |s| {
            s.idle_timeout.value = Duration::from_micros(3_900);
            s.keep_alive.value = Duration::from_micros(1_200);
        },
        false,
    ),
    (
        "idle_timeout",
        |s| {
            s.idle_timeout.value = Duration::from_millis(2);
            s.keep_alive.value = Duration::from_millis(1);
        },
        false,
    ),
    (
        "the shortest timeouts",
        |s| {
            s.idle_timeout.value = Duration::from_millis(3);
            s.keep_alive.value = Duration::from_millis(1);
        },
        true,
    ),
    (
        "keep_alive",
        |s| s.keep_alive.value = Duration::from_millis(1_001),
        false,
    ),
    (
        "keep_alive",
        |s| s.keep_alive.value = Duration::from_secs(3),
        false,
    ),
    (
        "packet_threshold",
        |s| s.packet_threshold.value = Some(2),
        false,
    ),
    (
        "packet_threshold",
        |s| s.packet_threshold.value = Some(3),
        true,
    ),
    ("decode_priority", |s| s.decode_priority.value = 0, false),
    (
        "decode_priority",
        |s| {
            s.decode_priority.value = i32::MAX;
            s.prefill_priority.value = i32::MAX;
        },
        false,
    ),
    (
        "decode one above prefill at the integer maximum",
        |s| {
            s.decode_priority.value = i32::MAX;
            s.prefill_priority.value = 2_147_483_646;
        },
        true,
    ),
    (
        "pacing",
        |s| s.pacing.value = Pacing::Burst { ceiling: 11_999 },
        false,
    ),
    (
        "pacing",
        |s| {
            s.pacing.value = Pacing::Burst {
                ceiling: 2 * 1024 * 1024 + 1,
            };
        },
        false,
    ),
    (
        "a burst limit of 64 KiB",
        |s| s.pacing.value = Pacing::Burst { ceiling: 65_536 },
        true,
    ),
    (
        "the application-limited renewal",
        |s| s.pacing.value = Pacing::AppLimited,
        true,
    ),
    (
        "watchdog",
        |s| s.watchdog.value = Some(Duration::from_secs(3)),
        false,
    ),
    ("relays", |s| s.relays.value = true, false),
    (
        "segmentation_offload",
        |s| s.segmentation_offload.value = true,
        false,
    ),
    ("portmapper", |s| s.portmapper.value = true, false),
    ("production", |_unchanged| {}, true),
];

/// A TLS setting changed from the production settings.
type TlsChange = fn(&mut TlsSettings);

/// The TLS cases, as the QUIC ones: a zero or widened buffer limit and a zero or widened user timeout are refused, as
/// are a keep-warm idle of zero or past its 185 ms, which could let Linux's 200 ms floor restart the window first, and
/// a keep-warm window past 2 s or under the idle, which no pad could ever be due within; the production settings, and
/// the narrowest of each with the keep-warm off, bind.
const TLS_CASES: [(&str, TlsChange, bool); 10] = [
    ("buffer_limit", |s| s.buffer_limit.value = 0, false),
    ("buffer_limit", |s| s.buffer_limit.value = 65_537, false),
    (
        "user_timeout",
        |s| s.user_timeout.value = Duration::ZERO,
        false,
    ),
    (
        "user_timeout",
        |s| s.user_timeout.value = Duration::from_nanos(330_000_000_001),
        false,
    ),
    (
        "keep_warm_idle",
        |s| s.keep_warm.keep_warm_idle.value = Duration::ZERO,
        false,
    ),
    (
        "keep_warm_idle",
        |s| s.keep_warm.keep_warm_idle.value = Duration::from_nanos(185_000_001),
        false,
    ),
    (
        "keep_warm_window",
        |s| s.keep_warm.keep_warm_window.value = Duration::from_millis(184),
        false,
    ),
    (
        "keep_warm_window",
        |s| s.keep_warm.keep_warm_window.value = Duration::from_nanos(2_000_000_001),
        false,
    ),
    (
        "the narrowest bounds",
        |s| {
            s.buffer_limit.value = 1;
            s.user_timeout.value = Duration::from_millis(1);
            s.keep_warm.decode_keep_warm.value = false;
            s.keep_warm.keep_warm_idle.value = Duration::from_millis(1);
            s.keep_warm.keep_warm_window.value = Duration::from_millis(1);
        },
        true,
    ),
    ("production", |_unchanged| {}, true),
];

/// A socket endpoint refuses, by name and before it binds, a setting outside its range. On TCP that
/// includes a zero accept backlog, which reached tokio's channel constructor and panicked. On QUIC
/// it includes a zero or widened window, a send window below twice the stream window, an idle
/// timeout under 3 ms or above 3 s, a keepalive under 1 ms or above a third of the idle timeout, a
/// packet threshold under 3, decode not above prefill, the portmapper on, which offers peers a
/// mapped address no route trace proved, a burst ceiling under the 12,000 B initial window, where
/// the limit would have no room, or above 2 MiB, which would let a flight send more unpaced than
/// the largest decode frame, and a value for a setting the adapter does not apply.
/// noq-proto sends the idle timeout in whole milliseconds. So 500 us went out as zero,
/// which QUIC reads as no timeout, and a dead peer held its link. An idle timeout of 2 ms leaves no
/// 1 ms keepalive within a third of it, so it is refused by its own name rather than as a keepalive
/// outside an empty range. The keepalive is held to a third of the idle timeout's whole
/// milliseconds, so 1.2 ms is refused against 3.9 ms, which goes out as 3 ms. A send window one
/// byte under twice the stream window, which let prefill's unacknowledged bytes block decode's
/// writes, is refused. The production settings, a threshold of 3, a 1 MiB stream window with a 2
/// MiB send window, a burst limit of 64 KiB, the application-limited renewal alone, and an idle
/// timeout of 3 ms with a keepalive of 1 ms bind. Decode and prefill
/// both at `i32::MAX` are refused, where a floor of prefill plus one, saturated, took them as
/// ordered, and decode at `i32::MAX` above prefill one below it binds.
/// Segmentation offload turned on is refused, since it is off in production.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn config_2__a_socket_endpoint_refuses_a_setting_outside_its_range_before_it_binds() {
    let backlog = TransportConfig {
        accept_backlog: case(0),
        ..PRODUCTION
    };
    let refused = TcpEndpoint::bind(LOCALHOST, backlog)
        .await
        .map(|_endpoint| ());
    assert!(
        matches!(&refused, Err(Error::Setting { setting, .. }) if *setting == "accept_backlog"),
        "{refused:?}"
    );
    for (setting, change, accepted) in QUIC_CASES {
        let mut settings = QUIC_PRODUCTION;
        change(&mut settings);
        let outcome = QuicEndpoint::bind(LOCALHOST, PRODUCTION, settings).await;
        match (accepted, outcome) {
            (true, Ok(_)) => {}
            (false, Err(Error::Setting { setting: named, .. })) if named == setting => {}
            (accepted, outcome) => panic!(
                "{setting}: expected accepted={accepted}, got {:?}",
                outcome.map(|_endpoint| "a bound endpoint")
            ),
        }
    }
    for (setting, change, accepted) in TLS_CASES {
        let mut settings = TLS_PRODUCTION;
        change(&mut settings);
        let outcome = TlsEndpoint::bind(LOCALHOST, PRODUCTION, settings).await;
        match (accepted, outcome) {
            (true, Ok(_)) => {}
            (false, Err(Error::Setting { setting: named, .. })) if named == setting => {}
            (accepted, outcome) => panic!(
                "{setting}: expected accepted={accepted}, got {:?}",
                outcome.map(|_endpoint| "a bound endpoint")
            ),
        }
    }
}

/// A QUIC or TLS endpoint refuses the unspecified address, `0.0.0.0` or `[::]`, an IPv4-mapped one
/// included, as the setting `address`, before it binds. A QUIC socket there offers its peers every
/// interface address of its family as NAT traversal candidates, so a link could leave the address
/// pair its hop's route trace proved; a TLS endpoint there would dial from whichever address the
/// kernel picked, which its peer's address check compares with the manifest.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn config_2__a_quic_or_tls_endpoint_refuses_the_unspecified_address_before_it_binds() {
    for text in ["0.0.0.0:0", "[::]:0", "[::ffff:0.0.0.0]:0"] {
        let address: std::net::SocketAddr = text.parse().expect("a socket address");
        let outcome = QuicEndpoint::bind(address, PRODUCTION, QUIC_PRODUCTION)
            .await
            .map(|_endpoint| ());
        assert!(
            matches!(&outcome, Err(Error::Setting { setting, .. }) if *setting == "address"),
            "{text}: {outcome:?}"
        );
        let outcome = TlsEndpoint::bind(address, PRODUCTION, TLS_PRODUCTION)
            .await
            .map(|_endpoint| ());
        assert!(
            matches!(&outcome, Err(Error::Setting { setting, .. }) if *setting == "address"),
            "tls, {text}: {outcome:?}"
        );
    }
}
