//! The settings boundary: an endpoint refuses, by name and before it binds anything, a transport setting outside its
//! range, so a zero capacity never reaches a channel constructor and a widened window never reaches a pool.

#![expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]

use std::time::Duration;

use pluralis_transport::config::Sourced;
use pluralis_transport::memory::{MemoryEndpoint, MemoryNetwork};
use pluralis_transport::{Error, PRODUCTION, TransportConfig};

const fn case<T>(value: T) -> Sourced<T> {
    Sourced {
        value,
        source: "the case",
    }
}

const fn decode_window(value: u32) -> TransportConfig {
    TransportConfig {
        decode_window: case(value),
        ..PRODUCTION
    }
}

const fn prefill_window(value: u32) -> TransportConfig {
    TransportConfig {
        prefill_window: case(value),
        ..PRODUCTION
    }
}

const fn decode_max(value: u64) -> TransportConfig {
    TransportConfig {
        decode_max_frame_bytes: case(value),
        ..PRODUCTION
    }
}

const fn prefill_max(value: u64) -> TransportConfig {
    TransportConfig {
        prefill_max_frame_bytes: case(value),
        ..PRODUCTION
    }
}

const fn slice(value: u32) -> TransportConfig {
    TransportConfig {
        prefill_queue_limit_bytes: case(value),
        ..PRODUCTION
    }
}

const fn hello(nanoseconds: u64) -> TransportConfig {
    TransportConfig {
        hello_timeout: case(Duration::from_nanos(nanoseconds)),
        ..PRODUCTION
    }
}

const fn close(nanoseconds: u64) -> TransportConfig {
    TransportConfig {
        close_timeout: case(Duration::from_nanos(nanoseconds)),
        ..PRODUCTION
    }
}

const fn pipe(value: usize) -> TransportConfig {
    TransportConfig {
        memory_pipe_bytes: case(value),
        ..PRODUCTION
    }
}

const fn backlog(value: u32) -> TransportConfig {
    TransportConfig {
        accept_backlog: case(value),
        ..PRODUCTION
    }
}

/// Each setting is tried at zero, at its floor, at its production value and one step above it. Zero
/// and the step above are refused naming the setting, while the floor and the production value
/// bind. A zero window or backlog reaching tokio's channel constructor panics, a zero slice closes
/// every prefill write, a zero close timeout cuts every frame a close finds started, and a widened
/// window lets a peer hold more memory than the production window allows.
#[test]
fn config_1__a_setting_outside_its_range_is_refused_by_name_and_its_bounds_are_accepted() {
    let cases: [(&str, TransportConfig, bool); 30] = [
        ("decode_window", decode_window(0), false),
        ("decode_window", decode_window(1), true),
        ("decode_window", decode_window(16), true),
        ("decode_window", decode_window(17), false),
        ("prefill_window", prefill_window(0), false),
        ("prefill_window", prefill_window(2), true),
        ("prefill_window", prefill_window(3), false),
        ("decode_max_frame_bytes", decode_max(0), false),
        ("decode_max_frame_bytes", decode_max(13), false),
        ("decode_max_frame_bytes", decode_max(14), true),
        ("decode_max_frame_bytes", decode_max(2_097_152), true),
        ("decode_max_frame_bytes", decode_max(2_097_153), false),
        ("prefill_max_frame_bytes", prefill_max(13), false),
        ("prefill_max_frame_bytes", prefill_max(16_777_216), true),
        ("prefill_max_frame_bytes", prefill_max(16_777_217), false),
        ("prefill_queue_limit_bytes", slice(0), false),
        ("prefill_queue_limit_bytes", slice(65_536), true),
        ("prefill_queue_limit_bytes", slice(65_537), false),
        ("hello_timeout", hello(0), false),
        ("hello_timeout", hello(3_000_000_000), true),
        ("hello_timeout", hello(3_000_000_001), false),
        ("close_timeout", close(0), false),
        ("close_timeout", close(3_000_000_000), true),
        ("close_timeout", close(3_000_000_001), false),
        ("memory_pipe_bytes", pipe(0), false),
        ("memory_pipe_bytes", pipe(65_536), true),
        ("memory_pipe_bytes", pipe(65_537), false),
        ("accept_backlog", backlog(0), false),
        ("accept_backlog", backlog(64), true),
        ("accept_backlog", backlog(65), false),
    ];
    for (index, (setting, config, accepted)) in cases.into_iter().enumerate() {
        let network = MemoryNetwork::new();
        let outcome = MemoryEndpoint::bind(&network, "endpoint", config);
        match (accepted, outcome) {
            (true, Ok(_)) => {}
            (false, Err(Error::Setting { setting: named, .. })) if named == setting => {}
            (accepted, outcome) => panic!(
                "case {index}, {setting}: expected accepted={accepted}, got {:?}",
                outcome.map(|_endpoint| "a bound endpoint")
            ),
        }
    }
}
