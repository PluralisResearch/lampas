//! The credit machine as a property. Under any sequence of sends, receives and consumes, on a link
//! of any small window, the sender never starts more frames than the receiver granted, the grant
//! never moves back, the receiver never holds more than its window, and every frame arrives once,
//! in order within its priority, with its bytes.

#![expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    reason = "the suite's helpers sit outside a #[test] function, where a failed unwrap is the test's failure"
)]

use std::collections::VecDeque;
use std::time::Duration;

use pluralis_frame::{PREFIX_LEN, write_prefix};
use pluralis_transport::config::Sourced;
use pluralis_transport::memory::{MemoryEndpoint, MemoryNetwork};
use pluralis_transport::{PRODUCTION, Priority, ReceivedFrame, TransportConfig, TransportPort};
use proptest::prelude::*;

#[derive(Debug, Clone, Copy)]
enum Step {
    Send(Priority),
    Receive,
    Consume(Priority),
}

fn priority() -> impl Strategy<Value = Priority> {
    prop_oneof![Just(Priority::Decode), Just(Priority::Prefill)]
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        priority().prop_map(Step::Send),
        Just(Step::Receive),
        priority().prop_map(Step::Consume),
    ]
}

/// The frame numbered `serial` has a fill byte that names it, so a lost, repeated or reordered
/// frame shows.
fn frame(serial: u8) -> Vec<u8> {
    let mut bytes = write_prefix(8, 56).to_vec();
    bytes.resize(PREFIX_LEN + 64, serial);
    bytes
}

const fn index(priority: Priority) -> usize {
    match priority {
        Priority::Decode => 0,
        Priority::Prefill => 1,
    }
}

async fn run(windows: [u32; 2], steps: Vec<Step>) {
    let config = TransportConfig {
        decode_window: Sourced {
            value: windows[0],
            source: "the property",
        },
        prefill_window: Sourced {
            value: windows[1],
            source: "the property",
        },
        ..PRODUCTION
    };
    let network = MemoryNetwork::new();
    let sender = MemoryEndpoint::bind(&network, "sender", config).unwrap();
    let receiver = MemoryEndpoint::bind(&network, "receiver", config).unwrap();
    let address = receiver.local_address();
    let (outbound, inbound) = tokio::join!(sender.open(&address), receiver.accept());
    let (outbound, inbound) = (outbound.unwrap(), inbound.unwrap());
    let mut sent: [VecDeque<u8>; 2] = [VecDeque::new(), VecDeque::new()];
    let mut held: [VecDeque<ReceivedFrame>; 2] = [VecDeque::new(), VecDeque::new()];
    let mut limits = [0_u64; 2];
    let mut next: u8 = 0;
    for step in steps {
        match step {
            Step::Send(priority) => {
                let window = usize::try_from(windows[index(priority)]).unwrap();
                if outbound.credit(priority).buffers_out < window {
                    let mut buffer = outbound
                        .acquire_buffer(priority, PREFIX_LEN + 64)
                        .await
                        .unwrap();
                    buffer.bytes_mut().copy_from_slice(&frame(next));
                    outbound.send(buffer).unwrap();
                    sent[index(priority)].push_back(next);
                    next = next.wrapping_add(1);
                }
            }
            Step::Receive => {
                if let Ok(arrived) =
                    tokio::time::timeout(Duration::from_millis(5), inbound.receive()).await
                {
                    let arrived = arrived.unwrap();
                    let lane = index(arrived.priority());
                    let expected = sent[lane]
                        .pop_front()
                        .expect("a frame that was never sent arrived");
                    assert_eq!(arrived.bytes(), frame(expected).as_slice());
                    held[lane].push_back(arrived);
                }
            }
            Step::Consume(priority) => {
                held[index(priority)].pop_front();
            }
        }
        for priority in Priority::ALL {
            let lane = index(priority);
            let credit = outbound.credit(priority);
            assert!(credit.sent <= credit.limit, "{priority:?}: {credit:?}");
            assert!(
                credit.limit >= limits[lane],
                "{priority:?}: the limit moved back"
            );
            limits[lane] = credit.limit;
            assert!(held[lane].len() <= usize::try_from(windows[lane]).unwrap());
        }
    }
    held = [VecDeque::new(), VecDeque::new()];
    while !sent.iter().all(VecDeque::is_empty) {
        let arrived = tokio::time::timeout(Duration::from_secs(5), inbound.receive())
            .await
            .expect("a sent frame never arrived")
            .unwrap();
        let expected = sent[index(arrived.priority())]
            .pop_front()
            .expect("an extra frame arrived");
        assert_eq!(arrived.bytes(), frame(expected).as_slice());
    }
    drop(held);
}

proptest! {
    #[test]
    fn credit_1__the_credit_machine_keeps_its_invariants_under_any_steps(
        decode_window in 1_u32..=3,
        // why: a prefill window may narrow its production value of 2, never widen it; decode covers a window of 3
        prefill_window in 1_u32..=2,
        steps in proptest::collection::vec(step(), 0..32),
    ) {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(run([decode_window, prefill_window], steps));
    }
}
