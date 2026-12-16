//! The frame path's cost per frame, against the round budget. Run it from the repository's root
//! with `cargo bench --manifest-path node/transport/Cargo.toml -p pluralis-transport --bench
//! frame_overhead`.
//!
//! For the memory, TCP and TLS adapters and four frame sizes (a 64-byte frame for the fixed cost,
//! the decode frames of the V4 Flash and V4 Pro rings, 197,225 and 345,289 B, and a prefill chunk of
//! 128 positions, 7,340,032 B of payload), it times frames one at a time through a link at the
//! production settings; TLS's rows less TCP's are the cipher passes and copies TLS adds a hop. The loop
//! acquires a send buffer, fills it, sends it, receives the frame, waits for the ticket and drops
//! the frame, which returns both buffers and the credit. It also times `acquire_buffer` alone at
//! each size, whose part above the 64-byte figure is the zero-fill of the reused buffer, and the
//! same zero-fill done directly on a reused `Vec`. Each figure is set against the V4 Pro reference
//! round of 538 ms, 11 hops, and its 1% copy budget of 5.38 ms. A decode frame crosses each hop
//! once per round and pays a zero-fill on its sending side only, since the receiver reads into a
//! buffer it doesn't zero. A prefill chunk is not part of a decode round, so its row reads against
//! the time its bytes take to serialise at the 300 Mbit/s uplink of a stage, which the bench prints
//! beside it.
//!
//! It is a plain timing loop with no harness, since the repository's Rust toolchain names no
//! benchmark crate. Medians and 99th percentiles over a few hundred frames, far from the budget in
//! either direction, decide this question without a statistics library.

#![expect(
    clippy::print_stdout,
    reason = "a benchmark reports its table on standard output"
)]
#![expect(
    clippy::unwrap_used,
    reason = "a benchmark that cannot open its link has nothing to report; failing at once is the report"
)]

use std::time::Duration;

use pluralis_frame::{PREFIX_LEN, write_prefix};
use pluralis_transport::memory::{MemoryEndpoint, MemoryNetwork};
use pluralis_transport::tcp::TcpEndpoint;
use pluralis_transport::tls::TlsEndpoint;
use pluralis_transport::{Inbound, Outbound, PRODUCTION, Priority, TLS_PRODUCTION, TransportPort};
use tokio::time::Instant;

/// The V4 Pro reference round, in milliseconds.
const ROUND_MS: f64 = 538.0;
/// The hops a decode frame crosses in one round of the 11-stage V4 Pro ring.
const HOPS: f64 = 11.0;
/// The copy budget, 1% of the round, in milliseconds.
const BUDGET_MS: f64 = ROUND_MS / 100.0;
/// The header bytes of every frame here; the transport reads only the prefix.
const HEADER: u32 = 32;

/// One frame size the bench times.
struct Size {
    name: &'static str,
    priority: Priority,
    payload: u32,
    frames: usize,
}

const SIZES: [Size; 4] = [
    Size {
        name: "fixed, 64 B",
        priority: Priority::Decode,
        payload: 64,
        frames: 2_000,
    },
    Size {
        name: "decode, V4 Flash",
        priority: Priority::Decode,
        // units: 197,225 B of frame less the 14-byte prefix and the 32-byte header
        payload: 197_179,
        frames: 500,
    },
    Size {
        name: "decode, V4 Pro",
        priority: Priority::Decode,
        // units: 345,289 B of frame less the 14-byte prefix and the 32-byte header
        payload: 345_243,
        frames: 500,
    },
    Size {
        name: "prefill, 128 positions",
        priority: Priority::Prefill,
        payload: 7_340_032,
        frames: 60,
    },
];

/// A whole frame v1 message by its prefix, with `payload` bytes of `fill`.
fn frame(payload: u32, fill: u8) -> Vec<u8> {
    let length = PREFIX_LEN
        .saturating_add(usize::try_from(HEADER).unwrap())
        .saturating_add(usize::try_from(payload).unwrap());
    let mut bytes = write_prefix(HEADER, payload).to_vec();
    bytes.resize(length, fill);
    bytes
}

/// The median and the 99th percentile of `samples`, in microseconds.
fn percentiles(mut samples: Vec<Duration>) -> (f64, f64) {
    samples.sort_unstable();
    let at = |share: usize| {
        let index = samples
            .len()
            .saturating_mul(share)
            .saturating_div(100)
            .min(samples.len().saturating_sub(1));
        samples
            .get(index)
            .map_or(0.0, |sample| sample.as_secs_f64() * 1e6)
    };
    (at(50), at(99))
}

/// Time the frames of `size`, one at a time, from acquire to the dropped frame, after a tenth as many to warm up.
async fn through_the_link(outbound: &Outbound, inbound: &Inbound, size: &Size) -> Vec<Duration> {
    let bytes = frame(size.payload, 0x5A);
    let warm = size.frames.saturating_div(10);
    let mut samples = Vec::with_capacity(size.frames);
    for serial in 0..warm.saturating_add(size.frames) {
        let started = Instant::now();
        let mut buffer = outbound
            .acquire_buffer(size.priority, bytes.len())
            .await
            .unwrap();
        buffer.bytes_mut().copy_from_slice(&bytes);
        let mut ticket = outbound.send(buffer).unwrap();
        let received = inbound.receive().await.unwrap();
        ticket.written().await.unwrap();
        drop(received);
        if serial >= warm {
            samples.push(started.elapsed());
        }
    }
    samples
}

/// Time `acquire_buffer` alone for buffers of `size` from a warm pool, each dropped at once, after as many to warm up.
async fn acquire_alone(outbound: &Outbound, size: &Size) -> Vec<Duration> {
    let length = frame(size.payload, 0).len();
    let mut samples = Vec::with_capacity(size.frames);
    for serial in 0..size.frames.saturating_mul(2) {
        let started = Instant::now();
        let buffer = outbound
            .acquire_buffer(size.priority, length)
            .await
            .unwrap();
        let elapsed = started.elapsed();
        drop(buffer);
        if serial >= size.frames {
            samples.push(elapsed);
        }
    }
    samples
}

/// Time the zero-fill itself, `clear` then `resize`, on one reused `Vec` of the frame's length.
fn zero_fill_alone(size: &Size) -> Vec<Duration> {
    let length = frame(size.payload, 0).len();
    let mut reused = vec![0x5A_u8; length];
    let mut samples = Vec::with_capacity(size.frames);
    for _ in 0..size.frames {
        reused.fill(0x5A);
        let started = Instant::now();
        reused.clear();
        reused.resize(length, 0);
        samples.push(started.elapsed());
    }
    std::hint::black_box(&reused);
    samples
}

/// The adapter a link runs on.
#[derive(Debug, Clone, Copy)]
enum Adapter {
    Memory,
    Tcp,
    Tls,
}

/// One adapter's link at the production settings, and the endpoints that must outlive it.
async fn link(adapter: Adapter) -> (Outbound, Inbound, Box<dyn std::any::Any + Send>) {
    match adapter {
        Adapter::Memory => {
            let network = MemoryNetwork::new();
            let sender = MemoryEndpoint::bind(&network, "sender", PRODUCTION).unwrap();
            let receiver = MemoryEndpoint::bind(&network, "receiver", PRODUCTION).unwrap();
            let address = receiver.local_address();
            let (outbound, inbound) = tokio::join!(sender.open(&address), receiver.accept());
            (
                outbound.unwrap(),
                inbound.unwrap(),
                Box::new((sender, receiver)),
            )
        }
        Adapter::Tcp => {
            let localhost = "127.0.0.1:0".parse().unwrap();
            let sender = TcpEndpoint::bind(localhost, PRODUCTION).await.unwrap();
            let receiver = TcpEndpoint::bind(localhost, PRODUCTION).await.unwrap();
            let address = receiver.local_address();
            let (outbound, inbound) = tokio::join!(sender.open(&address), receiver.accept());
            (
                outbound.unwrap(),
                inbound.unwrap(),
                Box::new((sender, receiver)),
            )
        }
        Adapter::Tls => {
            let localhost = "127.0.0.1:0".parse().unwrap();
            let bind = || TlsEndpoint::bind(localhost, PRODUCTION, TLS_PRODUCTION);
            let (sender, receiver) = (bind().await.unwrap(), bind().await.unwrap());
            receiver.expect(&sender.local_address()).unwrap();
            let address = receiver.local_address();
            let (outbound, inbound) = tokio::join!(sender.open(&address), receiver.accept());
            (
                outbound.unwrap(),
                inbound.unwrap(),
                Box::new((sender, receiver)),
            )
        }
    }
}

async fn report() {
    println!(
        "{:<8} {:<24} {:>10} {:>9} {:>9} {:>14} {:>9}",
        "adapter", "frame", "bytes", "p50 us", "p99 us", "11 hops, ms", "budget"
    );
    for adapter in [Adapter::Memory, Adapter::Tcp, Adapter::Tls] {
        let (outbound, inbound, endpoints) = link(adapter).await;
        for size in &SIZES {
            let bytes = frame(size.payload, 0).len();
            let (median, high) = percentiles(through_the_link(&outbound, &inbound, size).await);
            let round_ms = median * HOPS / 1e3;
            println!(
                "{:<8} {:<24} {bytes:>10} {median:>9.1} {high:>9.1} {round_ms:>14.3} {:>8.2}%",
                format!("{adapter:?}"),
                size.name,
                round_ms / BUDGET_MS * 100.0
            );
        }
        outbound.close().await;
        inbound.close().await;
        drop(endpoints);
    }
    let chunk_bits = f64::from(u32::try_from(frame(7_340_032, 0).len()).unwrap()) * 8.0;
    println!(
        "a prefill chunk is not part of a decode round: at 300 Mbit/s one takes {:.1} ms to serialise per hop",
        chunk_bits / 300e6 * 1e3
    );
    println!();
    println!(
        "{:<24} {:>12} {:>12} {:>12} {:>22} {:>9}",
        "zero-fill", "acquire p50", "vs 64 B", "direct p50", "11 per round, ms", "budget"
    );
    let (outbound, inbound, endpoints) = link(Adapter::Memory).await;
    let mut fixed = 0.0;
    for size in &SIZES {
        let (acquire, _) = percentiles(acquire_alone(&outbound, size).await);
        if size.payload == 64 {
            fixed = acquire;
        }
        let (direct, _) = percentiles(zero_fill_alone(size));
        let per_round_ms = direct * HOPS / 1e3;
        println!(
            "{:<24} {acquire:>12.2} {:>12.2} {direct:>12.2} {per_round_ms:>22.3} {:>8.2}%",
            size.name,
            acquire - fixed,
            per_round_ms / BUDGET_MS * 100.0
        );
    }
    outbound.close().await;
    inbound.close().await;
    drop(endpoints);
}

fn main() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(report());
}
