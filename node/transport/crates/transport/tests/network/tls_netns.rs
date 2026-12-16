//! The TLS cases that need a path the loopback alone doesn't give: 10 ms of round trip with 0.1% loss, a path that
//! goes silent both ways, and 10 ms of round trip with no loss over 1,500 B packets, where TCP's window after an idle
//! shows. Each is ignored in the network lane and run by the netns lane, which starts this binary with `--ignored` in
//! a fresh network namespace whose loopback netem shapes (`tools/testing/tests/netns/test_tls.py`), as the runner's
//! user. The namespace's loopback carries both ends, so its shaping is the path's.

use std::path::{Path, PathBuf};
use std::time::Duration;

use pluralis_transport::tls::TlsEndpoint;
use pluralis_transport::{
    CloseReason, IoCause, KEEP_WARM_PRODUCTION, KeepWarm, LinkState, PRODUCTION, Priority,
    TLS_PRODUCTION, TlsSettings, TransportPort,
};
use tokio::sync::watch;
use tokio::time::Instant;

use crate::support::{LOCALHOST, case, frame, send, within};
use crate::tls_frames::{
    closing_inside_a_frame_delivers_no_part_of_it, every_frame_crosses_byte_for_byte, sequenced,
};

/// The folder the netns lane names: the silent path's case writes `ready` there once its links are open and waits for
/// the lane to write `silent` once it has dropped the path, and the keep-warm case keeps its runs there.
const HANDSHAKE_ENV: &str = "TLS_NETNS_DIR";
/// How long the lane may take to drop the path once the links are open.
const DROP_WAIT: Duration = Duration::from_secs(30);

/// The models' frames and both bounds cross byte for byte and in order over a path of 10 ms round trip and 0.1%
/// loss, where TCP retransmits inside TLS records. A record layer that lost or reordered bytes under loss would show
/// here and not on a clean loopback.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the netns lane runs it on a loopback netem shapes"]
async fn tls_10__every_frame_crosses_byte_for_byte_over_a_lossy_path() {
    every_frame_crosses_byte_for_byte(PRODUCTION).await;
}

/// A sender's prefill connection closed inside a 1,836,419 B chunk over the lossy path delivers no part of it, with
/// and without `close_notify`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the netns lane runs it on a loopback netem shapes"]
async fn tls_12__a_link_closed_inside_a_frame_over_a_lossy_path_delivers_no_part_of_it() {
    closing_inside_a_frame_delivers_no_part_of_it().await;
}

/// Two links, one idle and one with a 1,836,419 B prompt chunk in flight, lose their path both ways, and each side
/// of each closes as `timed_out` at the user timeout TLS sets, here 8 s, counted from the drop: an idle connection's
/// keep-alive counts it from the last byte it received, its last probe's answer before the drop, and the busy one's
/// retransmission from its first unacknowledged byte, after it. A connection that kept the TCP adapter's 3 s closed
/// about 5 s early, ending a ring on an outage the TLS settings ride through; one without the user timeout held a dead
/// hop for about 15 minutes with data in flight, and one without keep-alive held an idle one forever.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the netns lane runs it on a loopback whose path it drops"]
async fn tls_15__each_side_of_a_link_on_a_silent_path_closes_as_timed_out() {
    let folder = PathBuf::from(std::env::var_os(HANDSHAKE_ENV).expect("the lane names a folder"));
    let user_timeout = Duration::from_secs(8);
    // why: 8 s less 2.5 s and plus 1.5 s. An idle connection's count starts at its last probe's answer, which the 1 s
    // probe interval puts up to 1 s before the drop and a probe lost to the path's 0.1% up to 2 s; the busy one's
    // starts just after the drop; 0.5 s more either way is a busy runner's slack. The TCP adapter's 3 s would close
    // every side by 3 s
    let (earliest, latest) = (Duration::from_millis(5_500), Duration::from_millis(9_500));
    let settings = TlsSettings {
        user_timeout: case(user_timeout),
        ..TLS_PRODUCTION
    };
    let bind = || TlsEndpoint::bind(LOCALHOST, PRODUCTION, settings);
    // why: a receiver takes one link from each expected key, so each link has its own sender
    let (idle_sender, busy_sender) = (bind().await.unwrap(), bind().await.unwrap());
    let receiver = bind().await.unwrap();
    receiver.expect(&idle_sender.local_address()).unwrap();
    receiver.expect(&busy_sender.local_address()).unwrap();
    let to = receiver.local_address();
    let (idle, idle_in) =
        within(async { tokio::join!(idle_sender.open(&to), receiver.accept()) }).await;
    let (busy, busy_in) =
        within(async { tokio::join!(busy_sender.open(&to), receiver.accept()) }).await;
    let (idle, idle_in, busy, busy_in) = (
        idle.unwrap(),
        idle_in.unwrap(),
        busy.unwrap(),
        busy_in.unwrap(),
    );

    std::fs::write(folder.join("ready"), b"").unwrap();
    tokio::time::timeout(DROP_WAIT, async {
        while !folder.join("silent").exists() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the lane didn't drop the path");
    let dropped = tokio::time::Instant::now();
    let _in_flight = send(
        &busy,
        Priority::Prefill,
        &sequenced(Priority::Prefill, 0, 1_836_419),
    )
    .await;
    let closes = move |side: &'static str, mut events: watch::Receiver<LinkState>| async move {
        let closed = tokio::time::timeout(
            latest,
            events.wait_for(|state| matches!(state, LinkState::Closed(_))),
        )
        .await
        .map(|state| state.unwrap().clone());
        (side, closed, dropped.elapsed())
    };
    let sides = tokio::join!(
        closes("idle, sending", idle.events()),
        closes("idle, receiving", idle_in.events()),
        closes("busy, sending", busy.events()),
        closes("busy, receiving", busy_in.events()),
    );

    let sides = [sides.0, sides.1, sides.2, sides.3];
    let at_the_user_timeout = sides.iter().all(|(_side, closed, after)| {
        matches!(
            closed,
            Ok(LinkState::Closed(CloseReason::Io {
                cause: IoCause::TimedOut,
                ..
            }))
        ) && (earliest..latest).contains(after)
    });
    assert!(
        at_the_user_timeout,
        "each side must close as timed_out {earliest:?} to {latest:?} after the drop; it closed as {sides:?}"
    );
}

/// V4 Pro's decode frame, the ring's largest verify frame, in bytes.
const PRO_DECODE: usize = 345_289;
/// V4 Pro's 32-position prompt chunk, in bytes.
const PRO_CHUNK: usize = 1_836_419;
/// Decode frames sent one at a time before the prefill, so the decode connection's slow start has opened its window
/// past a frame.
const WARM_FRAMES: usize = 8;
/// One chunk offered each 15 ms is 979 Mbit/s, the cost page's 1 Gbit/s line, and 100 of them are 1.5 s of prefill.
const PREFILL_CHUNKS: u32 = 100;
const PACE: Duration = Duration::from_millis(15);
/// The path's round trip, the lane's 5 ms each way: no acknowledgement of a frame's first segment comes back sooner.
const ROUND_TRIP: Duration = Duration::from_millis(10);
/// The window Linux restarts an idle connection's to, its initial window of 10 segments (`tcp_cwnd_restart`,
/// `net/ipv4/tcp_output.c`).
const RESTART_WINDOW: usize = 10;
/// Pairs of runs, keep-warm on then off, each on links of its own, and how many valid runs each arm needs.
const PAIRS: usize = 3;
const VALID_PER_ARM: usize = 2;
/// The kernel's table of the namespace's IPv4 TCP sockets, a header and then one line a socket (`get_tcp4_sock`,
/// `net/ipv4/tcp_ipv4.c`). Its fields, counted from 0: the local and remote addresses as hex `address:port`, the state,
/// and the window in segments, the `tcp_snd_cwnd` that `ss` reads as `cwnd`.
const SOCKET_TABLE: &str = "/proc/net/tcp";
const LOCAL_FIELD: usize = 1;
const REMOTE_FIELD: usize = 2;
const STATE_FIELD: usize = 3;
const WINDOW_FIELD: usize = 15;
/// The table's state of an established connection.
const ESTABLISHED: &str = "01";

/// One run's reading: the sender's decode connection as the first decode frame after the prefill left, how long that
/// frame took from its send to its last byte's arrival, and how long the prefill before it lasted.
#[derive(Debug)]
struct Run {
    keep_warm: bool,
    /// The window in segments, read as the frame left, and the segment's size in bytes.
    cwnd: usize,
    mss: usize,
    /// How long after the frame's send the window was read; a reading a round trip or more after it may show a window
    /// an acknowledgement of the frame already grew.
    sampled: Duration,
    /// The connection's retransmissions since it opened, read once the frame had arrived.
    retransmitted: u64,
    crossing: Duration,
    prefill: Duration,
}

impl Run {
    /// The segments V4 Pro's decode frame fills, whose window sends it in one flight.
    const fn frame_segments(&self) -> usize {
        PRO_DECODE.div_ceil(self.mss)
    }

    /// Why the run can't count, if it can't: a window read too late to be the one the frame left with, or a
    /// retransmission, after which CUBIC's cut sets the window.
    fn void(&self) -> Option<&'static str> {
        if self.sampled >= ROUND_TRIP {
            Some("the window was read a round trip or more after the frame left")
        } else if self.retransmitted > 0 {
            Some("the decode connection retransmitted")
        } else {
            None
        }
    }
}

/// A field of one `ss -ti` socket line, `name:value`, read as a number; for `retrans`, the total after its `/`. None
/// when the line has no such field; a field that is there but isn't a number fails the case, since a guess would
/// stand in for a reading.
fn ss_field(line: &str, name: &str) -> Option<u64> {
    let value = line
        .split_whitespace()
        .find_map(|token| token.strip_prefix(name)?.strip_prefix(':'))?;
    let total = value.rsplit('/').next().unwrap_or(value);
    let count = total
        .parse()
        .map_err(|error| format!("ss gave {name}:{value}, which isn't a count ({error}): {line}"));
    Some(count.unwrap())
}

/// The window of each of the link's two connections to the receiver's `port`, by the connection's local port, from the
/// kernel's socket table. The read takes well under a millisecond in this process, so it lands inside the round trip
/// after the frame's send, where a run of `ss` would land 4 to 6 ms after it, and 11 to 454 ms after it on a machine's
/// first run of `ss`. A line out of the table's layout fails the case, since a guess would stand in for a reading.
fn windows_to(port: u16) -> Vec<(u16, usize)> {
    let table = std::fs::read_to_string(SOCKET_TABLE).expect("the netns lane runs on Linux");
    let mut windows = Vec::new();
    for line in table.lines().skip(1) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let field = |index: usize| {
            *fields
                .get(index)
                .ok_or_else(|| format!("{SOCKET_TABLE} has no field {index}: {line}"))
                .unwrap()
        };
        let port_of = |address: &str| {
            let hex = address.rsplit(':').next().unwrap_or(address);
            u16::from_str_radix(hex, 16)
                .map_err(|error| {
                    format!("{SOCKET_TABLE} gave the address {address} ({error}): {line}")
                })
                .unwrap()
        };
        if field(STATE_FIELD) == ESTABLISHED && port_of(field(REMOTE_FIELD)) == port {
            let window = field(WINDOW_FIELD)
                .parse::<usize>()
                .map_err(|error| {
                    format!("{SOCKET_TABLE} gave a window that isn't a count ({error}): {line}")
                })
                .unwrap();
            windows.push((port_of(field(LOCAL_FIELD)), window));
        }
    }
    assert_eq!(windows.len(), 2, "the link's two connections: {table}");
    windows
}

/// The sender's decode connection as `ss` reads it among the link's two connections to the receiver's `port`, the one
/// that has sent fewer bytes, since prefill sent 184 MB to its 3 to 6 MB: its local port, segment size and
/// retransmissions. A line starts with the two queues' lengths and then the local address, since a single state leaves
/// out the state's column. `ss` leaves `retrans` out of a connection that has none.
fn decode_connection(port: u16) -> (u16, usize, u64) {
    let output = std::process::Command::new("ss")
        .args([
            "-tinH",
            "state",
            "established",
            "dport",
            "=",
            &format!(":{port}"),
        ])
        .output()
        .expect("ss runs; the netns lane installs iproute2");
    assert!(output.status.success(), "ss failed: {output:?}");
    let text = String::from_utf8(output.stdout).unwrap();
    let mut sockets: Vec<String> = Vec::new();
    for line in text.lines() {
        match sockets.last_mut() {
            Some(socket) if line.starts_with(char::is_whitespace) => socket.push_str(line),
            _ => sockets.push(line.to_owned()),
        }
    }
    assert_eq!(sockets.len(), 2, "the link's two connections: {text}");
    let decode = sockets
        .iter()
        .min_by_key(|socket| ss_field(socket, "bytes_sent").unwrap())
        .unwrap();
    let local = decode
        .split_whitespace()
        .nth(2)
        .and_then(|address| address.rsplit(':').next())
        .ok_or_else(|| format!("ss gave no local address: {decode}"))
        .unwrap();
    let local_port = local
        .parse::<u16>()
        .map_err(|error| format!("ss gave the local port {local} ({error}): {decode}"))
        .unwrap();
    let mss = usize::try_from(ss_field(decode, "mss").unwrap()).unwrap();
    (local_port, mss, ss_field(decode, "retrans").unwrap_or(0))
}

/// Open a link whose sender has the production keep-warm with its switch set to `keep_warm`, so each arm holds its
/// switch whatever production sets, open its decode window with eight V4 Pro decode frames, offer 1.5 s of V4 Pro
/// prompt chunks at 1 Gbit/s, each on its own deadline so a slow step can't shorten the prefill, then send one decode
/// frame. The window is read from the kernel's socket table right after the frame is in the socket, before an
/// acknowledgement could grow it, and the retransmissions once it has arrived.
async fn after_prefill(keep_warm: bool) -> Run {
    let settings = TlsSettings {
        keep_warm: KeepWarm {
            decode_keep_warm: case(keep_warm),
            ..KEEP_WARM_PRODUCTION
        },
        ..TLS_PRODUCTION
    };
    let sender = TlsEndpoint::bind(LOCALHOST, PRODUCTION, settings)
        .await
        .unwrap();
    let receiver = TlsEndpoint::bind(LOCALHOST, PRODUCTION, TLS_PRODUCTION)
        .await
        .unwrap();
    receiver.expect(&sender.local_address()).unwrap();
    let to = receiver.local_address();
    let (outbound, inbound) =
        within(async { tokio::join!(sender.open(&to), receiver.accept()) }).await;
    let (outbound, inbound) = (outbound.unwrap(), inbound.unwrap());
    let (decode, chunk) = (
        frame(u32::try_from(PRO_DECODE - 46).unwrap(), 0x5D),
        frame(u32::try_from(PRO_CHUNK - 46).unwrap(), 0x5E),
    );
    for _ in 0..WARM_FRAMES {
        drop(send(&outbound, Priority::Decode, &decode).await);
        drop(within(inbound.receive()).await.unwrap());
    }
    let begun = Instant::now();
    tokio::join!(
        async {
            for chunk_index in 1..=PREFILL_CHUNKS {
                drop(send(&outbound, Priority::Prefill, &chunk).await);
                tokio::time::sleep_until(begun + PACE * chunk_index).await;
            }
        },
        async {
            for _ in 0..PREFILL_CHUNKS {
                drop(within(inbound.receive()).await.unwrap());
            }
        }
    );
    let prefill = begun.elapsed();

    let start = Instant::now();
    // why: the kernel restarts an idle window when new data reaches the socket, so the window the frame left with is
    // read only once the frame is in the socket, which takes it whole well inside the round trip. It's read on this
    // task, not the blocking pool, so no thread hop sits between the frame's send and the reading
    within(send(&outbound, Priority::Decode, &decode).await.written())
        .await
        .unwrap();
    let port = to.address.port();
    let windows = windows_to(port);
    let sampled = start.elapsed();
    let arrived = within(inbound.receive()).await.unwrap();
    assert_eq!(arrived.priority(), Priority::Decode);
    let (decode_port, mss, retransmitted) =
        tokio::task::spawn_blocking(move || decode_connection(port))
            .await
            .unwrap();
    let cwnd = windows
        .iter()
        .find_map(|&(local, window)| (local == decode_port).then_some(window))
        .ok_or_else(|| format!("ss's decode connection, port {decode_port}, isn't in {windows:?}"))
        .unwrap();
    Run {
        keep_warm,
        cwnd,
        mss,
        sampled,
        retransmitted,
        crossing: arrived.last_byte_at().duration_since(start),
        prefill,
    }
}

/// The median crossing of the valid runs of one arm.
fn median(runs: &[&Run], keep_warm: bool) -> Duration {
    let mut crossings: Vec<Duration> = runs
        .iter()
        .filter(|run| run.keep_warm == keep_warm)
        .map(|run| run.crossing)
        .collect();
    crossings.sort_unstable();
    crossings.get(crossings.len() / 2).copied().unwrap()
}

/// Keep the runs so far as `keep_warm.json` in `folder`, for the lane's records, each with the achieved prefill rate
/// and, for a run that can't count, why.
fn keep(folder: &Path, runs: &[Run]) {
    let rows: Vec<serde_json::Value> = runs
        .iter()
        .map(|run| {
            let prefill_bits =
                f64::from(u32::try_from(PRO_CHUNK).unwrap()) * f64::from(PREFILL_CHUNKS) * 8.0;
            serde_json::json!({
                "keep_warm": run.keep_warm,
                "cwnd": run.cwnd,
                "mss": run.mss,
                "frame_segments": run.frame_segments(),
                "sampled_us": run.sampled.as_micros(),
                "retransmitted": run.retransmitted,
                "crossing_us": run.crossing.as_micros(),
                "prefill_ms": run.prefill.as_millis(),
                "prefill_mbit_s": prefill_bits / run.prefill.as_secs_f64() / 1e6,
                "void": run.void(),
            })
        })
        .collect();
    std::fs::write(
        folder.join("keep_warm.json"),
        serde_json::to_vec_pretty(&rows).unwrap(),
    )
    .unwrap();
}

/// A link's decode connection after at least 1.5 s of V4 Pro's prompt chunks offered at 1 Gbit/s over 10 ms of round
/// trip and no loss, on 1,500 B packets: with the keep-warm on, its window still holds V4 Pro's 345,289 B
/// decode frame, 239 segments, so the frame leaves in one flight; with the switch off, Linux has restarted the window to
/// its 10 segments and the frame pays slow start again. Three pairs of runs, each kept in the records as it ends with
/// its achieved prefill rate; a run whose window was read a round trip after its frame left, or whose decode
/// connection retransmitted, is void, and each arm needs two valid runs. The median crossing with the keep-warm on is
/// at least two round trips shorter. A keep-warm whose pads came too late or too short would leave the window
/// restarted or halved toward 10 segments, and a link that ignored the switch would leave both arms restarted.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the netns lane runs it on a loopback netem shapes"]
async fn tls_23__a_decode_window_holds_through_prefill_with_the_keep_warm_on() {
    let folder = PathBuf::from(std::env::var_os(HANDSHAKE_ENV).expect("the lane names a folder"));
    let mut runs = Vec::new();
    for _ in 0..PAIRS {
        for keep_warm in [true, false] {
            runs.push(after_prefill(keep_warm).await);
            keep(&folder, &runs);
        }
    }

    let valid: Vec<&Run> = runs.iter().filter(|run| run.void().is_none()).collect();
    for keep_warm in [true, false] {
        let count = valid
            .iter()
            .filter(|run| run.keep_warm == keep_warm)
            .count();
        assert!(
            count >= VALID_PER_ARM,
            "{count} valid runs with the keep-warm {keep_warm}, under {VALID_PER_ARM}: {runs:?}"
        );
    }
    assert!(
        valid.iter().all(|run| if run.keep_warm {
            run.cwnd >= run.frame_segments()
        } else {
            run.cwnd == RESTART_WINDOW
        }),
        "each window must hold the frame with the keep-warm on and read the 10-segment restart with it off: {runs:?}"
    );
    assert!(
        runs.iter().all(|run| run.prefill >= PACE * PREFILL_CHUNKS),
        "each prefill must last its 1.5 s: {runs:?}"
    );
    let (on, off) = (median(&valid, true), median(&valid, false));
    assert!(
        off.saturating_sub(on) >= ROUND_TRIP * 2,
        "the median crossing with the keep-warm on, {on:?}, must be two round trips under off's {off:?}"
    );
}
