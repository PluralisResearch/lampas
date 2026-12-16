//! The probe ring across probe processes on the loopback interface, a head, its bodies and a tail, started as the
//! launcher starts them, over QUIC or over TCP inside TLS: each binds, prints its ready line, and waits for its go
//! file, which names its predecessor and its successor. Their records stay under the test's target folder,
//! `probe/<case>/<role>/probe.jsonl`. A three-probe QUIC case's records have the shape of the committed ones its
//! reader's tests read (`probe_records/<case>/<role>.jsonl` in `cli/tests/placement`), which are copies of
//! this suite's records, and a TLS case's hold no line kind or field the committed clean ones don't.
//!
//! The frames are V4 Flash's at K = 5 on its three-stage ring, as placement sizes them from the model's spec at the
//! largest header (`pluralis.cli.placement.frame`): a 197,225 B decode frame of six positions, a 262,776 B prefill
//! frame of eight and a 364 B plan frame; and V4 Pro's on its eleven-stage ring, as the cross-cloud ring's frame table
//! gives them: a 345,289 B decode frame of six positions and a 1,836,419 B prompt chunk of 32, and a 1,836,418 B decode
//! frame of 32 positions for bulk.

#![expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "the suite's helpers sit outside a #[test] function, where a failed unwrap is the test's failure"
)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use pluralis_transport::quic::{QuicAddress, QuicEndpoint};
use pluralis_transport::{PRODUCTION, QUIC_PRODUCTION, TransportPort};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::time::{sleep, timeout};

/// units: bytes; V4 Flash's frames at K = 5 on three stages, from placement's derivation, whole.
const DECODE_BYTES: u64 = 197_225;
const PREFILL_BYTES: u64 = 262_776;
const PLAN_BYTES: u64 = 364;
/// V4 Flash's load: its round time on its three-box ring and its frames as header and payload bytes.
const FLASH: &[&str] = &[
    "--round-ms",
    "53",
    "--decode",
    "603+196608",
    "--prefill",
    "618+262144",
    "--plan",
    "350+0",
];
/// units: bytes; V4 Pro's served decode frame and prompt chunk on its eleven-stage ring, whole.
const PRO_DECODE_BYTES: u64 = 345_289;
const PRO_CHUNK_BYTES: u64 = 1_836_419;
/// V4 Pro's served decode frame beside a prompt chunk each round, the closing hop carrying both, at rounds of 1 ms, so
/// each round waits on its chunk's return.
const PRO_MIX: &[&str] = &[
    "--round-ms",
    "1",
    "--decode",
    "1211+344064",
    "--prefill",
    "1397+1835008",
    "--plan",
    "none",
];
/// V4 Pro's prompt chunk alone each round, the closing hop carrying it, at rounds of 1 ms.
const PRO_W32: &[&str] = &[
    "--round-ms",
    "1",
    "--decode",
    "none",
    "--prefill",
    "1397+1835008",
    "--plan",
    "none",
];
/// units: bytes; a decode frame of 32 of V4 Pro's positions, whole.
const BULK_BYTES: u64 = 1_836_418;
/// Bulk: 32-position decode frames of V4 Pro back to back, the closing hop carrying them.
const BULK: &[&str] = &[
    "--round-ms",
    "bulk",
    "--decode",
    "1396+1835008",
    "--prefill",
    "none",
    "--plan",
    "none",
];
/// The bound on any one wait for a probe, far above a loopback run's and below the 60 s at which nextest ends a test.
const PATIENCE: Duration = Duration::from_secs(40);
/// units: seconds of rounds in each case.
const SECONDS: u64 = 10;
/// How long into its rounds the middle body is killed, in the case that kills it.
const KILL_AFTER: Duration = Duration::from_secs(5);

/// A started probe, its ready address and its records folder.
struct Probe {
    child: Child,
    address: String,
    records: PathBuf,
}

/// Start a probe of `role` over `adapter` on the loopback interface with `load`'s options for `seconds`, with its
/// records under `folder`'s `name`, and read its ready line.
async fn start(
    adapter: &str,
    role: &str,
    name: &str,
    folder: &Path,
    load: &[&str],
    seconds: u64,
) -> Probe {
    let records = folder.join(name);
    let mut child = Command::new(env!("CARGO_BIN_EXE_ring-probe"))
        .args([
            "--adapter",
            adapter,
            "--role",
            role,
            "--bind",
            "127.0.0.1:0",
            "--seconds",
            &seconds.to_string(),
        ])
        .args(load)
        .arg("--records")
        .arg(&records)
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut line = String::new();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    timeout(PATIENCE, stdout.read_line(&mut line))
        .await
        .expect("no ready line")
        .unwrap();
    let address = line.trim().strip_prefix("ready ").expect(&line).to_owned();
    Probe {
        child,
        address,
        records,
    }
}

/// Write `probe`'s go file whole, by one rename, as the launcher does.
fn go(probe: &Probe, predecessor: &str, successor: &str) {
    let staged = probe.records.join("go.part");
    std::fs::write(&staged, format!("{predecessor}\n{successor}\n")).unwrap();
    std::fs::rename(staged, probe.records.join("go")).unwrap();
}

/// A fresh folder for one case's records under the test's target folder.
fn folder(case: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("probe")
        .join(case);
    if folder.exists() {
        std::fs::remove_dir_all(&folder).unwrap();
    }
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

/// The exit code of each of `probes`, in order, None for one a signal ended.
async fn exits(probes: &mut [Probe]) -> Vec<Option<i32>> {
    let mut codes = Vec::new();
    for probe in probes {
        let status = timeout(PATIENCE, probe.child.wait())
            .await
            .expect("a probe never exited")
            .unwrap();
        codes.push(status.code());
    }
    codes
}

/// Start the head, `bodies` bodies and the tail over `adapter`, each with `load`'s options for `seconds`.
async fn ring(
    folder: &Path,
    adapter: &str,
    bodies: usize,
    load: &[&str],
    seconds: u64,
) -> Vec<Probe> {
    let mut probes = vec![start(adapter, "head", "head", folder, load, seconds).await];
    for at in 1..=bodies {
        let name = if bodies == 1 {
            "body".to_owned()
        } else {
            format!("body-{at}")
        };
        probes.push(start(adapter, "body", &name, folder, load, seconds).await);
    }
    probes.push(start(adapter, "tail", "tail", folder, load, seconds).await);
    probes
}

/// Write each probe's go file with its neighbours in ring order.
fn go_round(probes: &[Probe]) {
    for at in 0..probes.len() {
        let predecessor = &probes[(at + probes.len() - 1) % probes.len()].address;
        let successor = &probes[(at + 1) % probes.len()].address;
        go(&probes[at], predecessor, successor);
    }
}

/// Every line of `probe`'s record.
fn record(probe: &Probe) -> Vec<Value> {
    std::fs::read_to_string(probe.records.join("probe.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// The lines of `kind` in `lines`.
fn lines<'a>(lines: &'a [Value], kind: &str) -> Vec<&'a Value> {
    lines.iter().filter(|line| line["line"] == kind).collect()
}

/// The rounds and bytes of the span lines of `priority` in `record`, in the order written.
fn spans(record: &[Value], priority: &str) -> Vec<(u64, u64)> {
    lines(record, "span")
        .iter()
        .filter(|line| line["priority"] == priority)
        .map(|line| {
            (
                line["round"].as_u64().unwrap(),
                line["bytes"].as_u64().unwrap(),
            )
        })
        .collect()
}

/// The frames of `priority` a summary counts under `side`, `sent` or `received`.
fn frames(summary: &Value, side: &str, priority: &str) -> u64 {
    summary[side][priority]["frames"].as_u64().unwrap()
}

/// The one socket address in `probe`'s ready address, `<id>@<ip:port>`, since a probe binds one socket.
fn socket(probe: &Probe) -> &str {
    probe.address.split_once('@').unwrap().1
}

/// Each line kind in `lines` with each field it holds, a nested object's fields by their dotted paths, so two records
/// compare by the fields they hold and not by their values.
fn shape(lines: &[Value]) -> BTreeSet<String> {
    fn fields(prefix: &str, value: &Value, into: &mut BTreeSet<String>) {
        if let Value::Object(map) = value {
            for (key, inner) in map {
                let path = format!("{prefix}.{key}");
                fields(&path, inner, into);
                into.insert(path);
            }
        }
    }
    let mut into = BTreeSet::new();
    for line in lines {
        fields(line["line"].as_str().unwrap(), line, &mut into);
    }
    into
}

/// The counters fields a path's counts accumulate in, which never fall while the path is open.
const CUMULATIVE: [&str; 12] = [
    "congestion_events",
    "sent_packets",
    "sent_bytes",
    "lost_packets",
    "lost_bytes",
    "sent_plpmtud_probes",
    "lost_plpmtud_probes",
    "black_holes_detected",
    "udp_tx_datagrams",
    "udp_tx_bytes",
    "udp_rx_datagrams",
    "udp_rx_bytes",
];

/// Check `record`'s counters lines for its link of `direction`, which carried `bytes` of frames by `summary` (sent on
/// the outbound link, received on the inbound): the line right after the link's `link` line reads it at its open,
/// on the link's one loopback path, the one the link line names; nine more at least come in the run's ten seconds,
/// one a second, the tenth's due as the rounds end;
/// every cumulative count stays put or grows; and the last line's bytes (sent on the outbound link, UDP bytes
/// received on the inbound) are at least three quarters of the frames' bytes, since the last line comes at least
/// nine seconds into ten seconds of steady rounds and QUIC adds its headers on top.
fn counted(record: &[Value], direction: &str, bytes: u64) {
    let link = record
        .iter()
        .position(|line| line["line"] == "link" && line["direction"] == direction)
        .unwrap();
    let open = &record[link + 1];
    assert_eq!(
        (open["line"].as_str(), open["direction"].as_str()),
        (Some("counters"), Some(direction)),
        "{open}"
    );
    assert_eq!(open["remote"], record[link]["remote"], "{open}");
    assert_eq!(open["selected"], true, "{open}");
    for positive in [
        "rtt_us",
        "cwnd_bytes",
        "pacing_rate_bytes_per_s",
        "send_quantum_bytes",
    ] {
        assert!(open[positive].as_u64().unwrap() > 0, "{positive}: {open}");
    }
    assert!(
        open["current_mtu_bytes"].as_u64().unwrap() >= 1_200,
        "{open}"
    );
    assert_eq!(open["black_holes_detected"], 0, "{open}");
    let read: Vec<&Value> = lines(record, "counters")
        .into_iter()
        .filter(|line| line["direction"] == direction)
        .collect();
    assert!(
        read.len() >= usize::try_from(SECONDS).unwrap(),
        "{direction}: {} counters lines in {SECONDS} s",
        read.len()
    );
    for pair in read.windows(2) {
        for field in CUMULATIVE {
            let (before, after) = (pair[0][field].as_u64(), pair[1][field].as_u64());
            assert!(
                after >= before,
                "{direction} {field} fell: {before:?} to {after:?}"
            );
        }
    }
    let last = read.last().unwrap();
    let carried = match direction {
        "outbound" => last["sent_bytes"].as_u64().unwrap(),
        _ => last["udp_rx_bytes"].as_u64().unwrap(),
    };
    assert!(
        carried * 4 >= bytes * 3,
        "{direction}: {carried} B against {bytes} B of frames"
    );
}

/// The committed record of `case` and `role` that its reader's tests read, and its line kinds and fields.
fn committed(case: &str, role: &str) -> (PathBuf, BTreeSet<String>) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../cli/tests/placement/probe_records")
        .join(case)
        .join(format!("{role}.jsonl"));
    let lines: Vec<Value> = std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    (path, shape(&lines))
}

/// Each of a three-probe case's records holds the line kinds and fields of the committed record its reader's tests
/// read for that case and role. A field the probe adds, renames or drops fails here until the committed records are
/// written again from this suite's, and then the reader's tests fail until the reader takes it.
fn shaped_as_committed(case: &str, probes: &[Probe]) {
    for (probe, role) in probes.iter().zip(["head", "body", "tail"]) {
        let (path, fields) = committed(case, role);
        assert_eq!(
            shape(&record(probe)),
            fields,
            "the {case} {role}'s record changed shape: copy {} to {} and read it in probe_verdict.py",
            probe.records.join("probe.jsonl").display(),
            path.display()
        );
    }
}

/// Holds each of a clean ring's three probes to one span line per frame it received, rounds 0 to `rounds` - 1 in
/// order on each priority with the frame's bytes (the head's plan frames, the body's and the tail's decode and prefill
/// frames), each of the body's and the tail's spanning at least 1 us.
fn spanned_in_round_order(probes: &[Probe], rounds: u64) {
    let relayed = [("decode", DECODE_BYTES), ("prefill", PREFILL_BYTES)];
    let received: [&[(&str, u64)]; 3] = [&[("decode", PLAN_BYTES)], &relayed, &relayed];
    for (probe, sizes) in probes.iter().zip(received) {
        let record = record(probe);
        let spans_written = lines(&record, "span");
        for (priority, bytes) in sizes {
            let expected: Vec<(u64, u64)> = (0..rounds).map(|round| (round, *bytes)).collect();
            assert_eq!(
                spans(&record, priority),
                expected,
                "{} {priority}",
                probe.records.display()
            );
            // why: a frame of many datagrams isn't read in under a microsecond, so a 0 is a span the probe got wrong;
            // the head's 364 B plan frames come in one datagram, so theirs can round to 0
            if *bytes > PLAN_BYTES {
                let least = spans_written
                    .iter()
                    .filter(|line| line["priority"] == *priority)
                    .filter_map(|line| line["span_us"].as_u64())
                    .min();
                assert!(
                    least >= Some(1),
                    "{} {priority}: {least:?}",
                    probe.records.display()
                );
            }
        }
        assert!(
            spans_written.iter().all(|line| line["span_us"].is_u64()),
            "{}",
            probe.records.display()
        );
    }
}

/// A probe ring of three processes on loopback runs Flash's frames for 10 s and every probe exits clean: every hop
/// delivers each frame its sender counted, decode and prefill, every link closes in order after the end marker, and
/// each probe's `link` lines name, for its outbound and its inbound link, its own socket as `local` and its successor's
/// and predecessor's as `remote`, the addresses each link's start check saw. The body's go file names the head at its
/// IP and another port, as a go file names a box behind its provider's port mapping, so the body's inbound `remote` is
/// the port the link came from, which only the link's start check holds. Each probe writes one span line per frame it
/// received, rounds in order from 0 on each priority, with the frame's bytes, and every decode and prefill frame a body
/// or the tail received spans at least 1 us. A fourth endpoint that dials the body before the head does is refused by
/// id, and the body's record names it. A probe that miscounted, dropped a round, closed a link before the end marker,
/// recorded a link without the pair it started on, wrote the go file's port where the link came from another, or gave
/// a stranger the predecessor's seat would pass a ring the launcher must refuse; one that lost or mislabelled a span
/// line would leave a hop's pacing unread or read against the wrong frame, and one that wrote 0 for a span (its
/// instants taken in the wrong order) would show every hop at line rate. Each link's transport counters (`counted`) are
/// read at its open and at least once a second after, on the path its `link` line names, with an RTT, a congestion
/// window, a pacing rate and an MTU, no count falling and the frames' bytes in its sent or received bytes: a probe that
/// dropped the timer, wrote one link's counters under the other's direction, read a stale or another path's figures or
/// lost the controller's pacing would leave a hop's transport unexplained beside its spans. Every record holds the line
/// kinds and fields of the launcher's committed records of this case (`shaped_as_committed`), so a field renamed here
/// alone fails.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_1__a_clean_ring_delivers_every_frame_on_every_hop_and_refuses_a_stranger() {
    let folder = folder("clean");
    let mut probes = ring(&folder, "quic", 1, FLASH, SECONDS).await;
    let stranger = QuicEndpoint::bind("127.0.0.1:0".parse().unwrap(), PRODUCTION, QUIC_PRODUCTION)
        .await
        .unwrap();
    let body: QuicAddress = probes[1].address.parse().unwrap();
    // why: the body's endpoint holds a dialled link until its probe accepts, so the stranger's is first in its queue
    let _seat = timeout(PATIENCE, stranger.open(&body))
        .await
        .unwrap()
        .unwrap();
    let (head, tail) = (&probes[0].address, &probes[2].address);
    // why: port 9, which no probe binds; the start check admits the head by its IP, so the link opens
    let mapped = format!("{}:9", head.rsplit_once(':').unwrap().0);
    go(&probes[0], tail, &probes[1].address);
    go(&probes[1], &mapped, tail);
    go(&probes[2], &probes[1].address, head);
    assert_eq!(exits(&mut probes).await, vec![Some(0); 3]);
    let summaries: Vec<Value> = probes
        .iter()
        .map(|probe| lines(&record(probe), "summary")[0].clone())
        .collect();
    let rounds = summaries[0]["rounds"].as_u64().unwrap();
    assert!(rounds >= 20, "{rounds} rounds in {SECONDS} s");
    for (sender, receiver) in [(0, 1), (1, 2)] {
        for priority in ["decode", "prefill"] {
            assert_eq!(
                frames(&summaries[sender], "sent", priority),
                rounds,
                "{sender} {priority}"
            );
            assert_eq!(
                frames(&summaries[receiver], "received", priority),
                rounds,
                "{receiver} {priority}"
            );
        }
    }
    assert_eq!(frames(&summaries[2], "sent", "decode"), rounds);
    assert_eq!(frames(&summaries[0], "received", "decode"), rounds);
    assert_eq!(
        summaries[1]["received"]["prefill"]["bytes"]
            .as_u64()
            .unwrap(),
        rounds * PREFILL_BYTES
    );
    for (at, (probe, summary)) in probes.iter().zip(&summaries).enumerate() {
        assert_eq!(summary["clean"], true, "{}", probe.records.display());
        let record = record(probe);
        let orderly: Vec<bool> = lines(&record, "closed")
            .iter()
            .map(|line| line["orderly"] == true)
            .collect();
        assert_eq!(orderly, vec![true, true]);
        let links: Vec<(&str, &str, &str)> = lines(&record, "link")
            .iter()
            .map(|line| {
                let field = |name: &str| line[name].as_str().unwrap();
                (field("direction"), field("local"), field("remote"))
            })
            .collect();
        let (successor, predecessor) = (&probes[(at + 1) % 3], &probes[(at + 2) % 3]);
        assert_eq!(
            links,
            vec![
                ("outbound", socket(probe), socket(successor)),
                ("inbound", socket(probe), socket(predecessor))
            ]
        );
        let bytes = |side: &str| {
            ["decode", "prefill"]
                .iter()
                .map(|priority| summary[side][priority]["bytes"].as_u64().unwrap())
                .sum::<u64>()
        };
        counted(&record, "outbound", bytes("sent"));
        counted(&record, "inbound", bytes("received"));
    }
    spanned_in_round_order(&probes, rounds);
    let refused = record(&probes[1]);
    let refused = lines(&refused, "refused");
    assert_eq!(refused.len(), 1);
    assert_eq!(
        (refused[0]["by"].as_str(), refused[0]["peer"].as_str()),
        (Some("id"), Some(&*stranger.local_address().id.to_string()))
    );
    shaped_as_committed("clean", &probes);
}

/// A body whose go file names the head at `127.0.0.2`, while the head dials from `127.0.0.1`, as PATH-1 sets it up,
/// refuses the head's link at its start: the body's `refused` line names the start check, the head's id, the fault's
/// code, the body's socket, the head's socket as the address it saw and `127.0.0.2` as the set; the head's outbound
/// link closes as `io`, `path_refused`, and its inbound link at least a QUIC keep-alive interval later, since the body,
/// where the failure started, waits its own-close margin (`OWN_CLOSE_MARGIN` in the probe's ring.rs) before it passes
/// the failure on, so the refusal's close reaches the head first; and every probe exits 1. A probe that took the link,
/// refused it without the address it saw, or read the refusal as a plain close, as the head does when the failure
/// passed on comes first, would pass a hop whose packets left its traced pair, or send the operator to the wrong box.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_1__a_link_from_outside_its_predecessors_address_is_refused_at_its_start() {
    let folder = folder("path-refused");
    let mut probes = ring(&folder, "quic", 1, FLASH, SECONDS).await;
    let (head, body, tail) = (&probes[0].address, &probes[1].address, &probes[2].address);
    let elsewhere = head.replace("@127.0.0.1:", "@127.0.0.2:");
    go(&probes[0], tail, body);
    go(&probes[1], &elsewhere, tail);
    go(&probes[2], body, head);
    assert_eq!(exits(&mut probes).await, vec![Some(1); 3]);
    let body = record(&probes[1]);
    let refused = lines(&body, "refused");
    assert_eq!(refused.len(), 1, "{refused:?}");
    let check = &refused[0]["check"];
    let head_id = probes[0].address.split_once('@').unwrap().0;
    assert_eq!(
        (
            refused[0]["by"].as_str(),
            refused[0]["peer"].as_str(),
            check["direction"].as_str(),
            check["reason"].as_str(),
        ),
        (
            Some("start_check"),
            Some(head_id),
            Some("inbound"),
            Some("path_outside_manifest")
        )
    );
    assert_eq!(
        (
            check["local"].as_str(),
            check["remote"].as_str(),
            check["allowed"].as_str()
        ),
        (
            Some(socket(&probes[1])),
            Some(socket(&probes[0])),
            Some("127.0.0.2")
        )
    );
    let head = record(&probes[0]);
    let closed: Vec<(&str, &str)> = lines(&head, "closed")
        .iter()
        .filter(|line| line["direction"] == "outbound")
        .map(|line| {
            (
                line["reason"].as_str().unwrap(),
                line["cause"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(closed, vec![("io", "path_refused")]);
    let closed_at = |direction: &str| {
        lines(&head, "closed")
            .iter()
            .find(|line| line["direction"] == direction)
            .map(|line| line["at_ms"].as_u64().unwrap())
            .unwrap()
    };
    let (outbound_at, inbound_at) = (closed_at("outbound"), closed_at("inbound"));
    let keep_alive = u64::try_from(QUIC_PRODUCTION.keep_alive.value.as_millis()).unwrap();
    assert!(
        inbound_at >= outbound_at + keep_alive,
        "the head's outbound closed at {outbound_at} ms and its inbound at {inbound_at} ms"
    );
    shaped_as_committed("path-refused", &probes);
}

/// A ring of five whose middle body dies 5 s into its rounds fails at both of the dead box's neighbours: the first
/// body's outbound link and the third's inbound link each record a close by an I/O failure, timed out, since a dead
/// endpoint sends nothing, whichever neighbour learns of it first. Every live probe exits 1, none closes a link in
/// order, and none records a stall: the failure reaches each live probe, from either neighbour, before its own wait
/// for a frame passes its bound. A probe that recorded its own close in place of the dead link's cause, passed the
/// failure on so late that a healthy hop stalled, or took a lost link for the run's orderly end, would let the
/// launcher blame the wrong hop or start a ring on a hop that has lost its box.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_1__a_ring_whose_middle_body_dies_fails_at_both_of_its_neighbours() {
    let folder = folder("body-killed");
    let mut probes = ring(&folder, "quic", 3, FLASH, SECONDS).await;
    go_round(&probes);
    sleep(KILL_AFTER).await;
    probes[2].child.start_kill().unwrap();
    let exited = exits(&mut probes).await;
    assert_eq!(exited, vec![Some(1), Some(1), None, Some(1), Some(1)]);
    for (probe, direction) in [(&probes[1], "outbound"), (&probes[3], "inbound")] {
        let record = record(probe);
        let closed = lines(&record, "closed")
            .into_iter()
            .find(|line| line["direction"] == direction)
            .cloned();
        let closed = closed.expect(direction);
        let named = (
            closed["reason"].as_str(),
            closed["cause"].as_str(),
            closed["orderly"].as_bool(),
        );
        assert_eq!(
            named,
            (Some("io"), Some("timed_out"), Some(false)),
            "{closed}"
        );
    }
    for probe in [&probes[0], &probes[1], &probes[3], &probes[4]] {
        let record = record(probe);
        let at = probe.records.display();
        assert_eq!(lines(&record, "summary")[0]["clean"], false, "{at}");
        assert!(lines(&record, "stalled").is_empty(), "{at}");
        let orderly: Vec<&Value> = lines(&record, "closed")
            .into_iter()
            .filter(|line| line["orderly"] != false)
            .collect();
        assert!(orderly.is_empty(), "{at} {orderly:?}");
    }
}

/// A probe ring of three on loopback runs Pro's mix load, its served decode frame beside a 32-position prompt chunk
/// each round, for 5 s with no plan frame, at rounds of 1 ms, shorter than a chunk takes on any hop here, and every
/// probe exits clean with at least 3 rounds: every hop, the tail's to the head among them, carries each round's
/// 345,289 B decode frame on the decode priority and its 1,836,419 B chunk on the prefill priority, each probe's span
/// lines rounds 0 to n - 1 on both at those lengths. A probe that sent plan frames on the closing hop, put the chunk
/// on the decode priority, dropped a round's second frame or wrote a frame at another length would time two of a
/// three-box ring's three hops, or a frame the engine never sends; and a head that started a round before the last
/// one's chunk came back would fill every link's prefill buffers until each probe waited on its successor and the
/// ring stalled.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_1__a_ring_whose_closing_hop_carries_the_loads_frames_delivers_them_on_every_hop() {
    let sizes = [
        ("decode", Some(PRO_DECODE_BYTES)),
        ("prefill", Some(PRO_CHUNK_BYTES)),
    ];
    closing_hop_carries("closing-load", PRO_MIX, sizes).await;
}

/// A probe ring of three on loopback runs Pro's 32-position prompt chunk alone each round (`pro-w32`), for 5 s with no
/// plan frame at rounds of 1 ms, and every probe exits clean with at least 3 rounds: every hop carries rounds 0 to
/// n - 1 of 1,836,419 B chunks on the prefill priority and no decode frame. A probe that waited for a round, or for the
/// end marker, on the decode priority, which this load never uses, would stall the head's first round or its end and
/// fail every probe's part.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_1__a_prefill_only_ring_returns_each_round_and_its_end_on_the_prefill_priority() {
    let sizes = [("decode", None), ("prefill", Some(PRO_CHUNK_BYTES))];
    closing_hop_carries("closing-prefill", PRO_W32, sizes).await;
}

/// Run a ring of three with `load`, whose closing hop carries its frames, for 5 s: every probe exits clean after at
/// least 3 of the head's rounds, and each probe's span lines on each priority are rounds 0 to n - 1 at its size in
/// `sizes`, or none for a priority sized None. The head starts a round once the last is back whole, so the count
/// follows the runner's speed: a merge group's loaded runner made 8 rounds in 5 s where the pull request's made more
/// than 10. Three rounds show each hop carrying rounds back to back; a stall is the probes' unclean exit.
async fn closing_hop_carries(case: &str, load: &[&str], sizes: [(&str, Option<u64>); 2]) {
    let folder = folder(case);
    let mut probes = ring(&folder, "quic", 1, load, 5).await;
    go_round(&probes);
    assert_eq!(exits(&mut probes).await, vec![Some(0); 3]);
    let rounds = lines(&record(&probes[0]), "summary")[0]["rounds"]
        .as_u64()
        .unwrap();
    assert!(rounds >= 3, "{rounds} rounds in 5 s");
    for probe in &probes {
        let record = record(probe);
        let at = probe.records.display();
        assert_eq!(lines(&record, "summary")[0]["clean"], true, "{at}");
        for (priority, bytes) in sizes {
            let expected: Vec<(u64, u64)> = bytes.map_or_else(Vec::new, |bytes| {
                (0..rounds).map(|round| (round, bytes)).collect()
            });
            assert_eq!(spans(&record, priority), expected, "{at} {priority}");
        }
    }
}

/// A probe ring of three on loopback runs bulk, 1,836,418 B decode frames back to back with no round time, for 3 s,
/// and every probe exits clean. Each probe's summary counts every round the head ran, at that length, and the
/// microseconds from its first received frame's first byte to its last one's last byte, within the run and its end,
/// so its bytes over that time are its inbound hop's rate. By Little's law the head kept more than 4 rounds in flight
/// on average, its rounds times its median round trip over its receive time, where one round at a time gives 1. A
/// head that waited for each round before the next, or a summary without its receive time, would understate what the
/// ring carries or leave its rate unread, and a window past the links' would stall the ring.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_1__a_bulk_ring_runs_rounds_back_to_back_and_records_each_hops_bytes_and_time() {
    let folder = folder("bulk");
    let mut probes = ring(&folder, "quic", 1, BULK, 3).await;
    go_round(&probes);
    assert_eq!(exits(&mut probes).await, vec![Some(0); 3]);
    let summaries: Vec<Value> = probes
        .iter()
        .map(|probe| lines(&record(probe), "summary")[0].clone())
        .collect();
    let rounds = summaries[0]["rounds"].as_u64().unwrap();
    for summary in &summaries {
        assert_eq!(summary["clean"], true, "{summary}");
        assert_eq!(frames(summary, "received", "decode"), rounds, "{summary}");
        let bytes = summary["received"]["decode"]["bytes"].as_u64().unwrap();
        assert_eq!(bytes, rounds * BULK_BYTES, "{summary}");
        let receiving_us = summary["receiving_us"].as_u64().unwrap();
        assert!(
            (1..(3 + 60) * 1_000_000).contains(&receiving_us),
            "{summary}"
        );
    }
    let head = &summaries[0];
    let in_flight = head["rounds"].as_f64().unwrap()
        * head["round_trip_ms"]["p50"].as_f64().unwrap()
        / (head["receiving_us"].as_f64().unwrap() / 1e3);
    assert!(in_flight > 4.0, "{in_flight} rounds in flight: {head}");
}

/// A probe ring of three over TCP inside TLS (`--adapter tls`) on loopback runs Flash's frames for 10 s with its
/// tail's go file written a second past the transport's hello timeout after the others', as a launcher whose write to
/// one box was slow leaves it, and every probe exits clean. Every hop delivers each frame its sender counted and closes
/// in order after the end marker; each probe writes one span line per frame it received, rounds in order from 0 on
/// each priority; each probe's `link` lines name its own socket and its neighbour's as its go file gives it, the
/// body's inbound one at port 9, which no probe binds, since the acceptor takes the head's link by its IP and its key
/// whatever port the go file names, as a provider's port mapping leaves it; and every record holds only line kinds and
/// fields the committed clean records hold, which the launcher's reader reads. A probe that dialled its successor once
/// would leave the body's link unopened, since a TLS acceptor answers no handshake before its probe has read its go
/// file; one that expected the wrong neighbour, or compared an accepted link's peer by anything but its key, would
/// leave a hop unopened; one that pinned the predecessor's port would refuse a mapped predecessor; and a line the
/// reader can't read would leave the ring's verdict unread.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_7__a_tls_ring_delivers_every_frame_on_every_hop_though_one_go_file_comes_late() {
    let folder = folder("tls-clean");
    let mut probes = ring(&folder, "tls", 1, FLASH, SECONDS).await;
    let (head, body, tail) = (&probes[0].address, &probes[1].address, &probes[2].address);
    let mapped = format!("{}:9", head.rsplit_once(':').unwrap().0);
    go(&probes[0], tail, body);
    go(&probes[1], &mapped, tail);
    sleep(PRODUCTION.hello_timeout.value + Duration::from_secs(1)).await;
    go(&probes[2], body, head);
    assert_eq!(exits(&mut probes).await, vec![Some(0); 3]);
    let rounds = lines(&record(&probes[0]), "summary")[0]["rounds"]
        .as_u64()
        .unwrap();
    assert!(rounds >= 20, "{rounds} rounds in {SECONDS} s");
    let sockets: Vec<&str> = probes.iter().map(socket).collect();
    let linked = [
        [("outbound", sockets[1]), ("inbound", sockets[2])],
        [("outbound", sockets[2]), ("inbound", "127.0.0.1:9")],
        [("outbound", sockets[0]), ("inbound", sockets[1])],
    ];
    for ((probe, role), neighbours) in probes.iter().zip(["head", "body", "tail"]).zip(linked) {
        let record = record(probe);
        let summary = lines(&record, "summary")[0];
        assert_eq!(summary["clean"], true, "{summary}");
        let received = ["decode", "prefill"].map(|priority| frames(summary, "received", priority));
        let expected = if role == "head" {
            [rounds, 0]
        } else {
            [rounds, rounds]
        };
        assert_eq!(received, expected, "{summary}");
        let orderly: Vec<bool> = lines(&record, "closed")
            .iter()
            .map(|line| line["orderly"] == true)
            .collect();
        assert_eq!(orderly, vec![true, true]);
        let links: Vec<(&str, &str, &str)> = lines(&record, "link")
            .iter()
            .map(|line| {
                let field = |name: &str| line[name].as_str().unwrap();
                (field("direction"), field("local"), field("remote"))
            })
            .collect();
        let named: Vec<(&str, &str, &str)> = neighbours
            .iter()
            .map(|(direction, remote)| (*direction, socket(probe), *remote))
            .collect();
        assert_eq!(links, named, "{role}");
        let (path, fields) = committed("clean", role);
        let written = shape(&record);
        assert!(
            written.is_subset(&fields),
            "the TLS {role}'s record holds {:?}, which {} doesn't",
            written.difference(&fields).collect::<Vec<_>>(),
            path.display()
        );
    }
    spanned_in_round_order(&probes, rounds);
}

/// A TLS ring whose body's go file names the head at `127.0.0.2`, while the head dials from `127.0.0.1`, as a box
/// whose provider sends its traffic out from another address than the one it advertises leaves it, never opens the
/// hop from the head to the body: the body's endpoint closes the head's connection before any handshake, the head
/// records its outbound link unopened as refused after that one dial, the body records its inbound link unopened once
/// its link wait runs out, its detail naming the one refusal its endpoint counted, `address_refused` from
/// `127.0.0.1`, and the body receives no frame; every probe exits 1. A probe that took the link would time a hop whose
/// traffic leaves another address than its manifest names; one that left the refusals out would give the operator a
/// timeout with no cause; and one that dialled a refused successor again, as it dials one that gave no answer, could
/// open a hop on a later dial that a stage's one dial fails on, and record nothing of the first.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_7__a_tls_link_from_outside_its_predecessors_ip_never_opens_and_names_the_refusal() {
    let folder = folder("tls-address-refused");
    let mut probes = ring(&folder, "tls", 1, FLASH, SECONDS).await;
    let (head, body, tail) = (&probes[0].address, &probes[1].address, &probes[2].address);
    let elsewhere = head.replace("@127.0.0.1:", "@127.0.0.2:");
    go(&probes[0], tail, body);
    go(&probes[1], &elsewhere, tail);
    go(&probes[2], body, head);
    assert_eq!(exits(&mut probes).await, vec![Some(1); 3]);
    let unopened = |probe: &Probe, direction: &str| {
        lines(&record(probe), "unopened")
            .into_iter()
            .find(|line| line["direction"] == direction)
            .cloned()
            .expect(direction)
    };
    let dialled = unopened(&probes[0], "outbound");
    assert_eq!(dialled["reason"], "refused", "{dialled}");
    let waited = unopened(&probes[1], "inbound");
    let detail = waited["detail"].as_str().unwrap();
    assert!(
        detail.ends_with("; the endpoint refused 1 from 127.0.0.1 (address_refused)"),
        "{waited}"
    );
    let body = record(&probes[1]);
    let summary = lines(&body, "summary")[0];
    let received = ["decode", "prefill"].map(|priority| frames(summary, "received", priority));
    assert_eq!(received, [0, 0], "{summary}");
}
