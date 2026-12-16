//! The probe ring checks a placed ring's links before its stages load: one probe per box, each an endpoint of the
//! ring's own transport, QUIC or TCP inside TLS (`adapters`), sends the model's frames at its round time on every hop
//! and records what each link carried and which addresses it used. The launcher starts one per stage box, reads each
//! one's ready line, writes each its go file and reads its record back (`pluralis.cli.ring_probe`), which judges each
//! hop.
//!
//! `ring-probe --adapter quic|tls --role head|body|tail --bind <ip:port> --records <folder> --round-ms <ms>|bulk
//! --decode <header>+<payload>|none --prefill <header>+<payload>|none --plan <header>+<payload>|none --seconds <s>`
//!
//! Each round sends a decode frame, a prefill frame or both, each of the engine's header and payload lengths in bytes,
//! on the transport's priority of its name. The closing hop, the tail's to the head, carries the plan frame given, or
//! the load's own frames when `--plan` is `none`. `--round-ms bulk` sends the rounds back to back.
//!
//! Once bound, the probe writes `ready <address>` on stdout, its endpoint id or key and its socket addresses as its
//! adapter writes them, and waits for `go` in its records folder.
//! It exits 0 when its part of the ring was clean, 1 when its record holds a failure, and 2 when it stopped without a
//! whole record: refused options, a bind or record that failed, a go file that never came or couldn't be used, or a
//! link defect, with one line on stderr saying why.

mod adapters;
mod frames;
mod go;
mod links;
mod records;
mod ring;

use std::io::{self, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use adapters::Adapter;
use frames::{Round, Size};
use pluralis_transport::{Error as LinkError, PRODUCTION, Priority};
use records::Shape;

/// units: milliseconds; the longest round a probe takes, a minute, far above any ring's, so every instant a run
/// reaches stays inside the clock's range.
const LONGEST_ROUND_MS: u64 = 60_000;
/// units: seconds; the longest run a probe takes, a day, for the same reason.
const LONGEST_RUN_S: u64 = 86_400;

/// A probe's place in the ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// The first stage: it starts each round and reads each back from the tail.
    Head,
    /// A middle stage: it forwards each round.
    Body,
    /// The last stage: it answers each round with a plan frame to the head, or forwards the round's frames to it.
    Tail,
}

impl Role {
    const fn name(self) -> &'static str {
        match self {
            Self::Head => "head",
            Self::Body => "body",
            Self::Tail => "tail",
        }
    }
}

/// How the head starts its rounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pace {
    /// Round n + 1 starts this long after round n began, or once round n is back if that is later, as a ring serving
    /// one session runs.
    Rounds(Duration),
    /// Back to back, as many rounds in flight as the smallest window of the streams the load uses
    /// (`TransportConfig::decode_window`, `prefill_window`): the most the ring carries.
    Bulk,
}

/// The probe's options, checked whole before it binds.
#[derive(Debug, Clone)]
struct Options {
    /// The ring's transport, which the probe times each hop over.
    adapter: Adapter,
    role: Role,
    bind: SocketAddr,
    records: PathBuf,
    pace: Pace,
    /// Each round's frames, as a stage sends its successor.
    round: Round,
    /// The plan frame the tail sends the head each round in place of the load's frames, on the decode priority; None
    /// when the closing hop carries the load's frames.
    plan: Option<Size>,
    /// How long the head starts rounds for.
    seconds: Duration,
}

impl Options {
    /// Which frames a round holds, and whether the closing hop carries a plan frame in their place.
    const fn shape(&self) -> Shape {
        Shape {
            decode: self.round.frame(Priority::Decode).is_some(),
            prefill: self.round.frame(Priority::Prefill).is_some(),
            plan: self.plan.is_some(),
        }
    }
}

/// Why the options were refused, in the words of the refusal line.
#[derive(Debug, thiserror::Error)]
enum Refused {
    #[error("{0} is not an option of ring-probe")]
    Unknown(String),
    #[error("{0} has no value after it")]
    Missing(&'static str),
    #[error("{0} was given twice")]
    Twice(&'static str),
    #[error("{0} is not given")]
    Absent(&'static str),
    #[error("{name} is {value:?}, {why}")]
    Value {
        name: &'static str,
        value: String,
        why: String,
    },
}

/// Why a probe stopped without a whole record.
#[derive(Debug, thiserror::Error)]
enum Stop {
    #[error("the endpoint did not bind ({0})")]
    Bind(LinkError),
    #[error("the record {path} could not be created ({1})", path = .0.display())]
    Record(PathBuf, io::Error),
    #[error("the ready line could not be written ({0})")]
    Ready(io::Error),
    #[error("{0}")]
    Fault(Fault),
}

/// Why a probe that was ready stopped before its summary.
#[derive(Debug, thiserror::Error)]
enum Fault {
    #[error("the record {path} could not be written ({1})", path = .0.display())]
    Record(PathBuf, io::Error),
    #[error("it got no usable go file at {path} ({1})", path = .0.display())]
    Go(PathBuf, String),
    #[error("the transport refused a call ({0})")]
    Link(LinkError),
    #[error("the transport opened the {} link without its start check", .0.name())]
    Unchecked(records::Direction),
}

/// Write the ready line and flush it, so the launcher reads it while the probe waits.
fn ready(address: &str) -> io::Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "ready {address}")?;
    out.flush()
}

/// The options as given, each at most once, before any is checked.
#[derive(Default)]
struct Given {
    adapter: Option<String>,
    role: Option<String>,
    bind: Option<String>,
    records: Option<String>,
    round_ms: Option<String>,
    decode: Option<String>,
    prefill: Option<String>,
    plan: Option<String>,
    seconds: Option<String>,
}

impl Given {
    /// The option `flag` names, with the name a refusal gives it; None for a flag ring-probe doesn't take.
    fn slot(&mut self, flag: &str) -> Option<(&'static str, &mut Option<String>)> {
        Some(match flag {
            "--adapter" => ("--adapter", &mut self.adapter),
            "--role" => ("--role", &mut self.role),
            "--bind" => ("--bind", &mut self.bind),
            "--records" => ("--records", &mut self.records),
            "--round-ms" => ("--round-ms", &mut self.round_ms),
            "--decode" => ("--decode", &mut self.decode),
            "--prefill" => ("--prefill", &mut self.prefill),
            "--plan" => ("--plan", &mut self.plan),
            "--seconds" => ("--seconds", &mut self.seconds),
            _ => return None,
        })
    }
}

/// An option's value with its name, or its refusal when it wasn't given.
fn given(name: &'static str, value: Option<String>) -> Result<(&'static str, String), Refused> {
    value
        .map(|value| (name, value))
        .ok_or(Refused::Absent(name))
}

/// The options from `arguments`, every flag given once and every value in its range.
fn options(arguments: impl IntoIterator<Item = String>) -> Result<Options, Refused> {
    let mut found = Given::default();
    let mut arguments = arguments.into_iter();
    while let Some(flag) = arguments.next() {
        let Some((name, slot)) = found.slot(&flag) else {
            return Err(Refused::Unknown(flag));
        };
        let value = arguments.next().ok_or(Refused::Missing(name))?;
        if slot.replace(value).is_some() {
            return Err(Refused::Twice(name));
        }
    }
    let decode_bound = PRODUCTION.decode_max_frame_bytes.value;
    let adapter = adapter(given("--adapter", found.adapter)?)?;
    let role = role(given("--role", found.role)?)?;
    let bind = parsed(given("--bind", found.bind)?)?;
    let records = PathBuf::from(given("--records", found.records)?.1);
    let pace = pace(given("--round-ms", found.round_ms)?)?;
    let decode = frame(given("--decode", found.decode)?, decode_bound)?;
    let prefill_bound = PRODUCTION.prefill_max_frame_bytes.value;
    let prefill = frame(given("--prefill", found.prefill)?, prefill_bound)?;
    let round = Round::of(decode, prefill).ok_or_else(|| Refused::Value {
        name: "--decode",
        value: "none".to_owned(),
        why: "and --prefill is none too, so a round would send no frame".to_owned(),
    })?;
    Ok(Options {
        adapter,
        role,
        bind,
        records,
        pace,
        round,
        plan: frame(given("--plan", found.plan)?, decode_bound)?,
        seconds: Duration::from_secs(within(given("--seconds", found.seconds)?, LONGEST_RUN_S)?),
    })
}

fn adapter((name, value): (&'static str, String)) -> Result<Adapter, Refused> {
    Adapter::named(&value).ok_or_else(|| Refused::Value {
        name,
        value,
        why: "not quic or tls".to_owned(),
    })
}

fn role((name, value): (&'static str, String)) -> Result<Role, Refused> {
    match value.as_str() {
        "head" => Ok(Role::Head),
        "body" => Ok(Role::Body),
        "tail" => Ok(Role::Tail),
        _ => Err(Refused::Value {
            name,
            value,
            why: "not head, body or tail".to_owned(),
        }),
    }
}

fn parsed<T: std::str::FromStr<Err: std::fmt::Display>>(
    (name, value): (&'static str, String),
) -> Result<T, Refused> {
    value.parse().map_err(|error: T::Err| Refused::Value {
        why: error.to_string(),
        name,
        value,
    })
}

/// A count from 1 to `longest`.
fn within((name, value): (&'static str, String), longest: u64) -> Result<u64, Refused> {
    match parsed::<u64>((name, value.clone()))? {
        count @ 1.. if count <= longest => Ok(count),
        _ => Err(Refused::Value {
            name,
            value,
            why: format!("outside 1 to {longest}"),
        }),
    }
}

/// A round time from 1 ms to `LONGEST_ROUND_MS`, or `bulk` for rounds back to back.
fn pace((name, value): (&'static str, String)) -> Result<Pace, Refused> {
    if value == "bulk" {
        return Ok(Pace::Bulk);
    }
    within((name, value), LONGEST_ROUND_MS).map(|ms| Pace::Rounds(Duration::from_millis(ms)))
}

/// A frame's `<header>+<payload>` bytes (`Size::parse`) whose whole length is within the transport's bound for its
/// priority, or None for `none`.
fn frame((name, value): (&'static str, String), bound: u64) -> Result<Option<Size>, Refused> {
    if value == "none" {
        return Ok(None);
    }
    let size = Size::parse(&value).map_err(|why| Refused::Value {
        name,
        value: value.clone(),
        why,
    })?;
    if !u64::try_from(size.length()).is_ok_and(|length| length <= bound) {
        return Err(Refused::Value {
            name,
            value,
            why: format!(
                "a {}-byte frame, past the transport's {bound} bytes",
                size.length()
            ),
        });
    }
    Ok(Some(size))
}

/// Exit with `code` after one line on stderr, `<outcome>: <reason>; <action>`.
fn refused(code: u8, line: &str) -> ExitCode {
    let written = writeln!(io::stderr().lock(), "{line}");
    // why: the process edge; a line stderr can't take has nowhere else to go, and the exit code still says why
    drop(written);
    ExitCode::from(code)
}

fn main() -> ExitCode {
    let options = match options(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(refusal) => {
            return refused(
                2,
                &format!("refused: {refusal}; give ring-probe each option once, within its range"),
            );
        }
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            return refused(
                2,
                &format!("failed: the async runtime did not start ({error}); run it again"),
            );
        }
    };
    match runtime.block_on(options.adapter.run(&options)) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(stop) => refused(
            2,
            &format!("failed: the probe stopped, {stop}; its record is not whole"),
        ),
    }
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use pluralis_transport::Priority;

    use super::{Adapter, Pace, Refused, Size, options};

    fn arguments(changed: &[(&str, &str)]) -> Vec<String> {
        let mut given = vec![
            ("--adapter", "tls"),
            ("--role", "body"),
            ("--bind", "127.0.0.1:0"),
            ("--records", "out"),
            ("--round-ms", "139"),
            ("--decode", "1211+344064"),
            ("--prefill", "1397+1835008"),
            ("--plan", "none"),
            ("--seconds", "60"),
        ];
        for (name, value) in changed {
            if let Some(slot) = given.iter_mut().find(|(flag, _)| flag == name) {
                slot.1 = value;
            }
        }
        given
            .into_iter()
            .flat_map(|(flag, value)| [flag.to_owned(), value.to_owned()])
            .collect()
    }

    /// A probe takes a whole set of options, Pro's mix load among them, and `bulk` as its pace, and refuses by the
    /// option's name a frame whose header can't hold its round number or that is longer than the transport's bound, a
    /// round with no frame at all, a round of 0 ms or over a minute, a run over a day, an adapter that is neither
    /// `quic` nor `tls`, and an option given twice or not at all, the adapter among them: a probe that took them would
    /// send frames the transport refuses mid-run, rounds that carry nothing, spin without rounds, end a run past the
    /// clock's range before its first round and call it clean, or time its hops over a transport the ring doesn't
    /// run.
    #[test]
    fn probe_3__the_options_are_taken_whole_or_refused_by_name() {
        let taken = options(arguments(&[])).unwrap();
        let lengths = (
            taken.round.frame(Priority::Decode).map(Size::length),
            taken.round.frame(Priority::Prefill).map(Size::length),
            taken.plan,
        );
        assert_eq!(lengths, (Some(345_289), Some(1_836_419), None));
        assert_eq!(taken.adapter, Adapter::Tls);
        assert_eq!(
            taken.pace,
            Pace::Rounds(std::time::Duration::from_millis(139))
        );
        let bulk = options(arguments(&[("--round-ms", "bulk"), ("--prefill", "none")])).unwrap();
        let bulk_frames = (bulk.pace, bulk.round.frame(Priority::Prefill));
        assert_eq!(bulk_frames, (Pace::Bulk, None));
        let refusals = [
            (arguments(&[("--plan", "7+0")]), "--plan"),
            (arguments(&[("--decode", "1211+2096000")]), "--decode"),
            (
                arguments(&[("--decode", "none"), ("--prefill", "none")]),
                "--decode",
            ),
            (arguments(&[("--round-ms", "0")]), "--round-ms"),
            (arguments(&[("--round-ms", "60001")]), "--round-ms"),
            (
                arguments(&[("--seconds", "18446744073709551615")]),
                "--seconds",
            ),
            (arguments(&[("--role", "stage")]), "--role"),
            (arguments(&[("--adapter", "udp")]), "--adapter"),
        ];
        for (given, named) in refusals {
            let refusal = options(given).unwrap_err();
            assert!(
                matches!(&refusal, Refused::Value { name, .. } if *name == named),
                "{refusal}"
            );
        }
        let mut twice = arguments(&[]);
        twice.extend(["--seconds".to_owned(), "5".to_owned()]);
        assert!(matches!(options(twice), Err(Refused::Twice("--seconds"))));
        let short: Vec<String> = arguments(&[]).into_iter().take(16).collect();
        assert!(matches!(options(short), Err(Refused::Absent("--seconds"))));
        let unnamed: Vec<String> = arguments(&[]).into_iter().skip(2).collect();
        assert!(matches!(
            options(unnamed),
            Err(Refused::Absent("--adapter"))
        ));
    }
}
