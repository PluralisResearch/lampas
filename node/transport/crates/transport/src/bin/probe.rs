//! The `probe` command: the network probe's roles as one static binary that placement copies to each candidate and
//! runs over ssh.
//!
//! - `probe keygen --out <path>` makes the box's node key in a new file of mode 0600 and prints its id.
//! - `probe serve --bind <ip:port> --key <path> --admit <id>... --for-s <s>` answers the admitted probers for that
//!   long, then exits.
//! - `probe run --bind <ip:port> --key <path> --responder <id@ip:port>... [--spare <id@ip:port>]
//!   [--listed <ip:port>] --egress-interface <name> [--first-hops <ip|*>,...] [--admit <id>... --serve-for-s <s>]
//!   --out <path>` measures and classifies the box, writes its report, and answers the admitted candidates on the
//!   same socket until `--serve-for-s` from its bind; when it waits for a dial-back it first prints the request.
//! - `probe dial-back --target <ip:port> --expect <id> --nonce <hex>` dials a prober back from a fresh endpoint.
//!
//! Every line on stdout is one JSON object with an `event`. A stop is one line on stderr in the
//! `<outcome>: <reason>; <action>` form, `refused` for a command line or file the command won't run with and `failed`
//! for a step that couldn't complete, and the exit code is 2.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::net::{IpAddr, SocketAddr};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Duration;

use iroh::{EndpointId, SecretKey};
use pluralis_contracts::limits::MAX_FIRST_HOPS;
use pluralis_contracts::probe_report::{
    EgressInterface, ProbeReport, decode_probe_report, encode_probe_report,
};
use pluralis_transport::config::PROBE_PRODUCTION;
use pluralis_transport::probe::{
    self, ProbeConfig, ProbeError, ProbeEvent, Target, interface_kind,
};
use serde_json::json;

/// The kernel's tree of network interfaces.
const SYSFS_NET: &str = "/sys/class/net";
/// The longest a probe's socket serves: placement's classify step, with room for its ssh calls.
const MAX_SERVE: Duration = Duration::from_mins(15);
/// A node key file's bytes: 64 hex characters and a newline.
const KEY_FILE_BYTES: usize = 65;
/// What a stop that is the probe's own defect tells the user happens next.
const DEFECT: &str = "no report was written, so placement refuses the box; report the command line as a probe defect";

/// A stop: the line on stderr that says what happened and what to do.
struct Stop(String);

fn refused(reason: impl std::fmt::Display, action: impl std::fmt::Display) -> Stop {
    Stop(format!("refused: {reason}; {action}"))
}

fn failed(reason: impl std::fmt::Display, action: impl std::fmt::Display) -> Stop {
    Stop(format!("failed: {reason}; {action}"))
}

/// How many times a flag is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Need {
    One,
    Optional,
    Many,
    Any,
}

/// A flag a command takes: its name, the form of its value and how many times it's given.
type Flag = (&'static str, &'static str, Need);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Command {
    Keygen,
    Serve,
    Run,
    DialBack,
}

impl Command {
    const ALL: [Self; 4] = [Self::Keygen, Self::Serve, Self::Run, Self::DialBack];

    fn name(self) -> &'static str {
        match self {
            Self::Keygen => "keygen",
            Self::Serve => "serve",
            Self::Run => "run",
            Self::DialBack => "dial-back",
        }
    }

    fn flags(self) -> &'static [Flag] {
        match self {
            Self::Keygen => &[("out", "<path>", Need::One)],
            Self::Serve => &[
                ("bind", "<ip:port>", Need::One),
                ("key", "<path>", Need::One),
                ("admit", "<id>", Need::Many),
                ("for-s", "<seconds>", Need::One),
            ],
            Self::Run => &[
                ("bind", "<ip:port>", Need::One),
                ("key", "<path>", Need::One),
                ("responder", "<id@ip:port>", Need::Many),
                ("spare", "<id@ip:port>", Need::Optional),
                ("listed", "<ip:port>", Need::Optional),
                ("egress-interface", "<name>", Need::One),
                ("first-hops", "<ip|*>,...", Need::Optional),
                ("admit", "<id>", Need::Any),
                ("serve-for-s", "<seconds>", Need::Optional),
                ("out", "<path>", Need::One),
            ],
            Self::DialBack => &[
                ("target", "<ip:port>", Need::One),
                ("expect", "<id>", Need::One),
                ("nonce", "<hex>", Need::One),
            ],
        }
    }

    fn usage(self) -> String {
        let flags = self.flags().iter().map(|(name, form, need)| match need {
            Need::One => format!("--{name} {form}"),
            Need::Optional => format!("[--{name} {form}]"),
            Need::Many => format!("--{name} {form}..."),
            Need::Any => format!("[--{name} {form}...]"),
        });
        let flags: Vec<String> = flags.collect();
        format!("run probe {} {}", self.name(), flags.join(" "))
    }
}

/// A command line read against its command's flags: every name known, each given as often as it may be.
struct Line {
    command: Command,
    values: HashMap<&'static str, Vec<String>>,
}

impl Line {
    fn read(command: Command, arguments: &[String]) -> Result<Self, Stop> {
        let wrong = |reason: String| refused(reason, command.usage());
        let mut values: HashMap<&'static str, Vec<String>> = HashMap::new();
        let mut words = arguments.iter();
        while let Some(word) = words.next() {
            let Some(name) = word.strip_prefix("--") else {
                return Err(wrong(format!("{word:?} is not a --flag")));
            };
            let Some((known, _, _)) = command.flags().iter().find(|(known, _, _)| *known == name)
            else {
                return Err(wrong(format!(
                    "--{name} is no flag of probe {}",
                    command.name()
                )));
            };
            let value = words
                .next()
                .ok_or_else(|| wrong(format!("--{name} has no value")))?;
            values.entry(known).or_default().push(value.clone());
        }
        for (name, _, need) in command.flags() {
            let given = values.get(name).map_or(0, Vec::len);
            match need {
                Need::One | Need::Many if given == 0 => {
                    return Err(wrong(format!("--{name} is missing")));
                }
                Need::One | Need::Optional if given > 1 => {
                    return Err(wrong(format!("--{name} is given {given} times")));
                }
                Need::One | Need::Optional | Need::Many | Need::Any => {}
            }
        }
        Ok(Self { command, values })
    }

    fn texts(&self, name: &str) -> &[String] {
        self.values.get(name).map_or(&[], Vec::as_slice)
    }

    fn text(&self, name: &str) -> Option<&str> {
        self.texts(name).first().map(String::as_str)
    }

    fn parse<T: FromStr>(&self, name: &str, text: &str) -> Result<T, Stop>
    where
        T::Err: std::fmt::Display,
    {
        let form = self
            .command
            .flags()
            .iter()
            .find(|(known, _, _)| *known == name)
            .map_or("", |(_, form, _)| form);
        text.parse().map_err(|error| {
            refused(
                format!("--{name} {text:?}: {error}"),
                format!("give --{name} as {form}"),
            )
        })
    }

    fn optional<T: FromStr>(&self, name: &str) -> Result<Option<T>, Stop>
    where
        T::Err: std::fmt::Display,
    {
        self.text(name)
            .map(|text| self.parse(name, text))
            .transpose()
    }

    fn required<T: FromStr>(&self, name: &str) -> Result<T, Stop>
    where
        T::Err: std::fmt::Display,
    {
        self.optional(name)?
            .ok_or_else(|| refused(format!("--{name} is missing"), self.command.usage()))
    }

    fn all<T: FromStr>(&self, name: &str) -> Result<Vec<T>, Stop>
    where
        T::Err: std::fmt::Display,
    {
        self.texts(name)
            .iter()
            .map(|text| self.parse(name, text))
            .collect()
    }

    fn seconds(&self, name: &str) -> Result<Duration, Stop> {
        let lifetime = Duration::from_secs(self.required(name)?);
        if lifetime.is_zero() || lifetime > MAX_SERVE {
            return Err(refused(
                format!("--{name} is {} s", lifetime.as_secs()),
                format!("give --{name} from 1 to {} s", MAX_SERVE.as_secs()),
            ));
        }
        Ok(lifetime)
    }
}

/// The line for a probe error, by its cause.
fn stop(error: &ProbeError) -> Stop {
    let reason = error.to_string();
    match error {
        ProbeError::Setting(_) | ProbeError::Unclassifiable(_) => failed(reason, DEFECT),
        ProbeError::Bind { .. } => failed(
            reason,
            "check that the box holds that address and that nothing else holds the port, then run it again",
        ),
        ProbeError::Random(_) => failed(reason, "run it again"),
        ProbeError::NotGlobal(_) => refused(reason, "give a global unicast address"),
        ProbeError::TooFewResponders { .. } => refused(reason, "add a --responder at another IP"),
        ProbeError::Unspecified(_) => refused(
            reason,
            "give --bind the stage's own address, the source of its route toward the responders",
        ),
        ProbeError::PortZero(_) => refused(reason, "give the port the address listens on"),
        ProbeError::Zoned(_) => refused(reason, "give the address without its %zone"),
        ProbeError::TooManyHops(_) => refused(
            reason,
            format!("give at most {MAX_FIRST_HOPS} --first-hops"),
        ),
        ProbeError::TooManyResponders => {
            refused(reason, "give at most two --responder and one --spare")
        }
        ProbeError::Family(_) => refused(reason, "give every address in --bind's family"),
        ProbeError::Interface { .. } => refused(
            reason,
            "give the interface the route toward the first responder leaves through",
        ),
        ProbeError::BadNonce => refused(reason, "give the nonce its dial_back_wanted line printed"),
    }
}

fn hops(line: &Line) -> Result<Vec<Option<IpAddr>>, Stop> {
    line.text("first-hops").map_or(Ok(Vec::new()), |text| {
        text.split(',')
            .map(|hop| match hop {
                "*" => Ok(None),
                hop => line.parse("first-hops", hop).map(Some),
            })
            .collect()
    })
}

fn read_key(path: &Path) -> Result<SecretKey, Stop> {
    let refuse = |detail: String| {
        refused(
            format!("the key file {} {detail}", path.display()),
            "give --key the file probe keygen made",
        )
    };
    let text = std::fs::read_to_string(path)
        .map_err(|error| refuse(format!("couldn't be read ({error})")))?;
    let digits = text.trim();
    if text.len() > KEY_FILE_BYTES || digits.len() != 64 {
        return Err(refuse("is not a node key".to_owned()));
    }
    let mut bytes = [0_u8; 32];
    for (byte, pair) in bytes.iter_mut().zip(digits.as_bytes().chunks(2)) {
        let pair = std::str::from_utf8(pair).map_err(|error| refuse(error.to_string()))?;
        *byte = u8::from_str_radix(pair, 16)
            .map_err(|error| refuse(format!("is not a node key ({error})")))?;
    }
    Ok(SecretKey::from_bytes(&bytes))
}

fn keygen(line: &Line) -> Result<(), Stop> {
    let path: PathBuf = line.required("out")?;
    let key = SecretKey::generate();
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .map_err(|error| {
            refused(
                format!("the key file {} couldn't be made ({error})", path.display()),
                "give --out a new file's path in a directory you can write",
            )
        })?;
    let written = writeln!(file, "{}", probe::hex(&key.to_bytes())).and_then(|()| file.sync_all());
    if let Err(error) = written {
        drop(file);
        // why: a key file cut short is no key, and removing it lets the next keygen make the file again
        let action = match std::fs::remove_file(&path) {
            Ok(()) => "free space on its disk, then run keygen again".to_owned(),
            Err(removing) => {
                format!("remove it ({removing}), free space on its disk, then run keygen again")
            }
        };
        return Err(failed(
            format!(
                "the key file {} couldn't be written ({error})",
                path.display()
            ),
            action,
        ));
    }
    emit(&json!({"event": "keyed", "id": key.public().to_string()}))
}

fn emit(line: &serde_json::Value) -> Result<(), Stop> {
    let mut out = io::stdout().lock();
    writeln!(out, "{line}")
        .and_then(|()| out.flush())
        .map_err(|error| {
            failed(
                format!("stdout couldn't be written ({error})"),
                "keep the ssh session that runs the probe open until it exits",
            )
        })
}

fn ready(id: EndpointId, bound: SocketAddr) -> serde_json::Value {
    json!({"event": "ready", "id": id.to_string(), "bound": bound.to_string()})
}

/// A responder's plan, read and checked before the runtime starts.
struct Serve {
    bind: SocketAddr,
    key: SecretKey,
    admitted: Vec<EndpointId>,
    lifetime: Duration,
}

fn plan_serve(line: &Line) -> Result<Serve, Stop> {
    Ok(Serve {
        bind: line.required("bind")?,
        key: read_key(&line.required::<PathBuf>("key")?)?,
        admitted: line.all("admit")?,
        lifetime: line.seconds("for-s")?,
    })
}

async fn serve(plan: Serve) -> Result<(), Stop> {
    let settings = PROBE_PRODUCTION;
    let (endpoint, bound) = probe::bind_responder(plan.bind, plan.key, &plan.admitted, &settings)
        .await
        .map_err(|error| stop(&error))?;
    let printed = emit(&ready(endpoint.id(), bound));
    if printed.is_ok() {
        // boundary: the responder lives only for the classify step, so its lifetime ending is its normal exit
        let _served = tokio::time::timeout(plan.lifetime, probe::serve(&endpoint, &settings)).await;
    }
    endpoint.close().await;
    printed
}

/// A probe run's config and the report's path, read and checked before the runtime starts; the interface's kind
/// comes from `/sys` here, outside async code.
fn plan_run(line: &Line) -> Result<(ProbeConfig, PathBuf), Stop> {
    let admitted: Vec<EndpointId> = line.all("admit")?;
    let serve_for = match (admitted.is_empty(), line.text("serve-for-s")) {
        (true, None) => Duration::ZERO,
        (false, Some(_)) => line.seconds("serve-for-s")?,
        (true, Some(_)) | (false, None) => {
            return Err(refused(
                "--admit and --serve-for-s go together",
                "give both, or neither when no other candidate probes against this box",
            ));
        }
    };
    let interface: String = line.required("egress-interface")?;
    let kind = interface_kind(Path::new(SYSFS_NET), &interface).map_err(|error| stop(&error))?;
    let config = ProbeConfig {
        bind: line.required("bind")?,
        key: read_key(&line.required::<PathBuf>("key")?)?,
        responders: line.all::<Target>("responder")?,
        spare: line.optional("spare")?,
        listed: line.optional("listed")?,
        egress_interface: EgressInterface {
            name: interface,
            kind,
        },
        first_hops: hops(line)?,
        admitted,
        serve_for,
        settings: PROBE_PRODUCTION,
    };
    Ok((config, line.required("out")?))
}

async fn run(config: &ProbeConfig, out: &Path) -> Result<(), Stop> {
    let mut printed = Ok(());
    let (report, serving) = probe::run(config, |event| {
        let line = match event {
            ProbeEvent::Ready { id, bound } => ready(id, bound),
            ProbeEvent::DialBackWanted(wanted) => json!({
                "event": "dial_back_wanted",
                "target": wanted.target.to_string(),
                "id": wanted.id.to_string(),
                "nonce": wanted.nonce,
            }),
        };
        if printed.is_ok() {
            printed = emit(&line);
        }
    })
    .await
    .map_err(|error| stop(&error))?;
    let written = printed.and_then(|()| write_report(out, &report));
    serving.finish().await;
    written
}

/// Write the report once it passes its own contract, which the decoder checks as placement will.
fn write_report(out: &Path, report: &ProbeReport) -> Result<(), Stop> {
    let bytes = encode_probe_report(report)
        .and_then(|bytes| decode_probe_report(&bytes).map(|_| bytes))
        .map_err(|error| {
            failed(
                format!("the report fails its own contract ({error})"),
                DEFECT,
            )
        })?;
    std::fs::write(out, bytes).map_err(|error| {
        failed(
            format!("the report {} couldn't be written ({error})", out.display()),
            "give --out a path in a directory you can write, with space on its disk",
        )
    })?;
    emit(&json!({"event": "classified", "report": out.display().to_string()}))
}

async fn dial_back(line: &Line) -> Result<(), Stop> {
    let target: SocketAddr = line.required("target")?;
    let expected: EndpointId = line.required("expect")?;
    let nonce: String = line.required("nonce")?;
    let reached = probe::dial_back(target, expected, &nonce, &PROBE_PRODUCTION)
        .await
        .map_err(|error| stop(&error))?;
    emit(&json!({"event": "dial_back", "target": target.to_string(), "reached": reached}))
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let commands = "run probe keygen, serve, run or dial-back";
    let Some((name, rest)) = arguments.split_first() else {
        return finish(Err(refused("no command", commands)));
    };
    let Some(command) = Command::ALL
        .into_iter()
        .find(|command| command.name() == name)
    else {
        return finish(Err(refused(
            format!("{name:?} is no probe command"),
            commands,
        )));
    };
    let line = match Line::read(command, rest) {
        Ok(line) => line,
        Err(stopped) => return finish(Err(stopped)),
    };
    finish(match command {
        Command::Keygen => keygen(&line),
        Command::Serve => plan_serve(&line).and_then(|plan| on_runtime(serve(plan))),
        Command::Run => plan_run(&line).and_then(|(config, out)| on_runtime(run(&config, &out))),
        Command::DialBack => on_runtime(dial_back(&line)),
    })
}

/// Run `future` to its end on a runtime of its own; keygen, which needs none, never starts one.
fn on_runtime(future: impl Future<Output = Result<(), Stop>>) -> Result<(), Stop> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| {
            failed(
                format!("the async runtime didn't start ({error})"),
                "run it again",
            )
        })?
        .block_on(future)
}

fn finish(done: Result<(), Stop>) -> ExitCode {
    let Err(Stop(line)) = done else {
        return ExitCode::SUCCESS;
    };
    let mut error = io::stderr().lock();
    let written = writeln!(error, "{line}");
    // why: the process edge; a line stderr can't take has nowhere else to go, and the exit code still says why
    drop(written);
    ExitCode::from(2)
}
