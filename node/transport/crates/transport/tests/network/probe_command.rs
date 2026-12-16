//! The `probe` command's line: what it refuses before it touches the network, and the key file keygen makes.

use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Output};

/// A directory of its own under the temp dir, removed when the test ends, an assertion's panic included.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // why: a directory left behind under the temp dir harms nothing, and a drop has nowhere to report to
        let _removed = std::fs::remove_dir_all(&self.0);
    }
}

fn probe(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_probe"))
        .args(arguments)
        .output()
        .unwrap()
}

/// The one line a stopped command wrote to stderr, after checking it exited with code 2 and wrote nothing to stdout.
fn stopped(output: &Output) -> String {
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    String::from_utf8(output.stderr.clone()).unwrap()
}

/// keygen makes a new key file of mode 0600 holding 64 hex digits and prints the key's id, and refuses a path where a
/// file already is, so it never replaces a box's key. Every command refuses, by name and with its usage, a flag it
/// doesn't take, a required flag left out, and `--admit` without `--serve-for-s`, before it binds anything. A key file
/// any other user can read, a key replaced, or a mistyped flag ignored fails it.
#[test]
fn netclass_8__the_command_line_refuses_what_it_does_not_take() {
    let scratch = Scratch::new("probe-command");
    let key = scratch.0.join("node.key");
    let key_path = key.to_str().unwrap();
    let made = probe(&["keygen", "--out", key_path]);
    assert!(made.status.success(), "{made:?}");
    let line = String::from_utf8(made.stdout).unwrap();
    assert!(line.starts_with(r#"{"event":"keyed","id":""#), "{line}");
    let text = std::fs::read_to_string(&key).unwrap();
    assert_eq!(text.len(), 65);
    assert!(
        text.trim_end()
            .bytes()
            .all(|digit| digit.is_ascii_hexdigit())
    );
    let permissions = std::fs::metadata(&key).unwrap().permissions().mode();
    assert_eq!(permissions & 0o777, 0o600);
    let again = stopped(&probe(&["keygen", "--out", key_path]));
    assert!(again.starts_with("refused: the key file"), "{again}");
    assert_eq!(
        std::fs::read_to_string(&key).unwrap(),
        text,
        "the key was replaced"
    );

    let id = line
        .trim_end()
        .trim_start_matches(r#"{"event":"keyed","id":""#)
        .trim_end_matches(r#""}"#)
        .to_owned();
    let responder = format!("{id}@127.0.0.1:4433");
    let run = |extra: &[&str]| {
        let mut arguments = vec![
            "run",
            "--bind",
            "127.0.0.1:7000",
            "--key",
            key_path,
            "--responder",
            &responder,
            "--egress-interface",
            "lo",
            "--out",
            "report.json",
        ];
        arguments.extend_from_slice(extra);
        stopped(&probe(&arguments))
    };
    let cases: Vec<(&str, String, &str)> = vec![
        (
            "a mistyped flag",
            run(&["--listd", "11.0.0.3:41000"]),
            "refused: --listd is no flag of probe run; run probe run --bind <ip:port>",
        ),
        (
            "--admit without --serve-for-s",
            run(&["--admit", &id]),
            "refused: --admit and --serve-for-s go together;",
        ),
        (
            "serve with no --admit",
            stopped(&probe(&[
                "serve",
                "--bind",
                "127.0.0.1:7000",
                "--key",
                key_path,
                "--for-s",
                "5",
            ])),
            "refused: --admit is missing; run probe serve",
        ),
        (
            "no command",
            stopped(&probe(&[])),
            "refused: no command; run probe keygen, serve, run or dial-back",
        ),
        (
            "an unknown command",
            stopped(&probe(&["classify"])),
            "refused: \"classify\" is no probe command;",
        ),
    ];
    for (name, line, start) in cases {
        assert!(line.starts_with(start), "{name}: {line}");
    }
}
