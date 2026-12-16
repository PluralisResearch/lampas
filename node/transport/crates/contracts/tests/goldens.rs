//! The Rust decoders are checked against the committed golden corpus
//! (`contracts/goldens/corpus.json`). Every valid manifest, round record and probe report decodes
//! and re-encodes to its exact bytes, and every malformed one is refused with the code the Python
//! package gives. The frame cases are replayed by `pluralis-frame`'s own test.

#![expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]

use std::fs;
use std::path::PathBuf;

use pluralis_contracts::Error;
use pluralis_contracts::manifest::{decode_manifest, encode_manifest};
use pluralis_contracts::probe_report::{decode_probe_report, encode_probe_report};
use pluralis_contracts::round_record::{decode_round_record, encode_round_record};
use serde::Deserialize;

#[derive(Deserialize)]
struct Corpus {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    contract: String,
    file: String,
    expect: String,
}

fn goldens() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../contracts/goldens")
}

/// The documents this crate decodes; frames are `pluralis-frame`'s.
const CONTRACTS: [&str; 3] = ["manifest", "round-record", "probe-report"];

fn replay(contract: &str, data: &[u8]) -> Result<Vec<u8>, Error> {
    match contract {
        "manifest" => decode_manifest(data).and_then(|manifest| encode_manifest(&manifest)),
        "round-record" => decode_round_record(data).and_then(|record| encode_round_record(&record)),
        _ => decode_probe_report(data).and_then(|report| encode_probe_report(&report)),
    }
}

#[test]
fn golden_4__documents_decode_as_the_python_package_decodes_them() {
    let corpus: Corpus =
        serde_json::from_slice(&fs::read(goldens().join("corpus.json")).unwrap()).unwrap();
    let mut failures = Vec::new();
    let mut checked = [0_usize; CONTRACTS.len()];
    for case in &corpus.cases {
        let Some(index) = CONTRACTS.iter().position(|name| *name == case.contract) else {
            continue;
        };
        let data = fs::read(goldens().join(&case.file)).unwrap();
        match (case.expect.as_str(), replay(&case.contract, &data)) {
            ("valid", Ok(bytes)) if bytes == data => {}
            (expected, Err(error)) if error.code() == expected => {}
            (expected, outcome) => {
                failures.push(format!("{}: expected {expected}, got {outcome:?}", case.id));
            }
        }
        checked[index] += 1;
    }
    assert!(failures.is_empty(), "{failures:#?}");
    // why: a corpus that lost a contract's cases, or a filter that stopped matching its name, checks nothing for it
    assert!(
        checked.iter().all(|count| *count > 40),
        "too few cases of {CONTRACTS:?}: {checked:?}"
    );
}
