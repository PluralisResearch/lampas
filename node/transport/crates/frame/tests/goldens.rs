//! The Rust frame decoder is checked against the committed golden corpus
//! (`contracts/goldens/corpus.json`). Every valid frame decodes and re-encodes to its exact bytes,
//! and every malformed one is refused with the code the Python package gives.

#![expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]

use std::fs;
use std::path::PathBuf;

use pluralis_frame::{decode_frame, encode_frame};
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

#[test]
fn golden_4__frames_decode_as_the_python_package_decodes_them() {
    let corpus: Corpus =
        serde_json::from_slice(&fs::read(goldens().join("corpus.json")).unwrap()).unwrap();
    let mut failures = Vec::new();
    let mut checked = 0_usize;
    for case in corpus.cases.iter().filter(|case| case.contract == "frame") {
        let data = fs::read(goldens().join(&case.file)).unwrap();
        let outcome =
            decode_frame(&data).and_then(|frame| encode_frame(&frame.header, frame.payload));
        match (case.expect.as_str(), outcome) {
            ("valid", Ok(bytes)) if bytes == data => {}
            (expected, Err(error)) if error.code() == expected => {}
            (expected, outcome) => {
                failures.push(format!("{}: expected {expected}, got {outcome:?}", case.id));
            }
        }
        checked += 1;
    }
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(checked > 50, "only {checked} frame cases were found");
}
