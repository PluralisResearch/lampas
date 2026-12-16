//! The fuzz lane's replay of the frame decoder's saved inputs runs on the pinned stable compiler.
//! It checks, over every file of the shared corpus, the property that the cargo fuzz target `frame`
//! (`node/transport/fuzz/`) checks under libFuzzer.

#![expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]

use std::fs;
use std::path::PathBuf;

use pluralis_frame::{decode_frame, encode_frame};

#[test]
fn fuzz_4__every_saved_input_decodes_or_is_refused_and_a_decoded_frame_reencodes_exactly() {
    let corpus =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../tests/fuzz/corpus/frame");
    let mut replayed = 0_usize;
    let mut decoded = 0_usize;
    for entry in fs::read_dir(&corpus).unwrap() {
        let path = entry.unwrap().path();
        let data = fs::read(&path).unwrap();
        if let Ok(frame) = decode_frame(&data) {
            let encoded = encode_frame(&frame.header, frame.payload);
            assert_eq!(
                encoded.as_deref(),
                Ok(data.as_slice()),
                "{}",
                path.display()
            );
            decoded += 1;
        }
        replayed += 1;
    }
    assert!(
        replayed >= 76,
        "only {replayed} saved inputs under {}",
        corpus.display()
    );
    assert!(
        decoded > 0,
        "no saved input decodes, so the round trip went unchecked"
    );
}
