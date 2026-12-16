//! The frame decoder under libFuzzer. Any bytes decode or are refused with a named error, never a
//! panic, and a decoded frame re-encodes to exactly its input, since the decoder accepts only the
//! canonical encoding.
//!
//! Run it from `node/transport/fuzz` with `cargo +nightly fuzz run frame
//! ../../../tests/fuzz/corpus/frame`. The corpus holds the seed inputs, and libFuzzer saves what
//! it finds there. `pluralis-frame`'s corpus test replays the same property over every saved input
//! on the stable compiler.
#![no_main]

use libfuzzer_sys::fuzz_target;
use pluralis_frame::{decode_frame, encode_frame};

fuzz_target!(|data: &[u8]| {
    if let Ok(frame) = decode_frame(data) {
        let encoded = encode_frame(&frame.header, frame.payload);
        assert_eq!(encoded.as_deref(), Ok(data), "a decoded frame re-encodes to other bytes");
    }
});
