//! The link protocol is checked against its committed golden bytes (`tests/goldens/`). Each hello
//! and the credit grant decode to the fields the layout in `wire.rs` documents and re-encode to
//! exactly the committed bytes. A change of a field's width, order or byte order fails here, before
//! it meets a peer that still writes the committed layout. The files were written from the
//! documented layout with Python's `struct` module, not by the encoder under test, and no Python
//! part reads a hello, so Rust alone decodes them.

#![expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]

use std::fs;
use std::path::PathBuf;

use pluralis_transport::wire::{CREDIT_LEN, HELLO_LEN, Hello, decode_credit, encode_credit};
use pluralis_transport::{Incarnation, LinkId, Priority};

fn goldens() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/goldens")
}

#[test]
fn wire_4__each_hello_decodes_from_and_reencodes_to_its_committed_bytes() {
    let cases = [
        (
            "hello-decode.bin",
            Hello {
                priority: Priority::Decode,
                incarnation: Incarnation(0x0102_0304_0506_0708),
                link: LinkId(0x1112_1314_1516_1718),
            },
        ),
        (
            "hello-prefill.bin",
            Hello {
                priority: Priority::Prefill,
                incarnation: Incarnation(1),
                link: LinkId(0xFEDC_BA98_7654_3210),
            },
        ),
    ];
    for (name, expected) in cases {
        let bytes: [u8; HELLO_LEN] = fs::read(goldens().join(name)).unwrap().try_into().unwrap();
        assert_eq!(Hello::decode(bytes), Ok(expected), "{name}");
        assert_eq!(expected.encode(), bytes, "{name}");
    }
}

#[test]
fn wire_4__the_credit_grant_decodes_from_and_reencodes_to_its_committed_bytes() {
    let bytes: [u8; CREDIT_LEN] = fs::read(goldens().join("credit.bin"))
        .unwrap()
        .try_into()
        .unwrap();
    assert_eq!(decode_credit(bytes), 0x0001_0010);
    assert_eq!(encode_credit(0x0001_0010), bytes);
}
