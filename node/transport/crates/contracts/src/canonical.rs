//! The canonical form of every contract is RFC 8785, the same bytes the Python package's msgspec
//! encoder emits.
//!
//! A value is turned into a JSON tree and written with every object's keys sorted by UTF-16 code units, no
//! whitespace, integers as plain decimals and strings escaped as RFC 8785 escapes them. The writer sorts the keys
//! itself rather than trusting the tree's map order, which a crate feature elsewhere in the graph could change. The
//! contracts hold integers only, never a float.
//!
//! A decoder accepts only canonical bytes. It decodes into the typed value (serde refuses a syntax
//! error, a missing, unknown or duplicate field and a wrong type), checks every field's range and
//! pattern, re-encodes the value and compares. What a signature or a digest covers is then the one
//! encoding of the value. A verifier still takes the bytes as received.

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::Error;
use crate::checks::Fault;

/// The field-level checks of a contract type: ranges, lengths and patterns, the Rust side of the Python type's
/// msgspec constraints.
pub trait Validate {
    /// Every field's fault, or none.
    ///
    /// # Errors
    ///
    /// The first field outside its range, length or pattern, named.
    fn validate(&self) -> Result<(), Fault>;
}

/// The canonical bytes of a contract value.
///
/// # Errors
///
/// serde's error when the value cannot become a JSON tree; the contract types always can.
pub fn to_canonical<T: Serialize>(value: &T) -> Result<Vec<u8>, serde_json::Error> {
    Ok(write_canonical(&serde_json::to_value(value)?))
}

/// The canonical bytes of a JSON tree.
#[must_use]
pub fn write_canonical(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    write_value(value, &mut out);
    out
}

/// Decode `data` into `T`, refusing with `refuse` anything that is not the canonical encoding of a
/// valid value. That covers a document over `max_bytes`, a schema fault, a field out of range, or
/// bytes that differ from their re-encoding.
///
/// # Errors
///
/// `refuse` applied to a detail naming the fault.
pub fn decode_canonical<T>(
    data: &[u8],
    refuse: fn(String) -> Error,
    max_bytes: u64,
) -> Result<T, Error>
where
    T: DeserializeOwned + Serialize + Validate,
{
    let size = u64::try_from(data.len()).map_err(|error| refuse(error.to_string()))?;
    if size > max_bytes {
        return Err(refuse(format!(
            "{size} bytes exceed the bound of {max_bytes}"
        )));
    }
    let value: T = serde_json::from_slice(data).map_err(|error| refuse(error.to_string()))?;
    value.validate().map_err(refuse)?;
    let canonical = to_canonical(&value).map_err(|error| refuse(error.to_string()))?;
    // why: one value has one accepted encoding, so serde and msgspec, which meet a duplicate key or an unknown
    // field in different places, accept exactly the same bytes
    if canonical != data {
        return Err(refuse(
            "the bytes are not the canonical encoding of their value".to_owned(),
        ));
    }
    Ok(value)
}

fn write_value(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Null => out.extend_from_slice(b"null"),
        Value::Bool(true) => out.extend_from_slice(b"true"),
        Value::Bool(false) => out.extend_from_slice(b"false"),
        Value::Number(number) => out.extend_from_slice(number.to_string().as_bytes()),
        Value::String(text) => write_string(text, out),
        Value::Array(items) => {
            out.push(b'[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(b',');
                }
                write_value(item, out);
            }
            out.push(b']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|(left, _), (right, _)| left.encode_utf16().cmp(right.encode_utf16()));
            out.push(b'{');
            for (index, (key, item)) in entries.into_iter().enumerate() {
                if index > 0 {
                    out.push(b',');
                }
                write_string(key, out);
                out.push(b':');
                write_value(item, out);
            }
            out.push(b'}');
        }
    }
}

/// RFC 8785 section 3.2.2.2 says to escape the quote, the backslash and the control characters (the
/// five with a short form, and the rest as lowercase `\u00xx`), and to write every other character
/// as its UTF-8 bytes.
fn write_string(text: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for character in text.chars() {
        match character {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\x08' => out.extend_from_slice(b"\\b"),
            '\x0c' => out.extend_from_slice(b"\\f"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            control if control < ' ' => {
                out.extend_from_slice(format!("\\u{:04x}", u32::from(control)).as_bytes());
            }
            other => {
                let mut buffer = [0_u8; 4];
                out.extend_from_slice(other.encode_utf8(&mut buffer).as_bytes());
            }
        }
    }
    out.push(b'"');
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use serde_json::{Map, Value};

    use super::write_canonical;

    fn character(code: u32) -> char {
        char::from_u32(code).unwrap()
    }

    #[test]
    fn canonical_3__the_rfc_string_example_encodes_to_the_rfc_bytes() {
        let value: String = [
            0x20ac, 0x24, 0x0f, 0x0a, 0x41, 0x27, 0x42, 0x22, 0x5c, 0x5c, 0x22, 0x2f,
        ]
        .into_iter()
        .map(character)
        .collect();
        let mut expected = String::from("\"");
        expected.push(character(0x20ac));
        expected.push_str("$\\u000f\\nA'B\\\"\\\\\\\\\\\"/\"");
        assert_eq!(
            write_canonical(&Value::String(value)),
            expected.into_bytes()
        );
    }

    #[test]
    fn canonical_3__keys_sort_by_utf16_code_units() {
        // why: RFC 8785 section 3.2.3's example, where the emoji's surrogate pair sorts before U+FB33 in UTF-16 order
        // although its code point is larger
        let keys = [0x20ac, 0x0d, 0xfb33, 0x31, 0x1f600, 0x80, 0xf6];
        let map: Map<String, Value> = keys
            .into_iter()
            .map(|code| (character(code).to_string(), Value::Null))
            .collect();
        let order: [u32; 7] = [0x0d, 0x31, 0x80, 0xf6, 0x20ac, 0x1f600, 0xfb33];
        let mut expected = String::from("{");
        for (index, code) in order.into_iter().enumerate() {
            if index > 0 {
                expected.push(',');
            }
            let key = if code == 0x0d {
                "\\r".to_owned()
            } else {
                character(code).to_string()
            };
            expected.push('"');
            expected.push_str(&key);
            expected.push_str("\":null");
        }
        expected.push('}');
        assert_eq!(write_canonical(&Value::Object(map)), expected.into_bytes());
    }
}
