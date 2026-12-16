//! The field checks every validator shares cover integer ranges, list lengths and the string
//! patterns of the Python types, written as character classes so a pattern cannot be fooled by a
//! trailing newline.

use crate::limits::SAFE_INTEGER_MAX;

/// A field-level fault names the field and why its value was refused.
pub type Fault = String;

/// Refuse `value` outside `[min, max]`.
pub(crate) fn range(field: &str, value: u64, min: u64, max: u64) -> Result<(), Fault> {
    if value < min || value > max {
        return Err(format!("{field}: {value} lies outside [{min}, {max}]"));
    }
    Ok(())
}

/// Refuse a counter outside `[1, 2^53 - 1]`; a zero counter is how an uninitialised fence admits everything.
pub(crate) fn counter(field: &str, value: u64) -> Result<(), Fault> {
    range(field, value, 1, SAFE_INTEGER_MAX)
}

/// Refuse a position outside `[0, 2^53 - 1]`.
pub(crate) fn position(field: &str, value: u64) -> Result<(), Fault> {
    range(field, value, 0, SAFE_INTEGER_MAX)
}

/// Refuse a list whose length lies outside `[min, max]`.
pub(crate) fn length(field: &str, len: usize, min: u64, max: u64) -> Result<(), Fault> {
    let len = u64::try_from(len).map_err(|error| format!("{field}: {error}"))?;
    if len < min || len > max {
        return Err(format!("{field}: {len} items lie outside [{min}, {max}]"));
    }
    Ok(())
}

/// Refuse a string that is not `first` then `rest` characters, `min` to `max` characters long in all.
pub(crate) fn chars(
    field: &str,
    value: &str,
    (min, max): (usize, usize),
    first: fn(char) -> bool,
    rest: fn(char) -> bool,
) -> Result<(), Fault> {
    let mut characters = value.chars();
    let well_formed = characters.next().is_some_and(first) && characters.all(rest);
    let count = value.chars().count();
    if !well_formed || count < min || count > max {
        return Err(format!("{field}: {value:?} does not match its pattern"));
    }
    Ok(())
}

/// An opaque name is 1 to 64 ASCII letters, digits, underscores or hyphens
/// (`^[A-Za-z0-9_-]{1,64}$`).
pub(crate) fn identifier(field: &str, value: &str) -> Result<(), Fault> {
    chars(field, value, (1, 64), identifier_char, identifier_char)
}

/// A lowercase hex digit, the characters of an endpoint id (`^[0-9a-f]{64}$`).
pub(crate) const fn lower_hex(character: char) -> bool {
    character.is_ascii_digit() || matches!(character, 'a'..='f')
}

const fn identifier_char(character: char) -> bool {
    character.is_ascii_alphanumeric() || character == '_' || character == '-'
}
