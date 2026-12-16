//! The transport's errors surface as Python exceptions. A timeout is Python's `TimeoutError`, a
//! setting outside its range is a `ValueError`, a link refused when it started is a
//! `LinkRefusedError` carrying its fault's code, its direction, its peer and its path record, a
//! dialled TLS peer that presented another key than its manifest entry's is a `WrongKeyError`
//! carrying the address and both keys, and every other refusal is a `TransportError` whose
//! message names the reason.

use pluralis_transport::Error;
use pluralis_transport::tls::hex;
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyTimeoutError, PyValueError};
use pyo3::prelude::*;

use crate::LinkPath;

create_exception!(
    _bridge,
    TransportError,
    PyException,
    "A transport call failed: the link closed, the frame was cancelled or refused, or a link could not open."
);

create_exception!(
    _bridge,
    LinkRefusedError,
    TransportError,
    "A link was refused when it started: `code` names the fault, `direction` is `outbound` from `open` and `inbound` \
    from `accept`, `peer` is the peer's endpoint id and `path` the start check's record, whose `remote` is the address \
    outside the set."
);

create_exception!(
    _bridge,
    WrongKeyError,
    TransportError,
    "A dialled TLS peer presented another key than its manifest entry names, so no byte of the link left: `address` \
    is where it was dialled, `expected` the manifest's key and `presented` the key it presented, each 64 lowercase \
    hex digits, `presented` None when what it presented was no Ed25519 key."
);

/// The Python exception for a transport error from `open` or `accept`, which names the direction of a refused link
/// and the keys of a wrong one.
pub(crate) fn link_error(py: Python<'_>, error: &Error, direction: &'static str) -> PyErr {
    if let Error::WrongKey {
        address,
        presented,
        expected,
    } = error
    {
        return wrong_key(py, error, address, presented.as_ref(), expected);
    }
    let Error::LinkRefused { fault, peer, path } = error else {
        return to_python(error);
    };
    let refused = LinkRefusedError::new_err(error.to_string());
    let value = refused.value(py);
    let described = value
        .setattr("code", fault.code())
        .and_then(|()| value.setattr("direction", direction))
        .and_then(|()| value.setattr("peer", peer.to_string()))
        .and_then(|()| value.setattr("path", LinkPath::of(path)));
    // invariant: a fresh exception takes any attribute and each value converts, so the error is never returned
    match described {
        Ok(()) => refused,
        Err(failed) => failed,
    }
}

/// A `WrongKeyError` naming where the peer was dialled and both keys.
fn wrong_key(
    py: Python<'_>,
    error: &Error,
    address: &std::net::SocketAddr,
    presented: Option<&[u8; 32]>,
    expected: &[u8; 32],
) -> PyErr {
    let wrong = WrongKeyError::new_err(error.to_string());
    let value = wrong.value(py);
    let described = value
        .setattr("address", address.to_string())
        .and_then(|()| value.setattr("expected", hex(expected)))
        .and_then(|()| value.setattr("presented", presented.map(hex)));
    // invariant: a fresh exception takes any attribute and each value converts, so the error is never returned
    match described {
        Ok(()) => wrong,
        Err(failed) => failed,
    }
}

/// The Python exception for a transport error.
pub(crate) fn to_python(error: &Error) -> PyErr {
    match error {
        Error::Timeout => PyTimeoutError::new_err(error.to_string()),
        Error::Setting { .. } => PyValueError::new_err(error.to_string()),
        Error::LinkRefused { .. } => LinkRefusedError::new_err(error.to_string()),
        Error::WrongKey { .. } => WrongKeyError::new_err(error.to_string()),
        Error::Closed(_)
        | Error::StaleIncarnation { .. }
        | Error::FrameTooLarge { .. }
        | Error::NotReady(_)
        | Error::Cancelled
        | Error::Connect(_)
        | Error::Listener(_) => TransportError::new_err(error.to_string()),
    }
}
