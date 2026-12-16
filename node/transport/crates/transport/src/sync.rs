//! The buffer pool's core uses the standard library's synchronisation primitives, or loom's when
//! the crate is built with `--cfg transport_loom` to explore every interleaving of its threads.

#[cfg(transport_loom)]
pub(crate) use loom::sync::{Arc, Mutex, MutexGuard};
#[cfg(not(transport_loom))]
pub(crate) use std::sync::{Mutex, MutexGuard};
