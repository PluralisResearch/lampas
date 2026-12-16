//! The one tokio runtime the bridge owns, and the one place a Python thread waits on it, with the GIL released.

use std::future::Future;
use std::sync::LazyLock;
use std::time::Duration;

use pluralis_transport::Error;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tokio::runtime::Runtime;

use crate::errors::to_python;

/// Worker threads of the bridge's runtime.
// why: a stage holds one inbound and one outbound link, whose tasks wait on sockets, not on the CPU; two workers keep
// a frame's handling off one busy thread while the GPU worker and the asyncio loop keep the remaining cores
const WORKER_THREADS: usize = 2;

static RUNTIME: LazyLock<Result<Runtime, String>> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(WORKER_THREADS)
        .thread_name("pluralis-transport")
        .enable_all()
        .build()
        .map_err(|error| format!("the transport's runtime did not start: {error}"))
});

/// The bridge's runtime.
pub(crate) fn runtime() -> PyResult<&'static Runtime> {
    RUNTIME
        .as_ref()
        .map_err(|error| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(error.clone()))
}

/// A Python timeout in seconds as a duration, refusing a negative, infinite or missing number.
pub(crate) fn seconds(timeout_s: f64) -> PyResult<Duration> {
    Duration::try_from_secs_f64(timeout_s).map_err(|error| {
        PyValueError::new_err(format!("timeout_s={timeout_s} is not a duration: {error}"))
    })
}

/// Run `future` on the bridge's runtime with the GIL released, for at most `timeout`.
pub(crate) fn block<T, F>(py: Python<'_>, timeout: Option<Duration>, future: F) -> PyResult<T>
where
    T: Send,
    F: Future<Output = Result<T, Error>> + Send,
{
    waited(py, timeout, future)?.map_err(|error| to_python(&error))
}

/// Run `future` as [`block`] does and hand back the transport's own error, for a caller that adds what only it knows
/// to the Python exception, such as the direction of a refused link.
pub(crate) fn waited<T, F>(
    py: Python<'_>,
    timeout: Option<Duration>,
    future: F,
) -> PyResult<Result<T, Error>>
where
    T: Send,
    F: Future<Output = Result<T, Error>> + Send,
{
    let runtime = runtime()?;
    Ok(py.detach(|| {
        runtime.block_on(async {
            match timeout {
                Some(limit) => tokio::time::timeout(limit, future)
                    .await
                    .unwrap_or(Err(Error::Timeout)),
                None => future.await,
            }
        })
    }))
}
