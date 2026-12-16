//! The two classes that export Rust memory through Python's buffer protocol, without a copy, are a
//! received frame (read-only) and a send buffer (writable until it is sent).
//!
//! A view's `obj` holds a reference to the exporting object, so a held `memoryview` keeps the
//! object, and with it the Rust buffer, alive. A received frame's buffer and its credit return only
//! after the frame object and every view of it are gone. A send buffer counts its exported views
//! and refuses to be sent while any is held, so Python can never write bytes the transport is
//! sending. The count and the buffer share one lock, so an export registers its view, and a send
//! takes the buffer, each in one critical section, in either order and with or without the GIL. The
//! module still declares that it needs the GIL (`gil_used = true`), so a free-threaded interpreter
//! re-enables it on import.
#![expect(
    unsafe_code,
    reason = "the buffer protocol hands Python a raw pointer into a Rust buffer; each block is one call with its SAFETY"
)]

use std::ffi::{c_int, c_void};
use std::sync::{Mutex, MutexGuard, PoisonError};

use pluralis_transport::{Priority, ReceivedFrame as Frame, SendBuffer as Buffer};
use pyo3::exceptions::PyBufferError;
use pyo3::ffi;
use pyo3::prelude::*;

use crate::errors::TransportError;
use crate::priority_name;

/// A received frame is the whole frame v1 message, read-only through the buffer protocol.
#[pyclass(frozen, module = "pluralis.transport._bridge")]
pub(crate) struct ReceivedFrame {
    frame: Frame,
}

impl ReceivedFrame {
    pub(crate) const fn new(frame: Frame) -> Self {
        Self { frame }
    }
}

#[pymethods]
impl ReceivedFrame {
    /// The priority it arrived on, `decode` or `prefill`.
    #[getter]
    fn priority(&self) -> &'static str {
        priority_name(self.frame.priority())
    }

    /// The incarnation of the link it arrived on.
    #[getter]
    fn incarnation(&self) -> u64 {
        self.frame.incarnation().0
    }

    /// The address of the receive buffer, which every view of this frame exports, and the start of one of its link's
    /// buffer regions.
    #[getter]
    fn buffer_address(&self) -> usize {
        self.frame.address()
    }

    fn __len__(&self) -> usize {
        self.frame.bytes().len()
    }

    /// Export the frame's bytes read-only, without a copy.
    unsafe fn __getbuffer__(
        slf: &Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let bytes = slf.get().frame.bytes();
        let length = ffi::Py_ssize_t::try_from(bytes.len()).map_err(|error| {
            PyBufferError::new_err(format!("a frame of {} bytes: {error}", bytes.len()))
        })?;
        let pointer = bytes.as_ptr().cast_mut().cast::<c_void>();
        // SAFETY: `view` is the writable Py_buffer CPython passed to this slot; `pointer` and `length` describe the
        // frame's buffer, which the frozen object never changes and which lives as long as the object, and the view
        // holds a reference to the object (`obj`), which PyBuffer_FillInfo sets; readonly = 1 refuses a writable
        // request with BufferError
        let filled =
            unsafe { ffi::PyBuffer_FillInfo(view, slf.as_ptr(), pointer, length, 1, flags) };
        if filled == 0 {
            Ok(())
        } else {
            Err(PyErr::fetch(slf.py()))
        }
    }
}

/// A send buffer is writable through the buffer protocol until it is sent.
#[pyclass(frozen, module = "pluralis.transport._bridge")]
pub(crate) struct SendBuffer {
    slot: Mutex<Slot>,
    priority: Priority,
    length: usize,
    address: usize,
}

/// The buffer until it is sent, and how many views of it Python holds, under one lock.
struct Slot {
    buffer: Option<Buffer>,
    views: usize,
}

impl SendBuffer {
    pub(crate) fn new(buffer: Buffer) -> Self {
        Self {
            priority: buffer.priority(),
            length: buffer.bytes().len(),
            address: buffer.address(),
            slot: Mutex::new(Slot {
                buffer: Some(buffer),
                views: 0,
            }),
        }
    }

    /// Taking the buffer for sending is refused while a view is held, or once it was sent.
    pub(crate) fn take(&self) -> PyResult<Buffer> {
        let mut slot = self.slot();
        if slot.views > 0 {
            return Err(TransportError::new_err(format!(
                "the buffer is not ready to send: {} views of it are held; release them first",
                slot.views
            )));
        }
        slot.buffer
            .take()
            .ok_or_else(|| TransportError::new_err("the buffer was already sent"))
    }

    fn slot(&self) -> MutexGuard<'_, Slot> {
        // why: nothing panics while the slot is locked, so poisoning is unreachable; keep the buffer usable
        self.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[pymethods]
impl SendBuffer {
    /// The priority it was acquired for.
    #[getter]
    fn priority(&self) -> &'static str {
        priority_name(self.priority)
    }

    /// The address of the send buffer, which every view of it exports, and the start of one of its link's buffer
    /// regions.
    #[getter]
    fn buffer_address(&self) -> usize {
        self.address
    }

    fn __len__(&self) -> usize {
        self.length
    }

    /// Export the bytes writable, without a copy, while the buffer is not sent. The view is counted before the lock
    /// that `take` checks is released, so no send can come between the export and its count.
    unsafe fn __getbuffer__(
        slf: &Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let this = slf.get();
        let length = ffi::Py_ssize_t::try_from(this.length).map_err(|error| {
            PyBufferError::new_err(format!("a buffer of {} bytes: {error}", this.length))
        })?;
        let mut slot = this.slot();
        let Slot { buffer, views } = &mut *slot;
        let buffer = buffer.as_mut().ok_or_else(|| {
            PyBufferError::new_err("the buffer was sent; its bytes belong to the transport")
        })?;
        // why: the address comes from `Vec::as_mut_ptr` and creates no `&mut [u8]`, so the pointers earlier views
        // hold stay valid beside this one; a fresh mutable slice per export would invalidate them
        let pointer = buffer.as_mut_ptr().cast::<c_void>();
        // SAFETY: `view` is the writable Py_buffer CPython passed to this slot; `pointer` and `length` describe the
        // buffer's bytes, whose allocation does not move while the buffer stays in this object, and the export is
        // counted under the lock `take` checks before that lock is released, so the buffer cannot be sent while the
        // view lives; the view holds a reference to the object (`obj`); filling it calls no Python code, so holding
        // the lock across it cannot deadlock
        let filled =
            unsafe { ffi::PyBuffer_FillInfo(view, slf.as_ptr(), pointer, length, 0, flags) };
        if filled != 0 {
            return Err(PyErr::fetch(slf.py()));
        }
        *views = views.saturating_add(1);
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {
        let mut slot = self.slot();
        slot.views = slot.views.saturating_sub(1);
    }
}
