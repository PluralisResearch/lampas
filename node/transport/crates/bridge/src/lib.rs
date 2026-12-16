//! The Python view of the transport port, built by maturin as the extension module `pluralis.transport._bridge`.
//!
//! Python reaches the Rust transport through four classes. They are `Transport` (an endpoint of one
//! adapter), `Outbound` and `Inbound` (a link's two sides) and `SendTicket`. Two buffer classes
//! from the `ffi` module hand frames across without a copy. Every call that waits takes a timeout
//! in seconds and runs on the bridge's tokio runtime with the GIL released. The shape follows the
//! transport port (`open`, `accept`, `acquire_buffer`, `send`, `receive`, `cancel`, `credit`, `events`) and the
//! buffer-protocol classes of the `PyO3` guide. `DECODE_KEEP_WARM` is the production switch of a TLS link's
//! decode keep-warm, a `Setting` of its value and source, which a `tls` endpoint binds with unless its caller
//! sets it. It leaves out an asyncio interface, which belongs around these blocking calls once the engine's
//! loop needs one.

mod errors;
mod ffi;
mod runtime;

use std::net::SocketAddr;
use std::sync::{Arc, LazyLock};

use pluralis_transport::config::{Sourced, TlsSettings};
use pluralis_transport::memory::{MemoryEndpoint, MemoryNetwork};
use pluralis_transport::path::render;
use pluralis_transport::quic::{QuicAddress, QuicEndpoint};
use pluralis_transport::tcp::TcpEndpoint;
use pluralis_transport::tls::{TlsAddress, TlsEndpoint};
use pluralis_transport::{
    BufferRegion, CloseReason, Error, Inbound as RustInbound, KeepWarm, LinkPath as RustLinkPath,
    LinkState, Outbound as RustOutbound, PRODUCTION, Priority, QUIC_PRODUCTION,
    SendTicket as RustTicket, TLS_PRODUCTION, TicketId, TransportConfig, TransportPort,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::{LinkRefusedError, TransportError, WrongKeyError, link_error};
use crate::ffi::{ReceivedFrame, SendBuffer};
use crate::runtime::{block, seconds, waited};

/// The memory adapter's network for this process is where every memory endpoint of the process
/// meets the others.
static MEMORY: LazyLock<Arc<MemoryNetwork>> = LazyLock::new(MemoryNetwork::new);

/// The name Python uses for a priority.
pub(crate) const fn priority_name(priority: Priority) -> &'static str {
    match priority {
        Priority::Decode => "decode",
        Priority::Prefill => "prefill",
    }
}

fn priority(name: &str) -> PyResult<Priority> {
    match name {
        "decode" => Ok(Priority::Decode),
        "prefill" => Ok(Priority::Prefill),
        other => Err(PyValueError::new_err(format!(
            "priority {other:?} is neither 'decode' nor 'prefill'"
        ))),
    }
}

fn socket(text: &str) -> PyResult<SocketAddr> {
    text.parse().map_err(|error| {
        PyValueError::new_err(format!("{text:?} is not an IP address and port: {error}"))
    })
}

/// One adapter's endpoint.
enum Endpoint {
    Memory(Box<MemoryEndpoint>),
    Tcp(Box<TcpEndpoint>),
    Tls(Box<TlsEndpoint>),
    Quic(Box<QuicEndpoint>),
}

/// An endpoint of one adapter is chosen by the address it takes. `memory` takes a name, `tcp` takes
/// an IP address and port (port 0 takes a free one), and `tls` and `quic` take an interface's own
/// IP address and port: `tls` runs TCP inside TLS 1.3 at the production settings, its address
/// `<public key>@<ip:port>`, and `quic` runs Iroh, its address `<endpoint id>@<ip:port>`. A ring's
/// links run `tls`.
#[pyclass(frozen, module = "pluralis.transport._bridge")]
struct Transport {
    endpoint: Endpoint,
}

#[pymethods]
impl Transport {
    /// Bind an endpoint; `decode_window` and `prefill_window` narrow the production windows, in frames, and a window
    /// of 0 or above the production one is a `ValueError`. `decode_keep_warm` sets a `tls` endpoint's decode
    /// keep-warm, the production switch when None; on any other adapter, whose links never pad, True is a
    /// `ValueError`.
    #[new]
    #[pyo3(signature = (adapter, bind, *, decode_window=None, prefill_window=None, decode_keep_warm=None))]
    fn new(
        py: Python<'_>,
        adapter: &str,
        bind: &str,
        decode_window: Option<u32>,
        prefill_window: Option<u32>,
        decode_keep_warm: Option<bool>,
    ) -> PyResult<Self> {
        if decode_keep_warm == Some(true) && matches!(adapter, "memory" | "tcp" | "quic") {
            return Err(PyValueError::new_err(format!(
                "adapter {adapter:?} never pads a link's decode connection; decode_keep_warm=True takes 'tls'"
            )));
        }
        let config = narrowed(decode_window, prefill_window);
        let tls = keep_warm(decode_keep_warm);
        let endpoint = match adapter {
            "memory" => Endpoint::Memory(Box::new(
                MemoryEndpoint::bind(&MEMORY, bind, config)
                    .map_err(|error| errors::to_python(&error))?,
            )),
            "tcp" => {
                let address = socket(bind)?;
                Endpoint::Tcp(Box::new(block(
                    py,
                    None,
                    TcpEndpoint::bind(address, config),
                )?))
            }
            "tls" => {
                let address = socket(bind)?;
                let endpoint = block(py, None, TlsEndpoint::bind(address, config, tls))?;
                Endpoint::Tls(Box::new(endpoint))
            }
            "quic" => {
                let address = socket(bind)?;
                let endpoint = block(
                    py,
                    None,
                    QuicEndpoint::bind(address, config, QUIC_PRODUCTION),
                )?;
                Endpoint::Quic(Box::new(endpoint))
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "adapter {other:?} is not one of 'memory', 'tcp', 'tls' and 'quic'"
                )));
            }
        };
        Ok(Self { endpoint })
    }

    /// Whether the endpoint's links pad their decode connections while they idle: the switch a `tls` endpoint bound
    /// with, read from the endpoint, and False on every other adapter, whose links never pad.
    #[getter]
    fn decode_keep_warm(&self) -> bool {
        match &self.endpoint {
            Endpoint::Tls(endpoint) => endpoint.keep_warm().decode_keep_warm.value,
            Endpoint::Memory(_) | Endpoint::Tcp(_) | Endpoint::Quic(_) => false,
        }
    }

    /// The address a peer passes to `open`.
    #[getter]
    fn address(&self) -> String {
        match &self.endpoint {
            Endpoint::Memory(endpoint) => endpoint.local_address(),
            Endpoint::Tcp(endpoint) => endpoint.local_address().to_string(),
            Endpoint::Tls(endpoint) => endpoint.local_address().to_string(),
            Endpoint::Quic(endpoint) => endpoint.local_address().to_string(),
        }
    }

    /// The TLS acceptor's refusals since the endpoint bound, each a reason (`address_refused`, `unexpected_peer` or
    /// `handshake_failed`), a source IP (`None` for the entry that pools sources past the accept backlog's number) and
    /// a cumulative count; empty on every other adapter, which counts no refusal.
    fn refusals(&self) -> Vec<(&'static str, Option<String>, u64)> {
        let Endpoint::Tls(endpoint) = &self.endpoint else {
            return Vec::new();
        };
        endpoint
            .refusals()
            .iter()
            .map(|refusal| {
                (
                    refusal.reason.name(),
                    refusal.source.map(|source| source.to_string()),
                    refusal.count,
                )
            })
            .collect()
    }

    /// Expect links from `peer`. On `tls`, `peer` is `<public key>@<ip:port>`, and `accept` takes only links whose
    /// connections come from its IP and prove its key, refusing the rest before any frame. On `quic`, it is
    /// `<endpoint id>@<ip:port>[,...]`, and `accept` checks each link from its id against the addresses it names and
    /// refuses one that had a path to another IP with `LinkRefusedError`. A `memory` link has no network path, so there
    /// the call reads either form and checks nothing, which lets a ring's stage replay over memory links; `tcp` checks
    /// no peer and refuses the call with `ValueError`.
    fn expect(&self, peer: &str) -> PyResult<()> {
        let python = |error: Error| errors::to_python(&error);
        match &self.endpoint {
            Endpoint::Tls(endpoint) => endpoint
                .expect(&peer.parse::<TlsAddress>().map_err(python)?)
                .map_err(python),
            Endpoint::Quic(endpoint) => endpoint
                .expect(&peer.parse::<QuicAddress>().map_err(python)?)
                .map_err(python),
            Endpoint::Memory(_) => match peer.parse::<TlsAddress>() {
                Ok(_) => Ok(()),
                Err(tls) => peer
                    .parse::<QuicAddress>()
                    .map(drop)
                    .map_err(|_quic| python(tls)),
            },
            Endpoint::Tcp(_) => Err(PyValueError::new_err(
                "expect checks a link's peer against its manifest entry, which the tcp adapter doesn't check",
            )),
        }
    }

    /// Open a link to `peer` and return its sending side; on `quic`, a link that had a path to another IP than `peer`
    /// names is refused with `LinkRefusedError` before any byte is sent, and on `tls` a peer that presents another key
    /// than `peer` names with `WrongKeyError`.
    fn open(&self, py: Python<'_>, peer: &str, timeout_s: f64) -> PyResult<Outbound> {
        let limit = Some(seconds(timeout_s)?);
        let outbound = match &self.endpoint {
            Endpoint::Memory(endpoint) => {
                let peer = peer.to_owned();
                block(py, limit, async move { endpoint.open(&peer).await })?
            }
            Endpoint::Tcp(endpoint) => {
                let peer = socket(peer)?;
                block(py, limit, endpoint.open(&peer))?
            }
            Endpoint::Tls(endpoint) => {
                let peer: TlsAddress = peer.parse().map_err(|error| errors::to_python(&error))?;
                waited(py, limit, endpoint.open(&peer))?
                    .map_err(|error| link_error(py, &error, "outbound"))?
            }
            Endpoint::Quic(endpoint) => {
                let peer: QuicAddress = peer.parse().map_err(|error| errors::to_python(&error))?;
                waited(py, limit, endpoint.open(&peer))?
                    .map_err(|error| link_error(py, &error, "outbound"))?
            }
        };
        Ok(Outbound {
            outbound: Arc::new(outbound),
        })
    }

    /// Wait for the next link a peer opens and return its receiving side.
    fn accept(&self, py: Python<'_>, timeout_s: f64) -> PyResult<Inbound> {
        let limit = Some(seconds(timeout_s)?);
        let inbound = match &self.endpoint {
            Endpoint::Memory(endpoint) => block(py, limit, endpoint.accept())?,
            Endpoint::Tcp(endpoint) => block(py, limit, endpoint.accept())?,
            Endpoint::Tls(endpoint) => block(py, limit, endpoint.accept())?,
            Endpoint::Quic(endpoint) => waited(py, limit, endpoint.accept())?
                .map_err(|error| link_error(py, &error, "inbound"))?,
        };
        Ok(Inbound { inbound })
    }
}

/// Buffer regions as Python takes them, an address and a length each.
fn regions(regions: &[BufferRegion]) -> Vec<(usize, usize)> {
    regions
        .iter()
        .map(|region| (region.address, region.length))
        .collect()
}

/// Why a link closed, as its kind and its cause, or `None` while it is open; the error's text stays out of both.
fn closed_reason(state: &LinkState) -> Option<(&'static str, &'static str)> {
    match state {
        LinkState::Open => None,
        LinkState::Closed(reason) => Some(close_names(reason)),
    }
}

/// The names Python uses for a close's kind and its cause. A cause belongs to an I/O close, so every other kind's is
/// `none`.
const fn close_names(reason: &CloseReason) -> (&'static str, &'static str) {
    match reason {
        CloseReason::Local => ("local", "none"),
        CloseReason::Peer => ("peer", "none"),
        CloseReason::Protocol(_) => ("protocol", "none"),
        CloseReason::Io { cause, .. } => ("io", cause.name()),
    }
}

/// A checked link's path record as it reads when it is asked for: the bound address, the address the link started
/// on, the addresses its manifest entry allows (canonical, joined by commas), the address of the path its watchdog
/// closed it on, if any, and the admitted path openings and selections its watchdog read. Every address comes from the
/// transport's one renderer, an IP path as `ip:port`.
#[pyclass(frozen, get_all, module = "pluralis.transport._bridge")]
pub(crate) struct LinkPath {
    local: String,
    remote: String,
    allowed: String,
    left: Option<String>,
    opened: u32,
    selected: u32,
}

impl LinkPath {
    pub(crate) fn of(record: &RustLinkPath) -> Self {
        Self {
            local: record.local.to_string(),
            remote: render(&record.remote),
            allowed: record.allowed.to_string(),
            left: record.left().map(render),
            opened: record.opened(),
            selected: record.selected(),
        }
    }
}

/// The production settings with the caller's windows; the endpoint's bind refuses a window outside 1 to the
/// production window, so the override can only narrow it.
fn narrowed(decode_window: Option<u32>, prefill_window: Option<u32>) -> TransportConfig {
    let window = |value: Option<u32>, production: Sourced<u32>| {
        value.map_or(production, |value| Sourced {
            value,
            source: "the caller's narrowed window",
        })
    };
    TransportConfig {
        decode_window: window(decode_window, PRODUCTION.decode_window),
        prefill_window: window(prefill_window, PRODUCTION.prefill_window),
        ..PRODUCTION
    }
}

/// The production TLS settings with the decode keep-warm's switch set to `switch`, or unchanged when it's None.
const fn keep_warm(switch: Option<bool>) -> TlsSettings {
    let Some(value) = switch else {
        return TLS_PRODUCTION;
    };
    TlsSettings {
        keep_warm: KeepWarm {
            decode_keep_warm: Sourced {
                value,
                source: "the caller's switch",
            },
            ..TLS_PRODUCTION.keep_warm
        },
        ..TLS_PRODUCTION
    }
}

/// A production setting of the transport as Python reads it: its value and the source that sets it.
#[pyclass(frozen, module = "pluralis.transport._bridge")]
struct Setting {
    value: bool,
    source: &'static str,
}

#[pymethods]
impl Setting {
    /// The setting's value.
    #[getter]
    fn value(&self) -> bool {
        self.value
    }

    /// The document or measurement the value comes from.
    #[getter]
    fn source(&self) -> &'static str {
        self.source
    }
}

/// The sending side of a link.
#[pyclass(frozen, module = "pluralis.transport._bridge")]
struct Outbound {
    outbound: Arc<RustOutbound>,
}

#[pymethods]
impl Outbound {
    /// The link's incarnation.
    #[getter]
    fn incarnation(&self) -> u64 {
        self.outbound.incarnation().0
    }

    /// Wait for a free send buffer of `length` bytes for one whole frame v1 message. Its bytes are zeroed unless
    /// `zeroed` is false, which leaves them as an earlier frame left them, for a caller that writes every byte.
    #[pyo3(signature = (priority_name, length, timeout_s, *, zeroed=true))]
    fn acquire_buffer(
        &self,
        py: Python<'_>,
        priority_name: &str,
        length: usize,
        timeout_s: f64,
        zeroed: bool,
    ) -> PyResult<SendBuffer> {
        let priority = priority(priority_name)?;
        let limit = Some(seconds(timeout_s)?);
        let buffer = if zeroed {
            block(py, limit, self.outbound.acquire_buffer(priority, length))?
        } else {
            block(
                py,
                limit,
                self.outbound.acquire_unzeroed_buffer(priority, length),
            )?
        };
        Ok(SendBuffer::new(buffer))
    }

    /// Submit a filled buffer; refused while a view of it is held.
    fn send(&self, buffer: &Bound<'_, SendBuffer>) -> PyResult<SendTicket> {
        let buffer = buffer.get().take()?;
        let ticket = self
            .outbound
            .send(buffer)
            .map_err(|error| errors::to_python(&error))?;
        Ok(SendTicket {
            id: ticket.id(),
            waiter: tokio::sync::Mutex::new(ticket),
        })
    }

    /// Withdraw a frame that has not started on the wire; returns whether it was withdrawn. It reads the ticket's id
    /// and never its waiter, so it returns at once while another thread waits on the same ticket.
    fn cancel(&self, ticket: &Bound<'_, SendTicket>) -> PyResult<bool> {
        self.outbound
            .cancel(ticket.get().id)
            .map_err(|error| errors::to_python(&error))
    }

    /// `None` while the link is open, else why it closed: its kind and, for an I/O close, its cause.
    #[getter]
    fn closed(&self) -> Option<(&'static str, &'static str)> {
        closed_reason(&self.outbound.events().borrow())
    }

    /// The link's path record as it reads now; `None` for a link no check ran on, a memory or TCP link.
    #[getter]
    fn path(&self) -> Option<LinkPath> {
        self.outbound.path().map(LinkPath::of)
    }

    /// The credit state of a priority holds the receiver's limit, frames sent, frames queued and
    /// buffers out.
    fn credit(&self, priority_name: &str) -> PyResult<(u64, u64, usize, usize)> {
        let credit = self.outbound.credit(priority(priority_name)?);
        Ok((credit.limit, credit.sent, credit.queued, credit.buffers_out))
    }

    /// Every send buffer's address and length, decode's then prefill's, fixed while this object lives.
    fn buffer_regions(&self) -> Vec<(usize, usize)> {
        regions(&self.outbound.buffer_regions())
    }

    /// Close the link. Queued frames end with `TransportError`, and frames already started are
    /// finished first. Pass a `timeout_s` of at least 9 s, since at the production settings a close
    /// takes up to 6 s on TCP, as tested, and up to 9 s on QUIC by its bounds, untested. A shorter
    /// `timeout_s` raises `TimeoutError` while the close goes on, and dropping the link before it
    /// ends cuts what is still being written.
    fn close(&self, py: Python<'_>, timeout_s: f64) -> PyResult<()> {
        let limit = Some(seconds(timeout_s)?);
        block(py, limit, async {
            self.outbound.close().await;
            Ok::<(), Error>(())
        })
    }
}

/// The handle `send` returns holds the frame's id, which `cancel` reads, and the waiter, which
/// holds one wait at a time.
#[pyclass(frozen, module = "pluralis.transport._bridge")]
struct SendTicket {
    id: TicketId,
    waiter: tokio::sync::Mutex<RustTicket>,
}

#[pymethods]
impl SendTicket {
    /// Wait until the frame's bytes are written and its buffer is reusable. `TransportError` if it
    /// was cancelled or the link closed first. A timeout loses nothing. The next wait resumes.
    fn wait(&self, py: Python<'_>, timeout_s: f64) -> PyResult<()> {
        let limit = Some(seconds(timeout_s)?);
        block(py, limit, async {
            self.waiter.lock().await.written().await
        })
    }
}

/// The receiving side of a link.
#[pyclass(frozen, module = "pluralis.transport._bridge")]
struct Inbound {
    inbound: RustInbound,
}

#[pymethods]
impl Inbound {
    /// The link's incarnation.
    #[getter]
    fn incarnation(&self) -> u64 {
        self.inbound.incarnation().0
    }

    /// Who opened the link is, for `quic`, the dialling endpoint's id, and for `tls` its public key
    /// in hex, each authenticated by the handshake. For `tcp` it is the dialling socket's address,
    /// and for `memory` it is the dialling endpoint's name.
    #[getter]
    fn peer(&self) -> &str {
        self.inbound.peer()
    }

    /// `None` while the link is open, else why it closed: its kind and, for an I/O close, its cause.
    #[getter]
    fn closed(&self) -> Option<(&'static str, &'static str)> {
        closed_reason(&self.inbound.events().borrow())
    }

    /// The link's path record as it reads now; `None` for a link no check ran on: a memory or TCP link, or a QUIC
    /// link from an id nobody expects.
    #[getter]
    fn path(&self) -> Option<LinkPath> {
        self.inbound.path().map(LinkPath::of)
    }

    /// The next frame, decode before prefill; `TransportError` once the link is closed and no frame is left.
    fn receive(&self, py: Python<'_>, timeout_s: f64) -> PyResult<ReceivedFrame> {
        let limit = Some(seconds(timeout_s)?);
        let frame = block(py, limit, self.inbound.receive())?;
        Ok(ReceivedFrame::new(frame))
    }

    /// Receive buffers of a priority out of the pool are the frames still held by an object or a
    /// view, plus one being filled.
    fn buffers_out(&self, priority_name: &str) -> PyResult<usize> {
        Ok(self.inbound.buffers_out(priority(priority_name)?))
    }

    /// Every receive buffer's address and length, decode's then prefill's, fixed while this object lives.
    fn buffer_regions(&self) -> Vec<(usize, usize)> {
        regions(&self.inbound.buffer_regions())
    }

    /// Close the link; frames still held stay valid.
    fn close(&self, py: Python<'_>, timeout_s: f64) -> PyResult<()> {
        let limit = Some(seconds(timeout_s)?);
        block(py, limit, async {
            self.inbound.close().await;
            Ok::<(), Error>(())
        })
    }
}

/// The extension module. It declares that it needs the GIL, so a free-threaded interpreter re-enables the GIL when it
/// imports it; the send buffer's export rule holds without it too.
#[pymodule(gil_used = true)]
#[pyo3(name = "_bridge")]
fn bridge(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Transport>()?;
    module.add_class::<Outbound>()?;
    module.add_class::<Inbound>()?;
    module.add_class::<SendTicket>()?;
    module.add_class::<SendBuffer>()?;
    module.add_class::<ReceivedFrame>()?;
    module.add_class::<LinkPath>()?;
    module.add_class::<Setting>()?;
    let switch = TLS_PRODUCTION.keep_warm.decode_keep_warm;
    module.add(
        "DECODE_KEEP_WARM",
        Setting {
            value: switch.value,
            source: switch.source,
        },
    )?;
    module.add(
        "TLS_USER_TIMEOUT_S",
        TLS_PRODUCTION.user_timeout.value.as_secs_f64(),
    )?;
    module.add("TransportError", module.py().get_type::<TransportError>())?;
    module.add(
        "LinkRefusedError",
        module.py().get_type::<LinkRefusedError>(),
    )?;
    module.add("WrongKeyError", module.py().get_type::<WrongKeyError>())?;
    Ok(())
}
