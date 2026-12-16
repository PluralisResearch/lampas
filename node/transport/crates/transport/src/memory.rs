//! The memory adapter links endpoints of one process over in-process pipes, for tests.
//!
//! Each link is two `tokio::io::duplex` pipes, one per priority, so a frame goes through the same hello, credits,
//! egress owner and buffer lifetime as on a socket; only the bytes never leave the process. Endpoints find each other
//! by name in a [`MemoryNetwork`].

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use tokio::io::DuplexStream;
use tokio::sync::mpsc;

use crate::config::TransportConfig;
use crate::error::Error;
use crate::inbound::{Inbound, read_hellos};
use crate::link::{Stream, usize_from};
use crate::outbound::Outbound;
use crate::port::{Incarnation, TransportPort};

/// A link on its way to the accepting endpoint, its hellos read: the dialling endpoint's name, the link's incarnation,
/// and its decode and prefill far ends.
type Pending = (String, Incarnation, Stream, Stream);

/// The names under which memory endpoints accept links.
#[derive(Debug, Default)]
pub struct MemoryNetwork {
    listeners: Mutex<HashMap<String, mpsc::Sender<Pending>>>,
}

impl MemoryNetwork {
    /// An empty network.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn listeners(&self) -> std::sync::MutexGuard<'_, HashMap<String, mpsc::Sender<Pending>>> {
        // why: nothing panics while the map is locked, so poisoning is unreachable; see the pool's lock
        self.listeners
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// An endpoint of the memory adapter.
pub struct MemoryEndpoint {
    name: String,
    network: Arc<MemoryNetwork>,
    config: TransportConfig,
    incoming: tokio::sync::Mutex<mpsc::Receiver<Pending>>,
}

impl MemoryEndpoint {
    /// Accept links under `name` on `network`.
    ///
    /// # Errors
    ///
    /// [`Error::Setting`] for a setting outside its range, [`Error::Connect`] when another endpoint holds the name.
    pub fn bind(
        network: &Arc<MemoryNetwork>,
        name: &str,
        config: TransportConfig,
    ) -> Result<Self, Error> {
        config.validate()?;
        let (sender, incoming) = mpsc::channel(usize_from(config.accept_backlog.value));
        let mut listeners = network.listeners();
        if listeners.contains_key(name) {
            return Err(Error::Connect(format!(
                "another memory endpoint is named {name:?}"
            )));
        }
        listeners.insert(name.to_owned(), sender);
        Ok(Self {
            name: name.to_owned(),
            network: Arc::clone(network),
            config,
            incoming: tokio::sync::Mutex::new(incoming),
        })
    }
}

impl Drop for MemoryEndpoint {
    fn drop(&mut self) {
        self.network.listeners().remove(&self.name);
    }
}

fn stream(pipe: DuplexStream) -> Stream {
    let (reader, writer) = tokio::io::split(pipe);
    Stream {
        reader: Box::new(reader),
        writer: Box::new(writer),
    }
}

impl TransportPort for MemoryEndpoint {
    type Address = String;

    fn local_address(&self) -> String {
        self.name.clone()
    }

    async fn open(&self, peer: &String) -> Result<Outbound, Error> {
        let listener = self
            .network
            .listeners()
            .get(peer)
            .cloned()
            .ok_or_else(|| Error::Connect(format!("no memory endpoint is named {peer:?}")))?;
        let pipe = self.config.memory_pipe_bytes.value;
        let (decode_near, decode_far) = tokio::io::duplex(pipe);
        let (prefill_near, prefill_far) = tokio::io::duplex(pipe);
        // why: the link is queued with its hellos read, as a socket adapter's acceptor queues one, so `accept` waits on
        // its queue alone and an accept its caller's bound ends takes no link; they're read as they're written, since
        // a pipe may hold less than a hello
        let (outbound, hellos) = tokio::join!(
            Outbound::establish(
                self.config,
                Incarnation::next(),
                stream(decode_near),
                stream(prefill_near),
                None,
                None,
            ),
            read_hellos(self.config, stream(decode_far), stream(prefill_far)),
        );
        let outbound = outbound?;
        let (incarnation, decode, prefill) = hellos?;
        listener
            .send((self.name.clone(), incarnation, decode, prefill))
            .await
            .map_err(|_closed| {
                Error::Connect(format!("the memory endpoint {peer:?} stopped accepting"))
            })?;
        Ok(outbound)
    }

    async fn accept(&self) -> Result<Inbound, Error> {
        let (peer, incarnation, decode, prefill) =
            self.incoming.lock().await.recv().await.ok_or_else(|| {
                Error::Connect("the memory endpoint stopped accepting".to_owned())
            })?;
        Ok(Inbound::establish(
            self.config,
            peer,
            incarnation,
            (decode, prefill),
            None,
        ))
    }
}
