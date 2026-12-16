//! The addresses an endpoint knows for a peer, read from Iroh's record of it, so a test can see which paths a link to
//! the peer uses beside the link's own path record.

use iroh::EndpointId;
use iroh::endpoint::TransportAddrUsage;

use super::QuicEndpoint;
use crate::path::render;

impl QuicEndpoint {
    /// Every address this endpoint knows for `peer`, in no fixed order, each marked active while an open path of a
    /// connection to the peer uses it; empty when Iroh holds no record of the peer. It is a snapshot taken when the
    /// call runs, so a path that opens and closes between two calls is never seen. A candidate that never answered and
    /// a path since abandoned both read as inactive, since Iroh reports them alike.
    pub async fn remote_paths(&self, peer: EndpointId) -> Vec<RemotePath> {
        let Some(info) = self.endpoint.remote_info(peer).await else {
            return Vec::new();
        };
        info.into_addrs()
            .map(|known| RemotePath {
                address: render(known.addr()),
                active: matches!(known.usage(), TransportAddrUsage::Active),
            })
            .collect()
    }
}

/// An address an endpoint knows for a peer, and whether an open path uses it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemotePath {
    /// The address in the one form the records use ([`render`]): an IP path's as `ip:port`, and any other path's as
    /// Iroh writes it.
    pub address: String,
    /// Whether an open path of a connection to the peer uses the address when the snapshot was taken.
    pub active: bool,
}
