//! The epoch manifest holds the ring's membership and execution identity for one epoch, in the form
//! the server will sign.
//!
//! It names the ring and its epoch, the model and its layer count, the ordered stages (each a node
//! with a half-open layer range and an address tagged `tcp`, `tls` or `iroh`), the coordinator's
//! stage and the execution profile. Its bytes are canonical JSON, and the decoder refuses any other
//! encoding of the same value.

use std::collections::HashSet;
use std::net::{IpAddr, SocketAddr};

use serde::{Deserialize, Serialize};

use crate::Error;
use crate::canonical::{Validate, decode_canonical, to_canonical};
use crate::checks::{Fault, chars, counter, identifier, length, lower_hex, range};
use crate::limits::{MAX_DIRECT_ADDRESSES, MAX_DOCUMENT_BYTES, MAX_LAYERS, MAX_STAGES};
use crate::profile::ExecutionProfile;

/// The manifest version this decoder reads.
pub const MANIFEST_VERSION: u64 = 1;

/// How a stage is reached.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Address {
    /// Over TCP, an address is a host name or IP literal and a port.
    Tcp {
        /// The host name or IP literal.
        host: String,
        /// The TCP port, 1 to 65,535.
        port: u64,
    },
    /// Over TCP inside mutual TLS 1.3, an address is the raw Ed25519 public key the stage presents
    /// in its handshake (RFC 7250), the IP literal it listens on and its port.
    Tls {
        /// The stage's 32-byte public key, 64 lowercase hex characters.
        public_key: String,
        /// An IPv4 address or an IPv6 address without brackets.
        host: String,
        /// The TCP port, 1 to 65,535.
        port: u64,
    },
    /// Over Iroh QUIC, an address is the endpoint's 32-byte public key in lowercase hex and its
    /// direct socket addresses.
    Iroh {
        /// The endpoint id, 64 lowercase hex characters.
        endpoint_id: String,
        /// Direct socket addresses, at most eight, each an IPv4 address and a port or a bracketed IPv6 address and a
        /// port; the transport dials these and no relay.
        direct_addresses: Vec<String>,
    },
}

impl Validate for Address {
    fn validate(&self) -> Result<(), Fault> {
        match self {
            Self::Tcp { host, port } => {
                chars("host", host, (1, 253), host_char, host_char)?;
                range("port", *port, 1, 65_535)
            }
            Self::Tls {
                public_key,
                host,
                port,
            } => {
                chars("public_key", public_key, (64, 64), lower_hex, lower_hex)?;
                ip_literal(host)?;
                range("port", *port, 1, 65_535)
            }
            Self::Iroh {
                endpoint_id,
                direct_addresses,
            } => {
                chars("endpoint_id", endpoint_id, (64, 64), lower_hex, lower_hex)?;
                length(
                    "direct_addresses",
                    direct_addresses.len(),
                    0,
                    MAX_DIRECT_ADDRESSES,
                )?;
                direct_addresses
                    .iter()
                    .try_for_each(|address| direct_address(address))
            }
        }
    }
}

/// Refuse a TLS host that is not an IPv4 address or an IPv6 address without brackets. The character
/// check is the Python pattern's, which refuses the zone index (`%`) that Python's parser would
/// take; `IpAddr`'s parser refuses it too.
fn ip_literal(host: &str) -> Result<(), Fault> {
    chars("host", host, (1, 45), ip_char, ip_char)?;
    if let Err(error) = host.parse::<IpAddr>() {
        return Err(format!("host: {host:?} is not an IP address: {error}"));
    }
    Ok(())
}

/// Refuse a direct address that is not `<IPv4>:<port>` or `[<IPv6>]:<port>` with a port from 1 to
/// 65,535. The character check comes first, and it refuses the zone index (`%`) that `SocketAddr`'s
/// parser would take.
fn direct_address(address: &str) -> Result<(), Fault> {
    chars(
        "direct_addresses",
        address,
        (1, 64),
        socket_char,
        socket_char,
    )?;
    let parsed: SocketAddr = address.parse().map_err(|error| {
        format!("direct_addresses: {address:?} is not an IP address and a port: {error}")
    })?;
    range("direct_addresses", u64::from(parsed.port()), 1, 65_535)
}

/// One position of the ring is the node that holds it, its layers `layer_start` to `layer_end - 1`,
/// and its address.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    /// The node holding this stage.
    pub node_id: String,
    /// The first layer the stage holds.
    pub layer_start: u64,
    /// One past the last layer the stage holds.
    pub layer_end: u64,
    /// Where the previous stage sends its frames.
    pub address: Address,
}

impl Validate for Stage {
    fn validate(&self) -> Result<(), Fault> {
        identifier("node_id", &self.node_id)?;
        range("layer_start", self.layer_start, 0, MAX_LAYERS)?;
        range("layer_end", self.layer_end, 0, MAX_LAYERS)?;
        self.address.validate()
    }
}

/// The ring's membership and execution identity for one epoch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpochManifest {
    /// The manifest's version; 1 today.
    pub version: u64,
    /// The ring this manifest describes.
    pub ring_id: String,
    /// The ring's membership version; every membership change is a new epoch.
    pub ring_epoch: u64,
    /// The model the ring serves.
    pub model_id: String,
    /// How many layers the model has; the stages cover exactly these.
    pub model_layer_count: u64,
    /// The stages in ring order, head first.
    pub stages: Vec<Stage>,
    /// The index of the stage that holds the coordinator.
    pub coordinator_stage: u64,
    /// The ring-wide execution values.
    pub profile: ExecutionProfile,
}

impl Validate for EpochManifest {
    fn validate(&self) -> Result<(), Fault> {
        counter("version", self.version)?;
        identifier("ring_id", &self.ring_id)?;
        counter("ring_epoch", self.ring_epoch)?;
        chars(
            "model_id",
            &self.model_id,
            (1, 128),
            ascii_alphanumeric,
            model_char,
        )?;
        range("model_layer_count", self.model_layer_count, 1, MAX_LAYERS)?;
        length("stages", self.stages.len(), 1, MAX_STAGES)?;
        self.stages.iter().try_for_each(Validate::validate)?;
        range(
            "coordinator_stage",
            self.coordinator_stage,
            0,
            MAX_STAGES.saturating_sub(1),
        )?;
        self.profile.validate()
    }
}

/// The manifest's canonical bytes.
///
/// # Errors
///
/// `ManifestInvalid` when the value cannot be serialised, which the contract types never cause.
pub fn encode_manifest(manifest: &EpochManifest) -> Result<Vec<u8>, Error> {
    to_canonical(manifest).map_err(|error| Error::ManifestInvalid(error.to_string()))
}

/// Decode a manifest, refusing by name in the Python package's order. The errors are
/// `ManifestInvalid`, `UnsupportedVersion`, `LayerRangesInvalid`, `DuplicateNode`, then
/// `CoordinatorStageInvalid`.
///
/// # Errors
///
/// The first refusal, with a detail naming the field.
pub fn decode_manifest(data: &[u8]) -> Result<EpochManifest, Error> {
    let manifest: EpochManifest =
        decode_canonical(data, Error::ManifestInvalid, MAX_DOCUMENT_BYTES)?;
    if manifest.version != MANIFEST_VERSION {
        let version = manifest.version;
        return Err(Error::UnsupportedVersion(format!(
            "manifest version {version}; this decoder reads {MANIFEST_VERSION}"
        )));
    }
    check_layer_ranges(&manifest.stages, manifest.model_layer_count)?;
    let mut seen = HashSet::new();
    for stage in &manifest.stages {
        if !seen.insert(stage.node_id.as_str()) {
            let node = &stage.node_id;
            return Err(Error::DuplicateNode(format!(
                "node {node:?} holds two stages"
            )));
        }
    }
    let stages = u64::try_from(manifest.stages.len())
        .map_err(|error| Error::ManifestInvalid(error.to_string()))?;
    if manifest.coordinator_stage >= stages {
        let coordinator = manifest.coordinator_stage;
        return Err(Error::CoordinatorStageInvalid(format!(
            "coordinator stage {coordinator} of a {stages}-stage ring"
        )));
    }
    Ok(manifest)
}

/// Refuse layer ranges that do not cover the model's layers exactly once, in order, each holding at least one layer.
fn check_layer_ranges(stages: &[Stage], model_layer_count: u64) -> Result<(), Error> {
    let mut cursor = 0;
    for (index, stage) in stages.iter().enumerate() {
        if stage.layer_start != cursor || stage.layer_end <= stage.layer_start {
            let (start, end) = (stage.layer_start, stage.layer_end);
            return Err(Error::LayerRangesInvalid(format!(
                "stages[{index}]: layers [{start}, {end}) after layer {cursor}"
            )));
        }
        cursor = stage.layer_end;
    }
    if cursor != model_layer_count {
        return Err(Error::LayerRangesInvalid(format!(
            "the stages cover layers [0, {cursor}) of a {model_layer_count}-layer model"
        )));
    }
    Ok(())
}

/// `^[A-Za-z0-9.:-]{1,253}$`
const fn host_char(character: char) -> bool {
    character.is_ascii_alphanumeric() || matches!(character, '.' | ':' | '-')
}

/// `^[0-9A-Fa-f.:]{1,45}$`
const fn ip_char(character: char) -> bool {
    character.is_ascii_hexdigit() || matches!(character, '.' | ':')
}

/// `^[0-9A-Fa-f.:\[\]]{1,64}$`
const fn socket_char(character: char) -> bool {
    character.is_ascii_hexdigit() || matches!(character, '.' | ':' | '[' | ']')
}

/// The first character of a model id is `[A-Za-z0-9]`.
const fn ascii_alphanumeric(character: char) -> bool {
    character.is_ascii_alphanumeric()
}

/// The rest of a model id is `[A-Za-z0-9._/-]`.
const fn model_char(character: char) -> bool {
    character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '/' | '-')
}
