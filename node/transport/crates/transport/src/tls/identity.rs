//! A TLS endpoint's identity, the configurations its handshakes run with, and the verifier that pins each handshake's
//! far end to the keys its manifest entry names.
//!
//! The key is Ed25519, drawn from the kernel's random source through ring, held in this process's memory alone, and
//! presented as an RFC 7250 raw public key by rustls's own resolvers. Both sides run TLS 1.3 alone on ring's provider,
//! named here rather than chosen by cargo's features, with resumption, tickets and early data off, so every connection
//! runs a full handshake and has no early data to replay. The verifier compares the peer's `SubjectPublicKeyInfo` with
//! each acceptable key's, refuses any intermediate, and checks the handshake's signature with the raw key, as Iroh's
//! verifier does (iroh 1.4.0, `tls/verifier.rs`); a refusal is `access_denied`, and it records the key it refused.

use std::sync::{Arc, Mutex, PoisonError};

use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::{AlwaysResolvesClientRawPublicKeys, Resumption};
use rustls::crypto::{
    CryptoProvider, WebPkiSupportedAlgorithms, verify_tls13_signature_with_raw_key,
};
use rustls::pki_types::{
    CertificateDer, PrivatePkcs8KeyDer, ServerName, SubjectPublicKeyInfoDer, UnixTime, alg_id,
};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::server::{AlwaysResolvesServerRawPublicKeys, NoServerSessionStorage};
use rustls::sign::{CertifiedKey, public_key_to_spki};
use rustls::{
    CertificateError, ClientConfig, DigitallySignedStruct, DistinguishedName, PeerIncompatible,
    ServerConfig, SignatureScheme,
};

use crate::config::TlsSettings;
use crate::error::Error;

/// An Ed25519 public key's 32 bytes.
pub type PublicKey = [u8; 32];

/// A TLS endpoint's key, as rustls presents it, with the provider every handshake of the endpoint runs on.
pub(crate) struct Identity {
    public: PublicKey,
    certified: Arc<CertifiedKey>,
    provider: Arc<CryptoProvider>,
}

impl Identity {
    /// A fresh identity, its key drawn from the kernel's random source.
    ///
    /// # Errors
    ///
    /// [`Error::Connect`] when the random source or the key's encoding fails.
    pub(crate) fn generate() -> Result<Self, Error> {
        let refused = |step: &str| Error::Connect(format!("making the TLS key: {step}"));
        let document = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new())
            .map_err(|_unspecified| refused("the kernel's random source failed"))?;
        let pair = Ed25519KeyPair::from_pkcs8(document.as_ref())
            .map_err(|error| refused(&error.to_string()))?;
        let public = PublicKey::try_from(pair.public_key().as_ref())
            .map_err(|error| refused(&error.to_string()))?;
        let key = rustls::crypto::ring::sign::any_eddsa_type(&PrivatePkcs8KeyDer::from(
            document.as_ref(),
        ))
        .map_err(|error| refused(&error.to_string()))?;
        let spki = public_key_to_spki(&alg_id::ED25519, public);
        let certified = CertifiedKey::new(vec![CertificateDer::from(spki.to_vec())], key);
        Ok(Self {
            public,
            certified: Arc::new(certified),
            provider: Arc::new(rustls::crypto::ring::default_provider()),
        })
    }

    /// This endpoint's public key.
    pub(crate) const fn public(&self) -> PublicKey {
        self.public
    }

    /// The configuration of a connection dialled to the holder of `expected`, whose refusal `refused` records.
    ///
    /// # Errors
    ///
    /// [`Error::Connect`] when rustls refuses the provider for TLS 1.3, which ring's never is.
    pub(crate) fn client(
        &self,
        expected: PublicKey,
        refused: &Refused,
        settings: &TlsSettings,
    ) -> Result<ClientConfig, Error> {
        let mut config = ClientConfig::builder_with_provider(Arc::clone(&self.provider))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(|error| Error::Connect(format!("the TLS client configuration: {error}")))?
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(self.pinned(&[expected], refused)))
            .with_client_cert_resolver(Arc::new(AlwaysResolvesClientRawPublicKeys::new(
                Arc::clone(&self.certified),
            )));
        config.alpn_protocols = vec![settings.alpn.value.to_vec()];
        config.resumption = Resumption::disabled();
        // why: a raw public key binds no name, so the name the dialler gives rustls is never sent
        config.enable_sni = false;
        config.enable_early_data = false;
        Ok(config)
    }

    /// The configuration of a connection accepted from an address whose expected peers hold `acceptable`, whose
    /// refusal `refused` records.
    ///
    /// # Errors
    ///
    /// [`Error::Connect`] when rustls refuses the provider for TLS 1.3, which ring's never is.
    pub(crate) fn server(
        &self,
        acceptable: &[PublicKey],
        refused: &Refused,
        settings: &TlsSettings,
    ) -> Result<ServerConfig, Error> {
        let mut config = ServerConfig::builder_with_provider(Arc::clone(&self.provider))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(|error| Error::Connect(format!("the TLS server configuration: {error}")))?
            .with_client_cert_verifier(Arc::new(self.pinned(acceptable, refused)))
            .with_cert_resolver(Arc::new(AlwaysResolvesServerRawPublicKeys::new(
                Arc::clone(&self.certified),
            )));
        config.alpn_protocols = vec![settings.alpn.value.to_vec()];
        config.send_tls13_tickets = 0;
        config.max_early_data_size = 0;
        config.session_storage = Arc::new(NoServerSessionStorage {});
        Ok(config)
    }

    /// A verifier that accepts only `acceptable`.
    fn pinned(&self, acceptable: &[PublicKey], refused: &Refused) -> Pinned {
        Pinned {
            acceptable: acceptable
                .iter()
                .map(|key| public_key_to_spki(&alg_id::ED25519, key))
                .collect(),
            refused: refused.clone(),
            algorithms: self.provider.signature_verification_algorithms,
        }
    }
}

/// What the far end of a refused handshake presented.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Presented {
    /// An Ed25519 key the verifier doesn't accept.
    Key(PublicKey),
    /// Something other than an Ed25519 raw public key.
    NotEd25519,
}

impl Presented {
    /// The Ed25519 key, if one was presented.
    pub(crate) const fn key(self) -> Option<PublicKey> {
        match self {
            Self::Key(key) => Some(key),
            Self::NotEd25519 => None,
        }
    }
}

/// What a handshake's verifier refused, read once the handshake has failed.
#[derive(Debug, Clone, Default)]
pub(crate) struct Refused(Arc<Mutex<Option<Presented>>>);

impl Refused {
    fn record(&self, presented: Presented) {
        // why: the lock covers one assignment, which doesn't panic, so a poisoned lock holds a whole value
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(presented);
    }

    /// The refusal, if the verifier made one.
    pub(crate) fn take(&self) -> Option<Presented> {
        // why: the lock covers one take, which doesn't panic, so a poisoned lock holds a whole value
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

/// The Ed25519 key a `SubjectPublicKeyInfo` holds, if it holds one.
pub(crate) fn spki_key(spki: &[u8]) -> Option<PublicKey> {
    let template = public_key_to_spki(&alg_id::ED25519, [0_u8; 32]);
    let (head, key) = spki.split_last_chunk::<32>()?;
    let (template_head, _) = template.as_ref().split_last_chunk::<32>()?;
    (head == template_head).then_some(*key)
}

/// Pins a handshake's far end to the keys it may hold, as a dialler's server verifier or an acceptor's client
/// verifier. The far end must present one of them as a raw public key, with no intermediate, and sign the handshake
/// with it in Ed25519; anything else fails the handshake with `access_denied` before its signature is checked.
#[derive(Debug)]
struct Pinned {
    acceptable: Vec<SubjectPublicKeyInfoDer<'static>>,
    refused: Refused,
    algorithms: WebPkiSupportedAlgorithms,
}

impl Pinned {
    fn check(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
    ) -> Result<(), rustls::Error> {
        if intermediates.is_empty()
            && self
                .acceptable
                .iter()
                .any(|spki| spki.as_ref() == end_entity.as_ref())
        {
            return Ok(());
        }
        self.refused
            .record(spki_key(end_entity.as_ref()).map_or(Presented::NotEd25519, Presented::Key));
        Err(rustls::Error::InvalidCertificate(
            CertificateError::ApplicationVerificationFailure,
        ))
    }

    fn signed(
        &self,
        message: &[u8],
        presented: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature_with_raw_key(
            message,
            &SubjectPublicKeyInfoDer::from(presented.as_ref()),
            signature,
            &self.algorithms,
        )
    }
}

impl ServerCertVerifier for Pinned {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        self.check(end_entity, intermediates)
            .map(|()| ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::PeerIncompatible(
            PeerIncompatible::Tls12NotOffered,
        ))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.signed(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ED25519]
    }

    fn requires_raw_public_keys(&self) -> bool {
        true
    }
}

impl ClientCertVerifier for Pinned {
    fn offer_client_auth(&self) -> bool {
        true
    }

    // why: RFC 8446 section 4.4.2.4 lets a server go on without a client's key, and rustls does unless its verifier
    // requires one, so a client that presents none fails with certificate_required
    fn client_auth_mandatory(&self) -> bool {
        true
    }

    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        _now: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        self.check(end_entity, intermediates)
            .map(|()| ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::PeerIncompatible(
            PeerIncompatible::Tls12NotOffered,
        ))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.signed(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ED25519]
    }

    fn requires_raw_public_keys(&self) -> bool {
        true
    }
}
