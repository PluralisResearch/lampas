//! Raw TLS peers, as a broken or hostile node builds them: a client or a server with its own Ed25519 key, its own
//! protocol versions and its own client key, on rustls and ring as the adapter is, so a case drives a TLS endpoint
//! with what it must refuse beside a control it must take.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use pluralis_transport::tls::{PublicKey, TlsAddress};
use pluralis_transport::wire::{HELLO_LEN, Hello};
use pluralis_transport::{Incarnation, LinkId, Priority, TLS_PRODUCTION};
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::{AlwaysResolvesClientRawPublicKeys, ResolvesClientCert};
use rustls::crypto::{CryptoProvider, verify_tls13_signature_with_raw_key};
use rustls::pki_types::{
    CertificateDer, PrivatePkcs8KeyDer, ServerName, SubjectPublicKeyInfoDer, UnixTime, alg_id,
};
use rustls::server::AlwaysResolvesServerRawPublicKeys;
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::sign::{CertifiedKey, public_key_to_spki};
use rustls::{
    ClientConfig, DigitallySignedStruct, DistinguishedName, ServerConfig, SignatureScheme,
    SupportedProtocolVersion,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::{TlsAcceptor, TlsConnector, client, server};

use crate::support::{LOCALHOST, QUIET, within};

/// An Ed25519 key drawn for one case, as rustls presents it.
pub(crate) struct RawKey {
    pub(crate) public: PublicKey,
    certified: Arc<CertifiedKey>,
}

impl RawKey {
    pub(crate) fn new() -> Self {
        let document = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let pair = Ed25519KeyPair::from_pkcs8(document.as_ref()).unwrap();
        let public = PublicKey::try_from(pair.public_key().as_ref()).unwrap();
        let key = rustls::crypto::ring::sign::any_eddsa_type(&PrivatePkcs8KeyDer::from(
            document.as_ref().to_vec(),
        ))
        .unwrap();
        let spki = public_key_to_spki(&alg_id::ED25519, public);
        Self {
            public,
            certified: Arc::new(CertifiedKey::new(
                vec![CertificateDer::from(spki.to_vec())],
                key,
            )),
        }
    }

    /// This key as an expected peer on the loopback address; an acceptor checks the IP alone.
    pub(crate) const fn on_localhost(&self) -> TlsAddress {
        TlsAddress {
            key: self.public,
            address: LOCALHOST,
        }
    }
}

fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// What a raw client answers a server's request for its key with.
pub(crate) enum ClientKey<'key> {
    /// This key, as a raw public key.
    Key(&'key RawKey),
    /// An empty certificate message, after offering raw public keys.
    Empty,
}

/// A client that answers with no key: it offers raw public keys and has none to present.
#[derive(Debug)]
struct NoKey;

impl ResolvesClientCert for NoKey {
    fn resolve(
        &self,
        _root_hint_subjects: &[&[u8]],
        _sigschemes: &[SignatureScheme],
    ) -> Option<Arc<CertifiedKey>> {
        None
    }

    fn only_raw_public_keys(&self) -> bool {
        true
    }

    fn has_certs(&self) -> bool {
        false
    }
}

/// A raw client offering `versions` alone, the adapter's link protocol, and `key`; it takes any server key.
pub(crate) fn client(
    versions: &[&'static SupportedProtocolVersion],
    key: &ClientKey<'_>,
) -> ClientConfig {
    let builder = ClientConfig::builder_with_provider(provider())
        .with_protocol_versions(versions)
        .unwrap()
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AnyKey));
    let mut config = match key {
        ClientKey::Key(key) => builder.with_client_cert_resolver(Arc::new(
            AlwaysResolvesClientRawPublicKeys::new(Arc::clone(&key.certified)),
        )),
        ClientKey::Empty => builder.with_client_cert_resolver(Arc::new(NoKey)),
    };
    config.alpn_protocols = vec![TLS_PRODUCTION.alpn.value.to_vec()];
    config
}

/// Dial `to` with `config`; the error is the handshake's.
pub(crate) async fn dial(
    config: ClientConfig,
    to: SocketAddr,
) -> std::io::Result<client::TlsStream<TcpStream>> {
    let connection = TcpStream::connect(to).await?;
    TlsConnector::from(Arc::new(config))
        .connect(ServerName::IpAddress(to.ip().into()), connection)
        .await
}

/// The rustls error a dialled connection ends with: the handshake's, or, since a TLS 1.3 client finishes before the
/// server judges its key, the alert it reads next; `None` when the server sends nothing for `QUIET`, as it doesn't
/// while it waits for the link's hello.
pub(crate) async fn verdict(
    dialled: std::io::Result<client::TlsStream<TcpStream>>,
) -> Option<rustls::Error> {
    let error = match dialled {
        Err(error) => error,
        Ok(mut stream) => match tokio::time::timeout(QUIET, stream.read(&mut [0_u8; 1])).await {
            Err(_quiet) => return None,
            Ok(Ok(count)) => {
                return Some(rustls::Error::General(format!(
                    "the server wrote {count} bytes and no alert before any hello"
                )));
            }
            Ok(Err(error)) => error,
        },
    };
    let inner = error.into_inner().expect("an error with rustls's inside");
    Some(*inner.downcast::<rustls::Error>().unwrap())
}

/// A raw link's two connections to `to`, each a TLS client of `key` that writes its own hello, as a broken or hostile
/// dialler would.
pub(crate) async fn raw_link(
    to: SocketAddr,
    key: &RawKey,
) -> (client::TlsStream<TcpStream>, client::TlsStream<TcpStream>) {
    let config = client(&[&rustls::version::TLS13], &ClientKey::Key(key));
    let half = |priority| {
        let config = config.clone();
        async move {
            let mut stream = dial(config, to).await.unwrap();
            let hello = Hello {
                priority,
                incarnation: Incarnation(1),
                link: LinkId(0x7151),
            };
            stream.write_all(&hello.encode()).await.unwrap();
            stream.flush().await.unwrap();
            stream
        }
    };
    let decode = half(Priority::Decode).await;
    let prefill = half(Priority::Prefill).await;
    (decode, prefill)
}

/// A raw TLS server on the loopback address with its own key, taking any client key, as a broken or hostile receiver
/// would run one.
pub(crate) struct RawServer {
    pub(crate) key: RawKey,
    listener: TcpListener,
    acceptor: TlsAcceptor,
}

impl RawServer {
    pub(crate) async fn bind() -> Self {
        let key = RawKey::new();
        let mut config = ServerConfig::builder_with_provider(provider())
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_client_cert_verifier(Arc::new(AnyKey))
            .with_cert_resolver(Arc::new(AlwaysResolvesServerRawPublicKeys::new(
                Arc::clone(&key.certified),
            )));
        config.alpn_protocols = vec![TLS_PRODUCTION.alpn.value.to_vec()];
        Self {
            key,
            listener: TcpListener::bind(LOCALHOST).await.unwrap(),
            acceptor: TlsAcceptor::from(Arc::new(config)),
        }
    }

    /// The address a dialler pins this server's key to.
    pub(crate) fn address(&self) -> TlsAddress {
        TlsAddress {
            key: self.key.public,
            address: self.listener.local_addr().unwrap(),
        }
    }

    /// Accept a link's two connections, both handshakes before either hello, since a dialler writes its hellos once
    /// both connections are up, and read the hellos: the decode connection, then the prefill one.
    pub(crate) async fn accept_link(
        &self,
    ) -> (server::TlsStream<TcpStream>, server::TlsStream<TcpStream>) {
        let mut streams = Vec::new();
        for _ in 0..2 {
            let (connection, _from) = within(self.listener.accept()).await.unwrap();
            streams.push(within(self.acceptor.accept(connection)).await.unwrap());
        }
        let (mut decode, mut prefill) = (None, None);
        for mut stream in streams {
            let mut hello = [0_u8; HELLO_LEN];
            within(stream.read_exact(&mut hello)).await.unwrap();
            match Hello::decode(hello).unwrap().priority {
                Priority::Decode => decode = Some(stream),
                Priority::Prefill => prefill = Some(stream),
            }
        }
        (decode.unwrap(), prefill.unwrap())
    }

    /// Accept a link's two connections and take each one's handshake `delay` after it arrives, as a slow receiver
    /// would; the handshakes that ended, for a dialler that may give up before the second.
    pub(crate) async fn handshake_each_after(
        &self,
        delay: Duration,
    ) -> Vec<server::TlsStream<TcpStream>> {
        let mut streams = Vec::new();
        for _ in 0..2 {
            let (connection, _from) = within(self.listener.accept()).await.unwrap();
            tokio::time::sleep(delay).await;
            if let Ok(stream) = within(self.acceptor.accept(connection)).await {
                streams.push(stream);
            }
        }
        streams
    }
}

/// A raw peer's verifier of the far end, which takes any raw key that signs its handshake.
#[derive(Debug)]
struct AnyKey;

impl ServerCertVerifier for AnyKey {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature_with_raw_key(
            message,
            &SubjectPublicKeyInfoDer::from(cert.as_ref()),
            dss,
            &provider().signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ED25519]
    }

    fn requires_raw_public_keys(&self) -> bool {
        true
    }
}

impl ClientCertVerifier for AnyKey {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _now: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        Ok(ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        ServerCertVerifier::verify_tls12_signature(self, message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        ServerCertVerifier::verify_tls13_signature(self, message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ED25519]
    }

    fn requires_raw_public_keys(&self) -> bool {
        true
    }
}

/// Wait until `endpoint`'s refusals count at least `count` of `reason` from `source`.
pub(crate) async fn refused(
    endpoint: &pluralis_transport::tls::TlsEndpoint,
    reason: pluralis_transport::RefusalReason,
    source: std::net::IpAddr,
    count: u64,
) {
    within(async {
        while !endpoint.refusals().iter().any(|refusal| {
            refusal.reason == reason && refusal.source == Some(source) && refusal.count >= count
        }) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
}
