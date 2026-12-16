"""Signed links to the weights store (LINK-1 to LINK-5), against AWS's published example and a stand-in store.

The stand-in store (`conftest.py`) checks every presigned request as Signature Version 4 specifies, from its own code,
and knows a write key generated for each run. Every expected status is the store's documented answer:
403 for a signature that does not cover the request or has expired, 400 for a body whose SHA-256 is not the signed
checksum. The golden links file was signed with AWS's example key, a published test vector, so its links reach no
store.
"""

import base64
import errno
import hashlib
import http.client
import json
import logging
import os
import secrets
import socket
import stat
import subprocess
import sys
import traceback
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote, urlsplit

import pytest
from msgspec.structs import replace

from pluralis.contracts.canonical import encode_canonical
from pluralis.contracts.limits import SAFE_INTEGER_MAX
from pluralis.testing.lanes import find_root
from pluralis.testing.links import (
    Credential,
    LinkError,
    LinkFault,
    LinksFile,
    Method,
    Store,
    Wanted,
    checksum_headers,
    checksum_mode_headers,
    credential_from,
    presign,
    read_links,
    sign_links,
    store_from,
    write_links,
)

BLOB = bytes(range(256)) * 4
OTHER = b"\xff" + BLOB[1:]
KEY = f"blobs/sha256/{hashlib.sha256(BLOB).hexdigest()}"
OTHER_KEY = f"blobs/sha256/{hashlib.sha256(OTHER).hexdigest()}"
PREFIX = "store/"
# units: seconds a test's link lives, far past any test's run
LIFE_S = 3600
# why: AWS's documented example key, a published test vector that signs for no real store
EXAMPLE = Credential(key_id="AKIAIOSFODNN7EXAMPLE", secret="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")  # noqa: S106  # why: the example's own key, a test vector
# why: the golden holds a links file's bytes and the newline the end-of-file hook gives every text file
GOLDEN = Path("tools/testing/tests/data/signed-links.json")
# why: a multipart part's signed query and the base64 MD5 of 16 zero bytes, as its content-md5 header carries it
PART_QUERY = {"partNumber": "1", "uploadId": "upload-1"}
PART_MD5 = "AAAAAAAAAAAAAAAAAAAAAA=="


def new_credential() -> Credential:
    """A key made for this run, the shape of R2's: a 32-hex id and a 64-hex secret."""
    return Credential(key_id=secrets.token_hex(16), secret=secrets.token_hex(32))


def request(url: str, method: str, headers: dict[str, str], body: bytes = b"") -> int:
    """The status the store answers `method` on `url` with `headers`, and `body` for a PUT."""
    parts = urlsplit(url)
    connection = http.client.HTTPConnection(parts.netloc, timeout=10)
    try:
        sized = headers | ({"Content-Length": str(len(body))} if method == "PUT" else {})
        connection.request(method, f"{parts.path}?{parts.query}", body=body or None, headers=sized)
        response = connection.getresponse()
        response.read()
        return response.status
    finally:
        connection.close()


@pytest.mark.unit
@pytest.mark.assertion("LINK-1")
@pytest.mark.parametrize(
    "authority",
    [
        pytest.param("examplebucket.s3.amazonaws.com", id="no-port"),
        pytest.param("examplebucket.s3.amazonaws.com:443", id="https-default-port"),
    ],
)
def test_a_presigned_url_is_awss_published_example(authority):
    """The GET link for AWS's documented example (examplebucket's test.txt, its example key, us-east-1, signed at
    2013-05-24T00:00:00Z for 86,400 s) is the URL AWS publishes, signature included, and written with HTTPS's default
    port, 443, it is that URL with the port kept and the same signature, since an HTTP client leaves the default port
    out of the Host header the store checks. A signer that encoded, ordered or scoped one part differently, or signed
    the port in, would make links R2 refuses, found only on a rented box."""
    url = presign(
        f"https://{authority}/test.txt",
        method=Method.GET,
        headers={},
        credential=EXAMPLE,
        region="us-east-1",
        now=datetime(2013, 5, 24, tzinfo=UTC),
        expires_s=86400,
    )

    assert url == (
        f"https://{authority}/test.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256"
        "&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20130524%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Date=20130524T000000Z"
        "&X-Amz-Expires=86400&X-Amz-SignedHeaders=host"
        "&X-Amz-Signature=aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404"
    )


@pytest.mark.model
@pytest.mark.assertion("LINK-1")
@pytest.mark.parametrize(
    ("written", "sent"),
    [pytest.param("80", 80, id="default-port-left-out"), pytest.param("00081", 81, id="padded-port-as-a-number")],
)
def test_a_link_signs_its_port_as_http_client_sends_it(start_store, monkeypatch, written, sent):
    """A PUT link signed for http://127.0.0.1:80, written with HTTP's default port, or for http://127.0.0.1:00081, its
    port padded with zeros, stores the blob when http.client sends it, which leaves the default port out of the Host
    header and writes any other as a number, so the stand-in checks the signature against `127.0.0.1` and
    `127.0.0.1:81`. A signer that signed the port as written would make every link for such an endpoint, an R2
    endpoint written with :443 among them, one the store refuses with 403. No test may listen on port 80 or 81, so the
    name lookup of that port on 127.0.0.1 gives the stand-in's, and the request goes to the stand-in over a real
    socket."""
    write = new_credential()
    store = start_store(prefix=PREFIX, secrets={write.key_id: write.secret})
    port, lookup = urlsplit(store.url).port, socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, at, *rest: lookup(host, port if at == sent else at, *rest))
    place = Store(endpoint=f"http://127.0.0.1:{written}", bucket=store.bucket, prefix=PREFIX)
    wanted = [Wanted(method=Method.PUT, key=KEY, headers=checksum_headers(hashlib.sha256(BLOB).hexdigest()))]
    link = sign_links(place, write, wanted, now=datetime.now(UTC), expires_s=LIFE_S).links[0]

    answered = request(link.url, "PUT", link.headers, BLOB)

    assert (answered, store.objects.get(KEY)) == (200, BLOB)


@pytest.mark.model
@pytest.mark.assertion("LINK-2")
@pytest.mark.parametrize(
    ("signed_ago_s", "sent", "expected"),
    [
        pytest.param(0, ("PUT", KEY, "signed", BLOB), (200, BLOB), id="put-as-signed"),
        pytest.param(0, ("GET", KEY, "none", b""), (403, None), id="put-link-used-for-get"),
        pytest.param(0, ("PUT", OTHER_KEY, "signed", BLOB), (403, None), id="put-link-on-another-key"),
        pytest.param(0, ("PUT", KEY, "signed", OTHER), (400, None), id="body-other-than-signed-digest"),
        pytest.param(0, ("PUT", KEY, "other-digest", OTHER), (403, None), id="checksum-changed-with-body"),
        pytest.param(2 * LIFE_S, ("PUT", KEY, "signed", BLOB), (403, None), id="expired"),
    ],
)
def test_a_link_grants_one_method_on_one_object_until_it_expires(start_store, signed_ago_s, sent, expected):
    """A PUT link for a blob, its checksum signed in, stores the blob's bytes when used as signed, and the store
    refuses it, storing nothing, for a GET, on another object's path, with a body whose SHA-256 is not the signed one,
    with another checksum header and a body to match, and once expired. A link that granted more than its method on
    its object would let a box holding the publisher's links read or write any other object of the store for as long
    as the link lives."""
    write = new_credential()
    store = start_store(prefix=PREFIX, secrets={write.key_id: write.secret})
    place = Store(endpoint=store.url, bucket=store.bucket, prefix=PREFIX)
    wanted = [Wanted(method=Method.PUT, key=KEY, headers=checksum_headers(hashlib.sha256(BLOB).hexdigest()))]
    signed_at = datetime.now(UTC) - timedelta(seconds=signed_ago_s)
    link = sign_links(place, write, wanted, now=signed_at, expires_s=LIFE_S).links[0]
    method, key, headers, body = sent
    url = link.url.replace(place.path(KEY), place.path(key))
    sent_headers = {
        "signed": link.headers,
        "none": {},
        "other-digest": checksum_headers(hashlib.sha256(OTHER).hexdigest()),
    }

    answered = request(url, method, sent_headers[headers], body)

    assert (answered, store.objects.get(KEY), store.objects.get(OTHER_KEY)) == (*expected, None)


def written(tmp_path: Path, links: LinksFile, *, mode: int = 0o600) -> Path:
    """`links` written to a new file of `mode` in `tmp_path`."""
    path = tmp_path / "links.json"
    write_links(path, links)
    path.chmod(mode)
    return path


@pytest.mark.unit
@pytest.mark.assertion("LINK-3")
@pytest.mark.parametrize(
    ("fault", "change"),
    [
        pytest.param(LinkFault.FILE_EXPOSED, "mode-0644", id="others-may-read"),
        pytest.param(LinkFault.LINK_MISMATCH, "another-objects-url", id="url-for-another-object"),
        pytest.param(LinkFault.LINK_MISMATCH, "checksum-unsigned", id="header-not-signed"),
        pytest.param(LinkFault.LINK_MISMATCH, "signature-in-a-fragment", id="signature-only-in-a-fragment"),
        pytest.param(LinkFault.LINK_MISMATCH, "signed-headers-twice", id="signed-headers-named-twice"),
        pytest.param(LinkFault.CONFIGURATION, "endpoint-in-the-clear", id="plain-http-off-loopback"),
    ],
)
def test_a_links_file_others_may_read_or_naming_another_object_is_refused(tmp_path, fault, change):
    """A links file that other users may read, one whose PUT link for one blob carries another blob's URL, one whose
    link names a checksum header its signature does not cover, one whose signature sits only in a fragment, one that
    names its signed headers twice, and one whose endpoint is plain HTTP off the loopback address are each refused by
    fault, and no refusal shows a link's signature. A box that took the other blob's URL would write or read an object
    its file never named (a confused deputy), one that read an exposed file shares its capabilities with every user of
    the box, a fragment is never sent, so a check that read the signature from it would pass a link the store gets
    unsigned, and a check that read the last of two signed-header lists while the store reads the first would pass a
    checksum header the store never sees signed."""
    place = Store(endpoint="http://127.0.0.1:9", bucket="test-bucket", prefix=PREFIX)
    wanted = [
        Wanted(method=Method.PUT, key=KEY, headers=checksum_headers(hashlib.sha256(BLOB).hexdigest())),
        Wanted(method=Method.PUT, key=OTHER_KEY, headers=checksum_headers(hashlib.sha256(OTHER).hexdigest())),
    ]
    links = sign_links(place, new_credential(), wanted, now=datetime.now(UTC), expires_s=LIFE_S)
    first, second = links.links
    changed = {
        "mode-0644": links,
        "another-objects-url": replace(links, links=(replace(first, url=second.url), second)),
        "checksum-unsigned": replace(
            links, links=(replace(first, url=first.url.replace("x-amz-checksum-sha256", "x-amz-meta")), second)
        ),
        "signature-in-a-fragment": replace(
            links, links=(replace(first, url=first.url.replace("&X-Amz-Signature=", "&#&X-Amz-Signature=")), second)
        ),
        "signed-headers-twice": replace(
            links,
            links=(
                replace(
                    first,
                    url=first.url.replace("&X-Amz-SignedHeaders=", "&X-Amz-SignedHeaders=host&X-Amz-SignedHeaders="),
                ),
                second,
            ),
        ),
        "endpoint-in-the-clear": replace(links, endpoint="http://store.example.net"),
    }[change]
    path = written(tmp_path, changed, mode=0o644 if change == "mode-0644" else 0o600)

    with pytest.raises(LinkError, match=fault.value) as raised:
        read_links(path)

    signatures = [urlsplit(link.url).query.rpartition("X-Amz-Signature=")[2] for link in links.links]
    assert raised.value.fault is fault
    assert [signature in str(raised.value) for signature in signatures] == [False, False]


def tampered(links: LinksFile, change: str, credential: Credential) -> bytes:
    """The bytes of `links` with its first link's signed URL, a bearer capability, or its signature and the key's id,
    where the file refuses them: as the link's method, as the file's schema, as the name of a field the schema lacks,
    after a CR LF in the value of a header the link signs, percent-encoded as the link's bracketed host, as the
    endpoint's credentials before a fullwidth colon, as the endpoint's port, or as the link's key; or the link's
    expiry set past its signature's, or its signature dated in 9999 with the expiry to match."""
    document = json.loads(encode_canonical(links))
    first = document["links"][0]
    url = first["url"]
    signature = url.rpartition("X-Amz-Signature=")[2]
    if change == "url-as-method":
        first["method"] = url
    elif change == "url-as-schema":
        document["schema"] = url
    elif change == "url-as-an-unknown-field":
        first[url] = 1
    elif change == "url-after-a-crlf-in-a-signed-header":
        first["headers"] = {"x-amz-checksum-mode": f"ENABLED\r\n{url}"}
    elif change == "url-quoted-as-a-bracketed-host":
        first["url"] = f"https://[{quote(url, safe='')}]/"
    elif change == "credentials-before-a-fullwidth-colon":
        document["endpoint"] = f"https://{credential.key_id}:{signature}@store.example\uff1a443"
    elif change == "signature-as-the-endpoints-port":
        document["endpoint"] = f"https://store.example.net:{signature}"
    elif change == "signature-as-the-key":
        first["key"] = signature
    elif change == "expiry-past-its-signatures":
        first["expires_at"] = SAFE_INTEGER_MAX
    else:
        date = url.partition("X-Amz-Date=")[2][:16]
        first["url"] = url.replace(f"X-Amz-Date={date}", "X-Amz-Date=99991231T000000Z")
        first["expires_at"] = int(datetime(9999, 12, 31, tzinfo=UTC).timestamp()) + LIFE_S
    return json.dumps(document).encode()


@pytest.mark.unit
@pytest.mark.assertion("LINK-3")
@pytest.mark.parametrize(
    ("change", "fault"),
    [
        pytest.param("url-as-method", LinkFault.FILE_INVALID, id="url-as-method"),
        pytest.param("url-as-schema", LinkFault.FILE_INVALID, id="url-as-schema"),
        pytest.param("url-as-an-unknown-field", LinkFault.FILE_INVALID, id="url-as-an-unknown-field"),
        pytest.param(
            "url-after-a-crlf-in-a-signed-header", LinkFault.FILE_INVALID, id="url-after-a-crlf-in-a-signed-header"
        ),
        pytest.param("url-quoted-as-a-bracketed-host", LinkFault.LINK_MISMATCH, id="url-quoted-as-a-bracketed-host"),
        pytest.param(
            "credentials-before-a-fullwidth-colon",
            LinkFault.CONFIGURATION,
            id="credentials-before-a-fullwidth-colon",
        ),
        pytest.param("signature-as-the-endpoints-port", LinkFault.CONFIGURATION, id="signature-as-the-endpoints-port"),
        pytest.param("signature-as-the-key", LinkFault.LINK_MISMATCH, id="signature-as-the-key"),
        pytest.param("expiry-past-its-signatures", LinkFault.LINK_MISMATCH, id="expiry-past-its-signatures"),
        pytest.param("signed-in-9999", LinkFault.LINK_MISMATCH, id="signed-in-9999"),
    ],
)
def test_a_malformed_links_file_is_refused_without_showing_a_link(tmp_path, caplog, capfd, change, fault):
    """A links file whose HEAD link's signed URL sits in the link's method, in the file's schema, as the name of a
    field the schema lacks, after a CR LF in the value of the header the link signs, or percent-encoded as the link's
    bracketed host, one whose endpoint holds the key's id and the URL's signature as credentials before a fullwidth
    colon or as its port, one whose link's key is its signature, and one whose link's expiry is past its signature's,
    or whose signature is dated 9999 with the expiry to match, is refused by its fault, and neither the signature nor
    the key's id appears in the refusal's message, its repr, its traceback, the error it was raised from, a log record
    at DEBUG or the output. The decoder quotes an enum's value and an unknown field's name, the URL parser a host or
    port it refuses, and http.client a header value it refuses, so a refusal that kept any of them, or named the link
    by its key, would hand a bearer capability to anyone who reads the operator's terminal or the box's log; and an
    expiry the signature does not carry would set a deadline the publish can never reach."""
    caplog.set_level(logging.DEBUG)
    credential = new_credential()
    place = Store(endpoint="http://127.0.0.1:9", bucket="test-bucket", prefix=PREFIX)
    links = sign_links(
        place,
        credential,
        [Wanted(method=Method.HEAD, key=KEY, headers=checksum_mode_headers())],
        now=datetime.now(UTC),
        expires_s=LIFE_S,
    )
    path = tmp_path / "links.json"
    path.write_bytes(tampered(links, change, credential))
    path.chmod(0o600)

    with pytest.raises(LinkError, match=fault.value) as raised:
        read_links(path)

    printed = capfd.readouterr()
    error = raised.value
    shown = "".join(
        [str(error), repr(error), *traceback.format_exception(error), repr(error.__context__), caplog.text, *printed]
    )
    signature = urlsplit(links.links[0].url).query.rpartition("X-Amz-Signature=")[2]
    assert [secret for secret in (signature, credential.key_id) if secret in shown] == []


@pytest.mark.unit
@pytest.mark.assertion("LINK-3")
def test_a_links_path_that_is_a_fifo_is_refused_without_waiting_for_a_writer(tmp_path):
    """A links path that is a FIFO of mode 0600 with no writer is refused as no regular file at once. A reader that
    opened it as a file would block until some writer came, before the put's deadline starts, so the box would
    wait for ever on a path it was handed by mistake."""
    path = tmp_path / "links.json"
    os.mkfifo(path, 0o600)

    with pytest.raises(LinkError, match=LinkFault.FILE_EXPOSED.value):
        read_links(path)


@pytest.mark.unit
@pytest.mark.assertion("LINK-3")
def test_a_links_file_is_made_for_its_owner_alone_and_never_over_another(tmp_path):
    """A links file is created with mode 0600, and writing it where a file already is refused, leaving that file as it
    was. A file made with the default mode, or written into one that existed with a wider mode, lets every user of
    the box read the links."""
    place = Store(endpoint="http://127.0.0.1:9", bucket="test-bucket", prefix=PREFIX)
    links = sign_links(
        place,
        new_credential(),
        [Wanted(method=Method.GET, key=KEY, headers={})],
        now=datetime.now(UTC),
        expires_s=LIFE_S,
    )
    path = tmp_path / "links.json"
    write_links(path, links)
    before = path.read_bytes()

    with pytest.raises(FileExistsError, match=r"links\.json"):
        write_links(path, links)

    assert (stat.S_IMODE(os.stat(path).st_mode), path.read_bytes()) == (0o600, before)


# why: a signer, making the links file its first argument names, in a process whose files may grow to the bytes its
# second names, so the disk refuses the file part way, as a full one does; SIGXFSZ is ignored, so the write fails with
# EFBIG, whose errno it prints, where the signal's default would kill the process
LIMITED_SIGNER = """
import resource
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path

from pluralis.testing.links import Credential, Method, Store, Wanted, sign_links, write_links

place = Store(endpoint="http://127.0.0.1:9", bucket="test-bucket", prefix="store/")
credential = Credential(key_id="0" * 32, secret="1" * 64)
wanted = [Wanted(method=Method.GET, key="blobs/sha256/" + "2" * 64, headers={})]
links = sign_links(place, credential, wanted, now=datetime.now(UTC), expires_s=3600)
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (int(sys.argv[2]), resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
try:
    write_links(Path(sys.argv[1]), links)
except OSError as error:
    print(error.errno)
"""
# units: bytes the limited signer's files may grow to, far under one link's; and the seconds its process may take to
# end, its imports included
FILE_LIMIT_BYTES = 64
SIGNER_S = 30.0


@pytest.mark.model
@pytest.mark.assertion("LINK-3")
def test_a_links_file_the_disk_refuses_part_way_leaves_nothing_for_a_rerun_to_refuse(tmp_path):
    """A signer whose files may grow to 64 bytes, so the disk refuses the links file part way, fails the write with
    EFBIG and leaves nothing in the file's folder, and a write with room then makes the file whole, mode 0600. A writer
    that made the file in place would leave 64 bytes under its name, which every later signing refuses to replace."""
    path = tmp_path / "out" / "links.json"
    path.parent.mkdir()
    command = (sys.executable, "-c", LIMITED_SIGNER, str(path), str(FILE_LIMIT_BYTES))
    limited = subprocess.run(command, capture_output=True, text=True, timeout=SIGNER_S, check=False)
    left = list(path.parent.iterdir())
    place = Store(endpoint="http://127.0.0.1:9", bucket="test-bucket", prefix=PREFIX)
    links = sign_links(
        place,
        new_credential(),
        [Wanted(method=Method.GET, key=KEY, headers={})],
        now=datetime.now(UTC),
        expires_s=LIFE_S,
    )

    write_links(path, links)

    assert (limited.returncode, limited.stdout, left) == (0, f"{errno.EFBIG}\n", [])
    assert (stat.S_IMODE(os.stat(path).st_mode), path.read_bytes()) == (0o600, encode_canonical(links))


def configuration(environ: dict[str, str]) -> tuple[Store, Credential]:
    """The store and the write key `environ` gives a signer of the publisher's links."""
    return store_from(environ), credential_from(environ)


SECRET = "s3cr3t" + "0" * 58
GOOD = {
    "WEIGHTS_STORE_ENDPOINT": "https://store.example.net",
    "WEIGHTS_STORE_BUCKET": "test-bucket",
    "WEIGHTS_STORE_PREFIX": "",
    "WEIGHTS_STORE_WRITE_KEY_ID": "0123456789abcdef0123456789abcdef",
    "WEIGHTS_STORE_WRITE_SECRET": SECRET,
}


SIGNATURE = "0f" * 32


@pytest.mark.unit
@pytest.mark.assertion("LINK-4")
@pytest.mark.parametrize(
    "endpoint",
    [
        pytest.param(
            f"https://{GOOD['WEIGHTS_STORE_WRITE_KEY_ID']}:{SECRET}@store.example\uff1a443", id="fullwidth-colon"
        ),
        pytest.param(f"https://[X-Amz-Signature={SIGNATURE}]", id="signature-as-a-bracketed-host"),
        pytest.param(f"https://store.example.net:{SIGNATURE}", id="signature-as-the-port"),
        pytest.param("https://store.example.net:65536", id="port-past-65535"),
        pytest.param(f"https://[{GOOD['WEIGHTS_STORE_WRITE_KEY_ID']}]", id="key-id-as-a-bracketed-host"),
    ],
)
def test_a_malformed_endpoint_is_refused_by_name_without_showing_it(caplog, capfd, endpoint):
    """An endpoint holding the key's id and secret as credentials before a fullwidth colon, a signature as its
    bracketed host or as its port, a port past 65,535, and the key's id as a bracketed host that is no IPv6 address
    are each refused naming WEIGHTS_STORE_ENDPOINT, and neither the secret, the key's id nor the signature appears in
    the refusal's message, its repr, its traceback, the error it was raised from, a log record at DEBUG or the output.
    Python's URL parser refuses such a host or port with a message that quotes it, and the signer parses the endpoint
    it is given, so a check that let any of them through would print what it holds."""
    caplog.set_level(logging.DEBUG)
    environ = GOOD | {"WEIGHTS_STORE_ENDPOINT": endpoint}

    with pytest.raises(LinkError, match="WEIGHTS_STORE_ENDPOINT") as raised:
        configuration(environ)

    printed = capfd.readouterr()
    error = raised.value
    shown = "".join(
        [str(error), repr(error), *traceback.format_exception(error), repr(error.__context__), caplog.text, *printed]
    )
    hidden = (SECRET, GOOD["WEIGHTS_STORE_WRITE_KEY_ID"], SIGNATURE)
    assert (error.fault, [value for value in hidden if value in shown]) == (LinkFault.CONFIGURATION, [])


@pytest.mark.unit
@pytest.mark.assertion("LINK-4")
@pytest.mark.parametrize(
    ("changed", "named"),
    [
        pytest.param({"WEIGHTS_STORE_ENDPOINT": None}, "WEIGHTS_STORE_ENDPOINT", id="endpoint-missing"),
        pytest.param(
            {"WEIGHTS_STORE_ENDPOINT": "http://store.example.net"}, "WEIGHTS_STORE_ENDPOINT", id="plain-http"
        ),
        pytest.param(
            {"WEIGHTS_STORE_ENDPOINT": "https://store..example.net"}, "WEIGHTS_STORE_ENDPOINT", id="empty-label"
        ),
        pytest.param(
            {"WEIGHTS_STORE_ENDPOINT": "https://.store.example.net"}, "WEIGHTS_STORE_ENDPOINT", id="leading-dot"
        ),
        pytest.param(
            {"WEIGHTS_STORE_ENDPOINT": f"https://{'a' * 64}.example.net"},
            "WEIGHTS_STORE_ENDPOINT",
            id="label-of-64-characters",
        ),
        pytest.param({"WEIGHTS_STORE_PREFIX": "weights"}, "WEIGHTS_STORE_PREFIX", id="prefix-without-slash"),
        pytest.param(
            {"WEIGHTS_STORE_WRITE_KEY_ID": "0123456789abcdef0123456789abcdef\n"},
            "WEIGHTS_STORE_WRITE_KEY_ID",
            id="key-id-with-newline",
        ),
        pytest.param(
            {"WEIGHTS_STORE_WRITE_SECRET": SECRET + "\n"}, "WEIGHTS_STORE_WRITE_SECRET", id="secret-with-newline"
        ),
    ],
)
def test_a_store_or_key_from_the_environment_is_refused_by_name_never_by_value(changed, named):
    """A missing endpoint, an endpoint in plain HTTP, an endpoint whose host has an empty label, starts with a dot or
    has a label of 64 characters, a prefix that is not whole path segments, and a key id or secret with a trailing
    newline are each refused naming the variable, and no refusal shows the secret. A signer that took a key id with a
    newline would sign links the store refuses, one that took such a host would sign links whose every request ends in
    the name lookup's UnicodeError, which no transfer failure names, and a refusal that printed the secret would put
    the store's key in a terminal's scrollback and a run's log."""
    environ = {name: value for name, value in (GOOD | changed).items() if value is not None}

    with pytest.raises(LinkError, match=named) as raised:
        configuration(environ)

    assert (raised.value.fault, SECRET in str(raised.value)) == (LinkFault.CONFIGURATION, False)


def golden_links() -> LinksFile:
    """The links of the golden: a GET, a HEAD and a PUT link for one blob of a store under `store/`, and the PUT of
    a multipart upload's first part, with its number, the upload's id and the part's MD5, signed with AWS's example
    key at 2013-05-24T00:00:00Z for an hour."""
    place = Store(endpoint="https://store.example.net", bucket="test-bucket", prefix=PREFIX)
    wanted = [
        Wanted(method=Method.GET, key=KEY, headers={}),
        Wanted(method=Method.HEAD, key=KEY, headers=checksum_mode_headers()),
        Wanted(method=Method.PUT, key=KEY, headers=checksum_headers(hashlib.sha256(BLOB).hexdigest())),
        Wanted(method=Method.PUT, key=KEY, headers={"content-md5": PART_MD5}, query=PART_QUERY),
    ]
    return sign_links(place, EXAMPLE, wanted, now=datetime(2013, 5, 24, tzinfo=UTC), expires_s=LIFE_S)


def pretty(data: bytes) -> str:
    """A links file's bytes as indented JSON, so a golden's diff reads field by field."""
    return json.dumps(json.loads(data), indent=2, sort_keys=True)


@pytest.mark.unit
@pytest.mark.assertion("LINK-5")
def test_a_links_file_is_its_golden_byte_for_byte(tmp_path, golden):
    """The links file of a GET, a HEAD and a PUT link for one blob and a part's PUT, signed from fixed inputs, is the
    golden's bytes: the schema, the store's endpoint, bucket and prefix, and per link its method, key, query, URL,
    signed headers and expiry, with every key sorted and no whitespace. A writer whose bytes moved with the code
    would make files that an older reader on a box refuses, or reads with another meaning."""
    write_links(tmp_path / "links.json", golden_links())

    golden(find_root(Path.cwd()) / GOLDEN, (tmp_path / "links.json").read_bytes() + b"\n", render=pretty)


@pytest.mark.unit
@pytest.mark.assertion("LINK-5")
def test_the_golden_links_file_reads_as_the_links_it_holds(tmp_path):
    """The golden, a links file written before any later change, read from a 0600 copy as a box reads it, holds a
    GET, a HEAD and a PUT link for the blob and a part's PUT under its number and upload id, each with the headers it
    signs, its expiry an hour after 2013-05-24T00:00:00Z (1,369,357,200), and a URL on the store's path of the blob
    that signs exactly the host and those headers. A reader that changed what a field means would follow an
    operator's existing links file the wrong way, or refuse it."""
    path = tmp_path / "links.json"
    path.write_bytes((find_root(Path.cwd()) / GOLDEN).read_bytes())
    path.chmod(0o600)

    held = read_links(path).by_object

    checksum = base64.b64encode(hashlib.sha256(BLOB).digest()).decode()
    expected = {
        ("GET", KEY, ()): ({}, "host"),
        ("HEAD", KEY, ()): ({"x-amz-checksum-mode": "ENABLED"}, "host%3Bx-amz-checksum-mode"),
        ("PUT", KEY, ()): ({"x-amz-checksum-sha256": checksum}, "host%3Bx-amz-checksum-sha256"),
        ("PUT", KEY, (("partNumber", "1"), ("uploadId", "upload-1"))): (
            {"content-md5": PART_MD5},
            "content-md5%3Bhost",
        ),
    }
    path_of_blob = f"https://store.example.net/test-bucket/store/{KEY}?"
    assert {
        name: (link.headers, link.url.partition("X-Amz-SignedHeaders=")[2].partition("&")[0])
        for name, link in held.items()
    } == expected
    assert [(link.expires_at, link.url.startswith(path_of_blob)) for link in held.values()] == [(1369357200, True)] * 4
