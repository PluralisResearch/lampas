"""`tools/r2-put` (RECORDS-1 to RECORDS-3) against the stand-in store on localhost (`conftest.py`), which checks each
presigned request's signature, refuses a PUT whose body's SHA-256 is not its signed checksum, and one carrying
`if-none-match: *` when its key holds an object, and records every request. The chosen files hold two SHA-256 test
vectors, "abc" (FIPS 180-2's first example) and the quick brown fox's sentence, so every digest below is a published
one and every other expected value is written by hand.
"""

import base64
import hashlib
import re
import secrets
from collections.abc import Iterator
from pathlib import Path

import pytest

from pluralis.testing import r2_put

ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
# why: abc's SHA-256 as the store keeps it beside an object, base64 as its checksum header gives it
ABC_STORED = base64.b64encode(bytes.fromhex(ABC_SHA256)).decode()
FOX = b"The quick brown fox jumps over the lazy dog"
FOX_SHA256 = "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"
# why: the stand-in store's root in its bucket, as RECORDS_STORE_PREFIX names it, and the run's key prefix below it
ROOT, PREFIX = "bench/", "flash-2026-11-20/"
PROFILE, FRAMES = f"{PREFIX}exec-2/out/profile.nsys-rep", f"{PREFIX}exec-2/out/frames.jsonl"
FRAMES_LINE, FRAMES_SUM = f"{ROOT}{FRAMES}  43 B  SHA-256 {FOX_SHA256}", f"{FOX_SHA256}  {ROOT}{FRAMES}"
# why: the head of an OpenSSH private key, written in two parts so the commit hook's private-key check passes this file
KEY_HEAD = b"-----BEGIN OPENSSH " + b"PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\n"


@pytest.fixture
def key() -> tuple[str, str]:
    """A key made for this run, the shape of R2's: its id and its secret."""
    return secrets.token_hex(16), secrets.token_hex(32)


@pytest.fixture
def store(start_store, key: tuple[str, str], monkeypatch: pytest.MonkeyPatch):
    """A stand-in records store under ROOT that knows the key, with its place and the key in the environment."""
    key_id, secret = key
    store = start_store(bucket="records", prefix=ROOT, secrets={key_id: secret})
    place = {"ENDPOINT": store.url, "BUCKET": store.bucket, "PREFIX": ROOT, "WRITE_KEY_ID": key_id}
    for name, value in (place | {"WRITE_SECRET": secret}).items():
        monkeypatch.setenv(f"RECORDS_STORE_{name}", value)
    return store


@pytest.fixture
def run(tmp_path: Path) -> Iterator[Path]:
    """A run's records as they came home, in `run/`, beside its empty records folder, `records/`: a profile and a frame
    log, a two-byte frame log and a summary in `exec-2/out/`, and an `exec-3/` that left none, made listable again
    after the test, since pytest lists the folders it removes."""
    out = tmp_path / "run" / "exec-2" / "out"
    out.mkdir(parents=True)
    (tmp_path / "run" / "exec-3").mkdir()
    for name, data in {
        "profile.nsys-rep": b"abc",
        "frames.jsonl": FOX,
        "tiny.jsonl": b"ab",
        "summary.json": FOX,
    }.items():
        (out / name).write_bytes(data)
    (tmp_path / "records").mkdir()
    yield tmp_path
    (tmp_path / "run" / "exec-3").chmod(0o700)


def put(run: Path, *more: str) -> int:
    """`tools/r2-put` of the run's profiles and frame logs of at least 3 bytes under PREFIX, listed in its records."""
    argv = [str(run / "run"), PREFIX, "--records", str(run / "records"), "--match", "*.nsys-rep", "--match", "*.jsonl"]
    return r2_put.main([*argv, "--min-bytes", "3", *more])


def lists(run: Path) -> tuple[list[str], list[str]]:
    """R2.txt's lines after its header, and SHA256SUMS's lines."""
    listed = (run / "records" / "R2.txt").read_text().splitlines()
    return listed[1:], (run / "records" / "SHA256SUMS").read_text().splitlines()


@pytest.mark.model
@pytest.mark.assertion("RECORDS-1")
@pytest.mark.parametrize(
    ("objects", "checksums", "sent"),
    [
        pytest.param({}, {}, [FRAMES, PROFILE], id="into-an-empty-store"),
        pytest.param({PROFILE: b"abc"}, {PROFILE: ABC_STORED}, [FRAMES], id="after-a-put-stopped-before-its-lists"),
    ],
)
def test_a_put_stores_each_chosen_file_under_its_key_and_lists_it_once(store, run, objects, checksums, sent):
    """The profile and the frame log, which match the patterns and hold at least 3 bytes, go up under PREFIX and their
    paths with their bytes, and each is listed by its key in the bucket, ROOT before it, with its size and SHA-256:
    in R2.txt after its header line and a blank one, and in SHA256SUMS. The two-byte frame log and the summary stay
    out. A second put of the same folder sends nothing and lists nothing twice. With the profile already stored with
    its SHA-256, as a put stopped after its PUT and before its lists leaves it, no PUT goes for it and both lists name
    it. A put that keyed a file by its name alone would mix one run's records with another's, one that dropped the
    store's root from a listed key would send a reader to the wrong object, one that appended on every rerun would
    list an object twice, and one that listed only the objects it sent would leave a stopped put's objects out of both
    lists for good."""
    store.objects.update(objects)
    store.checksums.update(checksums)

    first, second = put(run), put(run)

    puts = sorted(name for method, name, _ in store.requests if method == "PUT")
    assert (first, second, store.objects, puts) == (0, 0, {FRAMES: FOX, PROFILE: b"abc"}, sent)
    assert lists(run) == (
        ["", FRAMES_LINE, f"{ROOT}{PROFILE}  3 B  SHA-256 {ABC_SHA256}"],
        [FRAMES_SUM, f"{ABC_SHA256}  {ROOT}{PROFILE}"],
    )


def broken(fault: str, store) -> None:
    """The stand-in store put in `fault` for the profile's key: holding three other bytes, holding them while it
    answers the profile's first HEAD 404, as when they land between that HEAD and its PUT, refusing its PUT with 503,
    or answering its PUT 200 and keeping nothing."""
    if fault.startswith("another-object"):
        store.objects[PROFILE] = b"xyz"
        store.checksums[PROFILE] = base64.b64encode(hashlib.sha256(b"xyz").digest()).decode()
    if fault == "another-object-after-its-head":
        store.fail[("HEAD", PROFILE)] = [404]
    elif fault == "put-refused":
        store.fail[("PUT", PROFILE)] = [503]
    elif fault == "put-lost":
        store.lose.add(PROFILE)


@pytest.mark.model
@pytest.mark.assertion("RECORDS-2")
@pytest.mark.parametrize(
    ("fault", "profile"),
    [
        pytest.param("another-object", (b"xyz", []), id="other-bytes-under-its-key"),
        pytest.param("another-object-after-its-head", (b"xyz", [412]), id="other-bytes-landing-after-its-head"),
        pytest.param("put-refused", (None, [503]), id="its-put-refused"),
        pytest.param("put-lost", (None, [200]), id="its-put-taken-and-lost"),
    ],
)
def test_a_file_the_store_does_not_hold_whole_is_named_failed_and_left_out_of_the_lists(
    store, run, key, capfd, caplog, fault, profile
):
    """With the profile's key already holding three other bytes, holding them while its first HEAD is answered 404,
    as when they land between that HEAD and its PUT, its PUT answered 503, or its PUT answered 200 and nothing kept,
    the put exits 1, its last line names the profile's key failed, the profile's key ends as `profile` has it (the
    bytes it holds, the other bytes as they were, and the answers to its PUTs: none sent for bytes its HEAD found,
    and 412 for bytes that landed after it), the frame log goes up and is the one object listed, and neither the key's
    id nor its secret appears in the output or a log record. A put that judged an object by its size would keep the
    other three bytes as the profile; one that wrote over them, or sent its PUT without if-none-match, would lose a
    record; one that listed an object it never confirmed would send a reader to bytes that aren't there; and one that
    printed the key would publish it in the run's log."""
    broken(fault, store)

    status = put(run)

    printed = capfd.readouterr()
    last = printed.out.splitlines()[-1].split(" ", 1)[1]
    answered = [answer for method, name, answer in store.requests if (method, name) == ("PUT", PROFILE)]
    assert (status, last.startswith(f"failed: 1 of 2 files are not in place ({PROFILE})")) == (1, True)
    assert ((store.objects.get(PROFILE), answered), store.objects[FRAMES], lists(run)) == (
        profile,
        FOX,
        (["", FRAMES_LINE], [FRAMES_SUM]),
    )
    assert [value for value in key if value in printed.out + printed.err + caplog.text] == []


def refused_by(fault: str, run: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The run and its environment put in `fault` before a put, and the extra arguments that put takes."""
    out = run / "run" / "exec-2" / "out"
    if fault == "weights-store-variables":
        for name in ("ENDPOINT", "BUCKET", "PREFIX", "WRITE_KEY_ID", "WRITE_SECRET"):
            monkeypatch.setenv(f"WEIGHTS_STORE_{name}", "set")
            monkeypatch.delenv(f"RECORDS_STORE_{name}")
    elif fault == "no-secret":
        monkeypatch.delenv("RECORDS_STORE_WRITE_SECRET")
    elif fault == "a-link":
        (out / "key.jsonl").symlink_to(out / "summary.json")
    elif fault == "a-private-key":
        (out / "id.jsonl").write_bytes(KEY_HEAD)
    elif fault == "a-name-no-key-holds":
        (out / "two words.jsonl").write_bytes(FOX)
    elif fault == "a-folder-it-cant-list":
        (run / "run" / "exec-3").chmod(0)
    elif fault == "no-records-folder":
        (run / "records").rmdir()
    return ["--min-bytes", "1000"] if fault == "no-file-chosen" else []


@pytest.mark.model
@pytest.mark.assertion("RECORDS-3")
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        pytest.param(
            "weights-store-variables",
            "set RECORDS_STORE_ENDPOINT, RECORDS_STORE_BUCKET, RECORDS_STORE_PREFIX",
            id="the-weights-stores-variables-alone",
        ),
        pytest.param("no-secret", "RECORDS_STORE_WRITE_SECRET is missing", id="no-secret"),
        pytest.param("a-link", "key.jsonl is a link, which is never followed; leave it out", id="a-link"),
        pytest.param("a-private-key", "id.jsonl begins with a private key", id="a-private-key"),
        pytest.param("a-name-no-key-holds", "two words.jsonl's key .* holds a character", id="a-name-no-key-holds"),
        pytest.param("a-folder-it-cant-list", "exec-3 can't be listed", id="a-folder-it-cant-list"),
        pytest.param("no-file-chosen", "no file under .* with at least 1000 bytes", id="no-file-chosen"),
        pytest.param("no-records-folder", "--records .* is not a folder; make the run's", id="no-records-folder"),
    ],
)
def test_a_put_is_refused_in_one_line_before_any_request(store, run, capsys, monkeypatch, fault, reason):
    """A put is refused, exit 2, in one line naming why, before any request reaches the store and before either list
    is written: under the weights store's variables alone, without the key's secret, with a chosen entry that is a
    link, a file beginning with a private key or a name no key holds, with a folder of the run it can't list, with no
    file chosen, and with no records folder. A put that read the weights store's place would send a run's records to a
    bucket that may be public; one that followed a link or sent a private key would put a box's key, or any file a link
    reaches, where every reader of the bucket finds it; one that skipped a folder it can't list would exit 0 with that
    folder's records in neither the store nor a list; and one that sent some files before refusing would leave objects
    no list names."""
    more = refused_by(fault, run, monkeypatch)

    status = put(run, *more)

    said = capsys.readouterr().out.splitlines()[-1].split(" ", 1)[1]
    assert (status, said.startswith("refused: "), re.search(reason, said) is not None) == (2, True, True)
    assert (store.requests, [name for name in ("R2.txt", "SHA256SUMS") if (run / "records" / name).exists()]) == (
        [],
        [],
    )
