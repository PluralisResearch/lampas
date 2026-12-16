"""The checkpoint fetch against a stand-in for the Hugging Face Hub on localhost (FETCH-1 to FETCH-3).

The stand-in answers HEAD and GET of `/<repo>/resolve/<revision>/<name>` as the Hub does for a file of a repository
at a revision, with the commit, the ETag and the size in the headers huggingface_hub's client reads, and 404 for any
other path, and it records every request it served. A GET of a file it throttles is answered 429 with a Retry-After,
as the Hub answers a client past its rate limit, and a request for a file it loops is redirected to its own URL. The
fetch's client is huggingface_hub 1.33.0 itself, so the download path is the one a rented box takes, and only the Hub,
which cannot run here, stands in. The test checkpoint's pins come from its own bytes; every other expected value is
written by hand.
"""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pluralis.engine.plugins.checkpoint import Checkpoint, CheckpointFault, PinnedFile
from pluralis.engine.plugins.deepseek_v4.checkpoints import FLASH_0731
from pluralis.engine.plugins.deepseek_v4.config import CONFIGS
from pluralis.engine.plugins.deepseek_v4.weights import weight_specs
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL_ID
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B_ID
from pluralis.testing.fetch import FetchError, FetchFault, fetch, fetch_stage
from pluralis.testing.fetch_worker import OUTCOMES, Missed, Pinned, download, read_outcome
from pluralis.testing.lanes import find_root

REPO = "test/checkpoint"
REVISION = "0123456789abcdef0123456789abcdef01234567"
INDEX = "model.safetensors.index.json"
FIRST = "model-00001-of-00002.safetensors"
SECOND = "model-00002-of-00002.safetensors"
# why: a test repository's files, two shards of distinct bytes and their index, and a file the pin leaves out
FILES = {
    INDEX: b'{"metadata": {}, "weight_map": {"a": "model-00001-of-00002.safetensors"}}\n',
    FIRST: bytes(range(256)) * 24,
    SECOND: b"\x5a\xa5" * 3000,
}
UNPINNED = {"README.md": b"# a file of the repository that no pin names\n"}
# units: seconds a fetch of the test checkpoint may take, far more than its few kilobytes need
DEADLINE_S = 60.0
# units: seconds between a test's looks at the requests the stand-in served
LOOK_S = 0.02
# units: seconds before a stalled fetch's deadline, which leaves another fetch time to land the test checkpoint first
STALLED_DEADLINE_S = 1.5


def pinned(name: str) -> PinnedFile:
    data = FILES[name]
    return PinnedFile(name=name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


CHECKPOINT = Checkpoint(repo=REPO, revision=REVISION, index=pinned(INDEX), shards=(pinned(FIRST), pinned(SECOND)))


def folder_bytes(folder: Path, names: list[str]) -> dict[str, bytes | None]:
    """The bytes the folder holds under each name, None for a name it does not hold."""
    return {name: (folder / name).read_bytes() if (folder / name).is_file() else None for name in names}


@pytest.mark.model
@pytest.mark.assertion("FETCH-1")
def test_a_fetch_puts_exactly_the_pinned_files_in_the_folder_with_their_bytes(start_hub, tmp_path):
    """Into an empty folder the fetch puts the index and both shards the pin names, each with the repository's bytes,
    downloaded once each, and never asks for the repository's file that no pin names. A fetch that took the whole
    repository would fill a rented box's disk with files no stage reads, and one that kept a short or stale copy would
    leave the stage's load to refuse it after the box was paid for."""
    hub = start_hub(FILES | UNPINNED, repo=REPO, revision=REVISION)

    landed = fetch(CHECKPOINT, tmp_path, deadline_s=DEADLINE_S, workers=2, endpoint=hub.url)

    assert [file.name for file in landed] == [INDEX, FIRST, SECOND]
    assert folder_bytes(tmp_path, [INDEX, FIRST, SECOND, "README.md"]) == FILES | {"README.md": None}
    assert sorted(hub.gets()) == sorted([INDEX, FIRST, SECOND])


@pytest.mark.model
@pytest.mark.assertion("FETCH-1")
@pytest.mark.parametrize(
    ("served", "missed"),
    [
        pytest.param(
            FILES | {SECOND: b"\x00" + FILES[SECOND][1:]},
            [(SECOND, FetchFault.DIGEST_MISMATCH)],
            id="one-byte-changed",
        ),
        pytest.param(
            FILES | {SECOND: FILES[SECOND] + b"\x00"}, [(SECOND, FetchFault.SIZE_MISMATCH)], id="one-byte-appended"
        ),
        pytest.param(
            {INDEX: FILES[INDEX], FIRST: FILES[FIRST]}, [(SECOND, FetchFault.NOT_DOWNLOADED)], id="not-on-the-hub"
        ),
        pytest.param(
            {INDEX: FILES[INDEX]},
            [(FIRST, FetchFault.NOT_DOWNLOADED), (SECOND, FetchFault.NOT_DOWNLOADED)],
            id="both-shards-not-on-the-hub",
        ),
    ],
)
def test_a_shard_the_hub_serves_with_other_bytes_is_left_out_and_named(start_hub, tmp_path, served, missed):
    """A shard the Hub serves with a byte changed, a byte appended or not at all is named with its fault once every
    download has ended and is not in the folder, while the files the Hub serves whole land with their bytes. A fetch
    that kept the changed shard would leave a file the load refuses at every start, one that stopped at the first
    failure would make a rerun download the files it had not reached, and one that named only the first failure would
    hide the others."""
    hub = start_hub(served, repo=REPO, revision=REVISION)

    with pytest.raises(FetchError, match="pinned files are not in the folder") as raised:
        fetch(CHECKPOINT, tmp_path, deadline_s=DEADLINE_S, workers=2, endpoint=hub.url)

    assert [(miss.name, miss.fault) for miss in raised.value.missed] == missed
    assert folder_bytes(tmp_path, [INDEX, FIRST, SECOND]) == FILES | dict.fromkeys((name for name, _ in missed), None)


@pytest.mark.model
@pytest.mark.assertion("FETCH-1")
def test_a_rerun_replaces_a_file_changed_since_it_landed_downloading_only_it(start_hub, tmp_path):
    """After a whole fetch one shard's first byte changes on disk. The rerun reads the copies it finds, refuses that
    shard by its digest, downloads it alone and moves its pinned bytes over the changed copy, naming the copy it
    replaced, so the folder holds the three files with their pinned bytes. A rerun that trusted the copies it found
    would keep a changed file the load refuses, one that downloaded every file again would spend 167 GB of a box's
    link on V4 Flash, and one that removed the changed copy instead would leave the shard out until a third run."""
    hub = start_hub(FILES, repo=REPO, revision=REVISION)
    fetch(CHECKPOINT, tmp_path, deadline_s=DEADLINE_S, workers=2, endpoint=hub.url)
    (tmp_path / SECOND).write_bytes(b"\x00" + FILES[SECOND][1:])
    downloaded_before = len(hub.gets())

    landed = fetch(CHECKPOINT, tmp_path, deadline_s=DEADLINE_S, workers=2, endpoint=hub.url)

    replaced = [(file.name, file.replaced) for file in landed]
    assert replaced == [(INDEX, None), (FIRST, None), (SECOND, FetchFault.DIGEST_MISMATCH)]
    assert hub.gets()[downloaded_before:] == [SECOND]
    assert folder_bytes(tmp_path, [INDEX, FIRST, SECOND]) == FILES


@pytest.mark.model
@pytest.mark.assertion("FETCH-1")
def test_a_file_whose_request_the_client_gives_up_on_is_named_and_the_files_behind_it_land(start_hub, tmp_path):
    """With one download at a time, the index's URL redirects to itself, a loop huggingface_hub's client gives up on
    with TooManyRedirects, one of its request errors. The index is named not downloaded with that error, and both
    shards queued behind it land with their bytes. A worker whose download thread that error ended would leave the
    shards unasked and exit 0, so the fetch would name all three files without the reason."""
    hub = start_hub(FILES, repo=REPO, revision=REVISION, looped=frozenset({INDEX}))

    with pytest.raises(FetchError, match=rf"{FetchFault.NOT_DOWNLOADED.value}: {INDEX}: TooManyRedirects:") as raised:
        fetch(CHECKPOINT, tmp_path, deadline_s=DEADLINE_S, workers=1, endpoint=hub.url)

    assert [(miss.name, miss.fault) for miss in raised.value.missed] == [(INDEX, FetchFault.NOT_DOWNLOADED)]
    assert folder_bytes(tmp_path, [INDEX, FIRST, SECOND]) == FILES | {INDEX: None}


@pytest.mark.model
@pytest.mark.assertion("FETCH-1")
def test_a_download_that_raises_a_defect_ends_the_worker_nonzero_once_the_files_behind_it_land(
    start_hub, tmp_path, capfd
):
    """With one download at a time, the index is pinned under a name that climbs out of the folder, which the client
    refuses with a ValueError before any request: an error no outcome names, a defect. Both shards, queued behind it,
    still land, the downloads' process then ends with exit status 1 and the ValueError on its stderr, and the fetch
    names the index with that status. A worker whose thread the defect ended would leave the shards unasked and exit
    0, as if its downloads had ended cleanly, and one that cancelled its queue at the defect would drop a shard."""
    climbing = PinnedFile(name=f"../{INDEX}", size_bytes=len(FILES[INDEX]), sha256=pinned(INDEX).sha256)
    checkpoint = Checkpoint(repo=REPO, revision=REVISION, index=climbing, shards=(pinned(FIRST), pinned(SECOND)))
    hub = start_hub(FILES, repo=REPO, revision=REVISION)

    with pytest.raises(FetchError, match=r"exit status 1 without its outcome") as raised:
        fetch(checkpoint, tmp_path, deadline_s=DEADLINE_S, workers=1, endpoint=hub.url)

    assert [(miss.name, miss.fault) for miss in raised.value.missed] == [(climbing.name, FetchFault.NOT_DOWNLOADED)]
    assert folder_bytes(tmp_path, [FIRST, SECOND]) == {FIRST: FILES[FIRST], SECOND: FILES[SECOND]}
    assert "ValueError" in capfd.readouterr().err


def run_command(hub_url: str, folder: Path, model: str, *flags: str, shim: bool, xet_setting: bool = False) -> int:
    """The fetch command for `model` into `folder`, with `flags`, against the stand-in Hub, its exit status. With
    `shim` it runs as an operator runs it, `tools/fetch-checkpoint`, which sets the xet and telemetry switches itself;
    otherwise the module runs with telemetry off and the xet setting only when `xet_setting` is true."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("HF_")}
    environment |= {"HF_ENDPOINT": hub_url, "HF_HOME": str(folder.parent / "hf-home")}
    if shim:
        command: tuple[str, ...] = (
            str(find_root(Path.cwd()) / "tools" / "fetch-checkpoint"),
            model,
            str(folder),
            *flags,
        )
    else:
        environment |= {"HF_HUB_DISABLE_TELEMETRY": "1"} | ({"HF_HUB_DISABLE_XET": "1"} if xet_setting else {})
        command = (sys.executable, "-m", "pluralis.testing.fetch", model, str(folder), *flags)
    return subprocess.run(command, env=environment, capture_output=True, check=False).returncode


@pytest.mark.model
@pytest.mark.assertion("FETCH-2")
@pytest.mark.parametrize(
    ("model", "flags", "xet_setting"),
    [
        pytest.param("deepseek-ai/DeepSeek-V4-Pro-DSpark", (), True, id="a-model-with-no-pinned-checkpoint"),
        pytest.param(FLASH_0731.repo, (), False, id="without-the-xet-setting"),
        pytest.param(QWEN38_27B_ID, ("--stage", "0"), True, id="a-stage-of-a-model-without-a-stage-rule"),
        pytest.param(MIMO_V26_PRO_RL_ID, (), True, id="a-repackaged-variant-the-hub-does-not-hold"),
    ],
)
def test_the_command_refuses_before_any_request_reaches_the_hub(start_hub, tmp_path, model, flags, xet_setting):
    """A model the engine pins no checkpoint for, MiMo's repackaged variant, which the Hub doesn't hold, a stage of
    Qwen3.8-27B, whose checkpoint the engine pins but whose stage rule the fetch lacks, and a run without
    HF_HUB_DISABLE_XET=1 are refused with exit 2 before any request reaches the Hub. A fetch of an unpinned model
    would download files no load can check, one of a variant would ask the Hub for 149 files it lacks, one that took
    the Qwen stage would end in a traceback with nothing named, and one on the xet path can stall for tens of
    minutes on a rented box, as it did on wan-pp's."""
    hub = start_hub({}, repo=REPO, revision=REVISION)

    status = run_command(hub.url, tmp_path / "checkpoint", model, *flags, shim=False, xet_setting=xet_setting)

    assert (status, hub.requests) == (2, [])


@pytest.mark.model
@pytest.mark.assertion("FETCH-2")
@pytest.mark.parametrize("deadline", ["0", "-1", "nan", "inf"])
def test_a_deadline_that_bounds_nothing_is_refused_before_any_request(start_hub, tmp_path, deadline):
    """A `--deadline-s` of zero, below zero, not a number or infinite is refused at parse with exit 2 before any
    request reaches the Hub. Zero or less would end the fetch before it starts, and NaN or infinity would bound no
    download, so the box would pay for a fetch that a stalled download holds for ever."""
    hub = start_hub({}, repo=REPO, revision=REVISION)

    status = run_command(hub.url, tmp_path / "checkpoint", FLASH_0731.repo, "--deadline-s", deadline, shim=True)

    assert (status, hub.requests) == (2, [])


@pytest.mark.model
@pytest.mark.assertion("FETCH-2")
def test_the_command_asks_for_exactly_v4_flashs_pinned_files_and_keeps_none_with_other_bytes(start_hub, tmp_path):
    """Run as an operator runs it, the command asks the Hub for V4 Flash 0731's index and the 48 shards its table pins,
    under its repository at its pinned revision, and for nothing else. Served 64 bytes for each, it keeps none of them
    and exits 1. A command that fetched another revision or a file outside the table would fill the box with files no
    stage loads, and a shim that left out the xet setting would be refused on the box."""
    names = [FLASH_0731.index.name, *(shard.name for shard in FLASH_0731.shards)]
    hub = start_hub(dict.fromkeys(names, b"\x00" * 64), repo=FLASH_0731.repo, revision=FLASH_0731.revision)
    folder = tmp_path / "checkpoint"

    status = run_command(hub.url, folder, FLASH_0731.repo, shim=True)

    assert status == 1
    assert sorted(hub.gets()) == sorted(names)
    assert [name for name in names if (folder / name).exists()] == []


def wait_for_request(requests: list[tuple[str, str]], request: tuple[str, str], *, within_s: float) -> None:
    """Return once the stand-in's `requests` hold `request`, a (method, file name) pair, or once `within_s` seconds
    have passed, looking every LOOK_S."""
    give_up = time.monotonic() + within_s
    while request not in requests and time.monotonic() < give_up:
        time.sleep(LOOK_S)


@pytest.mark.model
@pytest.mark.assertion("FETCH-3")
def test_a_download_that_waits_without_bound_fails_by_name_at_the_deadline(start_hub, tmp_path):
    """Downloads answered 429 with a Retry-After of an hour, which the client sleeps out, end the fetch at its
    one-second deadline: every file is named with fetch_deadline, and the folder holds nothing, since the fetch removed
    its staging folder with what the stalled downloads left in it. Without the deadline the fetch sleeps for the hour,
    and without the removal every stopped fetch would leave its partial downloads on the box's disk. Every file
    stalls, so the outcome is the same however long the downloads' process takes to start."""
    hub = start_hub(FILES, repo=REPO, revision=REVISION, throttled=dict.fromkeys(FILES, 3600))
    started = time.monotonic()

    with pytest.raises(FetchError, match="fetch_deadline") as raised:
        fetch(CHECKPOINT, tmp_path, deadline_s=1.0, workers=2, endpoint=hub.url)
    waited = time.monotonic() - started

    deadline = FetchFault.DEADLINE
    every_file = [(INDEX, deadline), (FIRST, deadline), (SECOND, deadline)]
    assert [(miss.name, miss.fault) for miss in raised.value.missed] == every_file
    assert list(tmp_path.iterdir()) == []
    assert waited < 5.0


@pytest.mark.model
@pytest.mark.assertion("FETCH-3")
def test_two_fetches_into_one_folder_keep_every_verified_file_when_one_stops_at_its_deadline(start_hub, tmp_path):
    """Two fetches run into one folder at once. One, a download at a time, sleeps out a 429 asking an hour on the
    index, with both shards queued behind it; the other, started once that 429 is served, lands all three files. The
    first stops at its deadline (STALLED_DEADLINE_S), which leaves the other time to land its files first, and names
    all three with fetch_deadline; the other returns all three landed; and the folder then holds exactly the three
    files with their pinned bytes and `.partial`, which holds the locks the other fetch's renames took and nothing
    else. A fetch whose deadline removed every file it had no outcome for would delete the other fetch's verified
    files, and the other fetch would report as landed files the folder no longer holds. A first fetch whose process
    starts too slowly to ask for the index before its deadline names the same three files, so the outcome is the
    same however long a process takes to start."""
    stalled_hub = start_hub(FILES, repo=REPO, revision=REVISION, throttled=dict.fromkeys(FILES, 3600))
    hub = start_hub(FILES, repo=REPO, revision=REVISION)

    with ThreadPoolExecutor(max_workers=1) as pool:
        stalled = pool.submit(
            fetch, CHECKPOINT, tmp_path, deadline_s=STALLED_DEADLINE_S, workers=1, endpoint=stalled_hub.url
        )
        wait_for_request(stalled_hub.requests, ("GET", INDEX), within_s=STALLED_DEADLINE_S)
        landed = fetch(CHECKPOINT, tmp_path, deadline_s=DEADLINE_S, workers=2, endpoint=hub.url)
        with pytest.raises(FetchError, match="fetch_deadline") as raised:
            stalled.result()

    deadline = FetchFault.DEADLINE
    every_file = [(INDEX, deadline), (FIRST, deadline), (SECOND, deadline)]
    assert [(miss.name, miss.fault) for miss in raised.value.missed] == every_file
    assert [file.name for file in landed] == [INDEX, FIRST, SECOND]
    assert folder_bytes(tmp_path, [INDEX, FIRST, SECOND]) == FILES
    assert sorted(entry.name for entry in tmp_path.iterdir()) == sorted([*FILES, ".partial"])
    assert [entry.name for entry in (tmp_path / ".partial").iterdir() if not entry.name.endswith(".lock")] == []


@pytest.mark.model
@pytest.mark.assertion("FETCH-3")
def test_a_fetch_that_refuses_an_older_copy_never_deletes_the_verified_file_published_since(
    start_hub, tmp_path, monkeypatch
):
    """An older fetch's downloads read a changed copy of a shard and are held inside that read while the copy is
    removed and a newer fetch lands all three files; the older one then refuses the bytes it read, and its own download
    of the shard fails. The newer fetch's verified shard stays in the folder. A fetch that removed the name whose bytes
    it refused would delete the shard the newer fetch reported as landed, and the stage's load would find it missing.
    The hold is a wait inside hashlib's file digest, the read every refusal makes, released once the newer fetch has
    returned, so the order is the same however fast each step runs. A hold that ends by its timeout instead, or an
    older fetch whose outcome is not its own download missing, fails the test by name, since that run lost the order
    the test is about."""
    hub = start_hub(FILES, repo=REPO, revision=REVISION)
    empty_hub = start_hub({}, repo=REPO, revision=REVISION)
    (tmp_path / SECOND).write_bytes(b"\x00" + FILES[SECOND][1:])
    shard = Pinned(name=SECOND, size_bytes=len(FILES[SECOND]), sha256=hashlib.sha256(FILES[SECOND]).hexdigest())
    staging = tmp_path / ".fetch-older"
    staging.mkdir()
    reading, published = threading.Event(), threading.Event()
    released: list[bool] = []
    real_file_digest = hashlib.file_digest

    def held_file_digest(handle, digest):
        reading.set()
        released.append(published.wait(DEADLINE_S))
        return real_file_digest(handle, digest)

    monkeypatch.setattr(hashlib, "file_digest", held_file_digest)
    with ThreadPoolExecutor(max_workers=1) as pool:
        older = pool.submit(
            download,
            repo=REPO,
            revision=REVISION,
            files=[shard],
            folder=tmp_path,
            staging=staging,
            endpoint=empty_hub.url,
            workers=1,
        )
        try:
            assert reading.wait(DEADLINE_S), "the older fetch never reached its read of the changed shard"
            (tmp_path / SECOND).unlink()
            landed = fetch(CHECKPOINT, tmp_path, deadline_s=DEADLINE_S, workers=2, endpoint=hub.url)
        finally:
            published.set()
        older.result()
    older_outcome = read_outcome((staging / OUTCOMES).read_text(encoding="utf-8"))

    assert all(released), "the older fetch's read went on before the newer fetch had landed"
    assert [file.name for file in landed] == [INDEX, FIRST, SECOND]
    assert folder_bytes(tmp_path, [INDEX, FIRST, SECOND]) == FILES
    assert isinstance(older_outcome, Missed)
    assert (older_outcome.name, older_outcome.fault) == (SECOND, FetchFault.NOT_DOWNLOADED)


@pytest.mark.model
@pytest.mark.assertion("FETCH-3")
def test_an_interrupted_fetch_has_ended_its_downloads_before_the_interrupt_leaves_it(start_hub, tmp_path, monkeypatch):
    """A KeyboardInterrupt that reaches the fetch while its downloads' process sleeps out a 429 asking for an hour
    leaves the fetch only after that process is killed and waited for, so no download outlives an interrupted fetch.
    Without that, the process is still running when the interrupt reaches the caller, free to write into the folder.
    The interrupt is raised from the fetch's own wait once the Hub has answered the shard with the 429."""
    hub = start_hub(FILES, repo=REPO, revision=REVISION, throttled={FIRST: 3600})
    real_popen, real_sleep = subprocess.Popen, time.sleep
    children: list[subprocess.Popen[bytes]] = []
    interrupt = "the operator interrupts the fetch"

    def recorded(*args, **kwargs) -> subprocess.Popen[bytes]:
        children.append(real_popen(*args, **kwargs))
        return children[-1]

    def interrupt_once_throttled(seconds: float) -> None:
        if FIRST in hub.gets():
            raise KeyboardInterrupt(interrupt)
        real_sleep(seconds)

    monkeypatch.setattr(subprocess, "Popen", recorded)
    monkeypatch.setattr(time, "sleep", interrupt_once_throttled)
    try:
        with pytest.raises(KeyboardInterrupt, match=interrupt):
            fetch(CHECKPOINT, tmp_path, deadline_s=60.0, workers=2, endpoint=hub.url)
        returncodes = [child.returncode for child in children]
    finally:
        monkeypatch.undo()
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait()

    assert len(returncodes) == 1
    assert returncodes[0] is not None


TINY = CONFIGS["deepseek-v4-tiny"]
# why: the tiny V4's 8 layers cut as the ring cuts V4 Flash, the tail holding DSpark's weights
TINY_CUT = (range(0, 3), range(3, 6), range(6, TINY.n_layers))
EMBED, HEAD, DRAFTER = (f"model-{number:05d}-of-00011.safetensors" for number in (1, 10, 11))
LAYER_FILES = [f"model-{layer + 2:05d}-of-00011.safetensors" for layer in range(TINY.n_layers)]


def tiny_file(tensor: str) -> str:
    """The file of the tiny checkpoint that holds `tensor`: one per layer, the embedding's, the drafter's, and one for
    every other tensor (the output head, the final norm and the hyper-connection head)."""
    if tensor.startswith("layers."):
        return LAYER_FILES[int(tensor.split(".")[1])]
    if tensor.startswith("mtp."):
        return DRAFTER
    return EMBED if tensor == "embed.weight" else HEAD


TINY_INDEX = json.dumps(
    {"metadata": {}, "weight_map": {name: tiny_file(name) for name in weight_specs(TINY)}}
).encode()
TINY_FILES = {INDEX: TINY_INDEX} | {name: name.encode() * 3 for name in (EMBED, HEAD, DRAFTER, *LAYER_FILES)}
TINY_CHECKPOINT = Checkpoint(
    repo=REPO,
    revision=REVISION,
    index=PinnedFile(name=INDEX, size_bytes=len(TINY_INDEX), sha256=hashlib.sha256(TINY_INDEX).hexdigest()),
    shards=tuple(
        PinnedFile(name=name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        for name, data in sorted(TINY_FILES.items())
        if name != INDEX
    ),
)


@pytest.mark.model
@pytest.mark.assertion("FETCH-4")
@pytest.mark.parametrize(
    ("stage", "shards"),
    [
        pytest.param(0, [EMBED, *LAYER_FILES[0:3]], id="head-embedding-and-layers-0-to-2"),
        pytest.param(1, LAYER_FILES[3:6], id="body-layers-3-to-5"),
        pytest.param(2, [EMBED, *LAYER_FILES[6:8], HEAD, DRAFTER], id="tail-layers-6-7-head-drafter-and-embedding"),
    ],
)
def test_a_stage_fetch_asks_for_the_index_and_only_its_stages_shards(start_hub, tmp_path, stage, shards):
    """A stage fetch of the tiny V4's one-layer-per-file checkpoint asks the Hub for the index first and then only
    the shards its stage reads: the head stage the embedding's and its layers', a body stage its layers', the tail its
    layers', the output head's, the drafter's and the embedding's, which DSpark embeds through; each lands with its
    bytes and no other shard is asked for. A fetch of the whole checkpoint would spend a ring box's link and disk on
    every other stage's files, 167 GB on V4 Flash where a stage reads about a third."""
    hub = start_hub(TINY_FILES, repo=REPO, revision=REVISION)

    landed = fetch_stage(
        TINY_CHECKPOINT, TINY, TINY_CUT[stage], tmp_path, deadline_s=DEADLINE_S, workers=2, endpoint=hub.url
    )

    assert hub.gets()[0] == INDEX
    assert sorted(hub.gets()[1:]) == sorted(shards)
    assert sorted(file.name for file in landed) == sorted([INDEX, *shards])
    assert folder_bytes(tmp_path, [INDEX, *shards]) == {name: TINY_FILES[name] for name in [INDEX, *shards]}


# units: seconds a process reading the test index may take to end once it starts reading, far past what it needs
END_S = 5.0
# why: the index read in a process of its own, so a test can see it end, and kill it when it waits for ever
INDEX_READER = """
import json
import sys
from pathlib import Path

from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.testing.fetch import fetched_weight_map

spec = json.loads(sys.argv[1])
pins = [PinnedFile(name=name, size_bytes=size, sha256=sha256) for name, size, sha256 in spec["files"]]
checkpoint = Checkpoint(repo=spec["repo"], revision=spec["revision"], index=pins[0], shards=tuple(pins[1:]))
print("reading", flush=True)
fetched_weight_map(Path(spec["folder"]), checkpoint)
"""


def ended(process: subprocess.Popen[bytes]) -> tuple[bool, bytes]:
    """Whether `process` ends within END_S, and what it wrote to its error stream; one still running then is killed."""
    try:
        _, errors = process.communicate(timeout=END_S)
    except subprocess.TimeoutExpired:
        process.kill()
        return False, process.communicate()[1]
    return True, errors


@pytest.mark.model
@pytest.mark.assertion("FETCH-4")
@pytest.mark.parametrize(
    ("planted", "shown"),
    [
        pytest.param("fifo", b"not a regular file", id="a-fifo-without-a-writer"),
        pytest.param("longer", f"is {len(FILES[INDEX]) + 1} bytes".encode(), id="one-byte-past-its-pin"),
    ],
)
def test_the_index_a_stage_fetch_reads_is_refused_at_once_unless_it_is_the_pins_file(tmp_path, planted, shown):
    """A process reading the weight map of a folder's index, the read a stage fetch makes between its two downloads,
    refuses by the index's name and its size fault, and exits 1 within END_S of starting, an index that is a FIFO with
    no writer, as no regular file, and one a byte longer than its pin, by its size. A read that opened the index as a
    file would wait for a writer that never comes, and the stage fetch with it, past its deadline, wherever a FIFO took
    the verified index's place; one that read only the pin's length of it would take a longer index as the pinned
    one."""
    if planted == "fifo":
        os.mkfifo(tmp_path / INDEX, 0o600)
    else:
        (tmp_path / INDEX).write_bytes(FILES[INDEX] + b" ")
    spec = {
        "repo": REPO,
        "revision": REVISION,
        "folder": str(tmp_path),
        "files": [[file.name, file.size_bytes, file.sha256] for file in (CHECKPOINT.index, *CHECKPOINT.shards)],
    }
    process = subprocess.Popen(
        (sys.executable, "-c", INDEX_READER, json.dumps(spec)), stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert process.stdout is not None

    started = process.stdout.readline()
    finished, errors = ended(process)

    assert (started, finished, process.returncode) == (b"reading\n", True, 1)
    assert (CheckpointFault.FILE_SIZE_MISMATCH.value.encode() in errors, shown in errors) == (True, True)
    assert INDEX.encode() in errors
