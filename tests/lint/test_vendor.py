"""The vendored third-party code against the upstream digests its provenance records (VENDOR-1).

MODEL-1 to MODEL-3 grade the plugin's layer code against `tools/testing/vendor/deepseek_v4/` and MMODEL-1 the MiMo-V2
plugin's against `tools/testing/vendor/mimo_v2/`, so an edit there would move the oracle under the tests that judge the
port; the engine's CUDA path runs DeepSeek's kernels from
`node/engine/src/pluralis/engine/kernels/vendor/deepseek_v4/`, vLLM's gated delta rule kernels from `.../vendor/
flash_linear_attention/`, the row-invariant matrix product from `.../vendor/batch_invariant_ops/`, SGLang's activation
quantiser and router gate from `.../vendor/sglang/`, vLLM's and SGLang's hyper-connection kernels, an extract of
upstream's lines, from `.../vendor/hyper_connections/`, vLLM's DeepSeek V4 attention norms, rotation and ring insert
from `.../vendor/vllm/`, and FlashInfer's sparse MLA headers with the bf16-math DSV4 decode kernel from `.../vendor/
flashinfer/`, so an edit there would serve kernels that are no longer upstream's (the quantiser's one change, V4's amax
floor, the router's trimmed launcher, the insert's programmatic dependent launch turned off and the bf16 kernel's two
new files are in their recorded bytes, and the provenance names them); the
coordinator's endpoint renders prompts with DeepSeek's chat encoding from `node/engine/src/pluralis/engine/plugins/
vendor/deepseek_v4/` and Qwen's chat template from `.../vendor/qwen3_5/`, so an edit there would serve prompts other
than upstream's; the transport builds noq-proto, the QUIC state machine under Iroh, from
`node/transport/vendor/noq-proto/`, so an edit there would run a QUIC stack that is no longer upstream's. Each
folder's `PROVENANCE.md` holds each file's upstream SHA-256 as a literal in its table; the check compares every file
of the folder with it, and the planted cases prove the check fails on one changed byte and on a file the table does
not name.
"""

import hashlib
import re
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
VENDOR = REPO / "tools" / "testing" / "vendor" / "deepseek_v4"
ENGINE_VENDORS = REPO / "node" / "engine" / "src" / "pluralis" / "engine" / "kernels" / "vendor"
ENGINE_VENDOR = ENGINE_VENDORS / "deepseek_v4"
GATED_DELTA_VENDOR = ENGINE_VENDORS / "flash_linear_attention"
ROW_INVARIANT_GEMM_VENDOR = ENGINE_VENDORS / "batch_invariant_ops"
SGLANG_VENDOR = ENGINE_VENDORS / "sglang"
HYPER_CONNECTION_VENDOR = ENGINE_VENDORS / "hyper_connections"
ATTENTION_NORMS_VENDOR = ENGINE_VENDORS / "vllm"
FP8_ATTENTION_VENDOR = ENGINE_VENDORS / "flashinfer"
MEGAMOE_VENDOR = ENGINE_VENDORS / "megamoe"
CHAT_VENDORS = REPO / "node" / "engine" / "src" / "pluralis" / "engine" / "plugins" / "vendor"
TRANSPORT_VENDOR = REPO / "node" / "transport" / "vendor" / "noq-proto"
QWEN_CONFIG_VENDOR = REPO / "tools" / "testing" / "vendor" / "qwen3_5"
MIMO_ORACLE_VENDOR = REPO / "tools" / "testing" / "vendor" / "mimo_v2"
PROVENANCE = "PROVENANCE.md"
# why: the ring lane imports the vendored model, so Python writes its bytecode beside it; git ignores the folder
BYTECODE_CACHE = "__pycache__"
BYTECODE_SUFFIX = ".pyc"
# why: a table row names the file in backticks first and carries the 64-hex digest in backticks in a later cell
ROW = re.compile(r"^\| `(?P<file>[^`]+)` \|.*\| `(?P<digest>[0-9a-f]{64})` \|")


def recorded(folder: Path) -> dict[str, str]:
    """The digest the provenance table records for each file it names."""
    lines = (folder / PROVENANCE).read_text(encoding="utf-8").splitlines()
    return {match["file"]: match["digest"] for line in lines if (match := ROW.match(line))}


def inventoried(relative: Path) -> bool:
    """Whether a file, by its path in the folder, needs a recorded digest. Every file does except the provenance table
    at the root and the bytecode Python writes into a `__pycache__` folder beside a module it imports."""
    bytecode = relative.parent.name == BYTECODE_CACHE and relative.suffix == BYTECODE_SUFFIX
    return relative != Path(PROVENANCE) and not bytecode


def mismatches(folder: Path) -> set[str]:
    """The files, by their path in the folder, whose bytes do not have their recorded digest, and the files only one
    side names; every file at any depth counts that `inventoried` names."""
    actual = {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*")
        if path.is_file() and inventoried(path.relative_to(folder))
    }
    expected = recorded(folder)
    return {name for name in actual.keys() | expected.keys() if actual.get(name) != expected.get(name)}


def flip_one_byte(path: Path) -> None:
    """Flip the lowest bit of the file's middle byte."""
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))


def add_unrecorded_file(path: Path) -> None:
    """Write a new module the provenance table does not name, its folder created if missing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"VALUE = 1\n")


@pytest.mark.assertion("VENDOR-1")
@pytest.mark.parametrize(
    "folder",
    [
        VENDOR,
        ENGINE_VENDOR,
        GATED_DELTA_VENDOR,
        ROW_INVARIANT_GEMM_VENDOR,
        SGLANG_VENDOR,
        HYPER_CONNECTION_VENDOR,
        ATTENTION_NORMS_VENDOR,
        FP8_ATTENTION_VENDOR,
        MEGAMOE_VENDOR,
        CHAT_VENDORS / "deepseek_v4",
        CHAT_VENDORS / "qwen3_5",
        CHAT_VENDORS / "mimo_v2",
        TRANSPORT_VENDOR,
        QWEN_CONFIG_VENDOR,
        MIMO_ORACLE_VENDOR,
    ],
    ids=[
        "the-oracle",
        "the-engine-kernels",
        "the-gated-delta-kernels",
        "the-row-invariant-gemm",
        "the-sglang-quantiser-and-router-gate",
        "the-hyper-connection-kernels",
        "the-attention-norms-and-insert",
        "the-fp8-state-sparse-attention",
        "the-wide-frame-routed-experts",
        "the-deepseek-chat-encoding",
        "the-qwen-chat-template",
        "the-mimo-configuration-and-chat-template",
        "the-transport-quic-state-machine",
        "the-qwen-configuration",
        "the-mimo-oracle",
    ],
)
def test_every_vendored_file_has_its_recorded_upstream_digest(folder):
    """Each vendored file is upstream's bytes. An oracle edited in place would let MODEL-1 pass against code that is no
    longer DeepSeek's, a kernel edited in place would serve under its upstream's name, a chat template edited in place
    would serve other prompts under its model's name, a QUIC state machine edited in
    place would carry every link under noq's name, and a file added without its provenance would be graded against
    nothing."""
    assert mismatches(folder) == set()


@pytest.mark.assertion("VENDOR-1")
@pytest.mark.parametrize(
    ("name", "plant"),
    [
        pytest.param("model.py", flip_one_byte, id="one-byte-of-the-reference-model"),
        pytest.param("extra.py", add_unrecorded_file, id="a-file-the-table-does-not-name"),
        pytest.param("extra/helper.py", add_unrecorded_file, id="a-nested-file-the-table-does-not-name"),
        pytest.param("extra/__pycache__/helper.py", add_unrecorded_file, id="a-module-in-a-bytecode-folder"),
        pytest.param("extra/PROVENANCE.md", add_unrecorded_file, id="a-provenance-table-below-the-root"),
    ],
)
def test_the_digest_check_names_a_changed_byte_or_an_unrecorded_file(tmp_path, name, plant):
    """The check above can fail. One flipped byte in a vendored file, or a new file in the folder or in a folder under
    it, is named by its path in the vendored folder, a source file in a bytecode folder and a provenance table below
    the root included."""
    copy = Path(shutil.copytree(VENDOR, tmp_path / "deepseek_v4", ignore=shutil.ignore_patterns("__pycache__")))
    plant(copy / name)
    assert mismatches(copy) == {name}


@pytest.mark.assertion("VENDOR-1")
def test_the_digest_check_leaves_out_the_bytecode_python_writes(tmp_path):
    """Importing the vendored model writes its bytecode into `__pycache__` beside it, which git ignores; a check that
    named that bytecode would fail wherever a ring test imported the oracle first."""
    copy = Path(shutil.copytree(VENDOR, tmp_path / "deepseek_v4", ignore=shutil.ignore_patterns("__pycache__")))
    add_unrecorded_file(copy / BYTECODE_CACHE / "model.cpython-312.pyc")
    assert mismatches(copy) == set()
