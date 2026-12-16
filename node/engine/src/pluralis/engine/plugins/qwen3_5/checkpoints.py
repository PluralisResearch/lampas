"""The checkpoints the Qwen3.5 plugin loads, each pinned to one revision of its Hugging Face repository.

A record names the repository, the revision's commit and every file a stage may read, the coordinator's tokenizer
among them, with its size in bytes and its SHA-256, as the DeepSeek V4 plugin's records do. A shard's and the
tokenizer's are as the revision's tree lists them, since an LFS object id is the SHA-256 of its bytes, and the index's
SHA-256 is that of a copy whose git blob id equals the one the tree lists. The records are source files of the engine
package, which the engine build hashes (`config.ENGINE_BUILD`), so the build that every stage of a ring must run names
the weights its stages load, and the loader refuses any file whose bytes differ from its pin. Left out:
Qwen3.8-27B-FP8, whose checkpoint would come with a two-stage FP8 build.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.engine.plugins.qwen3_5.config import QWEN35_4B_ID, QWEN38_27B_ID

# why: transformers writes a sharded checkpoint's index under this name, and Qwen3.8-27B's shards are listed in it
INDEX_NAME: Final = "model.safetensors.index.json"
# why: the tokenizer file of a Hugging Face revision, in the tokenizers library's format
TOKENIZER_NAME: Final = "tokenizer.json"


def _shard(name: str, size_bytes: int, sha256: str) -> PinnedFile:
    return PinnedFile(name=name, size_bytes=size_bytes, sha256=sha256)


# why: Qwen/Qwen3.8-27B at the revision whose `config.json` the configuration copies, 18 shards of 55,563,006,776
# bytes in all, every tensor bf16
QWEN38_27B: Final = Checkpoint(
    repo="Qwen/Qwen3.8-27B",
    revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    index=PinnedFile(
        name=INDEX_NAME,
        size_bytes=112_216,
        sha256="77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df",
    ),
    shards=(
        _shard(
            "model-00001-of-00018.safetensors",
            3_966_730_552,
            "ba0ce20aae489ad196733da5064bcdf159a1fe84f53336648196e1ebb7751b1c",
        ),
        _shard(
            "model-00002-of-00018.safetensors",
            3_043_080_328,
            "06a148c01bfbe3faa14a5f184a7ff29a706f7ae1c8b2705d2058e26d17a001fb",
        ),
        _shard(
            "model-00003-of-00018.safetensors",
            2_542_796_952,
            "2e1bf62cbcd406eaa64b60d10353e1f0ef4039d0976e56f05cabe953454f9968",
        ),
        _shard(
            "model-00004-of-00018.safetensors",
            3_988_973_152,
            "511e34063187882659753c4d93f3859f93c019fd438d8813071921c81d9a3f1a",
        ),
        _shard(
            "model-00005-of-00018.safetensors",
            2_099_339_864,
            "635cb53446dc74f219740fc59e18b774f877b803b9722e289ca62575a6efa701",
        ),
        _shard(
            "model-00006-of-00018.safetensors",
            3_979_553_696,
            "0bc5214fac607f0e6cc92eec3789d4b8559410ef9fce66621ba8158e8410dae0",
        ),
        _shard(
            "model-00007-of-00018.safetensors",
            2_108_759_344,
            "80b0c49033e9a0d5762562aa12f4acdb7f54da586f3d0110f28c48d91cf07892",
        ),
        _shard(
            "model-00008-of-00018.safetensors",
            3_979_553_696,
            "7192c5b66185d3592927daabee1cc19e6f6e0ce75988ee20e824b624765fda79",
        ),
        _shard(
            "model-00009-of-00018.safetensors",
            2_108_759_344,
            "af3c48cc37af44f3db6ae0579baf019180d48d9c527caa0a1f03ff85813a56d8",
        ),
        _shard(
            "model-00010-of-00018.safetensors",
            3_979_553_696,
            "163490a76f3bea3a40855b7efc04ce6d27afaf1a34f0bbde495b9491f76457c9",
        ),
        _shard(
            "model-00011-of-00018.safetensors",
            2_108_759_344,
            "5f3ae1b948aeee39da77aec558e8236cd65fe4d7cb7686a76bb007acc563c6d8",
        ),
        _shard(
            "model-00012-of-00018.safetensors",
            3_979_553_696,
            "a3de1c7114677a8f5ac5c4892c90e8238ea5c1e2038c80e757dfc87c3902ca55",
        ),
        _shard(
            "model-00013-of-00018.safetensors",
            2_108_759_344,
            "06ab79a41f74c9c5cb734816feb0c7fc364104b227165ee7391231e1155aa02a",
        ),
        _shard(
            "model-00014-of-00018.safetensors",
            3_979_553_696,
            "4138ed94603065ba884bbcadedb04d7718bb40117e85e6f5c6fc5b9c05b7a85b",
        ),
        _shard(
            "model-00015-of-00018.safetensors",
            2_108_759_344,
            "69224e27b9de4e7dbf6fc936c6eaae08447bda3b80a6c31a871ab451173afd22",
        ),
        _shard(
            "model-00016-of-00018.safetensors",
            3_979_564_040,
            "73cb9a1089fb6155cb648609478d6633be8a5c7d9ca5a05bc8925ce8a553cefe",
        ),
        _shard(
            "model-00017-of-00018.safetensors",
            2_108_759_344,
            "beb51f01056142ac4984bd800507b0dd0fd18de57f8e9ef6ea41d1a3598983a8",
        ),
        _shard(
            "model-00018-of-00018.safetensors",
            3_392_197_344,
            "1d3479509e21494658f9b64d317f5ea8e55c4025d28c702d6c4d0b356ce8ea06",
        ),
    ),
    # why: the revision's tokenizer.json, its LFS object id the SHA-256 the tree lists
    tokenizer=PinnedFile(
        name=TOKENIZER_NAME,
        size_bytes=12_809_320,
        sha256="0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    ),
)

# why: Qwen/Qwen3.5-4B at the revision whose `config.json` the configuration reads, the model the nightly smoke ring
# runs (`.github/workflows/smoke-ring.yml`): two shards of 9,319,828,096 bytes, the second holding the vision encoder's
# tensors beside text layers, which no stage takes; every tensor stored in bf16 but each Gated DeltaNet's A_log and
# gated norm weight, stored in fp32 and served in bf16 (`weights.served_dtype`, `plugins.stored_forms`); the output
# head is tied to the embedding
QWEN35_4B: Final = Checkpoint(
    repo="Qwen/Qwen3.5-4B",
    revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    index=PinnedFile(
        name=INDEX_NAME,
        size_bytes=76_196,
        sha256="cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d",
    ),
    shards=(
        _shard(
            "model.safetensors-00001-of-00002.safetensors",
            5_329_398_688,
            "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
        ),
        _shard(
            "model.safetensors-00002-of-00002.safetensors",
            3_990_429_408,
            "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
        ),
    ),
    # why: the revision's tokenizer.json, its LFS object id the SHA-256 the tree lists
    tokenizer=PinnedFile(
        name=TOKENIZER_NAME,
        size_bytes=12_807_982,
        sha256="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    ),
)

CHECKPOINTS: Final[Mapping[str, Checkpoint]] = MappingProxyType({QWEN38_27B_ID: QWEN38_27B, QWEN35_4B_ID: QWEN35_4B})
# why: the licence each pinned repository's model card names at its pinned revision, as its front matter spells it
# (`license: apache-2.0` on Qwen3.8-27B's card at 1d4bf0f2 and on Qwen3.5-4B's at 851bf6e8), which the weights manifest
# records
LICENCES: Final[Mapping[str, str]] = MappingProxyType({QWEN38_27B.repo: "apache-2.0", QWEN35_4B.repo: "apache-2.0"})
# why: the SHA-256 of each pinned checkpoint's weights manifest in the weights store, by model id, as the publish
# printed it; a fetch from the store uses a manifest only when its bytes have this digest
MANIFESTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        # why: Qwen3.8-27B's manifest at 64 MiB chunks, Qwen/Qwen3.8-27B/1d4bf0f2.../manifest.json in the store,
        # 64,738 bytes, built from the 19 pinned files and published with them
        QWEN38_27B_ID: "4fd689b71e594d6dd6a3bd25ae16e2c46daa878ed35d563df5987522271b7d82",
        # why: Qwen3.5-4B's manifest at 64 MiB chunks, 11,090 bytes, built from its 3 pinned files on a rented RTX 3090
        # from the Hub's copies; a store without it sends every file to the Hub
        QWEN35_4B_ID: "82fe3d862dcd9508e0355205386d2535cd0e3cf1afee865e8b4572fed68d9ea6",
    }
)
