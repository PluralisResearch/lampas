"""The checkpoint files a stage reads: the pinned shards that hold its tensors, by its checkpoint index's weight map.

Every plugin's load and the stage fetch take the files from here, so a stage's fetch brings the files its load reads
and no other. The tensors are the ones the model's plugin names for the stage (`ModelPlugin.stored_tensors`).
"""

from collections.abc import Collection, Mapping

from pluralis.engine.plugins.checkpoint import Checkpoint, CheckpointError, CheckpointFault, PinnedFile, name_list


def stage_files(checkpoint: Checkpoint, weight_map: Mapping[str, str], names: Collection[str]) -> list[PinnedFile]:
    """The pinned shards of `checkpoint` that hold the stored tensors `names`, by `weight_map`, its index's map, in
    name order: the files a stage's load reads. A tensor the map places in no file is refused by name."""
    unplaced = sorted(set(names) - weight_map.keys())
    if unplaced:
        detail = f"{checkpoint.index.name} places no file for {name_list(unplaced)}"
        raise CheckpointError(CheckpointFault.TENSOR_MISSING, detail)
    return [checkpoint.shard(shard) for shard in sorted({weight_map[name] for name in names})]
