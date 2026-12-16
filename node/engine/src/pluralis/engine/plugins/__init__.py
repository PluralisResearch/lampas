"""The model plugins are what each model gives the engine through `pluralis.engine.ports.ModelPlugin`.

The port's verbs map the plugin's: architecture_spec is `spec`, partition_spec is `check_partition`, state_kinds and
block_forward are the stage model's `new_state`, `release_state`, `run` and `prefill`; drafter_adapter, tokenizer and
capabilities join when a part reads them. Each model is a subpackage (`deepseek_v4`, `qwen3_5`). Four modules serve
them all: `partition` holds the refusal they share, `safetensors` reads a checkpoint file's header and a checkpoint's
index, `checkpoint` loads a stage's tensors from the files its pinned revision names, and `card` reads the sampling a
revision's card recommends.
"""
