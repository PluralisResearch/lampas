"""A MiMo-V2 model's chat text: its revision's Jinja chat template, rendered as transformers renders it
(`plugins.chat_template`), then the revision's tokenizer.

The template is the revision's own `chat_template.jinja`, vendored byte for byte in
`plugins/vendor/mimo_v2/<repository name>/` (VENDOR-1), the same text as the `chat_template` of the revision's
`tokenizer_config.json`, which transformers' `apply_chat_template` renders when it's given no other. A request renders
with `add_generation_prompt` and no other variable. The template's one thinking switch writes `<think></think>` after
the generation prefix only when `enable_thinking` is false, so the render has thinking on and the prompt ends in
`<|im_start|>assistant\\n`, where the model writes `<think>` itself before its reasoning. An earlier assistant turn is
written with its reasoning between `<think>` and `</think>`, empty when the client kept none. The template refuses no
conversation. A toy configuration tokenizes with a byte-level tokenizer over its own vocabulary.
"""

from typing import Final

# why: the revision's chat template, whose git blob id, 92597ade0e30303fd06966e63f5983efd2d10d16, is the one the tree
# lists
TEMPLATE_FILE: Final = "chat_template.jinja"
# why: the prompt ends at the assistant's prefix, so the model writes the opener itself, first
REASONING_START: Final = "<think>"
REASONING_END: Final = "</think>"
# why: the added tokens of the revision's tokenizer that the template writes for text, in that tokenizer's id order
TOY_SPECIALS: Final = ("<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", REASONING_START, REASONING_END)
