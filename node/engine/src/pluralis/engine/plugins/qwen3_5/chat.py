"""A Qwen3.5 model's chat text: its revision's Jinja chat template, rendered as transformers renders it
(`plugins.chat_template`), then the revision's tokenizer.

The template is the revision's own `chat_template.jinja`, vendored byte for byte beside its configuration in
`plugins/vendor/qwen3_5/<repository name>/` (VENDOR-1). A request renders with `add_generation_prompt` and no other
variable, so thinking is on at the template's default reasoning effort, xhigh, and since the contracts package lets
through only a request whose last message is a user's or a tool's, the prompt ends in
`<|im_start|>assistant\\n<think>\\n`. The template's refusal, such as a conversation with no user query, is
`PromptRefusedError` with the template's fixed message. A toy configuration tokenizes with a byte-level tokenizer over
its own vocabulary, which also holds the xhigh sentence the template writes as one token, since that sentence alone is
otherwise 207 of a toy's 256 positions.
"""

from typing import Final

# why: the revision's chat template, whose git blob id, c0c686f9c38d70d179fb7b5f5aa7530bc913dda3, is the one the tree
# lists
TEMPLATE_FILE: Final = "chat_template.jinja"
# why: the prompt ends in `<think>\n`, so the model writes no opener of its own
REASONING_START: Final = None
REASONING_END: Final = "</think>"
# why: the sentence the template writes for its default reasoning effort, xhigh, which a toy holds as one token
XHIGH: Final = (
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider "
    "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
)
# why: the special tokens Qwen's template writes, in the toy's id order, then the xhigh sentence
TOY_SPECIALS: Final = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    REASONING_END,
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    XHIGH,
)
