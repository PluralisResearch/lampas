"""The contracts are the message formats that cross a process or a language.

Four of them, frame v1, the epoch manifest with the execution profile, the round record and the probe report, are
versioned and immutable, and golden bytes that Python and Rust both decode pin each. The chat request and the
endpoint's answers are OpenAI's wire format, whose JSON Schemas are generated and drift-checked, with no goldens. The
assertion registry, `contracts/assertions.toml`, sits beside this package and names every clause a test is the oracle
for.
"""
