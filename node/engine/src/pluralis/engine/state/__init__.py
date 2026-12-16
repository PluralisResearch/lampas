"""Per-session state on this stage.

`StatePool` (`pool.py`) holds each session's state from its first row at position 0 until its release. Window and
compressor state sit in rings with K + 1 spare slots, so a rejected position is written again in the next round and
never restored, and the pool refuses a row the rings cannot serve.
"""
