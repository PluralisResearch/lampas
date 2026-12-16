# The fuzz lane

This lane runs the parsers against saved corpora. `corpus/frame/` is the frame decoder's seed corpus, with one file
per frame case of the contracts' golden corpus (valid, malformed, hostile and bound cases, written from their builders
in the test kit), and any input a fuzzer saves there later. `test_frame_corpus.py` replays every file as an ordinary
test (each must decode or be refused with a named `ContractError`), mutates the seeds with Hypothesis, and checks that
each seed still holds its builder's bytes. The `cargo fuzz` target `frame` (`node/transport/fuzz/`) starts from this
corpus in the nightly job; in this lane `pluralis-frame`'s corpus test replays the target's property over every file on
the stable compiler (FUZZ-4). Every crash input stays a test.

`tools/check fuzz` runs it, and `pytest --run-fuzz` collects this folder and nothing else. Rewriting the seeds after a
contract change is `uv run --no-sync pytest --run-fuzz --update-goldens -n 0`, refused when `CI` is set.
