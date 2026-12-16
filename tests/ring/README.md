# The ring lane

Three stage processes on the CPU, started from a manifest with the tiny DeepSeek V4 configuration, checked token for
token against a one-process reference on the same draw addresses, through a draft rejection, a stale frame and a
cancel. It drives real processes over real sockets, and it fakes none of our own code.

Its first tests check the model the stages run. `test_model_conformance.py` compares the DeepSeek V4 plugin's layer
code at the tiny configuration with DeepSeek's own reference model, vendored byte for byte under
`tools/testing/vendor/deepseek_v4/` and driven by `pluralis.testing.reference.deepseek_v4` on the plugin's seeded
weights. The test holds every position's logits within MARGIN-1 of the reference's float64 run and KERNEL-1's gate of
its bf16 run, in one stage and in three stages chained in one process, the chained stages also in calls of four
positions (MODEL-1), and again after verify chunks rewound by 1 to 4 positions (MODEL-2). It also covers the partitions
the plugin refuses (PARTITION-1). `test_drafter_conformance.py` compares the DSpark drafter's Markov-biased draft
logits with DeepSeek's `forward_spec` after commits of a ring's sizes, in a window still filling and in one that has
wrapped, within the error margins (MODEL-3): MARGIN-1 against the reference run in float64 from the same taps and
KERNEL-1's gate against its bf16 run, and the stage's taps the same way. It also checks that the drafter drafts a block
only when the block's own positions fit the rotary table and its verify row fits the context, as the frame codec
decides for the row (CONTEXT-1). MODEL-1 to MODEL-3 and CONTEXT-1 run at two tiny configurations, `deepseek-v4-tiny`
with bf16 weights and `deepseek-v4-tiny-quantised` with V4 Flash's weight formats (fp8 projections with an e8m0 scale
per 128 x 128 block, fp4 routed experts with one per 32 values, e8m0 activation scales), whose block-scaled GEMMs never
run on bf16 weights.

`test_capture_audit.py` checks on the CPU that each stage step, one position through every layer with each layer's
mixture of experts as an eager call inside it, can be captured as CUDA graphs. It runs the stage of all eight layers
over the context through a recorder at the backend's port. At two positions that share a stage key, it records the
step's aten program outside its eager calls, every argument and the address of every tensor the step reads but did not
make, and watches for any value moved from the device to the host. The two programs must be equal, neither may drain,
and the stage must run the step as one variant with one function, called with no argument and returning nothing, with
the same eager calls, each one function called with no argument and returning nothing (GRAPH-3), at both tiny
configurations. Its negative controls are the routed experts' host read and, inside the attention, the position moved
to the host with `.to()`, which on the CPU returns the position itself without an aten op, repeated by a tensor of
repeats, or indexed by `where` over a condition alone. The audit must report each.

`test_state_slots.py` checks the state slots a stage keeps for its sessions, at both tiny configurations, each
session's state taken from the real state pool. Every slot the pool hands a session holds a never-used state's values,
whether the stage made it for that session or an earlier session released it. A released slot gives the next session
rows within the error margins of DeepSeek's for its own prompt over the same tensors, each at the address it had
before, two sessions held at once, their positions run in turn, each get rows within them of their own prompt's, and
the stage refuses by name to run a slot it took back, another stage's slot or a value that is no slot (SLOT-1).

`test_qwen_model.py` compares the Qwen3.5 plugin at its tiny configuration with transformers 5.10.1's Qwen3.5 text
model, driven by `pluralis.testing.reference.qwen3_5` on the plugin's seeded weights in bf16 and in float64, a prompt
in the chunks a ring sends and every later token alone. It holds every position's logits within the error margins of
those runs (MARGIN-1 against float64, KERNEL-1's gate against bf16), in one stage, in three stages chained, to the end
of the context and for a one-token prompt (QMODEL-1); the rows each stage sends (QMODEL-2); rows in frames of K + 1 and
in frames of one, each against the reference (QVERIFY-1); the rows after a rejection at each draft index (QROLLBACK-1);
a row whose later drafts change (QDRAFTS-1); a prompt whole and in 64-position chunks, rows and state (QPREFILL-1); a
prompt in 64-position pieces against the same prompt in one call, rows and state within the kernel gate (QPREFILL-2);
the bytes each stage reserves per session (QSTATE-1); the rings the plugin refuses (QPARTITION-1); and the starts the
pool refuses a stage with a recurrent state (QREWIND-1). `test_qwen_drafter.py` compares the MTP drafter's draft logits
with vLLM's MTP forward over transformers' layers after commits of a ring's sizes, within the error margins (QMODEL-3),
and checks that it drafts a block only when the block's verify row fits the context, as the frame codec decides
(QCONTEXT-1), and `test_qwen_ring.py` runs three Qwen3.5 stage processes against the one-process ring, round by round
(QRING-1).

`test_drafter_order.py` runs each plugin's drafter, DSpark and the MTP layer, on the taps of its own one-stage tail and
checks the order the tail keeps. Each refuses by name a commit that starts ahead of or behind the first uncommitted
position, and the MTP layer also one whose tokens are not one per tap (DRAFTER-1). Each refuses a block anchored ahead of
or behind that position, and one anchored at position 0 before any tap is committed (DRAFTER-2).

`test_qwen_checkpoint.py` writes the tiny Qwen3.5's seeded weights, drawn from another seed than its configuration's,
in six shards laid out as Qwen3.8-27B's are at revision 1d4bf0f2: layers split across shards and mixed across the
ring's cuts, the vision encoder's tensors beside the first layers, the embedding in a shard of its own, and the index's
total size a float. Each stage loads exactly its own tensors from a folder of only the shards its index names for it,
each bit for bit as safetensors reads it, and reads past the rest, a bit flipped in a tensor it skips refusing that
shard by its digest; an index name the model lacks, a tensor the index places nowhere or a shard holds unnamed, and a
tensor of another dtype or shape are refused by name (QLOAD-1). The three stages and the tail's MTP drafter then give
logits and drafts within the error margins of transformers' model on the same files read by safetensors (QLOAD-2).
Through the process entry point, a Qwen3.8-27B stage started without its checkpoint refuses by the fault's own code,
and a stage of a build that pins the test's checkpoint, started with `--checkpoint-folder`, reports its load in
`engine.weights.loaded` (QLOAD-3). The same module holds the test kit's stage oracle, transformers' model cut at a
stage's layers and holding only that stage's tensors, to the whole model: two stage oracles chained give rows, logits,
taps and drafts within the error margins of the whole model's, and a stage of Gated DeltaNet layers alone, which
transformers' model cannot count positions for, is refused (QORACLE-1).

`test_v4_checkpoint.py` writes the quantised tiny model's seeded weights, drawn from another seed than its
configuration's, in V4 Flash 0731's stored formats and layout, one file per layer with a pinned index, and checks the
DeepSeek V4 plugin's checkpoint path against DeepSeek's own `convert.py` and `load_model` over the same files. A stage
holding every layer and DSpark holds DeepSeek's parameters bit for bit (LOAD-5). Each stage reads only the files its
index names for it, the tail the embedding's too, and the tail's drafter takes its stage's load without reading the
checkpoint again (LOAD-6). One decode row through the head and the tail so loaded, and the block the drafter drafts
from the tail's taps, give logits within MARGIN-1 of DeepSeek's model run in float64 on the converted files and
KERNEL-1's gate of its bf16 run, the drafter's from the same taps (LOAD-10). A tensor stored in a form its parameter
cannot take is refused by name (LOAD-7). Through the process entry point, a V4 Flash 0731 stage started without its
checkpoint, and a stage whose shard header is broken, each refuse by the fault's own code (LOAD-8). A stage of a build
that pins the test's checkpoint, started with `--checkpoint-folder`, loads from that folder and reports the load in
`engine.weights.loaded` before it starts (LOAD-9).

`test_stage_wire.py` runs one stage as its own process, `python -m pluralis.engine`, between two endpoints of the test
that play its predecessor and its successor over real sockets, the frames built and read by the test kit
(`pluralis.testing.frames`) independently of the engine's codec. The body stage forwards each frame with its plan, its
stamp and its own layers' rows bit for bit (STAGE-1), drops frames from a retired authority or an unplaced session
(FENCE-1), frees a released session's state alone (RELEASE-1), refuses malformed input by name and stops (REFUSE-1),
closes a QUIC link from an endpoint the manifest does not name (PEER-2), refuses a manifest of another engine build at
start (BUILD-1), refuses a greedy test ring's manifest unless it was started with `--test-ring`, before its plugin
loads anything, and serves every manifest its start allows unchanged (TESTRING-1), and writes only catalog events in
the envelope, with secret-shaped values masked, and refuses a record a stage of another schema version wrote
(TELEMETRY-1).

`test_stage_tls.py` runs the body stage the same way on TLS, holding for its go: an intruder with a key of its own that
dials it from the predecessor's address is refused in its handshake while the head's link opens, and after the go the
stage relays the head's frame, names the head's key as its peer and records the refusal by reason, source and count
(PEER-2); a stage stopped while it holds, or whose build fails once its weights load, still records the refusal
(PEER-4). A stage refuses a manifest that addresses any stage, its own or a neighbour's, for another transport before
it builds (PEER-5), a V4 Flash stage built in the test's process expects its predecessor before its weights load
(PEER-6), and a stage fails, with its operator's line on stderr, as `wrong_key` when its successor presents another key
than the manifest's (PEER-7), as `key_refused` when its successor expects another key than its own, and as
`closed_by_peer` when its successor refuses a handshake a relay on the path changed with an alert, its stdin closed
before its idle egress could see the close (STOP-2).

`test_stage_bind.py` starts a stage as its own process on an address it must refuse: TCP on every interface (BIND-1)
and TLS or QUIC on either family's unspecified address or the IPv4 one mapped into IPv6 (BIND-2). Each exits with status 1
before it binds or writes a ready line, with one `engine.process.failed` event naming the refusal and one line on
stderr naming the address and `--bind`.

`test_warm_up.py` starts the tiny V4's tail once as box setup's kernel warm-up starts a stage
(`pluralis.testing.warm_up.start_once`): under a manifest of the lane's cut whose other stages are endpoints of the test,
the stage reports ready, opens its link to its successor, takes its predecessor's and stops with exit status 0 once that
link closes. A start that fails raises `StageStartError` at once with the stage's exit status and its record's failure
reasons, read once it has ended: on cuda:99 with every status check returning only after the stage's exit, the order
that would lose a reason read before it, and with the stage killed by SIGKILL as soon as it reports ready, from the
warm-up's own status check before it has reaped the stage, where the transport's own errors would otherwise escape. A
tail given its own `TILELANG_CACHE_DIR`, or its own HOME with none set, has its start's files counted in that folder,
not in the test's, and a cache holding a folder that cannot be listed fails the start, naming that folder (WARM-2). The GPU half, on the same tail in V4 Flash's weight formats and on V4 Flash's real tail, is
WARM-1 in the gpu lane.

`test_codec.py` checks the stage's frame codec in this process. A frame written straight into a send buffer, with the
head and then the rows copied once from the tensor, has exactly the bytes that the test kit builds through the
contracts' `encode_frame`, over generated plans, stamps and rows (CODEC-1). `test_record_files.py` writes one event and
one round record through the production writers, which hold their files open, in a child process that then ends without
Python's cleanup, as a crash does; each line is in its file (DURABLE-1). One more child, with the cyclic garbage
collector paused, removes the file a first sink wrote and writes through a sink opened again on its path; the line is
in a new file there, since a record goes with its last sink.

`test_one_process.py` runs the tail and the coordinator in one process. One stage holds every layer, with the
coordinator on it, linked to itself over the memory adapter (`pluralis.testing.ring.one_process_ring`), and the test
calls the coordinator's endpoint directly. The endpoint refuses by name, before anything is issued, the requests the
engine cannot serve (ENDPOINT-1), and a request that names no temperature takes the profile's, 0 on a greedy test ring,
while one that names 0 is admitted at 0 on any ring (ENDPOINT-3). The committed tokens follow the target's rows. The
randomised probability integral transform of each token under its row, computed by running the committed sequence
through the same model as plain prefill, stays inside the DKW band of U(0, 1) for sampled drafts at top-p 1.0 and 0.7,
point-mass drafts, no drafts, and the first tokens of one-token sessions, each at the temperature where its planted
wiring defect moves the served law most (DIST-1). The bonus of each round that keeps every draft replays from its draw
address and its row. A setting at the card's temperature, where most rounds keep every draft, shows this in 10 rounds
or more (DIST-1). The round records count what the coordinator applied and the client received (RECORD-1). A session
that ends mid-block drafts nothing more, and a prompt that fills the context finishes at its limit (LIMIT-1). A result
whose identity names no plan in flight is dropped and changes nothing (FENCE-2). Once the coordinator has stopped,
which here happens because the stage refused a plan and closed its link with that plan in flight, every open stream has
ended, each new request is refused by name, and a cancel changes nothing (ENDPOINT-2). The node's record holds only
catalog events with its ids (TELEMETRY-1). This ring is the identity reference of the three-stage ring.

`test_ring_identity.py` runs the lane's partition as an operator would. The head [0, 3) and the body [3, 5) run as
stage processes and the tail [5, 8), with the coordinator, in the test process
(`pluralis.testing.ring.three_stage_ring`). Four sessions with prompts of 5, 17, 33 and 40 tokens, served one after
another, deliver the one-process ring's tokens, and every round record has the reference's plan, operation and rows,
with one stamp per stage. This holds over TCP under the sampled rule, the point-mass rule and K = 0 (RING-1), and over
Iroh QUIC, where each stage's inbound link also names its predecessor's endpoint id (RING-2). The ring's own records
witness a rejection at each draft index, a fully kept round and a rewind across a position where a compressed entry
completes. On a greedy test ring 16 sessions drafted at K = 3 and 4 at K = 1 by the three stages deliver the tokens
of plain decoding (K = 0) on the one-process ring, one for one (IDENTITY-3). The tiny model's unrelated drafter keeps no
draft at temperature 0 over its 512 tokens, so this check runs on the tiny V4 at eight tokens
(`deepseek-v4-tiny-vocab-8`), whose weight seed a search recorded in the test chose. There its drafts meet the
target's argmax often enough that the runs keep 1, 2 and 3 of 3 drafts and keep a draft followed by a bonus unlike it,
and the test asks for each of those rows.

`test_speculative_law.py` compares speculative decoding with plain decoding above temperature 0 on the one-process ring
of the same eight-token model. A run of sessions drafted at K = 3 and a run decoded plain, on other seeds, serve a
one-token prompt for five tokens a session, and at each position from the second to the fifth the two runs' token
counts give a two-sample chi-square statistic below the threshold of a nominal false-alarm rate of 1e-6 over the
four positions, from the statistic's chi-square limit (DIST-2). The module's docstring explains the threshold, why the
limit holds at these counts, and the power. At temperature 0.25 accepting a draft with min(1, q / p) or building the
residual from max(q - p, 0) fails it at the pull-request size; at the card's temperature 1.0 the tiny model's rows are
nearly flat, and the same defects reach the threshold only at the nightly size.

`test_cancel.py` cancels a session in the same ring while the prompt chunk that ends its prompt flies. The cancel
issues nothing while that plan flies, the session delivers nothing and ends cancelled, every stage frees all its
positions once and fences no frame, and the next session delivers what it delivers alone (CANCEL-2); the chunk's result
comes back after the cancel and is dropped with reason `session_ended`, changing no record (FENCE-2). A release sent
while the chunk flies overtakes it at a stage, which frees the session and then fences the chunk.

`test_ring_cycles.py` serves RING-1's four sessions, a few tokens each, through the lane's two rings built in the test
process, the one-process ring and the three-stage ring whose tail runs there, for the tiny DeepSeek V4 and the tiny
Qwen3.5, with the cycle collector off (`pluralis.testing.cyclic_garbage`). Once both rings are dropped, a collection
that keeps what it finds holds no tensor, so no reference cycle keeps a stage's weights, state slots or buffers past
its ring, where they would wait for the collector instead of being freed with their last reference (CYCLE-1). The same
file holds the helper to freeing what it found under a caller's own `gc.DEBUG_SAVEALL`: a tensor over a numpy array,
left to a cycle, has its storage freed once the helper returns, and the caller's flags come back (CYCLE-2).

## Running it

`tools/check ring` runs the lane in two steps. `pytest` runs the tests that check one part, and `slow` runs the tests
that serve whole sessions or run a reference over the whole context. The slow tests carry the `slow` marker, DIST-1,
DIST-2, RING-1, RING-2, CANCEL-2, FENCE-2's cancel case, CYCLE-1, MODEL-1's case to the context's end, MODEL-3's taps
and draft logits cases, DRAFTS-1 from position 61 and SLOT-1's two sessions among them, and each takes tens of seconds
on a 2-CPU runner. `--only pytest` or `--only slow` runs one step, and the registry join then names the other's ids as
missing; the quick tests of MODEL-1, MODEL-3, DRAFTS-1 and SLOT-1 carry their ids, so `--only pytest` skips their slow
cases unnamed.
`pytest --run-ring` collects this folder and nothing else, and no other run collects it. Every test here names its
clause with `@pytest.mark.assertion("ID")`, registered in `contracts/assertions.toml` for the ring lane.

On every pull request the whole lane runs in the python workflow's test job, under coverage, after the unit, contracts
and network lanes, so diff-cover reads its lines. The lint lane's coverage proof (COVERAGE-1) runs both its steps, each
collecting one test. DIST-1 runs there at its pull-request sizes, ten sessions a setting (200 to 400 tokens) and 120
first tokens, each case about a minute or less on a 2-CPU Linux runner under coverage, and each of the five wiring
defects the mutation check plants (the first token from the wrong row, q kept as the softmax for a point-mass draft,
top-p skipped on the target, the target rows off by one, the bonus drawn from the anchor's row) still turns it red. The
nightly workflow's ring job runs `tools/check ring --nightly`, which gives DIST-1 ten times the tokens, a hundred
sessions a setting and 1,200 first tokens, so each band narrows by the square root of ten. DIST-2 runs 150 sessions
a run at temperature 0.25 and 100 at the card's 1.0 on every pull request, and ten times as many in the nightly run,
where the planted defects also fail the setting at 1.0. The bound is 2,400 s a test and 8,400 s for the slow step.

The wall times below come from a 15-core Apple silicon machine with six workers. A 2-CPU Linux runner under coverage
computes the rows 6 to 8 times slower.

| run | wall time |
|---|---|
| `tools/check ring` | 34 s (91 quick tests in 20 s, 12 slow ones in 14 s); each quantised MODEL case that runs the whole 256-position context takes 10 to 14 s |
| `tools/check ring --coverage`, as CI runs it | 46 s |
| its slow step alone under coverage, two workers | 35 s; its slowest test, DIST-1's point mass, 9.2 s |
| `tools/check ring --nightly` | 165 s; DIST-1's cases 30 to 87 s |
| `test_speculative_law.py` alone, two workers, with the machine shared | DIST-2's settings at 0.25 and 1.0, 12 s and 6 s; with `--nightly`, 119 s and 57 s |
| IDENTITY-3 alone, two workers, with the machine shared | 8.4 s at K = 3 and 7.5 s at K = 1 |
