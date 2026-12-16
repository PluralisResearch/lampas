# The gpu lane

The tiny DeepSeek V4 and the tiny Qwen3.5 with their kernels on one CUDA device. On a CUDA device the engine's
operators run DeepSeek's tilelang kernels and fast_hadamard_transform (`pluralis.engine.kernels.tilelang_v4`), and the
oracle runs DeepSeek's model over the same kernels. `test_tiny_gpu.py` holds:

- MODEL-1 to MODEL-3: the plugin on the CUDA backend with graphs, as a stage process builds it, at both tiny
  configurations (bf16 and V4 Flash's weight formats). Every position's logits one position at a time (one stage,
  three stages chained, the whole context) and the drafter's logits and taps equal DeepSeek's reference on the same
  GPU, bit for bit. Three stages chained in verify frames of four positions equal one stage in the same frames, and
  the rows after rewound verify chunks equal the same session's with other rejected tokens, bit for bit, the same
  kernels at the same width.
- VERIFY-1: a position's row inside a verify frame of K + 1 positions, which runs as one chunk, stays within the kernel
  gate of its row in a frame of one, with the same top-1 token, on the tiny model in V4 Flash's formats. Every kernel
  runs once over a frame's rows, so no bits are compared.
- RING-1: the head and the body as stage processes and the tail in the test process, all on the GPU, deliver the
  one-process ring's tokens on the same GPU.
- CYCLE-1: RING-1's two rings, a few tokens a session, leave no tensor to a reference cycle once they are dropped,
  and the collection that frees what cycles keep gives the CUDA allocator back no byte.

`test_chunk.py` holds the verify chunk on the tiny model, at both configurations:

- CHUNK-1: over a session with rewinds at frames of every width from 2 to 6 positions, on the graphs and eagerly,
  on a head and a tail, the rows each round keeps equal bit for bit those of the same session with other rejected
  drafts, since a chunk's rows round by their count and flip the tiny models' near-tied expert choices against the
  per-position loop; the graphs, with the compressor chains on side streams, give the eager chunk's rows and every
  state tensor bit for bit, the same kernels at the same width; a tail past a tap layer hands on its input's tap
  within the kernel gate of the loop's.
- DRAFTS-1: a row keeps its bits when any draft after it in the frame changes.
- PREFILL-1: an 80-token prompt in calls of 16 and of 13 positions on stages without prompt chunks, in calls of 20 with
  prompt chunks of 16 and in calls of 24 with prompt chunks of 24, which the stage cuts into prompt chunks at their
  multiples, pieces of K + 1 = 4 and single positions, then verify frames with rewinds, on a head and a tail fed the
  head's rows, on the graphs and eagerly: the head's streams, the tail's logits and its taps bit for bit equal to the
  same prompt run as its pieces, each through the step of its width, and the tail's logits within 4 times the error of
  DeepSeek's reference projection of the same rows, one fp32 product a piece, against an fp64 projection. The same
  prompt with every call reading no logits but the last call's last row, as the tail asks, gives the same taps, runs the
  output head once, over position 79's streams alone, and holds that row to the same kernel check.
- GRAPH-2's chunk arm: a capture past the bound refuses the frame.

`test_kernels.py` holds:

- KERNEL-1: each engine operator that runs one of DeepSeek's kernels against its CPU reference on random operands at V4
  Flash's shapes, and MiMo-V2's dense block-FP8 GEMM at MiMo-V2.6-Pro-RL's three FP8 projections, exact for the
  quantisers and the rotation and within a relative error of 0.02 and a cosine of 0.9999 for the rest; each case's
  exactness, error, cosine and median time go into the JUnit record (`out/gpu.xml`) as the test suite's property
  `kernel-1[<kernel>-rows-<rows>]`. The sparse attention runs FlashInfer's kernel over an fp8 state at V4 Flash's 64
  heads of 512, as its stages run it, and DeepSeek's kernel at the tiny model's heads.
- KERNEL-2: DeepSeek's sparse attention runs where the shared memory its kernel.py declares fits a block, and is
  refused before any launch, naming the fp8 state, at V4 Flash's 64 and V4 Pro's 128 heads of 512 on sm_120.
- TOPK-1: the ordered top-k on the GPU picks the CPU's indices where scores tie at the k-th place.
- REPEAT-1: a second call of each kernel these tests cover gives the first call's bits, a check that sees a kernel
  whose output follows the order its threads land when two calls land differently; `test_frame_margins.py`, the MiMo
  and Qwen kernel tests, the fp8 row writer's test and the three fp8 graph tests hold the same clause.

`test_fp8_wo_a.py` holds V4's output latent projection `wo_a` in fp8 (`kernels.fp8_wo_a`), which a stage runs only for
a model `config.FP8_WO_A` names, at V4 Flash's, V4 Pro's and the tiny quantised V4's shapes: each row's error at most
four times a reference's against two fp64 oracles (MARGIN-1), its bits on a captured graph an eager call's, repeated
and kept when later rows change (DRAFTS-1), and its output unchanged by the scale storage's padding rows, with one
launch of each kernel, both kernels bound at a V4 Flash 0731 stage's start and neither at a V4 Pro 0813 stage's
(KERNEL-1); and a stage of the tiny quantised V4 with `wo_a` in fp8, loaded in a process of its own on an empty DeepGEMM
cache, whose one-position frame and, at every K up to DSpark's block, verify frame of K + 1 that runs as one chunk add
no einsum to the cache, since its bind built one at every row count its frames take (V4WARM-1).

`test_deep_gemm_fp8.py` holds V4's dense fp8 projections on DeepGEMM's `fp8_gemm_nt` (`kernels.deep_gemm_fp8`), which a
stage's layers run only for a model `config.DEEP_GEMM_FP8_GEMM` names: a projection loaded with DeepGEMM's scales
launches DeepGEMM's GEMM at a shape and row count the bake-off served and DeepSeek's GEMM at any other or loaded without
them, a stage names the GEMM per shape, and a V4 Flash 0731 stage binds DeepGEMM's GEMM at its layers' shapes and not at
DSpark's `main_proj`, and a V4 Pro 0813 stage at none (KERNEL-1); a projection captured in a graph runs DeepGEMM's
kernels with no programmatic dependent launch, and gives an eager call's bits, the same bits twice and its earlier rows
when later rows change (DRAFTS-1); and V4 Flash 0731's kernels, bound in a process of its own on an empty DeepGEMM
cache, leave no GEMM for a served projection's first call at any Flash frame width to add to the cache, since the bind
built each at every row count a frame takes (V4WARM-1). Its KERNEL-1 cases at V4 Flash's and V4 Pro's served shapes
are in `test_kernels.py` and its MARGIN-1 case in `test_frame_margins.py`.

`test_fp8_attention_state.py` holds V4's attention over an fp8 attention state (`kernels.fp8_ds_mla`), which a stage
holds only for a model `config.FP8_ATTENTION_STATE` names, at V4 Flash's and V4 Pro's heads at ratio 0, 4 and 128 and in
a DSpark block: the row writer's and vLLM's quantising insert's codes and scales against `act_quant`'s rule, at the 1e-4
floor and at a block's largest magnitude of 448 times a power of two among others, FlashInfer's bf16-math attention
against DeepSeek's computation in plain torch on the values the state holds, a window-only, a ratio-4 and a ratio-128
layer over the fp8 state against the same layer over the bf16 state, a DSpark block over fp8 windows against bf16
windows, and the fp8 state's kernels bound at a V4 Flash 0731 and a V4 Pro 0813 stage's start (KERNEL-1); that layer
captured in a graph, its bits an eager call's, repeated and kept when later rows change, and the changed rows an eager
call's on a fresh state (DRAFTS-1); and that layer's frame from a rewind over rejected drafts that closed a window, its
rows and every byte of its state against the same frame after other rejected drafts (CHUNK-1). Its MARGIN-1 cases are in
`test_frame_margins.py`.

The tiny Qwen3.5 runs on the same device through its own CUDA kernels, which are vLLM's Triton gated delta rule kernels,
vendored in `kernels/vendor/flash_linear_attention/` with every autotuned kernel pinned to one configuration,
thinking-machines' row-invariant GEMM, and torch's convolutions and eager attention. Its oracle is transformers' model
on the same GPU with the same kernels bound in. `test_qwen_gpu.py` holds:

- QMODEL-1 to QMODEL-3: the plugin against the oracle, bit for bit. It checks every position's logits (one stage, three
  stages chained, three stages chained in decode frames of every width from 1 to K + 1, the whole context, a one-token
  prompt), the rows the head and the body send, and the MTP drafter's logits and taps; QMODEL-1 also holds the oracle
  to the device's kernel bodies, which it records as they run.
- QVERIFY-1: a row inside a decode frame of 2 to K + 1 positions, which runs layer by layer on CUDA with every matrix
  product over the row, equals its row in a frame of one.
- QROLLBACK-1: after a round with rejections, the kept rows and every later row, frames of one, two and three positions
  after a partly kept round among them, equal the oracle's one-token decode.
- QPREFILL-1: a prompt in 64-position chunks gives the oracle's rows and Gated DeltaNet states under the same chunks.
- QPREFILL-2: a prompt in 64-position pieces gives rows, recurrent states and convolution windows within the kernel
  gate of the same prompt prefilled in one call, each row with the same top-1 token, at 130, 129 and 192 positions.
- QDETERMINISM-1: two processes (`python -m pluralis.testing.qwen_rows`) compute the same logits, slots, windows and
  kernel configurations.

`test_qwen_kernels.py` holds QKERNEL-1, each Qwen operator with a CUDA arm against its CPU reference on random operands
at the tiny model's and Qwen3.8-27B's shapes, within a relative error of 0.02 and a cosine of 0.9999. Each case's
exactness, error, cosine, median time and device, and a chunk case's kernel configurations, go into the JUnit record as
the test suite's property `qkernel-1[<case>]`. The median times a call over operands placed beforehand, and QKERNEL-2
holds a recurrent case's call to writing the slot bank it was handed, so the time holds no copy of the bank.

`test_mimo_kernels.py` holds MKERNEL-1, MiMo-V2's layer kernels (our Triton norm and router, the dense block's
quantiser, and DeepSeek's block-FP8 GEMM) against their torch arms on the CPU and the same operators in float64, on
random operands at MiMo-V2.6-Pro-RL's shapes: each row's largest error at most four times the torch arm's, at 1, 2, 4,
6, 8, 16 and 32 rows, the router also at 33, 128 and 512 and the norm at 512. A row holding a NaN leaves the norm with
NaN where the torch arm's rows hold it. The routed experts run on the fused kernel, `test_fused_experts.py`'s. The dense
GEMM, DeepSeek's `fp8_gemm_kernel` over fp32 scales, also has KERNEL-1 cases at MiMo-V2.6-Pro-RL's three projection
shapes in `test_kernels.py` and a MARGIN-1 case in `test_frame_margins.py`, at 1, 4, 6 and 32 rows.

`test_fused_experts.py` holds the fused routed experts (`kernels.fused_experts`), which every routed layer of a CUDA
stage runs, at V4 Flash 0731's, V4 Pro 0813's, MiMo-V2.6-Pro-RL's and the tiny MiMo checkpoint's shapes over a bank of
48 random experts in MegaMoE's layout, each frame picking among 16 across the grouping's 32-id scan step: ROUTED-2, the
routed sum within the kernel gate of an fp64 oracle at 1 to 128 rows, on one set of experts and with no expert shared,
and each row within 4 times the model's reference at 1, 4, 6, 8 and 32 rows, both floored at half a bf16 ulp of the
row's largest oracle value, since every path rounds each slot to bf16 before the routed sum; ROUTED-3, a call's bits
again after calls at other widths and at a wide T over the whole bank, with every buffer it writes set to NaN before it
and every fixup counter back at zero, earlier rows' bits kept when later rows change, and a CUDA graph's replay of the
eager bits, also on a second frame's operands, with fc2 by programmatic dependent launch and without; ROUTED-4, every
intermediate bit for bit on a frame whose every product and sum is exact; ROUTED-5, each random 32 block's partial from
the block-scaled MMA, through fc2's own stage copies (`fused_experts_partials.cu`, built after the kernel's source),
bit for bit as DeepSeek's fp4_gemm computes it.

`test_mimo_attention.py` holds MKERNEL-1's attention rows: the attention of a global and of a window layer, with its
rotary embedding and cache write, in one launch of its Triton kernel and a merge launch where it splits the context
(`kernels/mimo_attention.py`), against its torch arms and float64 at MiMo-V2.6-Pro-RL's shapes, at 1, 2, 4, 6, 8, 16
and 32 rows: the attention's rows and the written cache rows by the kernel rule, every other cache row by its bits, for
frames ending at key counts on both sides of the points where a width's split of the context grows its runs by a block,
up to 8,192, and on a window layer across its ring's end.

`test_mimo_drafts.py` holds DRAFTS-1 and MSLOT-1 on CUDA: the tiny MiMo's whole model on one GPU stage, two sessions
through MSLOT-1's sequence of frames with replaced drafts and rewinds, every kept row's logits equal bit for bit.

`test_mimo_warm_up.py` holds MWARM-1: the tiny MiMo's whole model, loaded as one stage on the GPU, builds no Triton or
tilelang kernel on a frame of any width from 1 to 32 positions, since its load ran one of each.

`test_qwen_devices.py` holds QDEVICE-1. The vendored kernels build some candidates from the GPU when they import, so a
fresh process (`python -m pluralis.testing.qwen_host`) is shown a host whose cuda:0 is a recorded A100 or H100 before
the box's own GPU, and the kernels it loads for cuda:1 must hold the candidates and pins of the same GPU alone.

`test_qwen_report.py` holds QREPORT-1. A Qwen3.5 stage process on the GPU reports its device and every vendored kernel
with its configuration before `engine.process.started`, a launched chunk kernel runs the configuration its report
names, and a stage started with an FLA variable that changes a kernel refuses to start as `kernel_mismatch`, as does a
tiny V4 stage started with any of Triton's settings that change a kernel's arithmetic (the composition root's
`ARITHMETIC_KNOBS` and `ARITHMETIC_VARIABLES`) at a value other than an unset variable's, `TRITON_PLUGIN_PATHS` aside,
and a stage built in the test's own process while Triton holds two of them set in code and reports
`TRITON_PLUGIN_PATHS` set, which runs only there, since Triton loads its plugins as it imports. The image rule behind
the device report runs in the unit lane (`node/engine/tests/test_kernel_image.py`).

`test_frame_path.py` holds the frame path between the GPU and the transport's page-locked buffers, on memory links
whose two sides the CUDA backend pins as the engine pins its links:

- COPY-1: rows on the GPU copied into a send buffer reach the receiver as the bytes the host path writes for the same
  plan, rows and stamps, and the receiver's copy puts the same bits on its GPU (Hypothesis over plans and bf16 bit
  patterns).
- COPY-2: a send buffer cannot leave while the copy of its rows from the GPU is pending.
- COPY-3: the GPU path writes a frame into a send buffer that is not zeroed first, and the frame still arrives with
  every byte its own, in a buffer its last user left all 0x00 and in one it left all 0xFF (Hypothesis).
- COPY-4: a received frame, its buffer and its credit stay out of the pool while its rows are copied to the GPU.
- PIN-1: a pinned link's buffers are page-locked until the pin closes, and a buffer the CUDA runtime refuses ends the
  pin by name with the buffers locked before it unlocked. The time to lock a production link's two sides goes into the
  JUnit record as `pin-1[production-link]`.

COPY-2 and COPY-4 queue a GPU sleep of about a second ahead of a copy, so the copy is still pending when the case
looks.

`test_engine_pins.py` holds PIN-2. A stage of the tiny V4 on the GPU, linked to itself over the memory adapter, whose
serving is cancelled while the CUDA runtime still page-locks one of its link sides, ends cancelled once that side's pin
has opened, with no buffer left page-locked, whether the successor's pin held or the predecessor's in the ingress
thread. The one stand-in is torch's binding of the CUDA runtime, which passes every call on to the runtime and holds
the side's first registration until the loop pass that throws the cancellation into `serve`.

`test_graphs.py` holds the decode steps captured as CUDA graphs. A CUDA backend made with graphs captures each stage
step, one position through every layer with each layer's mixture of experts eager between two graph parts, when the
stage loads, and replays it at every position:

- GRAPH-1: the stage of all eight layers on its graphs gives the eager twin's logits and taps at every position of the
  context and leaves every state tensor as the twin leaves it, bit for bit, at both configurations.
- GRAPH-2: a capture past the bound on live graphs is refused at load and in mid-serve, and the report names exactly
  the live graphs, none once their stage is gone; a tail built by the composition root emits every graph, every eager
  family, the drafter's among them, and both streams.
- GRAPH-5: a capture that fails inside its step ends its graph part, and the backend serves eager calls and later
  captures with the garbage collector enabled again.
- SLOT-1: sessions one after another on a recycled slot, then two at once on slots 0 and 1, get DeepSeek's rows on
  their graphs.

A watched backend records the address of every tensor a graph step's closure reaches at its capture, the slot's
tensors and the layers' weights and rotary tables, and checks each tensor the closure reaches before every replay, as
TensorRT-LLM's runner checks its static buffers at each replay.

`test_production_path.py` holds GRAPH-6. The ring lane's three stages of the tiny V4 run frames through
`Stage.execute`, decoded from and written into page-locked memory links, on a backend with graphs and on its eager
twin, a second session's first frame making and capturing a new slot while serving among them, and every stage's
output of every frame is the same bytes on both. Each stage's times by frame kind, the stream handoff, the row copies
of a V4 Flash verify frame and their shares of the round and copy budgets go into the JUnit record as
`production-path`; `python -m pluralis.testing.profiling.production OUT` writes the same measurement on its own.

`test_streams.py` holds STREAM-1. The CUDA backend runs a frame's work on its operation's stream, decode at the
device's greatest priority and prefill at its least, inside `priority`, whose opening waits for the stream then
current and whose closing makes that stream wait for the frame. Rows written inside the context behind a GPU spin reach
the host through the egress's copy as written, rows written before it behind a spin are what the frame reads, and a
body stage's frame through `Stage.execute` comes out in memory the caching allocator made for a stream of its
operation's priority.

`test_profile_workload.py` holds the profile's frame-hop workload and the tail-round measurement:

- PROFILE-6: a measurement that raises while a worker thread launches kernels beside it ends its process with that
  error, once the worker has stopped. The case runs the measurement in a process of its own, since a worker left
  running would keep that process alive.
- PROFILE-7: the profile's hop through a link of the Iroh adapter on the loopback carries a 6-position verify frame's
  and a 256-position chunk's rows from the GPU, through noq's send, onto the GPU bit for bit.
- PROFILE-8: a case of the tail-round measurement (`python -m pluralis.testing.profiling.tail_round --out DIR`, the
  sampler's round on the GPU at V4's vocabulary, against its bound of 2% of the measured round) serves every measured
  round through the tail with its K drafts verified, at the tiny model's vocabulary.

`test_sampler_gpu.py` holds the sampler on the GPU (`sampling/device.py`, `sampling/graphs.py`):

- RNG-5, the CUDA arm: the draw chain over int64 tensors on the GPU gives the scalar chain's draws.
- SAMPLER-14: the integer map and the round's decisions are the declared rules exactly on CUDA, on SAMPLER-5's 16-bit
  draws, an 8-point grid of SAMPLER-6, the residual's two corners and a residual drawn at its own offset; the
  processed rows at V4's 129,280 tokens agree with the CPU's within 1e-13 relative, keep the same tokens in
  logit-then-id order and give the same bits twice; a point-mass law sits at the lowest tied argmax, and at
  temperature 0 the rows are the CPU's point masses bit for bit; and the captured calls' replays, a window of draws
  among them, give the eager calls' bits, one sampler's graphs meeting other temperatures, temperature 0 among them,
  and top-p values in turn.
- TAIL-1: the tiny V4's tail at K = 0, and a stand-in drafter's block at K = 3, run under torch's synchronisation
  debug mode set to raise and commit and draft the CPU's tokens; the tiny V4's DSpark drafter drafts K = 3 under the
  same mode from its first slot's proposal to its return, since its pass before that routes on the host. A first call
  captures the graphs outside the watch, since a capture waits for its stream once.
- TAIL-3: a tail stepped from a fresh thread, as the engine's worker steps it, captures its sampler calls without
  making torch's process-wide default capture stream; and on a box of two GPUs of one model, a tail on cuda:1 stepped
  from a fresh thread, whose current device is cuda:0, commits and drafts what a tail on cuda:0 does, a case a box of
  one GPU skips.
- TAIL-4: a DSpark block whose window holds a NaN tap is refused with `NonFiniteLogitsError`, eagerly and from captured
  proposals, with every slot after the refused one embedding a valid index.

`test_tail_window_gpu.py` holds TAIL-5's CUDA arm: a 40-token prompt prefilled through the quantised tiny V4's tail,
whose drafter runs its steps in graphs as V4 Flash's does, commits only the 16 positions DSpark's window keeps, runs the
commit step's graph 16 times against the 40 of a twin state that committed every position, and its windows and first
block's logits equal the twin's by bits (`pluralis.testing.tail_window`, which the ring lane runs on the CPU).

`test_oracle_indexer.py` holds ORACLE-2. At V4 Flash's indexer shape (64 heads of 128, the top 512 of 2,048 entries)
cuBLAS gives a visible entry's score other bits when the indexer's read changes width, so the oracle's indexer reads
the plugin's width at decode. A three-layer model with V4 Flash's indexer and the tiny model's other parts runs the
oracle's indexer against the plugin's for 1,100 positions, and each position's picks must agree lane for lane. The
tiny shapes cannot show the effect, which is why this test runs at V4 Flash's width.

`test_oracle_attention.py` holds ORACLE-4. The oracle's sparse attention is DeepSeek's own `sparse_attn` wherever the
shared memory it declares fits a block, by the engine's own test (`tilelang_v4.deepseek_fits`), and the test kit's
plain-torch transcription of it elsewhere. At V4 Flash's 64 heads of 512 DeepSeek's kernel declares 204,800 B a block,
which sm_120 does not give, and the plugin attends over its fp8 state with FlashInfer's kernel there, so the oracle
never runs the plugin's attention kernel and MODEL-1 checks it. The test holds the oracle to DeepSeek's kernel at the
tiny model's heads and to the transcription at V4 Flash's and V4 Pro's, bit for bit, on whatever GPU the lane runs
on.

`test_teacher_gpu.py` holds TEACHER-3's tiny arm: the reference's batch loop on DeepSeek's CUDA kernels decodes three
prompts in one batch, and each row goes on record against the row DeepSeek's reference gives the prompt alone on the
same GPU, with each router flip (`teacher-3-tiny-gpu`). A batch rounds a row otherwise than a call of one, and on the
bf16 tiny that breaks a near tie between two experts now and then, so the test holds the bug's signatures instead of a
margin on every row: a row past a relative error of 0.05 or a cosine of 0.999 with no flip behind it, or behind a first
flip whose router inputs part by more than that (JUMPFLIP-1's check), a value that isn't finite, a row nearer another
position's or prompt's row than its own, and a continuation that isn't its rows' argmax.

`test_flash_teacher.py` holds TEACHER-3 on V4 Flash 0731's real checkpoint, in the checkpoint step of a run that also
names the whole-model teacher-forcing reference's run folder, its frozen noise floor and the calibration frozen from
the floor's two runs (`--teacher-reference DIR --teacher-floor FILE --teacher-calibration FILE`); a run without them
skips it. The reference
(`python -m pluralis.testing.reference.deepseek_v4_whole generate`) is DeepSeek's model sharded over a box's GPUs and
decoding its prompts in batches as generate.py does. On the continuation rows of the shortest prompt of each class,
the stage oracle (`ReferenceStage` at the cut [0, 14), [14, 28), [28, 43), each stage in turn on one GPU, fed one token
at a time) must pass the validation rule's model check against them: no decisive disagreement at the calibration's
δ, and the KL median, KL p99 and mean |dNLL| each at most three times the floor's. Each row's KL, largest logit
difference and top-two gap's change go into the JUnit record as `teacher-3`, beside the floor's statistics.

`test_v4_stages.py` holds MODEL-1, KERNEL-1, MEM-1 and GRAPH-2 on a V4 model's real checkpoint, the lane's checkpoint
step, which runs only when the lane is given the checkpoint's folder (`tools/check gpu --checkpoint-folder DIR`, a
folder that `tools/fetch-checkpoint MODEL DIR` fills), for the model whose pinned index the folder holds: V4 Flash 0731
on the cut [0, 14), [14, 28), [28, 43), or V4 Pro 0813 on its eleven stages, [0, 5), six layers a stage to 59, and
[59, 61). Each stage loads in turn onto the GPU from its files, dropped from the page cache first so the load reads the
disk, and its load's report and the GPU's memory go into the JUnit record (`out/gpu-checkpoint.xml`) as
`stage-load[stage-<i>]`:

- KERNEL-1: every fp8 projection of the stage's blocks and the fp4 projections of three routed experts of each, on
  the GPU at 1, 6 and 128 rows, and on V4 Flash each projection of its layers DeepGEMM serves, as the stage runs it on
  DeepGEMM's GEMM at each of 1, 6, 32 and 128 rows it serves, against their CPU references within KERNEL-1's bar; each
  GEMM's worst case is the record's `kernel-1-real[stage-<i>]`.
- MODEL-1: the rows of the stage as a stage process loads it (`load_stage`, at its test rings' K and prefill chunk, on
  the fastest levers its experts take) over a sequence of about 4,100 tokens on one session, run on its CUDA graphs,
  its first 32 positions a prompt chunk through the stage's prefill, then verify frames of every width from 2 to K + 1,
  K the model's test rings' (5 on V4 Flash and V4 Pro), with rewinds across positions 127, 639, 4,099 and, on V4
  Flash, 2,051 (CHUNK-1's widths and boundaries), every frame's rows, rejected drafts included, against those of
  DeepSeek's reference cut at the same layers (`ReferenceStage`), loaded once the stage is freed from the same files
  through DeepSeek's convert.py and fed the same frames one token at a time, rewound by putting its caches back: a
  frame narrower than K + 1, which runs one position at a time, bit for bit, and a full frame of K + 1, which runs as
  one chunk, within the kernel gate, the tail's logits with the same top-1 token. The body, the tail and their
  reference cuts take each frame's rows of the stage before, as a ring's stages pass a frame on.
- MEM-1: the plugin's turn, its load from cold files, KERNEL-1, its load again as a stage process loads it, the frames
  on one session and the whole menu, runs with the caching allocator capped from before the first load at the stage's
  weights, MAX_SESSIONS sessions' state and the excess the card's measured run took for the model
  (`pluralis.engine.plugins.memory`), less the bytes in use outside the allocator, so the CUDA graphs' private pool,
  the served levers' workspace and the drafter's slots come out of the same budget. The menu holds MAX_SESSIONS
  sessions at once, one a slot, and each slot two sessions in turn, each a prompt in calls of the prefill chunk and
  then verify frames of K + 1 positions from every start of a stretch, so each slot meets every key
  `variants.slot_keys` names; on the tail a drafter session beside each of the last two commits its prompt's taps and
  drafts one block. With the menu live, the allocator's peak and the bytes outside it are held to the weights, the
  state and the card's headroom, the excess and the drift margin (`pluralis.testing.memory_budget`), and a turn that
  runs out of memory under the cap stops the step with its figures (`TurnOutOfMemoryError`). A card no run measured is
  refused by name unless the run is a measuring one, which names the excess it caps at
  (`PYTEST_ADDOPTS=--measure-headroom-bytes=BYTES`, or `lampas box run --measure-headroom-gib`); each stage's
  `mem-1[stage-<i>]` record keeps what it took past its weights and state with the menu live, and the largest becomes
  the card's row, beside the allocator's own counts (`allocator`) and the same figures at the end of the one session's
  frames (`one_slot`).
- GRAPH-2's real-stage arm: with the menu's last sessions held, the stage's backend, bounded at the graphs the plugin
  counts for the stage (`graph_count`), holds live exactly the graphs of every key `variants.slot_keys` names at each
  slot, by family and key, and on the tail the drafter's commit and draft steps of each slot, as many as the bound; a
  bound that undercounts refuses the capture past it and stops the step. The count is the load record's `live_graphs`.

A model's stages run in one module fixture, in order, so the step's bound per test covers the whole checkpoint.

`test_flash_files.py` holds LOAD-12 end to end on V4 Flash 0731's real files, in the same step: the 15 files of the
head stage of the cut, 51.2 GB, read onto the GPU through the loader's page-locked buffers with every tensor they hold
taken, and each file's SHA-256 recomputed from its length prefix and header on the disk and its tensors' bytes as the
GPU holds them, which must give its pin. The loader's own digests cover the bytes in its host buffers; this covers the
bytes that reached the GPU.

`test_warm_up.py` holds WARM-1, box setup's kernel warm-up (`tools/warm-kernels`, `pluralis.testing.warm_up`), in
the lane's tests and in this step. A tail starts once as a stage process on the GPU, with tilelang's kernel cache in a
folder of the test's own that starts empty, and then again as a ring starts it: in every run the tiny V4 in V4 Flash's
weight formats, and here V4 Flash 0731's tail, layers 28 to 42 with DSpark's weights, through the command's own work.
The first start must fill that folder and the second must add no file to it, and V4 Flash's must report ready,
`engine.process.started`, within the link-open wait past its checkpoint's load; the tiny model draws its weights on the
CPU at each start, which no cache shortens. Both starts' times, their loads and the
files each added go into the JUnit record as `warm-1[<model>]`; the first start's are those of a stage's first start on
a cold cache.

`test_qwen_stages.py` holds the same step for Qwen3.8-27B at revision 1d4bf0f2 (`tools/fetch-checkpoint qwen3.8-27b
DIR`), on one RTX 4090. Each test marked `checkpoint` names its model, and a run whose folder holds one model's pinned
index runs only that model's tests, so a run on Qwen3.8-27B's files never loads V4 Flash's stages from them. A run
names its cut with `--stage-cut`, the first layer of the body and of the tail: `21,45`, which the first RTX 4090 run
measured, or one of the three cuts that fit eight sessions at 8,192 positions on the card, `21,46`, `22,47` and
`22,46`, the default when the run names none. The lane runner takes it through `PYTEST_ADDOPTS`
(`PYTEST_ADDOPTS=--stage-cut=22,47 tools/check gpu --checkpoint-folder=DIR`); `lampas box run` doesn't pass it yet.
Each stage of the cut loads in turn from its files, its two sides apart so one copy of its 18.3 to 20.4 GB is on the
card at a time, and the load's report, the memory and each kernel case go into the JUnit record as `qload-1[...]`,
`qmem-1[...]` and `qkernel-1[...]`, named with the stage's layers. Every cut's expectations are worked out by hand from
the checkpoint's index, headers and configuration in `pluralis.testing.qwen_stage_cuts`, which the ring lane holds the
loader's choice of tensors and shards to on the real index for every stage of the four cuts:

- QLOAD-1: each stage holds exactly its tensors from the shards its index names, worked out by hand; 294, 318 and 255
  at the default cut.
- QMEM-1: the allocator holds after the load the stage's tensors and nothing else, one session at 8,192 positions
  takes the state the memory model gives, and the stage serves a sequence to the end of the context with the caching
  allocator capped from before the load at its weights, that state and the excess its card's measured run took for the
  model (`pluralis.engine.plugins.memory`) less the bytes in use outside the allocator, as on a card of exactly that
  memory; the allocator's peak and those bytes at the end are held to the weights, the state and the card's headroom,
  the excess and the drift margin (`pluralis.testing.memory_budget`, whose arithmetic the unit lane holds to the fifth
  RTX 4090 run's figures). A card no run measured is refused by name unless the run is a measuring one, which names
  the excess it caps at (`PYTEST_ADDOPTS=--measure-headroom-bytes=BYTES`, or `lampas box run --measure-headroom-gib`);
  each stage's `qmem-1[...]` record keeps what it took past its weights and state, and the largest becomes the card's
  row. It qualifies one session at the cut, not the simultaneously resident sessions the memory model fits on a card.
- QMODEL-1: the stage's committed rows over a 130-token prompt and 19 decode positions in frames of 1 to 4 positions,
  two with rejected drafts, and on the tail its logits, taps and the MTP's draft logits, equal bit for bit those of
  transformers' model cut at the same layers (`ReferenceQwen35Stage`), which reads the same files with safetensors
  once the stage is freed and decodes the committed sequence one position at a time.
- QKERNEL-1: the delta rule operands the oracle's own layers saw on the stage and each distinct projection of its real
  weights, through the engine's operators on the GPU against the CPU within the kernel gate.

The module also holds two tests every gpu run takes: the tiny Qwen3.5's checkpoint, a stage's layers spread over
shards, loaded onto the GPU through the page-locked ring in 4 KiB chunks bit for bit (QLOAD-1), and the allocator
holding exactly the loaded tensors and one session's state (QMEM-1).

`test_loader_buffers.py` holds LOAD-1's write into a page-locked buffer on the GPU, in every gpu run: a 1 KiB tensor
read in four chunks through a SHA-256 that flips a bit of each buffer just after reading it, with a spin kernel holding
the device's stream back, comes back as stored. It fails if the loader hashes a chunk before its copy, or if a copy
returns before the device has read its buffer.

`tools/check gpu` runs the lane where torch sees a CUDA device. Its facts step comes first. It prints
`GPU COMMIT <hash>` when the working tree is exactly that commit and writes `out/gpu-facts.json` (the device, the
driver and the toolchain's versions). Then these tests run one at a time. Where torch sees no CUDA device (a Mac, the
Linux mirror, CI's hosted runners) it runs nothing and reports unsupported, `not run: no CUDA device`, exit 4. The
lane table gives every test `CUBLAS_WORKSPACE_CONFIG=:4096:8`, which cuBLAS needs to be deterministic, also when a
test is replayed alone.

The environment is the CUDA build of the lock, plus fast_hadamard_transform built for the device's architecture.
`tools/gpu-setup` prepares a box, and `lampas box run` rents one, runs the lane on a commit and copies the result back.
`lampas box keep` keeps a set-up box until a deadline, and `lampas box exec` runs one command on it at a commit
and copies its `out/` back.
`pytest --run-gpu` collects this folder and nothing else, so no other run touches a GPU.

`tools/check gpu --profile` adds the profile's steps after the tests (`pluralis.testing.profiling`), and `lampas box
run --profile` runs them on a rented box, which `tools/gpu-setup --profile` gives Nsight Systems. Nsight Compute
profiles each KERNEL-1 case at its shapes and rows, one launch each after a warm-up launch, with a curated metric
set. Nsight Systems traces
the tiny model with V4 Flash's weight formats through the plugin, a prefill frame and then one frame per decode
position, each in its NVTX range, and KERNEL-1's cases called back to back. Then it traces the frame path's hops at V4
Flash's position, each in its range with its send inside it. They run on memory links by pageable copies through a
zeroed send buffer and by the frame path's page-locked copies, and on a link of the Iroh adapter on the loopback, where
noq copies each frame into its own send buffer, beside a frame without rows sent over the same link as a small-payload
send baseline, whose few hundred bytes noq copies too. `out/profile.md` is the short table to read first: each kernel's
time, DRAM bandwidth and operations against the device's peaks, its arithmetic intensity against the ridge point,
whether it is memory- or compute-bound and how far from the roofline, its occupancy and limiter, registers, shared
memory, local-memory traffic, bank conflicts, L2 hit rate and top stall reasons; and each range's kernel count, the
GPU's busy share of its wall time, its idle gaps, host synchronisations and copies. `out/profile.json` holds the same
numbers, and the raw `profile-kernels.ncu-rep` and `profile-sequence.nsys-rep` sit beside them for the Nsight tools. A
container that refuses the GPU's performance counters ends the kernels step with "not run: performance counters not
permitted", an infrastructure error, never a pass. No rented box has given the counters yet, so the kernel table is
checked only against an export built from NVIDIA's raw-page format (PROFILE-1), and `profile.md` says so beside the
table. Each step first removes what an earlier attempt left, and the summary takes only the records its own run wrote
of the commit under test.
