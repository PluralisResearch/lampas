# FlashInfer's SM120 split MegaMoE, with our changes

V4's routed experts at a prompt chunk of 32 rows or more run MegaMoE (`pluralis.engine.kernels.megamoe`): FlashInfer
0.7.3's SM120 W4A8 split MegaMoE, fc1 and fc2 as two persistent CuTe DSL kernels on two Green Context partitions of the
card's SMs, linked by ready queues, and a third kernel that sums each row's slots. This folder is FlashInfer's
`flashinfer/moe_ep/kernel_src/sm120/split_cutedsl_megakernel/` tree from the `flashinfer-python` 0.7.3 wheel
(`flashinfer_python-0.7.3-py3-none-any.whl`, SHA-256 `548a3ea1f9057025ace0a21b298824f8de049eb4b6c5c458f763309509e2ae40`), every file at its path in that folder. The tree
imports nothing from `flashinfer` itself, so the engine takes this folder alone and the CUTLASS DSL it runs on
(`nvidia-cutlass-dsl`, in the engine's `cuda` extra); `shim/_paths.py` puts `src/` on `sys.path`, where the
kernels import each other by their top-level names. NVSHMEM is imported only inside `shim/comm.py`'s functions,
which the single-GPU path never calls.

## What is changed

Four files carry our changes to the wheel's tree, which keep every value in DeepSeek V4's reference format:
`shim/staging.py` quantises a row's input over DeepSeek's `act_quant` blocks of 128 when given `group_k=128`;
`kernel_fc12.py` and `sm120_ptx_helpers.py` round fc1's SwiGLU product, times its routing weight, to bf16 as the
reference does; `kernel_combine_reduce.py` stores the routed sum in fp32 when handed an fp32 output. A fifth,
`shim/comm.py`, always takes the tree's single-GPU path, where upstream reads `MEGA_NO_DIST` from the environment,
since a stage runs MegaMoE on one GPU and the engine reads no environment. Each changed file marks its change "Modified
2026 by Pluralis Research". Every other file is upstream's bytes. The tree still reads debugging switches from the
environment (`MEGA_SPLIT_GLOBALTIMER`, `MEGA_SPLIT_K2_TILE_TRACE`, `FLASHINFER_MEGAMOE_LOG_COMPILE_SPEC` and
`jit_config.py`'s), each off when unset; a stage sets none. Its bake-off against the fused routed experts on one RTX
PRO 6000 S, and the saving it buys a round at 32 and 128 rows, are in `kernels/megamoe.py`'s docstring.

## Licences

FlashInfer's Apache License 2.0 (`LICENSE`, with its `NOTICE`) covers the tree; the files whose header says
`SPDX-License-Identifier: BSD-3-Clause` are NVIDIA's under `LICENSE-BSD-3-Clause`.

## Files

VENDOR-1 checks each file's SHA-256 against the digest below.

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `LICENSE` | FlashInfer 0.7.3's LICENSE | `cb67c224f503e0a063908950b12f89a7280c6e527dcffac972aa114e4bf3c5de` | the file itself |
| `LICENSE-BSD-3-Clause` | FlashInfer 0.7.3's BSD-3-Clause text | `6be1fc1e46fcc9277a302656d9e94931ce49e6620dc1de8e60ec1fa09309c27f` | the file itself |
| `NOTICE` | FlashInfer 0.7.3's NOTICE | `4a1e17948c6cae4d3a18c763232937677d9265911351ce8d43a114939b0a96fc` | the file itself |
| `__init__.py` | FlashInfer 0.7.3 | `d92013741231af92c166fcf8acf7f0974a621a5c761b469064af730bd7055450` | Apache-2.0 |
| `shim/__init__.py` | FlashInfer 0.7.3 | `93aced8f2cf484895ad5e2b36b349be0104116af8f6807604a7f4b465e83b79f` | Apache-2.0 |
| `shim/_paths.py` | FlashInfer 0.7.3 | `1ee141bb11a20345744334140f2e1b507c89ddc53c9bb1d834179a942b32af02` | Apache-2.0 |
| `shim/comm.py` | changed (one GPU) | `3123d1529f3422cc1abbcc5d5c3bc5e93aaca96b64febe9e036af9d7b466c2ed` | Apache-2.0 |
| `shim/runtime.py` | FlashInfer 0.7.3 | `fb0165181fe7f54561d90e49ed9eddcb35aaaf8c1ad887c5b75a1bc174442603` | Apache-2.0 |
| `shim/staging.py` | patched (v2) | `4ddee42d0571291b60c70f18a9e625d9cedd9de59664770bea659d92fd360252` | Apache-2.0 |
| `shim/weights.py` | FlashInfer 0.7.3 | `705ecaed369fd5ef2561ecc1b73d35351234a4a84d1f88342b673c4ea3138e49` | Apache-2.0 |
| `src/common/__init__.py` | FlashInfer 0.7.3 | `93a057bd2328e51f40f95d7689ba90602cb544cd17590094d669016603e6b13b` | BSD-3-Clause |
| `src/common/host_utils.py` | FlashInfer 0.7.3 | `52c4958cfe8c4371b2ca99da420ec7c059fb1c59eb4dbc98fcb4c2000a17178e` | BSD-3-Clause |
| `src/common/megamoe_constants.py` | FlashInfer 0.7.3 | `b9b8c764765496951bedde995bbf7d91008683bd0ba05aae200245a211d97d7b` | BSD-3-Clause |
| `src/common/moe_utils.py` | FlashInfer 0.7.3 | `1b57e11fad28afe529a41cbd04452d1f5365719aaf7d8e4b8ad84a3127aaf972` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/__init__.py` | FlashInfer 0.7.3 | `0b251275d64ef3255cb189fbcd3f2e8263bae44b6bd6a5cd7dbf28c8daaa2cb5` | Apache-2.0 |
| `src/moe_sm120_mxfp4mxfp8_split/api.py` | FlashInfer 0.7.3 | `1530ab7f887453771dd5ddf739c8430cedbb0065351b96f4492d8aa33b151ace` | Apache-2.0 |
| `src/moe_sm120_mxfp4mxfp8_split/custom_ext.py` | FlashInfer 0.7.3 | `8928153daba35e40dc8e665ff18382ef27715c8ca67bf0b6e021a6a97507d4b8` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/fc1_fc2_fuse_sched.py` | FlashInfer 0.7.3 | `eea059917e9ddf278dbb25cf62939d9e623256c47640c05cb25c4801bfc4789f` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/heuristic.py` | FlashInfer 0.7.3 | `ef04e5d34bedd91f341f9a23cec6d1a5ab5c66906d92ad2a3fbbf1ea99b87a03` | Apache-2.0 |
| `src/moe_sm120_mxfp4mxfp8_split/jit_config.py` | FlashInfer 0.7.3 | `453839b0e89a7a130a6e595d8a6333bb667afe478a87084c37761d3b7ff3ab0c` | Apache-2.0 |
| `src/moe_sm120_mxfp4mxfp8_split/kernel_combine_reduce.py` | patched (v2) | `57d18123a3e5efe43b5ddfebccf3efee79d6e6653c17fe863fa934b13091249a` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/kernel_dispatch_fc1.py` | FlashInfer 0.7.3 | `26ac6e5f493bd6cc9a5421888657da095fcfcfaf8966675a95029f56c90e84cd` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/kernel_fc12.py` | patched (v2) | `344f52b94aa6964b6eac8054edd682e684b404ed9f48320ab159a80763be18ec` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/kernel_fc2_combine.py` | FlashInfer 0.7.3 | `2437466fe15c3f29edbaf2cffa679650a6c0993ef584ec8bf41b7b0996820dc7` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/kernel_fc2_combine_n16_dual.py` | FlashInfer 0.7.3 | `e3e8a675c61b52ad4cfbc0ee4dbaa0ddbbd1eed79ad457027a4a1404eef46443` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/kernel_k2_finalizer.py` | FlashInfer 0.7.3 | `2f888807c6362dfb1c1fe0b958292eb0948c4711869b287749b79e36ec3f6697` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/kernel_rank_local_combine.py` | FlashInfer 0.7.3 | `f1a100f81de7276d0e5a50000e3f9e6dc04260f852d80f6941847d48bc9bbed9` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/megamoe_kernel.py` | FlashInfer 0.7.3 | `da8887a4047bfbe961838aae778aaffd0b2cad6746dea0cadb86969af38ab436` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/moe_persistent_scheduler.py` | FlashInfer 0.7.3 | `4a30cf3d309c07768a938d07c7a5efe71a66375c83ba6254fb9a02a61f3faae9` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/moe_utils.py` | FlashInfer 0.7.3 | `57362fc2f0e133e8fd995724aea26cf17e0d6134d637666f53cde7d098437185` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/runtime/__init__.py` | FlashInfer 0.7.3 | `c3fb8546396effbbc079e80fbfe8d588af861981c89178ba9bd45e34d5db7260` | Apache-2.0 |
| `src/moe_sm120_mxfp4mxfp8_split/runtime/gpu_topology.py` | FlashInfer 0.7.3 | `6a771c3ce2984355764568d82f1858eee4afaf7293cfede3507cc5c06b674e66` | Apache-2.0 |
| `src/moe_sm120_mxfp4mxfp8_split/runtime/green_context.py` | FlashInfer 0.7.3 | `39b667b77ee9bb189d1b7b4c7aee5c2589dbd2e9ee9ebb34c5281ca697ed2377` | Apache-2.0 |
| `src/moe_sm120_mxfp4mxfp8_split/runtime/parallelism.py` | FlashInfer 0.7.3 | `1c1a20e9a206703e2d7dc0798871d3390d5ee17d07b09758f45530ce99e7b77e` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/sm120_mma.py` | FlashInfer 0.7.3 | `edc8f591ff2432e43f19fb148ad98d8098f09fa94a95dec2d370984c480993cc` | BSD-3-Clause |
| `src/moe_sm120_mxfp4mxfp8_split/sm120_ptx_helpers.py` | patched (v2) | `b60723a53542b6e22724abc0efe09f958816afb2536e76a1fdaaee6a66ae1b44` | Apache-2.0 |
| `src/moe_sm120_mxfp4mxfp8_split/split_timestamp.py` | FlashInfer 0.7.3 | `bc94379d061efbd2ba353c25007df5821d0d6d451f81fcd2a8828c102a9dfaeb` | Apache-2.0 |
| `src/moe_sm120_mxfp4mxfp8_split/token_comm.py` | FlashInfer 0.7.3 | `050fe20189342d2be6a83de9f9dd8f5c839edac5cc9d6e76cebd2ded2078a7de` | Apache-2.0 |
| `src/src/__init__.py` | FlashInfer 0.7.3 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | Apache-2.0 |
| `src/src/bootstrap.py` | FlashInfer 0.7.3 | `9d1e164150d256bdb68d40bc32d3ad29c2de7cabc950d1c1bf56c69bf1333271` | Apache-2.0 |
| `src/src/cleanup_kernel.py` | FlashInfer 0.7.3 | `71567504fd320d355733964fdd102c42421f81c9c65e88e85e41f34a254bf70a` | Apache-2.0 |
| `src/src/config.py` | FlashInfer 0.7.3 | `ff7f5aeab17f0a721cae190338356de25b377a20616d9205ab4c80ba6965acdc` | Apache-2.0 |
| `src/src/dispatch_kernel.py` | FlashInfer 0.7.3 | `cdfea8a7b1d54bdbb3bb732e02f8400969862e004df57a3d74ef99f23d154252` | Apache-2.0 |
| `src/src/flag_batch.py` | FlashInfer 0.7.3 | `8c930c28e3e55a53dd9a5558bb7aba4553013af9b9973252c32ae4a9a8e65c69` | Apache-2.0 |
| `src/src/grid_sync.py` | FlashInfer 0.7.3 | `54106f79aae07d85aa8501690871f3fd9cfd7cfd883110c89f3f25ecf7b9f018` | Apache-2.0 |
| `src/src/iket_compat.py` | FlashInfer 0.7.3 | `e7cddcfff335864e78b96e9b477bbb0b40db8f954142ced67456797db456a626` | Apache-2.0 |
| `src/src/inputs_process.py` | FlashInfer 0.7.3 | `ead7a60eb400fc61ed8f8ccedce1475df63407d5b7984b5c9a126a3c745dc8de` | BSD-3-Clause |
| `src/src/ptx_helpers.py` | FlashInfer 0.7.3 | `5ba1e7c42b4022fdf0c2fca5361f8bb2ad09581cb0328b2d9c951ab661672450` | Apache-2.0 |
| `src/src/reference.py` | FlashInfer 0.7.3 | `1ee3dfd889b0299c9f1b6b29dd7a7cf2810de7cd3b1a542dfb00fd0d5a63fc38` | Apache-2.0 |
| `src/src/sf_swizzle.py` | FlashInfer 0.7.3 | `9695288cbfdaccc8f665d92c867253121c3c06324a36b5bec6981900c7f9a5e4` | Apache-2.0 |
| `src/src/sym_buffer.py` | FlashInfer 0.7.3 | `ea5abce48987e8c86034b50329679b02fbe27209b96fa575cbc44a7b3be36b8d` | Apache-2.0 |
| `src/src/token_comm.py` | FlashInfer 0.7.3 | `9f2ac4ab9a2228abe34594ee622f35f1e4b3e3c9c95e0eee5fb473ea78f18eca` | Apache-2.0 |
