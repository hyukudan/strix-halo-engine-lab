# Hy4 / Hy4.1 CUDA Backend (`src/cuda/models/hy4`)

Host loader, VRAM budget planner, out-of-core Windows/Linux Engram verification, and forward scaffold for **Hy4.1-flash-INT4** (42 layers, 512 routed LatentMoE experts, 4 out-of-core BF16 Engram layers, optional DFly2 v4.1 sidecar) on CUDA (`sm_120` / `sm_89` / `sm_86`).

## What Is Wired Today

- **`hy4_cuda_loader.hpp` / `hy4_cuda_loader.cu`** (`strix_hy4_cuda_loader`, model-owned host/runtime orchestration — zero `__global__` kernels):
  - Reuses `strix::hy4::open_hy4_tensor_source` (`src/hy4/tensor_source.cpp`, `PackTensorSource`) to stream all 42L resident weights directly from HF safetensors shards into 256 B-aligned CUDA device slabs (`DeviceArena`) via double-buffered pinned host staging rings (`cudaHostAlloc` + `cudaMemcpyAsync`), without materializing expert banks in host RAM:
    - Routed experts (41 MoE layers x 512 experts): native **68 B/group `int4_g128`** (`4 B` LE FP32 scale + `64 B` packed I32 nibbles).
    - Dense linears (MLA, compressed indexer, shared experts, latent down/up, dense layer 0, Engram projections): **`Q8_0`**.
    - Token embedding, LM head, routers: **`BF16`**; norms, 4-stream HC, biases, sinks, Engram scales: **`F32`**.
  - Reuses `strix::hy4::load_hf_checkpoint_assets` (`src/hy4/hf_assets.cpp`) for HF `config.json`, EOS spelling, and chat dialect metadata.
  - Reuses `strix::hy4::dfly::build_pack` (`src/hy4/ref/hy4_dfly_pack.cpp`) to auto-discover (`model.safetensors.index.json`) and load the **DFly2 v4.1** sidecar (`model-00132-of-00132.safetensors`, 5 DSA draft layers, `block=7`, `fuse012`, native 68 B/g `int4_g128` full-vocab `lc_out`, row-split `[lc_gate; lc_up]`, shared base BF16 `lm_head` saving `-394.4 MB`, trained LC confidence head).
  - Reuses `strix::engram::RowReader` (`src/engram/row_reader.cpp`) with Windows `FILE_FLAG_NO_BUFFERING` / Linux `O_DIRECT` + PR-3 dynamic host-RAM CLOCK payload cache sizing over all 4 BF16 Engram shards (`~126.72 GB`, `192 B/row`) without loading them into VRAM.
  - Exposes typed device pointer views (`Hy4CudaGlobalWeights`, `Hy4CudaLayerWeights`, `Hy4CudaDflyWeights`) matching the canonical Hy4 stage map (`src/hy4/hip/hy4_hip_plan.hpp`).
- **`strix-cuda-hy4-loader-probe`** (`apps/cuda_hy4_loader_probe_main.cu`): live VRAM breakdown (NVML physical GDDR + `cudaMemGetInfo`), KV + indexer budget table (`4K..256K`), streaming load throughput, host RSS, and cold/warm `memcmp`-verified Engram direct-I/O smoke.
- **`hy4_cuda_forward.hpp` / `hy4_cuda_forward.cu`** (`strix_hy4_cuda_forward`, zero `__global__` kernels) + **`apps/cuda_hy4_rank_main.cu`** (`strix-hy4-cuda-rank`):
  - Full 42-layer CUDA forward (`step()`, `step_greedy()`, `rewind()`, `prefill()`, `forward_rows()`, `commit_rows()`, `dfly_block()`) with **segmented CUDA Graphs** (`R=1..8` trunk decode/verify + DFly2 block stages, opt-out via `--no-graphs` or `STRIX_HY4_CUDA_GRAPHS=0`) calling shared device kernels in `src/cuda/core/`:
    - `mla_ops.{cuh,cu}`: 4-stream broadcast, BF16-double RMSNorm, interleaved RoPE (`1e7` indexed / `1e4` sliding), vectorized `Q8_0` multi-linear + per-head `attn_k_b`/`attn_v_b` GEMV (`R <= 8`), absorbed MLA multi-head shared-KV + row-invariant 64-key Split-KV (`R <= 8`, 0-ULP parity across `R=1..8`, `shared_sparse_list` for DFly2 at `pos >= 2048`), compressed group indexer (`ratio=4`, 16-head ReLU + 4-pass radix top-511 + ascending group emission), ascending sigmoid+bias top-16 router.
    - `int4_g128.{cuh,cu}`: native 68 B/group routed experts (`R=1` decode, `R=2..8` verify-union, `R=9..128` deterministic grouped CSR prefill).
    - `block_chain.{cuh,cu}`: DFly2 `fuse012`, `concat_scaled_bf16`, and full-vocab fused logit-correction greedy argmax (`int4_g128` / `q8_0` / `bf16`).
    - `hc_collapse_rms.{cuh,cu}`: fused 4-stream HC mix/collapse/RMSNorm + HC expand.
    - `engram_row_prep.{cuh,cu}`: head RMSNorm + BF16 `inject_normalized_bf16`, paired with a persistent async Windows overlapped (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`) / Linux `O_DIRECT` read-ahead worker (`strix::engram::RowReader`).
    - `dense_rows` (`DenseArith::mma1` Tensor Cores for `R >= 9` prefill, `fp32` for `R <= 8` decode/verify & DFly2 shared base BF16 LM head + `argmax_rows`).

## Measured RTX PRO 6000 (`96 GiB`, `sm_120a`, Windows WDDM) Fit & Live 42L Numbers

Checkpoint: `<path/to/hy4.1-flash-int4>` (42L + `model-00132` DFly2 v4.1 in `Q8_0` with shared base `lm_head` + native `int4_g128` `lc_out`):

| Component | Resident Size | Tensors | Notes |
| --- | ---: | ---: | --- |
| `int4_g128` routed experts (68 B/g) | `73.512 GiB` (`78.93 GB`) | 123 | 41 MoE layers x 512 experts |
| `q8_0` dense linears | `6.118 GiB` (`6.57 GB`) | 566 | MLA, indexer, shared/latent FFN, dense L0, Engram |
| `bf16` embd / LM head / routers | `1.503 GiB` (`1.61 GB`) | 43 | Exact BF16 (LM head shared with DFly2 v4.1) |
| `f32` norms / HC / biases / sinks | `0.034 GiB` (`0.04 GB`) | 647 | Exact F32 |
| **Trunk total** | **`81.167 GiB`** | **1,379** | 42 slabs |
| **DFly2 v4.1 sidecar (`Q8_0` + `int4_g128` LC)** | **`0.836 GiB`** (`0.90 GB`) | **98** | Shared base LM head (`-394.4 MB`), split `[lc_gate; lc_up]`, conf head |
| **Total resident weights** | **`82.002 GiB`** (`88.05 GB`) | **1,477** | `kv=91.5 MiB`, `ws=186.8 MiB` (`ctx=4096`) |
| **Peak NVML GDDR7** | **`84.622 / 95.593 GiB`** | — | **`10.971 GiB` free** during live 42L DFly2 decode |

- **Segmented CUDA Graphs (`R=1..8` verify curve, `ctx=4096`, `graphs=1`)**:
  - `R=1`: **`13.41 ms`** (`74.5 tok/s` warm ceiling; `69.3–69.5 tok/s` cold-Engram steady-state vs `59.13 tok/s` ungraphed, **+17–26%**).
  - `R=2..8`: `18.08 / 22.67 / 28.07 / 32.65 / 38.38 / 43.75 / 46.80 ms` (`R=8` verify ceiling **`170.9 tok/s`**, `top1=8/8, min_cos=1.00000000, max_abs=0.000000`).
  - **DFly2 v4.1 block latency (`graphs=1`)**: `k=1: 1.60 ms | k=3: 2.55 ms | k=5: 3.61 ms | k=7: 4.93 ms`.
- **Live 42L DFly2 v4.1 7-Workload Benchmark (`gen=128`, `--chat --verify-exact`, `ids_equal=1` on 7/7)**:

| Workload | Plain (`tok/s`) | DFly2 v4.1 (`tok/s`) | Speedup | `E` | Acc % | Draft (`ms/blk`) | Verify (`ms/pass`) | `ids_equal` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| HTML | `69.35` | **`96.07`** | `1.39x` | `2.646` | `75.2%` | `2.60` | `24.93` | `1` |
| JSON | `69.49` | **`93.26`** | `1.34x` | `2.396` | `74.7%` | `2.24` | `23.40` | `1` |
| Reasoning (`think=1`) | `69.41` | **`92.83`** | `1.34x` | `2.592` | `69.6%` | `2.46` | `25.39` | `1` |
| Code | `66.90` | **`85.88`** | `1.28x` | `2.082` | `69.5%` | `2.30` | `21.87` | `1` |
| Summary | `69.36` | **`83.18`** | `1.20x` | `2.117` | `62.6%` | `2.42` | `23.01` | `1` |
| Prose (tech) | `69.45` | **`80.70`** | `1.16x` | `1.716` | `73.6%` | `2.18` | `19.06` | `1` |
| Prose (creative) | `69.30` | **`67.61`** | `0.98x` | `1.016` | `20.0%` | `2.60` | `14.78` | `1` |

- **Prefill (`ctx=4096`, `chunk=128`, `mma1=1`)**: `p256` `826.9` cold / `906.5` warm `tok/s`; `p1024` `796.0` cold / `834.1` warm `tok/s`; `p2048` `775.1` cold / `797.7` warm `tok/s`; `p2560` (sparse) `775.8` cold / `782.0` warm `tok/s`.
- **Rollback**: `--dfly off` disables DFly2 auto-discovery (`--no-graphs` disables segmented CUDA graphs).

## Build & Run

```powershell
cmake -S . -B build-hy4-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRIX_ENABLE_CUDA_HY4=ON -DBUILD_TESTING=OFF -DCMAKE_CUDA_ARCHITECTURES=120a
cmake --build build-hy4-cuda --target strix-cuda-hy4-loader-probe strix-hy4-cuda-rank -j 16
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='0'
.\build-hy4-cuda\strix-cuda-hy4-loader-probe.exe --model <path/to/hy4.1-flash-int4> --threads 8 --engram-samples 256
.\build-hy4-cuda\strix-hy4-cuda-rank.exe --model <path/to/hy4.1-flash-int4> --chat --prompt "Explain Multi-head Latent Attention (MLA) concisely in 3 bullet points." --gen 128 --verify-exact
```
