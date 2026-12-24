# Hy4 / Hy4.1 CUDA Backend (`src/cuda/models/hy4`)

Host loader, VRAM budget planner, out-of-core Windows/Linux Engram verification, and forward scaffold for **Hy4.1-flash-INT4** (42 layers, 512 routed LatentMoE experts, 4 out-of-core BF16 Engram layers, optional DFly2 v4.1 sidecar) on CUDA (`sm_120` / `sm_89` / `sm_86`).

## What Is Wired Today

- **`hy4_cuda_loader.hpp` / `hy4_cuda_loader.cu`** (`strix_hy4_cuda_loader`, model-owned host/runtime orchestration — zero `__global__` kernels):
  - Reuses `strix::hy4::open_hy4_tensor_source` (`src/hy4/tensor_source.cpp`, `PackTensorSource`) to stream all 42L resident weights directly from HF safetensors shards into 256 B-aligned CUDA device slabs (`DeviceArena`) via double-buffered pinned host staging rings (`cudaHostAlloc` + `cudaMemcpyAsync`), without materializing expert banks in host RAM:
    - Routed experts (41 MoE layers x 512 experts): native **68 B/group `int4_g128`** (`4 B` LE FP32 scale + `64 B` packed I32 nibbles).
    - Dense linears (MLA, compressed indexer, shared experts, latent down/up, dense layer 0, Engram projections): **`Q8_0`**.
    - Token embedding, LM head, routers: **`BF16`**; norms, 4-stream HC, biases, sinks, Engram scales: **`F32`**.
  - Reuses `strix::hy4::load_hf_checkpoint_assets` (`src/hy4/hf_assets.cpp`) for HF `config.json`, EOS spelling, and chat dialect metadata.
  - Reuses `strix::hy4::dfly::build_pack` (`src/hy4/ref/hy4_dfly_pack.cpp`) to auto-discover (`model.safetensors.index.json`) and load the **DFly2 v4.1** sidecar (`model-00132-of-00132.safetensors`, 5 DSA draft layers, `block=7`, `fuse012`, low-rank logit correction `rank=128 / slots=7`, private LM head, LC confidence head).
  - Reuses `strix::engram::RowReader` (`src/engram/row_reader.cpp`) with Windows `FILE_FLAG_NO_BUFFERING` / Linux `O_DIRECT` + PR-3 dynamic host-RAM CLOCK payload cache sizing over all 4 BF16 Engram shards (`~126.72 GB`, `192 B/row`) without loading them into VRAM.
  - Exposes typed device pointer views (`Hy4CudaGlobalWeights`, `Hy4CudaLayerWeights`, `Hy4CudaDflyWeights`) matching the canonical Hy4 stage map (`src/hy4/hip/hy4_hip_plan.hpp`).
- **`strix-cuda-hy4-loader-probe`** (`apps/cuda_hy4_loader_probe_main.cu`): live VRAM breakdown (NVML physical GDDR + `cudaMemGetInfo`), KV + indexer budget table (`4K..256K`), streaming load throughput, host RSS, and cold/warm `memcmp`-verified Engram direct-I/O smoke.
- **`hy4_cuda_forward.hpp` / `hy4_cuda_forward.cu`** (`strix_hy4_cuda_forward`, zero `__global__` kernels) + **`apps/cuda_hy4_rank_main.cu`** (`strix-hy4-cuda-rank`):
  - Full 42-layer CUDA forward (`step()`, `step_greedy()`, `prefill()`, `forward_rows()`, `commit_rows()`) calling shared device kernels in `src/cuda/core/`:
    - `mla_ops.{cuh,cu}`: 4-stream broadcast, BF16-double RMSNorm, interleaved RoPE (`1e7` indexed / `1e4` sliding), vectorized `Q8_0` multi-linear + per-head `attn_k_b`/`attn_v_b` GEMV (`R <= 8`), absorbed MLA multi-head shared-KV + Split-KV with learnable sinks, compressed group indexer (`ratio=4`, 16-head ReLU + 4-pass radix top-511 + ascending group emission), ascending sigmoid+bias top-16 router.
    - `int4_g128.{cuh,cu}`: native 68 B/group routed experts (`R=1` decode, `R=2..8` verify-union, `R=9..128` grouped CSR prefill).
    - `hc_collapse_rms.{cuh,cu}`: fused 4-stream HC mix/collapse/RMSNorm + HC expand.
    - `engram_row_prep.{cuh,cu}`: head RMSNorm + BF16 `inject_normalized_bf16`, paired with a persistent async Windows overlapped (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`) / Linux `O_DIRECT` read-ahead worker (`strix::engram::RowReader`).
    - `dense_rows` (`DenseArith::mma1` Tensor Cores for `R >= 9` prefill, `fp32` for `R <= 8` decode/verify + BF16 LM head + `argmax_rows`).

## Measured RTX PRO 6000 (`96 GiB`, `sm_120`, Windows WDDM) Fit & Live 42L Numbers

Checkpoint: `<path/to/hy4.1-flash-int4>` (42L + `model-00132` DFly2 v4.1 in `Q8_0`):

| Component | Resident Size | Tensors | Notes |
| --- | ---: | ---: | --- |
| `int4_g128` routed experts (68 B/g) | `73.512 GiB` (`78.93 GB`) | 123 | 41 MoE layers x 512 experts |
| `q8_0` dense linears | `6.118 GiB` (`6.57 GB`) | 566 | MLA, indexer, shared/latent FFN, dense L0, Engram |
| `bf16` embd / LM head / routers | `1.503 GiB` (`1.61 GB`) | 43 | Exact BF16 |
| `f32` norms / HC / biases / sinks | `0.034 GiB` (`0.04 GB`) | 647 | Exact F32 |
| **Trunk total** | **`81.167 GiB`** | **1,379** | 42 slabs (NVML delta `81.229 GiB`) |
| **DFly2 v4.1 sidecar (`Q8_0`)** | **`1.211 GiB`** (`1.30 GB`) | **97** | `model-00132`, 5L + LC + own head + conf |
| **Total resident weights** | **`82.377 GiB`** (`88.45 GB`) | **1,476** | NVML physical delta `82.439 GiB` |
| **Physical GDDR7 free remaining** | **`10.984 GiB`** (`11.79 GB`) | — | Fits `4K` (`91 MiB`) .. `256K` (`3.68 GiB`) KV + workspaces |

- **Windows WDDM note**: `cudaMemGetInfo` clamps its reported soft budget to `0` once committed VRAM passes ~`80.3 GiB`; NVML confirms `11.911 GiB` free with trunk + `4K` KV (`91.5 MiB`) + workspace (`158.6 MiB`) resident (`83.682 / 95.593 GiB`), or `10.984 GiB` free with DFly2 v4.1 also resident.
- **Engram NVMe check (overlapped direct I/O)**: 4 BF16 shards (`660,006,416` rows = `126.72 GB`), `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`, PR-3 auto cache `~31.5–32 GiB`, 268 rows: `0` `memcmp` mismatches on both cold (`3.69 ms`, ~72.6k IOPS) and warm CLOCK (`0.02 ms`) passes.
- **CPU `HostRef` Oracle & Verify-Union Parity**:
  - `1L` (dense L0 + indexed MLA): `top1 = 6/6`, `min_cos = 0.9999726`, `max_abs = 0.05955`; `verify_union R=8`: `8/8`, `min_cos = 1.00000000`, `max_abs = 0.000000`.
  - `4L` (L0..3: dense + indexed + sliding + Engram L1 + `int4_g128` MoE): `top1 = 6/6`, `min_cos = 0.9992595`, `max_abs = 0.32714`; `verify_union R=8`: `8/8`, `min_cos = 1.00000000`, `max_abs = 0.000000`.
  - `42L` full trunk `verify_union R=8` vs 8 sequential `step()`: **`top1 = 8/8`, `min_cos = 1.00000000`, `max_abs = 0.000000`**, `50.41 ms` (`6.30 ms/row` = `158.7 tok/s` verify).
- **Live 42L Decode & Prefill (`strix-hy4-cuda-rank`, `ctx=4096`, `chunk=128`, `mma1=1`)**:
  - **Plain decode (`R=1`, cold Engram)**: **`59.13 tok/s`** (`16.91 ms/tok`, `engram_io = 0.005 ms` overlapped!).
  - **Long-context sparse decode (`pos = 2755..2769`, sparse indexer active)**: **`56.04 tok/s`** (`17.84 ms/tok`).
  - **Prefill**: `p256` `826.9` cold / `906.5` warm `tok/s`; `p1024` `796.0` cold / `834.1` warm `tok/s`; `p2048` `775.1` cold / `797.7` warm `tok/s`; `p2560` (sparse) `775.8` cold / `782.0` warm `tok/s`.

## Remaining Phase 2b Work

- Wire the **DFly2 v4.1 CUDA block drafter** (`fuse012`, 5 shared-KV DSA layers over target layers `{25,29,33,37,41}`, low-rank `logit_correction`, LC confidence head) into `strix-hy4-cuda-rank` to pair with the already-verified `R=8` `forward_rows()` / `verify_union` (`50.41 ms`) path.
- Capture segmented CUDA Graphs for `R=1` decode to eliminate Windows WDDM per-kernel launch overhead (`~1,260` launches/token).

## Build & Run

```powershell
cmake -S . -B build-hy4-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRIX_ENABLE_CUDA_HY4=ON -DBUILD_TESTING=OFF -DCMAKE_CUDA_ARCHITECTURES=120a
cmake --build build-hy4-cuda --target strix-cuda-hy4-loader-probe strix-hy4-cuda-rank -j 16
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='0'
.\build-hy4-cuda\strix-cuda-hy4-loader-probe.exe --model <path/to/hy4.1-flash-int4> --threads 8 --engram-samples 256
.\build-hy4-cuda\strix-hy4-cuda-rank.exe --model <path/to/hy4.1-flash-int4> --chat --prompt "Explain Multi-head Latent Attention (MLA) concisely in 3 bullet points." --gen 128 --verify-rows-check 8 --prefill-bench 256,1024,2048,2560
```
