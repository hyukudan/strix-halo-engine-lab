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

## Measured RTX PRO 6000 (`96 GiB`, `sm_120`, Windows WDDM) Fit

Checkpoint: `D:\models\hy4.1-flash-int4` (42L + `model-00132` DFly2 v4.1 in `Q8_0`):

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

- **Windows WDDM note**: `cudaMemGetInfo` clamps its reported soft budget to `0` once committed VRAM passes ~`80.3 GiB`; NVML confirms `10.984 GiB` physical GDDR7 free after both trunk and DFly2 are resident.
- **Engram NVMe check**: 4 BF16 shards (`660,006,416` rows = `126.72 GB`), `FILE_FLAG_NO_BUFFERING=true`, PR-3 auto cache `~32 GiB`, 268 rows (boundary + 4 KiB page-straddling + random): `0` `memcmp` mismatches on both cold (`~7.8 ms`) and warm CLOCK (`~0.03 ms`) passes.

## Remaining Glue to Connect `pr/neon-hy4-cuda-kernels` into 42L `strix-hy4-cuda-rank`

All device kernels live in shared `src/cuda/core/` (never inside `src/cuda/models/hy4/`, keeping `tools/ci/check_layering.py` at 0 violations).

### 1. Already Available in Shared `src/cuda/core/` + `pr/neon-hy4-cuda-kernels`
- **Routed `int4_g128` MoE + Hy4 4-stream HC + Engram BF16/i8 injection**: `src/cuda/core/int4_g128.cuh` (from sibling branch `pr/neon-hy4-cuda-kernels`).
- **Dense `Q8_0` / `BF16` GEMV & rows GEMM**: `src/cuda/core/dense/` (`q8_a8_decode.cu`, `q8_a8_imma.cu`, `dense.cu`, `dense_mma.cu`).
- **RMSNorm + RoPE + SwiGLU + Argmax / Sampling**: `src/cuda/core/norms/norms.cu`, `src/cuda/core/norms/rope.cu`, `src/cuda/core/head_argmax.cuh`, `strix_cuda_token_sampling`.
- **Router top-k & ordered selection**: `src/cuda/core/route_select_ordered.cu` / `route_select.cuh` (sigmoid + `exp_probs_b` bias, top-16, `routed_scale = 3.998`).
- **Async Engram wait & read-ahead**: `strix::engram::ReadAhead` (`src/engram/read_ahead.cpp`) + `strix::engram::cuda::wait_engram` (`src/cuda/core/engram_rows.cuh`).

### 2. Exact Remaining Attention & Forward Glue (`MLA + sliding + indexer + verify union`)
1. **Absorbed MLA Decode & Multi-Row Attention (`src/cuda/core/` shared entry)**:
   - Query path: `attn_q_a` (`Q8_0`) -> `attn_q_a_norm` -> `attn_q_b` (`Q8_0`) -> split `[nope=192 | rope=64]` -> interleaved RoPE (`theta=1e7` indexed, `1e4` sliding) -> `attn_k_b` absorption (`q_nope [H, 192] -> q_lat [H, 512]`).
   - KV path: `attn_kv_a_mqa` (`Q8_0`) -> `attn_kv_a_norm` on `[0..511]` + interleaved RoPE on `[512..575]` -> store BF16 latent row `[576]` into sliding ring (window 512) or indexed cache (`[context, 576]`).
   - Attention core with **learnable attention sinks** (`attn_sinks [H]`):
     - **Sliding layers** (30 layers, 64 heads, ring window 512): attend `min(pos + 1, 512)` contiguous ring slots.
     - **Indexed DSA layers** (12 layers, 32 heads): dense causal prefix for `pos < 2048`, sparse selected list (`511 * 4 + own_group <= 2048`) for `pos >= 2048`.
   - Output path: `attn_v_b` expansion (`[H, 512] -> [H, 256]`) -> `sigmoid(attn_gate)` elementwise gate -> `attn_output` (`Q8_0`) -> `post_attention_norm`.
2. **Compressed Group Indexer (`ratio=4, heads=16, dim=128, top_groups=512`)**:
   - Token key projection (`indexer.attn_k` + `indexer.k_norm`) into ring buffer (`token_ring_slots`).
   - Every 4th closed token: gated group pooling (`indexer_compressor_{gate,value,norm,ape}`) -> write `[128]` BF16 pooled group key.
   - Query scoring (`indexer.attn_q_b` + `indexer.proj` head weights, scale `1/sqrt(16*128)`) over visible closed groups -> top-511 group selection + own-group tail list (matching `strix::attn::group_indexer` and `src/cuda/core/compressed_index_attention.cuh`).
3. **Verify-Row Union & Multi-Row MoE (`verify_rows >= 2`, needed for DFly2 v4.1)**:
   - Batched `R`-row projections + per-row causal/windowed attention + indexed dense/sparse split (`vrows_flash_split`, `hy4_hip_plan.hpp:180`).
   - **Verify-row expert union**: deduplicate routed expert IDs across `R` verify rows (`[R, 16] -> unique experts <= 16*R`), reading each `int4_g128` expert matrix once per verify pass while preserving per-row bitwise equivalence.
4. **42L Forward Driver & DFly2 v4.1 Block Drafter (`strix-hy4-cuda-rank`)**:
   - Allocate `Hy4CudaKvCache` + activation scratch (`X [4][3072]` 4-stream residual, MLA scratch, MoE latent/expert scratch, `output_hc_head` -> `output_norm` -> `output` BF16/Q8 head).
   - Wire `step()` / `step_greedy()` / `prefill()` / `forward_rows()` / `commit_rows()` + DFly2 v4.1 (`fuse012`, 5 shared-KV DSA layers over target layers `{25,29,33,37,41}`, low-rank `logit_correction`, LC confidence head) and validate against the CPU oracle `strix::hy4::HostRef`.

## Build & Run Probe

```powershell
cmake -S . -B build-hy4-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRIX_ENABLE_CUDA_HY4=ON -DBUILD_TESTING=OFF -DCMAKE_CUDA_ARCHITECTURES=120a
cmake --build build-hy4-cuda --target strix-cuda-hy4-loader-probe -j 16
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='0'
.\build-hy4-cuda\strix-cuda-hy4-loader-probe.exe --model D:\models\hy4.1-flash-int4 --threads 8 --engram-samples 256
```
