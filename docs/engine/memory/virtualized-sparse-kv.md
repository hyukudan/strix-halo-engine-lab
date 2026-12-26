# Virtualized Sparse KV Architecture

> **Status:** Design specification (pending Phase-0 trace gate and PR 1–4 implementation). No new throughput or 1M-context qualification receipts are claimed yet.

On models with native sparse block selection (`QSA` / `DSA`), the **selection index** is tiny (`0.64–0.77 GiB` at `1,048,576` tokens) while the **historical KV / latent payload** dominates memory (`13.5–20.0 GiB` per session in native BF16). Keeping the selection index 100% GPU-resident and demand-paging sealed historical KV payload through a unified async storage layer delivers **`~1.04–1.05 GiB` resident device memory at 1M tokens** with **bitwise-exact (`--profile exact`) output**.

---

## 1. Three-Layer Shared-Core Boundary

Session KV is mutable (appended every 4 tokens, forked by shared prefixes, rolled back on rejected speculative drafts, and destroyed on completion). Weight/expert residency in `libtierstream` is immutable and load-time-sized. Therefore, we split cleanly across three shared layers with **zero duplicate I/O stacks** and **zero new attention kernel families**:

```text
Layer C — Declarative Model Glue (models/*.toml, qwen_qsa, hy4_hip_plan)
  Declares which layers hold historical sparse payload vs O(1) rings.
  • Qwen4-35B-A3B: 10 QSA layers (8,192 B / 4-tok BF16 block); 30 GDN + index resident.
  • Hy4.1-flash-INT4: 12 DSA layers (4,608 B / 4-tok BF16 latent); 30 SWA + index resident.

Layer B — Shared KV-Virtualization Module (include/strix/session/, src/serve/, src/attn_core/)
  • Committed-only sealing & O(1) speculative rollback (PROVISIONAL -> RESIDENT_DIRTY -> RESIDENT_BACKED -> COLD).
  • Device-resident generation-tagged KvBlockDirectory + 64-byte BailoutMailbox.
  • Topology-aware tiering: L1 (Device) -> L2 (Host DDR5, discrete GPUs only) -> L3 (NVMe).
  • Lazy prefix sharing (PrefixDirectory / PrefixRing) with mid-block 4-token COW.
  • Inverse-permutation indirect gather into existing selected_flash_kv_tiled / attn_selected_blocks / mla.sparse.

Layer A — Shared Transport & Unified I/O Arbiter (include/strix/tier/, src/ds41_file_reader.cpp)
  • Async io_uring (Linux) / FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING (Windows) aligned-extent R/W.
  • Lifecycle-tracked double-buffered pinned DMA slabs (FREE -> IO_ACTIVE -> READY -> GPU_COPY_ACTIVE -> FREE).
  • Single priority/credit arbiter across: (1) TierStream experts, (2) Engram SSD rows, (3) KV demand/archive.
```

### Priority Ladder in `IoArbiter`
- **`P0` (Critical):** Current-layer demand KV misses and required expert/Engram reads.
- **`P1` (High):** Accepted speculative verification and next-scheduled cohort rows.
- **`P2` (Medium):** Lookahead prefetches (`[tierstream.policy.winpf]` and KV reuse predictor).
- **`P3` (Low):** Background dirty-KV archival and prefix persistence (elevated only on arena backpressure).

---

## 2. Core Invariants

1. **Zero hidden memory:** Every allocation is pre-reserved via `KvCapacity` before admission (`L1 hot KV arena + resident index + device KvBlockDirectory + worst-case deduplicated verify/prefill union + pinned DMA slabs + O(1) GDN/SWA/conv rings + L2 Host DDR5 pool + L3 NVMe quota`). Overflows fail closed with a named receipt.
2. **Exact native selection every step:** The QSA/DSA index remains 100% GPU-resident in unquantized BF16 (`0 B` disk index traffic). Step $t+1$ recomputes exact native block selection using our hardware-`dot4` conservative interval screener (`src/attn_core/relu_score_interval.hpp`) and `1/16` strip-sampled threshold selector (`include/strix/qsa_threshold_plan.hpp`). No stale working-set freezing.
3. **4 KiB-exact chronological extent geometry:**
   - `Qwen4-35B-A3B`: `8,192 B` = `2 × 4 KiB` per 4-token block (`0%` padding).
   - `Hy4.1-flash-INT4`: `4,608 B` per 4-token group, packed 8 groups per **`36,864 B` = `9 × 4 KiB` super-extent** (`0%` padding vs `77.8%` padding at 8 KiB) with 4 KiB sub-range gather.
   - Strict chronological mapping: block ID $g \iff [4g, 4g+4)$.
   - Physical reads sort block IDs ascending for LBA coalescing; **`KvResidentView` applies the inverse logical permutation before attention** so FP32/BF16 reduction order is **100% bit-identical** to contiguous resident `EXACT`.
4. **Speculation safety:** Draft/verify rows live strictly in the `PROVISIONAL` L0 ring. Only `commit(end)` seals 4-token blocks into `RESIDENT_DIRTY`. Rollback is an $O(1)$ pointer rewind — **uncommitted tokens never touch Host DDR5 or NVMe**.
5. **Graph replay compatibility:** Arena and `KvBlockDirectory` base addresses stay fixed. Captured CUDA/HIP graphs perform device-side logical-to-physical translation; **`0`-miss steps replay with zero host sync**, while `miss_count > 0` signals the 64-byte `BailoutMailbox`, stages misses into fixed slots (with 32-bit generation tags rejecting cancelled DMAs), and resumes the same captured attention graph.
6. **Honest tiering (`EXACT` vs `FAST` / `TURBO`):** Cold archival starts strictly lossless (`EXACT`). Cold payload quantization (`kv-f16v-block64-v1`, `kv-int8-block64-v1`, INT8 `kv_lora` + BF16 `qk_rope`) is orthogonal, keeps the resident index in BF16, exposes an individual `strix::envcfg` off-switch, and ships only after passing `tools/strix-gate/gate_v2.py` (`>= 800` scored rows per content class).

---

## 3. Target Geometry & Memory Math (Analytical Estimates, `1M = 1,048,576`)

### `Qwen4-35B-A3B` (30 GDN + 10 QSA layers, `8,192 B`/4-tok block, `512` selected/layer/step)

| Context ($T$) | Stock 10L QSA KV (`EXACT` BF16) | Cold KV (`FAST` INT8 est.) | Resident BF16 Index (`10L`) | Device Dir (`16 B/blk`) | Virtualized `EXACT` Resident Total *(w/ `16K` L1 = `320 MiB` + `50 MiB` GDN)* |
|---:|---:|---:|---:|---:|---:|
| `128K` | `2.50 GiB` | `~1.28 GiB` | `80 MiB` | `5 MiB` | `~455 MiB` |
| `256K` | `5.00 GiB` | `~2.56 GiB` | `160 MiB` | `10 MiB` | `~540 MiB` |
| `512K` | `10.00 GiB` | `~5.13 GiB` | `320 MiB` | `20 MiB` | `~710 MiB` |
| **`1M`** | **`20.00 GiB`** *(+`2.50 GiB` raw index)* | **`~10.25 GiB`** | **`640 MiB`** | **`40 MiB`** | **`~1.05 GiB`** |

Cold-read floor per decode step (`10 × 512 × 8,192 B`): `40.0 MiB/tok` @ 0% L1 hit · `4.0 MiB/tok` @ 90% · `0.8 MiB/tok` @ 98%.

### `Hy4.1-flash-INT4` (30 SWA + 12 DSA MLA layers, `4,608 B`/4-tok group, `511` selected/layer/step)

| Context ($T$) | Stock 12L DSA Latent (`EXACT` BF16) | Cold Latent (`FAST` INT8 `kv_lora` + BF16 `qk_rope` est.) | Resident BF16 `group_keys` (`12L`) | Device Dir (`16 B/grp`) | Virtualized `EXACT` Resident Total *(w/ `16K` L1 = `216 MiB` + `34 MiB` SWA)* |
|---:|---:|---:|---:|---:|---:|
| `128K` | `1.69 GiB` | `~0.90 GiB` | `96 MiB` | `6 MiB` | `~352 MiB` |
| `256K` | `3.38 GiB` | `~1.80 GiB` | `192 MiB` | `12 MiB` | `~454 MiB` |
| `512K` | `6.75 GiB` | `~3.60 GiB` | `384 MiB` | `24 MiB` | `~658 MiB` |
| **`1M`** | **`13.50 GiB`** | **`~7.20 GiB`** | **`768 MiB`** | **`48 MiB`** | **`~1.04 GiB`** |

Cold-read floor per decode step (`12 × 511 × 4,608 B`): `26.95 MiB/tok` @ 0% L1 hit · `2.70 MiB/tok` @ 90% · `0.54 MiB/tok` @ 98%.

---

## 4. Hardware-Specific Policy

| Hardware | Tier Rule | Practical Payoff |
|---|---|---|
| **`1× Strix Halo`** (`gfx1151`, 128 GiB UMA) | **Disable `L2` Host-RAM tier (`0 B`)** — host and GPU share physical LPDDR5X. Use `UMA L1 -> coherent DMA ring -> NVMe L3`. | `Qwen4` `B=1` fits fully in UMA; payoff is `C >= 4` multi-session and parked sessions. **`Hy4.1` (`81.17 GiB` weights)** gains safe `B=1` headroom and `C=4–8` long sessions. |
| **`2× Strix Halo`** (256 GiB UMA + USB4) | **Never fetch remote KV over USB4 mid-decode.** Keep KV rank-local via layer/TP ownership. | Both `Qwen4` and `Hy4.1` (`~41–44 GiB` weights + `6.75 GiB` latent/rank) fit `1M` in local UMA. Use NVMe `L3` only for persistent rank-lockstepped shared prefixes. |
| **`RTX PRO 6000`** (`sm_120a`, 96 GB GDDR7 + PCIe Gen5) | **`L2` Host DDR5 MUST precede `L3` NVMe** (`~50+ GB/s` pinned DMA vs NVMe latency). | `Qwen4` unlocks 12–24 live `1M` sessions in DDR5. **`Hy4.1` (`81.2 GiB` weights in `89.4 GiB` GDDR7) unlocks `B=1` `1M` `EXACT`** (`1.04 GiB` GDDR7 + `13.5 GiB` DDR5, `~50 µs/step` est. @ 90% hit). |

---

## 5. Minimal Implementation Roadmap

- **Phase-0 Gate:** Capture native `QSA` / `DSA` `selected[]` block-ID traces across `128K–512K` real code and multi-turn workloads to measure the L1 miss curve $M_l(c)$ and coalesced extent latency under concurrent Engram reads.
- **PR 1 — `ExtentIo` + `IoArbiter`:** Lift the 4 KiB record limit in `src/ds41_file_reader.cpp` to `8,192 B` and `36,864 B` (9-page) super-extents; add lifecycle-tracked double-buffered pinned slabs, unified `P0..P3` arbitration, and `tools/bench/kv_tier_trace_bench.cpp`.
- **PR 2 — `EXACT` Virtual KV Core:** Add generation-tagged device `KvBlockDirectory`, `BailoutMailbox`, `L1 <-> L2 <-> L3` transitions with CRC32C checksums, and inverse-permutation indirect gather into existing `selected_flash_kv_tiled.hpp` / `attn_selected_blocks.cuh`.
- **PR 3 — Model Bindings & Lazy Prefixes:** Bind `Hy4.1-flash-INT4` and `Qwen4-35B-A3B` (retiring sealed Qwen4 `raw_index` to save `2.50 GiB` @ `1M`), wire lazy `PrefixDirectory` / `PrefixRing` restore, and validate `strix-serve --profile exact` bitwise parity including speculative rollback and `C=4` cohorts.
- **PR 4 — Marginal Allocator & `FAST`/`TURBO` Codecs:** Online per-layer marginal-benefit L1 slot allocation (placement-only, `EXACT`) plus independent `gate_v2.py`-qualified cold payload codecs (resident index remains BF16).

## 6. Kill Criteria

Reject any implementation or preset that:
- Changes any `selected[]` block ID, token ID, or logit bit under `--profile exact`.
- Archives uncommitted/speculative tokens before commit seal.
- Allocates a duplicate `L2` Host-RAM KV pool on UMA, or skips `L2` DDR5 straight to NVMe on discrete GPUs with available RAM.
- Fetches remote KV over USB4 during decode.
- Scans historical index files from NVMe on decode steps or freezes stale working sets across steps.
- Introduces a second attention kernel family, breaks graph replay on L1 hits, or hides allocations outside `KvCapacity`.
- Ships lossy compression without passing `tools/strix-gate/gate_v2.py` (`>= 800` rows/class) on the exact same execution path used for throughput claims.
