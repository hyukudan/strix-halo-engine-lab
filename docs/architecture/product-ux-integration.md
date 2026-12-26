# Product UX & Cluster Integration Architecture

This guide defines exact wiring points for the Strix product/cluster UX modules and specifies the contracts for the remaining roadmap items (#16, #18, #19, #20, #21).

---

## 1. Module Wiring Matrix

| Module | Header / Source | Primary Call Sites | Wiring Action |
|---|---|---|---|
| `model_store` | `include/strix/cli/model_store.hpp` | `src/cli/cli.cpp`, `models/*.toml` | Resolve aliases, sidecars, tables, and drafter paths from the per-user store before falling back to explicit `--asset`. |
| `link_doctor` | `include/strix/cli/link_doctor.hpp` | `src/cli/doctor.cpp`, `strix doctor --links` | Run lane, RX-error, CLX, and `gpu_poll` checks (advisory only; print root commands, never mutate host state or suggest disabling IOMMU). |
| `launch_planner` | `include/strix/cli/launch_planner.hpp` | `src/cli/cli.cpp` (`run`/`serve`/`plan`), `src/serve/api.cpp` | Single source of truth for profile (`exact`/`fast`/`turbo`), context, slots, drafter, pair mode, and `--explain` reason string emitted identically by CLI, API, and dashboard. |
| `chat_repl` | `include/strix/cli/chat_repl.hpp` | `src/cli/cli.cpp` (`strix run`) | Default `strix run MODEL` to interactive text chat; keep legacy token-ID mode behind `--prompt-ids`. |
| `cluster_agent` | `include/strix/deploy/cluster_agent.hpp` | `src/cli/cli.cpp` (`cluster init`/`join`/`status`/`leave`), `src/serve/replica_proxy.cpp` | One-time join code + mDNS discovery (discovery only; trust comes from pinned node keys). Generate topology from measured links and verify build/model hashes before admission. |
| `nvme_probe` | `include/strix/cli/nvme_probe.hpp`, `src/cli/nvme_probe.cpp` | `src/cli/doctor.cpp`, `launch_planner` | Call `probe_storage_volumes()` → `advise_weight_striping()` to emit `--weight-dirs` only across **distinct** physical devices (never two partitions on the same SSD). |
| `pair_recovery` | `include/strix/deploy/pair_recovery.hpp`, `src/deploy/pair_recovery.cpp` | `src/serve/replica_proxy.cpp`, sharded rank coordinator | Drive `PairRecoveryStateMachine` on peer loss/tick/transport/identity events. Continue locally **only** when `fits_locally == true`; otherwise return HTTP 503 with bounded exponential backoff and strict identity verification. Never switch models silently. |

---

## 2. Single Launcher with Loadable HIP / CUDA Backends (#20)

Goal: retire the rival Windows ZIPs and keep one `strix` / `strix-serve` executable across platforms.

- **Plugin ABI**: Each backend ships as a shared library (`strix_backend_hip.{so,dll}`, `strix_backend_cuda.{so,dll}`) exporting a single C entry point:
  ```c
  // Returns a versioned vtable; nullptr if runtime initialization fails.
  const StrixBackendVtable* strix_backend_entry(uint32_t abi_version);
  ```
- **Discovery order**: executable directory → `$STRIX_BACKEND_DIR` → platform libdir (`lib/strix/backends/`).
- **Capability check**: the CLI queries compiled model adapters and architectures from the loaded backend vtable (never inferring capability from file existence alone).
- **Packaging**: one core package (`strix`, `strix-serve`, `models/*.toml`, `support/matrix.toml`) plus optional backend packages depending on `core`. On Windows, derive build targets from CMake metadata instead of hardcoding `package.cmd`.

---

## 3. RTX + Strix Separately Labelled Pools (#18)

Preserve strict `execution_identity` equality inside every replica pool while supporting heterogeneous hardware on one router/cluster:

- **Pool abstraction**: `ReplicaProxy` manages named pools keyed by `(pool_id, execution_identity)`:
  - `pool_id = "strix-uma-0"` (`execution_identity`: HIP pack/tier/numerics/levers)
  - `pool_id = "rtx-cuda-0"` (`execution_identity`: CUDA pack/tier/numerics/levers)
- **Routing rule**: requests default to the configured primary pool or explicitly select a pool via `"pool"` / model alias suffix (`model@rtx`, `model@strix`). The router **never** mixes workers with differing `execution_identity` inside the same pool.
- **Future prefill/decode split**: once cross-vendor KV/activation transport is qualified, a `disaggregate` plan binds a prefill pool to a decode pool with explicit latency/bandwidth gates and receipt telemetry.

---

## 4. >2 Ranks Sharded Execution Contract (#19)

Current guard: `src/cli/cli.cpp:373-374` refuses `world > 2` for native pair routes. Lifting this restriction requires:

- **Topology contract**: ordered rank list `[0 .. world-1]`, each entry specifying `node_id`, `host`, `port`, `link_class` (`rdma` | `usb4` | `tcp`), and `measured_gbps`.
- **Collective semantics**:
  - Replace hardcoded peer rank assumptions (`rank ^ 1`) with ring / tree collectives parameterized by `(rank, world_size)`.
  - Admission checks **all** ranks share identical `execution_identity`, `model_id`, and `world_size`.
- **Transport ordering**: qualified RDMA → USB4 → TCP (only with explicit `"slow link"` banner; never silent).
- **Recovery**: integrate `PairRecoveryStateMachine` with `expected_world_size = world_size`; losing any rank pauses sharded execution with HTTP 503 unless `fits_locally` is true.

---

## 5. Signed `strix update` / `rollback` Contract (#21)

Current stubs: `src/cli/cli.cpp:616-617` print `"not available in this release"`.

- **Manifest**: signed JSON envelope (`manifest.json` + `manifest.json.sig`, Ed25519 detached signature verified against bundled release public keys):
  - `version`, `channel` (`stable` | `beta`), `platform`, `arch`, `backend`
  - `artifacts[]`: `{ name, url, size_bytes, sha256 }`
  - `min_rollback_version`
- **Install layout**: immutable versioned directories under `<prefix>/versions/<version>/` with atomic symlink/junction swap for `current` and `previous`.
- **Safety rules**:
  1. Download to staging, verify Ed25519 signature and every artifact SHA-256 **before** touching `current`.
  2. Refuse updates that downgrade below `min_rollback_version` unless `--allow-downgrade` is passed.
  3. Run `strix doctor --json` smoke check after swap; on failure, automatically revert `current` → `previous`.
  4. `strix rollback` swaps `current` ↔ `previous` and preserves user config and model store untouched.

---

## 6. Dashboard JSON Schema (#16)

Extends `GET /status` (served by both `ApiService` and `ReplicaProxy`) with optional top-level objects so existing clients remain backwards-compatible:

```json
{
  "topology": {
    "mode": "pair_split",
    "reason": "does not fit on one node",
    "world_size": 2,
    "nodes": [
      {
        "node_id": "node-a",
        "pool": "strix-uma-0",
        "rank": 0,
        "role": "leader",
        "state": "healthy",
        "execution_identity": "strix-worker-v1|ds|q4|fast",
        "pinned_key_fp": "sha256:..."
      }
    ]
  },
  "links": [
    {
      "from": "node-a",
      "to": "node-b",
      "class": "usb4",
      "streams": 2,
      "measured_gbps": 62.4,
      "rx_errors": 0,
      "clx_ok": true,
      "gpu_poll": "off",
      "status": "ok"
    }
  ],
  "tiers": {
    "vram_used_bytes": 0,
    "uma_used_bytes": 85899345920,
    "kv_used_bytes": 4294967296,
    "disk_tier_enabled": false,
    "weight_dirs": ["/mnt/nvme0", "/mnt/nvme1"]
  },
  "onboarding": {
    "first_run": false,
    "join_enabled": true,
    "code_active": true,
    "code_expires_at": "2026-12-22T10:00:00Z"
  }
}
```

> **Security invariant:** `GET /status` never emits plaintext join codes. The one-time code is printed once by `strix cluster init` on the operator's terminal.
