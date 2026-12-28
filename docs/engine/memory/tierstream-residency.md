# TierStream expert placement

The shared host planner reads the model's `[tierstream]` table. DS41 embeds its
declaration at configure time. Rebuild after changing that file.

- `layer_weights` has one positive integer per expert bank, in descriptor order.
  Each tier uses highest averages independently and keeps the seed order within
  a bank. Omitting weights preserves global seed order.
- `pin_experts` and `fixed_experts` are additive lists of zero-based
  `[bank, expert]` pairs. `fixed_layers` pins entire banks. Fixed experts take
  resident slots first and remain protected when temporary prompt holds end.
  The CLI adds pairs with `--pin-experts 0:7,2:14`. IDs are global before EP slicing.
- `units_per_layer` describes unequal bank widths. Uniform models use their
  routed expert count or `experts_per_layer`.
- `moe_layers` maps backbone banks to model layers. By default a hybrid
  pattern selects the predecessor of each E, otherwise all layers participate.
  `extra_banks` counts trailing banks such as MTP.
- `guard_layers` extends the union of each Engram layer and its predecessor
  when present. This metadata is available to placement tools. Loading a model
  does not rewrite existing stripe manifests.

## Restart files

On HIP, pass `--native-experts DIR/desc.json --residency-save FILE` and use
`--residency-seed FILE` on restart. Both are opt-in. A single rank writes FILE.
EP2 writes FILE.rank0 and FILE.rank1. Each rank prefers its suffixed seed if
present and otherwise filters FILE. Saved keys retain global IDs. Shutdown
writes a temporary file before renaming it and logs failures on stderr.
CUDA retains its automatic seed and save selection.

A v2 file starts with a single header line followed by whitespace-separated
bank and expert pairs in descending priority.

```text
tierstream/residency-v2 sha256=<model-digest> layers=2 units_per_layer=3,5 n=3
1:4 0:2 1:0
```

The digest and full geometry must match. The reader also accepts
`ds41-residency-v1` with uniform widths and flattened keys. Both backends
write v2. A seed affects placement only and contains no model weights.

## Runtime decay, ragged slicing, and GLM disk queue

- **Single-pass epoch decay** (`include/strix/exec/tierstream_rows.cuh`): callers that open one
  TierStream token per full forward pass (`begin_pass` / `end_pass`) use `epoch_scale = 1` via
  `resolve_epoch_scale(gated_layers, /*single_pass_tokens=*/true)` / `set_single_pass_tokens(true)`
  instead of scaling by `gated_layers`, preventing over-decay of decode heat across layers.
- **`--ragged` front-offset weight slicing** (`src/nemochonk/tiers.hpp`): `plan_bank` / `open_bank`
  accept `layer_offset` and slice static recipe `layer_weights` with `slice_layer_weights` when
  leading layers are omitted into a compacted `RaggedExpertBank`.
- **GLM `disk_queue=auto`** (`src/cuda/models/glm/producer/disk_queue.hpp`): `auto_disk_queue_bound`
  reserves `clamp(6 * L, 8, 24)` (where `L` is the number of read locations: unit file plus
  `--weight-dirs` entries), capped by the staging buffer count when nonzero.

  This is a planning allowance. GLM probes `ts_budget_in_dg_library` with the final
  descriptor and directories before open and refuses an unbudgeted depth. Shared
  rows also probe AUTO for disk landings, including primary-only layouts. A
  landing requires at least two readers. Explicit depths from the existing
  resolver (`STRIX_TIERSTREAM_DISK_QUEUE`, then CLI precedence) bypass AUTO.

## GLM placement and cache telemetry

The default placement keeps the existing routes census and residency ordering.
With scored or auto eviction, `--expert-routes cost-v1:placement.txt` selects
experimental EXACT startup admission. Each non-comment line gives a unique
flattened key, prefill heat, decode heat and estimated bytes per second.
Heat is nonnegative. Blank lines and lines beginning with `#` are ignored.
The saved residency prefix stays first. Remaining keys sort by descending
`unit_bytes / bandwidth * (decode + prefill / (1 + prefill))`, with zero
for missing keys and round-robin ties. At equal cost a sweep contributes
less than one decode hit. This changes initial placement only. Live victim
selection remains with the resolved library policy. Device identity is pending.

GLM interval and since-open diagnostic ratios use promoted / issued
(`landing_precision`) and late / promoted (`late_ratio`). A zero denominator
or missing evidence gives JSON null. For a key trace, `transfer_amplification`
divides H2D bytes by demanded miss bytes counted once per key in the window.
`thrash_rate_k` counts evictions followed by demand within `thrash_k` passes
(inclusive) divided by all window evictions. Reuse consumes the eviction.
Aggregate stats lack these key events, so both trace metrics remain null there.

## Runtime policy (`[tierstream.policy]`)

`strix::tier::TierPolicy` (`include/strix/tier/runtime_tier_plan.hpp`, `src/core/runtime_tier_plan.cpp`)
centralizes runtime TierStream settings under `[tierstream.policy]` and `[tierstream.policy.winpf]` in
the model TOML files (`models/deepseek-v4.1-flash.toml`, `models/glm-5.3-flash.toml`,
`models/nemochonk_flash_422b.toml`).

- **Precedence:** `default < TOML < env (STRIX_TIERSTREAM_*) < CLI`. Unknown keys and out-of-range
  values fail closed with `std::invalid_argument`.
- **Window prefetch (`winpf`):** off by default (`enable = false`, `prior = "none"`). Enable explicitly
  with `STRIX_TIERSTREAM_WINPF_ENABLE=1` or CLI flags (`--winpf` on DS41, `--winpf-enable` on NemoChonk).

## Auto-seed and `TSHPRIO1` hint-prior

- **NemoChonk `seed = "auto"`** (`src/nemochonk/tiers.hpp`, `src/models/nemochonk/run.cu`): selecting
  `seed = "auto"` (TOML, `STRIX_TIERSTREAM_SEED=auto`, or `--residency-seed auto`) resolves
  `STRIX_NEMOCHONK_RESIDENCY` when set, otherwise `<desc_path>.residency` (or
  `<desc_path>.ragged<offset>.residency` for ragged descriptors; `.rank<R>` per EP rank). Saves use
  atomic write-and-replace (`atomic_write_file`) and reloads validate the model SHA-256 and full
  geometry.
- **`TSHPRIO1` hint-prior writer and validator** (`include/strix/tier/hint_prior.hpp`,
  `src/core/hint_prior.cpp`): `HintPriorRecorder` records `(token_id, gated_layer, experts)` hits and
  atomically writes frozen `tierstream/hint-prior-v1` (`TSHPRIO1`) binaries (NemoChonk CLI:
  `--capture-hint-prior FILE`, consumed with `--winpf-enable --winpf-prior FILE`).
  `validate_hint_prior` verifies structure, descriptor identity, and SHA-256 on load.
