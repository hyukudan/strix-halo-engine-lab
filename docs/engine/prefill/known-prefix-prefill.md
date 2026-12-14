# Explicit known-prefix prefill

Source integration only; runtime, arithmetic and performance admission remain pending.

`--known-prefix-window --known-prefix-prefill-rows T` selects T=16..32768. Values above 8192 must be multiples of 32. It requires all four explicit setup inputs: `--known-prefix-workspace-budget-bytes N`, `--known-prefix-host-metadata-budget-bytes N`, `--known-prefix-uma-budget-bytes N`, and `--known-prefix-host-headroom-bytes N`. The first three must be positive. Headroom must cover the reported simultaneous native host and device pools; zero or insufficient headroom is refused. This applies to explicit tiled routes even under `--baseline`, which does not restore the old acceptance because these pools are reserved regardless of bundle switches. The metadata limit covers two retained arena-vector payload copies; The reservation also charges known completion-order, logit-map/view and terminal-host-row payloads at setup peak. Fixed selection metadata and allocator/driver overhead require the caller's headroom. This is a declared reservation upper bound, not measured RSS or proof of physical fit. Unknown backing views are counted conservatively, without invented alias keys.

The entire T-row striped arena is reserved before its allocation. Execution is step-major using existing closed eight/four/two-row operators and explicit serial suffixes, not complete eight-row forwards or a general GEMM implementation. Routed union scratch remains sized for eight rows. Its summary describes only the last eligible group in the last internal tile. Actual completed dispatch counters are reported separately from the eight-row selection ledger. Legacy per-window logical saving fields are zero for T, not a measured zero or a performance claim. Final-state validation remains available; state-only exports describe consumed inputs without an emitted bonus.

The old `--known-prefix-rows 2|4|8` selector and all defaults remain unchanged. T cannot be combined with that explicit selector or prompt lookup. Output policy remains explicit: all-rows is the default, terminal-row is optional, and state-only is permitted only with zero generated tokens. No padding tokens or invented terminal prediction are used.

## Bound the automatic tile

`STRIX_PROMPT_TILE_MAX` sets a ceiling, in rows, on automatic CLI and HTTP prefill tiles.
For example, `STRIX_PROMPT_TILE_MAX=8192` keeps the ordinary load-time fit checks while
excluding larger primary and measured candidates. A limit of 3000 permits the existing T2048
owner and smaller fallbacks. A limit of 16384 still needs an eligible shape to select T16384.
The limit never forces a larger tile, changes the context request or supplies a memory budget.
An explicit `--known-prefix-prefill-rows` still uses its manual contract.

The shared planner ranks measured trials against the permitted incumbent at the same prompt shape.
Ties keep the incumbent. The admitted tile can be smaller if memory or the slot reservation requires
it. Check `prompt_tile_limit` (policy `prompt-tile-max@1`), `T` and the fallback or serving notice
in `--print-effective-config`. The limit constrains the primary owner. A kernel inside a tile may
use a different row count. The arithmetic policy stays fixed.

Unset the variable or set it to `0` to restore normal admission. Positive values below the smallest
supported tile (16), non-decimal values and overflow are refused. `--baseline` and
`STRIX_QPF2K_DEFAULTS=0` suppress the automatic policy. YaRN does not admit a nonzero ceiling.
This is an experimental schedule. Verify all IDs, logits and state under the selected profile
before comparing complete-workload medians. A lower ceiling alone establishes no performance claim.

## Measure and select single-device HIP call sizes

Sweep 1024, 2048, 4096, 8192, 16384 and 32768 rows per call with the explicit tile control. Use the same model, profile, prefill options, device and output policy. At each prompt length, record the median time for the complete prefill, including the tail. Compare outputs and state before using a measurement. T32768 remains experimental pending native qualification.

Set `STRIX_QPF2K_CALL_COSTS` to a JSON file for the automatic CLI or HTTP prefill route. Each element gives `prompt_rows`, `call_rows` and `prefill_us` as positive integers. Include the incumbent tile at every measured prompt length. For example, the following values illustrate the file format.

```json
[
  {"prompt_rows": 32768, "call_rows": 16384, "prefill_us": 20000000},
  {"prompt_rows": 32768, "call_rows": 32768, "prefill_us": 19000000}
]
```

The planner uses the largest measured prompt length that fits the CLI prompt or the HTTP owner's context. It tries tiles with lower measured cost than the incumbent, in ascending cost order. The existing admission checks still cover the arena, host metadata, UMA and GTT, and the HTTP slots. If the incumbent has no matching measurement or the faster tiles do not fit, the planner uses the incumbent ladder. Effective configuration reports the selected tile and `measured-prefill-call-cost` when selected by the sweep. Explicit prefill geometry and `STRIX_QPF2K_T16K` take precedence. `STRIX_SERVE_ROUTE=0` or `STRIX_SERVE_T16K=0` bypasses the sweep on HTTP.

## Exact prefill organisation switches pending device receipts

These switches change launches, copies or scheduling only. Each is written to keep every bit, and none has a same-build device receipt yet (host tests only). The baseline and `STRIX_QPF2K_DEFAULTS=0` turn every one of them off.

| Switch | Default | Effect | Restore the incumbent |
|---|---|---|---|
| `STRIX_QSA_FINAL_CONE` | off (opt-in, `=1`) | When the final-block cone stops right after the terminal layer's indexed-attention step, that step runs as two launches: rows `[0, split)` write only the persistent K/V and raw index keys, rows `[split, rows)` run the full step. `split` is the cone's first row rounded down to the 256-row launch grid, which keeps the launch ladder's row grouping; a full tail of fewer than 512 rows still leaves the tiled projection form for the ladder form (same bits by the tiled routing contract, not yet shown on a device); no split is taken when that leaves no prefix or fewer than 16 full rows. Needs `STRIX_QSA_CACHE_ONLY`. | unset or `0` |
| `STRIX_QSA_CACHE_ONLY_SKIP_Q` | off (opt-in, `=1`) | A cache-only step (the last layer's indexed-attention step of a headless block, or the prefix rows of the terminal-row cone) leaves the Q and index-Q input projections out of every input launch; index-K, K and V run in launches with fewer output segments, and the startup line `QSA prefill cache-only` names the skip. Needs `STRIX_QSA_CACHE_ONLY`. | unset or `0` |
| `STRIX_QPF2K_T16K_SINGLE_PASS` | off (opt-in, `=1`) | A prompt of 8,193 to 16,384 rows takes one partial T16384 pass instead of T8192 plus a remainder. `STRIX_QPF2K_T16K=0` and `STRIX_SERVE_T16K=0` override it and the UMA/GTT fallback to T8192 applies. Outside that row range it selects nothing: the automatic wide owner keeps its file-backed table reservation. | unset or `0` |
| `STRIX_QPF2K_HC_WEIGHT_CACHE` with `STRIX_QPF2K_HC_WEIGHT_CACHE_BYTES` | on when the capacity plan grants a budget | Packs the HC down weights and copies the HC up weights once per model residency instead of per call. The byte budget is the capacity plan's grant: the bank's size is priced from the model's own dimensions and granted only from the device and UMA room left after every required reservation of the admitted tile, and never above one sixteenth of the available host memory (`qwen-capacity hc-weight-cache grant-bytes=... reason=...`). A declared `STRIX_QPF2K_HC_WEIGHT_CACHE_BYTES` (`K`/`M`/`G`/`T` suffixes accepted) replaces the grant; `0` declares no cache. The bank is built only when it also fits the device's free memory at build time; otherwise the decline is recorded and the per-call path runs. No budget is compiled in. Routes that do not resolve the tile ladder (HTTP serving, YaRN) get no grant and keep the declared budget only. | `STRIX_QPF2K_HC_WEIGHT_CACHE=0`, or `STRIX_QPF2K_HC_WEIGHT_CACHE_BYTES=0` |
| `STRIX_QPF2K_HC_OUT16_FORM` | unset = `4` where it applies, else `0` (`0`..`4` force a form) | Schedule forms of the HC out16 kernel, each written to produce the incumbent's bits (same operands, the same ascending K16 chain per accumulator). `1`: shared-memory-only stage barriers. `2`: `1` plus the up operand read as the FP16 image the residency weight bank holds (needs the weight cache; without the image the Q8 decode runs). `3`: `2` on a 64-row block. `4`: `3` plus the recompute input preload: each stream's BF16 rows of the block are loaded as 16-byte vectors during that stream's matrix loop into a 16 KiB shared-memory stage that the epilogue reads (the same bits, instead of 2-byte loads after the loop). `4` needs the packed image, 16-byte aligned stream rows and at least 8 rank blocks, else it runs `3`. The recompute epilogue with `STRIX_QPF2K_HC_OUT16_VEC8` keeps form `0`. Unset runs `4` only where all of its conditions hold and form `0` elsewhere (never `3` or the Q8-decode forms); on gfx1151 form `4` builds with 0 B scratch and no spills, and the Qwen4 32K ABBA against `3` kept the logits and state hash at -103.9 ms (1x) and -97.4 ms (2x). The baseline, `STRIX_QPF2K_DEFAULTS=0` and a GSQ owner keep `0`. | `0` |
| `STRIX_QPF2K_HC_OUT16_VEC8` | off (opt-in, `=1`) | The HC out16 recompute epilogue loads its BF16 stream values as 16-byte vectors staged through shared memory. | unset or `0` |
| `STRIX_QPF2K_GDN_OUT_TILED_PREFIX` | off (opt-in, `=1`) | GDN output projection and FP16 core rows take the tiled prefix for calls off the 32-row grid. `STRIX_QPF2K_GDN_TILED_PREFIX=0` overrides it. | unset or `0` |
| `STRIX_QPF2K_GDN_CORE_PAIRWISE` | off (opt-in, `=1`) | The fused GDN core (conv, recurrence and gated norm in one launch) launches two blocks per value head and is admitted only when every block fits on the device at once; a model with more value heads than half that capacity otherwise runs the unfused row kernels (the startup line `QPF2K GDN core residency ... -> unfused kernels`). With the switch a plain launch may exceed the capacity: a block waits only for the other half of its head, so the heads beyond the capacity start as slots free (`-> fused core (pairwise grid ...)`). The cooperative launch and the witness core keep whole-grid admission. | unset or `0` |

A requested `STRIX_QSA_FINAL_CONE`, `STRIX_QSA_CACHE_ONLY_SKIP_Q`, `STRIX_QPF2K_HC_OUT16_VEC8`, `STRIX_QPF2K_HC_OUT16_FORM` (`1`..`4`), `STRIX_QPF2K_GDN_OUT_TILED_PREFIX`, `STRIX_QPF2K_GDN_CORE_PAIRWISE` or `STRIX_QPF2K_T16K_SINGLE_PASS` is part of the numerical identity of session and prefix-state caches, so state written with one is not reused by a run without it. Unset or `0` leaves the identity unchanged. They leave the identity, and the cone and query skip may become defaults, only after a device receipt shows logits and all seven state payloads bit-identical to the incumbent, including row counts with `rows % 32` in {8, 16, 24} and, for the cone, full tails below and at or above 512 rows and one T8192 case. `STRIX_QPF2K_HC_OUT16_VEC8`, `STRIX_QPF2K_GDN_OUT_TILED_PREFIX` and `STRIX_QPF2K_GDN_CORE_PAIRWISE` also need a measured ABAB win before any becomes a default; the pairwise grid runs the heads beyond the capacity in a second round, so its receipt compares it with the unfused kernels at the model's head count.
