# Sixteen-row BatchForward steps

For a routed rot-lut overlay, `STRIX_DS41_ROT_LUT_REUSE_ROUTES=1` lets the
untiled batch walk borrow the router's expert groups and slot map on the same
stream. The input IDs, dimensions, expert range and bank base must match.
BM64 batch walks borrow the matching row and slot arrays. One wave builds
balanced descriptors of up to 64 rows and indexes groups of up to 16 rows
for the M16 grid. Gate/up and down share those descriptors and indices.
Mismatched inputs, 32-row tiles and device prefill keep their own plans.
Set the switch on both ranks before loading. Unset or `0`
keeps the original launches. This candidate awaits native identity and timing
checks against that path with the same pack and profile.

One `BatchForward::step()` can hold up to sixteen real rows over every request: the
model data `[drafter.policy] forward_rows = 16` in `models/deepseek-v4.1-flash.toml`
(generated into `strix/model_data/deepseek_v4_1_flash.hpp`). The default step width is
`[drafter.policy] default_rows = 8`; `STRIX_DS41_BATCH_ROWS16=1` selects sixteen rows and
`=0` eight; both ranks must use the same value (the serve hello checks it). Sixteen-row
steps are bit-exact per request (pair gate: 12 and 16 requests and DSpark at eight, 0
rows differ) but slower served: decode B=1 + C8 8x128 FAST, three A/B pairs, C8
65.45-65.83 tok/s with sixteen rows against 67.05-68.14 with eight (B=1 equal). At
eight requests the drafter runs for every request while the window controller buys
almost no window.

`BatchForward::row_limit()` reports the limit captured by a forward.
`BatchForward::configured_row_limit()` reports the setting for planning before
construction. `BatchForward::max_rows` (`[drafter.policy] window_rows = 8`) is the
maximum consecutive segment of one request, including a speculative window.
For example, sixteen requests can each contribute one row, or two requests can
each contribute eight rows. Longer segments are rejected before state changes.

DSpark plans its windows inside the same step budget (`BatchSpecOptions::max_rows`
0 = the forward's `row_limit()`): at eight requests each one keeps its row plus
up to one draft row on average, where an eight-row step left no row for a draft.
The serve cap on drafting requests defaults to `serve::drafting_lanes(rows)`
(eight at sixteen rows, four at eight). The shared gate/up SwiGLU pair launches
take at most eight rows each, so a wider step is two launches of the same plans.

The batch runner accepts `--n` up to 16 (`--mode spec` up to eight requests, now inside a sixteen-row step). Planners
must pass the forward's runtime limit as the third argument of `plan_step()`;
the default argument retains the eight-row schedule. Each prompt segment is
still bounded to eight rows.

The wider step allocates sixteen-row activations, attention scratch, routing
storage, logits and exchange buffers. Dense Q8/packed and F16/F8 products share
weight loads across the wider rows. Routing uses a separate 128-entry builder
above 64 routes. Routed products and trellis adapters retain their existing
internal row tiles and iterate across the full union. Per-request attention
rings, compression carries, cache reservations and state-file layouts retain
their existing semantics.

For serving, the initial control block remains 512 bytes. Only a step above
eight rows exchanges a further 64 bytes containing rows 8 through 15. The hello
checks that both ranks agree on the row-limit flag. `--slots` can be up to
sixteen; `--prompt-rows` remains bounded to eight.

Qualification: native product tests and focused CPU tests pass; four-layer
two-rank emulation passes at nine through sixteen requests (each request's tokens,
rank-local logits digests and final state digest match its independent greedy
run). The full-model two-node comparison is the integration's identity receipt.

## Wide steps: up to 64 physical rows (opt-in, not qualified)

`[drafter.policy] physical_rows = 64` is the widest step the forward, the rank packets
and the control frame carry. `STRIX_DS41_BATCH_ROWS=N` (a multiple of eight up to 64,
the same on both ranks) names the step limit and wins over `STRIX_DS41_BATCH_ROWS16`;
without it nothing changes: the default stays `default_rows` and `ROWS16=1` stays
sixteen. Any other value of `STRIX_DS41_BATCH_ROWS` (20, 72, text) is refused when the
limit is resolved: it never falls back to another width. Row planning is host code in
`strix/deepseek41_batch_rows.hpp` (`strix-deepseek41-batch-rows-tests`).

A step of R rows is one pass over the weights and one exchange per join for all R
rows: a cohort of 64 one-row requests is one step instead of eight (limit 8) or four
(limit 16). Inside the step, the sites with a row cap launch in parts, each part the
launch a narrower step makes for those rows, so a row's arithmetic is unchanged:

| site | rows per launch above 16 rows |
|---|---|
| Q8_0, packed and native FP8 x A8 products (`enqueue_q8_0_a8`) | 16 (the sixteen-row kernel), then the row quantizer over all rows |
| the q_a + kv pair (`enqueue_q8_0_a8_pair`) | each site alone, in its parts of 16 |
| F16 and F8 rows of the step (`enqueue_f16_step_rows`, `_pair`) | 16: the decode kernels of a narrower step, never the prefill kernels |
| router scores and selection | 8 |
| route builder | one launch of the compact split builder (the only builder above 16 rows) |
| routed and shared expert products | unchanged: an expert's rows in the kernel's row class, any count |

Every other site already takes R on its launch grid. Nothing changes at or below
sixteen rows (the same launches, the same 64-byte control extension; at a limit of N
the extension holds rows 8 through N-1). A step that is not a multiple of sixteen
mixes row classes inside a site (17 = 16 + 1, 24 = 16 + 8, 40 = 16 + 16 + 8).

A limit above sixteen is admitted at load, before any allocation. The constructor
refuses it, with the reason, when:

- **Sampling is reserved above 32 rows.** HTTP serving reserves the sampled head.
  The control frame has a 32-bit mask and each rank allocates packed logits for
  its configured step capacity. Explicit limits of 24 and 32 admit sampled rows.
  One request still contributes at most eight rows. With eight live lanes,
  a draft ceiling of eight lanes and sufficient depth, the scheduler can fit
  two or three proposals per lane respectively. Actual depth depends on the
  controller. Wider limits require loading without sampling.
- **The compact split route builder is off** (`STRIX_DS41_ROUTES_FAST=0` or
  `STRIX_MOE_BATCH_DECODE=0`) or does not take the rank's expert interval.
- **The rank's residency exceeds its budget.** No memory size is compiled in. The
  budget is the device's total memory as the device reports it at load, or the
  deployment's explicit `STRIX_DS41_RANK_BUDGET_MIB` (whole MiB; `0` = no budget; any
  other text is refused). The ledger is `BatchForward::footprint()`'s terms at that
  limit (weights, trellis, slot state, KV pool, step arena), plus `held-at-load` (the
  device bytes already in use when the forward loads, measured), plus the owners the
  caller declares it allocates afterwards (`BatchForwardOptions::resident_pending`:
  `strix-deepseek41-serve` declares the drafter and the row scratch of a device
  prefill of a declared size).

Inside the budget the constructor prints the ledger once, by owner, with the budget's
source (`device` or `override`). The line says what it covers: without declared
owners it carries `pending-owners-not-declared`, and it is then the forward plus what
the device already held, not the rank's final residency. A device prefill sized with
`--prefill-rows auto`, the prefill's own weights and the prefix caches are sized later
from the memory then free and are not in the ledger.

The `strix-deepseek41-batch` speculative gate's control packet carries sixteen rows.
The capped Q8 sites read their weights once per 16-row part; a 32- or 64-row kernel
form in the shared Q8 family would remove that.

Status: host planning tests pass; the device paths are compiled and type-checked
only. Device gates still to run: the no-model site and route tests at 17 to 64 rows
(`strix-hip-ds41-layer-tests`, `strix-hip-ds41-native-fp8-tests`, the 384-assignment
route build in `strix-hip-ds41-formats-tests`), the identity gate
(`strix-deepseek41-batch --mode both` at step widths 17, 24, 32, 40, 56 and 64, each
request against its independent run) and the measured residency against the printed
ledger. The shared site launchers changed only above sixteen rows; the prefill and
single-device routes need their identity record before this merges.
