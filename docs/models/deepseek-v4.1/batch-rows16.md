# Sixteen-row BatchForward steps

One `BatchForward::step()` can hold up to sixteen real rows over every request: the
model data `[speculation] forward_rows = 16` in `models/deepseek-v4.1-flash.toml`
(generated into `strix/model_data/deepseek_v4_1_flash.hpp`). The default step width is
`[speculation] default_rows = 8`; `STRIX_DS41_BATCH_ROWS16=1` selects sixteen rows and
`=0` eight; both ranks must use the same value (the serve hello checks it). Sixteen-row
steps are bit-exact per request (pair gate: 12 and 16 requests and DSpark at eight, 0
rows differ) but slower served: decode B=1 + C8 8x128 FAST, three A/B pairs, C8
65.45-65.83 tok/s with sixteen rows against 67.05-68.14 with eight (B=1 equal). At
eight requests the drafter runs for every request while the window controller buys
almost no window.

`BatchForward::row_limit()` reports the limit captured by a forward.
`BatchForward::configured_row_limit()` reports the setting for planning before
construction. `BatchForward::max_rows` (`[speculation] window_rows = 8`) is the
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
