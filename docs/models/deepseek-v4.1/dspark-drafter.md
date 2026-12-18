# deepseek41 DSpark drafter

Status: host reference and device kernels of the draft model's own layers, bitwise equal on the real
weights. The pair serve and CLI routes supply target taps and greedy verification. Files: `include/strix/deepseek41/dspark/ds41_dspark.hpp`,
`src/deepseek41/dspark/ds41_dspark.cpp` (host), `include/strix/deepseek41/dspark/hip_ds41_dspark.hpp`, `src/deepseek41/dspark/hip_ds41_dspark.hip` (device),
fixtures `tests/ds41_dspark_tests.cpp` (CPU) and `tests/hip_ds41_dspark_tests.hip` (GPU). The routed and
shared experts are the MoE window of `moe.md`.

## Model interface

The draft file (`deepseek41-dspark`) holds three stages `mtp.0-2`; it has no embedding or output head and
uses the target's `token_embd` and `output`.

- **Input of a committed target row:** for each of target layers 37, 38 and 39, the mean over the four
  hyper-connection copies of that layer's input stream; concatenated (15,360 values). `main_x =
  main_norm(main_proj(.))` (Q8_0 15,360 -> 5,120, RMSNorm).
- **Per-stage ring:** every stage keeps `kv_norm(kv(main_x))` with RoPE at the row's position, as an FP8
  entry (512 E4M3 codes and 16 E8M0 scales, one per 32), in a ring of 128 entries (position p in slot
  p mod 128). All three stages read the same `main_x`; each has its own `kv` projection and ring.
- **Draft step** from the last committed token t at position p (the rings hold positions up to p - 1):
  - block of five rows at positions p..p+4: t, then four noise tokens (id 128799), embedded with the
    target's table and expanded to the four copies;
  - three stages, each a full block with the hyper-connection mixes (Sinkhorn), window-only attention
    (theta 10,000, no YaRN; 64 heads of 512, one shared K = V head, per-head sink) over the ring's
    positions plus the five block rows, every block row seeing all five (bidirectional inside the
    block), and the MoE (128 MXFP4 experts top-3 plus the Q8_0 shared expert);
  - head: collapse with the last stage's FFN pre coefficients, final RMSNorm, the target's output head;
    block row i (i = 0..4) gets the Markov bias `head_m * embed_m[token_i]` (rank 256, F16) where
    `token_0 = t` and `token_{i+1}` is the argmax of row i; five drafted tokens for p+1..p+5;
  - confidence of row i: `w . [hc_pre(x)_i, embed_m[token_i]]` (F32 weight of 5,376).
- The attention of a stage collapses the copies with the previous sub-layer's pre coefficients (identity
  for stage 0), as the target's blocks do.

## Numerical identity `ds41-dspark-v1`

Declared arithmetic, host = device bitwise:
- Q8_0 linears: the A8 activation contract and the declared Q8_0 product of `formats.md`. The grouped
  output projection is eight 4,096 -> 1,024 products, one per head group, run as a routes product.
- Short F16/F32 dots (confidence, attention scores): FP32 products in the wave order (lane l sums terms
  l, l+32, ... from 0 in ascending order, then the butterfly `v[l] += v[l ^ d]`, d = 16..1).
- Long sums (RMSNorm sums of squares, hyper-connection mix dots and stream statistic): the chunked order
  `chunk_sum` — chunks of 640 terms, each in the wave order (one wave each), chunk sums added in
  ascending order; `rstd = 1 / sqrt(mean + 1e-20)` with the correctly rounded root.
- Markov bias: `markov_dot` (lane l takes elements 8l..8l+7 ascending, then the butterfly).
- Sinkhorn split: `exp` is the declared exponential of `ds41_moe.hpp`; sums of four in the order
  `((a + b) + c) + d`; 20 column and 19 row normalizations as in the model.
- `hc_pre`: `((p0 x0 + p1 x1) + p2 x2) + p3 x3`; `hc_post`: `post_k x + (((c0k s0 + c1k s1) + c2k s2) + c3k s3)`.
- RoPE: cos/sin computed in double on the host and rounded once; pairs of adjacent elements, no fused
  operations.
- FP8 entries: per group of 32, scale `2^ceil(log2(max(amax, 1e-4) / 448))`, codes E4M3 round-to-nearest-even
  of `clamp(x / scale, +-448)`.
- Attention per (row, head): scores `wave_dot(q, k) * 512^-0.5` over the keys in order (ring positions
  ascending, then block rows); `m = max`; `e_j = exp(s_j - m)`; `sum = (sum_j e_j) + exp(sink - m)` in
  key order; `o[d] = (sum_j e_j v_j[d]) / sum`; inverse RoPE of the output.
- Argmax: larger value first, lower index on ties.

The drafter's numerics never change output tokens: every drafted token is verified by the target.

## Verify and rollback

A verify window has rows `t, d_1..d_k` at positions p..p+k (k <= 5, so up to six rows). With `g_j` the
target's greedy token after row j, the accepted count a is the longest prefix with `d_j = g_{j-1}`;
rows 0..a are committed, the target's state of rows a+1..k is rolled back, and `g_a` is the next t at
position p+a+1 (`verify_greedy`). Tokens equal target-only greedy decoding by construction.

The drafter needs no rollback: block rows never enter a ring, and the main rows of the window are
appended only after the verify, for the committed rows only (`append` / `append_hidden`). Rows of
target-only steps (no draft) are appended the same way, and can be batched until the next draft step.

`choose_drafts(confidence, cost, min)` picks k by expected tokens per cost, with the survival
`prod sigmoid(confidence)`: the confidence head is an input to the window choice, never the acceptor.

## Shared pair serving

Text serving uses the shared text-greedy scheduler (the cohort route) by default. With a
discovered or explicitly specified DSpark asset the model drafter runs by the shared
lane-speculation regime: drafts while at most four requests are live, plain rounds above
(`STRIX_DS41_LANE_SPEC=0` turns it off, `=1` drafts at every width up to
`--dspark-max-inflight`; set the same value on both ranks). A single live request uses the
shared lane speculator. Concurrent requests use the shared row planner to verify several lane
windows in one target pass on both ranks. A drafter on each rank proposes for the slots it owns.

Use `--no-dspark` or `STRIX_MTP=0` to disable all speculation, including context lookup.
The default cohort has a 16-row physical forward budget on both arms
(`STRIX_DS41_BATCH_ROWS16=0` limits it to eight rows).
`--dspark-max-inflight` bounds model-draft concurrency and `--dspark-window fixed:R` caps the
shared planner's window at R rows. The target decides every committed token.

## Device path (round 2)

- **MoE routes on the device:** `build_routes_kernel` writes the CSR of `build_window_routes` (same order,
  same combine order) from the router's ids into persistent buffers; the union is padded to rows x top_k
  slots and the window kernels skip slots without entries. No host sync or allocation per draft step
  (`STRIX_DS41_DSPARK_GPU_ROUTES=0` restores the host routes).
- **Wide-row Q8_0 kernel:** when the A8 rows of a linear do not fit in LDS (main_proj, width 15,360; out_b,
  width 8,192 with five rows), `q8_rows_kernel` reads the weight once for up to 8 rows and the activations
  from memory; per (row, output) it is the declared Q8_0 product, so the bits do not change
  (`STRIX_DS41_DSPARK_WIDE_ROWS=0|1|2`: off, when needed (default), every multi-row linear).
- **Cohort with one live request.** Two drafting ranks divide slots. Only the owner
  holds the surviving slot’s committed taps, draft rings and vocabulary edits. A local
  lead proposal can also skip the follower call. Splitting the head here would require
  mirrored contexts and a collective proposal decision. Keep the owner protocol.
  With `--dspark-vocab full`, the owner remains eligible for its per-context shortlist
  (`STRIX_DS41_DSPARK_SHORTLIST=0` disables it). `STRIX_DS41_DSPARK_GROUP_PREP=1`
  also groups a lone slot’s tap flush and vocabulary updates before its ordinary draft.
  The default is off. At shutdown each rank reports grouped C1 calls and aggregate
  shortlist and full-head counts. Check these on a C1-only run to isolate the domain.
- **HIP batch target graphs (experimental, off by default).** Set `STRIX_DS41_BATCH_GRAPHS=1`
  on both ranks to cache fixed Q8 query and KV projections, router and expert segments
  per layer, and the integer hybrid head. The split shared-expert path captures only the
  routed expert segment of the FFN. Position-dependent attention, Engram reads, host
  copies and transport remain eager. Layer timing and tracing disable capture.
  `--no-graphs` vetoes both batch and draft capture, including the existing non-hybrid
  head. Shapes are shared across routes. Each cache falls back to eager after
  64 recaptures of evicted keys. Receipts count submissions and recaptures by route. Cohort steps wider than a single
  verify window use `cohort_wide`. Native shutdown reports target counts separately
  from drafts. Verify complete IDs, logits and state against eager on both ranks before
  using timing results. Device identity and performance qualification remain open.
  With the batch graphs on, `STRIX_DS41_BATCH_GRAPH_SPANS` (default on; `=0` keeps the two fixed segments per layer
  described above) captures every maximal run of at least two device-only steps as one graph. A run ends at an Engram
  read, the per-segment attention kernels (window write, compressor, indexer and attention), a tensor-parallel o_b or
  MoE half-sum exchange, and the head. The hyper-connection sites, projections, o_a, router, shared and routed experts
  and their stores fall inside. One rank has no exchanges, so each layer is two graphs. Trellis and K2 sites keep their
  per-stream workspaces. A replay applies the host state recorded with the graph and replays only from the recorded
  entry state; any other entry state runs that span eagerly and prints one notice. The kernels and their order match
  eager execution, so the result is EXACT by construction. Device identity against eager remains to be checked.
  Startup prints `deepseek41 batch forward: target graphs=spans|segments`, and `STRIX_DECODE_GRAPH_STATS=1` reports
  new span captures under route `batch-spans`.
- **HIP draft graphs (experimental, off by default).** Set `STRIX_DS41_DSPARK_GRAPHS=1` on each
  drafting rank. Set it to `0` or pass `--no-graphs` to the pair server to keep eager execution.
  Device MoE routing is required. Each drafter caches up to 128 executables across stage shapes,
  single-head domains and device-gated candidate chains. With an active shortlist, head and
  chain submissions stay eager to preserve capacity for stable stages. Ring attention, variable extra rows,
  transfers and rank exchanges stay outside capture. A failed capture runs eagerly. Launch errors
  propagate. Cohort receipts count graph segments under `draft` (single) and `draft_lanes`
  (packed passes). Native batch reports draft totals at shutdown. The device test
  `strix-hip-ds41-dspark-tests` needs both model files for the eager/replay comparison.
  Pair identity and complete-workload timing remain open.
- On single-node HIP with `--serve-route native`, `STRIX_DS41_DSPARK_BATCH_1PASS=1` also
  batches rounds with at least two selected model drafts. Each selected slot flushes its
  context before submission. Replies follow selection order. Singleton drafts and the
  default setting retain serial execution. Native batch parity and timing await device checks.
- **Batched draft (opt-in, `STRIX_DS41_DSPARK_BATCH_1PASS=1`):** `DeviceDrafter::draft_batch` with two or more
  contexts runs one forward per pass of up to `STRIX_DS41_DSPARK_BATCH_LANES` contexts (default 16, at most 48)
  instead of one draft per context. The stateless operations (hyper-connection sites, norms, A8 quantization, the
  Q8_0 projections, router, experts, combine, head product) run once over every lane's rows; the block embedding,
  the block attention over the lane's ring and the Markov chain over the lane's vocabulary stay per lane. A
  projection is read once per product launch of the pass (parts of 5 to 8 rows, the single draft's row class)
  instead of once per context, and the head once per 8 packed rows of the lanes that share a vocabulary domain.
  `STRIX_DS41_DSPARK_BATCH_WIDE=16|32` moves the projections and the head to the wide-row kernel at that row
  count. A single request, a call that names one sequence twice (its lanes would share that context's extra-id
  logits), a split head (two ranks) and host-built routes keep one draft per context, and a pass left with one
  lane (17 contexts in passes of 16) runs the single draft for it; the default (`0`) is one draft per context.
  `batch_stats()` names the form and its reason. The Markov chain in its default candidate form still downloads
  its counts and waits on the stream once per lane, so a pass is one forward with one wait per lane: state that
  next to any timing of this switch. The scratch is allocated by `set_sequences` and counted in
  `DeviceDrafter::footprint`. Schedule and invariants: `ds41_dspark_batch_plan.hpp`
  (`strix-ds41-dspark-batch-plan-tests`). Identity gate: `strix-hip-ds41-dspark-tests` compares every lane's
  tokens and confidence bits against one draft per context for both Markov forms, several passes (one of them
  16 + 1 lanes), a repeated sequence and the wide rows. Status: implemented, device gate and timing pending; not a default.
- **Candidate-chain admission on the device (default on, `STRIX_DS41_DSPARK_MARKOV_DEVICE_GATE=0` restores the host
  form; read at construction; EXACT schedule):** the candidate Markov chain (`STRIX_DS41_DSPARK_MARKOV=cand`, the default) is
  admitted only when every chained row of both vocabulary halves holds C candidates (a nonfinite head logit refuses
  it). The host form downloads those counts and waits on the stream in the middle of every draft, once per lane
  of a batched pass. With the device form and one rank, the chain kernels test the counts themselves
  (`gated_cand_kernel` / `gated_pick_kernel` of the shared `markov_cand_kernels.hpp`, predicate
  `include/strix/spec/dspark/markov_cand_gate.hpp`) and the counts reach the host in pinned words with the draft's own
  reply, so a draft or a whole batched pass enqueues with no host wait between the head and the reply. A refused
  chain writes no token. The host then redoes it with the full chain, over the resident logits for a single draft and
  as one host-form draft from the lane's staged inputs for a batched lane. Both forms give the same drafts, bit for bit.
  A split head (two ranks, cooperative draft) keeps the host form: its payload exchange already waits on the host and
  its full chain exchanges every step. No device memory is added; the pinned words are 40 bytes per draft or lane.
  `DeviceDrafter::markov_gate_stats()` reports the form, its reason, the chains admitted on the device and the
  refused ones. Host tests: `strix-dspark-markov-gate-tests`. Device identity: `strix-hip-ds41-dspark-tests`
  (`test_markov_gate`, host form against device form for single and batched drafts). Status: default on with one
  rank; with the shortlist head, one-rank decode +8.3 % (served ids unchanged). `STRIX_DS41_BASELINE=1` exports 0.
- **Markov chain:** one fused pass per step over the vocabulary rows (one wave per row, a 16-byte load per
  lane: `markov_dot` order, lane l takes elements 8l..8l+7) with a per-block argmax and a pick kernel.
  Certified pruning by norm bounds was measured and dropped: the Markov bias is as large as the logit
  spread (std 3-5, up to 38) and nearly full rank, so Cauchy-Schwarz keeps all 129,280 rows and a rank-128
  split still keeps 18-116 K.
- **Draft vocabulary** (`Vocab`, `DeviceDrafter::set_vocabulary`): the ids below `core` plus up to 8,192
  extra ids (context or language-pack tokens, rows gathered from the resident head). A reduced vocabulary
  is a separate draft identity; output tokens stay the target's greedy tokens.
- **Appends from device memory:** `append_hidden_device` (the target window's captured rows).

## Draft vocabulary, two ranks and the survival controller

- `ds41_dspark_vocab.hpp`: draft vocabularies are id lists (core16k..64k, per-language packs). `auto:<dir>` picks
  the pack whose 16k list holds the most prompt tokens (at least 2 and 5 % of the prompt): core32k + pack;
  otherwise core48k. Prompt tokens and every committed token are added as context rows
  (`Drafter::add_context`, `DeviceDrafter::add_vocabulary`). `STRIX_DS41_DSPARK_VOCAB=full|<N>|auto:<dir>|files:...`.
  A restricted vocabulary is a draft-only identity; the target's output is unchanged.
- **Shortlist head (default on, `STRIX_DS41_DSPARK_SHORTLIST=0` restores the full head; read at construction).** A full-vocabulary
  `set_vocabulary` of a drafter with one or more contexts on a single rank takes the shared shortlist domain
  (`include/strix/spec/dspark/shortlist_domain.hpp` over the hot-rare table, miss window and fallback rule of
  `include/strix/spec/dflash/shortlist_head.hpp`). Each context owns its own shortlist domain and packed extra-row
  buffer. Two-rank split heads use the full vocabulary for dynamic domains by default because
  prompt history can differ between owners. Explicit restricted vocabularies remain unchanged.
  **Two-rank opt-in (EP2 cohort):** with `STRIX_DS41_DSPARK_SHORTLIST=1` set explicitly on both ranks, a drafter whose
  caller replicates histories (`DeviceDrafterOptions::replicated_history`; set only by the EP2 cohort pair, where both
  ranks own every slot and make the same collective calls) keeps the shortlist domain on the split head (reason
  `shortlist-split`). Each rank scores half of the domain by position, as for the full head: rank 0 the first
  21,120 static rows, rank 1 the other 11,648 static rows and every packed extra row. Prediction from bytes alone
  (Q8_0 rows of 5,440 bytes): about 115 MB per rank per shortlist draft instead of about 352 MB. When the drafter
  enters two-rank mode (`set_rank`), the ranks exchange their admission words once, before any draft: whether the
  rank opted in and its static rows and dynamic slots. If only one rank set the switch, or the geometries differ,
  both ranks throw at startup. Before each draft call the ranks exchange an 8-byte digest of every lane's context,
  anchor, draft depth, decision and domain. A mismatch throws on both ranks, so neither rank starts an exchange the
  other would skip. The default (switch unset) and the
  native-route cooperative draft (owner-local histories) keep the full split head unchanged. No two-rank device receipt
  exists yet, so this mode stays opt-in.
  Under `STRIX_DS41_DSPARK_BATCH_1PASS=1`, lanes sharing the same `core` prefix (including shortlist lanes with
  per-context extra rows) coalesce into one shared core head pass while each lane scores its own extra rows into its
  own context buffer. The head reads ids `[0, static_rows)` in place from the resident
  Q8_0 head, the control range (the tokenizer's added-token block) and up to `dynamic_rows` gathered rows of the
  prompt's and the committed stream's other ids. `add_vocabulary` feeds the domain: ids reported before the first
  draft are prompt context, later ids are committed ids, scored against the head as it stood. A full table rewrites
  one slot in place (second chance), so the gathered rows stay bounded (honoring open `GROUP_PREP` leases without
  mid-group stream syncs). The draft after a miss, or after
  `miss_trigger` misses in the last `miss_window` committed ids, runs the full head. The policy values are model data
  (`[drafter.policy.block_shortlist]`; `STRIX_DS41_DSPARK_SHORTLIST_ROWS` / `STRIX_DS41_DSPARK_SHORTLIST_SLOTS` override the static rows and
  slots). An explicit restricted vocabulary or invalid world count keeps the incumbent
  domain (`shortlist_stats().reason`). With the defaults (32,768 static + 1,280 control + 8,192 slots), a shortlist
  draft reads 42,240 of 129,280 head rows. Prediction from bytes alone: about 452 MiB less head traffic per draft,
  about 2.2 ms at 215 GB/s, before the cost of the full-head drafts that follow misses. It is a draft identity
  (`shortlist`): the target verifies every drafted row, so served ids are unchanged. Measured with the device gate:
  one-rank decode +8.3 % against the full head. `STRIX_DS41_BASELINE=1` exports 0. Host tests:
  `strix-dspark-shortlist-domain-tests`.
- `DeviceDrafter::set_rank(rank, 2, exchange)`: each rank evaluates half of the vocabulary rows (head product and
  Markov pass) and exchanges an 8-byte candidate (value, id) per Markov step; both ranks keep the better one (larger
  value, lower id), so the tokens equal the one-rank draft. `strix-ds41-dspark-rank` runs one rank over the
  communicator (USB4 stream devices of the detected topology, or TCP for debugging).
- `SurvivalController` (`STRIX_DS41_DSPARK_WINDOW=survival[:c0,..,c5]`): per-depth P(draft correct | earlier
  drafts correct) from 8 confidence bins, learned online from verify outcomes; the window maximizes expected
  tokens per cost, with periodic full windows for exploration.

### Experimental expert traffic estimate

For the balanced two-rank 275+325 pack, use `--dspark-window expert:GBps`
on native serve or the automatic singleton path. The rank driver takes
`STRIX_DS41_DSPARK_WINDOW=expert:GBps`. Replace `GBps` with a positive
integer giving sustained decimal GB/s per rank. Restore `controller`
on serve or unset the rank driver variable to return to its fixed default.

The model assumes independent uniform top-6 sets from 384 experts. After
`b` base rows, expanding to `r` rows adds an expected
`384 * ((1-6/384)^b - (1-6/384)^r)` experts per layer. Price their three
projections across 40 layers at a nominal 3.02 bits per weight and half
the traffic per rank. Use this transfer time as a floor on incremental
verification cost. The controller still maximizes expected committed
tokens per second and retains exploration. The estimate ignores route
correlation, rank imbalance and cache residency. Device qualification is pending.

## Speculative driver and flags

`ds41_dspark_driver.hpp`: `SpeculativeTarget` (step a token, give the drafter's input row of that step),
`Drafter` (host `HostDrafter`, device `DeviceDrafterAdapter`), `generate_greedy` and
`generate_speculative`. The driver verifies a window row by row and feeds a draft only after the previous
draft matched, so the target needs no rollback; it is the protocol reference and the on/off test.
Flags: `STRIX_DS41_DSPARK=1` (drafts on), `STRIX_DS41_DSPARK_WINDOW=fixed:N` (N = 0..5, default 5) or
`auto[:c0,..,c5]` (`choose_drafts` on the confidence head with the window costs).

## Chained 2-block windows (opt-in, `STRIX_DS41_DSPARK_CHAIN2`)

Off by default. A chained window carries up to `chain_drafts = 10` drafts, so one target pass of up to 11 rows
can commit up to 11 tokens. The policy is the shared engine-neutral header `strix/spec/chain_window.hpp`. DS41
binds it in `ds41_dspark.hpp` (`draft_block`, `ChainDraft`, `verify_greedy_chain`, `choose_chain_drafts`) and in
`ds41_dspark_driver.hpp` (`ChainPolicy`, `chain_policy_from_env`).

- Block 1 is the usual draft from t at position p. Block 2 is a draft from d_5 at positions p+5..p+9 (RoPE at its
  true positions). It proposes d_6..d_10.
- The rings hold committed target rows only, so block 2 has no target rows for positions p..p+4. It has two
  contexts:
  - `ring`: the committed ring. Positions p..p+4 are a gap.
  - `tail`: block 1's own per-stage block kv entries at positions p..p+4. They sit as a scratch tail between the
    ring and block 2. On the device, block 1 writes those entries straight into a per-stage buffer (its own
    attention reads them there, so the capture copies nothing). Only when block 2 is drafted, a scratch copy of
    each stage's ring gets them in those slots (`DeviceDrafter::chain_scratch_bytes` = 210,672 B, allocated on
    first use). A window without a second block pays no copy. The attention kernel is unchanged.

  The attention window is 128 positions back from block 2's first position. Neither context writes a committed
  ring, and neither drafter state nor rings are rolled back. Both contexts are a separate draft identity: the
  drafter was not trained on them, so their acceptance must be measured.
- Verify is unchanged in kind. Rows `t, d_1..d_k` (k <= 10) run in one target pass. `verify_greedy_chain` accepts
  the matching prefix a. Only rows 0..a are committed and appended to the drafter; rows a+1..k roll back. Served
  tokens equal target-only greedy.
- `STRIX_DS41_DSPARK_CHAIN2=0` is the incumbent: no second block, no capture, the same windows.
- `STRIX_DS41_DSPARK_CHAIN2=1` gates on block 1. When the window policy chose all five drafts and
  `prod sigmoid(c_0..c_4) >= STRIX_DS41_DSPARK_CHAIN2_MIN_SURV` (default 0.6), block 2 is drafted. Then
  `choose_chain_drafts` picks k in [5, cap] by expected tokens per cost. Cost is
  `blocks_for(k)` drafts plus verify(k + 1 rows), taken from `STRIX_DS41_DSPARK_CHAIN2_COSTS=v1,..,v11[,draft]`
  (ms). The default is a prediction curve: R1 36.7 ms, +3.2 ms per row to R6 = 52.70 ms, then +1.5 ms per row
  to R11; one draft is 10.4 ms.
- `STRIX_DS41_DSPARK_CHAIN2=2` drafts block 2 on every drafted window, with k = cap. This is for acceptance
  calibration.
- `STRIX_DS41_DSPARK_CHAIN2_CTX=ring|tail` picks block 2's context (default `ring`).
- cap = min(10, the verify route's rows - 1, rows left). `strix-deepseek41-dspark-rank` verifies through
  `DeviceForward`. With chaining on, it builds the forward for a 16-row verify window
  (`DeviceForwardOptions::window_rows`, `verify_window_rows` in `ds41_dspark_driver.hpp`), so all ten drafts run in
  one target pass (k = 10, 11 rows). With chaining off, the forward keeps the incumbent 8-row layout.
  `--window-rows N` (8..16) names the width. `--bench-rows` or `--oracle-rows` sizes above 8 select 16 rows
  automatically, so `--mode bench --bench-rows 1,...,11` measures V1..V11 on one forward.
- The rank trace (`STRIX_DS41_DSPARK_TRACE`) records block 2's drafts and confidences (`d2`, `c2`).
  `tools/bench/ds41_dspark_chain2_calib.py` scores all ten depths against the final greedy output, and gives
  predicted rates for `CHAIN2=0/1/2` per content class. Those rates are predictions, not timing receipts.

### Verify windows above eight rows (`DeviceForwardOptions::window_rows`)

`DeviceForward` takes windows of up to `window_rows()` rows: 8 by default (`max_window_rows`), up to 16
(`max_verify_rows`) when built wider. No kernel changes. The limits came from three places:

- The window ring holds `kWindow + window_rows` entries. A window of R rows writes the slots of its R positions
  before its rows read, so the ring must hold 128 + R entries. The default ring of 136 entries loses a live key
  from R = 10 on. `export_state` and `import_state` re-slot to the 136-entry state layout
  (`reslot_window_ring`), so states stay interchangeable.
- The window-fold attention takes at most `kMaxRows` = 8 rows per call. A wider window runs the attention in parts
  of at most 8 consecutive rows. Each part is the call a narrower step makes for those rows, and later parts read
  the earlier parts' keys from the ring.
- The step scratch, the trellis staging and the head rows hold `window_rows` rows. The other sites already take 16
  rows, the same launches as a sixteen-row step of the batch forward: the Q8_0 / FP8 x A8 sixteen-row products,
  the F16 / F8 lanes kernels, the router (parts of 8) and the route builder (up to 16).

The 8-row default is the incumbent byte for byte: same buffers, ring and launches. Every kernel of the forward
and the drafter translation units has identical gfx1151 machine code. `strix-deepseek41-rank --window-check`
takes sizes up to 16 (wider sizes build the 16-row forward) and is the device gate. It checks every row's argmax
and vocabulary-slice FNVs against the R1 run, with rejected rows rolled back.

## Tests

- CPU (`strix-ds41-dspark-tests`): F16 and E4M3 codes, FP8 entries, the wave order, Sinkhorn and block
  attention against double-precision oracles, RoPE, the verify protocol and a speculative decode
  simulation (four window policies, tokens identical to greedy). With `STRIX_DS41_Q2_GGUF` and
  `STRIX_DS41_DSPARK_GGUF` it runs the host drafter on the real weights (`STRIX_DS41_DSPARK_DUMP=<dir>`
  writes inputs and outputs).
- GPU (`strix-hip-ds41-dspark-tests`, through the node's GPU turn): every kernel against the host on
  synthetic data; with the model files, the whole drafter on the real weights: main rows, ring seeding
  over 130 positions (wrap-around), draft steps at positions 130, 133 and 7 (stage streams, head input,
  Markov embeddings, logits, tokens, confidence), appends after a verify, and a smoke timing.
- Chained windows. CPU (`strix-ds41-dspark-tests`):
  - block attention with the gap and with the tail, against the double oracle, plus bitwise identity at offset 0;
  - `verify_greedy_chain` at every rejection depth a = 0..10;
  - the driver in gated and forced modes, for both contexts, at every rejection depth: tokens equal greedy and
    `CHAIN2=0`, and the committed rows equal the greedy rows;
  - an 11-row window runtime with rollback;
  - the `CHAIN2=0` identity and a negative control, a block 2 that writes the ring.

  `strix-spec-chain-window-tests` covers the shared policy. GPU (`strix-hip-ds41-dspark-tests`, real weights):
  device block 2 (ring and tail) equals `draft_block` on the host bit for bit, and the committed rings stay
  untouched.
