# Burst depth, paged lookup decode binding and the block drafter contract

Three opt-in pieces of the greedy speculative decode route. Each one changes which rows are
drafted or how many are verified; the target verifies every row, so the emitted ids equal the
route without it. All are off by default, admitted by FAST and TURBO only, and declined by name
(one `strix-decline/v1` record) on any other tier or route. EXACT and baseline runs keep their
bits: nothing here is read on those paths. The [adaptive width](#adaptive-width-of-a-block-proposal)
of a block drafter's cycles is a fourth piece with its own rule: it is on by default wherever a
block drafter is bound and has an off switch. Its [pass carry](#pass-carry) is opt-in.

| switch | values | default | tiers | needs |
|---|---|---|---|---|
| `STRIX_PAGED_TRIGRAM_LOOKUP` | `0`, `1` | `0` | FAST, TURBO | a greedy verify-window route |
| `STRIX_PAGED_TRIGRAM_LOOKUP_ORACLE` | `0`, `1` | `0` | diagnostic | the lookup bound |
| `STRIX_MTP_BURST_DEPTH` | `0`, `1` | `0` | FAST, TURBO | `[drafter.policy.burst]` in the model specification |
| `STRIX_MTP_SURVIVAL_FEEDBACK` | `0`, `1` | `0` | FAST, TURBO | admitted chained burst depth and a measured solo verify cost |
| `STRIX_BLOCK_DRAFTER_FILE` / `--block-drafter-file FILE` | a GGUF file | unset | FAST, TURBO | `[drafter.policy.block_contract]` in the model specification |
| `STRIX_DFLASH_PASS_CARRY` | `0`, `1` | `0` | scheduling only | a bound block drafter with the adaptive width and `[drafter.policy.burst]` |

`--print-effective-config` and `GET /v1/capabilities` report `mtp_paged_lookup`,
`mtp_burst_depth` and `block_drafter_file` (requested, admitted, reason, identity); the effective
configuration prints each object only when its switch is set, so a configuration without them is unchanged. Request receipts
carry `mtp_paged_lookup` and `mtp_burst_depth` when the source is bound.

## Paged lookup in the decode loop

`include/strix/spec/lookup/paged_lookup_draft.hpp` is the decode binding of the paged-history
trigram lookup (`paged-trigram-lookup-v1`, [engine binding](../paged-kv-binding.md)). One owner
serves a single stream and a served cohort; each request holds one slot whose history is its
prompt and then every verified token.

Round of a request:

1. A cohort round asks the device once for every bound lane (`prefetch`) before the members draft.
2. `propose` returns the lane's copy at the rows the cycle can verify: the caller's row cap, the
   verify window, the output budget and the context. A hit drafts the cycle with no predictor
   forward; the incumbent sources then see the cycle as an external copy.
3. `finish` appends the anchor and every verified output but the last to the history. The device
   append is queued and launched, every lane in one launch, before the next query. The history
   is never uploaded again after the request opens; a rewind uploads the slot once.

A device call that fails retires the device for the rest of the owner's life and the host
statement, which the device images equal byte for byte, serves every later round.
`STRIX_PAGED_TRIGRAM_LOOKUP_ORACLE=1` compares every device proposal with the host statement of
the same query, counts differences in the receipt and uses the host row.

The HIP device is `src/spec/mtp/hip/hip_mtp_paged_lookup.hip`: the mirror of
`src/spec/lookup/paged_lookup_engine_hip.hpp` on a stream of its own. Startup prints
`strix-paged-lookup/v1` with the slot count, the slot capacity, the image bytes and whether the
device is live. A request that finds no free slot drafts without the lookup.

## Burst depth

`include/strix/spec/dflash/burst_depth.hpp` (`burst-depth-b4-b8-b16-dinkelbach-v1`) binds the
shared width planner to a route's verify launches. It serves a chained drafter and a block
drafter alike.

- The lane's gear B in {4, 8, 16} bounds the predictor drafts of a cycle to B - 1. A round that
  emits at least `b8_to_b16_promote` tokens promotes B8 to B16; B16 holds while rounds emit at
  least `b16_hold_min`; a low moving average with a short round enters B4; `b4_recover_min`
  returns to B8.
- The gear is bounded by the model's `max_block` and by the route's widest verify launch. A
  route whose widest window has 8 rows drafts B16 as B8.
- In a solo cost-model cycle the logistic-survival Dinkelbach cut keeps the leading drafts worth
  their verify rows: the d that maximises expected tokens over predicted round time. The cost
  table is a declared shape until one verify launch has been measured; until then nothing is cut.
  A cohort round keeps the cut of its batch window controller and only moves the gear.

The policy is model data (`[drafter.policy.burst]`). Every model binds it the same way from its
generated constants: `STRIX_MODEL_BURST_DEPTH_POLICY(strix::model_data::<model>)`. Startup prints
`strix-burst-depth/v1`. A model without the table declines the switch with reason `policy`.

### Chained MTP feedback

`STRIX_MTP_SURVIVAL_FEEDBACK=1` lets the solo width cut learn from verified outcomes.
It requires `STRIX_MTP_BURST_DEPTH=1` and keeps the burst policy's tier and route checks.
Baseline, EXACT, the separate survival controller and an unpriced cycle cannot use it.
Set the switch to `0` or omit it to keep the original logistic predictions. No setting of
this switch changes block drafting, target verification or the maximum window.

Each lane starts from the original probabilities. After a completed cut, the shared
calibrator updates the conditional probability at each reached draft depth. The first
verified rejection counts as one failure. Later rows, unverified proposals and a suffix
from an external source carry no observations. The next cut uses the corrected curve
with the existing measured costs. A new selector starts with no history.

An admitted selector reports `survival_feedback` in its burst receipt under identity
`mtp-burst-survival-feedback@1`. Each lane reports reached and accepted rows, with
squared errors for the original and corrected predictions on the same observations,
both overall and by depth. Require observations and actual window cuts before drawing
conclusions from a timing run. The switch is opt-in pending device identity and timing.

## Adaptive width of a block proposal

`STRIX_DFLASH_WIDTH_ADAPT` (flag, default `1`; `0` restores the incumbent choice) sizes the verify
window of a cycle whose candidates come from one pass of an external block drafter
(`include/strix/spec/dflash/block_proposal.hpp`, `block-width-adapt-v1`, and
`MtpMinPWindowController`). It is scheduling only: the target verifies every row, so the emitted
ids equal the route with the switch off. A copy span from row 0 and every cycle the route's own
drafter serves keep the incumbent window choice.

On the Qwen block arm, adaptation also enables the source's logistic width cut after its cost
model has observed a verify launch. An explicit `STRIX_MTP_BURST_DEPTH=0` disables that cut;
`=1` retains its ordinary admission. Baseline disables block adaptation in both halves: the
source keeps the route's depth and every cycle, and the window owner returns to the incumbent
choice. The chained MTP drafter's burst default remains off.

- **Window choice.** The window owners the proposal can fill are ranked by expected tokens per
  millisecond. The expected tokens are the source's own per-row acceptance; the cost of an owner
  is its measured cycle time, or the line through the measured owners around it, or one measured
  owner scaled by a per-row share. The first two block cycles of a session take the widest owner
  the proposal fills, which measures the later rows; no owner is probed for its own sake after
  that.
- **Recent acceptance.** The per-row counts forget at a fixed rate per round, and a row nobody
  reached lately takes the pooled rate of the rows that were. A text the drafter follows badly is
  cut to a narrow window on the third cycle; a text it follows keeps the widest window.
- **Gears.** With `[drafter.policy.burst]` in the model specification, the lane's gear B in
  {4, 8, 16} bounds one pass to B - 1 ids, inside the drafter's block and the route's widest
  window. A route whose widest window has 8 rows drafts B16 as B8.
- **Source arbitration.** The wall time from commit to commit prices the block source and the
  route's own drafts in tokens per millisecond. After a short warm-up the route's drafter is
  probed for a few cycles; the faster arm keeps the cycles and the other is probed again at a
  doubling interval. A new sequence starts with the block source.
- **Sequence start.** A served request and the request after an abandoned cycle start from the
  configured prior: block source, gear B8 and no acceptance history, also when the request
  begins at the position the previous one ended.

The exit record `strix-dflash-speculation/v1` carries an `adaptive` object (rounds per gear,
cycles left to the route's drafter, switches, probes and both measured rates) when the switch
is on. Host fixtures: `tests/mtp_window_controller_tests.cpp` and
`tests/dflash_block_verify_tests.cpp` assert token identity with a synthetic target through
windows of 4, 8 and 16 rows. The live Qwen verifier still admits 2/4/8-row owners; the fixtures
do not establish native B16 support. Compiler, native token/logit/state identity and timing
qualification of the new adaptive default remain pending.

### Pass carry

`STRIX_DFLASH_PASS_CARRY` (flag, default `0`; `block-pass-carry-v1`) separates the two bounds of a
block cycle: the gear bounds the ids of one drafter pass, the route bounds the ids of one verify
window. With the switch on, a pass drafts the gear's ids even where the route's widest window is
narrower, and the ids past the window wait.

`BlockAdaptation::max_block` caps the verify window. Its separate `pass_max_block` caps a carried
pass (zero inherits `max_block`); the resident binding bounds it by the checkpoint's native block
and the model's burst policy, independently of the route's widest verify launch. A B16 round is
counted only for a pass that drafts 15 ids; a B16 gear shortened to one R8 window counts as B8.

- The waiting ids become the next cycle's candidates, with no drafter pass, only when the window
  verified and accepted every id it was given and the target's own next id equals the id the pass
  drafted at that row. They are then exactly what the pass proposed after the new pending id.
- Any other outcome drops them and the next cycle drafts again: a rejected or unevaluated row,
  another next id, a cycle of another source, a declined or abandoned cycle, a new sequence.
- On a route whose widest window has 8 rows, one B16 pass (15 ids) serves two windows: 7 ids, the
  matched next id, 7 ids. The verify launches are the route's own 2/4/8-row owners; no 16-row
  verify launch exists and none is claimed.
- The logistic width cut still prices one window. A plan that keeps the whole window leaves the
  ids past it to the carry; a plan that shortens the window drops them.
- It needs the adaptive width and `[drafter.policy.burst]`. `STRIX_DFLASH_WIDTH_ADAPT=0`, baseline
  and an explicit `STRIX_MTP_BURST_DEPTH=0` keep every pass at one window.

The `adaptive` object of `strix-dflash-speculation/v1` then carries `carry` (cycles served without
a pass, their ids, passes whose waiting ids were dropped). Host fixtures in
`tests/dflash_block_verify_tests.cpp` state the rule and assert token identity with a synthetic
target on 4- and 8-row routes. The switch stays opt-in until a device receipt records the emitted
ids equal to the route without it and a measured gain.

## Block drafter checkpoint contract

`include/strix/spec/dflash/block_drafter_contract.hpp` (`block-drafter-gguf-contract-v1`) states
what a block drafter checkpoint must be for a target model and checks a file against it. The
target declares the contract in `[drafter.policy.block_contract]`: the drafter family and layer
count, the target tap layers and tap point, the storage class of the projections and of the K/V
context projections, the block rows and the shortlist head geometry. The target's hidden width,
vocabulary, layer count and residual streams come from its own dimensions.

The checkpoint is one GGUF file whose metadata carries the drafter's `config.json` text under
`strix.dflash.config` and whose tensors are the drafter's inventory, by their bare names or under
the `strix.dflash.` namespace. `inspect_block_drafter_gguf` reads the header and the tensor
directory only. Every difference is named and none is repaired: a named file that differs is a
startup error.

Every model binds the contract the same way:
`STRIX_MODEL_BLOCK_DRAFTER_CONTRACT(strix::model_data::<model>, streams)`.

| model | declaration | status |
|---|---|---|
| `qwen3.8-flash-next` | five layers, taps 5, 15, 25, 35, 45, block 8, BF16 | from the published drafter's `config.json` |
| `qwen4-35b-a3b` | five layers, taps 4, 12, 20, 28, 36, blocks 8 and 16 | provisional: no checkpoint is published for this target |

Admission is a statement about the file. Running it is the route's own answer
(`BlockDrafterRoute`): the HIP decode route has no resident block drafter binding, so an admitted
file is reported (`strix-block-drafter/v1`) and declined as `route-unbound`, and the MTP drafter
keeps running. Binding the resident forward to this route is separate work with its own device
gates.

## Checks

- `tests/paged_lookup_draft_tests.cpp`: every proposal against the host statement over a
  recording device, the cohort prefetch, the queued appends, the commit stride, the oracle,
  device retirement, slot reuse, rewind and the lossy slot.
- `tests/dflash_burst_depth_tests.cpp`: the model policy from the specification against the
  generated constants, the route bound, the gear rounds, the uncalibrated and calibrated cut and
  the admission rule.
- `tests/block_drafter_contract_tests.cpp`: the declarations of both models from the
  specification against the generated constants, the checkpoint check with every difference named
  and the GGUF directory reader on a file written by the test.
- `tests/hip_mtp_paged_lookup_tests.hip` (built with `-DSTRIX_BUILD_PAGED_KV_LOOKUP_FIXTURES=ON`):
  one-lane and eight-lane rounds on the device with the oracle on. Exit 77 without a device.

No timing claim is made here: the three pieces stay opt-in until a device receipt records the
emitted ids equal to the route without them and a measured gain in a named regime.
