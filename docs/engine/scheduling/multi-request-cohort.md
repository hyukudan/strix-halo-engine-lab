# Several requests in one decode loop (cohort windows)

## Shared serving decoder

DeepSeek 4.1 can opt into experimental greedy dynamic verification with
`STRIX_COHORT_RAGGED_VERIFY=1` (default off). At 8 or 16 lanes the planner
uses lane acceptance history and the current row prices to allocate spare
rows within each admitted window. Cold lanes retain the existing probing
policy. Uniform windows, fixed depth and exact schedules keep their usual
planner. This option has no device qualification yet.

The shared cohort decoder owns admission, round scheduling, per-lane verification and
token publication for several independent requests. A backend binds prompt completion,
target forward and state commit hooks. Where the binding supports mixed rounds, prompt
slices, plain decode rows and draft verification windows share a forward within its row
budget. Each lane tracks its own slot, positions, selection policy and accepted frontier.
Greedy verification commits only that lane's matching prefix and target-selected token.
Cancellation or completion releases the lane through the session owner.

The session owns each lane's KV, recurrent state and accepted frontier. Pair bindings
coordinate admission and commits across ranks. The resolved route, supported requests and
effective scheduler settings are specific to each binding.

`STRIX_SERVE_KV_LOOKAHEAD_ROWS` adds provisional rows to the cohort's configured
byte reservation, beyond its normal draft window. The owner rounds the complete
reservation to the backing page geometry. The default adds zero rows. The
existing queue and replay rules govern requests waiting for capacity.

Prompt order inside the cohort is short-class first (`STRIX_SERVE_PROMPT_ORDER`) with an
eight-overtake starvation bound. The bound counts overtaking requests
(`STRIX_SERVE_OVERTAKE_UNIT=request`, default): a prompt served in several slices passes a
waiting prompt once, not once per slice, the same unit the admission queue uses. A waiting
prompt is aged at the first slice of the eighth request that passes it. `=step` restores the
earlier charge per step, which aged a waiting long prompt after eight slices: three
512-row prompts in 128-row slices then left the third one behind a 32K-row prefill. The
choice changes the order of prompt work only, not any lane's token IDs
(`tests/step_planner_tests.cpp`, `tests/cohort_decode_tests.cpp` `test_hetero_odd_cohorts`).

| Route | Default and runtime controls | Integration status |
| --- | --- | --- |
| MiniMax M3.1 Flash HIP pair | Shared cohort when the server has two or more slots and both ranks admit it; a one-slot server keeps the lead route, whose lone lane runs the DSpark block and prompt lookup under the shared arm selector. `STRIX_MM_SERVE_COHORT=1` / `=0` on both ranks forces either route. | READY adds grouped prompt prefill (default on, `STRIX_SERVE_PREFILL_GROUP=0` off), named turns and the shared session disk format. The latest save/load and named-turn receipts match cold token IDs and restore zero rows. The recorded lead route remains available for session reuse. |
| GLM-5.3 Flash HIP pair | Shared text cohort when G2 MTP admits lane speculation. `STRIX_GLM_SERVE_LANE_SPEC=0` selects the legacy policy, and `--cohort` or `STRIX_GLM_SERVE_COHORT=1` explicitly requests the text cohort. | Greedy verification and drafting use the shared pair contract. The recorded paired 1/2/4/8-client run matches lead token IDs at every width. |
| DeepSeek V4.1 Flash HIP pair | Native route by default. Use `--serve-route cohort` on both ranks for the shared route. | READY adds shared burst-prefix checkpoints to the cohort binding (`STRIX_SERVE_BURST_PREFIX=1` auto-enabled on lane-state-capable backends; set `STRIX_SERVE_BURST_PREFIX=0` or `STRIX_SERVE_BURST_PREFIX_ROWS=0` to disable; `STRIX_SERVE_DISK_ROOT_CACHE=1` opts into disk persistence for `stable_prefix` root checkpoints, default `0`). A host fixture verifies token IDs and block-aligned reuse. End-to-end two-rank checks are pending. |
| Qwen3.8-27B HIP | Packed slots with paged KV. Use `--linear-kv` to select linear slots, `--separate-prefill` to schedule prompt forwards separately or `--no-draft` to disable context proposals. `STRIX_QWEN_PACKED_GDN_GROUPED` and `STRIX_QWEN_PACKED_ATTN_ONE_LAUNCH` default on (`=0` restores per-slot GDN / attention launches). | READY adds per-lane MTP when the pack carries the layer and a lone wide prompt pass: the session prefill window with linear KV, the grouped prompt pass of one member with paged KV (64 rows where the engine admits EXACT wide windows; `STRIX_QWEN35_PAGED_PREFILL_WIDE=0` or `--prefill-rows 16` in the cohort CLI keeps the packed width). Multi-slot packed batches group GDN slot updates (`hip_gdn_decode_step_slots`, `STRIX_QWEN_PACKED_GDN_GROUPED=1`) and walk slot attention / MTP K/V caches in one launch (`attn_core::dense_decode::launch_slots`, `STRIX_QWEN_PACKED_ATTN_ONE_LAUNCH=1`): qualified on `gfx1151` (ROCm 10.2) with 0 B scratch, 0 VGPR/SGPR spills across all slot kernels, 100% bitwise token parity against solo and `=0` baselines across linear and paged KV (`C=2,4,8`, `draft=off,on`), and quiet ABBA speedups on Qwen3.8-27B IU4 + BF16 MTP (`STRIX_QWEN_PACKED_GDN_GROUPED`: +2.0% / +4.6% / +6.9% `draft=off` and +0.1% / +4.1% / +4.3% `draft=on` at `C=2/4/8`; `STRIX_QWEN_PACKED_ATTN_ONE_LAUNCH` on top: +0.1% / +0.2% / +0.7% `draft=off` and +0.0% / +0.1% / +0.7% `draft=on`; combined `(1,1)` vs `(0,0)`: +1.9% / +5.3% / +8.3% `draft=off` and +0.2% / +4.3% / +6.0% `draft=on`, reaching 47.4 tok/s at `C=8` `draft=off` and 43.8 tok/s at `C=8` `draft=on`). The paged wide window is covered by a host schedule test; its device identity and timing receipt against the 16-row window is pending. `--no-mtp` disables MTP on this binding. The same-build capacity and throughput checks for linear slots are pending. |
| Qwen3.8-27B CUDA | Packed cohort with per-lane MTP when the assets and policy admit it. | READY moves slot bookkeeping and batched MTP proposals into the shared implementation. |
| Qwen3.8-Flash-Next HIP | The existing batch runner remains the default. | READY exposes greedy HTTP cohort serving with `--serve-route cohort`. Use `--serve-route private` to select the default explicitly. The latest 1/2/4/8-client trial matched the incumbent and solo token IDs. At 2–8 clients the default had higher aggregate throughput. |
| ERNIE 5.5 Flash Preview HIP pair | One resident lane. | Multi-lane serving is pending. |

The MiniMax pair uses the same service queue and loaded weights for HTTP and
offline greedy generation. Pass `--token-prompt INPUT.u32` to
`strix-minimax-serve` on the lead, repeating the option for a cohort. Files
contain little-endian token IDs. `--max-tokens` limits each request and the
CLI writes a JSON array of ID receipts in input order. The follower keeps
its usual service command.

The shared pair price comparison is the MiniMax serving default when the drafter
and cohort are admitted (`STRIX_SERVE_MIXED_ROUNDS=0`, `STRIX_MM_SERVE_LANE_SPEC=0` or
`STRIX_MM_BASELINE=1` keep the legacy schedule; pair timing of the default is pending). It compares the predicted
tokens per millisecond of plain anchors and packed windows, charging each
physical verify pass, including the tail. The exact schedule uses frozen
inputs. After measuring the admitted pack, attach `--pair-round-costs FILE.json`
on the lead to bind `verify_ms` (indexed by physical rows minus one, zero for
unmeasured rows), `draft_block_ms` per packed projection, and
`draft_depth_ms` per proposal/reply depth. `STRIX_MM_SERVE_LANE_SPEC=0`, `plain`, or `1` explicitly requests
the legacy, wide plain, or packed schedule. `STRIX_MM_SERVE_DSPARK_GROUPED` defaults
on outside baseline mode (`=0` opts out), grouping the draft head's output and vocabulary
shard replies. Its matched-pair native qualification remains pending. The off arm
keeps per-block head scratch copies and per-lane candidate readback, so `=0` / `=1`
is an A/B on the same packed schedule. Use the
same settings on both ranks. Startup prints the admitted verify width and
draft caps. The packed draft receipt counts candidate readback fences and
pair exchanges.

READY entries describe integration candidates. Inspect effective configuration and
`GET /v1/capabilities` where exposed before relying on a route.
[Session KV and precision](../../architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).

### One decode loop for a lone request

When exactly one greedy text request is live and no prompt rides the step, the shared decoder asks the backend for
its own single-request cycle (`CohortBackend::native_cycle`) instead of a cohort pass of one lane. The Qwen HIP
backend runs `mtp_native_cycle` on the lane's greedy runtime: the same function the single-request command runs, on a
runtime that slot start configures as that command does (window verifier and its controller, wide copy, context
draft, history copy). A lever bound to that cycle therefore reaches the command and the served lone lane together.
Sampled, selected, image and packed lanes, and every step with two or more live lanes, keep the cohort pass.
Tokens are those of the single-request command. `STRIX_SERVE_NATIVE_CYCLE=0` (and the baseline mode) keeps the cohort
pass for the lone lane; startup prints `qwen serve native cycle on|off`.

### Selecting speculation by live concurrency

Cohort scheduling can keep independent arm costs for each number of decoding lanes.
The round selector uses verified output per unit of time to choose among the proposal
arms bound by the backend and target-only decode. Qwen dense CUDA can batch MTP
catch-up and each draft depth across lanes with the shared round proposal hook.
Bindings without the batched hook can still propose per lane.

With automatic cohort scheduling, the shared HIP MTP binding verifies an eligible greedy
round of two to eight lanes in one pass when their budgets leave unequal window widths
or only pending rows. A pending-only lane uses the first row of a two-row prefix owner.
Each lane supplies its own real prefix, and only its accepted rows are committed. The
shared planner requires serial-equivalent prefix owners for the whole round within its
physical row budget. The route applies to HTTP and the tiled CLI's shared cohort scheduler.
`STRIX_COHORT_AUTO=0` disables this automatic tail plan. Device parity and timing checks
are pending. With `STRIX_COHORT_AB=1`, `STRIX_COHORT_AB_OFF=budget_tail` restores the
incumbent tail plan on odd cohort rounds for attribution.

### Pricing the draft depth before drafting

A greedy decode round whose verify rows are bought after drafting (no batch-verify pricer owns its depth: the shared
HIP MTP binding's served cohort) prices its depth class before the drafter runs
([round_class_price.hpp](../../../include/strix/serve/round_class_price.hpp)). The classes are the depths whose
window fills a power-of-two prefix owner (1, 3, 7) and the lane room. Each class gets the lanes' expected committed
ids from their own accepted prefixes (an unobserved deeper row uses the lane's own first-draft rate) and the measured
wall of whole rounds of that class at this live width and context band. The round drafts `min(room, class)` per lane
and verifies every drafted row. The shallowest class measures itself. A deeper class is measured once per width and
band, only when the lanes' estimate still wins at 1.75 times the quoted class's wall and every lane has two
first-draft samples; another band's quote transfers by the ratio of a class quoted in both bands. There are no
periodic re-probes, so prose-like lanes keep one draft per lane and code-like lanes take the deeper class.
With this pricing the HIP MTP binding's FAST and TURBO draft budget is the joint 32 rows (three drafts per lane up to
eight lanes, one at 16); EXACT keeps the 16-row step budget. Greedy verify keeps the target's ids at every depth.
`STRIX_SERVE_ROUND_CLASS_PRICE=0` restores structural-room drafting with post-draft row buying and the step budget;
`STRIX_COHORT_ROWS=16|32` still fixes the budget.

GLM G2 uses its packed catch-up to seed the first draft of each continuing lane.
The pair planner compares anchors alone with deeper windows, prices each physical
verify pass and charges proposal work for depth beyond the seed. The target still
uses the admitted pair graph for each pass geometry, with eager fallback when
capture or replay is unavailable. The startup receipt lists the draft cap by live
lane count. `STRIX_GLM_SERVE_G2_PRICE_SEED=1` opts into the seeded pricing for packed G2
with immediate catch-up and uses the existing lane-speculation admission; the default
keeps the previous pricing until a matched pair receipt qualifies the change. Rejection sampling keeps the
previous pricing because changing the window can change the random draws.

`STRIX_GLM_MTP_PINNED_REPLY=1` opts MTP in `strix-glm5-rank` and `strix-glm5-serve`
into the pinned reply (default off until a matched pair receipt qualifies it). A joint catch-up or proposal writes its
confidence pairs into separate entries and copies the entries after the pass.
The shared readback waits for the pinned reply before the same rank-ordered
merge. A single MTP call uses the same reply mechanism. Unset or `0` keeps the
previous readback. A failed pinned allocation selects that path at load.

On the HIP MTP cohort route (Qwen Flash-family targets), a draft round of two or more lanes
runs draft step k of every open lane as one multi-row launch by default. This uses the
multi-session draft batch, whose rows are bitwise equal to each lane's own chain. Before this,
each lane drafted alone on its own stream and every lane read the draft layer and head again.
A lane the batch cannot run (sampled drafts, another kernel branch) drafts alone, and the
shared-execution witness records why (`draft_declines`). The batch admits compact draft heads
of one form: Q4_0 copies, or Q8_0 rows gathered from a Q8_0 head (Qwen4's static prefix
vocabulary). It needs the persistent draft attention branch (`STRIX_QPERSIST_*`, on by default).
The private batch route uses the same rule: the CLI lockstep cohort, `--serve-route private`,
and the lockstep and joint cycles of `hip_mtp_greedy_cohort_cycle`.
`STRIX_COHORT_DRAFT_BATCH=0` keeps one chain per lane on both routes. `STRIX_MTP_DRAFT_BATCH=0|1`
still decides every route.

Qwen4-35B-A3B HIP's tiled CLI and shared HTTP scheduler resolve speculation at
the live greedy cohort width. With the synthesized bundle, `--http-serve` loads the
2/4/8 verify owners by default (the single-request CLI keeps the target's depth-1
default); the tiled CLI cohort still needs `STRIX_MTP_PROFILE_DRAFT_DEPTH=adaptive`.
An explicit `STRIX_MTP_PROFILE_DRAFT_DEPTH=N` or `STRIX_MTP_DEPTH_POLICY=fixed:N`
selects one owner and the server then runs one request at a time.

| Live lanes | Target work |
| --- | --- |
| 1–4 | The batched drafter offers 3–7 proposals where the owners and request budget fit. |
| 5–8 | Compare proposal depths starting at one, within the admitted owner and request budget. A C8 round uses 16 physical rows with one proposal per lane and 32 with two or three. |
| 9–24 | Compare zero, one and two proposals by observed cost per committed token. The physical owner budget is 48 rows. |
| 25–64 | Auto offers one proposal per lane at first-proposal acceptance of 0.45 or higher. Forced FAST or TURBO qualification (`STRIX_SERVE_COHORT_REGIMES=on`) also prices depths two and three by time per committed token at widths 25–32 when the lane windows and spare rows admit them. Four physical rows per lane exhaust the 128-row budget at width 32. Below that, run one target row per lane and periodically probe to detect recovery. At C64 a complete speculative round submits 128 physical rows. The target-only fallback runs 64 physical rows through the native one-row steps. |

The HIP MTP cohort reports admission on startup when `STRIX_SPEC_LAGGED_COMMIT=1`.
FAST and TURBO require the same device-resident continuation as EXACT. The current
HIP MTP backend reports `resident-continuation-unavailable` for ordinary speculative
rounds and reads replies synchronously. Packed slot rollback alone cannot supply
the next round's device inputs. The switch defaults to off.

One wide verifier pass is not one weight sweep: each family streams its weights once per
launch of its own tile. At 128 physical rows:

| Family | Rows per launch | Weight sweeps at R128 |
|---|---|---|
| GDN dense A8 projections (parts 1 and 4) | 64 (`STRIX_COHORT_AB_OFF=gdn64` restores 32) | 2 |
| GDN F32 / BF16 beta-alpha gates | 32 | 4 |
| QSA attention, HC mix, shared expert | at most 32 | 4 or more |
| LM head (common route) | at most 16 | 8 or more |
| Routed experts (exact grouped union) | the touched experts' union, once per window | 1 per touched expert |

A tiled pass also falls back per chunk or lane when an operator declines the shape. Receipts
count verifier passes and physical rows; they do not establish a single weight sweep. The
padding rows of a padded GDN launch own private workspace and output slices
(`cohort_pad_layout`), so no two CTAs share a padding address.

The default selects a regime after a tier and width have passed their identity
or quality gate and the paired candidate cost is strictly lower. Populate
`STRIX_SERVE_COHORT_REGIME_COSTS` with comma-separated
`tier/width:incumbent_ns:candidate_ns` entries using `exact`, `fast` or `turbo`.
Measure cost per committed token on the same model, device, route, workload,
context, and configuration. Use the incumbent for unlisted widths and ties.
The checkout ships without such qualification entries.

Set `STRIX_SERVE_COHORT_REGIMES=on` for the measurement arm and `off` for the
incumbent. Explicit `auto` also accepts legacy width-only costs for a trial.
Baseline, sampled or constrained cohorts, and the explicit HIP packed-slot
path use the incumbent route. The separate `STRIX_SERVE_WIDE_VERIFY` control
selects the incumbent's wide verifier. Slot and context limits come from
memory admission. Tiled CLI lockstep and HTTP read these controls through the same
binding. For a CLI arm that uses the shared decoder with incumbent pricing,
set `STRIX_SERVE_COHORT_REGIMES=off`.

The following explicit schedules require production identity and timing checks
before promotion.

- `STRIX_SERVE_COHORT_PLAIN_SHARED=1` lets an eligible greedy lane with one
  pending token join a multi-lane pass using an existing R2 prefix owner.
  The verifier commits only the pending row for that lane.
- `STRIX_COHORT_QSA_IRREGULAR=1` lets the planner use the configured step
  width when the other row families also admit it. A promoted MoE combine can
  share the pass with a lone tail. The irregular 9–32-row exact Q8 QSA tile
  itself is on by default (`STRIX_COHORT_QSA_IRREGULAR_TILE`, see
  [joint serving windows](joint-serving-windows.md)).
- `STRIX_MOE_WINDOW_WMMA=1` uses integer WMMA on admitted A8 gate/up
  windows with at least 16 active rows, whole tiles and Q4_K or Q5_K weights.
  The Qwen4 Q4_K FAST capability route can use this form with its ordered
  Q5_1 down. The separately admitted A8 down uses the integer WMMA down
  body for Q5_1 or Q8_0. The switch leaves the weight and activation policy
  selection to the existing loader and profile resolver.
- `STRIX_MOE_COHORT_UNION_CSR=1` (default off) joins the routed experts of a
  4–32-row decode cohort round on the A8 gate/up, ordered Q5_1 down profile
  into one round union when the WMMA form above is off. The union runs the
  expert-grouped CSR body each chunk owner already runs, so every touched
  expert is read once per round instead of once per chunk, with the same
  per-row arithmetic and the same token IDs. Blocks of the routed window
  without work (a batch past the live count or a row group past its batch)
  return before the row status scan on every route, switch on or off. The
  union stays opt-in until its device identity and the served C8 timing are
  recorded on the tree that serves; off runs per-chunk routed experts.
- `STRIX_MOE_WINDOW_SINGLE_READ=1` (default off) runs admitted 16- and 32-row
  float routed windows with one block per CSR batch that reads its Q5_1 down
  slice once for every row group of the batch, and the matching gate/up
  schedule. Per-row arithmetic and slot order are unchanged. It stays opt-in
  under the same two receipts; off runs the grid with one block per possible
  row group.
- `STRIX_MOE_WINDOW_SINGLETON` (default off; it acts only on single-read
  windows, so it also needs `STRIX_MOE_WINDOW_SINGLE_READ=1`) lets a
  single-read batch of one assignment, an expert routed by one row of the
  round, skip the staged copy:
  each lane reads its operands from the row and the gate/up results stay in
  registers until the SiLU store, so the block has no shared-memory copy and
  no barrier. Operands, expressions and their order are the staged form's;
  the down form runs the staged body itself (one shared macro body, one row).
  Each form branches before its weight loads, so nothing of the singleton path
  stays live in the staged loop: down 199 VGPR, no scratch, occupancy 7 (the
  incumbent's occupancy); gate/up keeps the incumbent's 256 VGPR, occupancy 5.
  With `STRIX_MOE_R16_PROJECT_G=8|16` a 16-row step keeps that gate/up form and
  says so once (strix-decline/v1); otherwise stderr prints
  `moe-window-singleton active` once. Classified exact pending its device
  identity receipt. It stays opt-in until that receipt and its timing receipt.
- `STRIX_LM_HEAD_COHORT_ONE_PASS` (default off) runs a cohort head piece of
  17 to 32 rows as one launch that reads each vocabulary row from memory once.
  One launch covers at most 32 rows (four 8-row windows): a 64-row cohort head
  is two launches and reads the head twice.
  Four windows of BF16 rows do not fit a block's shared memory, so the block
  restages one pair of windows per vocabulary group and runs the window
  piece's body on each window. Every logit keeps the window piece's
  expression order. Classified exact pending its device identity receipt; it
  stays opt-in until that receipt and its timing receipt. The fused greedy
  launch declines such a piece and the separate greedy launch reads the logits.
- `STRIX_LM_HEAD_COHORT_A8_WMMA` (default off, FAST and TURBO runs only: the
  resolved product tier, never inferred from other components) runs a cohort
  head of 17 to 128 rows on the shared dense Q8_0 by A8 integer tile family in
  launches of up to 64 rows, one read of the head per launch. A cohort takes it
  only when every member admits it. It changes bits and has no quality gate
  yet, so it stays opt-in. A row's logits then depend on the cohort size
  (16 rows or fewer stay float), so its regime is "cohort head rows >= 17" and
  its gate must run there. A registered low-bit head copy keeps its own route.
- `STRIX_HC_COHORT_WMMA` (default off, FAST and TURBO runs only, every member
  of the cohort agreeing) runs the hyper-connection step of a decode cohort
  round of 12 or more rows on the prompt WMMA projection and output forms. The
  rows of several sessions are normalized into one uniform-pitch staging
  image, the WMMA forms run on that image, and one copy launch per 32 rows
  stores each row's output and injection values. The staging image, weight
  packs, low image, injection expansion and low-producer receipt belong to the
  cohort: the cohort owner (the stream its windows share) reserves them once at
  setup and releases them with itself, so a prompt prefilled on another stream
  never shares them and the decode path never allocates. Normalized values keep their bits; low, injection and
  output values take the WMMA arithmetic. It changes bits and has no quality
  gate yet, so it stays opt-in; a round it does not admit runs the split-K
  and lane-chain forms.
- `STRIX_MTP_DRAFT_BATCH_SPLIT` (default on) partitions a served draft round
  above eight members into balanced physical batches when the shared draft
  batch is enabled. Every member keeps its own draft state and order, and
  every row equals its own chain bit for bit. `0` restores the earlier
  behavior: outside full rounds, a round above eight members drafts each
  lane alone.
- `STRIX_MTP_DRAFT_BATCH_WIDE=1` (default off) lets one draft batch hold up
  to the draft head's batch capacity (64 members) instead of eight. The draft
  body then runs each stage as consecutive eight-row launches on the batch
  stream, and `HipMtpDraftHead::launch_rows` takes all members in one call and
  runs them as eight-member strips. A batch of up to eight members is one
  strip: the same launches with the same arguments as without the switch.
  Rows never read another row's state, so each row keeps its own chain's
  arithmetic. The switch stays off until the device check of 9 to 64 members
  (the draft batch verify diagnostic and the wide cases of
  `strix-hip-mtp-draft-batch-tests`) is recorded; the split above remains the
  default schedule.
- `STRIX_SERVE_CYCLE_PACK=1` gathers completion records for target windows,
  predictor chains and reconciliations. A batched predictor transfers its
  stream dependency to each owner before the pack reads the status words.
  `STRIX_MTP_DEVICE_CUT=1` separately enables a device-side depth decision
  for admissible greedy chains, with no intermediate wait at default lookahead.
- `STRIX_MOE_SHARED_R2_ROUTER_GATE=1` lets R2 shared experts consume both
  router gate records if their input, step and stream match. The existing
  scalar gate supplies the result when either record is unavailable.

`STRIX_COHORT_TRACE_STEPS=1` reports the regime, offered depth, proposed and
accepted tokens, physical rows and pass count. `STRIX_COHORT_WIDE_LOG=2`
reports the operator tiles and fallbacks within those passes.

`STRIX_MTP_CONTINUATION=1` opts in to two alternating acceptance slots per session in
greedy known-prefix windows, including served cohorts. The next draft reads the
device packet after its producer event and after predictor reconciliation. The host
collects the earlier packet during the next cycle's commit. The cohort scheduler's
keep still controls which rows can commit and whether a packet can seed a later draft.
Qualify device identity and overlap before changing the default.

The lane selector handles bindings whose speculative windows run one lane per forward.
On bindings that expose the cap, set `STRIX_SERVE_LANE_SPEC_MAX_LIVE` at server start. Above the cap it runs a cohort
round. With `CohortConfig::LaneSpeculation::select_by_live`, it measures
ordinary cohort rounds and per-lane speculative steps separately for each live count
from two through the configured lane speculation cap. Rounds that include prompt
rows are excluded from the cost samples. Inkling opts in when its lane-window policy
admits multiple lanes. A cap of one uses single-lane speculation and cohort
rounds at higher concurrency. Host coverage checks solo token identity. Native throughput
for the new selector remains pending. The target still verifies and commits each
lane independently.

### Policy and sampled lanes in a shared round

A lane with a selection policy (a JSON constraint, a penalty, a logit bias, logprobs or a thinking
budget) decides every row on the host, so it takes no resident draft. In a wide round it holds one
row as an anchor, as a sampled lane does, and the other lanes keep their drafted wide target. A
policy that reads logits needs the wide score storage. A policy the backend runs inside its own
forwards, a shaped fixed round and a round made only of such lanes keep the narrow plan. This is a
schedule choice: the lane's rows are decided by the same policy on the same target rows.
`STRIX_SERVE_WIDE_SELECTION_ANCHOR=0` restores the round that any selection lane makes narrow.
EXACT builds no wide round, so the switch has no effect there.

Sampled speculative windows on the resident decoder are admitted by
`sampled_windows_admission` (`include/strix/serve/device_sampled_windows.hpp`). The startup line
`strix-sampled-windows/v1` prints the mode and its reason.

| Mode | When | Effect |
|---|---|---|
| `off` | EXACT; a backend whose one-row sampled turns use the host CDF (CUDA) with no switch set; `STRIX_SERVE_DEVICE_SAMPLED_WINDOWS=0`; `STRIX_SERVE_DEVICE_SAMPLING=0` | A sampled lane of a shared round holds one row and takes no draft. |
| `coupled` | FAST or TURBO, no switch set, on a backend whose one-row sampled turns already use the device CDF (HIP) | Lanes with coupled acceptance draft, in the resident round where the backend admits it. Each row is decided as without a draft by the row kernels of the one-row turn, with the same uniforms, so a request keeps its sampled tokens. Rejection lanes keep one row. |
| `all` | FAST or TURBO with `STRIX_SERVE_DEVICE_SAMPLED_WINDOWS=1` or `STRIX_SERVE_DEVICE_SAMPLING=1` | Rejection windows too. The realised stream of a seed differs from the one-row stream. On a host-CDF backend this also moves the CDF to the device ([boundaries](../../optimizations.md#device-sampling-boundaries)) and needs the FAST gate before it can be a default. |

The `coupled` default is admitted from the shared arithmetic and host tests of the scheduler. Its
device identity run (sampled ids with the window on and off) and its timing are still to be recorded.

## Qwen CLI cohort benchmark

This opt-in mode measures aggregate throughput with several independent requests.
Each request produces the same tokens as it does alone. The receipt reports aggregate
and per-request rates.

```
strix-hip-decode-token MODEL.gguf TOKEN_ID ... (request 0: positional prompt, --mtp-golden ...)
  --mtp-cohort-request TOKENS_FILE,GOLDEN_FILE,GOLDEN_SHA256   (requests 1..3, repeatable)
  [--mtp-cohort-mode lockstep|sequential]                      (default lockstep)
```

On the serial prompt route (the default) `TOKENS_FILE` holds decimal token IDs separated by commas or whitespace;
`GOLDEN_FILE` is that prompt's MTP
golden under the run's numerical profile (dumped with `--mtp-golden-dump` like any other golden). The rest of
the command line is the ordinary speculative configuration of the README; the cohort requires prefix windows
over the row set `2,4,8`, the draft chain and one numerical profile for prompt and decode (no
`--prefill-numerical-profile`). At most four requests in total on the serial prompt route (eight on the tiled
prompt, below); `--generate` applies to each request.

## Tiled prompt (batched route)

On the tiled MTP prompt (`--known-prefix-window --known-prefix-full-rows --known-prefix-prefill-rows T`, the serving
route) cohort requests take `--mtp-cohort-request TOKENS_FILE` without a golden: the predictor is qualified once by
the calibration replay of the positional prompt's first `--mtp-calibration-rows` pairs, exactly as for the server,
and every request then runs its whole prompt through the tiled prefill (T-row blocks, tail blocks, serial rows) like
a served request. Up to eight requests in total (seven besides the positional prompt); prompts are bounded by the
context only. `--mtp-sample-*` applies to every request (request i uses seed + i).

Each request has a slot (see [serving.md](../serving/serving.md#batched-decoding)): its own state, session, launch plan, PLE
backend, tiled prefill owners and backends (the prefill arenas are shared and used by one prompt at a time), prefix
cache view, predictor, target producer and window owners on one shared window stream. `lockstep` runs every
request's prompt (one after another) and then decodes them together; `sequential` admits each request after the
previous one ended, each exactly as alone. With more than four requests a cycle forms two or more cohort windows (two
rows per request, groups of four requests per 8-row window).

The receipt (`mode` `native-mtp-cohort-tiled-prompt-target-verified-greedy|sampled`) has the fields of the serial
cohort receipt plus each request's tiled prompt receipt, its prompt time and restored tokens; the replay errors are
those of the shared calibration replay. Lockstep runs interleave prompts with decode cycles by default outside baseline mode
(the cycle wall includes the prompts). Set `STRIX_BATCH_INTERLEAVE=0` to admit whole prompts.

## Per-request state

Each request has its own serial scratch and persistent state (KV cache, GDN recurrent and convolution
state, PLE history), PLE lookup backend and prefetch state, launch plan, session, MTP target capture,
D1 record, MTP runtime with its own draft state and draft vocabulary (`auto:DIR` picks the pack from that
request's prompt), and its own 2/4/8 window owners with their deferred GDN record, PLE snapshots and greedy
replies. Weights, the MTP sidecar assets, the manifest and the state layout are shared. Every request runs
its own prompt, independent replay against its own golden (the declared error policy, 0 by default),
qualification and activation before generation, exactly as the single-request route does. In cohort mode
the window owners of all requests use one stream.

## Cycle

`lockstep` runs one cycle of every active request at a time (`hip_mtp_greedy_cohort_cycle`):

1. Each request drafts its chain as in an ordinary cycle, up to the first draft below `--mtp-spec-min-p`
   (the cost-model early stop is not used in a cohort cycle), and at most to the per-request row cap
   minus one: the cap is 8 / requests in the cycle (4 rows with two requests, 2 with three or four), so
   that one cycle fills one 8-row window (`STRIX_COHORT_MAX_ROWS=2|4|8` overrides it).
2. Each request gets the prefix owner the verifier would size for its drafts: 1 + the leading drafts at or
   above the minimum probability, at least 2, rounded up to 2, 4 or 8 and limited to the cap, if that
   owner fits its budget, context room and lineage history. Requests are packed into cohorts of 4 or 8
   rows, larger windows first; a cohort that does not add up is rounded up with padding rows of a smaller
   window (padding rows repeat the last draft and are never accepted), else its last request leaves it. A
   request alone, one that needs eight rows, or one with no fitting owner verifies with its own verifier
   as usual.
3. A cohort runs as one window (`HipKnownPrefixWindow::execute_mtp_cohort`): every request's own window is
   admitted exactly as on its own, then the steps advance in lockstep on the shared stream. Steps that read
   only weights and per-row activations run once for the rows of all requests on a primary owner (an idle
   owner of the cohort's row count): routed expert union, HC mixers, router, LM head (each request's
   argmax rows into its own replies), the shared expert projections (on the primary's side stream, joined
   before the MoE combine, as in one window) and the input and output projections of GDN and QSA. Inside
   the GDN and QSA steps the recurrence and the KV append/selection/attention run per request from that
   request's state (`gdn_row_span_cohort_enqueue`, `indexed_attention_known_window_cohort_launch`), and the
   shared-expert activation runs per request. Every other step (embedding, PLE, MoE combine, injections,
   the observed last MLP injection) is each request's own launch.
4. Each request then accepts its longest prefix, commits its deferred GDN rows and PLE snapshot, rewinds
   its frontier and publishes its rows through its own target capture, as after its own window.

`STRIX_HIP_MOE_FUSED_NARROW=1` opts into an unqualified HIP BF16 wave-row prototype for
serial decode and direct known windows. One workgroup per active row computes gate, up,
activation and ordered down in one launch. Validation and output commit remain separate.
It accepts 1–5 rows for Q4_K or Q5_K gate/up with Q4_K, Q5_K, Q6_K or Q5_1 down,
and 1–8 rows for all-Q8_0. The activation tile holds up to 4096 floats.
A8, split execution and wider shapes keep their existing schedules. Restart with the
switch unset or `0` for the default. Device identity and interleaved timing are pending.

Exact MoE plan. The exact routed-rows union
plans in one 512-thread block (`exact_rows_plan_kernel`) instead of a clear and four dispatches (count,
scan, fill, single-thread summary). It writes the same plan words; the pair lists are in ascending
order, one order of the former atomic fill, and the pair order selects threads only. The block
admits up to 1280 pairs (128 rows x top-10) and narrow windows of at most 8 rows; prompt steps keep the
dispatch sequence. `STRIX_MOE_EXACT_PLAN_FUSED=0` restores it. This is an EXACT schedule change.
Wide cohort unions (the served cohort's verify windows) keep the dispatch sequence by default: with the fused
block the served EXACT C8 cohort accepted almost no drafts (same ids, more verify steps), and no receipt shows a
gain of the block on any route. `STRIX_MOE_EXACT_PLAN_FUSED_WIDE=1` admits it there for the device byte fixture
that must pass before it can return as a default.

`sequential` runs the requests one after another, each exactly as alone; it is the in-process reference
for the aggregate rate.

### Global row budget and wide steps

`STRIX_COHORT_ROWS=16|32` replaces the one 8-row cohort per cycle by a row budget. Each request keeps the
rows it has in an 8-row cohort (8 / requests, at least 2; `STRIX_COHORT_MAX_ROWS` overrides), so up to four
requests run as before, and five to eight requests (10 to 16 rows) fill one group instead of two cohorts.
More rows per request (4 rows each at four requests, 8 at two) were measured to cost more than the drafts
they accept. Requests fill groups of at most the budget; a group's requests fill chunks of at most 8 rows
(largest windows first). A chunk of two or more
requests whose rows add up to 4 or 8 runs on an idle owner of that row count that no request of the group
verifies with (its primary, as an ordinary cohort); any other request runs as a chunk of its own with its
own window. The chunks of a group advance step by step on the shared stream
(`HipKnownPrefixWindow::execute_mtp_cohort_chunks`): step i of every chunk before step i + 1 of any. No
padding rows are added. With chunks only, every chunk still reads the weights of its shared steps.

`STRIX_COHORT_WIDE=gdn,qsa,head,moe` (or `all`) additionally runs the listed steps once for the rows of all
chunks when they add up to 9..32 rows (the dense projections pad to 16 or 32 rows with rows that read the
first row's input and write only a sink buffer no row reads):

| Step | Wide form | Per-row arithmetic |
| --- | --- | --- |
| GDN layer (`gdn`) | Input and output projections as one 16- or 32-row dense A8 launch (16-row WMMA tiles from the same pitch-64 activation slot); prepare and recurrence per session | Dense A8 only (the FP32 Q8 wide forms do not keep the 1..8-row bits): the chain per (row, output) of the 1..8-row form |
| QSA layer (`qsa`) | Input and output projections as one launch; norm, KV append, selection and attention per session | Dense A8 with a Q8_0 output projection only |
| LM head (`head`) | Unstaged launches of at most 16 rows; each request's greedy rows into its own replies | The R1 leaf, lane-tree and local-tree DAG per row |
| Routed experts (`moe`) | One expert union over all rows on the lead request's stream, with a CSR workspace per row count; down in batches of at most 8 assignments | Per (row, slot) accumulators, merge in slot order (A8 profile only) |
| MoE combine (`combine`) | One launch over all rows, after every chunk joins its shared expert (every chunk has a primary) | Elementwise per row |
| Injections (`inject`) | One launch over all rows | Elementwise per row |

HC mixers, router and shared expert stay per chunk: their weights per layer (about 5-7 MB) are re-read
from the MALL by the second chunk.

Inside the cohort GDN and QSA launches the per-session parts are fused across sessions too: the GDN
prepare and recurrence of every session run as one launch each (`blockIdx.y` = session, each running the
per-session body for its 2, 4 or 8 rows; `STRIX_COHORT_GDN_SEGMENTS=0` keeps one pair per session). When every session has the
same size and the single-window GDN tail admits it (`STRIX_QPERSIST_GDN_TAIL`, 2 rows by default), the recurrence
launch is that tail: one 512-lane block per value head and session runs the recurrence and then the gated RMS norm of
the session's rows, so the norm launch over the cohort rows is skipped (same body, same bits; 8-column recurrence,
not under dense A8). `STRIX_GDN_COHORT_TAIL=0` or the A/B name `gdntail` keeps the separate launches. With
`STRIX_COHORT_QSA_SEGMENTS=1` the state-free QSA sub-parts (norms and rope, block selection, softmax) also run
once for every row while the KV append, block scores, attention scores and value/gate output stay per session
(measured neutral, so off by default). The shared expert activation and scalar gate, formerly one launch
per session and layer, run as one launch over per-row addresses. The draft chains of a cohort cycle advance
depth by depth: step k of every session (each on its own stream) is enqueued before any session waits for
its step (`STRIX_COHORT_DRAFT_INTERLEAVE=0`: one chain after another). A wide union's status covers all its rows: a failing row fails the
whole cohort window, as in an 8-row cohort.

### Automatic per-cycle policy (default)

With `--mtp-cohort-request` each cohort cycle picks its form from the total rows its requests verify:

| Rows in the cycle | Form |
| --- | --- |
| up to 8 | One 8-row cohort, as before |
| 9 to 15 | Wide steps; the routed experts run as one 16-row union |
| exactly 16 | Wide steps; the 16-row expert projection stages its activations 4 rows at a time |

Chunks hold up to 16 rows and a request is never split across chunks. A 16-row chunk is planned only when the
model's windows run every family a chunk shares (GDN, QSA, shared expert, hyper mixing) wide, that is with the
dense A8 projections: no prefix owner holds 16 rows, so on other windows (for example a Q4_K pack without A8) a
16-row chunk would run those families once per request. There the chunks stay at 8 rows, those families run once
per chunk, and the routed experts, router, head, combine and inject still run wide over all chunks
(`HipKnownPrefixWindow::cohort_wide_rows_complete`, `strix::cohort_plan_step_rows`). Every form keeps each row's
arithmetic (see Exactness), so each request's token ids are identical to its single-request run. Measured on
Qwen with the MTP drafter, aggregate decode: 8 requests 69.3 tok/s (62.9 tok/s with the previous defaults,
+10 %); 1, 2 and 4 requests unchanged. `STRIX_COHORT_AUTO=0` restores the previous defaults; a switch that is
set explicitly (`STRIX_COHORT_ROWS`, `STRIX_COHORT_WIDE`, `STRIX_COHORT_STEP_ROWS`, `STRIX_MOE_R16_PROJECT_G`)
takes precedence over the policy.

## Exactness

The shared steps perform each row's arithmetic exactly as that row's own window does (per-row pointers,
the same kernels and reduction trees; the multi-row kernels are row-count independent per row). The dense
A8 output codes of QSA are written per request at the request's rows of one slot whose layout does not
depend on the row count. Fixtures compare cohorts byte for byte against each session's own window:
`strix-hip-gdn-deferred-window-tests` (sessions with their own state, pending rows and commits; cohorts of
2 to 4 sessions, 2 to 8 rows; dense A8 cohorts of up to 8 sessions and 16 or 32 rows),
`strix-hip-known-window-tests` (QSA cohorts of two to eight sessions at mixed positions, FP32 and dense A8,
16 and 32 rows with dense A8; LM head rows of 16 and 32 from several arenas against R1 heads) and
`strix-hip-moe-known-rows-tests 16|32 1 a8q51|a8q80|a8q5k` (routed unions over several 8-row arenas against
the serial A8 rows, including experts shared by every row). On the full model each request's generated
tokens are compared with its own single-request run.

## Switches

| Switch | Effect |
| --- | --- |
| `--mtp-cohort-request` | Enables the mode; absent, every route is unchanged. |
| `--mtp-cohort-mode sequential` | Requests one after another (reference). |
| `STRIX_COHORT_SHARED=0` | Lockstep cohorts with every step launched per request (no shared steps). |
| `STRIX_COHORT_SHARED_EXPERT=0` | Shared steps as above except the shared expert, which runs per request. |
| `STRIX_COHORT_MAX_ROWS=2\|4\|8` | Per-request row cap in a cohort cycle (default 8 / requests; with a budget, budget / requests). |
| `STRIX_COHORT_ROWS=16\|32` | Global row budget per cycle: chunks of up to 8 rows in one stream of steps. |
| `STRIX_COHORT_WIDE=gdn,qsa,head,moe,combine,inject\|all` | With a budget: the listed steps once for all chunks' rows (9..32). |
| `STRIX_COHORT_GDN_SEGMENTS=0`, `STRIX_COHORT_DRAFT_INTERLEAVE=0` | Per-session GDN prepare/recurrence; one draft chain after another. |
| `STRIX_COHORT_DRAFT_BATCH=0` | Served cohort route and private batch route: draft each lane alone instead of one multi-row MTP draft launch per draft step (default on for two or more lanes). |
| `STRIX_COHORT_SHARED_ACT_MERGED=0` | Shared-expert activation and scalar gate as one launch per session instead of one launch for the rows of every session (default; bitwise equal per row, measured 5.4 ms per cycle at 8 sessions, 1 ms at 2). A/B name `sharedact`. |
| `STRIX_COHORT_QSA_SEGMENTS=1` | State-free QSA sub-parts once for all rows (neutral). |
| `STRIX_COHORT_AB=1`, `STRIX_COHORT_AB_OFF=gdnseg,qsaseg,combine,draft,gdn,...` | Measurement: odd cohort cycles run without the listed features (wide families by name, e.g. `gdn64` for the 64-row GDN tile); mean cycle ms, tokens and tok/s per parity at exit. |
| `STRIX_COHORT_EXACT_WEIGHT_REUSE=0` | Restore per-tile HC and per-pair expert weight loads in shared HIP verification. By default an eligible R16 exact HC step joins two full R8 tiles, and R16–R32 exact MoE unions stage packed Q4_K gate/up and Q5_1 or Q4_K down tiles for experts with multiple pairs. Both schedules use the original per-row sums. Measurement names `hyperweights` and `moeweights` allow separate in-process A/B. |
| `STRIX_DENSE_A8_WMMA_SMALL=1` | Opt-in: dense A8 Q8_0 projections of 2..8 rows (shared expert, GDN, QSA and PLE producers) run a WMMA tile sized for the real rows instead of the dot4 form; bitwise equal per row. A/B name `densesmall`. |
| `STRIX_DENSE_A8_ROW_TILE=0\|N` | Dense A8 Q8_0 projections of 2..8 rows run the 16-row tile kernel with a partial tile (unused tile rows repeat the last real row and are never stored): one quantizer launch plus one pass over the weights; bitwise equal per row to the dot4 form. Default: on per site and row count where the tile won the warm fixture (gfx1151, us per call, dot4 vs tile): GDN and QSA output projection at 4, 5 and 8 rows (43, 46, 37 vs 36-37), QSA input at 7 and 8 (121, 128 vs 108-111), shared-expert gate+up at 5..8 (17-22 vs 18-19), shared-expert down at 6..8 (13-14 vs 12); never on the GDN input projection (231-245 vs 259-262). The table is the `a8_row_tile_rows` mask of each site type. `0` turns it off, `N` (>= 2) forces the tile for windows of N..8 rows on every site. A/B name `densetile`. |
| `STRIX_COHORT_QSA2_MERGED=0\|1` | QSA part 2 of every cohort segment in merged launches (any segment sizes; bitwise equal). Default: automatic, merged with three or more sessions (paired, per cycle: -0.7 ms at three, -2.2 at four, -4.0 at six, -8.0 at eight) and per session with two (merged costs 1.6 ms more there). `1` forces it, `0` turns it off. Off while a QSA pool check switch is set. A/B name `qsa2`. |
| `STRIX_COHORT_QSA2_VERIFY=0` | Exact QSA cohort tiles (more than 8 rows, no dense A8) run block scores, selection, scores, softmax and value/gate once per stage for every session (merged verify form; each session keeps its own verify window's kernels and bytes) instead of once per session after the merged prelude. Default on; `0` restores the per-session stages. A/B name `qsa2v`. See [joint serving windows](joint-serving-windows.md). |
| `STRIX_COHORT_GDN_REPLAY_PLAN=1` | Opt-in (EXACT schedule change, off until the same-build cohort ids check passes): the round snapshots each lane's accepted-prefix control on the host once, before the first layer; the fused GDN prepare and recurrence take it by value instead of reading the mapped word per layer. Same values, same launch spans. A/B name `gdnreplay`. |
| `STRIX_COHORT_SMALL_UNION_TRIM=0` | Default on (EXACT schedule change; the same-build served ids check against the one-request run passed on the device), `0` restores the chunk primary's full-width expert launch: a verify pass of one chunk of at most 8 rows that holds padding rows (plain lanes on padded R2 owners, windows shorter than their owner) runs its routed experts through the round union over the active rows only, as a pass of two or more chunks already does; the chunk primary otherwise reads experts for every physical row (a target-only round of 2 / 4 lanes: 4 / 8 expert rows for 2 / 4 tokens). A chunk without padding keeps its primary. A/B name `smalltrim`. |
| `STRIX_COHORT_TAIL_REPAIR=1` | Opt-in (EXACT schedule change, off until its own same-build served ids check passes): a budget-tail group whose prefix owners sum to 6 rows (a 3 or 4-row window beside a plain lane, or three plain lanes) grows one greedy lane's owner to the next size that fits so the group shares one 8-row primary; the planner otherwise bins it into lone chunks and every dense family launches once per lane. The added rows are padding outside the lane's active prefix. A/B name `tailrepair`. |
| `STRIX_COHORT_GDN_ANYSEG=1` | Opt-in: GDN part 2 (prepare and recurrence) fused for segments of 1..8 rows, not only 2, 4 or 8; bitwise equal. A/B name `anyseg`. |
| `STRIX_COHORT_AUTO=0` | Turns the automatic per-cycle policy off: one 8-row cohort per cycle unless the switches above are set. |
| `STRIX_COHORT_WIDE_LOG=1` | Per cohort call (first 4, then every 256th): chunks, rows and steps run wide, per chunk and per request; at exit, calls and mean wall ms per row total, chunk count and wide or not. |

Each of the three opt-in small-row switches prints one `lever active: <SWITCH> (first launch: ...)` line on stderr
the first time its path launches, so a serve log shows which of them are engaged.

The receipt (`mode` `native-mtp-cohort-...`) reports `mtp_cohort_wall_ms`, `mtp_cohort_generated_tokens`,
`mtp_cohort_aggregate_tokens_per_second`, cohort window counts and, per request, its replay errors, cycles,
acceptance, window histogram, finish time, rate and generated tokens.

## Shared round scratch arena

`strix::session::CohortExecutionArena` (`include/strix/session/cohort_arena.hpp`)
lays out the transient scratch of one verify round as fixed, aligned regions
of one byte range. Its size follows the widest round (`max_verify_rows`), not
the number of slots; per-slot memory keeps only persistent state. It is a
shared library piece: no route binds it yet.

- The engine supplies the geometry (`CohortModelArenaShape`, from the model
  specification) and the byte budget (`CohortArenaSpec::budget_bytes`, from
  the capacity planner). Neither has a compiled-in value. A specification
  without a budget is rejected; `kCohortBudgetUnbounded` is the explicit
  opt-out.
- The base address must be aligned to `layout.base_alignment()`: the
  strictest alignment of any present region, never below 128 bytes. The
  constructor rejects any other address.
- Lease and fence state is a `strix::session::PrefillArena`
  (capacity `max_verify_rows`, lanes `max_concurrency`). `try_acquire` takes
  the slots the round touches, and `can_retire(lane)` has the prefill arena's
  meaning.
- With an existing prefill arena: on disjoint storage each arena keeps its
  own fence and nothing else is needed. When one byte range backs both, pass
  the prefill arena's `available()` as the cohort arena's `co_owner_free`
  and check `CohortExecutionArena::available()` before a prefill borrows.
  Each fence must cover every access submitted to the shared range.
- Step buffers inside one region can still be placed by launch lifetime with
  `strix::exec::Arena`; the regions themselves are live for the whole round.

Host test: `strix-cohort-arena-tests`.

## Limits

- Serial prompt route: CLI benchmark mode, at most four requests of up to 4097 prompt tokens each. The tiled
  prompt route serves through the same slots (`--http-batch`, [serving.md](../serving/serving.md)).
- PLE and the elementwise steps run per request (PLE weights are small; elementwise steps read no weights).
- Drafting is sequential per request.

## Wide greedy output

The resident CUDA INT8 head can emit one greedy partial per 64 vocabulary
columns when all rows in a pass use greedy selection. The row-band projection
applies the same scale, softcap and BF16 rounding used by the scored path. The
final reducer uses the same lowest-index tie break and nonfinite check. Score
readers retain the scored route. Set `STRIX_RESIDENT_HEAD_BAND_PICK=0` to restore
the scored implementation for all passes.

`STRIX_RESIDENT_HEAD_RECEIPT=1` reports the launched head form and projection
batch count. With `STRIX_SERVE_STEP_TRACE=1`, the shared DFlash drafter reports
the successor's lane and block widths. The chained round receipt reports the
foreground and successor device times when `STRIX_SERVE_SPEC_ROUND_RECEIPT=1`.

The DeepSeek V4.1 pair's cohort route stages RoPE and input tokens together
for its rank-local DSpark lanes, then transfers their replies together.
Each lane keeps its own rings and vocabulary. The `/stats` response includes
`dspark.draft_calls`, `dspark.draft_batches` and `dspark.draft_seconds` for the
leader. Set `STRIX_DS41_DSPARK_BATCH_REPLY=0` on both ranks to restore
per-lane transfers.

Before a grouped draft each lane's kept target rows and new vocabulary ids
reach its drafter context. By default that waits on the host per lane: for the
target stream, for the RoPE rows of the append, for the append itself, and for
each vocabulary addition. `STRIX_DS41_DSPARK_GROUP_PREP=1` (rank-local, default
off) prepares the lanes of one batch as a group: the drafter's stream depends
on the target stream through one device event, the lanes' appends and id
uploads are enqueued back to back with their host buffers leased, and one host
wait settles the group before the draft. Each context receives the same rows
and the same ids in the same order. A staged row is not rewritten and a leased
buffer is not released while the group is open; a refused lane, a reset, the
next stage or the next draft settles it first. The Markov candidate count read
stays per lane, because it selects that lane's next kernels. The default stays
off until a same-build device check records identical drafts and the gain.

At wide cohorts (4–8 concurrent lanes), each extra verify row activates
additional MoE experts, so drafting only improves throughput on slots whose
acceptance exceeds the marginal verify and draft row cost. Setting
`STRIX_DS41_COHORT_DYNAMIC_DRAFT_GATE=1` (default off) enables the shared
per-slot dynamic draft gate (`include/strix/serve/slot_draft_gate.hpp`): each
lane tracks an EWMA of its first-draft acceptance and, before `propose_round`,
only the profitable subset of slots is admitted to draft (using live measured
round costs or, before convergence / under `exact_schedule`, the model's MoE
geometry prior), with bounded single-lane periodic re-probes to detect
prose-to-code transitions. Gated lanes decode their anchor row only, so emitted
token IDs remain bit-identical to plain decode (EXACT).

With this gate enabled and at least five live lanes, verification uses the
configured `row_limit` budget (`gate.busy_rows = c.row_limit`) including
anchors, even during warmup, trials and reprobes. A smaller backend limit wins.
If anchors alone exceed `row_limit`, all anchors progress without draft rows.

The same route decides a sampled row of a step with one logit gather, one
stream wait, one sampler call and one token publish per row. With
`STRIX_DS41_COHORT_SAMPLE_BATCH=1` on both ranks it uses the forward's batched
call instead: the one-row sampled lanes of a round share one gather, one
sampler call over request groups and one publish
(`CohortBackend::sample_round`), and so do the rows of one sampled verify
window (`CohortBackend::sample_window`). The ids, draws, positions and sampler
counts are those of the row-by-row calls; a window's rows are decided
uncounted and the decoder counts the coupled prefix it keeps. A replicated
backend offers the window call only when its binding sets
`ReplicaOptions::collective_window_samples`, so rank 1 makes the same call.
The default is off (one call per row) until a same-build device check records
identical tokens and the gain; the pair hello, the worker identity,
`cohort_sample_batch` in `/v1/capabilities` and `--print-effective-config`
carry the setting. The first token after a prompt keeps the one-row path.

### Whole-prompt replay

Set `STRIX_SERVE_PROMPT_LEAF=1` to opt in on a cohort backend that certifies
complete prompt snapshots and raw final logits. The default is off. The state
and immutable FP32 row share one retention lease. A full hit requires literal
prompt IDs, a matching conversation and rendering identity, producer route,
topology, vocabulary and generation, and successful state restore. Change the
generation or clear the cache before replacing a producer. The current request
selects its own first token. Prompt scoring, embeddings and private draft state
require the ordinary path. Device identity and latency qualification are pending.

### Retained graphs and visible-output deadlines

* `STRIX_SERVE_RETAIN_GRAPHS=1` preserves eligible scalar programs across
  plain prompts and resizes the HIP window cache at prewarm boundaries
  without flushing hot entries. Installed replay promotes a complete binding.
  Existing graph controls, physical slot invalidation and launch epochs apply.
* `STRIX_SERVE_VISIBLE_PREFILL=1` requires unified rolling prefill with a
  calibrated cost table. Streaming requests report the age of their last
  successful text or tool delta. Before the first delta the clock runs from
  the first generated ID. Other consumers use ID publication. The planner
  reserves the larger of measured and calibrated decode time and packs short
  prompts within one physical pass, the remaining token budget and deadline.
  Explicit group limits and aging still apply. An indivisible piece may miss
  the target after one deferral to ensure progress.

Both settings default off pending device qualification.
