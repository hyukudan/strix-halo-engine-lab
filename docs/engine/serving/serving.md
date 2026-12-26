# Serving over HTTP

`strix-hip-decode-token --http-serve` loads the model once, qualifies the MTP predictor once and
then serves OpenAI-compatible and Anthropic-compatible HTTP requests until it receives SIGINT or
SIGTERM. Every request runs the same native path as a command-line request: tiled prompt prefill,
MTP speculative decode with target verification, greedy selection. Output tokens are those of the
command-line route for the same prompt and flags, up to the first stop token (the command line stops
only at `--eos-token`, by default `<|endoftext|>`; the server also stops at `<|im_end|>`).

The HTTP front end (`strix_serve`: JSON, tokenizer, chat template, HTTP server, request queue and the
API routes) is host-only code with no GPU dependency; its contracts are tested without a GPU.

## Starting the server

Serving runs on the tiled MTP route, so it takes the flags of a tiled MTP request (see
[prefix-state-cache.md](prefix-state-cache.md#mtp) and [mtp-native-cli.md](../speculative/mtp-native-cli.md)) plus
the flags below. The serve options can also come from a TOML file (`--serve-config FILE`, the command line wins,
`--print-serve-config` shows the result): see [serve-config.md](serve-config.md).

| Flag | Default | Meaning |
|---|---|---|
| `--http-serve` | off | serve requests after the calibration replay instead of running the command-line request |
| `--http-bind ADDR` | `127.0.0.1` | listen address (numeric) |
| `--http-port N` | `8080` | listen port (`0`: any free port, printed on stderr) |
| `--http-model-id NAME` | `qwen3.8-flash-next` | model name reported by `/v1/models` and responses |
| `--http-api-key-file FILE` | none | require `Authorization: Bearer KEY` or `x-api-key: KEY` on the API routes |
| `--http-batch N` | AUTO | omitted: as many request slots as memory admits ([below](#batched-decoding)); `N`: at most N; `0`: one request at a time |
| `--http-slot-build on-demand\|admission` | `on-demand` | `admission` builds extra slots before admitting the next cohort, after live requests finish |
| `--http-sampling greedy\|reject\|sample` | omitted: resolved from the admitted route: `sample` on the cohort runner (automatic with two or more admitted slots, `--http-batch N` or `--deploy`) with MTP sampling speculation, `greedy` on the single runner, as before; an explicit `sample` is a startup requirement (refused when capacity selects the single runner) | requests with `temperature > 0`: run greedy and say so in the response, answer 400, or sample (sampling-v1, cohort runner only) |
| `--http-default-temperature`, `-top-k`, `-top-p`, `-min-p` | retired | refused at startup: a server-only sampling default would make the HTTP stream differ from the command line; send the value in the request |
| `--http-default-max-tokens N` | `4096` | generation budget when a request gives none |
| `--http-max-queue N` | `65536` | waiting requests before new ones get 429; explicit small limits retain rejection |
| `--http-max-connections N` | `4096` | open connections before new ones get 503; independent of execution slot occupancy |
| `--http-responses on\|off` | `on` | the stateless `POST /v1/responses` route ([below](#responses-stateless)); `off`: 404 |
| `--http-capabilities on\|off` | `on` | `GET /v1/capabilities` and its `capabilities_id` in `/health`, `/v1/models`, `/api/status`; `off`: 404, no id |
| `--http-stream-receipts on\|off` | `on` | the applied-policy `strix` object at the start and end of every stream ([below](#applied-policy-and-keepalive)); `off` together with `--http-sse-keepalive 0 --http-sse-progress-interval 0`: the previous build's bytes |
| `--http-anthropic-thinking-budget enforce\|note` | `note` | Messages `thinking.budget_tokens`: `note` accepts it and states in `strix.note` that it is not enforced (the request keeps speculative decoding); `enforce` applies `thinking-budget-v1` (resolved host selection route) |
| `--http-thinking-budget on\|off` | `on` | makes the opt-in `thinking-budget-v1` policy available ([below](#thinking-budget)); `off`: explicit policy requests get 400 |
| `--http-selection-mtp on\|off` | `on` | policy selection uses admitted serial-equivalent MTP windows; `off` forces `serial-host` for JSON, budgets, scores and transforms |
| `--http-selection-fast on\|off` | `on` | argmax-first policy selection: rows whose unmasked argmax the constraint admits skip the mask walk (and, on `mtp-host`, the logits readback); `off` walks the full mask for every row |
| `--http-logprobs on\|off` | `on` | Qwen host logprobs; `off` refuses score requests |
| `--http-logit-transforms on\|off` | `on` | Qwen opt-in logit transforms; `off` refuses non-neutral transforms |
| `--http-constraints on\|off` | `on` | constrained JSON output ([below](#constrained-json-output)); `off`: such requests get 400 and capabilities say unavailable |
| `--http-sse-progress-interval SECONDS` | `1` | coalesced completed prefill progress as SSE comments; `0`: none; request opt-out: `"strix":{"progress":false}` |
| `--http-sse-keepalive SECONDS` | `10` | SSE comment `: keepalive` after this long without a write while a stream waits (queue, prefill, decode); `0`: none |

The token IDs on the command line are the **calibration prompt**: its first
`--mtp-calibration-rows R` pairs are replayed against the golden (`--mtp-golden`) to qualify the
predictor, exactly as for a command-line request. Requests do not need to share anything with it.
`--generate` is ignored while serving. The prefix state cache flags (`--prefix-cache-host-bytes`,
`--prefix-cache-every`, `--prefix-cache-dir`) apply across requests. Certified prefix
caching is ON by default only for the qualified single tiled-MTP HTTP runner
(`--http-batch 0` or auto capacity resolving to single), T=2048, default numerical
profile/schedule/tails and model assets, context up to 16384. Qualified results are
bitwise identical to cache-off. Explicit host bytes retain their existing behavior.
`--prefix-cache off` disables prefix caching; `--prefix-batch-cert off` and
`--session-cache off` disable their separate policies. In-flight prefix joining is
on by default wherever the cache is on and only acts on concurrent strict-L0
certified batch routes (inert on the single runner); `STRIX_PREFIX_CACHE_INFLIGHT=0`
or `--prefix-cache-inflight off` turns it off.

The prompt may run a separate prefill profile (`--prefill-numerical-profile`, see
[prefill-numerical-profile.md](../prefill/prefill-numerical-profile.md)), for example the fast prefill profile
`fast-prefill-f16wmma-v1` with the dense-A8 decode profile and `--known-prefix-prefill-rows 8192` (T
above 4096 needs `--known-prefix-host-metadata-budget-bytes` above the plan's metadata, about 286 MB
at T = 8192). Its complete tiled blocks run the prefill profile; the calibration rows, the serial
suffix and decoding run the decode profile, and decoding is exact from the state the blocks produced.
The calibration golden is that of the decode profile. The prefix state cache keys its checkpoints by
the pair, both executions and T.

Before any device work the process prints one `strix-build-info` and one `strix-startup-event`
JSON line on stderr: configured build identity and a read-only memory preflight (GTT/VRAM, host
memory, 2 MiB-equivalent free blocks, compaction counters, memlock, KFD clients), with warnings derived
only from known plan terms ([startup-preflight.md](../../operations/startup-preflight.md); default ON,
`STRIX_PREFLIGHT=0` / `STRIX_RELEASE_EVENTS=0` to switch off).
The process prints `strix serve: listening on ADDR:PORT` on stderr once it accepts requests, and a
one-line JSON receipt (`"mode":"native-mtp-http-serve"`, the number of served requests) on stdout
when it stops.

## Drafter selection in serving

Automatic drafting on a supported greedy server route uses the model's declared
arms, asset discovery rules and lane limits. Each request starts with its own
eligible arms and proposal history. A route that binds the shared selector can
switch arms as observed verified tokens per pass time changes. It can take a plain
target step when context, concurrency or cost closes the draft window.

Hy4's whole-model HIP server discovers its compatible block asset when available
and reports the selection in `hy4_drafters`. Inkling's HIP and RTX served lanes share
the CLI's learned arms and backend-specific ordering under the serving row limits.
Pair routes preserve their model-specific rank contract. DeepSeek pair and RTX keep
their DSpark admission policies. [Default drafting by route](../../architecture/09-speculative-decoding.md#default-drafting-by-route).

The [shared cohort decoder](../scheduling/multi-request-cohort.md#shared-serving-decoder)
assembles each round's admitted prompt rows and decode or verification rows. The
target checks each request's prefix separately and publishes only committed output
and state for that request.

### Greedy singleton startup costs

Inkling FAST on HIP and CUDA uses the bound target and named drafters to
price greedy singleton chain scheduling. The HTTP listener opens before the
owner checks the cache or measures on its first idle turn. Requests arriving
during this work queue until the table or fallback policy is ready. On a cache
miss the server prefills one short synthetic request, times verify plus commit
at each legal width up to eight rows, and times each proposal program at its
legal depths. It retires the synthetic lane before admitting queued work. Each published price uses the
median of three samples after two consecutive warmups of that width or depth.
Graph capture restarts the warmup for that program. Model draft prices use
the centers of device-scaled bins to absorb small timing differences. Synthetic
acceptance stays out of the model's proposal priors and request history.

Each request compares the next plain token at the measured one-row price
with the expected verified prefix of each drafter. Probes spend a fraction
of the incumbent's modeled time on the expected cost of trying a challenger.
The selector starts each request with the configured priors and zero probe
credit. Its lookup index and verified prefix outcomes belong to that request.
After an offer, the selector charges the priced draft and verify work against
what the committed tokens would have cost in plain decode. Plain takes over at
the next step if it wins the comparison or cumulative savings turn negative.
Scheduled rechecks also need enough savings to pay for a first-token rejection.
A complete table is frozen in the shared cost-table cache for
the same binary, device, assets and serving configuration, so subsequent
starts use the same prices. `STRIX_COST_TABLE=0` takes fresh measurements
on each start.

An explicit `STRIX_SERVE_CHAIN_DEPTH_COSTS` table takes precedence.
`STRIX_SERVE_CHAIN_STARTUP_CALIBRATION=0` selects the incumbent costs.
`STRIX_SERVE_CHAIN_CALIBRATION_MS` sets the sampling budget in milliseconds
(default 20000, at most 60000). The budget is read only before a stage starts
(the verify widths, then one stage per draft arm); a started stage runs its
fixed sample count, so every published table has the same counts. An incomplete
table (a budget exhausted before a stage starts) uses ordinary greedy scalar
decode. `STRIX_SERVE_CHAIN_PLAIN_FLOOR=1` enables this floor (off by default); 0 keeps the previous arm selection
and lets an incomplete calibration use the incumbent costs.
The floor balance may fall 16 plain tokens below zero before it closes, and a
closed floor reopens after 64 plain tokens with that allowance plus one plain
token of credit per 16 tokens waited.
These are the defaults (`steady_plain_floor_allowance_tokens` 16,
`steady_plain_floor_recheck_tokens` 64): a deployment that already set
`STRIX_SERVE_CHAIN_PLAIN_FLOOR=1` now keeps speculating through small losses and
retries speculation after a close, where before one loss closed the floor for the
rest of the request. Set both to 0 for the previous strict close.
The `strix-chain-startup-calibration/v1` line reports its source and elapsed
time. These prices apply to greedy scalar chains under FAST.

### Deterministic cohort round costs

Inkling HIP FAST automatic managed drafts use frozen round prices at two to
64 live decode lanes. With the listener open, the scheduler reads the shared
cost-table cache or measures synthetic plain and drafted rounds on the admitted
device before taking the first request.
A quote includes proposal, target verification and commit. It covers the
physical verify rows and passes measured at that depth. Inside a measured width
band the selector uses the cheaper measured plain round and the draft quote
from the upper width. Quotes apply in the context band calibrated at startup.
Unpriced or unprofitable shapes use plain decode.
Requests use these prices and verified prefix outcomes throughout serving.

Speculation floor (FAST/TURBO, every drafter source, every width above one;
bound per engine and backend: Inkling binds it on HIP, its CUDA server keeps
the price per width): a round that may draft never falls back to plain because of a price. When the
price prefers plain, the round drafts at the smallest priced shape (a padded
wide bucket keeps its K, whose rows are paid either way), else at depth 1 per
lane. Structural refusals stay plain: no drafter, no verify room, prompt
admission holds, startup trials, EXACT. The first plain round of a measured
width still runs, so deeper depths stay priceable. The verify arithmetic is
fixed in these tiers, so the ids do not change. Receipt `strix-spec-floor/v1`;
a floored round reports `reason=spec-floor`. `STRIX_SERVE_SPEC_FLOOR=0` lets
the price choose plain again. Startup quotes keep the best warm round on every
arm, and `strix-round-calibration/v1` reports `commit_ms` (cycle minus draft
and verify) and `partial_lanes` (commits that kept a strict prefix).
The fixed cohort plan (an engine's empty qualified schedule table in
FAST/TURBO: one target row per lane above one lane) follows the engine's
per-backend binding (`CohortConfig::fixed_cohort_plan`; Inkling binds it on
CUDA, not on HIP); `STRIX_SERVE_FIXED_COHORT_PLAN=1/0` overrides it. Receipt
`strix-fixed-cohort-plan/v1 on= engine= source=`.

`STRIX_SERVE_ROUND_WORK_PRICING=0` restores the previous deterministic prices.
`STRIX_SERVE_ROUND_WORK_COST` supplies explicit coefficients in priority over
startup measurements. Deterministic work pricing requires a persistent cost table
for startup measurements. Without one it records `no-frozen-cost-table`.
`STRIX_SERVE_ROUND_WORK_CALIBRATION_MS` sets the sampling
budget in milliseconds (default 12000), read only before each width starts; a
started width runs all its sweeps. The `strix-round-work-calibration/v1`
and `strix-lane-cost/v1` receipts show the price source and round decisions.
The prices come only from the frozen cost table (`keep_first`): the first
process for a key measures once and every later process reads the same quotes.
Without a cost table (`STRIX_COST_TABLE=0`, a baseline run, or no binary
identity) the lever declines with `no-frozen-cost-table` and nothing is timed.

### Resident wide verify

`STRIX_SERVE_WIDE_VERIFY=1` opts into padded resident verification on admitted
FAST or TURBO routes with a resident DFlash drafter and width-stable target
arithmetic. The unset default is off in both tiers until its own timing
receipt; the startup line `strix-wide-verify/v1` and
`strix-wide-verify-reservation/v1 status=admitted` show that a run used it.
On CUDA the admission also needs the resident decode step
(`STRIX_RESIDENT_DECODE_STEP=1`), a fixed tensor head (W8A8 or A16) and BF16
KV for the draft/verify graph. The launch uses eight physical rows per lane in
buckets M16 through M512. Padded lanes borrow a live lane's draft slot but
never write its draft KV ring. A request can use an anchor alone when it
reaches its token, position or tap limit. Sampled requests use an anchor and
read its scores when the target can retain all score rows for the pass.

The owner calibrates once before opening the listener. It freezes prices
by physical bucket and context class (the mean live context of the round).
The three context classes end at 128, 512 and 2048 positions, exclusive.
Each class has its own cost table identity and a bounded quote window
governed by `STRIX_SERVE_ROUND_WORK_CALIBRATION_MS`. A bucket and class
without a quote grants the draft depth; a declined grant is retried with
backoff. The shortest-context ladder also warms the graph executables. A
cache hit warms the short ladder with four-token seeds and skips the medium-
and long-context trials. Set `STRIX_COST_TABLE_DIR` to reuse the same quotes
across service restarts.
A startup sweep is plain after a draft round (not recorded), plain after
plain, a foreground draft round with one cold lane, and a steady draft round.
Plain and steady keep their fastest of four samples; the foreground surcharge
keeps its slowest of two. During service, decode turns without prompt rows
replace both sides of the quote together once each side has two samples at
the same live width; while the draft keeps winning, two plain rounds every
256 won rounds re-measure plain (the second is the price).
`STRIX_SERVE_WIDE_PLAIN_REFRESH` sets that period (minimum 2, which the ids
gate uses to alternate the two routes); the startup line prints it.
The wide price compares the wide K round with plain only. With
`STRIX_SERVE_WIDE_ARBITER=1` (default 0) an eligible round also competes with
the narrow priced depth the same width runs without wide verify: per context
class and live width, committed ids per decode ms of clean rounds (no capture,
prompt rows or riders) of each route; wide is tried first, then narrow, then
the higher yield serves and the other route is re-measured by three rounds
(two samples) every `STRIX_SERVE_WIDE_ARBITER_PROBE` rounds (default 64). The
first round after a route switch is not a sample. The route is a wall-clock
decision, so the arbiter is refused (startup decline, `reason=` in
`strix-wide-arbiter/v1`) unless the engine binds deterministic mixed arithmetic
and the backend's mixed arithmetic does not follow the row count; where it
engages, ids do not depend on the route. The wide trace reports
`narrow:arbiter`.
`STRIX_SPEC_FIXED_DEPTH_PRICED=1` (default 0) turns `STRIX_SPEC_FIXED_DEPTH`
from a forced depth into one more priced candidate at every chooser (lane
round depth, cohort measured depth, round work price, block row trim, block
arbiter, proposal planner): K is offered and runs only in rounds where its
priced yield beats the incumbent depths (`strix-spec-fixed-depth-priced/v1`).
The device and context receipts record the table used for a run.

The successor draft uses committed taps and can run while the reply copies
to the host. A new lane or a lane that advanced through plain decode only
refreshes the projection it needs. Each target submission follows the
scheduler's next grant.

`strix-wide-verify-reservation/v1` reports the admitted width, slots, device
bytes in the target row buffers, bytes charged for window programs,
the slot footprint and the free memory observed at admission. Enable
`STRIX_SERVE_SPECULATIVE_REPLAY_TRACE=1` for one replay or fallback receipt
per multi-lane decode turn, including turns that also served prompt rows.
The replay gate uses all eligible service turns and excludes startup trials.

`STRIX_SERVE_SPECULATIVE_REPLAY=1` (FAST or TURBO, default off) replays the
staged draft pass from a bounded ladder: live lanes pad to a rung of the
verify-row ladder with copies of the first live lane that read its draft
rings but never store into them. With `STRIX_SERVE_SPECULATIVE_REPLAY_WARM`
(default on) the owner runs one short single-lane request before listening,
which records every (rung, depth) of the first binding;
`strix-speculative-replay-warm/v1` reports its host time, device MiB,
captures and failures, and `startup=1`. Other dense or sampled bindings
record on first use. A failed capture prints
`strix-speculative-replay-capture-failed/v1` with its cause and is retried
once. The ladder line states whether the cache limit can miss on capacity;
a final counter receipt prints when the drafter closes. The continuation
draft at eight or more lanes is captured only through the wide verify route.


## Grouped prompt prefill

Waiting short prompts can share a pass when their solo arithmetic classes and
the executor's limits allow it. DeepSeek V4.1 negotiates the common capacity
across ranks. Inkling 2 Mini groups on the eligible BF16 prompt path. Each
member keeps its own positions, KV, history, draft inputs and score row.

An EXACT group must preserve each request's complete generated token IDs
under the same execution identity, prompt, sampling settings and seed. The group
must also preserve each member's committed state and final logits bit for bit
against its solo pass. The executor declines a group when widening its pass
would select an unqualified arithmetic form.

Set `STRIX_SERVE_PREFILL_GROUP=0` for the solo comparison or `auto` to explicitly
request grouping. The `_MEMBERS` and `_ROWS` suffixes bound the number of members
and total rows. `STRIX_SERVE_PREFILL_GROUP_SHORT_ROWS` sets the exclusive limit
on a member's prompt rows. An explicit limit takes precedence over pass sizing.
The executor's physical capacity and route constraints still apply. The
`strix-prefill-group/v1` receipt reports the effective limits or the reason for
solo service.

MiniMax, GLM and DeepSeek V4.1 cohort servers can use the executor's cold burst
window with an explicit group setting. Set `STRIX_SERVE_BURST_ADMISSION=0` to
compare ordinary group admission with the burst window disabled. The same
explicit group settings make the Qwen CUDA servers size the policy to their
admitted pass. ERNIE layer pairs report a single-prompt executor. Single-rank
ERNIE uses its local group capacity.

For the resident Inkling tap gate, `STRIX_SERVE_GROUP_TAPS_REFUSE` takes
precedence over the compatibility alias `STRIX_INKLING_GROUP_TAPS_REFUSE`.
Integer prefill projections run solo, including when
`STRIX_INK_PREFILL_BATCH=1` requests sliced groups.

`STRIX_SERVE_ROLLING_PREFILL=1` opts into a shared iteration budget
(`STRIX_SERVE_MAX_NUM_BATCHED_TOKENS`, 8192 by default for this policy).
The scheduler reserves decode anchors and spends the remaining rows on prompt
work and optional speculative verification. The executor supplies the row and
member ceilings for a physical group pass. The burst window can span multiple
passes, so the rolling scheduler intersects it with those ceilings. Only
eligible rows in the selected prompt's route class can trigger wider grouping.
The planner can skip up to four compatible followers that exceed the remaining
pass budget, subject to the queue's aging limit.

Set `STRIX_SERVE_ROLLING_PREFILL_COST` to five space-separated millisecond costs
for the loaded engine, backend and numerical route. In order, they are the
fixed prefill cost, cost per prefill row, cost per additional group member,
fixed decode cost, and cost per decode lane. The values are read at startup.
The implicit gap buys an admitted prefill pass and a full decode round. Before
dispatching standalone prefill the scheduler charges time since the oldest
ready lane's last token delivery and reserves the planned decode round. An
explicit decode gap overrides the implicit target and uses priced prompt
slices. A configured rolling default requires frozen costs. An explicit
`STRIX_SERVE_ROLLING_PREFILL=1` also admits an uncalibrated run, using ordinary
slices beside decode and observed costs when an explicit gap is set.

With burst admission and calibration, a cold iteration can carry one completed
pass across an admission boundary. The next prefill still has to fit the
oldest ready lane's deadline. A bit-safe piece that cannot fit a refreshed
deadline runs for progress and records an overshoot. A piece that cannot share
the token budget runs alone and is followed by decode. Step tracing records
the pass and waiting rows, eligible rows for the selected route, selection
reason, gap target and elapsed time since the oldest token delivery.

`STRIX_SERVE_ARRIVAL_GATHER_MS` sets the idle cohort's initial wait in milliseconds.
The window closes when the slots fill or the deadline elapses. Queue control
wakeups leave the deadline in effect.

The HTTP server reports its open client connections to the session. A request
that reaches the idle cohort while no connection is open beyond the live and
queued requests starts at once: no other client can submit inside the window,
so a lone request no longer waits the gather (15 ms on Qwen). A burst client
opens its connections before it sends, and an idle kept-alive connection also
counts, so both keep the gather. Without a reported count (library use, an
external shell) the gather is unchanged. `STRIX_SERVE_ARRIVAL_GATHER_LONE=0`
restores the fixed wait. Capabilities report `arrival_gather_lone_skip`, and
the server log prints `strix-arrival-gather/v1` on the first skip and every
256th. This is scheduling only: every request's ids equal its lone run.

`STRIX_SERVE_BURST_ONE_PASS=1` (default off) lets an idle cohort's prompt group
fill the executor's certified single physical pass (up to 64 members), and
`STRIX_SERVE_ARRIVAL_GATHER_MAX_MS` (default 300) caps an idle gather that
restarts its wait on each admitted arrival. The load line
`strix-burst-one-pass/v1` states whether the lever applies and why not
(for example `rolling-prefill`). A failed pass wider than an ordinary group is
retried once in ordinary groups.

`STRIX_SERVE_MIXED_WINDOWS=1` (default off) serves whole greedy prompts of at
most `STRIX_SERVE_MIXED_PROMPT_ROWS` rows (default 256) as kept verify windows
of the backend's window width inside the decode forward: running lanes take
their rows first, waiting prompts fill the remaining verify budget of the same
forward, and no running lane waits for a separate prompt pass. The route is
chosen per prompt, never by load. It replaces the phase-program co-forward
when both are requested. The load line `strix-mixed-windows/v1` states the
window, the row limit and the reason; a summary line at exit counts the rows,
pieces, merged and standalone steps, merged steps that also carried drafts,
steps that held drafts, steps with no spare window and failed merged forwards.

A window prompt never holds the other lanes' drafts. Every waiting window
advances every step: in the decode forward when the running rows leave room,
otherwise in a verify of its own (also before a wide round, whose padded
bucket carries decode lanes only); that verify is timed as prompt work, and
no cost learner samples a round that carried windows. Every window verify,
alone, merged or replayed after a KV preemption, takes the backend's mixed
pass, so a prompt's rows have one arithmetic route. A merged forward that
fails fails the window lanes only; the running lanes retry once. Window lanes
neither read nor publish the paged prefix cache. EXACT declines the route
(`reason=exact-route`).

## Prompt pieces beside decoding lanes

A prompt that joins a cohort while other lanes decode is read in pieces with
one decode round between pieces (shared `serve::bind_mixed_service`,
`CohortConfig::prompt_slice_decoding`), so the decoding lanes wait about one
piece instead of the whole prompt. A prompt that arrives while no lane decodes
keeps one whole call. The decoder hands every piece together with the whole
prompt (`CohortPrefillScope::prompt`), so a backend that plans on the whole
prompt starts on the first piece. On the Qwen HIP MTP cohort route a piece is
one prompt tile T, and the lane runs only whole prompt units (tiled blocks,
tail blocks, serial rows) of its own solo sequence, so its tokens and logits
equal the whole-prompt call. The joiner's first token comes about one decode
round per extra piece later. Startup prints `qwen prompt pieces: on|off
rows=T share=S [reason=...]`. A co-forward phase program keeps whole prompts.
`STRIX_SERVE_PROMPT_PIECES=0` binds no pieces for every engine that uses the
shared binder.

A decoder whose prefill is one resumable task planned on the whole prompt
(`prefill_slot_begin`, `prefill_slot_advance`, `prefill_slot_cancel` beside
`prefill_slot_first`) is bound through `strix/serve/stepped_prompt.hpp`: the
first piece opens the task of the whole prompt and every piece advances it by
whole units of its own plan, so the units, their order, the slot state and the
first token equal the whole call. One task is open per engine: another lane's
prompt call first runs the open task to its end. A burst-prefix checkpoint
piece and a continuation after a restored prefix keep the whole call of the
unbounded schedule. On a two-rank pair the replica sends the whole prompt to
the follower once per pieced prompt with each piece's scope; whole prompts keep
their incumbent message. The DeepSeek V4.1 cohort route steps its device
prefill pieces (`rank R: cohort prompt pieces: ...`; it declines with
`reason=one-piece` when one device piece holds the whole context). The MiniMax
cohort route reads its engine unit (a chunk or a chunk group) in layer slices,
pieces of a quarter of `--max-rows` (`minimax prompt pieces: ...`).

### Solo-prefill parity (served prompt = CLI geometry)

An engine whose served prefill had one interleave chunk for every prompt binds
the shared `serve::SoloPrefill` policy (`strix/serve/solo_prefill.hpp`,
`serve::bind_solo_prefill`). The unbounded slice is then the whole slot, and
the interleave chunk is used only for pieces beside decoding lanes. The
decoder picks the geometry once per prompt, from the call that opens it (or
the first call after a prefix restore):

- **Solo**: the opening call holds every row, which happens only while no
  other lane decodes. The engine gets the whole prompt and cuts it into its own
  max-rows calls, as the rank CLI does. Its FAST admission (the ladder regime:
  prompt, lanes, call rows) gets the CLI's inputs, so the same levers apply.
- **Interleaved**: the opening call is shorter. The prompt keeps the chunk
  geometry until it ends, even if the decoders finish in the meantime.

EXACT keeps its bits: on an engine whose EXACT cores give the same bits at any
call size (GLM X3 vs TM16), only the schedule changes.
`STRIX_SERVE_SOLO_WHOLE_PROMPT=0` restores the incumbent: every prompt runs in
chunks. Both ranks of a pair must agree, and the GLM pair hello carries the
switch. The GLM cohort route binds the policy and prints
`solo-prefill=whole|chunked` on its `cohort route` line. DeepSeek V4.1 and
MiniMax already bind the whole slot as their unbounded slice.

Measure a joiner with `scripts/bench/common/joiner_gap.py --port P --incumbents N`
against a running server: N streaming chats decode, then one long prompt joins.
It prints the joiner's time to first token, the decoding chats' largest gap and
their streamed events during the admission, and text hashes for identity checks.

## Graph cache counters

`strix-route-counters/v1` (stderr line and `route_counters` in the status JSON) reports, per graph route,
`captures`, `launches`, `replays`, `evictions` (a key dropped from a width-keyed executable cache to admit another)
and `recaptures` (a miss on a key that cache evicted for room earlier). A cold key or a key invalidated by a
binding change is not a recapture. Only a nonzero `recaptures` count shows that a larger cache limit would avoid
captures. The counters observe the cache and never change which executables it keeps.

## Replica routing

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Hy4-flash, Inkling 2 Mini and Nemotron 3.5
Bolt E4B declare the whole-model replica form. A single worker uses the one-node
form. Start a whole-model worker on each node with matching model assets, backend,
effective tier and generation levers. Then start the router:

```sh
strix serve qwen4-35b-a3b --pair --profile exact \
  --replica http://node-a:8080 --replica http://node-b:8080
```

`strix-serve --model qwen4-35b-a3b` accepts the same pair options. Both commands
use the model's replica rule via `strix-router`. Add `--print-effective-config`
to inspect the selected form before contacting the workers. The router places
requests by active lanes and queue depth, including its own outstanding
submissions. It uses reported free KV and usable slots to break load ties.
It honors named sessions and favors matching prompt prefixes within one slot of
the least-loaded worker. Actual prefix reuse depends on the worker's cache
admission. Inspect `/router/status` for the worker counters and
`X-Strix-Replica` for the worker selected per response.

The target-only Qwen pair-prefill CLI uses the shared cost-model stage map by
default. `STRIX_PAIR_STAGE_MAP` pins an explicit map of more than two stages.
A two-stage map must name the resolved cut, and `STRIX_QWEN_PF_PIPE_CUT` sets
that cut. The replica router serves
long prompts on its whole-model workers. Pair prefill into a live replica
slot needs a qualified handoff and a measured end-to-end crossover.
See [replica launch and checks](../../models/inkling2-mini/README.md#two-nodes-replicas).

## Default prompt prefill

On the qualified native Qwen checkpoint and target, HTTP serving resolves its known-prefix
owner before requests arrive. Keep the required MTP calibration prompt, golden, sidecar,
pins and window budgets; tiled-prefill organization flags and budgets can be omitted.

The server and the single-request command take the route from one rule (`resolve_prompt_route`
in `apps/qwen_effective_config.hpp`). The single-request command passes its prompt; the server
cannot see a prompt at startup, so it passes the largest request its context admits, plus its
own constraints. The server therefore resolves:

- **the context capacity**: when `--context` is omitted, the server first budgets for a 32,768-token
  prompt plus `--http-default-max-tokens` (4,096 by default), capped at the model limit. If admission
  fails, it tries 16K and 8K prompts with generation room, then a capacity of 8,192 tokens. The
  CLI and HTTP use the same context sizing rule;
- **the primary tile**: T8192, or T16384 when the context admits a request of at least 32,768
  tokens (the single-request threshold; `STRIX_QPF2K_T16K=1` asks for it from 16,384, any other
  value disables it) and the T16384 owner fits in memory beside every requested slot
  (`--http-batch`: each slot's bridge cost plus the retained decode stack of every slot after the
  first, the equation the runtime slot capacity uses) with the file-backed table still resident. Otherwise it falls back to T8192
  and then to smaller tiles. `STRIX_QPF2K_T16K=1` keeps the plain memory bound;
- **the prefill arithmetic**: the automatic FP16 prefill profile of the single-request route
  whenever the decode profile is the dense-A8 profile and no prefill profile is explicit
  (`STRIX_PREFILL_F16=0` declines it). A server whose MTP owner is an explicit sidecar keeps this
  arithmetic with every governed prefill option off (`hc_output_wmma`, `index_proj_wmma`,
  `index_score_wmma`, `gdn_fp16_chunk`, `qsa_attend_tr8`, `ple_rows_f16`, `gdn_gates_f16`,
  `prompt_packet`, `qsa_threshold`, `qsa_kv_f16v`): the one exclusion list verified bundles take on
  the single-request route (`STRIX_SERVE_FP16_MTP=0` declines the arithmetic instead);
- **the decode profile**: a server that sets no `--numerical-profile` and no low-level
  organization flag takes the single-request decode profile and organization. An explicit
  profile or organization is preserved as before.

The `Qwen serve-prefill:` line printed at load names the tile and the arithmetic, and gives the
reason whenever T16384 or the automatic arithmetic is declined. `STRIX_SERVE_T16K=0` keeps the
T8192 owner. `STRIX_SERVE_ROUTE=0` restores the earlier server rule (T8192, resolved arithmetic
unchanged). Explicit context capacity is preserved; request prompts must still fit it.

An admitted server owner also takes the prefill organization of the single-request route: one
policy value, applied by both after route admission. It covers row-loop steps as registered
batches and one strided tap copy (`STRIX_PREFILL_PIPE` bits 16 and 2), attention stage batching
(`STRIX_QSA_NORM_GROUP`, `STRIX_QSA_ATTEND_BATCH`, `STRIX_QSA_INDEX_ROWS`, `STRIX_QSA_SCORE_PARK`,
`STRIX_QPF2K_SCORE_ROWS`), table batching (`STRIX_PREFILL_PLE_BATCH`) and the expert header and
merge policies (`STRIX_QPF2K_MOE_HDR`, `STRIX_QPF2K_MOE_XOR64`, `STRIX_QPF2K_MOE_MC`,
`STRIX_QPF2K_SHARED_PRE`). These change launches, copies and scheduling, not arithmetic. The
server does not take the reclamation or decoding items of the single-request route. The load
line reports how many items were applied and the row-pipeline mask. `STRIX_SERVE_PREFILL_ORG=0`
keeps the startup items only; each item keeps its own `0` switch, and `STRIX_QPF2K_DEFAULTS=0`
disables all of them.

The automatic numerical route was measured on one Strix Halo node (same binary,
`STRIX_SERVE_ROUTE=0` as the earlier rule, context 33,280, four slots, explicit-sidecar MTP,
interleaved runs). Time to first token through the
resident server 6.74-7.35 s versus 9.72-10.10 s for an 8,192-token prompt and 27.4-29.6 s versus
39.5-41.2 s for a 32,768-token prompt. The served token IDs equal the single-request command's
for both prompts; with the earlier rule the 32,768-token prompt did not. On that node the
T16384 owner is declined (it would cost one of four slots), and the load line says so. Decode
cost per MTP cycle is unchanged; short prompts can produce a different greedy continuation than
the earlier server arithmetic did, because the prompt arithmetic now is the single-request one.

Automatic candidates that would create an extra `STRIX_PROMPT_BATCH_ROWS` owner decline
with an actionable notice before allocation in both startup and inspection. Unset that
variable or supply explicit T and the existing group workspace/metadata budgets.
A value at or below the selected T creates no extra group owner.

The resolver compiles and sizes the primary arena and all configured tail owners, metadata,
model backing, state, serial scratch, runtime payload and at least one runnable MTP slot.
For automatic native serving, target backing means the page-aligned registered extents,
including coalesced gaps, using the same range planner as native registration. These
aliases consume physical UMA once and GTT once. Unregistered mapped file cache (the
CPU-read PLE table) is reclaimable and does not constitute a committed UMA allocation;
its native row staging and snapshots remain charged. This changes admission accounting,
not the mapping, warming policy or arithmetic. Inspection reports `target_mapped_file_bytes`,
`target_registered_backing_bytes` and `serve_committed_host_peak_bytes`. The generic
model residency reservation still describes the conservative full mapped backing.
The shared startup/inspection/runtime calculation uses verified sidecar/calibration asset sizes,
the sidecar residency planner (including copied backing and setup peak), native predictor pool,
target capture, target-window arenas/captures, deferred banks, selector, wide copy workspace
and calibration payloads.
Native primary/tail PLE staging, projections, gates, snapshots, hashes and deferred GDN banks
are reserved separately from the arenas. Routed CSR uses the production layout for
fixed primary/tail allocations and conservatively bounds every retained partial row
count from 16 through T in steps of 8, per owner. Runtime retains distinct workspaces
for those counts; this bound does not assume which merged/grouped units execute.
Batch-certificate staging is a shared reserve derived from the target registry and predictor/held state; an explicit staging cap takes precedence.
MTP budget ceilings are limits, not simultaneous allocations; their sum is never charged.
Automatic T declines target `--residency copy`, selective `--model-copy-tier` and
`STRIX_MODEL_COPY_ALL` with a notice; preserve those requests and supply an explicit tiled route.
For a labeled Qwen4 HIP pack, start the server with `--residency copy --q8-decode-layout planes4`
and an explicit tiled route. In `--serve-config`, the equivalent settings are top-level
`residency = "copy"` and `q8_decode_layout = "planes4"` under `[http]`. The server and CLI
resolve the same model-load setting. `GET /v1/capabilities` reports `q8_decode_layout` and
`q8_planes4_tensors`. A generation request can pin the expected layout with the optional
`q8_decode_layout` field. A different value returns HTTP 400. Restart with the intended layout
to change the resident bank.
The workspace limit applies to each compiled arena. The automatic limit is bounded by the compiled
primary-plus-tail requirement and the bytes left in both memory pools after reserving the other owners.
Serving retains uniform logits storage and all tail owners, and charges their combined storage to
UMA and GTT. Default limits are 1 GiB metadata, the observed available memory for UMA, and
4 GiB host headroom. Explicit budgets win. Context or memory/plan rejection tries
T4096, T2048, T1024, T256, T64 and T16;
the `Qwen serve-prefill:` startup line records each trial's exception text (or the failed memory
bound with required/limit bytes) and the selected T. Missing memory
observations decline automatic allocation. If no tiled owner is admitted, the server reports
the decline and requires an explicit valid tiled route before device work. Explicit T is never
resized. Keep `--http-serve` and the same MTP arguments when adding `--print-effective-config`:
the dry run uses the same CPU prefill admission and HTTP/cache route validation, reports
`serve_prefill_notice` in JSON, and exits nonzero on a route rejection. Omitting `--http-serve`
inspects a CLI route. No device work occurs during inspection, so it cannot predict allocation
failures or the final HTTP slot count (`http_slots.slots` remains null for a batched route).
Later HTTP slot admission refuses zero capacity, including explicit `--http-batch 0`, measures stack costs, reserves active peaks and
headroom, and rechecks available memory before lazy growth; a larger shared prefill arena can
reduce admitted slot capacity. Contexts beyond 8,192 keep the existing longer-context qualification status.

The Qwen HIP tiled generation path uses the tokenized prompt length to resolve
the same FAST prefill defaults as the CLI. The preset's qualified band for
`qsa_budget`, `gdn_fp16_chunk` and `moe_route_bf16` includes prompts through
8,192 tokens, even when the server allocates a larger `--context`. Route and
writer admission still apply. The response's `strix` fields report the effective
prefill options for that request. Prefix checkpoints carry the numerical policy
of the prompt that produced them, including when a later request crosses the
8,192-token boundary.
The K-quant FP16 WMMA prompt MoE envelope follows the same rule in the other
direction: FAST and TURBO auto-select it for prompts of at least 8,192 tokens, so
a server whose `--context` reaches that bound loads it, and each shorter request
runs the exact grouped chain as the CLI does for that prompt. An explicit
`STRIX_QWEN_PROMPT_MOE_WMMA=0|1` applies to every request.

The slot arithmetic is shared by every serving family (`include/strix/serve/slot_capacity.hpp`):
a slot has retained bytes (persistent state, paid by every built slot) and an active peak
(scratch while it runs); each memory pool gives a slot count and the smallest one is the limiting
term. Two opt-in switches, both off by default (slot counts and outputs are unchanged without them):

| Switch | Effect |
|---|---|
| `STRIX_SERVE_CENSUS=1` | With `--http-serve`, prints `serve-census point=before_load\|after_load\|probe` lines to stderr: host total/available, device-visible limit/used/free, kernel counters (`MemFree`, `Cached`, `Shmem`, `AnonPages`, `Mapped`, `Unevictable`, `Mlocked`, slab), the process (`self_VmRSS`, `self_RssAnon`, `self_RssFile`, `self_RssShmem`, `self_VmLck`, `self_VmPin`), registered model bytes and what the slot fit charged. `serve-census-delta` lines give the signed change between points, and one `serve-capacity` line gives the slot count each pool allows and the limiting term. All values are bytes. Use it to see where host memory goes between startup and the slot probe. |
| `STRIX_MTP_SERIAL_SCRATCH_POOL=0` | Restores one serial arena per slot for native-rotary EXACT tiled MTP cohorts and HTTP batching. The default runs synchronous R1 forwards on the primary serial stream and arena. Each slot retains its own persistent state and window storage. The census reports the pooled serial arena and its byte size. |
| `STRIX_SERVE_SLOT_EXACT=1` | Charges the prompt tap buffers a slot really allocates (one, or two with `STRIX_PREFILL_PIPE` bit 1) instead of always two. The measured probe and the headroom rule still bound the slot count. Not yet qualified on device. |

For a configured prefix cache, omitted `--prefix-cache-block-rows` selects 1024 when it divides T.
This changes checkpoint granularity, not automatic cache-budget qualification (which remains
off). `--prefix-cache-block-rows 0` restores T-sized checkpoints; another valid explicit divisor
wins. `STRIX_BATCH_PROMPT_SMALL=1` (tail-size prompt units between decode cycles)
remains opt-in for HTTP batch runners and CLI cohorts: with several long prompts queued it
delayed first tokens (TTFT p50 +37 % at 4 and +60 % at 8 concurrent 8.5K prompts) and is not
part of this default.

`STRIX_SERVE_PREFILL=0` disables automatic T selection; supply the previous explicit tiled
configuration to serve with it. `--known-prefix-prefill-rows T` and its explicit budgets always
win, including with that environment switch set. `--baseline` / `STRIX_BASELINE=1` suppresses
the automatic T and the 1024-row checkpoint default. Inspect `--print-effective-config` for T,
`serve_automatic_prefill` and `prefix_cache_block_rows`.

An explicit tiled server owner keeps the uniform row layout: every one of its T rows holds its own
logits and QSA block scores. The bounded QSA score ring and the terminal logits stripe belong to
the single-request command (`compact_prompt_memory`) and are not command-line options. The server's
workspace is therefore T times the per-row arena, independent of the context: on Qwen3.8 Flash
the CPU plan test measures 998,400 bytes per row, i.e. 8,178,892,800 bytes at T = 8192 and
1,022,361,600 bytes at T = 1024, so `--known-prefix-workspace-budget-bytes 4294967296` refuses
T8192 and `8589934592` admits it. A refusal prints T, the bytes needed and per row, the budget,
the layout and the largest row buffers. Prefer the automatic owner: omit the tiled flags and
budgets, keep the MTP calibration, golden, sidecar, pins and window budgets, and read the
`Qwen serve-prefill:` line printed at load for the reason whenever it declines. A server with
low-level organization flags keeps their organization. The automatic dense-A8 decode profile
requires the pinned target and no explicit numerical profile or low-level organization flags.
Its qualified context is 8192. With those flags omitted, a different explicit context requires
`--unqualified-context` to adopt that profile.

### One node: explicit-sidecar MTP recipe

The [distill-G recipe](../../../recipes/qwen-distill-g-yarn.mtp-bundle.json) provides explicit
MTP pins, including the required `--mtp-sidecar-logical-name`. Older pin arrays must add
`--mtp-sidecar-logical-name mtp-Qwen3.8-Flash-Next-shared-distillG-Q8_0.gguf` even when
`--mtp-sidecar` points to a differently named local file. The server checks the target
organization before loading the model and names missing flags. The target windows need the
D1/paired wave8 GDN and A8/grouped Q5_1/slot-parallel-down flags, the six hyper-mix
flags (window hyper-mix), and `--virtual-q8-lm-head --prefetch-q8-lm-head` (the greedy window
rows run on that LM head; the automatic owner adds the prefetch itself unless `STRIX_SERVE_ROUTE=0`,
an explicit T needs it). Runs that build no window (`--mtp-golden-dump`, a fixed single-request
session) are not held to the hyper-mix and LM-head checks.

From the checkout root, use Bash and `jq` with the merged target, matching sidecar and a
whitespace-separated `calibration.ids` file of 32 target token IDs. Dump the golden with explicit
T8192. Both commands request eight calibration rows, so the native golden is 8,274,296 bytes
for this model. The non-tiled dump records 31 rows from the same input (about 32 MB), which
fails the server's eight-row replay check.

```bash
DECODER=./build/strix-hip-decode-token
MODEL=Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf
SIDECAR=mtp-Qwen3.8-Flash-Next-shared-distillG-Q8_0.gguf
RECIPE=recipes/qwen-distill-g-yarn.mtp-bundle.json
GOLDEN=qwen-t8192.golden
UMA_BUDGET=128849018880
read -r -a IDS <<< "$(tr '\r\n\t' '   ' < calibration.ids)"
mapfile -t MTP_PINS < <(jq -r --arg sidecar "$SIDECAR" '
  .options | .["--mtp-sidecar"] = $sidecar
  | .["--mtp-draft-vocab"] = "auto:data/draft-vocab"
  | to_entries[] | select(.value != false)
  | .key, (.value | select(. != true))
' "$RECIPE" | tr -d '\r')
MTP=(--mtp --mtp-calibration-rows 8 "${MTP_PINS[@]}")
ORG=(--deferred-moe-status --virtual-q8-gdn-input --prefetch-q8-gdn-input
  --virtual-q8-gdn-output --wave8-q8-gdn-input --wave8-q8-gdn-output
  --q4k-a8g32-gate-up --grouped-exact-q51-down --q51-slot-parallel-down
  --parallel-hyper-mix --staged-hyper-projections --fused-staged-hyper-mix
  --typed-fused-hyper-projections --prefetch-typed-hyper-rows --prefetch-q8-hyper-output
  --virtual-q8-lm-head --prefetch-q8-lm-head)
"$DECODER" "$MODEL" "${IDS[@]}" --generate 64 --context 33280 "${MTP[@]}" "${ORG[@]}" \
  --known-prefix-window --known-prefix-full-rows --known-prefix-prefill-rows 8192 \
  --known-prefix-workspace-budget-bytes 8589934592 \
  --known-prefix-host-metadata-budget-bytes 2147483648 \
  --known-prefix-uma-budget-bytes "$UMA_BUDGET" \
  --known-prefix-host-headroom-bytes 4294967296 \
  --mtp-golden-dump "$GOLDEN"
```

In the same Bash session, set `SHA` to the `mtp_golden_sha256` printed by the dump and start
the server.

```bash
SHA=REPLACE_WITH_PRINTED_MTP_GOLDEN_SHA256
STRIX_SERVE_T16K=0 "$DECODER" "$MODEL" "${IDS[@]}" --generate 64 \
  --context 33280 --http-batch 0 "${MTP[@]}" "${ORG[@]}" \
  --mtp-golden "$GOLDEN" --mtp-golden-sha256 "$SHA" \
  --http-serve --http-bind 127.0.0.1 --http-port 8082
```

For explicit T8192 serving, add the same tiled flags and four budgets used for the dump.
Workspace must cover T x 998,400 bytes (8,178,892,800 at T8192). The example assigns 8 GiB
to workspace and 2 GiB to host metadata. Set the host headroom to cover the native prefill
pools, about 2.5 GB at T16 and 3.6 GB at T8192. The example uses 4 GiB. A headroom refusal
prints `known prefill native pools exceed --known-prefix-host-headroom-bytes; required N`.
The earlier startup checks covered context 33,280 and 8,192 at T8192, 16,384 at T1024 and T16,
and 8,192 at T16.

Size `--known-prefix-uma-budget-bytes` from the reservation ledger on an explicit budget
refusal. `live_bytes` already includes `file_mapping_bytes`. If starting from non-file live
bytes, add the file mapping once to recover `live_bytes`. The retained requirement is
`live_bytes + growth_bytes - verified_credit_bytes`. Add `temporary_bytes` for the setup
peak. The explicit cap must cover both, and host and GTT admission still apply. For example,
live bytes of 112,642,308,501 (including the 111,334,658,048-byte mapping) plus growth of
12,760,547,632 require 125,402,856,133 bytes before any verified credit or setup temporary
bytes. The older cap of `124889595904` can therefore fail. `128849018880` (120 GiB) is a
starting value for the pinned assets and example context. Automatic serving sizes its own
reservation, so leave the explicit budgets off for the automatic command.

The example uses `--http-batch 0` to serve one request at a time. The previous startup
measurement used `--http-batch 4`. On one 124 GiB Strix Halo node with the
111.3 GB UD-Q4_K_XL target and the distill-G sidecar at context 33,280, automatic T8192 built
four slots and printed `strix serve: listening` after 37 s. One chat request was verified
(34–94 s across the seven automatic and explicit-T starts). The slot count is a memory
admission result. Concurrent requests on the explicit-organization recipe still need device
qualification. Slots vary with context and MemAvailable/GTT, and excess requests wait in the
queue. See [batched decoding](#batched-decoding) for the slot, queue and connection limits.

With the `ORG` array above, the resolver preserves the recipe's decode arithmetic. If the
startup line says `automatic fp16 declined: decode-profile-not-dense-a8`, T8192 identifies
the tile only. The 17 flags satisfy the target-window checks. Forcing the fast prefill
profile also requires dense-A8 decode with the full v5 organization and the MTP prefill
exclusions. To select automatic FP16 with the pinned sidecar, omit the low-level `ORG`
flags and explicit tiling from the server command and let the server resolve both profiles.
Use context 8192 for the qualified decode geometry. The resolver requires
`--unqualified-context` to try that organization at context 33,280. Replay requires a
golden with the matching numerical profile pair and the same calibration rows. The
[engine reference](../../getting-started/engine-reference.md#command-line) lists the full v5
organization for an explicit dense-A8 command.

### Explicit dense-A8 calibration and batched serving

Use a HIP build with `STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON`. In the two
commands above, replace `"${ORG[@]}"` with the same `"${DENSE_A8[@]}"` array.
Regenerate the golden and use its new SHA. Keep the explicit T8192 flags on
the dump only. The serving command can use `--http-batch 4` to admit up to
four concurrent requests, subject to the available KV and workspace budget.
The dump and the server may report different `qwen.prefill_identity` values: governed
HTTP MTP keeps `hc_output_wmma`, `gdn_fp16_chunk` and the other
[governed MTP prefill exclusions](#default-prompt-prefill) off, while the
CLI dump keeps the prefill options it resolves. A native golden records the calibration
and decode rows that replay recomputes, not the prompt prefill options, so replay is
unaffected. Only YaRN goldens also pin the prompt prefill profile identity.

```bash
DENSE_A8=(--unqualified-context --optimization-profile auto
  --numerical-profile hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1
  --q51-slot-parallel-down --batched-moe-activation
  --wave8-q8-gdn-input --wave8-q8-gdn-output --wave8-q8-qsa-output
  --prefetch-q8-lm-head --wave8-q8-lm-head)
```

Inspect the serving command with `--print-effective-config`. When T8192 fits,
`serve_prefill_notice` shows its automatic admission and FP16 arithmetic.
`STRIX_SERVE_FP16_MTP=0` retains the T8192 schedule and the dense-A8 arithmetic
used for decode. Device throughput and admitted slot counts depend on memory
and the workload.

### Automatic T8192 scheduling measurements

The following measurements are for the scheduling comparison. The published check for the
explicit-organization recipe above covers startup and one chat response. The
[README results](../../../README.md#results) list one-client decode rates for the recorded
default HTTP route.

**Qualification limit (issue [#758](https://github.com/hyukudan/strix-halo-engine-lab/issues/758)):**
starting the server and selecting T8192 do not establish fast-prefill or concurrent-serving
qualification for an explicitly pinned MTP recipe. In the reported Arch/gfx1151 retest at
`d6a83ac8`, the automatic owner started, but reported `automatic fp16 declined:
decode-profile-not-dense-a8`; the measured prefill was 27.3 tok/s and decode 8.6 tok/s at
one client. The same report observed HTTP 500s with four simultaneous requests and a
process exit with two clients (`known-window shared expert was detached without its
combine`). These are reporter measurements, not a reproduction on the current tree.
Do not use the historical TTFT or slots results below as a guarantee for that recipe and
organization. Concurrent HTTP+MTP and the fast-prefill profile pairing remain unqualified
for the reported configuration until the issue's physical regression gates pass. The recipe's
pins include `--mtp-sidecar-logical-name`; keep that pin when constructing `MTP`.

GPU service, nesting and slots gates reported EXACT against sequential explicit T2048: complete
IDs and committed target state matched; service/nesting also checked prompt state, and slots
covered 1/2/4/8 clients. Every default startup selected automatic T8192. These gates do not
compare logits. Same binary, interleaved arms (ABBAAB), identical token IDs, automatic T8192
versus `STRIX_SERVE_PREFILL=0` with explicit T2048, one request at a time, three rounds per
arm: cold TTFT 21.95 versus 22.93 s at 17K (-4.3 %) and 11.08/11.11 versus 11.53/11.58 s for
two 8.5K prompts (-3.9 %, -4.0 %); every automatic arm was faster than every explicit arm.
With eight staggered 8.5K prompts queued: TTFT p50 65.3/65.4 versus 66.4/71.7 s, p95
100.0/99.8 versus 101.4/106.3 s, wave wall 103.8/103.6 versus 105.2/110.2 s; at four, TTFT p50
35.3/35.5 versus 34.4/34.7 s (within run-to-run spread). T8192 consumes capacity: admitted
slots were 29 versus 55 with the explicit T2048 configuration, a queueing tradeoff only above 29
concurrent requests. Pressure paths are covered by CPU tests. Keep receipts outside Git.
The exactness contract remains complete IDs/state at the same numerical identity, context
and frontier; FP16 prefill does not claim dense-A8 equality. Missing state diagnostics are not a pass.

For a cross-T reference, use the service gate's persisted sequential reference. Here `CMD` is
the executable, `PINNED_ARGS` is a shell array containing the same model, calibration IDs,
MTP assets/window budgets, numerical profile, context and optional cache host budget for every
run, with no HTTP or tiled-prefill flags. `OUT` must be outside the checkout. Use a long prompt
with multiple T8192 blocks plus a tail, and a distinct short prompt:

```bash
REF_PREFILL=(--known-prefix-window --known-prefix-full-rows --known-prefix-expert-union
  --known-window-router-rows --known-prefix-prefill-rows 2048
  --known-prefix-workspace-budget-bytes 8589934592
  --known-prefix-host-metadata-budget-bytes 1073741824
  --known-prefix-uma-budget-bytes 128849018880
  --known-prefix-host-headroom-bytes 4294967296)
python3 tests/batch_service_gpu_gate.py --arms alone \
  --short SHORT.ids --long LONG.ids --out "$OUT/t2048" -- \
  "$CMD" "${PINNED_ARGS[@]}" "${REF_PREFILL[@]}"
python3 tests/batch_service_gpu_gate.py --reference "$OUT/t2048/alone.json" \
  --short SHORT.ids --long LONG.ids --out "$OUT/default-service" --service-ms 1 -- \
  "$CMD" "${PINNED_ARGS[@]}"
python3 tests/batch_service_gpu_gate.py --scenario nest --reference "$OUT/t2048/alone.json" \
  --short SHORT.ids --long LONG.ids --out "$OUT/default-nest" -- \
  "$CMD" "${PINNED_ARGS[@]}"
python3 tests/http_slots_gpu_gate.py --prompt SHORT.ids --prompt LONG.ids \
  --out "$OUT/default-slots" --modes auto -- "$CMD" "${PINNED_ARGS[@]}"
```

Require startup to report automatic T8192 for the default arms; a smaller admitted tile is
fallback coverage, not a T8192 witness. Use enough
memory for the slots gate's mandatory lazy-growth witness. No logits equality claim follows
from these commands.

## Execution model

- One engine thread (the decoder's thread) runs requests one at a time in arrival order. HTTP
  connections run on their own threads; they exchange tokens with the engine through a ticket that
  the engine fills after every verify cycle. Streaming therefore delivers tokens per cycle (one to
  eight tokens).
- Each request starts from a fresh target state and session, a fresh predictor and no pending
  verify-window rows, so its output does not depend on earlier requests. With the prefix state cache
  the longest cached block boundary of its prompt is restored first; restored tokens are reported as
  `usage.prompt_tokens_details.cached_tokens` (`cache_read_input_tokens` on the Anthropic route).
- Generation stops at a stop token (`<|im_end|>`, `<|endoftext|>` and `--eos-token` if given), at the
  request budget, at the context capacity, at a stop string, or when the client disconnects (the
  engine stops after the current cycle).
- A failure inside the engine leaves the target state unknown: the failing request gets an error,
  `/health` answers 503 and the process stops with a non-zero exit status.
  Opportunistic prefix capture is read-only: a checkpoint that cannot fit is a
  `budget_skips` miss. Only a typed pinned-allocation failure (including allocator
  `std::bad_alloc`) with a successful capture-stream drain drops partial buffers
  and increments `capture_failures` without failing the request. Destinations stay
  in a process-lifetime quarantine if completion or the drain returns an error.
  Quarantined owners are never freed; one line records static count/byte totals
  before the error propagates and the engine fail-stops. Successful drains release
  partial buffers normally. Restore source leases use the same contract. Every HIP
  fence, copy, completion or drain error propagates, including OOM. Baseline explicit-cache capture and explicit
  session checkpoint operations retain their original failure contracts.
- The single runner defaults to `reject` for sampled requests (HTTP 400). With explicit
  `--http-sampling greedy` it decodes greedily and reports the downgrade in `strix.note`.

Qwen takes each non-null filter from the request, with built-in defaults `top_k: 0`, `top_p: 1` and
`min_p: 0`. An omitted or null temperature resolves to 1 when a filter is active after conversion to float,
and to 0 otherwise. The Qwen startup parser refuses the retired server-only defaults.
Temperature, top-p and min-p must be finite numbers in their advertised ranges, even during greedy decoding.
Top-k must be a non-negative integer in uint32 range. Seed must be an integer in [0, 2^63); strings,
fractions and negative seeds are refused with a 400 naming the field before submission.
At temperature 0, filters do not change greedy argmax; non-neutral filters are accepted with the note
`filters ignored at temperature 0 (greedy)`. Positive temperature on a greedy-only engine retains the
configured downgrade or rejection policy.

A sampled request without a seed uses seed 0, which the policy receipt echoes. Greedy receipts omit the seed.

## Batched decoding

Without `--http-batch` the server is batched with as many request slots as memory admits (AUTO). The batched
route needs prefix windows, the draft chain and window rows `{2,4,8}`; when they are missing, or a single-only
feature is set (state import, copy windows), AUTO serves one request at a time and says why on startup.
`--http-batch N` caps the slots at N (an explicit N with incompatible options is an error) and `--http-batch 0`
selects the one-at-a-time route. AUTO keeps the numerical profile and MTP assets. Sampling policy is
selected from the arguments before measuring capacity: AUTO without `--http-batch` resolves `reject` at every
slot count and keeps its measured single/cohort choice. A fixed cohort (`--http-batch N` or `--deploy`) samples;
if its launch would fall back to the single runner, startup refuses it. A cap of 1 selects the one-slot cohort.

On Qwen4 with native Q8_0 and the native MTP bundle, `STRIX_QWEN_DECODE_IU4=1` explicitly
selects the same load-time dense decode copies on the CLI and the shared text HTTP cohort.
GDN, indexed attention and shared-expert projections use their per-member IU4 forms in
cohorts. Automatic batched serving selects native weights for this lever. Check the
admission in `--print-effective-config` and the copy census at load. Native cohort
qualification is pending.

With the explicit TURBO setting `STRIX_QWEN_HEAD_Q4=1`, decode head batches read the
loaded Q4 copy in pieces of up to eight rows, including greedy batches.

- Sizing: every automatic T candidate reserves the compiled primary/tail arenas once, plus each native
  owner's separate PLE staging, projections, gates, convolution snapshot, hashes, deferred GDN banks
  and fixed/retained-variant routed CSR payloads.
  Host, GTT and UMA checks include one runnable bridge's geometry, verified assets, cache budget and shared
  batch-certificate staging (an explicit staging cap takes precedence), while retaining headroom
  (`--known-prefix-host-headroom-bytes`, 4 GiB unless set). A failed minimum retries a smaller T before
  allocation. Runtime uses the same staging policy and reserves independent prefill-owner buffers for
  additional slots over the shared arenas. Lazy growth uses fresh observations after shared
  bridge residency, reserving fixed headroom and only outstanding cache/staging payloads;
  it does not charge the shared setup peak again. It probes one extra slot when at least two fit and uses the
  larger of the static estimate and observed MemAvailable/GTT deltas. MTP budget ceilings remain bounds,
  not simultaneous allocations. Startup prints `http slots N (auto: limited by ...)` or `(cap C: ...)`;
  there is no fixed slot ceiling.
- Startup builds `min(N, STRIX_HTTP_EAGER_SLOTS)` slots (default 4; `0` builds all N). The rest are built one at
  a time between engine steps as soon as every built slot is busy (`STRIX_HTTP_SPARE_SLOTS=0`: only once work is
  queued), so a request arriving during a long prompt finds a free slot, through the same code as the eager ones,
  after re-checking memory (growth stops for the server, with a notice, when a slot no longer fits).
  A build takes 1.4-2.9 s (measured) and delays that step: it is the longest decode gap of a server that grows;
  `STRIX_HTTP_EAGER_SLOTS` trades startup time for fewer builds under load.
- With `--http-slot-build admission`, requests can fill available slots during decode when the waiting work fits.
  If waiting demand exceeds available slots and more slots can be built, the current cohort finishes before
  construction starts. New requests may wait longer for their first token. Each construction still uses the
  memory check and the same slot initializer. This policy requires the cohort route.
- Requests beyond the built slots wait in the queue and are never rejected for busy slots: responses carry
  `X-Strix-Http-Slots` (capacity) and `X-Strix-Queue-Position` (waiting jobs ahead at submission), the final
  `strix` receipt `queue_ms`. The queue and connection limits default to 65536 / 4096.
- Measured (one node, dense serving numerics, T8192, 2026-10-27): AUTO resolved 25 slots (limited by GTT),
  started with 4 and grew to 12 under 16 clients; every response equalled the `--http-batch 0` response in
  full token IDs and every committed target-state component.

Each admitted slot owns what a single request owns: target state and session, launch
plan, PLE backend and prefetch state, tiled prefill backends (the prefill arenas are shared; one prompt runs at a
time), prefix state cache view (over the shared store), predictor, target producer and its 2/4/8 window owners on one
window stream shared by all slots. The calibration replay runs once.

- Between decode cycles the engine thread takes queued requests into free slots. A joining request starts exactly
  like a request of the one-at-a-time route: fresh state and session, fresh predictor, its prompt through the tiled
  prefill, its first token from the prompt's last row.
- Its prompt advances one unit at a time (a T-row block, a tail block or 16 serial rows) between the decode cycles of
  the other requests, so that a long prompt does not stop them: one prompt unit, then one decode cycle.
  `STRIX_BATCH_PROMPT_SHARE=X` gives the decode cycles at least X times the time of the prompt units (more decode
  progress while prompts wait, later full cohorts); `STRIX_BATCH_INTERLEAVE=0` runs each prompt whole at admission.
- Long prompts do not stop the other requests inside a block either. Native T-row blocks (and prompt groups)
  run on a prefill worker thread that can pause at a completed layer: then the engine thread runs one decode
  round of the decoding requests (cohort cycle as usual) and the block continues with the same T, kernels and
  rows. A round starts when `STRIX_BATCH_SERVICE_MS` (default 250, `0` = off) of completed GPU prefill time, or of
  wall time since the last decode round, has passed; `STRIX_BATCH_SERVICE_LOOKAHEAD` (default 2) bounds how many layers the host
  enqueues ahead of the GPU. The prefill stream is drained before the round and the decode streams before the
  block resumes; nothing else (admission, prompt finishing, cache publication) runs inside a pause.
- Short prompts first: between prompt units a prompt with at most `STRIX_BATCH_SHORT_FIRST_ROWS` (default 2048,
  `0` = oldest first) rows left runs before longer ones.
- Nested admission: at a pause, also on an otherwise idle server, a queued or waiting request with at most
  `STRIX_BATCH_NEST_ROWS` (default 2048, `0` = off) uncached rows is prefilled completely on the engine thread
  through its usual 1024/256/64/16 tail units, which use their own arenas (never the paused block's), with
  decode rounds between its units; it then decodes with the others and the long block resumes. One nested
  prompt per pause; T8192 with the default tails and the dense-A8 prefill only (other routes decline, counted
  in `nest_skip_reasons`).
- Join rule (`include/strix/serve/prompt_join.hpp`, `STRIX_BATCH_NEST_RATIO`, default 4, `0` = always nest): a
  request is nested only when its uncached rows are at most 1/ratio of the paused unit's rows (a short prompt
  behind a long block). A larger one waits for the unit boundary, where its blocks join the other prompts' next
  blocks in one segmented prefill ([prompt groups](../prefill/prompt-batch.md)); it is counted under
  `nest_skip_reasons.group`. Nesting every arrival made a burst a serial stack of whole prompts, each alone, with
  the paused prompt waiting for all of them. Scheduling only: a prompt's units, rows and bits are those of a solo
  run under either choice.
- Cancellation (`STRIX_BATCH_CANCEL_POINTS`, default 1) is observed at those layer boundaries: the request's
  partial block is discarded (nothing is published to the prefix cache), the shared prefill storage is reset
  and the slot starts fresh. Groups and window cohorts finish their unit first.
- `STRIX_BATCH_SERVICE_MS=0 STRIX_BATCH_CANCEL_POINTS=0 STRIX_BATCH_NEST_ROWS=0` runs the previous synchronous
  path (no worker). Receipts (`batch_service`, per request and in the shutdown batch line): `service_rounds`,
  `service_ms_suspended`, `max_bundle_gpu_ms`, `nested_admits`, `nested_rows`, `nested_ms`, `nest_skip_reasons`,
  `cancel_points_cancelled`.
- Exactness: every request's generated IDs and committed target state are bitwise those of the request alone,
  with or without pauses, nesting and cancellation of other requests. Only the MTP predictor's own rows can
  differ with concurrency (draft batching), as before; they never decide a token.
- Measured (3 decoding streams, a 32K prompt, two 1192-token arrivals, default command without `--http-batch`,
  2026-10-27): decode gap p90 during the 32K prefill 14.3 s -> 0.54 s, short-request first token 42-52 s -> 2.3-3.8 s
  (both nested), 32K prompt first token 53.1 -> 63.5 s (the time given to the other requests), identical token IDs;
  the longest gap left (5.6 s) is the spare slot build when the 32K prompt took the last built slot. With 6 slots
  built at startup the longest gap was 2.8 s (12.3 s without these features).
- A cycle decodes every request past its prompt: with two or more it is a cohort cycle (cohort windows, D-039: each
  request drafts up to 8 / requests rows, at least 2, and requests are packed into 4- and 8-row windows whose
  weight-reading steps run once for all rows), with one the ordinary cycle. With five to eight requests,
  `STRIX_COHORT_ROWS=16 STRIX_COHORT_WIDE=all` runs the cycle as one group of up to 16 rows whose GDN/QSA
  projections, LM head and expert union run once for all rows (D-052,
  [multi-request cohort](../scheduling/multi-request-cohort.md#global-row-budget-and-wide-steps)).
  The experimental `STRIX_MTP_BATCH_JOINT=1` replaces that fixed per-request cap
  with a joint cost-based choice and supports shared dense steps through 32
  rows; see [joint serving windows](../scheduling/joint-serving-windows.md). It is off by default.
- A request leaves its slot when it ends (stop token, budget, context, stop string, disconnect), without stopping the
  others; its slot is free for the next queued request.
- Greedy requests return exactly the tokens they return alone (and on the one-at-a-time route): every request keeps
  its own state and arithmetic, and the shared steps compute each row as the request's own window would.
- `--http-sampling sample`: a request with `temperature > 0` samples with its own policy (`temperature`, `top_k`,
  `top_p`, `min_p`) and `seed` (0 when absent). Coupled acceptance uses the plain draw on drafted rows.
  Matching target distributions therefore give matching tokens across draft schedules. See the route
  qualification scope in [sampled-decoding.md](../decode/sampled-decoding.md).
- Statistics per request are those of the one-at-a-time route; `prefill_ms` runs from admission to the first
  token (it includes the decode cycles interleaved with the prompt), `queue_ms` from submission to admission.
  The receipt at shutdown is `"mode":"native-mtp-batch"` with slot, step and cohort window counts.

## Endpoints

| Method and path | Purpose |
|---|---|
| `POST /v1/chat/completions` | chat; `stream` with server-sent events |
| `POST /v1/completions` | raw prompt (text or token IDs); `stream` supported |
| `POST /v1/messages` | Anthropic-compatible messages; `stream` with typed events |
| `POST /v1/responses` | OpenAI Responses format, stateless; `stream` with typed events |
| `GET /v1/models` | the served model (with `capabilities_id`) |
| `GET /v1/capabilities` | what this server executes: endpoints, sampling policy and modes, stream features, unavailable features |
| `GET /v1/effective-config` | authenticated `strix.effective_config` JSON combining `strix::envcfg::registered()` (`env`) and `strix::levers::published()` (`levers`) |
| `POST /tokenize`, `POST /detokenize` | `{"text"}` ↔ `{"tokens"}` with the model tokenizer |
| `GET /health`, `GET /v1/health` | Qwen [service health record](../../operations/service-health.md), with build/assets, resolved settings and backend evidence; `STRIX_SERVE_HEALTH_RECORD=0` restores the legacy body (including `capabilities_id` when enabled). Failed/draining: 503 |
| `GET /metrics` | Prometheus text: request counters, token counters, queue depth, busy time |
| `GET /api/status` | JSON snapshot (`"schema":"strix-serve-status-v1"`): state, queue, totals, recent requests |
| `GET /dashboard`, `GET /dashboard/bench.js` | built-in status UI and lazy-loaded **Benchmark** tab for [`strix-bench-web`](../../benchmarking/bench-web.md) |

`/health`, `/metrics`, `/api/status`, `/dashboard` and `/dashboard/bench.js` do not require the API key. `GET /v1/effective-config` requires the API key when `--http-api-key-file` is set.

### Remote planner

`call_remote_planner()` (`include/strix/serve/remote_planner.hpp`, `src/serve/remote_planner.cpp`) sends OpenAI-compatible `/v1/chat/completions` POST requests through the in-process HTTP/1.1 client (`src/serve/http_client.cpp`) without spawning a `curl` subprocess. The built-in transport supports `http://` endpoints directly; `https://` endpoints are refused unless the caller supplies a custom `HttpPostFn`.

### Chat requests

- `messages` with roles `system`, `developer`, `user`, `assistant` and `tool`; string content or text
  parts. Images and video are rejected.
- `tools` (function tools) are rendered into the system turn the way the model was trained; assistant
  tool calls in the history are rendered from `tool_calls` (string or object `arguments`).
- Thinking: on by default (the template default). `chat_template_kwargs.enable_thinking: false`
  (or top-level `enable_thinking: false`) disables it. The DeepSeek V4.1 server (`strix-deepseek41-serve`) is the
  exception: a request that sets neither `enable_thinking` nor Messages `thinking.type` runs in chat (non-thinking)
  mode unless the server runs with `--default-thinking on` (`off` is the default).
  Request `enable_thinking` (including `chat_template_kwargs`) or Messages `thinking.type`
  overrides this default; `reasoning_effort: "none"` also disables thinking.
  `GET /v1/capabilities` reports `default_thinking`. `reasoning_effort` (`low`, `medium`, `high`, `xhigh`) and `preserve_thinking` are passed
  to the template.
- The reply is split into `reasoning_content` (the thinking block), `content` and `tool_calls`.
  Parameter values of a tool call are typed by the tool's JSON schema (strings stay strings, other
  types are parsed as JSON); `finish_reason` is `tool_calls` when the reply contains calls.
- `tool_choice: "none"` (Anthropic: `{"type":"none"}`) renders no tool definitions and returns no tool call, on
  Chat Completions, Responses and Messages alike. Earlier calls and their results stay in the prompt. When the
  history holds a tool call or a tool result, a closing instruction ("Tools are disabled for this reply. ...") is
  appended to the last user message, or added as a user message after a closing tool result, so the model does not
  imitate the earlier calls. A call the model still emits is withheld: the reply keeps the text before it and ends
  with `[tool call to <name> withheld: tool_choice is "none"]` (streamed as a final text delta), with finish reason
  `stop` / `end_turn` and no call item. Requests without `tool_choice: "none"` are not affected.
- Other fields: `max_tokens` / `max_completion_tokens`, `stop` (string or list), `stream`,
  `stream_options.include_usage`, `n` (only 1), `temperature`, `top_p`, `top_k`, `seed`.
- Generation fields the server does not execute yet are refused with a 400 naming the field, on every route:
  `response_format` other than text / `json_object` / `json_schema` ([constrained output](#constrained-json-output)), `parallel_tool_calls: false`, `required` or named
  `tool_choice` (Anthropic: `any` / `tool`, `disable_parallel_tool_use: true`), `strict` tools, legacy `functions` /
  `function_call`, `ignore_eos`, `min_tokens`, `stop_token_ids`, `guided_json` / `guided_regex` / `guided_choice` / `guided_grammar`; on completions also `n` / `best_of` other than 1, a `suffix`; on
  messages `thinking.type` other than `enabled` / `disabled` and non-null `output_config` members. Neutral values are accepted.
  Enabled `thinking.budget_tokens` is accepted and stated in `strix.note` as not enforced, unless the server runs
  with `--http-anthropic-thinking-budget enforce`, which maps it to `thinking-budget-v1` ([thinking budget](#thinking-budget)).
  Check `GET /v1/capabilities` for the executing route's [logprobs and logit transforms](#logprobs-and-logit-transforms).
  An unsupported active policy returns HTTP 400 with the field name.

Streaming sends `reasoning_content` and `content` deltas as they are decoded (holding back only
bytes that may belong to a stop string, a `</think>` or `<tool_call>` marker, an incomplete UTF-8
sequence or trailing whitespace), tool calls when they are complete, a final chunk with
`finish_reason`, optionally a usage chunk, and `data: [DONE]`.
Named-session capture admission runs before streaming headers: a refused budget
returns the same HTTP 507 JSON error with code `session_budget` as a non-streaming
request. If capture admission fails later, completions and chat send one
`data: {"error":{"type":"server_error","message":"...","status":507,"code":"session_budget"}}`
event and close without a final finish reason or `[DONE]`. Messages sends
`event: error` with `{"type":"error","error":{"type":"api_error","message":"...","status":507,"code":"session_budget"}}`
and closes without `message_delta` or `message_stop`. These errors affect only the
request; the server continues serving.

#### Early tool-call delivery

`STRIX_SERVE_TOOL_DELTAS=1` opts direct `POST /v1/chat/completions` streams into earlier
tool events. Set `0` or omit the switch to keep final delivery. Restart the service between
settings. The switch changes only the timing and grouping of events. It uses the built-in
`<tool_call>` parser, a nonempty tool list and the standard chat envelope. Custom parsers,
family-supplied output, translated requests, selection specifications, disabled tools and
other API routes retain their usual contracts.

Collect `delta.tool_calls` by `index`. The first part carries `id`, `type` and the function
name. Concatenate `function.arguments` at that index. If the name arrives first, the argument
string starts empty. Argument values are sent once the call closes, or from the final parse
for a cut frame. A later parameter with the same key can replace the earlier value before
closure. The stream checks delivered names and argument bytes against the final parse. A
disagreement fails the stream. Wait for successful completion and validate the arguments
before using a call. A name alone, truncation or a failed response cannot authorize an action.

When requested, `GET /v1/capabilities` reports `chat_tool_deltas.eligible`. A participating
stream with receipts enabled reports `tool-frame-deltas@1`, `early_names`,
`closed_before_finish` and `calls` in the final `strix.chat_tool_deltas` object.
Compare time to first function name and first closed call separately from generation speed.

### Thinking budget

`thinking-budget-v1` is an explicit, token-changing selection policy. Chat and Responses requests opt in with:

```json
"strix": {
  "thinking_policy": "thinking-budget-v1",
  "max_thinking_tokens": 2048,
  "answer_room_tokens": 1024
}
```

Thinking must be enabled. With effective output budget `B`, answer reservation `R`, and closure length `C`,
reasoning may commit at most `min(max_thinking_tokens, B - R - C)` tokens before forced closure starts.
`max_thinking_tokens` must be a positive integer. Optional `answer_room_tokens` is a nonnegative integer;
omitted, the answer gets what remains (`R = B - max_thinking_tokens - C`), and a budget that leaves no answer
room (`max_thinking_tokens + C >= B`) returns 400. Explicit reservations with `R + C > B` return 400 before submission. A zero remaining reasoning allowance closes immediately.
Unknown policies and unavailable execution return 400. Without these fields, generation is unchanged.

The executing Qwen route uses the shared host selector on its resolved selection route. It resolves
`</think>` from the loaded tokenizer, then encodes the template's following two newlines. Forced IDs become
the actual target frontier, pass through target execution, and consume output/context capacity. They carry
`forced_control` provenance in selection. Forced IDs enter the penalty history and consume token positions
without a sampler draw. Positive temperature requires `sampling.sampled_thinking_budget` in
`/v1/capabilities`. Nonempty stop strings and active tools are refused. On a route that supports JSON output,
the answer constraint starts only after the entire forced closure. Natural closure before the limit needs no
injection. EOS during reasoning remains incomplete with reason `reasoning_eos`.

Every policy response includes `strix.thinking` with `policy`, requested `max_thinking_tokens`, resolved
`answer_room_tokens`, `closure` (`natural` or `forced`), committed `reasoning_tokens`, and `forced_ids`.
`status` and an optional `reason` distinguish incomplete output. Stream terminal metadata includes these fields
even with `--http-stream-receipts off`. Reasoning and answer split on the committed end-thinking token ID.
The DeepSeek V4.1 cohort binds this policy for greedy and sampled requests.
Its closure consists of the end-thinking control alone. Messages budgets are
enforced on that route. With the named policy and no explicit cap, the effort
budget reserves answer space. The template and both budget paths use
`none` (thinking disabled), `minimal` (25), `low` (50), `medium` (62),
`high` and `xhigh` (75), `max` (100), or integers 1 through 100.
Nominal limits are 1536 through level 30, 3072 through 55, 8192 through 80
and 24576 above 80, bounded by the request's remaining room.

The separate `thinking_loop_guard` capability describes the token-changing
`think-loop-guard-v2` policy. DeepSeek pair FAST and TURBO apply it during
thinking, including at temperature zero. EXACT and baseline leave it off.
Set `STRIX_THINK_LOOP_GUARD_V3=1` before startup to opt into
`think-loop-guard-v3` on eligible routes (default 0). It matches spans across
punctuation outside code fences and adds the `paragraph_loop` closure reason.
After closure it penalizes spans with two prior matching continuations for
1024 tokens, renewing that window on a hit. Later loops go unchecked after expiry.
Set `strix.think_loop_guard` to `"off"` to disable the guard for one request.
Explicit hard budgets remain independent. Penalties and bias precede the
guard. The terminal `strix.closure_reason` reports `natural`, `budget`,
`exact_loop`, `ngram_loop`, `recheck_plateau`, or `off` when no closure was observed.

During thinking, line-initial verification phrases start a re-check episode.
A new number, variable or identifier resets the streak. At three consecutive
low-novelty episodes the guard boosts only the end-thinking token at sentence
breaks. The next episode doubles the boost and the fifth forces closure.
Fenced code suspends this detector. Set `strix.recheck_threshold` to an integer
from 2 through 100 to change the starting count, or 0 to disable the detector.
The RTX replica admits FAST chats whose effective prompt ends with the
opening control. Ordinary guarded chats use the plain target sampler.
Guarded session turns use single target rows while thinking, maintain
drafter state, then resume the session's configured window after closure.
Qualification and raw dump requests keep their reference route.
This lexical heuristic has host test coverage. Task accuracy and device
performance remain unqualified.

`GET /v1/capabilities` advertises `thinking_budget` and `thinking_budget_policy` only for an executing route.

For `/v1/messages`, `thinking: {"type":"enabled","budget_tokens":2048}` selects the same policy and default
answer reservation when the server runs with `--http-anthropic-thinking-budget enforce`; the response states the
executed policy. By default (`note`) the budget is accepted, the request keeps speculative decoding and `strix.note`
states that the budget is not enforced. Enforcing it uses the resolved host selection route. `--http-thinking-budget off` disables explicit policy requests. Other engines retain that note
until they integrate the executing selection adapter.

CPU contract tests cover the production selection adapter and HTTP translation. Native GPU token/state,
first-token/cache routes, mixed-slot isolation, and complete-workload qualification remain separate gates;
compilation and CPU results do not establish those gates.

### Anthropic-compatible messages

`system` (string or text blocks), `messages` with text, `tool_use` and `tool_result` blocks, `tools`
with `input_schema`, `thinking` (`{"type":"enabled"}` or `{"type":"disabled"}`), `stop_sequences`,
`max_tokens`. The reply has `thinking`, `text` and `tool_use` blocks and `stop_reason`
`end_turn`, `max_tokens`, `stop_sequence` or `tool_use`. Streaming emits `message_start`,
`content_block_start`, `content_block_delta` (`thinking_delta`, `text_delta`, `input_json_delta`),
`content_block_stop`, `message_delta` and `message_stop`.

### Ollama-compatible routes

`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps` and `/api/version` run on the same chat and
completions handlers (same prompt IDs, tokens, admission and counters as the equivalent OpenAI request), with NDJSON
streaming and `{"error": ...}` bodies. See [ollama-api.md](ollama-api.md).

### Responses (stateless)

`POST /v1/responses` is translated onto the chat route: `instructions` becomes the leading system message, `input`
(a string or items) becomes the messages, function tools and `tool_choice` `auto`/`none` map to their chat forms,
`reasoning.effort` to `reasoning_effort`, `max_output_tokens` to `max_tokens`. Message items take `input_text` /
`output_text` parts; `function_call` items (their `arguments` string kept as given) join the preceding assistant turn,
`function_call_output` items become tool messages matched by `call_id`, and plaintext `reasoning` items are attached
to the following assistant message. The prompt token IDs equal those of the equivalent chat request (tested), so a
Responses request generates the same tokens as its chat form.

The route keeps no state: `previous_response_id`, `store: true`, `conversation` and `background` are refused with
400, as are features the server does not execute yet: `text.format` other than text / `json_object` / `json_schema`, `text.verbosity` other than
`medium`, `strict: true` tools, `required` or named `tool_choice`, non-function tools, image or file input,
encrypted-only reasoning, reasoning summaries, `include`, `truncation` other than `disabled`, `max_tool_calls`,
unknown or duplicate `call_id`s; the 400 names the field. A `null` member counts as absent. The reply is a response
object with `reasoning`, `message` and `function_call` output items, `status` `completed` or `incomplete`
(`max_output_tokens`, or `unfinished_tool_call` when a stop string or the end of generation cut a tool call; such a
call has `status: incomplete`), usage and `strix`. As on the chat route, text from a `<tool_call>` marker on is
treated as tool framing, also when the model writes the marker literally. Streaming sends typed events (`event:` line + JSON with the same `type`
and an increasing `sequence_number`): `response.created`, `response.in_progress`, `response.output_item.added`,
`response.content_part.added`, `response.reasoning_text.delta`/`.done`, `response.output_text.delta`/`.done`,
`response.function_call_arguments.delta`/`.done`, `response.content_part.done`, `response.output_item.done`, and
exactly one of `response.completed`, `response.incomplete`, `response.failed`. There is no `[DONE]`.

### Logprobs and logit transforms

Qwen chat, completions and Responses execute these greedy-only policies on the same
resolved host selection route as constrained JSON and thinking budgets. Other slots retain their
selected routes. Effective temperature greater than zero is refused with 400 on these Qwen routes.
The two Qwen feature switches above default to on. Disabling a feature refuses requests requiring it.

Chat accepts `logprobs:true` and integer `top_logprobs` in [0,20]. Completions accepts
integer `logprobs` in [0,5], including zero to request the chosen-token score only.
Responses accepts `top_logprobs` in [0,20] and
`include:["message.output_text.logprobs"]`. A positive `top_logprobs` also requests
scores. Scores include the first selected token from the terminal prompt row and do
not change selection. They are temperature-one log-softmax over the eligible final
selection row, after transforms and any JSON mask. Top entries sort by descending
logprob, then ascending token ID. `strix.scoring` reports
`basis:"target-row-log-softmax"`, `transform` (`none` or `logit-transform-v1`) and
`constrained`. These scores describe that row, not the unmasked model distribution.

Chat emits `choices[].logprobs.content` records with `token`, `logprob`, `bytes` and
`top_logprobs`. Token text uses lossy UTF-8; bytes preserve the model token bytes.
Completions emits `tokens`, `token_logprobs`, `top_logprobs` and `text_offset`.
Responses emits `output_text.logprobs` and `response.output_text.delta.logprobs`.
Streams carry the same scores as non-stream replies. Thinking-budget forced control
records have `logprob:null`, an empty top list and `forced_control:true`; no model
likelihood is invented for them.

Non-neutral transforms are explicit token-changing request opt-ins. The order is:

1. For IDs seen in the prompt or committed reply, apply `repetition_penalty` rho to the raw logit:
   positive logits become z/rho; zero and negative logits become z*rho.
2. Subtract `presence_penalty` once for each ID seen in the committed reply.
3. Subtract `frequency_penalty` times that ID's committed reply count.
4. Add each `logit_bias` value, then apply any JSON mask and greedy selection.

Presence and frequency accept [-2,2], repetition accepts [0.1,10], and bias accepts
at most 1024 canonical decimal vocabulary token-ID string keys with values in [-100,100]. Reply counts
include reasoning and forced controls and advance only when the selected token
commits. Transform arithmetic is applied to the target float row. Responses label
sampling `greedy-logit-transform-v1`, set `unconstrained_greedy_equal:false` and report `strix.transform` with `presence`,
`frequency`, `repetition` and `bias_entries`. This identity does not claim exact
untransformed greedy output. Neutral values (0, 0, 1, empty bias) without a scoring
request retain the ordinary route. JSON constraints compose as transform, mask,
greedy; scoring uses the resulting eligible row.

The DeepSeek V4.1 pair's text cohort route binds the shared final-logit reader.
Both ranks gather the requested vocabulary row in the same order. Grouped and
stepped prompts, resumed prompts, and prompts served alongside decode keep
their own first-token scores. A plain greedy lane keeps split-head selection.
The native compatibility route still refuses active penalties and bias.
Neither pair route exposes HTTP logprobs through this binding.

A cohort session whose backend reads final logits executes penalties and `logit_bias`
through the shared row selection. Routes that bind thinking budgets can combine
them with these transforms. JSON programs and scores require their own binding.
The lowest-ID maximum
at temperature 0 or the request's `sampling-v1` draw at the absolute token position
decides each transformed row. A backend exposing every verified score row can
check MTP and context proposals in order. Each row sees the earlier accepted IDs
in the window. Selection stops at the first mismatch, stop token or output limit.
Only a committed prefix updates the reply counts and sampler statistics. The last
selected ID becomes the next input, including a replacement on rejection.

The session advertises `penalties`, `logit_bias` and sampled transforms in
`/v1/capabilities`. The terminal verdict reports `execution:"mtp-host"` when
draft rows were verified and `execution:"serial-host"` otherwise. A backend with
only final logits runs one row per step. A backend without final logits refuses
the fields by name. For a prompt with media rows, the transform's prompt history
holds the real vocabulary token of each row at that row's position, so the
repetition penalty reads vocabulary IDs only and a sampled draw keeps the absolute
position of the expanded prompt. The dense HIP server stops on the tokenizer EOS and on the
chat template's turn-end tokens `<|im_end|>` and `<|endoftext|>` when the
vocabulary holds them, on every route.

Inkling 2 chat replies keep the model's text and thinking frames in emission
order, including when a stop string leaves bytes buffered at a frame boundary.
Generated user, system and tool messages are suppressed. Bare text remains
assistant content. The reusable parser publishes a tool call only when the
frame header and JSON body name the same declared tool. The Mini server
continues to reject tool requests.

CPU tests cover these contracts. Native GPU qualification still needs complete IDs,
first-token route coverage, logits/state digests, mixed-slot isolation and workload
cost measurements for the executing model/profile; a compile check is not that gate.

### Constrained JSON output

`response_format` (chat) or `text.format` (Responses) set to `{"type":"json_object"}` or to a JSON schema
(`{"type":"json_schema","json_schema":{"name","schema","strict"}}` in chat, `{"type":"json_schema","name","schema","strict"}`
in Responses) makes the answer a JSON value that the token selection itself keeps valid: at every answer position the
server picks the highest-logit token among those whose bytes keep the output a valid prefix (lowest id on ties), and
end of sequence only once the value is complete. Thinking, when on, runs unconstrained until the end-of-thinking token;
the constraint applies to the answer after it. The answer bytes are returned exactly (no tool parsing, no trimming).

The schema language is `strix-json-schema-v1`: `type` (also type arrays), `properties`, `required`, boolean
`additionalProperties`, `items`, `minItems` / `maxItems`, `minLength` / `maxLength` (Unicode scalars), `enum`, `const`,
`anyOf`, local acyclic `$defs` / `$ref`, and the annotations `title`, `description`, `$comment`. Any other keyword
(`minimum`, `pattern`, `format`, `oneOf`, ...) is refused with a 400 whose `param` is the keyword's full path (for
example `text.format.schema.properties.age.minimum`) and `code` `unsupported_schema_keyword`; `strict: false` does not
turn the refusal into silent ignoring. Output follows a documented generation language (standard JSON with at most two
whitespace characters between tokens, no duplicate keys, integers without fraction or exponent, `enum` / `const` in
their compact spelling). Compilation is bounded (schema size, nodes, depth, properties, enum values, work, memory);
limits are listed in `GET /v1/capabilities` under `constraints`.

Constraints run greedy only with host target selection on the resolved route described below. Constraints are refused with stop strings, with effective sampling
(`temperature > 0` on a sampling server) and with a non-empty tool offering. Every constrained response carries
`strix.constraint` (also with stream receipts off): `identity` (`json-object` or `strix-json-schema-v1`), `selection`,
`execution`, `phase`, `status` (`complete`, `incomplete`, `failed`), `accepting` and `reason` (`max_output_tokens`,
`context`, `reasoning_eos`, `cancelled`, `constraint_failure`, `execution_failure`). A reply cut by the budget is
reported incomplete, never repaired; Responses then has `status: incomplete`. `host_profile` reports the host
selection cost of the request (wall time, informational, differs between runs): `known_rows` selected
argmax-first (below), `rows` / `select_ms` selected on the full row (transforms, argmax, scores),
`mask_ms` building constraint masks and, on `mtp-host`, `window_rows` / `window_row_ms` for whole window
rows (logits readback and selection). Rows of rejected window suffixes are included.

### Policy selection routes

`--http-selection-mtp on` (default) admits `mtp-host` for closed R2/R4/R8
serial-derived owners whose per-row arithmetic preserves the complete serial target
FP32 logits and state. Both prefix commit and checkpoint/restore owners use this
admission. Tiled owners, GSQ owners, the legacy all-Q8 staged GDN pair, unknown
recipes and window-only inject/normalization or combine folds are excluded here.
These conservative exclusions fall back before drafting. The existing prefix gate
compares full-logit digests and committed state, including rejection depths and
owner changes; matching argmax IDs alone is insufficient.

Argmax-first selection (`--http-selection-fast on`, default) applies on every route. Masked greedy
picks the lowest-ID maximum over admitted IDs, so when a row's unmasked lowest-ID maximum is admitted
it is the masked result: the row needs only a membership check of that one token against the
constraint cursor (EOS only at a complete value, never the end-of-thinking ID), not the full mask
walk. On `mtp-host` the maximum comes from the window's GPU reduction (same finite first-max rule, both
zeros equal), so such rows also skip the logits readback and finite scan; on `serial-host` and serial
replays the host computes it from the row it read. Forced closure and reasoning-phase rows use it
directly. Rows with a nonfinite logit or a refused maximum, and requests with scores or transforms, are
selected on the full row; token IDs are identical either way. One difference to `--http-selection-fast
off` (every row walks the full mask): a full walk can stop a request on a mask-walk evaluation limit
reached by another token, which a membership check does not walk; all routes of one setting behave the same.

Ranked membership extends argmax-first to rows whose maximum is refused. Masked greedy is the first
admitted token in the order "logit descending, lowest ID among equals", so the row checks the next-best
logits in that order with the same one-token membership test and takes the first admitted one; no mask is
walked. It is opt-in: `STRIX_CONSTRAINT_RANKED=N` sets how many next-best logits are checked (a decimal
number in 0..4096; default 0 = off, the row walks the mask); a row whose N next-best tokens are all
refused walks the full mask as before. It applies where argmax-first applies (finite row, answer phase,
no scores or transforms). Token IDs equal those of the mask walk wherever the walk completes. It is off
by default because refusals are not equal: with argmax-first alone a row whose maximum is refused walks
the full mask, and that walk stops the request when any token reaches a schema evaluation limit; ranked
membership only checks the tokens it tries, so such a request continues with the first admitted one.
Schemas whose walks stay inside their evaluation limits (the usual case) select the same tokens either
way. A full mask walk visits the whole token trie, which in a permissive state (inside a string) costs
far more than a decode step, so on such schemas the setting keeps output at plain decode speed. The
profile reports these rows as `ranked_rows`.

Both settings are read through the shared environment registry: unset or empty means the default, a
`STRIX_CONSTRAINT_RANKED` value that is not a whole decimal number in range stops the server at startup
with an error naming the variable, and the resolved values are recorded with the other switches of the run.

Schema programs are shared between requests (`ConstraintProgramCache`, default on;
`STRIX_CONSTRAINT_PROGRAM_CACHE=0` compiles per request as before). A compiled program is immutable and
does not depend on the request, so requests with the same schema and limits use one program: the schema is
compiled once, and concurrent requests for a schema that is being compiled wait for that one compilation.
The key is the semantics version, every limit and the schema text (`Json::dump()`), compared in full; the
cache holds at most 16 entries and 4 MiB of keys, including pending compilations. Ready entries leave
least recently used first; when pending entries fill either bound, new keys compile without retention.
A failed compilation is not kept. These bounds cover cache retention, not programs still held by requests.
Each shared program carries a mask memo (`STRIX_CONSTRAINT_MASK_MEMO_BYTES`, 8 MiB by default, `0` off)
keyed by the exact serialized cursor state and the identity of the token trie, so a request that reaches a
state another request with the same tokenizer already walked takes the stored mask instead of walking the
trie again. The cursor, the output budget and the EOS overlay stay per request, and the masks are the ones
a per-request compilation produces (`strix-serve-json-constraint-tests`; `--bench-program-cache` measures
compile, first mask and first string-state mask for repeated identical-schema requests). Both cache
settings resolve once on first use and enter the environment registry then; startup inspection before
that point does not report them.

Masks one step ahead (default on; `STRIX_CONSTRAINT_MASK_AHEAD=0` turns it off) covers the requests that
still walk one mask per answer row: scores (`logprobs`), logit transforms, and `--http-selection-fast
off`. A mask depends only on the schema program, the cursor, the token trie and the stop IDs, and the
cursors a step can reach are known before its logits are: the committed state for a serial row, the
committed state advanced over drafts 0..r-1 for row r of an MTP window. When the step is launched those
walks are handed to a host worker and run while the GPU executes; the row takes the finished mask, waits
for the one in progress, or walks an unstarted one itself, and a walk whose step is over is abandoned.
Planning a draft chain stops at the first draft the schema refuses or whose transition reaches an
evaluation limit; such a limit stops the request only when a row really takes that draft.
The mask words, the refusals and where they surface are those of the walk on the selecting thread, so
token IDs and receipts are identical with the switch on or off. Requests in the argmax-first regime do
not use the worker: their rows almost never walk a mask, and walks nobody takes only load the host. The
profile adds `ahead_rows` (rows served by the worker; their `mask_ms` is only the wait), `ahead_masks`
and `ahead_ms` (every mask the worker walked and its own time, including masks no row needed).

Every policy response reports `strix.selection_execution` (`mtp-host` or
`serial-host`) and `strix.selection_fallback` (null when admitted). Fallbacks are
`selection-mtp-off`, `no-window-owner` and `window-arithmetic-not-serial`, in that
order. The switch covers scoring-only and transform-only requests too. Feature
disable switches still refuse requests. Capabilities list routes available on the
loaded owners; the request receipt reports the resolved route.

The first token retains its terminal-prompt transaction. Each later MTP cycle uses
ordinary unconstrained proposals and selects only reachable target rows with the
same host selector, masks, transforms, forced controls and CPU scoring as serial.
Acceptance compares each draft with that policy-selected token. Prefix owners
commit the decided rows only; checkpoint owners restore and replay serially unless
the whole chunk matches without consuming EOS. Context/history/budget limits can
also cause transaction-aware serial verification within an `mtp-host` cycle.
Reconciliation completes before the retained state and every score publish, then
IDs emit. Rejected suffix rows publish nothing. Policy requests have no context,
frame, peer or wide-copy proposals and do not train ordinary shared calibration.

Exactness is relative to the same declared policy and numerical identity: complete
IDs, forced-control records and every chosen/top score must equal serial, with
bit-identical reachable full-logit rows and committed model state. CPU tests and
compilation do not establish GPU or complete-workload qualification. No MTP policy
speed claim is made.

### Applied policy and keepalive

Streaming replies may emit compact comments such as
`: progress {"phase":"prefill","prefilled_tokens":128,"cached_tokens":64,"total_tokens":256}`
followed by a blank line. Counts describe completed host-visible prefill units: computed tokens and restored
cached tokens separately; their sum never exceeds the prompt total. The phase becomes `decode` at the first
published token. Snapshots are coalesced, so short phases and intermediate counts may be skipped. No progress
is invented for engines that do not report it. `/v1/capabilities` advertises `stream.progress.interval_seconds`
and `engine_reports`; the applied stream receipt reports the request-effective interval. The interval defaults
to one second; `--http-sse-progress-interval 0` or `"strix":{"progress":false}` disables comments.
Progress comments are shared by chat, Messages, Responses and completions streams, never non-stream replies
or data events. They count as writes for keepalive. Reports use existing host counters at completed blocks,
serial rows and windows, including cache restore; they introduce no device synchronization or scheduling changes.
Progress-on/off GPU token/state equality remains a native qualification gate; CPU fake-engine tests cover wire equality.

With `--http-stream-receipts on` (the default), every response's `strix` object states the policy that ran: `sampling_requested` and `sampling_effective`
(`greedy` or `sample`, with `note` when a sampled request ran greedy), `filters` (each of `temperature`,
`top_k`, `top_p`, `min_p` has a resolved `value` and `source`: `request`, `server` or `builtin`),
`seed` for sampled runs, `max_tokens_requested` and
`max_tokens_effective`, and the stream settings. A stream carries it in its first event (chat: the role chunk;
messages: `message_start.message`; responses: `response.created`; completions: the first chunk) and its last,
whether or not `stream_options.include_usage` is set. `GET /v1/capabilities` (`"object":"strix.capabilities"`,
`"version":1`) lists what the server executes and marks every feature it does not as `false`; its
`capabilities_id` is a hash of the document. `sampling.defaults` reports each effective server default
with its `value` and `source` (`server` or `builtin`), and `sampling.seed_echo: true` advertises seed receipts. `sampling.omitted_seed` states the seed of a sampled request
that names none: `random` (a fresh seed per request, echoed as `strix.seed` with `strix.seed_source: "random"`),
`fixed` (seed 0, `STRIX_SERVE_RANDOM_SEED=0`) or `server` (a configured default seed).

While a stream waits for tokens (queued, during a long prefill, between decode steps) and nothing was written for
`--http-sse-keepalive` seconds, the server writes the SSE comment `: keepalive`, which clients ignore and proxies
count as activity. A request turns it off with `"strix": {"keepalive": false}`. Neither the receipts nor the
keepalive change scheduling or generated tokens (GPU-gated: token IDs equal with them on and off).

### Engine fields

Non-streamed responses (and the final usage chunk of a stream) carry a `strix` object: queue,
prefill and decode milliseconds, decode tokens per second, MTP cycles, proposed and accepted drafts.
`"return_token_ids": true` in the request adds `strix.token_ids`, the generated token IDs including
the stop token, for exactness checks against the command line.

## Status for the monitor panel

`/api/status` reports per request the fields of the live monitor's request record (`status`
`done|cancelled|error`, `stop_reason`, `prompt_tokens`, `reused_tokens`, `output_tokens`,
`prefill_tok_s`, `decode_tok_s`, `duration_ms`, `mtp_cycles`, `mtp_proposed`, `mtp_accepted`), so
the monitor page can show served requests without another format. The serving loop publishes the
same facts it already holds on the host; it adds no device synchronization.

## MiniMax serve (`strix-minimax-serve`)

The MiniMax TP2 server (rank 0 serves HTTP; rank 1 replays the control blocks) has its own API module,
`src/minimax/serve/minimax_api.*`, with the same routes plus:

DSpark mode defaults to `auto` (`STRIX_MM_SERVE_DSPARK`); `--dspark-mode off|auto|on` overrides
explicit environment, which overrides the resolver. Environment aliases `0|off` and `1|on` remain
supported. Invalid values fail preflight on both ranks, including inspection-only runs.
`STRIX_MM_BASELINE=1` supplies `0` when the item is unset; explicit environment or CLI still wins.
Use `STRIX_MM_SERVE_DSPARK=0` for a DSpark-only comparison. Baseline also changes other optimizations.
`--dspark DIR` supplies assets independently of mode. With no explicit path, auto/on discovers local
safetensors under `MODEL_DIR/dspark`; missing optional assets use plain. No assets are downloaded.
Explicit invalid assets fail. Both arms of an in-process comparison must load the same drafter;
report cold load time, rings, nested tap banks and peak memory separately from generation.

The frozen prior is **structural-v1**: eligible C1 prompts with JSON/code markers
or at least 6551 tokens enter the legacy automatic controller. Ordinary prose of every
language stays plain without neural probes. The server defaults to **probe-v1**, which adds
prose on routes that gate drafts on observed acceptance. With one slot, prompts above one
prefill chunk keep interleaved prefill by default. Set `STRIX_MM_SERVE_DSPARK_LONG=1` to admit
streamed contexts for them ([defaults and switches](dspark-auto-qualification.md)). Select `STRIX_MM_DSPARK_PRIOR=unqualified-v1`
or `--dspark-prior unqualified-v1` for conservative plain admission; CLI overrides env.
The [frozen feature definitions and thresholds](dspark-auto-qualification.md#frozen-structural-v1-features)
are host-only and evaluated on rank 0. Context-bearing prompts use chunk-serial tap
streaming; grouped no-tap prefill is not used for them. The default shared lane regime
retains concurrent contexts up to the cap, while its live-width and price rules choose
which rounds draft. The legacy cohort schedule keeps its one-context auto limit.
`STRIX_MM_SERVE_DSPARK_INFLIGHT=0` disables context admission.
Structural-v1 node qualification: Serve, two Strix Halo nodes over 2x USB4 Gen3, PerfOpt kernel, one load with mode switched per request (off / auto / auto / off, twice per class), 256-token greedy C1 chat requests: generated token IDs (ids_fnv) and text identical in every visit of every class; wall time auto vs off: JSON -34.6 % (13.57 -> 8.87 s, 95 % interval -4.99..-4.40 s), code -17.5 % (-2.67..-1.90 s), Spanish prose plain (no drafts) +0.2 % (-0.08..+0.13 s), English story plain -0.1 % (-0.04..+0.03 s). Long prompts were not measured in that run, whose one-chunk guard kept them plain.
Those measurements do not qualify the new probe-v1 or concurrent defaults.

`--dspark-mode on` or `/admin/sched` boolean `dspark:true` retains the legacy controller and its
exploration behavior; it has no new per-class performance claim. Boolean false is immediate OFF;
`dspark_mode:"off"|"auto"|"on"` selects explicitly. Sending both fields is rejected even if they agree.
An epoch change retires existing contexts on both ranks; no stale ring resumes. Protocol v3 uses the
same 512-byte control block and a context retirement mask. OFF stops context appends at the returned
boundary even in an open prefill; tap disable waits for both active and parked prefills to close.
Target calls, original row shapes and split policies stay fixed. Runtime mode, prior, asset availability,
context count and concurrency eligibility are reported by `/admin/sched`; request timings report
`dspark_mode`, `dspark_reason`, `dspark_context`. Status snapshots can lag one returned boundary.

MiniMax HTTP with one slot uses the communicator for FP32 prefill. USB4 with multiple slots
or an admitted packed wire defaults to the prefill exchange module (PFX). Outside baseline
mode, `STRIX_MM_SERVE_PFX=1` requests PFX and `0` requests the communicator. The rank-level
`STRIX_MM_PFX=on|load|off` override and packed wire requirements still apply.
`--print-effective-config` reports `serve.pfx_default` before the rank override and
`serve.dspark_long` before request admission. For multi-chunk prompts the rank log records
the actual exchange, first unit width and whether a tap sink requires serial execution.
The cohort route orders tap appends on the target/drafter null stream;
`STRIX_MM_SERVE_APPEND_SYNC=1` restores the extra device-wide append fence.
Long-context and append-fence native qualification remains pending.

Rank `--spec ...:auto` uses the same frozen structural admission and the ordinary session as its plain
oracle. `auto:legacy` preserves the previous automatic controller; `fixed:K` and diagnostics remain
explicit. The serve-specific environment does not rewrite rank policies. Candidate Markov applies
to promoted rank auto and explicit neural policies and to serve's paired-head drafts (`draft` and
the packed lane-speculation `draft_batch`): one payload exchange per drafted block, with the same
`STRIX_MM_MARKOV*` resolver as the rank CLI. Both ranks agree the form, C, |H|, exchange and check at
startup; a nonfinite logit falls back to the full chain on both ranks. Slot-owner drafts
(`STRIX_MM_SERVE_SLOT_DRAFT`) keep their local chain. `STRIX_MM_MARKOV=full` restores the full chain.
Drafts only: served tokens remain the target's greedy tokens. Serve native timing is pending.
Two default placements keep the drafts bit-identical (`STRIX_MM_MARKOV_DEVICE_GATE=0` and `STRIX_MM_DSPARK_TP2=0`
restore the incumbent forms): `STRIX_MM_MARKOV_DEVICE_GATE=1` makes the chain's admission a device test, so each block has one host wait instead
of three ([device gate](../../optimizations.md#mm-markov-device-gate)). `STRIX_MM_DSPARK_TP2=all|mlp` (default `all`) splits the drafter's
dense linears by output rows over the pair and gathers them with device exchanges, so each rank reads and stores
0.84 / 0.58 GB less per draft ([output split](../../optimizations.md#mm-dspark-tp2)). The split needs lockstep block passes
(not with slot-owner drafts) and the built-in MXFP8 linears (not with `--dspark-exl3`). Both ranks agree on it at
startup.
Passive grouped trailing taps and the net-cost active/probe controller remain pending. See [DSpark qualification](dspark-auto-qualification.md) before claiming performance qualification.

The resolver defaults to `STRIX_MM_SERVE_SCHED=interleave`, `STRIX_MM_SERVE_SERVICE_MS=250`
and `STRIX_MM_SERVE_SHORT_FIRST=1`. GPU exactness and HTTP load measurements appear below.
`STRIX_MM_SERVE_SCHED=off` restores whole-prefill scheduling and FIFO admission;
`STRIX_MM_BASELINE=1` also selects that path unless explicitly overridden.

Serve preflight validates `STRIX_MM_SERVE_SCHED`, `STRIX_MM_SERVE_SERVICE_MS`,
`STRIX_MM_SERVE_GAP_MS`, `STRIX_MM_SERVE_SHORT_FIRST` and `STRIX_MM_SERVE_NEST` on both ranks,
before transport creation, device work or model loading, including inspection-only invocations.
Scheduler values are `off`/`0` or `interleave`/`1`; short-first and nest accept only `0` or `1`.
Service accepts finite milliseconds from 0 through UINT_MAX; gap accepts 1 through UINT_MAX.
Invalid values exit with a named configuration error. `--print-effective-config` includes resolved
`serve.sched`, `serve.service_ms`, `serve.gap_ms`, `serve.short_first` and `serve.nest` values;
100-ms and 1500-ms deadlines have distinct configuration output. This validation is scoped to serve.

Start both ranks with the same serve policy environment. A value rejected on one rank exits that rank
before transport creation; the peer then fails after its transport timeout (default 300 s).

Deadline-based admission and layer budgeting passed both-rank GPU exactness checks and were
measured under HTTP load together with nested admission; results and open costs appear below.

Rank 0 protects a decoder for a candidate only when that decoder has emitted its first token
strictly before the candidate's queue submission time. Equal timestamps do not qualify. Protection
uses the first emission, never the most recent emission or admission time. With no protected decoder
and no warranted nesting, admission follows exactly the OFF path: FIFO, one unlimited whole prefill,
then another admission before any decode cycle. A pure burst therefore keeps OFF's operation sequence,
row counts and batching, including when burst-mates have already emitted their first tokens.
No new environment switch is introduced; existing off switches retain their meanings.

Short-first may reorder only when the FIFO head has a protected decoder. Every later submission then
has that same protected decoder; unprotected burst prompts retain FIFO order. A short is an older waiting
child only if its submission strictly precedes both the parent's submission and the start of the parent's
prefill. Requiring both excludes burst-mates from justifying a split. Otherwise a short needs its own
protected decoder to nest, which permits shorts arriving during a long prefill beside pre-existing decoders.
Nesting also requires the existing bank, size, quota and deadline checks; an older waiting child can
warrant bounded admission only for a long prompt (over 512 rows). The effective request policy is retained
across resumes and decoder cancellation/slot reuse;
whole admissions retain OFF cancellation semantics. Cancelled tickets never grant protection, regardless
of their admission policy. A whole admission never polls or parks midway through its prefill.

`strix-minimax-lead-tests` runs the production rank-0 Lead loop with a fake clock and engine/control
sink (no GPU). Submissions become visible only at their due times, including during fake prefill/step
execution. It compares emitted control fields, checkpoints, slot generations, ordered rows and layer
budgets against OFF for 1, 4 and 8 equal-time descending-size bursts, before-first-emission arrivals,
cancellation before admission and during whole prefill, and cancelled-decoder slot retention with DSpark
disabled/enabled. Test-only counters compare queue selection locks, cancellation scans and older-child
lookahead work against OFF. Mixed traces check a short arriving during a bounded parent, a future short
that cannot overtake a reserved long, cancelled/completed protectors and slot reuse. Runtime-policy
traces apply the same shared policy/epoch transition as `/admin/sched`; they cover OFF-to-interleave
with a cancelled old-policy decoder, interleave-to-OFF during a bounded parent and a pending
reservation that stays ahead of a later short after switching OFF. A mixed trace also checks protector
completion during an open parent and cancellation of a bounded prefill at its returned boundary.
They do not exercise HTTP parsing, GPU arithmetic, native timing
or both-rank replay.
The GPU measurements below confirm the burst identity with OFF; host sequence equality alone does not
establish a universal aggregate-throughput guarantee for mixed loads.

With a protected decoder, the deadline policy below remains in force.

Before opening a selected fresh prompt, rank 0 checks elapsed time since the oldest decoder's last token plus
predicted prefill, the next complete decode cycle including the candidate row, and a 20 ms control margin.
The sum must fit the **minimum gap target over all live requests** (`STRIX_MM_SERVE_GAP_MS`, default 1500).
Protected whole prefills can run consecutively only while this deadline permits them. Otherwise rank 0 decodes immediately;
it never waits for more arrivals to enlarge a batch. A selected candidate is reserved until admission or cancellation;
its queue timing includes that reservation. Long candidates that cannot fit even after a cycle open as bounded tasks.

With decoders waiting, layer units spend their actual remaining gap budget, capped at 1300 ms, less elapsed wait,
the next full cycle and the control margin. The service target does not cap these units or override a depleted gap.
Predictions use the greater of the layer EMA and the last eight unit samples' layer-cost upper bound in the
same row bucket (scaled up for more rows, never down), plus the fixed-cost estimate. Complete cycle safety estimates survive policy epochs; cycle samples
include selection, drafting, verification, emission and the counter tail. Unmeasured cycle row counts use a scaled
estimate. These are conservative predictions, not proven bounds on future GPU or transport costs.

Unprotected admissions without warranted nesting run whole even when their prediction exceeds the
idle service target. For bounded tasks without decoders, unit size uses the service target (250 ms by
default); service 0 makes those resumes unlimited. With waiting decoders it still subtracts elapsed time,
the next cycle and margin from the gap. Zero layers means decode first. If one indivisible layer still
cannot fit just after decoding, the scheduler explicitly forces one layer to make progress. Such overruns
are unavoidable without changing the numerical unit. Gap values must be finite and at least 1; service values must be finite,
nonnegative and nonoverflowing. Profiling and FP32 prefill retain forced whole-prefill resumes and report
`profiling` or `fp32_prefill`; these modes cannot enforce decoder gaps.

All prefill row counts, chunk/group sizes, GEMM/split identities and reductions remain unchanged. Only whole-layer
pause boundaries and admission order change. Prefill cache pointer tables are reused for the same slot and immutable
layout across decode cycles; decode uses a separate table. A slot change retains the existing table copy and host
lifetime synchronization. Transport and CRC counters remain global across pauses and bank switches.

`STRIX_MM_SERVE_TIMELINE=1` enables rank-0 JSON lines (`event=mmserve-timeline`), default off and read once at startup.
Nested-candidate rejections emit `nest-reject` with reason `timing`, `no boundary`, `bank`, `quota`,
`fit`, `overtake` or `decode-needed`; candidate rows accompany eligibility rejections. With the timeline
off, rejection diagnostics read no clocks and allocate no records.
Records cover `admit`, `unit`, `step`, `idle` and `heartbeat`, with monotonic operation ID, epoch, steady-clock
`t_start_us`/`t_end_us` since scheduler start, rows, slot/request/position/token-index summaries, prefill chunk members,
layer range, completion age/slack and `whole`/`defer`/`deadline` reason. Admission records describe prefill begin separately from
unit completion; unit host-return time is not necessarily completed GPU time. `control_end_us` and `run_end_us`
mark control/setup completion and runner return (both default to operation end when inapplicable). Step intervals cover selection through
emission/counter tail. Records add no device synchronization and contain no prompt text. Up to 65536 records buffer
until idle or shutdown, with excess counted by `mmserve-timeline-drops`; flushing is outside active operations.
The disabled path constructs no records and performs no instrumentation clock reads or allocations.

When the FIFO head has a protected decoder, short-first chooses the smallest remaining queued prompt,
with arrival-order ties and at most eight later admissions overtaking any request. `STRIX_MM_SERVE_SHORT_FIRST=0` selects FIFO. `STRIX_MM_SERVE_NEST=1` (default ON) also permits one short prompt to nest at a returned long-prefill
layer boundary. `STRIX_MM_SERVE_NEST=0` or the strict boolean `/admin/sched` field `nest=false` disables new children.
Nested admission passed both-rank GPU exactness checks for bounded 512-token and whole 511-token children;
the mixed-load measurements below include nested admission. No slot-capacity expansion is performed.
A child keeps its original one-chunk shape, with 1..min(512,max_rows) rows and a different reserved slot.
Its separate activation bank retains the long's entire original group in place; scratch is reused sequentially.
Parking retires GPU work, restores any eight-row decode save into the parent bank and preserves its task/sink/timeline.
Unparking retires child work, rebinds the cache table and parent metadata, then takes a fresh eight-row save.
Transport sequences, CRC state and workspace ring cursors never roll back.

Rank 0 admits a whole child only if predicted prefill plus park/check/unpark, elapsed decoder wait, the next full cycle
including the child and at least 20 ms host margin fit the minimum live gap (capped at 1300 ms). Without decoders,
child service still must fit that budget. The measured switch estimate includes CHECK, control/setup and
first-token publication: elapsed nesting time minus child engine service counted exactly once. Cold estimates can defer admission. There is one nesting level, at most two
children per parent (including cancellations), and a completed parent unit between children. Cumulative nested wall
service is limited to two gap budgets. Queue aging still vetoes bypass of an ineligible aged request.
**Parent units retain the deadline policy's gap-budget sizing; there is no additional 250 ms arrival polling cap.** An arrival can
wait one long unit (predicted up to roughly 1.3 s), then its own service and control overhead. These are predictions,
not hard latency bounds. Unlimited profiling/FP32 prefill and optional prefill exchange are excluded.

Both ranks reserve the child bank before READY, after the optional drafter, with at least eight physical decode rows,
independent timeline events and optional taps. Reservation requires 4 GiB device and OS available-memory headroom;
a failure on either rank disables effective nesting with a reason. Banks stay reserved when policy is OFF.
Startup policy and `/admin/sched` report requested/effective `nest`, reason, rows, bank/tap bytes, quota, active/parked
IDs and a static runtime qualification label. Per-request timings and policy receipts identify nested requests and their parents.
Structured `mmserve-req` receipts include `task_id`, `parent_task_id`, `nest_count`, `park_wall_ms`,
`nest_service_ms` and `nest_switch_ms`, including partial parked totals when a parent is cancelled. IDs are assigned even with tracing OFF. The versioned control blocks
carry explicit task IDs, parent IDs, slot generations and both task checkpoints. Rank 1 replays them verbatim; replies
acknowledge prior completion, and CHECK precedes child publication. Either task can be cancelled by ID at a returned
boundary, with GPU retirement before slot release. Global tap changes wait for both tasks to close.
Cancellation cleanup in each queue take is limited to the entries present at its first selection; new arrivals
participate in the next take. Cancelled entries take precedence within that batch.
Cancelled interleaved decoders retire before a decode cycle. Rank 0 alone chooses admissions, budgets and cancellation;
rank 1 replays its control blocks without local timing or selection decisions.

Startup policy output, `/admin/sched` (with `--admin`) and reply `timings` include `sched`, `effective_sched`,
`service_ms`, `short_first`, `max_unit_layers` and `fallback_reason`. `max_unit_layers` is the largest requested
resume budget seen so far (per request in timings, since reset in policy); 4294967295 denotes unlimited,
including a forced-unlimited numerical mode. Each request keeps its admission-time scheduling mode, service target
and gap target through completion, including all open-prefill resumes. Its `short_first` records the admission
selection policy. Runtime changes to these settings apply to later admissions; reply timings report the policy
that request executed. DSpark controls remain runtime switchable. The runtime qualification label is static
and does not encode the measurements below.

`--resume-check PROMPT.u32:1/7/60 --resume-check-tokens 256 --check-only` runs on both ranks before serving.
It requires at least three slots and capacity for the prompt plus the complete requested continuation.
It compares complete token-ID vectors, final committed-state and continuation-logit digests, and prompt output rows,
including idle bounded resumes and a two-prompt short-first reorder. With a drafter loaded, only the legacy
long request with a prompt of at most 4096 tokens fills `Result::draft`; legacy background requests and
reorder/nested arms compare zero-initialized draft arrays. Either rank's
mismatch fails both. Run ordinary, grouped/tail and drafter variants with the same model and numerical settings.
Only `--resume-check-nested` selects the extended gate. It additionally runs a long parked at every supplied
layer in 1..59, a short child (whole by default), and the resumed long, beside an existing background decoder. For example, on both ranks:

```sh
strix-minimax-serve MODEL_DIR --rank R --slots 3 --capacity 8256 --resume-check LONG4608.u32:1/3/7/17/31/45/59 --resume-check-nested SHORT512.u32 --resume-check-tokens 128 --check-only
```

The entire explicit short fixture must contain complete u32 tokens, 1..min(512, max_rows) original rows,
and leave capacity for the continuation. Missing, empty, partial-token and oversized fixtures fail; no input is truncated.
Run boundary fixtures of 511 and 512 rows, and require a 513-row fixture to fail. Without the nested option,
only the unchanged legacy cases run, including `:60`-only, small-row structural and unlimited fallback checks.
Add `--resume-check-child-layers 7` (1..59) and at least 128 continuation tokens to exercise repeated bank-1
save/restore with background decode between child units. Explicit unsupported nested requests fail. New independent
standalone B1 oracles cover all three requests, all prompt output rows (including earlier groups), the first head
logits, every continuation logit and the final committed K/V/index-key bytes via exact-byte digests. The nested arm
uses real task-addressed control blocks for begin/park/nest/unit/CHECK/unpark, runs both with and without a background
decode before parking, checks the entire frozen parent activation group and valid taps, and compares subsequent
mixed decode layouts with the B1 oracles. Either rank's mismatch fails both; an unavailable bank or unlimited fallback
fails rather than silently skipping nesting. The measured GPU cases below passed. Digests are compact byte-equality
oracles, subject to hash collisions. Broader shape, cancellation/protocol adversarial, DSpark and memory/performance
gates remain required beyond these measured cases. The gate itself does not establish HTTP arrival latency,
cancellation latency or mixed-load performance; HTTP load measurements are reported separately below.

- `GET /api/status[?detail=1]`: `"schema": "strix-serve-status-v1"`, `"engine": "strix-minimax-serve"`, state,
  queue, lifetime totals (from the engine queue: requests, prompt, cached, imported, computed and generated
  tokens, busy seconds), slots, the process `instance` (`id`: random 16 hex chosen once at start; `start_time` and
  `started_at`: the same unix start time; always present; the key for counter
  baselines), `capabilities` (prefix cache and state import are `false` in this build: their counters are
  real zeros, and a consumer shows them as not supported; `draft` is true when a DSpark drafter is loaded), load facts and the recent-request ring (50 records,
  newest first). `detail=1` adds the latency histograms as JSON (`le` = finite bounds, `counts` = cumulative
  counts with the last one for +Inf).
- Per record: `id` (the accepted `X-Request-Id`, else the completion id), `request_id`, `completion_id`,
  route, arrival time, `status` (`done|cancelled|error|refused`), `stop_reason`, `stream`, prompt accounting
  (`prompt_tokens`, `cached_tokens`, `imported_tokens`, `computed_tokens` = prompt - cached - imported;
  `reused_tokens` is the legacy name of `cached_tokens`), `output_tokens` (stop token included), `queue_ms`,
  `prefill_ms`, `decode_ms`, `duration_ms`, `first_token_ms` (submit to the first published token, measured by
  the scheduler; null when no token was published), `max_gap_ms` (the scheduler's longest gap between two
  emitted tokens; null with fewer than two), draft counts when the engine drafted, rates. The decode rate is
  (output - 1) / decode seconds, because this engine's decode time starts at the first token.
- Reply `timings` (non-stream reply and the stream's final chunk): the scheduler's per-request measurements,
  `queue_ms`, `prefill_ms`, `decode_ms`, `decode_tok_s`, `completion_tokens`, `ttft_ms`, `max_gap_ms`,
  `stall_ms` (decode time stalled by prefill units), `prefill_units`, `cycles`, `drafted`, `accepted`, `ids_fnv`,
  `prompt_fnv` (FNV-1a, 16 hex) and `sampling`, for every request, armed or not.
- `GET /metrics`: metrics text with `# HELP`/`# TYPE` for every family. The `mm_*` value lines are
  unchanged (the queue's seven and the scheduler's step, prefill, draft, idle and decode-stall seconds, steps,
  step rows, prefill units, draft cycles, drafted and accepted tokens; `POST /admin/sched` with
  `reset_counters` zeroes the scheduler's, a counter reset); the `strix_*` counters and gauges use the shared names (`strix_requests_completed_total`,
  `strix_prompt_tokens_total`, `strix_generated_tokens_total`, `strix_queue_waiting`, ...), plus
  `strix_prompt_tokens_imported_total`, `strix_prompt_tokens_computed_total`, `strix_engine_info{engine,model,
  instance}`, `strix_engine_start_time_seconds`, `strix_instrumentation_armed` and, once armed, the
  histograms `strix_ttft_seconds` and `strix_decode_tokens_per_second`.
- Armed instrumentation: the first `GET /metrics` or `GET /api/status?detail=1` arms the process (one-way).
  Requests submitted before that cost one relaxed atomic load each and are not recorded in the ring or the
  histograms; lifetime totals are always available. Armed, a request adds one ring record and constant-time
  histogram updates at its end on its HTTP thread, and the scheduler copies one already-measured time into its
  statistics at completion; nothing on the device path changes.
- Request ids: an inbound `X-Request-Id` of 8-64 characters `[A-Za-z0-9._-]` (for example `<16 hex>.<attempt>`)
  is kept whole and echoed in the `X-Request-Id` of every response to that request; a generation request that
  reaches the queue without one echoes its completion id (requests rejected before that echo only an accepted
  inbound id); any other value is ignored.
- `"return_token_ids": true` adds `strix.token_ids` (every generated id, the stop token included, so its length
  is `usage.completion_tokens`) to the reply, and in a stream to the final chunk (the one with `finish_reason`)
  and to the usage chunk. `stream_options.include_usage` adds a chunk with empty `choices` and the `usage`
  after the final chunk, before `data: [DONE]`. These boolean options must be booleans (400 otherwise).
- `--admin`: `GET` / `POST /admin/sched` (scheduler policy and counters at runtime), served by the same API module
  through the app's hook.
- Tests: `strix-minimax-observe-tests` (ids, ring, status JSON, a metrics text validator, histograms) and
  `strix-minimax-api-tests` (the HTTP contracts against a scripted engine thread: echo rules, token ids,
  stream event order, engine errors, failed stream start, client disconnect, queue refusal, arming during a
  request, the scheduler's timings, extras, `mm_*` lines and `/admin/sched` hooks). `tools/minimax/serve_observe_check.py` checks a live server and writes the token-identity and
  overhead receipt across unarmed and armed sets.

### Measured deadline-based and nested serving policy

Measured on GPU with two Strix Halo nodes over 2x USB4 Gen3, PerfOpt kernel, MiniMax M3.1 Flash
EXL3 3.06 bpw TP2, with the protection rule above. One binary per comparison, built without a
compiler cache in a fresh build directory; policy ON (the default, no `STRIX_MM_SERVE_*` variable set)
and OFF (`STRIX_MM_SERVE_SCHED=off`) alternate inside each two-node turn, in both orders. All
comparisons below are policy ON vs OFF of the same binary.

Every `--resume-check` arm compares complete fixed-length token IDs, committed state, a digest of
all normalized prompt output rows (every chunk and grouped member), and logits of the first generated
token and every continuation token, for every compared request on both ranks. Legacy idle and
beside-decoder arms compare the long prompt and both background requests against the whole-prefill
oracle. With a drafter loaded, only the legacy long request with a prompt of at most 4096 tokens fills
`Result::draft`; legacy background requests and reorder/nested arms compare zero-initialized draft arrays.
Short-first reorder compares both requests
against FIFO standalone execution. Nested arms compare parent, child and background requests against
standalone B1 execution, and check parked activation/checkpoint preservation. Either rank's mismatch
fails both ranks. The legacy, reorder and nested arms use the same prompt-output/first-head capture.
All runs used complete 128-token continuations:

| Cases | Result on both ranks |
|---|---|
| Legacy: 1K prompt at 1/7/60-layer units idle and beside decoders, short-first reorder, 4608-token prompt | 11/11 IDENTICAL |
| Nested: 512-token short in 7-layer child units, 4608-token long parked at layers 7 and 31, beside a decoder | 10/10 IDENTICAL |
| Nested: whole 511-token short, long parked at layer 17 | 6/6 IDENTICAL |

Under HTTP load, every request's token IDs were identical with the policy ON and OFF.

Bursts (all requests submitted before any first token, 64 tokens each) take OFF's operation path:
every request is one whole prefill and both policies run the same number of decode cycles. Aggregate
tok/s, ON / OFF, two turns (ON first, then OFF first):

| Burst | Turn 1 ON / OFF | Turn 2 ON / OFF |
|---|---|---|
| Distinct prompts, C1 | 17.42 / 17.36 | 17.38 / 17.38 |
| Distinct prompts, C4 | 31.33 / 31.25 | 31.34 / 31.34 |
| Distinct prompts, C8 | 36.28 / 36.10 | 36.48 / 36.61 |
| Identical prompts, C4 | 36.65 / 36.40 | 36.59 / 36.58 |
| Identical prompts, C8 | 43.74 / 43.78 | 43.81 / 42.79 |

The total wall time of all burst sets differed by +0.05 % and -1.1 % (ON vs OFF). An earlier build of
the same rule measured twelve alternating arms with a mean difference of 0.0 %. Within-arm
differences are run-to-run noise: ON and OFF issue the same operations.

Mixed load started three decoding streams (384 tokens each), then a 4539-token prompt, with 183-token
prompts arriving 1 s and 3 s later. Three turns, ON / OFF:

| Metric | Turn 1 | Turn 2 | Turn 3 |
|---|---|---|---|
| Makespan, all six requests (s) | 36.70 / 36.60 | 35.69 / 35.67 | 35.74 / 35.61 |
| First short prompt TTFT (s) | 1.13 / 12.69 | 1.22 / 12.24 | 1.24 / 12.19 |
| Second short prompt TTFT (s) | 1.11 / 11.60 | 1.07 / 11.15 | 1.11 / 11.09 |
| Long prompt TTFT (s) | 15.87 / 12.76 | 15.13 / 12.34 | 15.21 / 12.28 |
| Decoders' p90 / max chunk gap (ms) | 52 / 2080 vs 52 / 15723 | 51 / 1929 vs 50 / 15290 | 51 / 1935 vs 50 / 15279 |

Mixed aggregate throughput is within 0.4 % of OFF (makespan +0.27 %, +0.06 %, +0.36 %). The second
short prompt is admitted as a nested prefill at a layer boundary of the long prompt. The long prompt's
TTFT is 19-24 % above OFF because its layer units yield to the decoders; removing that cost needs
decode steps that run concurrently with prefill units, which is work in progress. Use distinct
prompts when re-measuring bursts so identical lockstep rows do not inflate expert reuse.

## Tokenizer and chat template

The tokenizer is read from the model GGUF (byte-level BPE, 248320 tokens, its merges and its
pre-tokenizer split rule) and implemented natively; special tokens in a prompt string are parsed as
single tokens. The chat template is a native implementation of the template embedded in the GGUF
(system/developer merge, reasoning-effort instructions, tool block, tool-call and tool-response
rendering, thinking on/off generation prompt). `tools/serve/gen_chat_template_cases.py` renders the
embedded template on fixed cases; `strix-serve-frontend-tests` checks the native renderer against
them byte for byte, and the tokenizer against expected splits. `strix-tokenize MODEL.gguf
encode|plain|decode FILE` exposes the tokenizer on the command line; MODEL may also be a Hugging Face
`tokenizer.json` or a model directory that holds one (EXL3 models).

## Tests

- `strix-serve-frontend-tests`: JSON, tokenizer pre-split and UTF-8 streaming, chat template cases,
  assistant output parsing (with a model GGUF as second argument, also an encode/decode round trip).
- `strix-serve-api-tests`: the HTTP contracts against a scripted engine: chat (plain, streamed, tool
  calls, stop strings, thinking off, length), completions (text and token IDs), Anthropic messages
  (plain, streamed, tool use), errors, authentication, two concurrent clients, cancellation on
  client disconnect, status and metrics.
- On hardware: the same prompt through the command line and through the server gives the same
  token IDs, also when two clients send requests at the same time and when the prefix state cache
  restores part of the prompt.

## Limits

- `--http-batch 0`: one request at a time, greedy only; concurrent requests wait in the queue.
- Batched: prompt blocks of several requests may form a segmented group; one native prompt unit owns the shared
  prefill arena at a time. With more than four decoding requests a cycle forms several 8-row cohort windows (two
  rows per request); joint planning (`STRIX_MTP_BATCH_JOINT=1`) runs in groups of at most eight requests.
- YaRN mode (`--rope-yarn F --context C`, opt-in, above 262,144) serves only on the single greedy MTP route
  (`--http-batch 0`); batch slots, sampling and sessions refuse by name. The prefix state cache needs an explicit
  `--prefix-cache-host-bytes` (charged in the YaRN memory admission; the automatic budget stays off). Cache and
  session keys bind the rotary descriptor, so YaRN and native entries never mix. A request cannot change the rotary mode.
- Every built slot holds a full context of state memory and its own window owners; memory grows with the built
  slots. A nested prompt pauses the long prompt for its own prefill; boundary cancellation is not on the
  one-at-a-time route.
- Each request resets the adaptive min-p, depth or survival controller to its configured prior, retaining
  the slot's device owners. Previous requests' acceptance estimates and scheduler-dependent cycle costs
  do not set the new request's draft depth. `STRIX_MTP_REQUEST_RESET=0` retains the earlier policy history
  for controlled comparisons. Target verification continues to decide every token and committed state.
- The window controller switches (`STRIX_MTP_CONTROLLER=survival`, `STRIX_MTP_ACTIVE_ROWS=1`,
  `STRIX_MTP_DRAFT_VOCAB=2`, the window folds) apply to served requests as on the command line. The draft
  vocabulary is chosen per request from that request's prompt.
- `n` > 1, images and audio are not supported. Logprobs use the resolved host selection route described above.
- Plain HTTP/1.1 (keep-alive, chunked responses); put a TLS proxy in front for remote access.

## Independent-session file route (`--serve-prefix-u32le`)

A separate, older route serves a fixed list of token files in one process without HTTP.

Source implementation only. No native equivalence, concurrent execution or
throughput qualification is established by these interfaces.

The decoder accepts repeated `--serve-prefix-u32le FILE` arguments with
`--generate N`. Each file is a nonempty literal sequence of little-endian uint32
token IDs, bounded by the selected context and vocabulary. Ordinary positional
prefix tokens are excluded on this route. All files are parsed before any
request is submitted. The decoder owns one shared mapping and model residency;
weights are not cloned for a request.

Required reservation controls are `--serve-memory-budget-bytes N`,
`--serve-request-budget-bytes N` and `--serve-headroom-bytes N` (zero headroom
is an explicit choice). `--serve-concurrency 1|2|4` defaults to one. At most64
requests are retained. These are caller-declared virtual backing/request budgets,
not a physical-memory fit guarantee. The request floor checks state, scratch,
selector payload and token storage; allocator/driver/stream/metadata overhead
requires the declared additional budget/headroom. Completed handles keep their
reservation and owners charged until released.

Each accepted factory allocates its own state, scratch, PLE backend/prefetch,
stream and sticky D1 completion record, with a fresh allocation epoch. All
operator resources and arenas belong to that request. Its production backend
validates finite output and D1 completion before committing state. Prepared mode
is passed explicitly to that backend; overlap, islands, graph/integer, paired
prompt routes, prefix roundtrip and single-session RAW/reference/final-state or
catalog-inventory output are rejected rather than silently disabled.

Concurrency two/four means independent C1 sessions on scheduler workers and
owned streams, not cross-request tensor batching. One uses the inline path with
no batch-fill wait. The existing token cursor keeps EOS, inclusive output and
pending-last-token semantics; prefill chunks, FIFO/decode priority with aging,
queue timeout and cancellation act only at completed backend boundaries. The
public scheduler exposes cancellation/timeouts; this file-list CLI drains its
fixed submitted family and reports every terminal result.

Setup uses existing guarded allocations and global HIP synchronization, so
submitting another request can wait for GPU work already active. This can limit
observed concurrency. Two streams or workers do not prove physical overlap or a
speed gain. Host service intervals may overlap; they must not be summed into GPU
busy time. The receipt distinguishes queue/service/wall/TTFT and fixed log2
inter-token histograms; histogram quantiles would be bounds, not exact percentiles.

Optional telemetry uses one counter owner per request and binds it on the worker
thread for that request's serialized calls. No non-atomic counter is shared by
concurrent workers. Per-request reports cover factory/worker calls before owner
teardown; the enclosing main-thread report covers remaining setup/teardown.
The normal decoder route creates no scheduler or extra request storage.

### Explicit shared prefix cache

The optional shared pool requires all four positive limits:
`--serve-prefix-cache-entries N`, `--serve-prefix-cache-snapshot-bytes N`,
`--serve-prefix-cache-capture-peak-bytes N` and
`--serve-prefix-cache-max-tokens N`. The token bound cannot exceed the selected
context. Omitting these options preserves the existing no-cache route; partial,
duplicate and out-of-serving controls are rejected.

The pool's checked reservation includes retained snapshot payload, the declared
capture peak and bounded entry/token bookkeeping. It is charged to the scheduler
shared reservation before the pool or request factories are constructed, in
addition to the shared model and caller headroom. Snapshots retain independent
allocator owners rather than retaining a completed request's scratch/state/stream
outside its request reservation. Cache identity and complete-state restoration
remain the production backend's responsibility; an exact-prefix hit carries an
unconsumed terminal token, while a proper-prefix hit continues its known suffix.
The optional telemetry wrapper forwards both cache hooks unchanged.

Receipts report actual pool lookups, hits, restored logical inputs, capture
attempts, inserts, skips, failures and currently retained entries/bytes. These
are operation counters, not measured time savings or physical-memory traffic.
This integration remains source-only until final validation.

### Independent bounded PLE row caches

`--ple-cache-rows N --ple-cache-budget-bytes N` requires both positive explicit
limits and resolved planned PLE I/O. It reserves payload and private row tags
once per backend. Serving adds the pure requested amount to each request's
minimum reservation before factories allocate it. Normal setup records the same
reservation before construction. Each enabled backend retains an independent
source object that itself retains the immutable mapped model; there is no cycle
back to its request owner. Disabled caches preserve the existing borrowed source.
Counters report actual hits/misses/inserts/evictions/invalidations and retained
rows/bytes per backend, not measured I/O time savings. This cache is distinct
from the shared full-state serving prefix pool.

## Scheduling qualification

CPU: `strix-batch-service-handoff-tests`, `strix-batch-nested-recipe-tests`, `strix-http-slot-capacity-tests`,
`strix-mtp-window-controller-tests`, `strix-serve-api-tests`. GPU (pinned model and MTP arguments after `--`,
output outside the checkout; `STRIX_PROMPT_STATE_DIGEST=1 STRIX_PREFIX_CACHE_DIGEST=1` and
`STRIX_PREFIX_CACHE_DIGEST_COMPONENTS=1` add `prompt_state_digest`, `final_state_digest`, `final_state_position`
and per-component `final_state_components` to the responses):

```bash
# alone vs service off / cancel only / service at every layer; then a short request nested into an idle long one
python3 tests/batch_service_gpu_gate.py --short SHORT.ids --long LONG.ids --out "$OUT/service" --service-ms 1 -- CMD...
python3 tests/batch_service_gpu_gate.py --scenario nest --reference "$OUT/service/alone.json" \
  --short SHORT.ids --long LONG.ids --out "$OUT/nest" -- CMD...
# --http-batch 0 references vs one AUTO server at 1/2/4/8/16 clients (lazy growth witnessed)
python3 tests/http_slots_gpu_gate.py --prompt A.ids --prompt B.ids --out "$OUT/slots" --modes auto -- CMD...
```

The gates compare full token IDs, the final frontier and every committed target component and require
witnesses (`service_rounds`, `nested_admits`, `cancel_points_cancelled`, `lazy_slot_builds`). Prompt digests
materialize accepted GDN window rows before hashing, as do prompt-end exports before copying state.
Every serial prompt row also materializes pending rows before consuming recurrent/conv state, including
fallback after history exhaustion. Serial decode entry folds first too; accepted windows fold their predecessor.
`STRIX_FINAL_STATE_DIGEST=1` with `STRIX_PROMPT_STATE_DIGEST=1` registers state and reports the final committed
digest/frontier (and components with `STRIX_PREFIX_CACHE_DIGEST_COMPONENTS=1`) without observing prompt state.
It logs prompt execution receipts without a prompt digest, so observation-free continuation gates can require
the actual accepted/refused window boundary. The general slots gate retains its prompt-digest
exclusion pending GPU qualification across all prompt/predictor layouts; same-route checks still compare it.
The opt-in `tests/http_slots_gpu_gate.py --export-roundtrip` arm explicitly compares prompt digests for a
T+4 terminal-R4 prompt, every saved component, and a verified batch-export -> single-import continuation.
The `--window-state-arm digest-only`, `live-continuation`, and `history-exhaustion` arms isolate prompt
digest materialization, live batch continuation, and R8 acceptance followed by refused R4/serial fallback.
The last also compares against a live batch producer exporting at T+8 before the fallback.
See the gate docstring for separate short commands; missing cold-window/import witnesses fail the gate.

## DeepSeek V4.1 pair scheduler

Launch one `strix-deepseek41-serve MODEL.gguf --rank R --transport usb4auto`
per node with matching model, profile, context and assets. Resident slot capacity is
unchanged. With device prefill, `STRIX_DS41_SERVE_SCHED=interleave` remains the
default; `off` runs whole prefills and `defer` retains deferred admission.

`STRIX_DS41_SERVE_SERVICE_MS=250` is the default soft target for the next completed
service boundary while requests decode beside the prompt or another admitted prompt waits
for its prefill. Rank 0 predicts a positive number of finest resumable units and sends that
budget to rank 1. While no request decodes and no other admitted prompt waits, rank 0 sends
budget 0 instead: both ranks run the rest of the current piece at once (same bits; up to
16384 rows with `--prefill-rows auto`), so a request that arrives meanwhile, an abort or an
import waits for that piece. `STRIX_DS41_SERVE_IDLE_WHOLE=0` restores bounded units while idle.

**Admit-first order.** While admitted prompts still wait for their prefill, a decode step runs with fewer rows and
pays its fixed cost for them. From five live requests (admitted or queued) the lead therefore prefills the waiting
prompts before the next decode step, and the decoding requests wait at most one second. Below five live requests the
order is unchanged: drafting fills the spare rows there, so an early step is as productive as a late one. Every prompt
keeps its prefill path, pieces and units, so the generated tokens are the same in either order. Eight concurrent chat
prompts of 128 tokens: 92.3 to 94.2 tokens/s against 91.0 to 93.4 (+1.0 to +1.5 %, four pairs), median time to first
token 1.6 s against 1.8 s; one to four concurrent requests run the same order (no held step).
`STRIX_SERVE_ADMIT_FIRST=0` keeps decode first at every concurrency, `=1` forces admit-first,
`STRIX_SERVE_ADMIT_FIRST_MIN_LIVE` moves the crossover and `STRIX_SERVE_ADMIT_FIRST_GAP_MS` the wait bound.
`STRIX_DS41_SERVE_STEP_TRACE=1` prints one line per decode step, device prefill and held step. The rule is
`serve::AdmitFirst` in `include/strix/serve/prompt_service.hpp`, engine neutral.

**Due-first decode deadline (opt-in).** `STRIX_SERVE_DUE_FIRST_MS=D` (milliseconds, default 0 = off; interleave
schedule only) holds a persistent decode deadline: the time since the decoding requests last advanced. The clock
restarts only when a decode step runs or no request decodes, so a terminal prefill unit, a cancellation or an
admission never erases the obligation of a decoder that is already waiting. Once that gap reaches `D`, the lead
runs one decode step before it starts another prefill (task begin, direct short prefill or prefill group) and before
an admit-first hold; the step restarts the clock, so the yielded prompt work runs on the next tick and cannot starve.
A unit that is already running is not interrupted (`STRIX_DS41_SERVE_SERVICE_MS` bounds it), so the visible gap is
about `max(D, unit) + one direct prefill` at worst instead of a terminal unit followed by a new prompt's prefill.
Every prompt keeps its prefill path, pieces and units, so the generated tokens are the same in either order. The
startup line `sched: due-first on` and the `due_first_ms` policy field report the value; `STRIX_DS41_SERVE_STEP_TRACE=1`
prints a `steptrace due` line for every yielded tick. No C4/C8 gap receipt exists yet, so the switch stays opt-in.
The rule is `serve::DecodeDeadline` in `include/strix/serve/prompt_service.hpp`, engine neutral.

**Prefill chunks grouped by the decode cohort.** A server that prefills a new prompt in chunks between decode rounds
pays a cost per prefill call on top of the cost per token, so many small chunks cost more per token than a few large
ones; a chunk also stalls every decoding request while it runs. `serve::PrefillInterleave`
(`include/strix/serve/prefill_interleave.hpp`, engine neutral, pure arithmetic) sizes the chunk by the cohort: the
first chunk of a prompt stays at the server's base chunk and measures the cost per token; later chunks group up to
four base chunks while at most two requests decode, half as many for every doubling of the cohort. Grouping admission
uses a 3 s stall estimate from the latest call, not a latency ceiling; the base is never reduced and costs can rise.
The cap constrains grouping only: engines must safely split or validate base, unchunked and no-cohort calls that exceed it.
A chunk of k base chunks is followed by k decode rounds, including across prompt completion before a queued successor
prefills; debt is cleared when no decoder remains. GLM supplies a startup-captured dense-route guard: grouping must
preserve the routes of the base calls and their tails, otherwise the group shrinks. Whole-prompt execution and separate
tails retain their shape-dependent routes. This does not establish native numerical equality or timing qualification.
The GLM-5.3 server uses it by default (see its model page for the measured
gain); `STRIX_SERVE_PREFILL_INTERLEAVE=0` restores one base chunk per decode round,
`STRIX_SERVE_PREFILL_INTERLEAVE_SCALE`, `_STALL_MS`, `_SMALL_COHORT` and `_ROUNDS=1` (one decode round per chunk)
move the rule. `STRIX_SERVE_PREFILL_TIMELINE=1` prints one `prefill-timeline` line per chunked prompt: per chunk its
tokens, the decoding requests, the call time, and the decode rounds and time before it. This optional diagnostic
allocates and writes synchronously on the scheduler thread; a slow stderr consumer can perturb the measured workload.
The ordinary piece endpoints and cache snapshots stay unchanged. Arrivals, status
and cancellation are inspected between resumes. One indivisible unit, decode sweep,
state import or allocation can exceed the target; it is not a latency guarantee.
With no explicit legacy unit controls, zero restores the previous coarse interleave:
whole default pieces while idle, 256-row units beside decoders. It disables finest
resumable service, not interleaving or short-first ordering. Negative, nonfinite and
overflowing targets are rejected before device work.

Any explicit legacy unit control overrides the service target, including zero.
Positive `STRIX_DS41_SERVE_SCHED_UNIT_MS` predicts resumable units and takes precedence
over `STRIX_DS41_SERVE_SCHED_UNIT_BUDGET`; zero milliseconds preserves a positive
fixed budget. A positive fixed budget counts resumable units. Otherwise
`STRIX_DS41_SERVE_SCHED_UNIT_ROWS` controls row units, including while idle, using
the existing row partition rules (default 256). Short prompts below
`STRIX_DS41_SERVE_SCHED_MIN_ROWS` (default 64) retain the direct whole-prefill path.

`STRIX_DS41_SERVE_SHORT_FIRST=1` selects the shortest queued prompt at admission and
the shortest waiting device prefill. Ties retain arrival order; each stage permits
at most eight overtakes of older eligible work. Zero orders eligible work by submission
time, which can differ from the old running order after deferral, pool waiting or
imported-state replacement. Pool waiters retain their reservation retry order and parked states still match by prompt.
There is one active device prefill: a later short prompt can be admitted at a service
boundary, but waits for that task to finish or cancel. No nested prefill lane is enabled.

An HTTP abort cancels the active resumable task at the completed boundary on both
ranks without computing the remaining piece (bounded units; an idle whole piece completes first). The abandoned sequence cannot extend
until a fresh run or a validated complete state import restores it. Import is refused
while a task owns the instance. Rank 1 applies rank 0's budget and abort controls;
it does not select them from its own clock. Both ranks exchange and compare completion,
rows and within-piece unit position at each service boundary before further collectives;
a mismatch poisons both ranks.

`GET /v1/capabilities` includes `scheduler` with effective mode, service target,
effective unit target, budget source, short-first and nesting availability.
`GET /api/status` includes these under `prefill`, plus `max_unit_ms` (maximum measured
indivisible device unit), `cancellations` (active task aborts, including imported-state
replacement) and `fallback_reason`. Explicit legacy budgeting, disabled service and
non-interleave modes have distinct fallback reasons. Direct short prompts and coarse
row runs do not produce fine-unit timing. Cached, imported and computed prompt
accounting remain disjoint.

The DS prefix policy now defaults to bounded `agent` host retention with in-run snapshots
(reach 0), plain-decode sessions, and disk/before-tail OFF. `--cache-profile off` alone selects
the prefix baseline; `--no-prefix-cache` is a hard veto. See the
[DS-specific controls and resource contract](prefix-state-cache.md#deepseek-pair-agent-prefix-cache)
and [qualification protocol](ds41-prefix-cache-qualification.md). Native qualification (two Strix Halo nodes over 2x USB4 Gen3, PerfOpt kernel, production packs): prefix tool exactness on both ranks at 6000 and 8192 rows (max rows 4096 / 2048): miss, same-prompt, warm, in-run and byte-suffix resumes equal a fresh prefill (logits and state digest), 16 decoded tokens equal, 0 differences. Serve timing, a fresh process per arm, `--cache-profile off` vs the default in ABBA order over two turns (n = 4 pairs per size), generated text and token IDs identical in all 8 processes: cold 2K miss -0.14 s mean (pairs +0.09 / -0.46 / -0.13 / -0.08 s; not slower), an 8K prompt that shares its 2K prefix with the previous request -3.63 s (-24 %, 15.0 -> 11.2 s mean; every pair faster). The older qualification below predates the new policy.

The new service, cancellation and ordering behavior has CPU contract coverage. On both ranks,
with the scheduler on, prefill logits, decode windows, batch rows and greedy tokens equal the
reference; resumable prefill task gates at unit budgets 1, 3, 32 and 250 equal whole prefills; served
requests return identical ids with the scheduler on and off, including with the host prefix tier on
(`--prefix-cache-mb`, partial and whole prefix hits), and cancel-then-reuse and whole-request repeats are
equal. No mixed-load gain is claimed. The scheduler is on by
default with off switches: `STRIX_DS41_SERVE_SERVICE_MS=0` disables fine
service and its mid-piece cancellation boundaries, `STRIX_DS41_SERVE_SHORT_FIRST=0`
disables short-first, and `STRIX_DS41_SERVE_SCHED=off` disables interleaving altogether.
Qualification requires the both-rank resumable prefill GPU gate below and the
both-rank HTTP serve exactness gates for cache miss, partial prefix hit, whole hit
and cancel-then-reuse. Import and pending-task abort are covered by the CPU scheduler
tests and the unchanged import validation; the HTTP import arm is pending a matched
state/message fixture.
Qualification must compare complete token IDs, logits and committed-state digests against isolated requests with
the same numerical identity. Cover cache miss, partial/whole cache hits, imported-state
replacement, cancellation followed by slot reuse, piece tails and supported transports.
Measure long-alone/short-arrival, decode/long/short arrivals and saturated-slot
cancel/refill loads. Record service overruns, cancellation release, per-class TTFT,
long-request progress, throughput, memory and engine/SSE gap distributions separately.
A short request arriving during an active prefill waits for the single lane; bounded
polling does not establish preemption or short-prompt TTFT improvement.

Run the existing resumable GPU gate on both nodes simultaneously, setting `R` to
0 and 1 respectively and retaining the same qualified profile environment:

```sh
for K in 1 3 32; do
  build/strix-deepseek41-prefill assets/model.gguf --rank "$R" --transport usb4-auto \
    --prompt assets/prompt.ids --rows 8192 --task-rows 2048,2053,8192 \
    --task-levels whole,layer,phase,finest --task-units "$K" --interleave 256
done
build/strix-deepseek41-prefill assets/model.gguf --rank "$R" --transport usb4-auto \
  --prompt assets/prompt.ids --rows 8192 --task-levels finest --task-budget 250 --interleave 256
```

This gate checks its existing logits/state/background-ID contract, not HTTP
cancellation or complete HTTP continuations. For the HTTP campaign, launch the
server on both nodes, keep request JSON and outputs outside Git, and use a fresh
server for the idle-arrival arm. The long request must exceed the direct-prefill
threshold and last long enough for the first unit to be observed:

```sh
build/strix-deepseek41-serve assets/model.gguf --rank "$R" --transport usb4auto \
  --context 16384 --http-port 8080
```

On the client, use `BASE` for the authorized HTTP origin and `OUT` for a private
output directory. Request files specify greedy streaming generation with the same
model and limits in every arm:

```sh
curl -fsSN "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  --data-binary @assets/long.request.json > "$OUT/long.sse" &
LONG=$!
# Run this recipe with STRIX_DS41_SERVE_IDLE_WHOLE=0 on both ranks (an idle whole piece has no fine units).
# After /api/status reports prefill.max_unit_ms > 0, while the long prefill is active:
curl -fsSN "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  --data-binary @assets/short.request.json > "$OUT/short.sse" &
SHORT=$!
kill "$LONG"  # disconnect the active long request at the next boundary
wait "$LONG" || true
wait "$SHORT"
curl -fsS "$BASE/api/status" > "$OUT/status.json"
```

Repeat with decoding streams already active, then with all slots occupied and
queued refill requests. Repeat cancellation before the first unit, mid-piece and
at piece boundaries, followed by a miss, partial cache hit, whole cache hit and
imported-state replacement. Compare every surviving request with its isolated
complete-ID/logit/state reference. SSE text and this curl smoke scenario alone
cannot establish exactness. Change one off switch per A/B arm and restart both ranks.
## Request retention and cache statistics

The [HTTP server](serving.md) accepts the same optional storage policy on
`POST /v1/chat/completions`, `/v1/completions` and `/v1/messages`:

```json
{"state_cache":{"retain":false}}
```

Absent means server policy; `true` permits ordinary retention; `false` allows hits
but prevents new prefix captures, host promotion of disk hits and publication of a
named turn's new frontier. Existing parked/published parent bytes remain unchanged.
The policy travels with queued single and batch jobs. It does not change token
selection, numerical profiles or scheduler inputs. A present field must be an
object containing boolean `retain`, otherwise the API returns HTTP 400 with
`invalid_request_error` and a field-specific explanation.

Authenticated `GET /v1/cache/stats` is available when prefix retention or named
session management is enabled, including prefix-only configurations. Existing
`ram_bytes`, `ram_budget`, `parked`, `disk_bytes`, `hits`, `misses`, `refusals` and
existing `engine` members remain. The additive `engine.state_cache` object uses
`StateCacheSnapshotV1` (`schema: 1`):

- `published`, monotonic `sequence`, and `age_ms` computed by the HTTP reader;
- `prefix_enabled`, `session_enabled`, `pool_present` flags;
- lifetime `prefix` counters, including token credit, capture/skip and eviction reasons;
- `named` hits, misses, refusals, parked count and no-store skips;
- `resident`, `host`, `disk` tier byte/segment/checkpoint/budget gauges;
- a reserved `pool` object whose fields are all zero with `pool_present: false`.

Session counters are zero when that feature is off. Host physical payload gauges
include registered buffers leased after directory eviction. Disk occupancy is
sampled by storage operations, never scanned by HTTP readers. Published responses
represent the last completed generation or management boundary; startup exposes
zero counters and configured budgets until the first publication. HTTP readers
load an immutable response without entering the generation runner, synchronizing
HIP or traversing payloads. This endpoint adds no observation arming behavior and
makes no changes to `/metrics` or `/api/status`.

See [prefix retention policy](prefix-state-cache.md) for budget fitting, fair/LRU
controls, exact boundary rules and the current qualification limit. The certified MTP
prefix path consumes the incumbent cold plan and resumes its whole-prompt cursor.
It captures asynchronously only at certified eligible boundaries. After native residency,
automatic admission fits `B = min(4 GiB, A/16, A - reserve)`, rounded down to 4 KiB,
using conservative available memory A and protected commitments in reserve. Context,
slot capacity and lazy growth never shrink. Other automatic configurations decline
by name and execute exactly as cache-off. Batch routes, sessions, serial CLI, YaRN
and other profiles remain unqualified for automatic reuse; explicit diagnostic
contracts stay separate. Refused RAM candidates add `plan_misses`, without accepted-hit
token credit.

Startup `qwen cache policy`, `--print-effective-config` and `/v1/capabilities`
report `cache_policy` requested/effective/source/reason/phase, including declines
and OFF. `/v1/cache/stats` includes that policy only while storage is active.
Inspection is allocation-free and pending (`effective` and B null); runtime reports
final admission or decline. The late deciding phase is `post-residency-ready`;
early terminal refusals use `pre-bridge-feasibility`. Batch policy requests
`l0-where-eligible` but declines unqualified families without changing scheduling.
Named-session storage is separately unqualified and never implicitly selects fixed
MTP or tiled-suffix arithmetic. Policy-selected requests keep their existing cache
bypass. See [automatic budget details](prefix-state-cache.md#controls-and-fitted-http-budget).

The stats endpoint returns the last immutable sample without entering the runner
or store. Startup seeds all legacy session fields and disk budget before listening.
Every completed request (including unnamed turns and refused operations) and
management operation publishes a sample. While generation is blocked, reads remain
nonblocking with respect to the runner and `age_ms` increases; a read never refreshes
`sequence`. These are last-sample gauges, not a synchronous live-store observation.
Ledger byte and segment gauges are read together. Eviction reason counters have
their own scope and do not sum to legacy `evicted`; explicit deletion leaves that
legacy counter unchanged.


### Prefix joining and restart qualification

The [certified prefix tier](prefix-state-cache.md#certified-restart-and-in-flight-joining)
can persist unnamed prefix checkpoints across process restarts. This is distinct
from named sessions. In-flight joining is on by default wherever the cache is on,
acts only on concurrent strict L0 certified batch routes, and uses the same
certificate and cold continuation as ordinary hits.
`--prefix-cache-inflight off` / `STRIX_PREFIX_CACHE_INFLIGHT=0` disables waiting;
`--prefix-cache-disk off` / `STRIX_PREFIX_CACHE_DISK=0` disables prefix disk reads
and writes; `--prefix-cache-durable off` / `STRIX_PREFIX_CACHE_DURABLE=0` disables
publication syncs. Effective config and capabilities disclose the guarded policies.
Automatic prefix budgets and batch L1 remain unqualified.

The native gate below requires a pinned native server command with model, MTP
receipt/state/reference assets, numerical settings, context, tiled prefill and an
explicit `--prefix-cache-host-bytes` budget. Keep all assets and receipts private.
The producer/joiner fixtures must share several full-T blocks and diverge before
their final prompt rows; the short fixture is unrelated. All must fit the context.
For T=8192, this experiment requires nesting off; a finer cache grid does not
qualify tail-to-T equivalence.

```sh
python3 tests/prefix_cache_gpu_gate.py \
  --producer assets/producer.ids --joiner assets/joiner.ids \
  --short assets/short.ids --timing --out "$PRIVATE_RECEIPTS/prefix-joining" \
  -- build/strix-hip-decode-token MODEL.gguf [PINNED_MTP_AND_PREFILL_ARGS] \
  --prefix-cache-host-bytes 4294967296
```

The driver runs cold references, mixed-arrival off/on/off ABA three times, and a
persisted producer followed by a new-process joining turn. It requires an actual
joining reuse witness and restart restore credit. Equality covers all token IDs,
every emitted raw FP32 vocabulary row through a coverage-counted SHA-256 chain,
prompt terminal logits and state, and final committed target/predictor state,
positions and generations/lineage. Missing fields or tripwire evidence fail closed.
It does not exclude predictor components to obtain a pass.

Repeat with partial terminal blocks/tails and shared-prefix divergences, no-store,
producer cancellation and immediate slot reuse, capture-credit refusal and service
admissions. Compare against cold at the identical numerical identity. With `--timing`, a second ABA x3 matrix disables diagnostic readbacks, checks
complete IDs against the exactness reference, and requires no slower producer,
joiner or unrelated-short median TTFT and no lower complete-workload throughput.
Keep capacity and startup settings fixed across arms; retain the private receipts.
No timing or native exactness claim is established by the host tests in this change.

Qwen `hc_output_wmma` is ON under `--profile fast` and `--profile turbo`; `--profile exact`, the bit-exact reference, resolves it off together with the FP16 WMMA prefill; a run with no `--profile` resolves the FAST preset (the model's `presets.default`, as `strix run` does), so the default keeps it on. `hc_output_wmma` passed a pre-declared confirmation held-out set; its NLL endpoint is measured against a rounding-equivalent control whose per-case movement is capped at +-0.02 nats/token (a bounded control allowance, not an unbiased estimate of the uncapped difference); the absolute NLL change vs the exact reference also passed (-0.37 % NLL/token, upper bound +0.38 %). The off switch restores the exact output path.
Controls are server-level only: `STRIX_PREFILL_HC_OUTPUT_WMMA=0`,
`--prefill-disable hc_output_wmma`, or config `prefill_disable = ["hc_output_wmma"]`;
master `STRIX_PREFILL_EXACT_FP16=1`, `--prefill-exact-fp16`, or config
`prefill_exact_fp16 = true`. Restart the server; request-level controls return HTTP 400.
Fast HC with this option is excluded from MTP and nested admission pending qualification;
ordinary MTP/HTTP profiles retain their existing arithmetic. OFF restoration compares logits
and seven state payloads to public main; compiled, lineage and cache identity bytes may differ.
