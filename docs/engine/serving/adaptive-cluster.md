# Adaptive cluster serving

Use `--adaptive-cluster FILE` to price generation requests at the [replica router](../../router.md).
The option is off by default. It leaves the worker's profile, drafter, context, prompt arithmetic and
cache admission unchanged. Omitting the option restores ordinary routing for independent workers.
A group that requires ownership leases must first drain and restart as independent workers.

## Choose the endpoints

- For two whole workers, confirm that both fit the full target, the active draft route and the
  configured capacity. Supply their two URLs. Plain workers support independent execution only.
- For a model partitioned for capacity, supply **only the leader** and set
  `memory_fit_single_node=false`. Its complete group supplies the service prices in `local_ms`.
  Omit `lockstep_ms` and pair prefill. Use the direct router command without the replica-only
  `--description` or `--pair` admission. The leader owns its usual rank protocol.
- A detachable pair requires a coordinated backend on both workers. The shared host protocol
  and binding hooks require an independently admitted worker on each rank.
  The DeepSeek V4.1 sharded launcher keeps a single leader and cannot detach.
  Do not point two independent workers at a shared transport.

Use the same execution identity on every endpoint. Keep the calibration private. These illustrative
values exercise the file format and carry no hardware qualification.

```json
{
  "version": 1,
  "execution_identity": "replace-with-the-exact-worker-status-value",
  "profile": "exact",
  "memory_fit_single_node": true,
  "local_ms": [10, 12, 14, 16],
  "lockstep_ms": [7, 11, 0, 0],
  "prefill_ms_per_ktok": 100,
  "pair_prefill_ms_per_ktok": 0,
  "long_prefill_tokens": 4096,
  "arrival_gather_ms": 0,
  "rejoin_dwell_ms": 100,
  "pair_setup_ms": 1,
  "min_gain": 0.03,
  "prefix_credit": 0,
  "defer_unprotected_prefill": true
}
```

```sh
strix-router --replica "$WORKER_A" --replica "$WORKER_B" --adaptive-cluster "$CURVE" --print-effective-config
strix-router --replica "$WORKER_A" --replica "$WORKER_B" --adaptive-cluster "$CURVE" --listen "$BIND"
```

Inspection parses the file offline. Startup checks distinct workers and pins the published execution,
group and rank assignment. With a description, the requested tier must agree with the resolved preset.
The pair launcher forwards the same option. Use priced work, a slot cap, positive queue aging and no scalar
dilation. Choose timeouts that cover legitimate prompt and ownership waits.

## What the scheduler compares

Prices at index `c-1` give milliseconds per **committed** token per user at width `c`, including
speculation, synchronization and padding. Calibrate by build, profile, context band, assets, device,
link and effective route. Use zero or an absent entry for an unqualified joint width. There is no
joint extrapolation. Independent placement uses a conservative serialized tail beyond the table.

For two like workers, the independent rate in tokens per second is
`1000(a/L(a) + b/L(b))`. Compare every calibrated split with `a+b=c` that fits each
worker's slots and KV. Prefer the highest aggregate rate and break ties by the smaller
worst-user gap. Also compare the unsplit cohort wherever it fits.
The joint rate is `1000c/P(c)`. Entry must clear the configured gain margin against the independent
rate, the slowest independent gap and one whole cohort. The comparison charges setup and lost
prefix savings across the requested output, and a measured prefill difference when supplied.
The incumbent is retained inside the margin. A live local cohort stays local until a verified
regrouping. A joint cohort with multiple live lanes drains down to one lane before a split.

An idle detachable pair may wait once for a burst. Set `arrival_gather_ms` to an explicit budget
no larger than half the admission timeout. Zero, the default, adds no delay. Charge any gather to
time to first token, including on lone arrivals. A shorter or different request ends the wait.
The existing queue can price equal-sized short requests together, even across a width where DP
would win in isolation. Each intervening joint width must have a price and beat one worker.
The projection checks both slot and KV limits and charges the pair for serialized prompt work.
Each request still needs its own reservation. Queue order and session pins remain in force.
The last decision reports `requests` for current demand and `priced_width` for this projection.

The router scores each landing by outstanding prompt work, the unmatched prompt, marginal decode
cost and the slowdown imposed on existing users. Pins and capacity take precedence. A byte match
earns only the fraction set by `prefix_credit` in [0,1] and always leaves a suffix. The worker's
prefix directory still verifies actual state. Turn the credit off for a binding with no cache reuse.

A long, uncached prompt normally runs to completion on an idle worker. Joint long prefill needs a
positive `pair_prefill_ms_per_ktok`. Setting optional `allow_ring_prefill_dp_decode: true` (default
`false`, omitted from emitted JSON when false) lets the scheduler recommend decoupled `window_ring`
prefill with independent decode on a single idle request whose prompt reaches `long_prefill_tokens`,
even when lockstep decode loses or falls inside the deadband (including after a confirmed split).
It requires positive `lockstep_ms[0]` and `pair_prefill_ms_per_ktok`, an idle peer, and a ring
prefill time (including `pair_setup_ms` when inactive and `prefix_saved_ms`) that beats local
prefill by more than `min_gain`. The `prefill_ring: true` field emitted under
`adaptive_cluster.last` is currently advisory: `ReplicaProxy::place` continues to dispatch `local`
until the worker execution protocol supports reserving the peer for ring prefill with independent
decode. With busy workers the router favors an effective bounded phase
program in FAST or TURBO. The idle guard grants credit only to plain completion token arrays
with explicit zero temperature, no session, selection policy or prefix hit, and an exact row
count within the worker's `phase_prompt_rows`.
An absent or zero limit gives no such credit. The decoder still checks each lane's route, sampling
and prefix eligibility. Otherwise the router waits for an idle landing. Lower priority jobs can use
the other worker. Cancellation and timeout release the hold. Setting `defer_unprotected_prefill=false`
prices the interference and permits busy placements. This switch cannot turn on co-forward.
Capacity-sharded leaders retain their own [step budget](row-budget.md).

## Ownership and observation

Only the forward owner can change a running group's participation. Bind `ClusterHandoff` to both
ranks with one generation. Each binding supplies a `ClusterReplicaPlan` from its admitted
execution and state plans, attesting whole weights, KV and recurrent state. Checkpoint
execution and layout must match that plan. Install `ReplicaOptions::handoff`, call
`ReplicatedCohort::bind_handoff(hooks, queue)` before session construction, and supply
`bind_cluster_admission` with the live peer identity, an exclusive reservation authority and a
bounded control path for the follower to request a split. The queue and callbacks must outlive
admission. Serialize device reservations against incompatible grants. Reserve all needed slots
and KV before publishing a grant. A split retires the duplicate reservation only after publication.

For a replicated cohort, `bind_cohort_ownership` installs the same coordinator
on the control loop and the worker endpoint. The worker must publish its execution
identity and independent capacity. It must own the complete draft state when
drafting is enabled. A distributed lane store and a detachable cohort cannot share
an ownership epoch. The DeepSeek adapter checks the worker's rank and admitted
width. A curve for C=2 through C=8 prices concurrent requests. A joint cohort
must drain to one live lane or idle before a split. Host fixtures use synthetic
prices and complete state doubles. They grant no model or hardware qualification.

The shared admission hook pins each independent request before calling the reservation callback.
The pin lasts through final lane cleanup, including client cancellation. A join declines if either
rank has such a pin, even for queued work with no device state yet. Once the join starts, local
admissions wait for its outcome or time out. Reading the old role alone during staging could
otherwise grant both owners access to the follower. The original joint request can continue
locally after a split and becomes eligible for rejoining once the independent work retires.

At a committed step, stop launches, drain replay and transport work, and validate both checkpoints.
The two control votes compare the incarnation, round, epoch, target, request, position, numerical and
layout identities, canonical state and continuation. The leader checks the scheduler's live count.
Reserve zero for missing fingerprints. An idle checkpoint has execution and layout identities only.
A live checkpoint also requires a nonzero request, frontier, state digest and continuation digest.
The adapter must verify complete local weights,
KV, recurrent and auxiliary state, draft and selection frontiers and the active graph. EXACT additionally
requires bitwise local equivalence. Stage all fallible work before acknowledgment. Publication
is a nonthrowing gate switch under the coordinator lock. Admission checks the committed epoch
and transport failure state again when a queued job reaches the cohort.
Both ranks need a timed, abortable control link. While detached, a dedicated leader thread
sends control-only heartbeats and yields the link before a join or stop. The follower's
independent queue may use the device only after publication. A stale local shadow needs separately
priced catch-up or a fresh cohort. `cluster_rejoin_worthwhile` checks idle availability, dwell,
remaining work, margin and restoration cost. After a confirmed split, `rejoin_dwell_ms`
defaults to 100 ms. Set it to zero to disable the wait. Only a verified ownership and epoch
response or a consistent two-worker status sweep confirms a transition. A protocol fault
aborts the group.

The follower capacity snapshot includes joint replicas in physical busy slots and subtracts
their storage from free KV. Publish that subset as `shadow_slots`, `shadow_kv_bytes` and
`shadow_epoch` in the same snapshot. The router reconciles the shadow against its leader
within the matching joint epoch, so each request contributes once to crossover demand.

`GET /router/status` separates proposed decisions, acknowledged modes, ownership refusals,
deferrals and recent prices under `adaptive_cluster`. The counters for changes and holds describe
admissions. `replicas[].cluster_status` reports the last polled physical ownership, epochs, splits,
joins and protocol bytes when the binding publishes them. The control byte count covers the votes
only. Measure the operation header and any restoration separately. A verified pre-work joint
refusal allows one local attempt. A successful response with a missing ownership acknowledgment
fails closed without replay. `X-Strix-Cluster-Mode` describes the accepted placement at dispatch.

## Capture evidence

```sh
python3 tools/bench/adaptive_cluster.py --dry-run
python3 tools/bench/adaptive_cluster.py --collect-prices --solo "$SOLO" --joint "$JOINT" \
  --prompt-file "$SHORT" --long-prompt-file "$LONG" --run-info "$INFO" --out "$OBSERVATIONS"
python3 tools/bench/adaptive_cluster.py --url "$CANDIDATE" --baseline "$BASELINE" \
  --prompt-file "$SHORT" --long-prompt-file "$LONG" --long-tokens "$ROWS" \
  --rounds 3 --run-info "$INFO" --out "$CAPTURE"
```

Use new private output files. The run-info JSON contains `build`, `profile` and a two-entry `nodes`
array with `hardware`, `power`, `kernel` and `amdgpu_iommu_perfopt` on each node.
For exact input lengths on completions, replace the text options with `--prompt-ids-file` and
`--long-prompt-ids-file`. Each takes a JSON array of unsigned token IDs. The adaptive router counts
these rows directly and the client checks the returned usage. Text and chat inputs remain estimates.
Use `--concurrency` to collect every width needed by the table. Do not fill missing widths with predictions.
All static and router arms must publish the same execution identity and a numerical profile
matching run metadata. A standard worker identity supplies its tier directly. Other workers
must publish the profile in status or cluster metadata. BASE uses the exact route.
Static collection takes either or both static owners. It requires committed publication timestamps
and uses the common active interval on each owner. An empty interval yields no price. Control cold
and warm reuse separately. Prompt time to first token includes queue and first-output cost.
The optional `--require-emissions` and `--require-split` checks demand committed timestamps and
matching physical split counters, respectively. Use the latter only for a predicted split.
The client checks complete output ID digests before timing. Keep native state, logit, route,
quality and full-workload evidence separately. A completed host test or a price estimate alone
cannot qualify a mode.
