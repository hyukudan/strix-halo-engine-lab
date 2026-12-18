# Two-node inference

Run one process on each node. Use the same pack, tier, model options, context
and slot count on both nodes, with ranks 0 and 1 and a transport supported by
the selected engine. The mode is a startup option for both generation and HTTP.
See [topology and rank placement](../topology.md) for links and device budgets.

## Choosing a mode

`--pair-mode=auto` exchanges the available memory of the selected devices
before loading their model owners. Each candidate uses the deployment
admission ledger. It pays for the selected weight pack, the state reservation
for the requested context and slots, workspace, staging, other mandatory
owners and the safety margin. The ledger admits optional cache capacity from
the remainder. It keeps the requested context and slots fixed.

| Value | Selection |
| --- | --- |
| `auto` | Run an independent replica on every node that can hold the whole model. In a mixed pair, the fitting node runs its replica and the other node is idle. If neither fits, consider the engine's split route and require its assigned owners to fit on both nodes. An engine without a split route reports that the whole model fits on neither node. |
| `replica` | Require an available whole-model worker and a fitting footprint. Each admitted worker serves requests independently. |
| `split` | Require the engine's bound tensor, expert or stage partition to fit on both nodes. |
| `disaggregate` | Prefill an admitted prompt on both nodes and hand the state to rank 0, which serves HTTP and decodes alone. Requires the whole model to fit on both nodes. Qwen binds it for HTTP serving; DeepSeek refuses it with `disaggregate executor unavailable`. See [prefill handoff](#prefill-handoff). |

Pass the same `--pair-mode` value on both ranks. The ranks compare the request,
the selected execution (pack, tier, numerical profile, bit-changing prefill
options and KV storage) and the resulting decision before either rank loads
weights. A difference stops both ranks with the cause.

Omitting the flag keeps the engine's existing launch behavior. An explicit
mode refuses a missing executor or a failed admission. In `auto`, if an engine
lacks a replica executor, its admitted split route may run and the receipt gives
the reason. The installed RAM rating is a capacity class. Free device memory and
the admitted owners determine the route. With `--print-effective-config`, the
process exits 0 exactly when the live launch would start a mode and 2 otherwise
(including a refused deployment plan, whose reason the `pair_mode` receipt
carries).

## Qwen4 replicas and paired prefill

At the same context and slots, a Qwen4 35B-A3B pack can fit whole on nodes in
both the 128 GiB and 192 GiB capacity classes. On each host, set `RANK` to
that host's rank and start its worker. Select a positive `--http-batch` cap
for batched workers, or `--http-batch 0` for one serial request slot. Prepare the
  [1207 sidecar and calibration IDs](../../models/qwen4-35b-a3b.md#start-http) on each host.

```sh
strix-serve --model qwen4-35b-a3b --asset ./qwen4.gguf --profile exact \
    --rank "$RANK" --pair-mode=auto --bind 0.0.0.0 --port 8080 \
    -- --transport usb4auto --context 8192 --http-batch 0 \
    --prompt-ids calibration.ids --generate 64
```

Give the two running workers to the [HTTP router](../../router.md) with `--replica` twice, or
send requests directly to an admitted worker. A mixed pair with one admitted
replica uses that worker's URL. The idle rank exits after its receipt.

```sh
strix serve qwen4-35b-a3b --pair --replica http://NODE0:8080 --replica http://NODE1:8080 --port 9000
```

The two-node router launch uses the router policy preset `optimal` by default; the commands below state it. `--preset optimal` sets priced
placement, the idle-peer guard, the slot cap and the workers' published KV credit, used only while every worker
publishes it. A two-node device receipt qualified the preset as the default; `--preset incumbent` restores the
earlier counting placement. Router options are forwarded from either launcher; see
[launching from strix serve](../../router.md#launching-from-strix-serve---pair-and-strix-serve---pair):

```sh
strix serve qwen4-35b-a3b --pair --replica http://NODE0:8080 --replica http://NODE1:8080 --port 9000 \
    --preset optimal
# the same through the server shell, and an inspection that starts nothing
strix-serve --model qwen4-35b-a3b --pair --replica http://NODE0:8080 --replica http://NODE1:8080 --port 9000 \
    -- --preset optimal
strix serve qwen4-35b-a3b --pair --replica http://NODE0:8080 --replica http://NODE1:8080 --preset optimal \
    --print-effective-config
```

With `--deploy FILE`, the worker resolves the deployment plan first and the
pair-mode decision charges the plan's context and slot count, both for
`--print-effective-config` (which then prints `pair_mode` and `deployment`) and
for a live launch. `--http-batch` is then optional: the plan sets the slot
count. A plan whose context differs from `--context` is refused with both
values; pin the same `context` in the manifest and on the command line. A
refused plan refuses every mode: inspection prints it with status 2, and a live
rank opens the control link and aborts it with the plan's reason, so its peer
stops with that cause. The HTTP worker then serves exactly the slot count the
decision charged: if HTTP admission resolves another count (for example under
memory pressure), the worker refuses to start instead of publishing a capacity
the receipt did not admit. See [the Qwen4 pack guide](../../models/qwen4-35b-a3b.md)
for the loader and drafter assets.

To run paired prefill on a single CLI request, use the separate
[Qwen pair-prefill launch](../prefill/pair-prefill.md). Its stages cooperate on
the prompt and the handoff can continue decode on one node. For example, with
`RANK` set on each node, run the same pack and prompt on both ranks.

```sh
STRIX_QWEN_PF_PIPE=1 STRIX_QWEN_PF_PIPE_DECODE=1 \
  strix-hip-decode-token ./qwen4.gguf --rank "$RANK" --transport usb4auto \
    --profile exact --context 32768 --prompt-ids ./prompt.ids --generate 32 --no-mtp \
    --known-prefix-window --known-prefix-full-rows --known-prefix-prefill-rows 2048
```

Before either rank starts a seam worker, both ranks exchange one wire
descriptor (version 3, the only version). It names the pipe form, the
interleaved map or the fingerprint of the two-stage cut, the frame count, the
fixed-tile hello and the post-prefill protocol (target-only or MTP state
handoff). Any difference fails on both ranks with the first differing field,
and so does a peer with an older descriptor. Two link facts are negotiated in
the same descriptor instead of compared. Each rank states its device transfer
request: seam pieces travel one way only when both ranks allow it, so
`STRIX_PAIR_LINK_ONE_WAY=0` on either rank selects the symmetric form on both,
and a device route against a host-only rank is refused on both ranks. Each rank
also requests the device CRC of routed pieces: it runs only when both ranks
allow it (`STRIX_PAIR_LINK_DEVICE_CRC=0` on either rank gives both the host CRC
of a routed piece). Each rank states whether its link verifies every delivered
byte; the seam omits its second host CRC only when both links do and every
routed piece keeps a CRC (host-only link, or the device CRC on both ranks),
otherwise both ranks keep the CRC. The Gemma4 pair and the Qwen resident pair
run the same rules on their link before the pipe starts, and the Qwen3.5 and
Hy4 host pipes the CRC rule (one link agreement, no descriptor of their own).
The MTP handoff fixes its pipelined prefix after the startup boundary (it
clamps the admitted prefix to its tiled plan). Before any local exit, solo run
or seam worker, both ranks vote once more on the link the boundary admitted
(no second connection): every MTP precondition refuses through that vote, and
both ranks take the same prefix (both solo when it is 0) or both fail with the
refusing rank's reason. It then runs the same agreement and accepts
`STRIX_PAIR_STAGE_MAP` only when it names its resolved two-stage cut. From the
moment a rank owns the pair link until the state handoff completes, an
exception on that rank aborts the link, so the peer stops with a cause. The
interleaved default map (`v = 3` at 2 to 4 windows) applies only inside the
scope its stage costs were measured on: the Qwen4 seam geometry, 2048-row
windows, the `exact` and `turbo` tiers and a USB4 link. Elsewhere the default
keeps the two-stage cut and prints `stage-map-default=v1 reason=...`.
`STRIX_QWEN_PF_PAIR_FOLD=0` turns off the capability HC fold inside pair layer
ranges. Single-node runs keep their capability set.

## DeepSeek V4.1 Flash

The HIP pair uses expert parallelism and can include tensor parallel attention.
For a pack that needs more than the usable memory of a 128 GiB node but fits
in the combined rank budgets, expect split serving. This command uses the
header-sized GGUF rows route, with optional peaks omitted from the example.

```sh
STRIX_DS41_PACKS=0 strix-serve --model deepseek-v4.1-flash \
    --asset ./deepseek.gguf --profile exact --rank "$RANK" --pair-mode=auto \
    -- --transport usb4auto --context 8192 --slots 4 --prefill-path rows \
       --no-dspark --cache-profile off --session-cache off
```

Use the rank-0 HTTP listener. On nodes where both EP2 ranks fit together (the
192 GiB class), the selector resolves `replica`: the replica executor runs both
ranks of the same split program in one process on each node, over the
in-memory pair, so a node is charged both ranks' weights, state, workspaces and
staging. After both ranks agree, they release the link, and each admitted node
serves the whole model on its own HTTP port (`--port`); put the two nodes behind
`strix serve ... --replica` as in the Qwen4 example, or behind
`strix-router --pair --description models/deepseek-v4.1-flash.toml --placement replica`
(the model declares the replica form without making it a default; each worker
publishes its execution identity, which the router requires to be equal). Inside
one process the decode exchanges take the communicator route: the device-waited
decode channel needs a device per rank, and the startup line says
`channel declined`. A replica executes the split
arithmetic, so it returns the split pair's tokens. A node that does not fit
idles after its receipt. An explicit `--pair-mode=replica` refuses on 128 GiB
nodes. In the replica executor `--prefill-rows auto` resolves to the fixed
in-process size; pass `--prefill-rows N` to choose it. Both ranks resolve `--deploy`
first, then compare their hello, which carries the requested mode, and then
select the mode with the plan's final context and slots. Inspection with
`--deploy` resolves the plan first in the same way, so it reports the geometry
the launch will run. A refused plan, or a manifest the deployment provider
refuses (for example a profile pin that differs from `--profile`), refuses every
mode in inspection and execution. A rank that refuses
any of these steps aborts the link, so its peer stops with the same cause. The [DeepSeek production guide](../../models/deepseek-v4.1/production-defaults.md)
covers the full split launcher and its assets. Drafter, heterogeneous stage,
vision, trellis and some cache options require additional peak accounting
before they can be used with the selector.

## Replica routing

The router places each request on one admitted worker:

1. A named session (a `/v1/sessions/ID` path, the `X-Session-Id` header, or a
   `session_id`, `session` or `conversation_id` body field) goes to the
   worker that holds it while that worker is healthy.
2. Otherwise the worker with the longest run of prompt blocks previously
   routed to it (prefix cache affinity; the router records a placement, not a
   confirmed cache entry), unless its load exceeds the least loaded worker by
   more than one slot.
3. Otherwise the least loaded worker. Load is the requests this router has in
   flight there, counted live, plus the reported busy slots and queue beyond the
   router's own in-flight count at that status probe (work placed by other
   clients). A request that finished after the last probe therefore no longer
   weighs on its worker; a front end without the probe count uses the larger
   of the two values. When the
   router tracks estimated work per request, it compares the estimated tokens in
   flight instead (untracked busy requests are priced at the arriving request's
   size) and allows the arriving request's estimated work as the imbalance
   threshold. Ties prefer more free KV and total slots, then the lower measured
   time per token.

With `--pair` or a model description, the router admits the workers before it
listens. Each endpoint must report its own `worker_instance_id`. Every worker
must also report the same `execution_identity`, which is the pack, tier,
numerical profile, bit-changing prefill set, Q4 pack, KV storage and the HTTP
request contract (sampling policy and acceptance, default max tokens, the
context a request must fit, model id and the constrained-output, selection, thinking-budget, logit-transform and
logprob switches). `--pair` requires the identity, and a description-only launch
requires it once any worker reports it. The router polls the status route. A
restarted worker with another instance is readmitted only with the admitted
identity. Otherwise it stays unhealthy and `GET /router/status` shows a
`refusal` on its row.

The identity is also checked on the connection that carries the work. The
router sends `X-Strix-Expect-Worker` (the placed worker's instance) and
`X-Strix-Expect-Execution` (the admitted identity) with every request and
drops those headers when a client sends them. A worker that is not that
instance, or no longer runs that identity, answers `409` with
`X-Strix-Refusal: worker-identity` before any work starts. This covers a
restart or a replacement at the same socket between two status sweeps. The
router then marks the worker unhealthy and places the request on another
admitted worker. If no admitted worker remains, it answers `503`. The worker's
status row counts these refusals in `refused_at_dispatch`. A worker that
verified the placement names its instance on the response head
(`X-Strix-Admitted-Worker`). The router relays nothing from a placed worker
whose response lacks that name: a worker built before this check ignores the
expectation headers, so the router stops reading (which cancels that request),
marks the worker unhealthy, counts `unverified_at_dispatch` and places the
request again. Run the same build on the router and both workers.

## Prefill handoff

`--pair-mode=disaggregate` runs the [pair prefill](../prefill/pair-prefill.md)
behind an HTTP listener. Both ranks load the whole model. Rank 0 owns the
listener, the local prompts and every decode step. For a prompt the pair rule
admits, both ranks prefill it over a whole-layer cut. Rank 0 runs the layers
before the cut and rank 1 runs the remaining layers and the head. Rank 1 then
hands its layer state and the terminal logits to rank 0. Rank 0 runs any
serial prompt rows and the decode on the whole model. The CLI handoff and the
HTTP route use the same shared transfer, `qwen_pp::handoff_overlap`.

On each host, set `RANK` to that host's rank and start the same command:

```sh
strix-hip-decode-token ./qwen4.gguf --rank "$RANK" --transport usb4auto \
    --profile exact --pair-mode=disaggregate --http-serve --http-batch 0 --no-mtp \
    --context 65536 \
    --known-prefix-window --known-prefix-full-rows --known-prefix-prefill-rows 2048
```

Send requests to the rank 0 listener. Rank 1 serves no HTTP. It waits for jobs
and exits when rank 0 shuts down.

### Admission

The pair-mode decision binds the executor only for HTTP serving within this
envelope:

- one request at a time (`--http-batch 0`) with greedy decoding;
- target-only decoding (`--no-mtp`; the drafter default is off for this route,
  and an explicit MTP option is refused);
- a tiled prefill plan with terminal logits;
- the eager target route with native rotary;
- fresh text prompts: no sessions, state import, prompt lookup, vision or
  explicit prefix cache.

The automatic prefix cache declines with `cache-conflicting-owner`. The ledger
charges each rank for the whole model, the serial state reservation and the
seam staging of the pair prefill. The MTP serving bridge is not charged.
Both ranks must fit, and the decision never lowers the context or slot count.
A launch outside the envelope is refused on both ranks. The reason is appended
to `disaggregate executor unavailable`, for example
`disaggregate executor unavailable: HTTP disaggregate decodes target-only;
pass --no-mtp`. A CLI launch is refused with the name of the
[pair prefill launch](#qwen4-replicas-and-paired-prefill)
(`STRIX_QWEN_PF_PIPE=1 STRIX_QWEN_PF_PIPE_DECODE=1`). That launch remains the
single-prompt CLI route. `--print-effective-config` with `--deploy FILE`
reports the decision as described in [receipts](#receipts-and-inspection).

### Routes, framing and failures

Rank 0 routes each request through the shared contract in
`strix/pair/disaggregate_serve.hpp`:

| Request | Route |
| --- | --- |
| The pair rule admits the prompt | `paired`: both ranks prefill, then rank 1 hands its state to rank 0. |
| The pair rule keeps the prompt on one node | `local`, with the reason the rule gives (for example `single-short`). |
| A prefix-cache hit | `local` (`prefix-cache-hit`). The Qwen route has no prefix-cache owner yet. |
| The pair link has failed or the pair is closed | `local` (`pair-link-lost` or `pair-closed`). |

The pair rule is the `choose_prompt_route` rule of the CLI route, applied to
the served tile size. Without a measured cost bucket, it pairs a prompt only
from a 28,672-row tiled prefix. A local request never writes to the link, so
local work never blocks rank 1. Rank 0 logs one line per request:
`qwen-disaggregate request route=... reason=... rows=... paired-rows=...`.

Each paired job starts with a 64-byte frame carrying a sequence number and a
prompt hash, followed by the prompt. Rank 1 refuses a skipped sequence, a hash
mismatch, a job outside the context or an unknown frame. Rank 1 acknowledges
each job after the handoff completes, so the next request starts on a quiet
link. Rank 0 sends an idle frame every 15 seconds while the link is idle, so
the transport timeout stays bounded.

Between the job frame and the acknowledgement, a rank that fails aborts the
link before it rethrows. Its peer stops with that cause instead of waiting.
The failed request returns an error. Rank 1 exits with the failure. Rank 0
keeps serving and routes every later prompt locally. On shutdown, rank 0 sends
a shutdown frame and rank 1 exits with status 0. If rank 0 exits without
sending it, the next receive on rank 1 fails and rank 1 exits with the cause.
Before the first job, both ranks compare a hello that carries the layer cut,
the state layout, the prefill execution and kernel identities, the vocabulary
and the native-tile-tail setting.

The executor reuses the link on which both ranks agreed the decision. It does
not open a second connection. This link moves seam pieces through host
staging. `STRIX_QWEN_PF_PIPE_CUT` pins the whole-layer cut, as it does for the
CLI pair prefill. `GET /v1/capabilities` reports the deployment as
`strix-pair-disaggregate/v1`: the pair-mode decision, the cut, the counts of
paired, local and failed requests, and the link state.

### Exactness and qualification

A paired prompt runs the same tiled cursor, native seam bytes and native state
bytes as the local route. Its tokens are intended to match the local route of
the same binary in the same tier. The reference is the local path of this route
(greedy, target-only), not the MTP serving route. Host checks
(`strix-pair-disaggregate-serve-tests`, `strix-qwen-pair-mode-disaggregate-tests`)
cover admission, inspection, routes, framing, keepalive, shutdown and abort
symmetry. Two-node device qualification is pending: the token, logit and state
digests of paired requests against local ones, and the device seam route. No
timing is claimed.

### Other families

DeepSeek V4.1 does not bind the handoff executor and refuses `disaggregate`.
Inkling 2 Mini has a two-rank prefill binary (`strix-inkling2-mini-pair`) for
one CLI prompt. In that binary, stage 0 relays its state to stage 1, and stage 1
decodes. The Inkling HTTP worker is a single-node service with no pair link.
Its model description declares no `prefill_decode` form, so
`strix-serve --pair-mode=disaggregate` refuses it by name. An Inkling HTTP
binding can reuse the shared contract with its `prefill_relay` route as the
paired prefill. In that binding, the head rank must own decode and the listener.

## Pair options by executable

Family options go after `--` when you invoke a launcher. Check the family
executable's `--help` for the values it accepts.

| Option | Where and what it controls |
| --- | --- |
| `--pair-mode auto\|replica\|split\|disaggregate` | Startup selection on the native HIP route, through one resolver in `strix run\|serve` and `strix-serve`. Qwen and DeepSeek V4.1 read the option and decide on the engine's own memory ledger; Qwen's server config also accepts `pair_mode`, and Qwen HTTP binds `disaggregate` ([prefill handoff](#prefill-handoff)). Every other family is resolved from its `[multi_device]` declaration: `replica` (and `auto`) starts the plain whole-model worker and writes a `pair-mode` receipt, for use behind [strix-router](../../router.md); a family that declares no such form is refused by name; `split` and `disaggregate` go to the planner's admission. |
| `--pair-form auto\|single\|replica\|layer-pair-serve\|tp2-resident` | Qwen resident layout and session ownership. See [resident pair forms](../prefill/pair-prefill.md#resident-pair-forms-after-the-prefill) for restrictions. |
| `--pair-cut L` | Qwen3.8 dense and Hy4 HTTP layer seam. Rank 0 owns layers through `L-1` and rank 1 starts at `L`. |
| `--pair-layout layer-cut\|tensor\|auto` | ERNIE served pair layout. `layer-cut` (default) keeps the resident lanes of the layer pair; `tensor` serves one lane with both ranks on all layers. Match both ranks. |
| `--pair-placement layers\|tensor` | Hy4 rank decode placement. Sets layer ownership or tensor sharding. |
| `--pair-receipt FILE` | Hy4 rank input containing measured placement bands. Use the same receipt on both ranks. |
| `--pair-split-tail auto\|PCT` | H3 Image schedules a second K/V exchange for the last percentage of rows. `0` uses one message. |
| `--pair-timing` | H3 Image prints accumulated GPU exposure per step. |
| `--pair-port N` | Qwen3.8 dense and Hy4 TCP pair link port. It is separate from the HTTP listener port. |
| `--pair-mbps N` | `strix-qwen-chain-plan` pair payload rate for the planner, in MB/s. |
| `--pair-decode-batch on\|off` | ERNIE packs ready decode slots into one forward per rank. On by default for `--world 2` with two or more slots; `off` restores one row per pass. Match both ranks. |
| `--pair-decode-shape auto\|grouped\|rotated` | ERNIE pair decode arrangement. See the [ERNIE pair guide](../../models/ernie-5.5-flash-preview/device-pair.md). |
| `--pair-model FILE` | Hy4 rank model description used by the placement binding. |
| `--pair-expected` | Hy4 rank, added by `strix` for a native pair launch: the rank refuses to run alone. |
| `--pair-round-costs FILE` | MiniMax serve input with measured mixed-round costs. Requires `STRIX_SERVE_MIXED_ROUNDS=1`. |
| `--pair` (router, `strix serve`, `strix-serve`) | Route requests to two running workers given with `--replica URL` twice. The workers must report the same `execution_identity`. The launchers forward every router option of the shared table (`include/strix/serve/router_options.hpp`), for example `--preset optimal`, `--slot-cap` or `--placement replica`, and refuse engine options. |

## HTTP and CLI parity

A replica worker computes what the same engine computes for a single CLI request. The tier, levers, KV
precision, drafter defaults, pair mode and exchange switches go through one resolver per family on both entry
points. `strix-serve-cli-parity-tests` gates the resolved configuration of every built family, and the
[router parity table](../../router.md#http-and-cli-parity) lists each feature. The router adds only placement:

| Entry point | Engine options | Router options | Inspection |
| --- | --- | --- | --- |
| Worker: `strix serve MODEL`, `strix-serve --model MODEL`, family server | yes (both ranks alike) | refused | `--print-effective-config` |
| Router: `strix serve MODEL --pair`, `strix-serve --model MODEL --pair` | refused | forwarded (before or after `--`) | `--print-effective-config`, `--dry-run` |
| Router: `strix-router` | not applicable | every option | `--print-effective-config` |

## Receipts and inspection

For a live startup, read the `pair-mode` JSON line on each rank. In
`--print-effective-config`, read the `pair_mode` object. Inspect without a
peer connection by passing `--deploy FILE` with the rank-ordered measured
inventory described in [deployment manifests](../../deployment.md). The local
probe replaces its manifest entry. An inspection without two valid device
observations reports `pending`; live startup obtains the peer's measurement.

Compare `requested`, `preferred`, `effective` and `reason`, then verify
`context`, `slots` and each node's `role` (`replica`, `split`, `idle`, or for
`disaggregate` `handoff-decode` on rank 0 and `handoff-prefill` on rank 1). Under `nodes[].whole` or
`nodes[].split`, confirm `free_bytes` covers `required_bytes + margin_bytes`
where `fits` is true. The same object lists weights, KV, workspace, staging
and free bytes left after admission. The split executor's `connected` and
`rank ...: weights ... loaded` lines confirm loading. The router's
`effective-multi-device` receipt and `GET /router/status` are available when
using its placement-aware launch. The status lists each worker's
`execution_identity`, `healthy` state and placement counters (`by_session`,
`by_prefix`, `by_load`), and the admitted `execution_identity` at the top level.

### Inspecting the 128 GiB and 192 GiB classes

Inspect with a manifest whose root `devices` array holds both nodes' measured
facts in rank order (see [deployment manifests](../../deployment.md)). Use
`mem_total_bytes` of the node class and `mem_free_bytes` from the measurement.
Then run each family with `--pair-mode=auto --print-effective-config --deploy
FILE`. Each family reports the following routes for these classes:

| Model | 128 GiB nodes | 192 GiB nodes |
| --- | --- | --- |
| Qwen4 35B-A3B | `replica` on both nodes | `replica` on both nodes |
| DeepSeek V4.1 Flash | `split` | `replica` on both nodes (both EP2 ranks in one process per node) |
