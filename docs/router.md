# strix-router: one engine per node, one address for clients

[Español](router.es.md)

When a model fits in the memory of a single node, run one full engine on each node and put `strix-router` in front.
Each independent worker keeps its own memory bandwidth and prefill capacity. Only HTTP crosses the link.
Models that need both memories expose one leader. Never register the two ranks as independent replicas.

The router is a separate binary. [Adaptive cluster serving](engine/serving/adaptive-cluster.md) adds an
opt-in, calibrated policy for two whole workers or a single sharded leader. Joint execution also requires
an explicit two-rank ownership binding. Ordinary workers keep their existing execution.

## Start

```sh
# on each node: the usual server, e.g. on port 8080
# on the node clients talk to:
strix-router --listen 0.0.0.0:8090 \
    --replica http://NODE_A:8080 --replica http://NODE_B:8080
```

Clients use `http://ROUTER:8090` with the same routes, bodies and credentials as before (headers pass through).

With `--description models/<name>.toml` the router first resolves the model's `[multi_device]` section with the
same resolver as `strix run|serve --device-count N`: it starts only if the model admits the `replica` form for that many
endpoints, and prints `effective-multi-device {...}` (form, ranks, wire, rule, reason). A model without the section,
or with one endpoint, is refused with the reason. `--profile exact|fast|turbo` sets the tier of that check.
Models whose whole engine fits one node declare the form: `inkling2-mini`, `qwen3.8-flash-next`, `qwen3.8-27b` and
`nemotron-3.5-bolt-e4b` (single + replica), and `hy4-flash` beside its pair forms, where only `--placement replica`
selects it.
Policy admission resolves each endpoint, refuses overlapping addresses (including scope and port), and requires a
distinct `worker_instance_id` from each worker's status route. The router keeps the socket address that reported
the ID for each worker. A later status poll excludes entries that report duplicate or missing IDs. Older workers
without this field can still be used without `--description`.

For scoped IPv6 endpoints, write `http://[fe80::1%25eth0]:8080` as a URI or `[fe80::1%eth0]:8080` as a bare endpoint.
A numeric scope is the local interface index.

## Placement (default)

1. A named session (`/v1/sessions/<id>/...`, header `X-Session-Id`, or body field `session_id`) returns to the
   replica that holds it.
2. Otherwise the replica that already saw the longest leading part of the prompt (hashes of 1 KiB blocks), unless it
   is more than one request busier than the other. Each block's hash covers the whole prompt up to it, so the
   deepest block the router still has on record is enough: a long conversation keeps its replica while other
   traffic replaces some of its earlier blocks in the table (`--affinity-entries` slots, a newer prompt replaces an
   older one).
3. Otherwise the least busy replica (`slots_busy + queue_depth` from each replica's `GET /api/status`, and the
   requests this router placed there and has not finished).

Sessions. A generation binds its session to the replica it runs on; the table holds `--affinity-entries`
sessions in sets of eight, and a new session replaces the least recently used one of its set only when the set is
full. Control requests never bind or move a session: a session command (`checkpoint`, `park`, `resume`) follows
the binding, and one that a replica answers with success binds the session there (this is how a restarted router
learns where a session lives); a command answered 404 binds nothing. `DELETE /v1/sessions/<id>` is sent to every
healthy replica, because a session that moved while its replica was away exists on both. The answer is a success
if any replica deleted it (the binding replica's first), else that replica's answer, else the first one;
`X-Strix-Fanout` carries the number of replicas that answered. A replica that is not healthy at that moment is
not reached and keeps its copy. Bindings live in the router's memory: after a router restart a session is found
again by its next successful command, or placed by load.

A replica that stops answering, or reports `failed` or `draining`, receives nothing new. A request is moved to
another replica only when its connection was refused, before any byte was sent; after that a failure is returned to
the client (502, or a stream that ends without its terminator) and never retried, so nothing is generated twice.

KV capacity: generation requests reserve `estimated tokens x KV bytes per token` on the replica they are placed on
until they complete, against that worker's reported `kv_bytes_free`. By default (the `optimal` preset, below)
the published worker credit is reserved while every healthy worker publishes one; `--kv-bytes-per-token 0` (and
`--preset incumbent`) leaves KV capacity out of placement. `--kv-bytes-per-token N` sets the bytes per token;
`--kv-bytes-per-token worker` takes the value a worker publishes in its status capacity (`kv_bytes_per_token`, the
largest among healthy replicas) and reserves nothing while none publishes one. A worker publishes
`kv_bytes_per_token` and `kv_bytes_total` beside `kv_bytes_free` when it serves from a shared KV pool: the pool's
size and its bytes per pooled position, rounded up (the DeepSeek V4.1 server started with `pool_positions`). A
worker that reports no free KV publishes neither, and with reservation on a worker whose free KV is unknown is
never chosen, so use `worker` only when every replica publishes the three fields (see `GET /api/status` on a
worker). The estimate includes the request's `max_tokens`, so with reservation on, a request larger than every
worker's free KV is answered 503. A named session receives a retryable 503 while its healthy holder
lacks room.

## Placement policies

The policies below are covered by host tests and by a two-node device receipt. The default preset (`optimal`)
turns on priced work, the idle-peer guard and the slot cap; each one keeps its own off switch, and
`--preset incumbent` restores the earlier placement as a whole. A policy changes only where and when a request is
forwarded, never what a worker computes.

| Switch | Off (`--preset incumbent`) | On |
|---|---|---|
| `--work-aware` / `--work-aware=tokens` | count requests | sum of outstanding token estimates per replica (the earlier meaning of `--work-aware`) |
| `--work-aware=priced` | count requests | expected milliseconds from two ledgers and two live estimators (below) |
| `--idle-peer-guard` | a busy replica keeps a shared-prefix request | an idle replica takes it, unless the busy replica is still clearly cheaper (below) |
| `--slot-cap` | forward past a worker's `slots_total` | never place more generation requests on a worker than its `slots_total`; the rest wait in the admission queue |

`--no-work-aware`, `--no-idle-peer-guard` and `--no-slot-cap` turn one policy of the default preset off.

### One switch: `--preset optimal` (the default)

`--preset optimal` turns on the three policies above together: `--work-aware=priced --idle-peer-guard --slot-cap`.
It also uses the KV credit that the workers publish (`--kv-bytes-per-token worker`), but only while **every**
healthy worker publishes `kv_bytes_per_token` and `kv_bytes_free`. If any worker publishes neither, the router
reserves no KV. This differs from an explicit `worker`, which never chooses a worker whose free KV is unknown.
`--preset incumbent` restores the earlier placement: count requests, no guard, no slot cap, no KV reservation.

An explicit switch of the same policy overrides the preset, wherever it appears on the command line.
`--preset optimal --no-slot-cap` gives the preset without the cap.
`--preset optimal --kv-bytes-per-token 0` gives the preset without KV reservation, and
`--kv-bytes-per-token worker` restores the stricter explicit meaning. The preset is the default since a two-node
device receipt qualified it; `--preset incumbent` is its off switch. `GET /router/status` and `--print-effective-config`
report `policy_preset` and `kv_reservation` (`off`, `config`, `worker` or `worker-if-every-worker-publishes`). At
startup the router prints the resolved policy as one `strix-router policy {...}` line.

```sh
strix-router --listen 0.0.0.0:8090 --preset optimal \
    --replica http://NODE_A:8080 --replica http://NODE_B:8080
strix-router --replica http://NODE_A:8080 --replica http://NODE_B:8080 --preset optimal --print-effective-config
```

### Idle-peer guard (`--idle-peer-guard`)

A busy replica that holds a request's prefix gives the request to an idle replica unless keeping it is clearly
cheaper.

- With `--work-aware=priced` the two replicas are compared on what differs between them: the prefill still ahead of
  the request on the busy replica plus the part of its own prompt that is not cached there, the cohort term and any
  difference in decode speed. The decode both would pay alike is left out. The busy replica keeps the request while
  that cost is below `--guard-cost-ratio` (0.85) times the idle replica's. So a conversation whose prompt is cached
  stays on its replica whatever its `max_tokens`, a request behind an unfinished prefill of the same prefix goes to
  the idle replica (two requests of a burst land one on each), and a prefix that is a small part of the prompt (a
  shared system prompt) does not hold a request.
- With the counting and token-sum policies the router sees neither phase nor price: the busy replica keeps the
  request only when the matched prefix is at least 16 blocks (4096 estimated tokens at the default block size).
- `--guard-min-prefix-tokens N` states the shortest matched prefix a busy replica keeps, for either case. The
  default `0` scales with `--block-bytes`: one block with the priced policy, 16 blocks otherwise.

### Priced placement (`--work-aware=priced`)

Each replica has a prefill ledger (prompt tokens placed whose first token has not arrived) and a decode ledger
(requests in flight). A request goes to the replica with the lowest

```
J(r) = (prefill_inflight[r] + (1 - cached_fraction[r]) * prompt) * prefill_ms_per_ktok[r] / 1000
     + (1 + cohort_dilation * decode_slots[r]) * output * ms_per_token[r]
```

Equal costs go to the replica with fewer requests in flight, then (pair launches) more free KV in 5 % steps and
more slots, then round robin.

- `--cohort-dilation X` is the decode slowdown per request already decoding on the replica. It is a property of
  one engine on one device, so the router carries no value for it: the default is `0` (decode is priced without a
  cohort term) and a deployment that has measured it states it.
- The two speeds are measured by the router on SSE generation streams (`text/event-stream`). The first **token
  event** of a stream moves its prompt from the prefill ledger to decode and gives one time-to-first-token sample;
  the span from the first to the last token event over the token events in between gives one per-event sample.
  A token event is an SSE event that carries output: an event named `*.delta` or `content_block_delta`, or an
  unnamed `data:` chunk whose `choices[].delta` holds non-empty `content`, `reasoning_content`, `reasoning` or
  `tool_calls`, or whose `choices[].text` is non-empty. Comment frames (`: progress {...}`, `: keepalive`), the
  events a worker sends before prefill ends (`response.created`, `response.in_progress`, `message_start`, the empty
  first chunk) and `[DONE]` are neither a first token nor counted. One event can carry several tokens, so the
  per-event estimate compares replicas that run the same execution; it is not a tokens-per-second figure.
- A generation request that is not an SSE stream (`"stream": false`, or a line-delimited stream) is placed and
  holds its slot, but gives no sample and stays in the prefill ledger until it completes.
  `GET /router/status` counts these as `unmeasured_generations`.
- A replica's first sample after the router starts, after the worker is replaced and after it returns to health is
  discarded (`--estimator-warmup-samples N`, default 1): the first request after a load is not a speed.
- An estimate that receives no new sample ages: after `--estimator-stale-placements N` (default 32) placements on
  other replicas while this one was idle it is priced like the fastest replica again, so it receives a request and
  that request's sample replaces the old estimate. One bad sample can therefore not keep a replica out of
  rotation. `0` never ages an estimate.

### Slot cap and admission queue (`--slot-cap`)

Only generation requests (`POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`,
`/v1/sessions/<id>/generate`, `/api/chat`, `/api/generate`) hold a slot. Every other request (`GET /v1/models`,
capabilities, cache statistics, tokenize, session commands and deletes) is forwarded at once and neither counts
toward the cap nor waits for it. Such a control request also records nothing: neither a session binding nor its
body as a cached prompt.

With every worker at its cap a generation request waits for a completion: at most `--max-queued N` requests
(default four times the healthy workers' slots, `0` = no queue) for at most `--queue-timeout-ms N` (default 30000),
then `503` with `Retry-After`. While requests are waiting, a new request joins the queue behind them instead of
taking a freed slot directly. The queue serves the shortest prompt first, and every waited millisecond counts as
`--queue-aging-tokens-per-ms X` (default 8) fewer tokens. The head start of a short prompt is bounded by half the
queue timeout, whatever the prompt lengths: a request can be overtaken only by requests that arrive in the first
half of its timeout, so a very long prompt is not starved by a steady stream of short ones.

## Launching from `strix serve --pair` and `strix-serve --pair`

Both launchers accept `--cluster`, `--replicas` or `--pair` with 2 to 64 distinct running workers.
The model must admit replica placement. For example, to route requests to four workers, run

```sh
strix serve qwen4-35b-a3b --cluster \
  --replica http://NODE0:8080 --replica http://NODE1:8080 \
  --replica http://NODE2:8080 --replica http://NODE3:8080
```

Both launchers start this binary with `--pair`, the model description, `--listen` (from `--host`/`--bind` and
`--port`) and all `--replica` endpoints. Every other router option comes from the router's own option
table (`include/strix/serve/router_options.hpp`), so a pair launch reaches the same switches as a direct
invocation. Pass router options before `--` (with `strix serve`) or after `--` (with either launcher).
Options the launcher sets (`--listen`, `--replica`, `--pair`, `--description`, `--profile`,
`--print-effective-config`) are refused there, and so are engine options. Give engine options to the workers.
`--placement replica` selects the declared replica form of a model that does not default to it. A router option
without a router launch mode is refused by name.

```sh
# recommended two-node launch (one worker per node, started with the same pack, tier and options)
strix serve qwen4-35b-a3b --pair --replica http://NODE0:8080 --replica http://NODE1:8080 --port 9000 \
    --preset optimal
strix-serve --model qwen4-35b-a3b --pair --replica http://NODE0:8080 --replica http://NODE1:8080 --port 9000 \
    -- --preset optimal
# inspect the command and the resolved policy without starting anything
strix serve qwen4-35b-a3b --pair --replica http://NODE0:8080 --replica http://NODE1:8080 --preset optimal --dry-run
strix serve qwen4-35b-a3b --pair --replica http://NODE0:8080 --replica http://NODE1:8080 --preset optimal \
    --print-effective-config
```

## HTTP and CLI parity

The router changes only where and when a request is forwarded. A worker behind it computes exactly what it
computes when addressed directly. Generation features are therefore configured on each worker, and the worker
resolves them with the same resolver as the single-request CLI of its family.

| Feature | CLI (`strix run`, engine CLI) | HTTP worker (`strix serve`, `strix-serve`, model server) | Through `strix-router` |
| --- | --- | --- | --- |
| `--profile exact\|fast\|turbo` | shared `strix::profile` resolver | same resolver; `strix-serve` and `strix serve` forward the tier | router admission tier with `--description`; workers keep their own |
| Bit-changing levers (environment and lever registry) | `strix::levers` / `envcfg` | same reader in the server process; serve/CLI parity gate `strix-serve-cli-parity-tests` | unchanged (bytes are passed through) |
| `--kv` precision | forwarded to the engine | forwarded to the engine | unchanged; with `--preset optimal` the router reserves the published KV credit |
| Drafters (MTP, DFlash, lookup) | on by default where the drafter is bound | same default on HTTP; per-family parity rows in the gate | unchanged |
| `--pair-mode` | `strix run\|serve` resolver | `strix-serve` resolver (same function) | start workers with it; the router refuses it |
| Pair exchange switches (`STRIX_*_XPORT_FMT`, run-ahead) | rank defaults resolver | the same resolver in the serve main | unchanged |
| `--loop` / `--loop-exit` | shared loop resolver | shared resolver; forwarded on every native handoff | refused (a worker option) |
| Prefix cache, sessions, sampling seed and temperature | not applicable or per request | per request on the worker | sessions and prefixes keep their worker (affinity) |
| Router policies | not applicable | not applicable | `--preset optimal` or individual switches; `strix serve --pair` forwards them |

## Check

- `GET /health`: 200 while at least one replica is healthy.
- `GET /metrics`: router-native Prometheus metrics (`strix_router_*` gauges, counters, and per-replica series). Scrape each
  worker's `/metrics` directly for worker-level `strix_*` series.
- `GET /router/status`: per replica health, capacity, requests in flight, both ledgers and both estimators, and how
  requests were placed (`by_session`, `by_prefix`, `by_load`, `by_fanout` for session deletes); the active policy
  (`policy_preset`, `work_policy`, `idle_peer_guard`,
  `slot_cap`, `kv_reservation`, `cohort_dilation`) and the queue counters (`queued`, `queued_total`, `queue_timeouts`,
  `queue_rejected`, `unplaced`, `unmeasured_generations`).
- Every forwarded response carries `X-Strix-Replica: <index>`; the answer to a session delete also carries
  `X-Strix-Fanout: <replicas that answered>`.

## Options

`--poll-ms` (status poll period, default 250), `--connect-timeout-ms` (2000), `--idle-timeout-s` (0 = none),
`--block-bytes` (1024), `--affinity-entries` (4096), `--max-connections` (256), `--status-target` (`/api/status`),
`--description` (none: no admission check), `--profile` (the model's `presets.default`),
`--kv-bytes-per-token` (0 = no KV reservation; `worker` = the workers' published value), `--preset`
(`optimal`), and the policy switches of the section above. Value options also accept `--name=value`.
`--print-effective-config` prints the resolved policy as `router` (with `--description`, beside the replica
admission) and starts nothing.

## Roll back

Stop `strix-router` and point clients at one node's server again. Nothing on the nodes was changed. To return to
the earlier placement without stopping clients for long, restart the router with `--preset incumbent` (or with the
`--no-*` switch of one policy).

## Limits

No TLS and no authentication of its own: bind it to a trusted interface, as with the servers. Response bodies are
passed through unchanged; with `--work-aware=priced` the router reads the SSE framing of generation streams to time
token events, and nothing else.
