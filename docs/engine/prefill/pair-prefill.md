# Pair prefill and rank-0 continuation

Pair handoff is explicit: set `STRIX_QWEN_PF_PIPE=1` and `STRIX_QWEN_PF_PIPE_DECODE=1`,
then launch one process per rank with `--rank 0|1`. The transport default is
`usb4gpu` with the production size router; `--transport usb4auto` (or
`usb4-auto`) restores host-only. New direct seam bitwise/TTFT gates are pending;
the measurements below used the previous host path. See the
[transport decision](../../coord/transport-routing.md).
Use identical binaries, model assets, prompt IDs, numerical options and capacity.
Qwen4 MTP handoff uses the [qwen4-1207 sidecar](../speculative/mtp-native-cli.md) on every tier.
The default pair chunk is 4,096 rows where admitted. Session save after a
two-node prefill requires a prompt length that is a multiple of the chunk size.
Measured on two nodes over USB4 (release check of the merged code, one fresh pair per run): tokens, full
logits and final state equal the single-node run at 32K, 128K and an odd 32,771-token prompt. Prefill
32K **12.1-12.3 s (~2,660-2,710 tok/s)** vs 19.2 s on one node; 128K **46.5-46.9 s (~2,800 tok/s)** vs 79.8 s.

The resolver runs short requests entirely on rank 0, without a seam or
handoff. Otherwise it pipelines a legal prefix, restores full-model execution
on rank 0, and consumes the suffix before generation. Plain prefixes require
full tiles or a >=16-row multiple-of-eight tail. MTP also respects its actual
owner ladder; its continuation uses the existing predictor/session frontier.
Rank 1 exits after its work. A loaded layer/transfer cost bucket compares serial
and pipeline estimates including handoff. Without one, the provisional crossover
is 28,672 rows: the available 32K/128K end-to-end savings fit crosses at 24,907,
rounded up on the measured 4,096-row grid. Remeasure this threshold with 4,096-row
chunks and the new handoff; it is an estimate, not a short-context speed claim.

Seam packing fences the D2D snapshot before source arenas can be reused by
independent streams. Diagnostic files use an owned copy of authenticated staging
bytes. Final-state wire v2 uses two pinned 16 MiB slots, a separate copy stream,
CRC32C per piece and one completion ACK after all H2D installs. When the pair's link
agreement elides the seam CRC (both links verify every delivered byte), the handoff
pieces carry a zero CRC word on both ranks instead of a second host CRC32C pass over the
state (`qwen_pp::handoff_checksum`); the agreement is the same on both ranks, and a
rank pair that did not agree fails with a CRC mismatch. Both ranks must
use this wire version. Memory overhead is 32 MiB pinned host per active handoff.

## Pair startup boundary

Every pair rank, with or without `STRIX_QWEN_PF_PIPE_DECODE`, resolves its route and
checks the tile rule first. Then both ranks open the link and exchange one admission
record (`pair_rank_startup` in `include/strix/pair/wire_mode.hpp`). The record holds the
post-prefill protocol, the pipelined prefix (0 means solo), the prompt rows and a
status. The status is ok or a refusal: route validation failure, unaligned prompt
suffix, tiling refusal or startup error. A refusal or difference on either rank stops
both ranks at this exchange with a named error. Only an agreed solo route lets rank 1
exit. A missing peer fails at the transport connect deadline. The wire-mode exchange
before the first pipe worker is unchanged. The MTP prompt handoff re-cuts that route to its
tiled plan and votes once more on the same admitted link (`pair_handoff_vote`): both ranks
take the same final prefix (an agreed 0 means both solo) or both fail with the refusing
rank's reason, before any pipe worker or fixed-tile hello.

## Fixed native tiles for pair qualification

Set `STRIX_QWEN_PAIR_FORCE_PIPELINE=1` on both ranks of the explicit handoff
route to compare placement using the one-node tile size. Use the same
`--known-prefix-prefill-rows` on all arms. Leave the pair chunk unset or set it
to `legacy` or to that same row count. The prompt must be fresh and contain at
least two full tiles. Both ranks agree on the prompt, model, layer cut, frame
plan and execution identities before the first seam. The ordinary pair policy
still applies when this switch is off.

`STRIX_QWEN_PAIR_NATIVE_TAIL=1` is a FAST and TURBO experiment. On the explicit MTP
handoff route it requires forced native tiles. On resident layer pairs the same
prefill check applies to CLI and HTTP requests. Where two or more full tiles
fit, the solo cursor must agree on every native frame and on the boundary of the
serial suffix. Both ranks must use the same setting. Device qualification is pending.

For the opt-in Qwen4 35B-A3B descriptor, the seam is 20,496 bytes per token.
At a whole-layer cut of 20, each stage executes 15 recurrent and five
attention layers. The prefill handoff gathers the second stage's state and
terminal logits into rank 0. Generation after the handoff is local to rank 0.
The switch is intended for identity and timing measurements. Native speed
and identity require the full model gates. For concurrent HTTP requests on
two independent Qwen workers, use [the replica router](../../router.md).

## One-way seam pieces on the device route

With `usb4gpu`, a seam piece above 64 KiB is eligible for a one-way transfer only when
the communicator admits a pure device route and the device backend supports it
(`dist::Communicator::transfer`). The sending rank posts no receive and the receiving rank
no transmit. An existing early receive is retired once through a symmetric scratch exchange;
subsequent one-way pieces do not prepost another receive. The receiving GPU checks the
in-band identity and word checksum of the frame as for a symmetric exchange, and the
sender's operation completes only against the receive its peer posted.

The seam CRC-32C of such a piece is computed on the device at both ends
(`xport::DeviceCrc32c`: one digest per 64 KiB span, folded on the host), so the piece is
neither copied to the host by staging on the sender nor read back by staging on the receiver.
This does not exclude host copies inside the transport's fallback. The value is the
host CRC-32C of the same bytes, bit for bit; the control stream (piece CRC, whole-frame CRC,
consumption ACK) is unchanged; native logit equality remains pending. Pieces of 64 KiB or less and the
host-only transport keep the host path.

`transfer()` is one way on every communicator route: on a host route the sender sends and
the receiver receives and checks the trailer; on a mixed route the host head and the device
tail each go one way at the same time. The default route table sends sizes from 1 MiB up to
the communicator's host capacity over the host route, and this link's host capacity is one
full 16 MiB seam piece: under the default table every full seam piece therefore takes the
host route, pieces above 64 KiB and up to 1 MiB take the device rings, and the mixed route
serves only sizes above the capacity (none on this link). `STRIX_DIST_ROUTE` (the same value
on both ranks) selects another table, for example `gpu` for a comparison of the device route. No scratch payload travels in the unused direction and no early
receive is posted. Only a device engine without a one-way form declines, and the piece then
takes the symmetric fallback. Selecting `usb4gpu` alone does not establish a copy-free
transfer (the mixed share is staged on the host); inspect the route table and actual
one-way/byte counters.

`STRIX_PAIR_LINK_ONE_WAY=0` restores the symmetric exchange (a full-size scratch payload in
the unused direction). The ranks agree the mode before any piece (`agree_wire_mode`, or
`agree_link` for a session without a wire descriptor): one-way only when both allow it, so a
one-sided `=0` makes both ranks exchange symmetrically. Setting `STRIX_PAIR_LINK_DEVICE_CRC=0`
on either rank selects host CRC on both ranks for routed pieces.

On a one-way host route with host CRC and no sender recheck, the communicator copies
the device snapshot into pinned memory once. It uses the same CRC32C for the piece
prefix and the transport trailer. The receiver still checks the delivered bytes.
Sender rechecks, mixed routes and symmetric exchanges retain separate staging.
The host-only `usb4auto` link sends directly from the pipe's staging.

The run prints one `qwen-pair link:` line. `pieces`, `one-way` and
`device-tx-bytes` / `device-rx-bytes` count the device exchange's own operations. The
`host-route-*`, `gpu-route-*` and `mix-route-*` fields count every routed piece by the path its
size took in the route table (`strix/pair/piece_routes.hpp`). Host-route pieces can account
for all traffic even when the device link is open. The `transport routes:` line at startup
states the table and the route of a full seam piece.

The link is shared (`pair::DeviceLink`, `src/xport/pair_device_link.hpp`). The Gemma 4 pair
uses it too: its default transport stays `usb4auto` (host path, unchanged), and
`--transport usb4gpu` uses the same admission, fallback and device CRC rules
(its receipt line is `g4-pair link:`).

Both switches default ON in the implementation; native execution qualification is pending.
Host fold arithmetic and vector-backed staging tests do not execute `DeviceCrc32c`,
`Communicator::transfer` or GPU queues. Qualification requires native CRC comparisons,
both directions, multi-chunk transfers, slot reuse, preposted-to-one-way transitions,
host/mixed fallback, independent CRC OFF settings and failure teardown, with actual
route/byte counters and complete token, logit and state equality for the workload.
Kernel compilation alone does not establish these gates.

## Stage balance, seam copies and the pair timeline

`STRIX_PAIR_TIMING=1` prints one `pair-timing` line per chunk and rank and a per-rank sum
(the shared `strix::dist::PipelineTimeline`): chunk span, seam acquire wait, producer fence,
seam pack/load, and the progress thread's D2H wait, CRC, wire, ACK wait, header wait and H2D
wait; the state handoff is the last row. Spans are host clocks of blocking calls; the
producer fence is where the host waits for the chunk's GPU work. Off, it adds no work.

Measured with it (4,096-row chunks, 32K, two nodes, host USB4 path): per chunk the
seam costs CRC 4-5 ms, wire ~18 ms for 105 MB and an ACK wait of ~4 ms; rank 0 never waits for
a frame slot. The seam is therefore not the limit. What is: stage A (layers before the
cut) also runs the embedding/PLE prelude, so with the even 24/24 split it is the slower stage.
The default cut is now **23** (`cut-source=measured-default`); `STRIX_QWEN_PF_PIPE_CUT=24`
restores the even split. Cut sweep (logits bitwise equal to the single-node prefill in every
arm): 32K 24: 12.44/12.51/12.50 s, 23: 12.08, 22: 12.31, 21: 12.63/12.65, 20: 13.00;
128K 24: 49.36/50.15 s, 23: 47.55/47.53.
The 40-layer contract (Qwen4) defaults to the even whole cut **20** (also `cut-source=measured-default`): its
two-node device receipt measured it faster than the depth-scaled cut 19 at 32K and 128K with tokens identical to
one node. `STRIX_QWEN_PF_PIPE_CUT=19` restores the scaled cut. Unset, the pair transport is the USB4 host path
(`usb4auto`); `--transport usb4gpu` selects the device exchange.

Stage accounting. Stage B's host thread returns from a chunk ahead of the device, and the
device tail of each chunk (150-170 ms with 4,096-row chunks) used to drain inside the wait for
the next frame. Stage B therefore looked about 1.1 s cheaper per 32K prompt than it is, and the
pipeline looked unbalanced with an idle second stage. A kernel trace of stage B at cuts 22 and
23 shows the same time for every kernel, including the first layer after the seam: one more
layer costs stage B exactly one layer. Stage B now drains before it waits for a frame:
`exposed-seam-wait-ms` is true idle time, `gpu-drain-ms` on the same line (the `seam-fence`
column of `STRIX_PAIR_TIMING=1`) is the device tail, and the chunk time is the stage's real
work. The total is unchanged (both had to finish before the rows are scattered): 32K
11.61/11.68 s against 11.60/11.69 s, logits bitwise equal. With the honest numbers the stages
at cut 23 are 10.0-10.1 s (A) and 10.2 s (B) at 32K: the default cut is within 1 % of an
ideal split, so the remaining pair time is the pipeline latency of one chunk, not balance.

Half-layer cut. `STRIX_QWEN_PF_PIPE_CUT=N.5` cuts inside layer N, after its attention
sub-block: stage A runs the attention of layer N and stage B its expert half. The seam row is
the same object (four streams, the mix output, four coefficients; 25,616 bytes), taken at the
feed-forward hyperconnection mix instead of the attention mix, and the sequence state of
layer N stays with stage A in the handoff. Logits and the tokens generated after the handoff
are bitwise equal to the whole-layer cuts. Measured at 32K: 22.5: 11.82/11.85 s, 23:
11.61-11.69 s, 23.5: 11.84 s, 22: 12.08 s, so the default stays 23; the half step is for
prompts and models whose layer costs put the balance point inside a layer. Since the length
chunk policy and the faster QSA kernels the half cut 23.5 wins below 64K and loses at 128K
(stage B holds 7 of the 12 QSA layers; the attention block it hands over, ~0.3 s at 32K and
~1.65 s at 128K, is smaller than the stage gap below 64K and larger at 128K), so without an
explicit cut or a costs file `qwen.pair_half_cut` (`STRIX_QWEN_PAIR_HALF_CUT`, auto: on below
65,537 context tokens; `0` keeps 23, `1` forces 23.5) picks it per prompt (`cut-source=
measured-default-half`). Measured exact / FAST ms, 23 vs 23.5: 8K 3,320 / 3,051 vs 3,285 / 3,003;
32K 11,176 / 10,111 vs 11,105 / 10,023; 64K 21,604 / 19,634 vs 21,512 / 19,369; 128K 42,489 /
38,123 vs 42,714 / 38,404; logits identical.

The length policy prices frames with the calibration of the pair it was measured on (48 layers,
hidden 2,560). For another model geometry each term is scaled from the two model contracts: row
work by layers x hidden^2, the per-chunk fixed cost by layers, the seam latency by seam row bytes
and the per-row hand-off by layers x hidden. The startup line `qwen-pair cost-model source=...`
names the source: `calibrated`, `geometry-scaled` (a prediction until that pair has its own
receipt) or `measured`, when the costs file carries a `pipeline` object with `fixed_ms`,
`ms_per_row`, `seam_ms`, `handoff_fixed_ms`, `handoff_ms_per_row` and `single_ms_per_row`.

Two opt-in switches change the frame schedule, not the arithmetic; both ranks must set the same
values. `STRIX_QWEN_PAIR_OWNER_TILE=native` keeps the one-node tile owner on each rank and runs
every seam frame as a partial block of it instead of compiling a frame-sized owner (default
`frame`). `STRIX_QWEN_PAIR_FIRST_FRAME=<rows>` (a multiple of 128 below the chunk) or `auto`
runs a shorter first frame; `auto` takes the cost model's choice, which is none while the stage
split is balanced or unmeasured, because the idle time of a balanced pipeline is one stage of its
largest frame wherever that frame sits. Both need a prompt whose pipelined rows sit on the
128-row block grid, are refused with `STRIX_QWEN_PAIR_FORCE_PIPELINE`, and are ignored under the
baseline. Neither has a device receipt yet. A costs file
(`STRIX_QWEN_PF_PIPE_COSTS`) may add an `attention` object next to `layers` (per-layer cost
of the attention sub-block, same units); only then does the cost model also offer half-layer
cuts. The cut type and the half-layer balance are shared code (`strix/pair/pipe.hpp`,
`strix/pair/balance.hpp`) for any engine whose layers have two residual sub-blocks.

A costs file also prices the interleaved (v > 1) default map: the per-layer rows of the bucket,
the head over one window and the measured frame hop (`fixed_ms`, `transfer_ms_per_row`) feed the
shared `pair::stage_cost_from_layers`. The interleaved stage executor runs whole-layer stages and
refuses a half cut (`stage maps run whole-layer cuts`, also for an explicit `STRIX_PAIR_STAGE_MAP`
such as `0,6,12,19.5,26,33,40`), so the default map offers no half cut
(`pair::stage_maps_run_half_cuts` is false and the line prints `half-cuts=off`). The half-layer
search `pair::balance_map_wall_halves` is host-tested for the executor that will run them; with no
legal half cut it returns exactly the whole-layer map. Before this, a costs file turned
interleaving off. The `qwen-pair stage-map-balance=` line names `costs=measured-bucket|compiled`
and `half-cuts=on|off`. Calibrate a model of another depth with
`tools/qualification/qwen_pair_costs.py --layers N` (40 for Qwen4 35B-A3B). The map only
reschedules windows, so every bit stays the same. The speed effect is a prediction until a pair receipt
with the calibrated file exists.

The seam pack (rank 0) and scatter (rank 1) moved each chunk's rows with 3 x 4,096 small
device copies (~27 ms per chunk on each rank). They now use one strided copy per component
(same bytes).

The remaining distance to 2x is structural for a two-stage layer pipeline: wall time is
about (single-node time with the pair's chunk size) / 2 x (1 + chunk / prompt), plus the
state handoff (0.11 s at 32K, 0.4 s at 128K). A different first or last chunk size does not
shorten it (the largest chunk sets the fill plus drain), and smaller uniform chunks lose
more per-node efficiency than they save (single node at 32K: 4,096-row tiles 20.6-21.1 s
vs 19.0-20.0 s with 16,384-row tiles, all bitwise equal).

## Prompt-bound MTP golden and replay

Keep the qualified asset/provenance/window argv in private
`assets/mtp-qualified.argv`, exactly one argument per line. It includes `--mtp`
and all required sidecar/target pins, policy and device budgets, but excludes the
model, prompt, pair flags, golden options and the two host-file budgets below.
Preserve its numerical options for every command. No private asset values are
published here. These Bash arrays spell the complete launch assembly:

```bash
mapfile -t MTP < assets/mtp-qualified.argv
COMMON=(MODEL.gguf --prompt-ids assets/prompt-32768.ids --context 131072 --generate 128
        "${MTP[@]}" --mtp-golden-max-bytes 34359738368 --mtp-replay-host-bytes 35433480192)
# Single-node capture; the destination must not already exist.
env -u STRIX_QWEN_PF_PIPE -u STRIX_QWEN_PF_PIPE_DECODE -u STRIX_QWEN_PF_LAYER_RANGE \
  strix-hip-decode-token "${COMMON[@]}" --mtp-golden-dump assets/prompt-32768.golden
SHA=$(sha256sum assets/prompt-32768.golden); SHA=${SHA%% *}
REPLAY=("${COMMON[@]}" --mtp-golden assets/prompt-32768.golden --mtp-golden-sha256 "$SHA")
env -u STRIX_QWEN_PF_PIPE -u STRIX_QWEN_PF_PIPE_DECODE -u STRIX_QWEN_PF_LAYER_RANGE \
  strix-hip-decode-token "${REPLAY[@]}"
# Copy exactly the same golden/argv/prompt/model assets to the other rank first.
# Run once per node, setting R to 0 and 1 respectively:
R=0
STRIX_QWEN_PF_PIPE=1 STRIX_QWEN_PF_PIPE_DECODE=1 STRIX_QWEN_PF_PIPE_CHUNK=4096 \
  strix-hip-decode-token "${REPLAY[@]}" --rank "$R" --transport usb4auto
```

The 32K golden contains 32,767 adjacent prompt pairs, about 33.89 GB for the
2560x4/248320 geometry. Reserve complete replay memory in addition to device and
model memory. Change the prompt to 1,193 tokens only after capturing and pinning
its own golden; a 32K golden cannot validate that prompt. Self-generated goldens
are calibration evidence, not independent model-fidelity qualification. A pair
golden dump is rejected; capture is single-node and replay is paired.

## Layer-split prefill before tensor-parallel decode

Qwen3.8-27B and Hy4-flash can divide prompt work into contiguous layer stages
before entering tensor-parallel decode. The shared pipeline moves activation windows
at the stage boundary. Each binding supplies the layer state sizes and an import path
for the cache and frontier the two decode ranks need.

- **Qwen3.8-27B HIP TP pair** uses layer-split prefill by default for eligible fresh
  prompts through its window path. Both ranks receive the layer state for TP decode.
  The returned prompt rows feed the MTP drafter on the lead rank. Set
  `STRIX_TP_PREFILL_SPLIT=0` on both ranks to select replicated prefill.
- **Hy4-flash HIP TP pair** defaults to `--prefill-route auto` on its windowed
  prompt path. The shared cost rule selects the ring when it wins over independent
  prefill on each rank. `--prefill-route one` uses the independent path. The ring
  restores the cache and drafter input before TP decode. The separate Hy4 whole-model
  HTTP server runs on one node.

| Model and tier | Regime and device | Before → after prefill | Generated IDs | Integrated route |
| --- | --- | ---: | --- | --- |
| Qwen3.8-27B, EXACT | 8K prompt, Strix Halo USB4 TP pair, 2026-11-28 | 169 → 293 tok/s (1.73×) | Equal on both ranks | `bc1e99f9a7` |
| Hy4-flash, EXACT (device BASE reference) | 32K prompt, Strix Halo USB4 TP pair, 2026-11-28 | 500 → 928 tok/s (1.86×) | Equal on both ranks | `e8ac0dd559` |

These same-binary comparisons use replicated prefill and the split window route on
the pair. The Hy4 baseline runs the whole prefill independently on each rank. The
decode placement stays tensor-parallel in both arms. The receipts establish token
identity for these runs. Power state was unrecorded in the timing summaries.

## Shared pair modules

The seam pipe (two slots, CRC32C pieces and whole-frame CRC, consumption ACK), its HIP staging, the stage-balance cut
chooser, the `--rank/--peer/--transport` handling with the link setup, and the per-request mode selection live in
`include/strix/pair/` (`pipe.hpp`, `balance.hpp`, `link.hpp`, `regime.hpp`) and `src/xport/hip_pipe_staging.hpp`.
Qwen binds them with its seam-header validator; the Nemotron (gemma4) pair route (`STRIX_G4_PAIR=1`, see the model
README) uses the same modules with its own seam layout.

`regime.hpp` also carries an unbound host planning API; there is no stage-pipe executor or
MiniMax, GLM or DeepSeek layout adapter bound to it yet. `interleaved_wall_ms` simulates C chunks x 2v
virtual stages (stage s on rank s % 2, depth-first per rank, one FIFO link per direction) and equals the two-stage
rule at v = 1; `choose_pipeline(..., virtual_stages, legal_v, LayoutDecl)` keeps a split-weight (tensor) pair on its
resident route when the whole stage layers do not fit next to the decode layout, and otherwise pipelines only when
it beats the alternative (tensor route or one node) by `min_gain` (3 %, run noise). `effective_line` prints
`pair.pipeline mode=.. chunk=.. virtual=.. candidate_pipeline_ms=.. alt_ms=.. reason=..`.
The candidate estimate is printed even when rejected in favor of single/tensor mode. Simulation
rejects invalid shapes and caps storage/work at 1,048,576 stage/chunk events before allocating.
Host analytical equality and route tests do not establish device token/logit/state equality.
Changed tiles, tails, profiles and cuts still require native qualification; alternate cuts and
layer-only cost files use the fixed cut-23 calibration without incorporating stage imbalance,
so their performance crossover remains unqualified.

For Qwen, `--baseline` or `STRIX_BASELINE=1` disables both automatic pair defaults
(chunk policy and single-node tiles). Explicit pair lever switches retain precedence.
`stage_map.hpp` holds the interleaved seam: `StageMap` (2v stages, stage s on rank s % 2, text `0,12,24,36,48`),
`balance_map` (whole-layer cuts minimising the slowest stage) and `StagePipes` (one two-slot pipe per direction, each on
its own ordered transport; execution order = groups of at most 4 chunks, depth-first inside a group, so both
directions stay live with two slots). Wire v4 (`[43]` boundary, `[44]` map FNV) only when v > 1; v = 1 stays wire v3.

### Resident pair forms after the prefill

`strix/deploy/resident_pair.hpp` declares how a session keeps its state once the pair prefill ends. The incumbents stay
the default: `auto` resolves to `single` on one node and `replica` (two whole-model replicas, the C4 HTTP route) on two.
`--pair-form` and `pair_form` use the same parser. The explicit `layer-pair-serve` alias selects the `layers`
partition and retains layer ownership through decode. Each cut carries a seam row forward and a token ID back per
step. Every layer runs whole on its owner, so EXACT may use it. The explicit `tp2-resident` alias selects the
two-rank `tensor` partition (FAST/TURBO for Qwen because the joins re-associate expert and head sums).
The partition resolver prices the layer line. The deployment provider uses its groups to check the actual
per-stage layer weights and state. Admission compares link time per step with the measured one-node step.
For two ranks, the Qwen4 binding in `strix/qwen_resident_pair.hpp` keeps its 20,496-byte seam row and default
cut at layer 20. The session protocol (open, step, cancel, return and reopen) runs over the two-rank Exchange.
`strix-resident-pair-tests` covers two-rank host session behavior and the three-stage host deployment plan.

`layer-pair-serve` runs on two ranks over the pair prefill transport. Use the same
profile, context and tiled prefill settings on both ranks. Pass `--rank 0|1` and
select the link with `--transport`. Declare its payload rate in the node topology
or supply `STRIX_QWEN_PAIR_LINK_BPS` in bytes per second on both ranks.
`STRIX_QWEN_PAIR_SINGLE_STEP_US` supplies the measured one-node step for the link
cost comparison. Startup prints the form, route digest and admission reason.

The ranks keep their respective layers through tiled prefill, any serial prompt
suffix, and token decode. The Qwen4 cut is before layer 20 (zero-based). The tiled
seam carries 20,496 bytes per prompt row. The serial seam carries the 16,384-byte
BF16 residual row forward. Rank 0 also sends a 32-byte step or cancellation frame.
Rank 1 validates its epoch and sequence and returns an eight-byte token ID after
the terminal head on decode steps. Both ranks agree on the route before placing state. Rank 0 owns
the HTTP listener, ends the epoch at a token boundary and reopens the pair for the
next request. The HIP owner currently reserves the full backing on each node,
so admission checks that envelope in addition to the layer placement plan.

The resident HTTP binding serves one fresh greedy request at a time. Use the
`layer-pair-serve` form with the eager target path and tiled prefill. The
`tp2-resident` form is reserved for FAST/TURBO because it reorders expert and
head reductions. The Qwen HIP entry refuses it until a TP2 executor is bound.
The host checks cover session control and config parity. Device token, logit,
and state qualification is pending.
