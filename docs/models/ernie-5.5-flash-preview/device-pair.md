# Device engine (pair)

ERNIE 5.5 Flash Preview runs on the two Strix Halo nodes as a layer pair: rank 0
owns the embedding and layers [0,22), rank 1 owns layers [22,43) and the head
(final hyper-connection, final RMS, MultiMax, BF16 vocabulary projection). The
seam is four FP32 residual streams per row (65,536 B) over the shared pair link.
The model preset is FAST. The native rank and server use the same profile resolver.
FAST and TURBO carry the prefill tiles (`--decoded-tile`, `--prompt-e4m3-f16`, `--index-bf16`) as provisional
cells of the profile table. A bit-changing cell runs only where a timing receipt of this engine covers
the regime; none is registered yet, so every tier resolves the checkpoint-order rows and the effective
configuration lists one decline per cell. `--allow-pending` (`STRIX_ERNIE_PROFILE_ALLOW_PENDING=1`) runs the
three as one benchmark arm; an explicit `1` runs that tile alone. EXACT keeps the checkpoint-order rows and
refuses an explicit `1`. Each tile has its own off switch (`0` as the option value, or `STRIX_DECODED_TILE=0`,
`STRIX_ERNIE_PROMPT_E4M3_F16=0`, `STRIX_ERNIE_HIP_INDEX_BF16=0`). Their gate v2 verdict and timing receipts
are pending.

## Pair session protocol

`include/strix/ernie/pair_session.hpp` holds the pair session protocol once. The
native rank (`strix-ernie-rank`) and the shared server (`strix-serve`) use the
same prompt pipeline and verify commands over the same device class
(`src/ernie/hip/rank_device.hpp`) and read `--rank`, `--model`, `--port` and
`--ctx` through the same parser and resolver (`take_pair_option`,
`resolve_settings`). There is no second defaults branch.

A request opens with a header marked as a pipelined prompt (prompt length, window
rows, request ordinal, sampling flag) and the prompt ids. Both ranks then run the
prompt through the shared layer pipeline (`strix/pair/layer_pipeline.hpp`): windows
in prompt order, rank 1 runs window w while rank 0 runs window w + 1, and the
residual rows of a window cross over one `pair::Pipe` on the same link. Each later
token is one step: a header of one row and its stream row. After the prompt and
after every step the follower answers the raw greedy ID (first maximum). The
lead also receives scores in 64 KiB frames for host selection. The shared
selector applies penalties and bias before choosing a token, including at
temperature zero. Sampled windows receive each required verification row.
Every request starts at position 0 on both ranks with fresh attention history.

## Serving

Start both ranks together (each loads its checkpoint copy, then the pair link
opens; `ERNIE_TRANSPORT=usb4auto|tcp`, `ERNIE_PEER` on rank 1 for tcp):

```sh
strix-serve --model ernie-5.5-flash-preview -- --rank 1 --model RANK1_COPY_DIR
strix-serve --model ernie-5.5-flash-preview -- --rank 0 --model RANK0_COPY_DIR \
  [--tokenizer PATH] [--ctx N] [--slots N] [--prefill-window ROWS] [--max-tokens N] [--model-id NAME]
```

Rank 0 binds the HTTP listener; rank 1 takes the follower role of the shared
shell and serves no HTTP. `--print-effective-config` prints each value with its
origin and the context limits. The chat route uses the ERNIE chat template and
output parser (`strix/serve/ernie_chat.hpp`); `/v1/completions` takes a
token-id prompt and `return_token_ids` for exactness checks.

The shared cohort scheduler admits up to eight resident requests at contexts
through 16,384 positions. At longer contexts the automatic limit keeps the same
resident row budget (8 x 16,384 rows per rank) with fewer slots: 4 at 32,768,
2 at 65,536 and 1 from 131,072 positions (`http_slots_rule` and
`limits.resident_row_budget` in the effective config). `--slots N` overrides it.
Set `--slots 1` on both ranks to serve requests serially. Both ranks must use
the same `--ctx` and `--slots` values and run the same build.

Each slot has its own attention history. The two ranks interleave passes across
slots using shared weights and scratch. A forward uses rows from one request.
When several requests decode one row each, rank 0 runs the next request's
layers while rank 1 runs the previous one (shared lane overlap,
`include/strix/pair/lane_overlap.hpp`). Each request still runs the same rows
on its own state, so its tokens do not change. Requests that sample or feed the
model drafter run one at a time. Set `STRIX_PAIR_LANE_OVERLAP=0` on rank 0 to
run every request one at a time.
The model drafter uses slot 0 when it is the only live request. Set
`STRIX_MTP=0` on both ranks for target-only decoding or pass `--no-mtp`.

Plain greedy HTTP requests use the native ID-only wire by default
(`--greedy-id-only 1`). The cohort resolves score demand after constructing
the selection policy. A host transform reads the current final row even on
the first token. Lane release and speculative discard invalidate old rows.
Pass `--greedy-id-only 0` in the family arguments, or set
`STRIX_ERNIE_GREEDY_ID_ONLY=0`, to restore the score wire. The device A/B of
the two wires is pending. `--draft-depth N` caps draft proposals
to 0–7 tokens, with 0 disabling drafting. `--window-costs` supplies measured
half-window costs to the shared pipeline selector. With no costs, the solver
uses `--prefill-window`.

The provisional `--decoded-tile 1` arm requires FAST or TURBO. When the
MXFP4 layout and row count qualify for grouping, `--expert-grouping 0`
keeps that arm on the routed sweep for comparison.

## One node (`--world 1`)

```sh
strix-serve --model ernie-5.5-flash-preview -- --world 1 --model FULL_CHECKPOINT --ctx 4096 --slots 8
```

`--world 1` loads the full checkpoint on one node (rank 0, no follower, no link) and serves the same shared
`CohortSession` / `FixedKvCohort` through `pair::LocalSlots` (`include/strix/ernie/serve_slots.hpp`). The resident rank
runs all 43 layers and the head; one cohort round is one grouped device pass: the attention of each slot runs on its own
KV history and positions, the FFN and the head share the packed rows. Prompts that fit one native window share a pass
(`STRIX_SERVE_PREFILL_GROUP=auto|0`). The pair keeps the per-lane protocol above; it is not changed by this mode.

`--prefix-cache on|off` (default on) keeps aligned resident prompt and committed reply prefixes (exact KV rows) on one
node (`--world 1`) and on the layer pair (`--world 2`). On the pair both ranks keep each lane's attention rows after its
request; rank 0 keeps the tokens of those rows and certifies the common prefix of the lane's next prompt (cut to the
128-row compressor group, the last prompt row always prefilled, `pair::retained_prefix_rows`). That request opens with
`CohortOp::resume`: both ranks rewind the lane to the retained rows (rank 1 refuses more rows than its own record of the
lane), and only the suffix crosses the link and runs the prompt pipeline, from that position. The mode is part of the
cohort hello (`pair::agree_cohort`): match `--prefix-cache` on both ranks. The model drafter of a resumed lane starts when
its draft window lies in the suffix (`FollowerDraft::resume`), else that request runs without it. The tensor-parallel
pair (`--pair-layout tensor`) and approximate prefill (`--decoded-tile`, `--prompt-e4m3-f16`, W4A4 prefill) carry
nothing: startup prints `ernie: prefix_cache off (tensor layout)` / `(approximate prefill)` (a warning when
`--prefix-cache on` was given), and `--print-effective-config` (`prefix_cache`, `prefix_cache_reason`,
`prefix_cache_requested`) and `/v1/capabilities` (`prefix_cache.active`, `prefix_cache.reason`) report it. `--session-cache-mb N`
enables bounded RAM snapshots for requests with a `session` ID, and the shared session CLI moves a snapshot to disk
(`--session-prompt PROMPT.u32 --session-save DIR`, then `--session-load DIR --session-suffix SUFFIX.u32 --session-output
OUT`). Reuse restarts at a 128-row compressor boundary and replays the tail; the DSpark taps of slot zero are not restored.
Both options, and the exact-KV requirement (no `--decoded-tile`), apply to `--world 1` only. While either is
active, a prefill tile admitted as a provisional tier cell is declined on that node by name.
An explicit `--decoded-tile 1` keeps its effect and reports reuse off.

### Step graphs

On both ranks of the layer pair and on one node, the layers of each decode and verify step (the region between the
embed or seam upload and the seam download or head, so no host or link call) are stream-captured and run as one HIP
graph (`src/ernie/hip/step_graph_cache.hpp`, plan `step_graph_plan.hpp`). Executables are cached under the step's
launch topology (64 keys). The positions and slot pointers of each step reach a cached executable through
`hipGraphExecUpdate`. When the runtime refuses an update, the executable is discarded and the new capture is
instantiated, so stale arguments are never launched. EXACT keeps every bit: the same kernels run with the same arguments
in the same order. A key runs eagerly the first time it is seen. When a capture is refused, the host frontiers and
drafter tap cursors are rewound and the step runs eagerly. Prompt windows, step clocks, native-rank probes and
`STRIX_ERNIE_DSPARK_HOST_TAPS` steps are not recorded. `STRIX_SERVE_FORWARD_GRAPHS=0` turns the graphs off.
Rank 0 counts in `strix-route-counters/v1` (`graphs.plain` one-lane decode, `graphs.cohort` decode rounds,
`graphs.resident_verify` verify windows). Each rank prints `strix-ernie-step-graphs/v1` at exit. The tensor-parallel
pair is not recorded: its layers exchange over the link.

## Tensor-parallel pair over HTTP (`--pair-layout tensor`)

`strix-serve --model ernie-5.5-flash-preview --asset MODEL_DIR -- --rank R --pair-layout tensor` serves the
tensor-parallel pair: both ranks load their halves of all 43 layers and join their rows, and every HTTP request
runs as the native tensor-parallel request of the rank binary (the shared cohort and the drafter on rank 0 over
the speculative pair round, rank 1 following the same prompt and rounds). Pass the option on both ranks;
`--tp` and `--layer-cut` are accepted spellings. The route serves one lane (`--slots 1`, selected when
`--slots` is not given), keeps the whole head on both ranks, and serves greedy ids, final scores and sampled
rows. `--pair-layout auto` takes it when the launch has one lane and only compatible options, and keeps the
layer pair otherwise. `--pair-layout layer-cut` is the default: more than one lane, `--decoded-tile`, an
expert pack, the integer prefill tiles and explicit prompt windows all belong to the layer pair, and an
explicit tensor request with one of them is refused at startup. The effective configuration reports
`pair_layout`.

Wide prompt steps on this layout (the native rank and the server) run up to 1,024 rows per step: whole
128-row attention pieces, then a tail of fewer than 128 rows as its own step. `STRIX_ERNIE_TP_PREFILL_ROWS`
sets the bound (a multiple of 128 in 128..1024) and `128` restores one attention piece per step; the ranks
compare the value after the link opens and refuse a pair that disagrees. At 1,024 rows the join buffers of a
rank take 504 MiB of device memory (63 MiB at 128) and one join message is 42 MiB.
`STRIX_ERNIE_TP_PREFILL_WIDE=0` keeps 16-row steps.

The served tensor route, the 1,024-row bound and the decode tile default below are covered by host tests and
compile on the device target. Their two-rank device identity (token ids against the layer pair, prefill
witness `STRIX_ERNIE_TP_PREFILL_WITNESS=1` at 128 and 1,024 rows) and timing receipts are pending.

A staged TP window accepts any retained prefix from zero to its full length.
Discard rewinds both targets and the tentative draft cursor. A transport
failure still retires the pair. The native rank reports agreement on the
independently computed prompt and verification picks and commits. Only the
leader samples. Token qualification requires a nonempty reference of exactly
the generated length and all IDs equal. A smoke run reports `NO-REFERENCE`.
Use `--seam-witness` on the native layer pair to collect the residual digest.
Hidden-state tracing also enables this readback.

## Sparse index and exact scheduling

The pair handshake and local state identity include `mla-index-phase-v2`.
Starting at zero-based position 2,176, a prompt row uses the eight gated
index heads, including a one-row tail. Decode and target verification use
all 64 scaled heads. A later prompt can reuse generated rows only up to the
first sparse position. Rows originally evaluated as prompt remain reusable
subject to alignment and the cache policy. The reference for the changed
phase is serial checkpoint decode. Older sparse outputs may differ.

The non-TP expert sweep reuses scratch for at most 128 rows. TP, grouped
experts and routed integer prefill retain their wider reservation.

Two independent scheduling candidates default to 0 in every profile.
The rank and service accept the same options and report their settings.

- `--hca-group-sweep 1` groups eligible E4M3 output projections into one
  dispatch per row bucket with the original projection body and BF16 store.
- `--compact-head 1` keeps raw picks on the device until readback and
  copies only the score rows the host policy needs. A rejected compact
  pick falls back to the full row. Split vocabulary heads keep their join.

Host tests cover allocation sizes, row coverage, score routing and rollback.
Native HIP compiler, token, logit and state checks remain pending.

## Limits (labelled)

| Limit | Value | Note |
| --- | ---: | --- |
| Positions per request | `--ctx`, default 16,384 | both ranks size their attention caches by it at load; at most 1,048,576 (the model maximum) |
| Rows in one prompt window | `--prefill-window`, default 2,048 | a multiple of 128 (the attention sub-piece), at most 8,192; the head runs on the last row of the last window only |

A prompt of `--ctx` tokens or more is refused as `context`, and a reply is cut at
the limit. The high-compression attention pools groups of 128 positions on the
device and the MLA layers select 2,048 rows below a window of 128 on the device,
so neither cache bounds the context any more.

## Routed experts in SP2

The native rank and server accept a complete checked expert sidecar with `--profile turbo --expert-pack FILE`.
Both ranks need the same sidecar and the full checkpoint named by `--model`.
The sidecar replaces the three routed projections of each target expert. The shared expert and drafter
use their checkpoint weights. EXACT and FAST select the checkpoint expert format. FAST qualification
requires gate v2 and a measured improvement for the intended workload.

```sh
strix-lowbit-pack-plan --model-description examples/ernie-pack-description.json \
  --cold sp2 --budget-gib 108 --reserve-gib 15 > ernie-sp2.tsv
strix-lowbit-calib-pack --model MODEL_DIR --plan ernie-sp2.tsv --technique rtn --table fixed \
  --checked-role routed_expert --threads 8 --out ernie-sp2.pack
strix-pack verify --model MODEL_DIR --pack ernie-sp2.pack
```

The SP2 file has 576 payload bytes per 2,048-weight row. The resident row has 580 bytes, or 2.265625
bits per weight including the scale and row metadata. The model has 64,512 routed matrices and an estimated
92.0 GiB of total resident weight payload with SP2. Budget separately for the fixed workspace, KV, allocation
overhead and process memory. The compact rows use the shared slot and expert-major sweeps. Large-prompt
performance and model fidelity of the SP2 route await qualification.

## Measured receipts

Pair decode, four fixed chats of 35 to 56 prompt rows, 16 generated ids each:

| Binary | Decode tok/s | Note |
| --- | ---: | --- |
| `29af8b7ee` | 6.73 to 6.76 | before the parallel norms |
| `a5d704d04` integrated build | 12.88 to 13.03 | chats 1 to 3; chat 0 measured 6.74 and includes the first-chat warm-up |

Time to first token 972 to 1,368 ms for 35 to 56 prompt rows. Load 78 to 84 s
per rank. Ids 16 of 16 equal to the host declared-order goldens on the four
fixed chats.

A served receipt (the same chats through `/v1/completions`) is pending.

## Packed HTTP decode qualification

`strix-serve --model ernie-5.5-flash-preview --asset MODEL_DIR -- --rank R --ctx 8192 --slots 8`
runs packed decode on the pair: `--pair-decode-batch` is on by default for `--world 2` with two or more
slots. Both ranks use the same flag, context and slot count and agree the plan in the cohort hello. Prefill uses
the layer pipeline. A plain decode round packs one target row per live request, with each row using
its own resident KV history. A lone request uses the same forward as the serial path. Use
`--pair-decode-batch off` on both ranks for the incumbent per-lane forward. The device identity and
throughput receipts of the packed default are pending.
With packed decode, `--pair-decode-shape` on rank 0 sets how a step's rows reach the ranks. `grouped`
(the default) sends one packed round. `rotated` splits the rows into two cohorts balanced by context
and issues both before reading either reply. Rank 0 then runs the second cohort's layers while rank 1
runs the first. `auto` picks a shape from rank 0's own stage timings, using the shared
`choose_decode_shape` and `DecodeShapeMeter` in `include/strix/pair/lane_overlap.hpp`. It returns to
`grouped` when measured rotated rounds are no faster. A step stays packed when the transport does not
verify delivery, when one cohort would be empty, or when both cohorts include a lane that reads scores.
Rank 1 is unchanged. The ids match the packed round only because the rank's decode rows are batch
invariant. Rank 0 prints one `ernie pair decode shape` line at exit with rounds, predicted and measured
ms per shape, and the reason for each packed step. The device identity check and timing receipts are
pending, so `grouped` stays the default. On rank 0,
`--prompt-u32 FILE --max-tokens N` runs one greedy request through the same scheduler and prints
the full generated IDs.

## Performance measurements

### Strix Halo prefill

These Strix Halo measurements use Radeon 8060S graphics, 128 GB per node and factory power limits.

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings except where marked TURBO. Measured
pairs used host-only USB4 transport with the 2bq layout. CLI rows at 32,500 tokens come from one run.
HTTP runs discarded warm-up.

| Model | Hardware | Route | Profile | Prompt (tokens) | Prefill (tok/s) |
| --- | --- | --- | --- | --- | ---: |
| ERNIE 5.5 Flash Preview | USB4 pair | CLI (layers) | FAST | 2,048 / 8,192 / 32,500 | 368.4 / 566.4 / 594.8 |

ERNIE used synthetic repeated-token prompts.

### Strix Halo HTTP cohorts

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings. C denotes concurrent clients. Aggregate
wall-clock tok/s include TTFT, with up to 128 output tokens per request after warm-up. Runs used short
prompts and the listed slot settings.

| Model | Hardware | Server | C1 | C2 | C4 | C8 | C16 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ERNIE 5.5 Flash Preview | USB4 pair | 1 slot, serialized | — | — | — | 16.7 | — |
